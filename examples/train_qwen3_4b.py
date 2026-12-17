"""Paper-faithful ZHA distillation trainer for Qwen/Qwen3-4B-Instruct-2507 (arXiv:2610.42112v2)."""

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import time
from typing import Any

import torch
from torch import Tensor, nn

from adapters import (
    DEFAULT_QWEN3_MODEL_ID,
    DEFAULT_QWEN3_PRESET,
    MultiLayerMetrics,
    MultiLayerReferenceTrainer,
    Qwen3Adapter,
    RouterBundle,
    get_qwen3_preset,
)
from examples.data import (
    DEFAULT_MIDTRAINING_SOURCES,
    SyntheticDocumentStream,
    TokenWeightedMixtureStream,
    collect_update_microbatches,
    describe_sources,
)
from zha.config import TrainingConfig, ZHAConfig
from zha.train import AttentionBatch, DistillationMetrics

RUN_MODES: dict[str, dict[str, int]] = {
    "smoke": {
        "max_seq_len": 2048,
        "steps": 5,
        "tokens_per_update": 16_384,
        "warmup_steps": 2,
        "eval_every": 2,
        "eval_tokens": 4096,
        "save_every": 5,
        "init_tokens": 2048,
    },
    "pilot": {
        "max_seq_len": 8192,
        "steps": 100,
        "tokens_per_update": 524_288,
        "warmup_steps": 20,
        "eval_every": 10,
        "eval_tokens": 32_768,
        "save_every": 25,
        "init_tokens": 8192,
    },
    "paper": {
        "max_seq_len": 32_768,
        "steps": 1900,
        "tokens_per_update": 524_288,
        "warmup_steps": 20,
        "eval_every": 100,
        "eval_tokens": 65_536,
        "save_every": 100,
        "init_tokens": 8192,
    },
}

_DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32, "fp64": torch.float64}

def _model_input_device(model: nn.Module) -> torch.device:
    embed = getattr(getattr(model, "model", model), "embed_tokens", None)
    for module in (embed, model):
        if module is not None:
            for param in module.parameters():
                return param.device
    return torch.device("cpu")

def _write_json_atomic(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as tmp:
        tmp.write(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n")
        tmp_path = Path(tmp.name)
    try:
        os.replace(tmp_path, path)
    finally:
        tmp_path.unlink(missing_ok=True)

def _append_jsonl(record: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")

def _summarize_metrics(metrics: MultiLayerMetrics, depth: int) -> tuple[float, list[float | None]]:
    per_level = [
        (sum(vals) / len(vals) if (vals := [float(m.per_level[i].item()) for m in metrics.per_layer.values() if m.counts[i] > 0]) else None)
        for i in range(depth)
    ]
    return float(metrics.mean_loss.item()), per_level

@torch.no_grad()
def run_no_pruning_parity_check(
    adapter: Qwen3Adapter,
    model: nn.Module,
    bundle: RouterBundle,
    sample_input_ids: Tensor,
    *,
    max_mean_kl: float = 1e-3,
    query_tile_size: int = 32,
) -> dict[str, float]:
    """Verify p=1.0 ZHA matches native dense Qwen3 logits within mean KL <= max_mean_kl."""
    prompt = sample_input_ids[:1, : min(64, sample_input_ids.shape[1])]
    raw = model(input_ids=prompt, use_cache=False)
    native_logits = (raw.logits if hasattr(raw, "logits") else raw).to(dtype=torch.float64)
    adapter.install(model, bundle, query_tile_size=query_tile_size, p=1.0)
    try:
        out = model(input_ids=prompt, use_cache=False)
        zha_logits = (out.logits if hasattr(out, "logits") else out).to(dtype=torch.float64)
    finally:
        adapter.uninstall(model)

    native_log_p = torch.log_softmax(native_logits, dim=-1)
    zha_log_p = torch.log_softmax(zha_logits, dim=-1)
    kl = (native_log_p.exp() * (native_log_p - zha_log_p)).sum(dim=-1)
    mean_kl = float(kl.mean().item())
    max_abs = float((native_logits - zha_logits).abs().max().item())
    if not torch.isfinite(kl).all() or mean_kl > max_mean_kl:
        raise RuntimeError(f"p=1.0 parity gate failed: mean_kl={mean_kl:.6g} (limit {max_mean_kl:.6g})")
    return {"mean_kl": mean_kl, "max_abs_logit_diff": max_abs, "tokens": int(prompt.shape[1])}

@torch.no_grad()
def evaluate_heldout(
    adapter: Qwen3Adapter,
    model: nn.Module,
    trainer: MultiLayerReferenceTrainer,
    val_microbatches: list[dict[str, Tensor | None]],
) -> MultiLayerMetrics:
    """Aggregate exact held-out KL across all validation microbatches and layers."""
    depth = trainer.bundle.config.depth
    sums = {idx: trainer.bundle.router_for(idx).reference_queries.new_zeros(depth) for idx in trainer.bundle.layer_indices}
    counts = {idx: [0] * depth for idx in trainer.bundle.layer_indices}

    for batch_idx, item in enumerate(val_microbatches):
        def on_layer(layer_idx: int, batch: AttentionBatch) -> None:
            m = trainer.evaluate_layer(layer_idx, (batch,))
            if not torch.isfinite(m.sums).all():
                raise ValueError(f"nonfinite validation loss (layer {layer_idx}, batch {batch_idx})")
            sums[layer_idx] = sums[layer_idx] + m.sums
            for i, c in enumerate(m.counts):
                counts[layer_idx][i] += c

        item_lengths = item.get("lengths")
        adapter.stream_layer_qk(
            model, item["input_ids"], on_layer,
            attention_mask=None if item_lengths is not None else item.get("attention_mask"),
            lengths=item_lengths,
            position_ids=item.get("position_ids"),
        )

    per_layer: dict[int, DistillationMetrics] = {}
    for idx in trainer.bundle.layer_indices:
        layer_counts = tuple(counts[idx])
        if not any(layer_counts):
            raise ValueError(f"validation set has no eligible queries for layer {idx}")
        m = DistillationMetrics(sums[idx], layer_counts)
        if not torch.isfinite(m.loss):
            raise ValueError(f"nonfinite validation loss for layer {idx}")
        per_layer[idx] = m
    return MultiLayerMetrics(per_layer=per_layer)

def _hardware_info(device: torch.device) -> dict[str, Any]:
    info: dict[str, Any] = {"torch_version": torch.__version__, "device": str(device), "cuda_available": torch.cuda.is_available()}
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(device.index if device.index is not None else torch.cuda.current_device())
        info.update({"gpu_name": props.name, "gpu_total_memory_gb": round(props.total_memory / 1024 ** 3, 2)})
    return info

def run_training(
    *,
    model: nn.Module,
    adapter: Qwen3Adapter,
    zha_config: ZHAConfig,
    train_config: TrainingConfig,
    train_stream: TokenWeightedMixtureStream | SyntheticDocumentStream,
    val_microbatches: list[dict[str, Tensor | None]],
    output_dir: str | Path,
    tokens_per_update: int,
    microbatch_size: int = 1,
    max_tokens_per_microbatch: int | None = None,
    pad_token_id: int = 0,
    seed: int = 0,
    init_tokens: int = 2048,
    init_input_ids: Tensor | None = None,
    eval_every: int = 10,
    save_every: int = 25,
    resume_path: str | Path | None = None,
    skip_parity_check: bool = False,
    parity_max_kl: float = 1e-3,
    ref_dtype: torch.dtype = torch.float32,
    manifest_extra: dict[str, Any] | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Execute the full ZHA distillation lifecycle with init, parity gate, eval, and resume."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path, manifest_path = out_dir / "metrics.jsonl", out_dir / "manifest.json"
    latest_ckpt, final_router_path = out_dir / "trainer_latest.pt", out_dir / "router_final.pt"

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    input_device = _model_input_device(model)
    if input_device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    bundle = adapter.create_bundle(model, zha_config, dtype=ref_dtype)
    trainer = MultiLayerReferenceTrainer(bundle, train_config, rotate_queries=adapter.make_rotate_queries(model))

    cumulative_tokens = 0
    recent_losses: list[float] = []
    if resume_path is not None:
        saved = trainer.load_checkpoint(resume_path) or {}
        if "stream" in saved:
            train_stream.load_state_dict(saved["stream"])
        cumulative_tokens = int(saved.get("cumulative_tokens", 0))
        recent_losses = list(saved.get("recent_losses", []))
    else:
        if init_input_ids is not None:
            init_ids = init_input_ids[:1, : min(init_tokens, init_input_ids.shape[1])].to(device=input_device)
        else:
            init_batches, _, _ = collect_update_microbatches(
                train_stream, tokens_per_update=init_tokens, microbatch_size=1,
                pad_token_id=pad_token_id, device=input_device,
            )
            init_ids = init_batches[0]["input_ids"][:1, : min(init_tokens, init_batches[0]["input_ids"].shape[1])]
        bundle.initialize_from_queries(adapter.collect_pre_rope_queries(model, init_ids), seed=seed)

    parity_result = None
    if not skip_parity_check and val_microbatches:
        parity_result = run_no_pruning_parity_check(
            adapter, model, bundle, val_microbatches[0]["input_ids"], max_mean_kl=parity_max_kl,
        )
        if verbose:
            print(f"[parity p=1.0] PASS mean_kl={parity_result['mean_kl']:.3e}", flush=True)

    _write_json_atomic(
        {
            "fingerprint": bundle.fingerprint.to_dict(),
            "zha_config": asdict(zha_config),
            "training_config": asdict(train_config),
            "trainable_parameters": bundle.trainable_parameter_count(),
            "tokens_per_update": tokens_per_update,
            "microbatch_size": microbatch_size,
            "max_tokens_per_microbatch": max_tokens_per_microbatch,
            "seed": seed,
            "resumed_from": str(resume_path) if resume_path is not None else None,
            "parity_check": parity_result,
            "hardware": _hardware_info(input_device),
            "tf32_enabled": bool(torch.backends.cuda.matmul.allow_tf32) if input_device.type == "cuda" else False,
            "extra": manifest_extra or {},
        },
        manifest_path,
    )

    def run_eval(event: str) -> float:
        val_loss, val_levels = _summarize_metrics(
            evaluate_heldout(adapter, model, trainer, val_microbatches), zha_config.depth,
        )
        _append_jsonl(
            {
                "event": event,
                "step": trainer.completed_steps,
                "cumulative_tokens": cumulative_tokens,
                "mean_loss": val_loss,
                "per_level_mean_loss": val_levels,
            },
            metrics_path,
        )
        if verbose:
            print(f"[{event} step={trainer.completed_steps}] mean_kl={val_loss:.5f} per_level={val_levels}", flush=True)
        return val_loss

    initial_val_loss = last_val_loss = None
    ran_steps = 0
    if trainer.completed_steps < train_config.steps and val_microbatches:
        initial_val_loss = last_val_loss = run_eval("eval")

    while trainer.completed_steps < train_config.steps:
        if input_device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(input_device)
        t0 = time.perf_counter()
        microbatches, valid_tokens, source_counts = collect_update_microbatches(
            train_stream, tokens_per_update=tokens_per_update, microbatch_size=microbatch_size,
            max_tokens_per_microbatch=max_tokens_per_microbatch, pad_token_id=pad_token_id, device=input_device,
        )
        t_gpu0 = time.perf_counter()
        data_seconds = t_gpu0 - t0
        timing: dict[str, Any] = {}
        metrics = adapter.distill_step(model, trainer, microbatches, timing=timing)
        if input_device.type == "cuda":
            torch.cuda.synchronize(input_device)
            events = timing.get("cuda_events", ())
            for _, end_evt in events:
                end_evt.synchronize()
            zha_seconds = sum(start_evt.elapsed_time(end_evt) for start_evt, end_evt in events) / 1000.0
        else:
            zha_seconds = float(timing.get("zha_seconds", 0.0))
        t_end = time.perf_counter()
        elapsed = max(t_end - t0, 1e-9)
        gpu_seconds = max(t_end - t_gpu0, 0.0)
        backbone_seconds = max(gpu_seconds - zha_seconds, 0.0)

        step = trainer.completed_steps
        ran_steps += 1
        cumulative_tokens += valid_tokens
        step_loss, step_levels = _summarize_metrics(metrics, zha_config.depth)
        recent_losses = (recent_losses + [step_loss])[-100:]
        peak_vram_gb = round(torch.cuda.max_memory_allocated(input_device) / 1024 ** 3, 3) if input_device.type == "cuda" else 0.0
        lr = float(trainer.optimizer.param_groups[0]["lr"])
        _append_jsonl(
            {
                "event": "train",
                "step": step,
                "lr": lr,
                "mean_loss": step_loss,
                "per_level_mean_loss": step_levels,
                "valid_tokens": valid_tokens,
                "cumulative_tokens": cumulative_tokens,
                "source_tokens": source_counts,
                "microbatches": len(microbatches),
                "step_seconds": round(elapsed, 4),
                "data_seconds": round(data_seconds, 4),
                "backbone_seconds": round(backbone_seconds, 4),
                "zha_seconds": round(zha_seconds, 4),
                "tokens_per_sec": round(valid_tokens / elapsed, 1),
                "peak_vram_gb": peak_vram_gb,
            },
            metrics_path,
        )
        if verbose:
            print(
                f"[step {step:4d}/{train_config.steps}] kl={step_loss:.5f} lr={lr:.5g} "
                f"tok={valid_tokens} ({valid_tokens / elapsed:.0f} tok/s, "
                f"data={data_seconds:.2f}s bb={backbone_seconds:.2f}s zha={zha_seconds:.2f}s) vram={peak_vram_gb:.2f}GB",
                flush=True,
            )

        if eval_every > 0 and step % eval_every == 0 and step < train_config.steps and val_microbatches:
            last_val_loss = run_eval("eval")

        if save_every > 0 and (step % save_every == 0 or step == train_config.steps):
            trainer.save_checkpoint(
                latest_ckpt,
                data_state={
                    "stream": train_stream.state_dict(),
                    "cumulative_tokens": cumulative_tokens,
                    "recent_losses": recent_losses,
                },
            )
            bundle.save(
                out_dir / f"router_step_{step:05d}.pt",
                metadata={"step": step, "cumulative_tokens": cumulative_tokens, "train_kl": step_loss},
            )

    if ran_steps > 0 and val_microbatches:
        last_val_loss = run_eval("eval_final")

    final_train_kl_avg100 = sum(recent_losses) / len(recent_losses) if recent_losses else None
    bundle.save(
        final_router_path,
        metadata={
            "completed_steps": trainer.completed_steps,
            "cumulative_tokens": cumulative_tokens,
            "final_train_kl_avg100": final_train_kl_avg100,
            "final_val_kl": last_val_loss,
        },
    )
    return {
        "completed_steps": trainer.completed_steps,
        "cumulative_tokens": cumulative_tokens,
        "initial_val_kl": initial_val_loss,
        "final_val_kl": last_val_loss,
        "final_train_kl_avg100": final_train_kl_avg100,
        "parity_check": parity_result,
        "router_path": str(final_router_path),
        "checkpoint_path": str(latest_ckpt),
        "manifest_path": str(manifest_path),
    }

def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Distill ZHA reference queries for Qwen/Qwen3-4B-Instruct-2507 (arXiv:2610.42112v2)."
    )
    parser.add_argument("--model-id", default=DEFAULT_QWEN3_MODEL_ID)
    parser.add_argument("--preset", default=DEFAULT_QWEN3_PRESET, choices=("qwen3_4b_wide", "qwen3_4b_deep"))
    parser.add_argument("--mode", default="pilot", choices=tuple(RUN_MODES))
    parser.add_argument("--mixture", default="paper_midtrain", choices=("paper_midtrain", "synthetic"))
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--max-seq-len", type=int, default=None)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--tokens-per-update", type=int, default=None)
    parser.add_argument("--microbatch-size", type=int, default=1)
    parser.add_argument(
        "--max-tokens-per-microbatch", type=int, default=None,
        help="Dynamic padded-token budget per microbatch (overrides --microbatch-size when set)",
    )
    parser.add_argument("--query-tile-size", type=int, default=None)
    parser.add_argument("--key-tile-size", type=int, default=None)
    parser.add_argument("--node-tile-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=0.032)
    parser.add_argument("--eval-every", type=int, default=None)
    parser.add_argument("--save-every", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dtype", default="bf16", choices=tuple(_DTYPES))
    parser.add_argument(
        "--device-map", default="auto",
        help="HuggingFace device_map (prefer 'cuda:0' on a single 24 GB GPU to avoid accelerate hooks)",
    )
    parser.add_argument("--attn-implementation", default="sdpa", choices=("sdpa", "flash_attention_2", "eager"))
    parser.add_argument("--keep-think-tags", action="store_true")
    parser.add_argument("--skip-parity-check", action="store_true")
    return parser

def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.resume is not None and not Path(args.resume).is_file():
        parser.error(f"--resume checkpoint does not exist: {args.resume}")

    defaults = RUN_MODES[args.mode]
    max_seq_len = args.max_seq_len or defaults["max_seq_len"]
    steps = args.steps or defaults["steps"]
    tokens_per_update = args.tokens_per_update or defaults["tokens_per_update"]
    eval_every = defaults["eval_every"] if args.eval_every is None else args.eval_every
    save_every = defaults["save_every"] if args.save_every is None else args.save_every

    zha_config = get_qwen3_preset(args.preset)
    min_seq_len = max(zha_config.chunk_size + 2, min(512, max_seq_len))
    default_q_tile = 256 if zha_config.depth > 1 else 512
    default_n_tile = 256 if zha_config.depth > 1 else 512
    train_config = TrainingConfig(
        steps=steps,
        warmup_steps=min(defaults["warmup_steps"], steps),
        learning_rate=args.lr,
        query_tile_size=default_q_tile if args.query_tile_size is None else args.query_tile_size,
        key_tile_size=4096 if args.key_tile_size is None else args.key_tile_size,
        node_tile_size=default_n_tile if args.node_tile_size is None else args.node_tile_size,
    )

    adapter = Qwen3Adapter()
    model = adapter.load_pretrained(
        args.model_id,
        dtype=_DTYPES[args.dtype],
        device_map=args.device_map,
        attn_implementation=args.attn_implementation,
    )
    input_device = _model_input_device(model)

    if args.mixture == "synthetic":
        vocab_size = int(getattr(model.config, "vocab_size", 151_936))
        pad_token_id = int(getattr(model.config, "eos_token_id", 0) or 0)
        train_stream: TokenWeightedMixtureStream | SyntheticDocumentStream = SyntheticDocumentStream(
            vocab_size=vocab_size, max_seq_len=max_seq_len, min_seq_len=min_seq_len, seed=args.seed,
        )
        val_stream: TokenWeightedMixtureStream | SyntheticDocumentStream = SyntheticDocumentStream(
            vocab_size=vocab_size, max_seq_len=max_seq_len, min_seq_len=min_seq_len, seed=args.seed + 100_003,
        )
        mixture_meta: dict[str, Any] = {"name": "synthetic"}
    else:
        tokenizer = adapter.load_tokenizer(args.model_id)
        pad_token_id = int(
            tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (tokenizer.eos_token_id or 0)
        )
        train_stream = TokenWeightedMixtureStream(
            DEFAULT_MIDTRAINING_SOURCES, split="train", tokenizer=tokenizer, max_seq_len=max_seq_len,
            min_seq_len=min_seq_len, strip_think_tags=not args.keep_think_tags, seed=args.seed,
        )
        val_stream = TokenWeightedMixtureStream(
            DEFAULT_MIDTRAINING_SOURCES, split="validation", tokenizer=tokenizer, max_seq_len=max_seq_len,
            min_seq_len=min_seq_len, strip_think_tags=not args.keep_think_tags, seed=args.seed + 100_003,
            shuffle_buffer=0,
        )
        mixture_meta = {"name": "paper_midtrain", "sources": describe_sources(DEFAULT_MIDTRAINING_SOURCES)}

    val_microbatches, val_tokens, val_sources = collect_update_microbatches(
        val_stream, tokens_per_update=defaults["eval_tokens"], microbatch_size=args.microbatch_size,
        max_tokens_per_microbatch=args.max_tokens_per_microbatch, pad_token_id=pad_token_id, device=input_device,
    )
    print(f"[val set] prepared {len(val_microbatches)} microbatches ({val_tokens} tokens, {val_sources})", flush=True)

    return run_training(
        model=model,
        adapter=adapter,
        zha_config=zha_config,
        train_config=train_config,
        train_stream=train_stream,
        val_microbatches=val_microbatches,
        output_dir=args.output_dir,
        tokens_per_update=tokens_per_update,
        microbatch_size=args.microbatch_size,
        max_tokens_per_microbatch=args.max_tokens_per_microbatch,
        pad_token_id=pad_token_id,
        seed=args.seed,
        init_tokens=defaults["init_tokens"],
        eval_every=eval_every,
        save_every=save_every,
        resume_path=args.resume,
        skip_parity_check=args.skip_parity_check,
        manifest_extra={
            "model_id": args.model_id,
            "preset": args.preset,
            "mode": args.mode,
            "max_seq_len": max_seq_len,
            "mixture": mixture_meta,
            "val_tokens": val_tokens,
        },
    )

if __name__ == "__main__":
    main()
