"""Paper-faithful ZHA distillation trainer for Qwen/Qwen3-4B-Instruct-2507.

Implements the local per-level KL distillation recipe from arXiv:2610.42112v2
(Section III-B and Appendix B-A): frozen BF16 backbone on native dense attention,
FP32 shared reference queries (R=16 per KV group), AdamW (lr=0.032, betas=(0.9, 0.95),
eps=1e-15, weight_decay=0.0), WSD schedule (20 warmup steps, final-20% linear decay
to 1%), global grad-norm clipping at 1.0, and a token-weighted mid-training mixture.

Example usage on an A100:
  # 1) Fast 2K synthetic smoke test (~1-2 min)
  PYTHONPATH=src:. uv run python examples/train_qwen3_4b.py \\
    --mode smoke --mixture synthetic --output-dir runs/smoke

  # 2) 8K Stage 1 Wide pilot (100 updates, ~52.4M tokens)
  PYTHONPATH=src:. uv run python examples/train_qwen3_4b.py \\
    --mode pilot --preset qwen3_4b_wide --mixture paper_midtrain \\
    --output-dir runs/qwen3_4b_wide_pilot

  # 3) Full paper recipe (32K context, 1,900 updates, ~1B tokens)
  PYTHONPATH=src:. uv run python examples/train_qwen3_4b.py \\
    --mode paper --preset qwen3_4b_deep --mixture paper_midtrain \\
    --output-dir runs/qwen3_4b_deep_32k
"""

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
    SyntheticDocumentStream,
    TokenWeightedMixtureStream,
    collect_update_microbatches,
    describe_sources,
    get_mixture_sources,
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

def _parse_dtype(name: str) -> torch.dtype:
    mapping = {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp32": torch.float32,
        "fp64": torch.float64,
    }
    if name not in mapping:
        raise ValueError(f"unsupported dtype {name!r}; expected one of: {', '.join(mapping)}")
    return mapping[name]

def _model_input_device(model: nn.Module) -> torch.device:
    backbone = getattr(model, "model", model)
    embed = getattr(backbone, "embed_tokens", None)
    if embed is not None:
        for param in embed.parameters():
            return param.device
    for param in model.parameters():
        return param.device
    return torch.device("cpu")

def _extract_logits(output: Any) -> Tensor:
    return output.logits if hasattr(output, "logits") else output

def _write_json_atomic(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    with NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as tmp:
        tmp.write(text)
        tmp_path = Path(tmp.name)
    try:
        os.replace(tmp_path, path)
    finally:
        tmp_path.unlink(missing_ok=True)

def _append_jsonl(record: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, sort_keys=True, allow_nan=False) + "\n"
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line)

def _summarize_multilayer_metrics(metrics: MultiLayerMetrics, depth: int) -> tuple[float, list[float | None]]:
    mean_loss = float(metrics.mean_loss.item())
    per_level: list[float | None] = []
    for level_idx in range(depth):
        values = [
            float(m.per_level[level_idx].item())
            for m in metrics.per_layer.values()
            if m.counts[level_idx] > 0
        ]
        per_level.append(sum(values) / len(values) if values else None)
    return mean_loss, per_level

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
    native_logits = _extract_logits(model(input_ids=prompt, use_cache=False)).to(dtype=torch.float64)
    adapter.install(model, bundle, query_tile_size=query_tile_size, p=1.0)
    try:
        zha_logits = _extract_logits(model(input_ids=prompt, use_cache=False)).to(dtype=torch.float64)
    finally:
        adapter.uninstall(model)

    native_log_p = torch.log_softmax(native_logits, dim=-1)
    zha_log_p = torch.log_softmax(zha_logits, dim=-1)
    kl = (native_log_p.exp() * (native_log_p - zha_log_p)).sum(dim=-1)
    mean_kl = float(kl.mean().item())
    max_abs = float((native_logits - zha_logits).abs().max().item())
    if not torch.isfinite(kl).all() or mean_kl > max_mean_kl:
        raise RuntimeError(
            f"p=1.0 parity gate failed: mean_kl={mean_kl:.6g} (limit {max_mean_kl:.6g}), max_abs={max_abs:.6g}"
        )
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
    sums: dict[int, Tensor] = {
        layer_idx: trainer.bundle.router_for(layer_idx).reference_queries.new_zeros(depth)
        for layer_idx in trainer.bundle.layer_indices
    }
    counts: dict[int, list[int]] = {
        layer_idx: [0] * depth
        for layer_idx in trainer.bundle.layer_indices
    }

    for batch_idx, item in enumerate(val_microbatches):
        def on_layer(layer_idx: int, batch: AttentionBatch) -> None:
            layer_metrics = trainer.evaluate_layer(layer_idx, (batch,))
            if not torch.isfinite(layer_metrics.sums).all():
                raise ValueError(
                    f"nonfinite validation loss (layer {layer_idx}, batch {batch_idx})"
                )
            sums[layer_idx] = sums[layer_idx] + layer_metrics.sums
            for level_idx, count in enumerate(layer_metrics.counts):
                counts[layer_idx][level_idx] += count

        adapter.stream_layer_qk(
            model,
            item["input_ids"],
            on_layer,
            attention_mask=item.get("attention_mask"),
            position_ids=item.get("position_ids"),
        )

    per_layer: dict[int, DistillationMetrics] = {}
    for layer_idx in trainer.bundle.layer_indices:
        layer_counts = tuple(counts[layer_idx])
        if not any(layer_counts):
            raise ValueError(f"validation set has no eligible queries for layer {layer_idx}")
        metrics = DistillationMetrics(sums[layer_idx], layer_counts)
        if not torch.isfinite(metrics.loss):
            raise ValueError(f"nonfinite validation loss for layer {layer_idx}")
        per_layer[layer_idx] = metrics
    return MultiLayerMetrics(per_layer=per_layer)

def _hardware_info(device: torch.device) -> dict[str, Any]:
    info: dict[str, Any] = {
        "torch_version": torch.__version__,
        "device": str(device),
        "cuda_available": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        idx = device.index if device.index is not None else torch.cuda.current_device()
        props = torch.cuda.get_device_properties(idx)
        info.update(
            {
                "gpu_name": props.name,
                "gpu_total_memory_gb": round(props.total_memory / (1024 ** 3), 2),
                "cuda_version": torch.version.cuda,
                "device_count": torch.cuda.device_count(),
            }
        )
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
    metrics_path = out_dir / "metrics.jsonl"
    manifest_path = out_dir / "manifest.json"
    latest_ckpt = out_dir / "trainer_latest.pt"
    final_router_path = out_dir / "router_final.pt"

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    input_device = _model_input_device(model)
    bundle = adapter.create_bundle(model, zha_config, dtype=ref_dtype)
    rotate_queries = adapter.make_rotate_queries(model)
    trainer = MultiLayerReferenceTrainer(bundle, train_config, rotate_queries=rotate_queries)

    cumulative_tokens = 0
    recent_losses: list[float] = []
    recent_per_level: list[list[float | None]] = []

    if resume_path is not None:
        saved_data = trainer.load_checkpoint(resume_path)
        if saved_data is not None:
            if "stream" in saved_data:
                train_stream.load_state_dict(saved_data["stream"])
            cumulative_tokens = int(saved_data.get("cumulative_tokens", 0))
            recent_losses = list(saved_data.get("recent_losses", []))
            recent_per_level = list(saved_data.get("recent_per_level", []))
    else:
        if init_input_ids is not None:
            init_ids = init_input_ids[:1, : min(init_tokens, init_input_ids.shape[1])].to(device=input_device)
        else:
            init_batches, _, _ = collect_update_microbatches(
                train_stream,
                tokens_per_update=init_tokens,
                microbatch_size=1,
                pad_token_id=pad_token_id,
                device=input_device,
            )
            init_ids = init_batches[0]["input_ids"][:1, : min(init_tokens, init_batches[0]["input_ids"].shape[1])]
        pre_rope = adapter.collect_pre_rope_queries(model, init_ids)
        bundle.initialize_from_queries(pre_rope, seed=seed)

    parity_result: dict[str, float] | None = None
    if not skip_parity_check and val_microbatches:
        parity_result = run_no_pruning_parity_check(
            adapter,
            model,
            bundle,
            val_microbatches[0]["input_ids"],
            max_mean_kl=parity_max_kl,
        )
        if verbose:
            print(
                f"[parity p=1.0] PASS mean_kl={parity_result['mean_kl']:.3e} "
                f"max_abs={parity_result['max_abs_logit_diff']:.3e}",
                flush=True,
            )

    manifest = {
        "fingerprint": bundle.fingerprint.to_dict(),
        "zha_config": asdict(zha_config),
        "training_config": asdict(train_config),
        "trainable_parameters": bundle.trainable_parameter_count(),
        "tokens_per_update": tokens_per_update,
        "microbatch_size": microbatch_size,
        "seed": seed,
        "resumed_from": str(resume_path) if resume_path is not None else None,
        "parity_check": parity_result,
        "hardware": _hardware_info(input_device),
        "extra": manifest_extra or {},
    }
    _write_json_atomic(manifest, manifest_path)

    initial_val_loss: float | None = None
    last_val_loss: float | None = None
    ran_steps = 0

    if trainer.completed_steps < train_config.steps and val_microbatches:
        val_metrics = evaluate_heldout(adapter, model, trainer, val_microbatches)
        val_loss, val_levels = _summarize_multilayer_metrics(val_metrics, zha_config.depth)
        initial_val_loss = val_loss
        last_val_loss = val_loss
        _append_jsonl(
            {
                "event": "eval",
                "step": trainer.completed_steps,
                "cumulative_tokens": cumulative_tokens,
                "mean_loss": val_loss,
                "per_level_mean_loss": val_levels,
            },
            metrics_path,
        )
        if verbose:
            print(
                f"[eval step={trainer.completed_steps}] mean_kl={val_loss:.5f} per_level={val_levels}",
                flush=True,
            )

    while trainer.completed_steps < train_config.steps:
        if input_device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(input_device)
        t0 = time.perf_counter()
        microbatches, valid_tokens, source_counts = collect_update_microbatches(
            train_stream,
            tokens_per_update=tokens_per_update,
            microbatch_size=microbatch_size,
            pad_token_id=pad_token_id,
            device=input_device,
        )
        metrics = adapter.distill_step(model, trainer, microbatches)
        if input_device.type == "cuda":
            torch.cuda.synchronize(input_device)
        elapsed = max(time.perf_counter() - t0, 1e-9)

        step = trainer.completed_steps
        ran_steps += 1
        cumulative_tokens += valid_tokens
        step_loss, step_levels = _summarize_multilayer_metrics(metrics, zha_config.depth)
        recent_losses.append(step_loss)
        recent_per_level.append(step_levels)
        if len(recent_losses) > 100:
            recent_losses = recent_losses[-100:]
            recent_per_level = recent_per_level[-100:]

        peak_vram_gb = (
            round(torch.cuda.max_memory_allocated(input_device) / (1024 ** 3), 3)
            if input_device.type == "cuda"
            else 0.0
        )
        lr = float(trainer.optimizer.param_groups[0]["lr"])
        record = {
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
            "tokens_per_sec": round(valid_tokens / elapsed, 1),
            "peak_vram_gb": peak_vram_gb,
        }
        _append_jsonl(record, metrics_path)
        if verbose:
            print(
                f"[step {step:4d}/{train_config.steps}] kl={step_loss:.5f} lr={lr:.5g} "
                f"tok={valid_tokens} ({valid_tokens / elapsed:.0f} tok/s) vram={peak_vram_gb:.2f}GB",
                flush=True,
            )

        if eval_every > 0 and step % eval_every == 0 and step < train_config.steps and val_microbatches:
            val_metrics = evaluate_heldout(adapter, model, trainer, val_microbatches)
            val_loss, val_levels = _summarize_multilayer_metrics(val_metrics, zha_config.depth)
            last_val_loss = val_loss
            _append_jsonl(
                {
                    "event": "eval",
                    "step": step,
                    "cumulative_tokens": cumulative_tokens,
                    "mean_loss": val_loss,
                    "per_level_mean_loss": val_levels,
                },
                metrics_path,
            )
            if verbose:
                print(
                    f"[eval step={step}] mean_kl={val_loss:.5f} per_level={val_levels}",
                    flush=True,
                )

        if save_every > 0 and (step % save_every == 0 or step == train_config.steps):
            data_state = {
                "stream": train_stream.state_dict(),
                "cumulative_tokens": cumulative_tokens,
                "recent_losses": recent_losses,
                "recent_per_level": recent_per_level,
            }
            trainer.save_checkpoint(latest_ckpt, data_state=data_state)
            bundle.save(
                out_dir / f"router_step_{step:05d}.pt",
                metadata={"step": step, "cumulative_tokens": cumulative_tokens, "train_kl": step_loss},
            )

    if ran_steps > 0 and val_microbatches:
        val_metrics = evaluate_heldout(adapter, model, trainer, val_microbatches)
        val_loss, val_levels = _summarize_multilayer_metrics(val_metrics, zha_config.depth)
        last_val_loss = val_loss
        _append_jsonl(
            {
                "event": "eval_final",
                "step": trainer.completed_steps,
                "cumulative_tokens": cumulative_tokens,
                "mean_loss": val_loss,
                "per_level_mean_loss": val_levels,
            },
            metrics_path,
        )
        if verbose:
            print(
                f"[eval final step={trainer.completed_steps}] mean_kl={val_loss:.5f} per_level={val_levels}",
                flush=True,
            )

    # Paper Appendix B-A reports final training KL averaged over the last 100 steps.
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
    parser.add_argument("--model-id", default=DEFAULT_QWEN3_MODEL_ID, help="HuggingFace model ID or local path.")
    parser.add_argument(
        "--preset",
        default=DEFAULT_QWEN3_PRESET,
        choices=("qwen3_4b_wide", "qwen3_4b_deep", "qwen3_8b_wide", "qwen3_8b_deep"),
        help="ZHA tree geometry preset.",
    )
    parser.add_argument(
        "--mode",
        default="pilot",
        choices=tuple(RUN_MODES),
        help="Run scale preset: smoke (2K/5 steps), pilot (8K/100 steps), or paper (32K/1900 steps).",
    )
    parser.add_argument(
        "--mixture",
        default="paper_midtrain",
        choices=("paper_midtrain", "fineweb_pg19", "synthetic"),
        help="Data mixture: paper_midtrain (FineWeb-Edu+PG19+OpenMathReasoning+rStar-Coder), fineweb_pg19, or synthetic.",
    )
    parser.add_argument("--output-dir", required=True, help="Directory for checkpoints, manifest, and metrics.")
    parser.add_argument("--resume", default=None, help="Path to a trainer checkpoint to resume from.")

    # Optional overrides over --mode defaults.
    parser.add_argument("--max-seq-len", type=int, default=None)
    parser.add_argument("--min-seq-len", type=int, default=None)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--tokens-per-update", type=int, default=None)
    parser.add_argument("--microbatch-size", type=int, default=1)
    parser.add_argument("--warmup-steps", type=int, default=None)
    parser.add_argument("--lr", type=float, default=0.032)
    parser.add_argument("--decay-fraction", type=float, default=0.2)
    parser.add_argument("--final-lr-ratio", type=float, default=0.01)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--query-tile-size", type=int, default=64)
    parser.add_argument("--key-tile-size", type=int, default=2048)
    parser.add_argument("--node-tile-size", type=int, default=256)
    parser.add_argument("--eval-every", type=int, default=None)
    parser.add_argument("--eval-tokens", type=int, default=None)
    parser.add_argument("--save-every", type=int, default=None)
    parser.add_argument("--init-tokens", type=int, default=None)
    parser.add_argument("--shuffle-buffer", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)

    # Backbone loading & formatting controls.
    parser.add_argument("--dtype", default="bf16", choices=("bf16", "fp16", "fp32", "fp64"))
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--attn-implementation", default="sdpa", choices=("sdpa", "flash_attention_2", "eager"))
    parser.add_argument(
        "--keep-think-tags",
        action="store_true",
        help="Preserve <think>...</think> blocks in math/code traces (off by default for non-thinking 4B-2507).",
    )
    parser.add_argument("--skip-parity-check", action="store_true")
    parser.add_argument("--parity-max-kl", type=float, default=1e-3)
    return parser

def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.resume is not None and not Path(args.resume).is_file():
        parser.error(f"--resume checkpoint does not exist: {args.resume}")

    defaults = RUN_MODES[args.mode]
    max_seq_len = args.max_seq_len if args.max_seq_len is not None else defaults["max_seq_len"]
    steps = args.steps if args.steps is not None else defaults["steps"]
    tokens_per_update = (
        args.tokens_per_update if args.tokens_per_update is not None else defaults["tokens_per_update"]
    )
    warmup_steps = args.warmup_steps if args.warmup_steps is not None else defaults["warmup_steps"]
    eval_every = args.eval_every if args.eval_every is not None else defaults["eval_every"]
    eval_tokens = args.eval_tokens if args.eval_tokens is not None else defaults["eval_tokens"]
    save_every = args.save_every if args.save_every is not None else defaults["save_every"]
    init_tokens = args.init_tokens if args.init_tokens is not None else defaults["init_tokens"]

    zha_config = get_qwen3_preset(args.preset)
    min_eligible = zha_config.chunk_size + 2
    min_seq_len = args.min_seq_len if args.min_seq_len is not None else max(min_eligible, min(512, max_seq_len))
    if min_seq_len < min_eligible:
        parser.error(f"--min-seq-len must be >= {min_eligible} for chunk_size={zha_config.chunk_size}")
    if min_seq_len > max_seq_len:
        parser.error("--min-seq-len cannot exceed --max-seq-len")

    train_config = TrainingConfig(
        steps=steps,
        warmup_steps=warmup_steps,
        learning_rate=args.lr,
        decay_fraction=args.decay_fraction,
        final_lr_ratio=args.final_lr_ratio,
        grad_clip=args.grad_clip,
        query_tile_size=args.query_tile_size,
        key_tile_size=args.key_tile_size,
        node_tile_size=args.node_tile_size,
    )

    adapter = Qwen3Adapter()
    model = adapter.load_pretrained(
        args.model_id,
        dtype=_parse_dtype(args.dtype),
        device_map=args.device_map,
        attn_implementation=args.attn_implementation,
    )
    input_device = _model_input_device(model)

    if args.mixture == "synthetic":
        vocab_size = int(getattr(model.config, "vocab_size", 151_936))
        pad_token_id = int(getattr(model.config, "eos_token_id", 0) or 0)
        train_stream: TokenWeightedMixtureStream | SyntheticDocumentStream = SyntheticDocumentStream(
            vocab_size=vocab_size,
            max_seq_len=max_seq_len,
            min_seq_len=min_seq_len,
            seed=args.seed,
        )
        val_stream: TokenWeightedMixtureStream | SyntheticDocumentStream = SyntheticDocumentStream(
            vocab_size=vocab_size,
            max_seq_len=max_seq_len,
            min_seq_len=min_seq_len,
            seed=args.seed + 100_003,
        )
        mixture_meta: dict[str, Any] = {"name": "synthetic"}
    else:
        tokenizer = adapter.load_tokenizer(args.model_id)
        pad_token_id = int(
            tokenizer.pad_token_id
            if tokenizer.pad_token_id is not None
            else (tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0)
        )
        sources = get_mixture_sources(args.mixture)
        train_stream = TokenWeightedMixtureStream(
            sources,
            split="train",
            tokenizer=tokenizer,
            max_seq_len=max_seq_len,
            min_seq_len=min_seq_len,
            strip_think_tags=not args.keep_think_tags,
            seed=args.seed,
            shuffle_buffer=args.shuffle_buffer,
        )
        val_stream = TokenWeightedMixtureStream(
            sources,
            split="validation",
            tokenizer=tokenizer,
            max_seq_len=max_seq_len,
            min_seq_len=min_seq_len,
            strip_think_tags=not args.keep_think_tags,
            seed=args.seed + 100_003,
            shuffle_buffer=0,
        )
        mixture_meta = {
            "name": args.mixture,
            "strip_think_tags": not args.keep_think_tags,
            "sources": describe_sources(sources),
        }

    val_microbatches, val_tokens, val_source_counts = collect_update_microbatches(
        val_stream,
        tokens_per_update=eval_tokens,
        microbatch_size=args.microbatch_size,
        pad_token_id=pad_token_id,
        device=input_device,
    )
    print(f"[val set] prepared {len(val_microbatches)} microbatches ({val_tokens} tokens, {val_source_counts})", flush=True)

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
        pad_token_id=pad_token_id,
        seed=args.seed,
        init_tokens=init_tokens,
        eval_every=eval_every,
        save_every=save_every,
        resume_path=args.resume,
        skip_parity_check=args.skip_parity_check,
        parity_max_kl=args.parity_max_kl,
        manifest_extra={
            "model_id": args.model_id,
            "preset": args.preset,
            "mode": args.mode,
            "max_seq_len": max_seq_len,
            "min_seq_len": min_seq_len,
            "mixture": mixture_meta,
            "val_tokens": val_tokens,
            "val_source_tokens": val_source_counts,
        },
    )

if __name__ == "__main__":
    main()
