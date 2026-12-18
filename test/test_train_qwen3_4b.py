"""Tests for the paper-correlated mid-training data pipeline and Qwen3-4B training runner."""

import json
from pathlib import Path
from typing import Any

import pytest
import torch

from adapters import Qwen3Adapter, RouterBundle
from examples.data import (
    DEFAULT_MIDTRAINING_SOURCES,
    DatasetSource,
    SyntheticDocumentStream,
    TokenWeightedMixtureStream,
    collect_update_microbatches,
    format_example,
    is_holdout_document,
    iter_document_windows,
    strip_thinking_blocks,
)
from examples.train_qwen3_4b import RUN_MODES, build_arg_parser, run_training
from test.test_qwen3_adapter import _build_tiny_qwen3
from zha.config import TrainingConfig, ZHAConfig

class _WordTokenizer:
    """Minimal deterministic whitespace tokenizer for offline pipeline tests."""

    chat_template = "dummy"

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = False,
    ) -> str:
        del tokenize, add_generation_prompt
        return " ".join(f"{m['role']}: {m['content']}" for m in messages)

    def __call__(self, text: str, **kwargs: Any) -> dict[str, list[int]]:
        del kwargs
        tokens = [1 + (sum(ord(c) for c in word) % 60) for word in text.split()]
        return {"input_ids": tokens}

def test_default_midtraining_mixture_and_formatting() -> None:
    sources = DEFAULT_MIDTRAINING_SOURCES
    assert pytest.approx(sum(s.weight for s in sources)) == 1.0
    assert {s.name for s in sources} == {"fineweb_edu", "pg19", "openmath", "rstar_coder"}

    assert strip_thinking_blocks("<think>scratch work</think>\nFinal answer: 42") == "Final answer: 42"
    assert strip_thinking_blocks("<think>only thoughts</think>") == "only thoughts"

    tok = _WordTokenizer()
    math_src = next(s for s in sources if s.name == "openmath")
    code_src = next(s for s in sources if s.name == "rstar_coder")

    math_text = format_example(
        {"problem": "Compute 2+2", "generated_solution": "<think>2+2=4</think>4"},
        math_src,
        strip_think_tags=True,
        tokenizer=tok,
    )
    assert "<think>" not in math_text
    assert "Compute 2+2" in math_text and "4" in math_text

    math_raw = format_example(
        {"problem": "Compute 2+2", "generated_solution": "<think>2+2=4</think>4"},
        math_src,
        strip_think_tags=False,
        tokenizer=None,
    )
    assert "<think>2+2=4</think>" in math_raw
    assert math_raw.startswith("Problem:")

    code_text = format_example(
        {"question": "Write add(a, b)", "response": "<think>plan</think>def add(a, b): return a + b"},
        code_src,
        strip_think_tags=True,
        tokenizer=tok,
    )
    assert "def add(a, b)" in code_text and "<think>" not in code_text

def test_token_weighted_mixture_balance_disjoint_split_and_exact_resume() -> None:
    tok = _WordTokenizer()
    short_src = DatasetSource(
        name="short_web",
        repo_id="local/web",
        config_name=None,
        train_split="train",
        val_split=None,
        weight=0.5,
        format_kind="text",
        val_hash_mod=5,
        val_hash_bucket=0,
    )
    long_src = DatasetSource(
        name="long_books",
        repo_id="local/books",
        config_name=None,
        train_split="train",
        val_split="validation",
        weight=0.5,
        format_kind="text",
    )

    short_docs = [{"text": " ".join(f"w{i}_{j}" for j in range(10))} for i in range(120)]
    long_train_docs = [{"text": " ".join(f"b{i}_{j}" for j in range(55))} for i in range(20)]
    long_val_docs = [{"text": " ".join(f"v{i}_{j}" for j in range(40))} for i in range(5)]

    def factory(source: DatasetSource, split: str, seed: int, shuffle_buffer: int):
        del seed, shuffle_buffer
        if source.name == "short_web":
            return short_docs
        return long_val_docs if split == "validation" else long_train_docs

    # Verify hash-split train and validation documents are strictly disjoint.
    train_hashes = {d["text"] for d in short_docs if not is_holdout_document(d["text"], short_src)}
    val_hashes = {d["text"] for d in short_docs if is_holdout_document(d["text"], short_src)}
    assert train_hashes and val_hashes and train_hashes.isdisjoint(val_hashes)

    stream = TokenWeightedMixtureStream(
        (short_src, long_src),
        split="train",
        tokenizer=tok,
        max_seq_len=20,
        min_seq_len=6,
        stream_factory=factory,
    )

    first_half = [stream.next_window() for _ in range(12)]
    saved_state = stream.state_dict()
    second_half = [stream.next_window() for _ in range(12)]

    # Token balance should stay close to 50/50 despite 5.5x longer book documents.
    total_tokens = sum(stream.emitted_tokens.values())
    short_share = stream.emitted_tokens["short_web"] / total_tokens
    assert 0.40 <= short_share <= 0.60

    # Exact resume across split multi-window book documents.
    resumed = TokenWeightedMixtureStream(
        (short_src, long_src),
        split="train",
        tokenizer=tok,
        max_seq_len=20,
        min_seq_len=6,
        stream_factory=factory,
    )
    resumed.load_state_dict(saved_state)
    resumed_second_half = [resumed.next_window() for _ in range(12)]
    assert resumed_second_half == second_half
    assert first_half != second_half

def test_windowing_and_microbatch_bucketing() -> None:
    windows = list(iter_document_windows(list(range(25)), max_seq_len=10, min_seq_len=6))
    assert windows == [list(range(10)), list(range(10, 20))]

    stream = SyntheticDocumentStream(vocab_size=64, max_seq_len=16, min_seq_len=8, seed=7)
    batches, valid_tokens, source_counts = collect_update_microbatches(
        stream,
        tokens_per_update=40,
        microbatch_size=2,
        pad_token_id=0,
        device="cpu",
    )
    assert valid_tokens >= 40
    assert source_counts == {"synthetic": valid_tokens}
    counted = 0
    for batch in batches:
        ids = batch["input_ids"]
        mask = batch["attention_mask"]
        assert ids.ndim == 2
        if mask is not None:
            counted += int(mask.sum().item())
        else:
            counted += int(ids.numel())
    assert counted == valid_tokens

    budget_stream = SyntheticDocumentStream(vocab_size=64, max_seq_len=16, min_seq_len=4, seed=13)
    budget_batches, budget_tokens, _ = collect_update_microbatches(
        budget_stream,
        tokens_per_update=64,
        microbatch_size=1,
        max_tokens_per_microbatch=24,
        pad_token_id=0,
        device="cpu",
    )
    assert budget_tokens >= 64
    assert any(batch["input_ids"].shape[0] > 1 for batch in budget_batches)
    for batch in budget_batches:
        ids = batch["input_ids"]
        if ids.shape[0] > 1:
            assert ids.numel() <= 24
        if batch["lengths"] is not None:
            assert batch["lengths"].device.type == "cpu"
            assert batch["attention_mask"] is not None
            assert torch.equal(batch["lengths"], batch["attention_mask"].sum(dim=1))

    # The 1.5x max-length-ratio cap prevents pairing very short docs into a long microbatch.
    class _FixedStream:
        def __init__(self, lens: list[int]) -> None:
            self._it = iter([("s", [1] * n) for n in lens])

        def next_window(self) -> tuple[str, list[int]]:
            return next(self._it)

    ratio_batches, _, _ = collect_update_microbatches(
        _FixedStream([100, 80, 30]),  # type: ignore[arg-type]
        tokens_per_update=210,
        microbatch_size=1,
        max_tokens_per_microbatch=1000,
        pad_token_id=0,
        device="cpu",
    )
    assert [tuple(b["input_ids"].shape) for b in ratio_batches] == [(2, 100), (1, 30)]

def test_paper_mode_defaults_match_table_ii() -> None:
    paper = RUN_MODES["paper"]
    assert paper["max_seq_len"] == 32_768
    assert paper["steps"] == 1900
    assert paper["tokens_per_update"] == 524_288
    assert paper["warmup_steps"] == 20

    args = build_arg_parser().parse_args(["--mode", "paper", "--output-dir", "runs/test"])
    assert args.model_id == "Qwen/Qwen3-4B-Instruct-2507"
    assert args.preset == "qwen3_4b_wide"
    assert args.mixture == "paper_midtrain"
    assert args.lr == 0.032
    custom = build_arg_parser().parse_args([
        "--output-dir", "runs/test",
        "--max-tokens-per-microbatch", "16384",
        "--query-tile-size", "128",
        "--key-tile-size", "2048",
        "--node-tile-size", "128",
    ])
    assert (custom.max_tokens_per_microbatch, custom.query_tile_size, custom.key_tile_size, custom.node_tile_size) == (
        16384, 128, 2048, 128,
    )

def test_run_training_end_to_end_and_exact_resume(tmp_path: Path) -> None:
    model = _build_tiny_qwen3(seed=11, dtype=torch.float64)
    adapter = Qwen3Adapter()
    zha_cfg = ZHAConfig(chunk_size=2, depth=2, num_references=4, p=0.95)
    train_cfg = TrainingConfig(steps=4, warmup_steps=1, learning_rate=0.08, grad_clip=1.0)

    val_stream = SyntheticDocumentStream(vocab_size=model.config.vocab_size, max_seq_len=14, min_seq_len=10, seed=99)
    val_batches, _, _ = collect_update_microbatches(
        val_stream,
        tokens_per_update=24,
        microbatch_size=2,
        pad_token_id=0,
        device="cpu",
    )
    init_ids = torch.randint(0, model.config.vocab_size, (1, 14))

    # 1) Uninterrupted 4-step run.
    full_dir = tmp_path / "full"
    full_stream = SyntheticDocumentStream(vocab_size=model.config.vocab_size, max_seq_len=14, min_seq_len=10, seed=1)
    full_summary = run_training(
        model=model,
        adapter=adapter,
        zha_config=zha_cfg,
        train_config=train_cfg,
        train_stream=full_stream,
        val_microbatches=val_batches,
        output_dir=full_dir,
        tokens_per_update=24,
        microbatch_size=2,
        seed=42,
        init_tokens=14,
        init_input_ids=init_ids,
        eval_every=2,
        save_every=2,
        ref_dtype=torch.float64,
        verbose=False,
    )
    assert full_summary["completed_steps"] == 4
    assert full_summary["parity_check"]["mean_kl"] < 1e-10
    assert full_summary["final_val_kl"] < full_summary["initial_val_kl"]

    manifest = json.loads((full_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["trainable_parameters"] == 2 * 2 * 4 * 8
    events = [json.loads(line) for line in (full_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [e["event"] for e in events] == ["eval", "train", "train", "eval", "train", "train", "eval_final"]
    train_events = [e for e in events if e["event"] == "train"]
    assert all({"data_seconds", "backbone_seconds", "zha_seconds"} <= e.keys() for e in train_events)

    loaded_full = RouterBundle.load(
        full_dir / "router_final.pt",
        expected_fingerprint=adapter.fingerprint(model),
    )

    # 2) Interrupted after 2 steps, then resumed for steps 3..4.
    part_dir = tmp_path / "part"

    class _StopAfterNStream:
        def __init__(self, inner: SyntheticDocumentStream, limit_windows: int) -> None:
            self.inner = inner
            self.limit = limit_windows

        def next_window(self) -> tuple[str, list[int]]:
            if self.inner.counter >= self.limit:
                raise StopIteration("simulated preemption")
            return self.inner.next_window()

        def state_dict(self) -> dict[str, Any]:
            return self.inner.state_dict()

        def load_state_dict(self, state: dict[str, Any]) -> None:
            self.inner.load_state_dict(state)

    probe_stream = SyntheticDocumentStream(vocab_size=model.config.vocab_size, max_seq_len=14, min_seq_len=10, seed=1)
    collect_update_microbatches(probe_stream, tokens_per_update=24, microbatch_size=2, pad_token_id=0, device="cpu")
    collect_update_microbatches(probe_stream, tokens_per_update=24, microbatch_size=2, pad_token_id=0, device="cpu")
    windows_for_two_steps = probe_stream.counter

    preempted_stream = _StopAfterNStream(
        SyntheticDocumentStream(vocab_size=model.config.vocab_size, max_seq_len=14, min_seq_len=10, seed=1),
        windows_for_two_steps,
    )
    with pytest.raises(StopIteration, match="no document windows remaining"):
        run_training(
            model=model,
            adapter=adapter,
            zha_config=zha_cfg,
            train_config=train_cfg,
            train_stream=preempted_stream,
            val_microbatches=val_batches,
            output_dir=part_dir,
            tokens_per_update=24,
            microbatch_size=2,
            seed=42,
            init_tokens=14,
            init_input_ids=init_ids,
            eval_every=2,
            save_every=2,
            ref_dtype=torch.float64,
            verbose=False,
        )

    resumed_stream = SyntheticDocumentStream(vocab_size=model.config.vocab_size, max_seq_len=14, min_seq_len=10, seed=1)
    resumed_summary = run_training(
        model=model,
        adapter=adapter,
        zha_config=zha_cfg,
        train_config=train_cfg,
        train_stream=resumed_stream,
        val_microbatches=val_batches,
        output_dir=part_dir,
        tokens_per_update=24,
        microbatch_size=2,
        seed=42,
        init_tokens=14,
        init_input_ids=init_ids,
        eval_every=2,
        save_every=2,
        resume_path=part_dir / "trainer_latest.pt",
        ref_dtype=torch.float64,
        verbose=False,
    )
    assert resumed_summary["completed_steps"] == 4
    assert resumed_summary["cumulative_tokens"] == full_summary["cumulative_tokens"]
    assert pytest.approx(resumed_summary["final_val_kl"], rel=1e-10, abs=1e-12) == full_summary["final_val_kl"]

    loaded_resumed = RouterBundle.load(
        part_dir / "router_final.pt",
        expected_fingerprint=adapter.fingerprint(model),
    )
    for idx in loaded_full.layer_indices:
        torch.testing.assert_close(
            loaded_resumed.router_for(idx).reference_queries,
            loaded_full.router_for(idx).reference_queries,
            atol=1e-12,
            rtol=1e-10,
        )

    # 3) Resuming a completed run does not run extra steps or emit duplicate evals.
    before_lines = len((part_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines())
    noop_summary = run_training(
        model=model,
        adapter=adapter,
        zha_config=zha_cfg,
        train_config=train_cfg,
        train_stream=resumed_stream,
        val_microbatches=val_batches,
        output_dir=part_dir,
        tokens_per_update=24,
        microbatch_size=2,
        seed=42,
        init_tokens=14,
        init_input_ids=init_ids,
        eval_every=2,
        save_every=2,
        resume_path=part_dir / "trainer_latest.pt",
        skip_parity_check=True,
        ref_dtype=torch.float64,
        verbose=False,
    )
    after_lines = len((part_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines())
    assert noop_summary["completed_steps"] == 4
    assert after_lines == before_lines
