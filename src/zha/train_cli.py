"""Token-budgeted capture loading and command-line orchestration."""

import argparse
import hashlib
import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import torch

from .config import TrainingConfig, ZHAConfig
from .module import ZHA
from .train import AttentionBatch, DistillationMetrics, ReferenceTrainer, eligibility_counts

@dataclass(frozen=True)
class Capture:
    path: Path
    lengths: tuple[int, ...]
    query_heads: int

    @property
    def tokens(self) -> int:
        return sum(self.lengths)

@dataclass(frozen=True)
class Manifest:
    model_revision: str
    layer: str
    captures: tuple[Capture, ...]
    fingerprint: str

def _read_manifest(path: Path) -> Manifest:
    raw = path.read_bytes()
    data = json.loads(raw)
    model_revision, layer = data["model_revision"], data["layer"]
    if not all(isinstance(value, str) and value.strip() for value in (model_revision, layer)):
        raise ValueError("model_revision and layer must be nonempty strings")
    captures = []
    for entry in data["captures"]:
        lengths, heads = tuple(entry["valid_lengths"]), entry["query_heads"]
        if not lengths or any(type(length) is not int or length < 0 for length in lengths):
            raise ValueError("valid_lengths must contain one nonnegative integer per row")
        if type(heads) is not int or heads < 1:
            raise ValueError("query_heads must be a positive integer")
        captures.append(Capture((path.parent / entry["path"]).resolve(), lengths, heads))
    if not captures or not any(capture.tokens for capture in captures):
        raise ValueError("capture manifest must include valid tokens")
    fingerprint = hashlib.sha256(str(path.resolve()).encode() + b"\0" + raw).hexdigest()
    return Manifest(model_revision, layer, tuple(captures), fingerprint)

def _read_capture(capture: Capture) -> AttentionBatch:
    batch = AttentionBatch(**torch.load(capture.path, map_location="cpu", weights_only=True))
    if batch.positions is not None:
        raise ValueError(
            f"capture {capture.path} includes positions; the CLI only supports unrotated "
            "scaled dot-product captures (use ReferenceTrainer with rotate_queries for RoPE)"
        )
    q = batch.queries
    if q.ndim != 4 or q.shape[1] != capture.query_heads or q.shape[0] != len(capture.lengths):
        raise ValueError(f"capture shape does not match manifest for {capture.path}")
    lengths = batch.lengths
    if lengths is None:
        lengths = torch.full((q.shape[0],), q.shape[2], dtype=torch.long)
    if lengths.shape != (q.shape[0],) or lengths.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"invalid capture lengths for {capture.path}")
    if tuple(lengths.tolist()) != capture.lengths or max(capture.lengths) > q.shape[2]:
        raise ValueError(f"capture lengths do not match manifest for {capture.path}")
    return batch

def _has_eligible_queries(captures: tuple[Capture, ...], chunk_size: int) -> bool:
    return any(length > chunk_size + 1 for capture in captures for length in capture.lengths)

def _plan_update(
    captures: tuple[Capture, ...], cursor: int, limit: int, token_target: int, chunk_size: int,
) -> tuple[list[Capture], int, int, bool]:
    selected = []
    tokens = 0
    has_eligible = False
    while cursor < limit and (tokens < token_target or not has_eligible):
        capture = captures[cursor % len(captures)]
        selected.append(capture)
        tokens += capture.tokens
        has_eligible = has_eligible or any(length > chunk_size + 1 for length in capture.lengths)
        cursor += 1
    return selected, cursor, tokens, has_eligible

def _batches(
    captures: list[Capture] | tuple[Capture, ...], active: list[Capture] | None = None,
) -> Iterator[AttentionBatch]:
    for capture in captures:
        if active is not None:
            active[:] = [capture]
        yield _read_capture(capture)

def _log(split: str, step: int, metrics: DistillationMetrics, tokens: int, cumulative: int) -> None:
    per_level = [
        loss if count else None for loss, count in zip(metrics.per_level.tolist(), metrics.counts, strict=True)
    ]
    print(json.dumps({
        "step": step, "split": split, "kl": metrics.loss.item(), "per_level": per_level,
        "eligible": metrics.counts, "valid_tokens": tokens, "cumulative_train_tokens": cumulative,
    }, allow_nan=False), flush=True)

def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train ZHA references from precomputed Q/K captures.")
    parser.add_argument("--train", type=Path, required=True, help="Training capture JSON manifest")
    parser.add_argument("--validation", type=Path, help="Held-out capture JSON manifest")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--tokens-per-update", type=int, default=524288)
    parser.add_argument("--chunk-size", type=int, default=256)
    parser.add_argument("--depth", type=int, default=1)
    parser.add_argument("--references", type=int, default=16)
    parser.add_argument("--query-tile-size", type=int, default=64)
    parser.add_argument("--key-tile-size", type=int, default=2048)
    parser.add_argument("--node-tile-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if args.epochs < 1 or args.tokens_per_update < 1:
        parser.error("--epochs and --tokens-per-update must be positive")
    if args.checkpoint.exists() and not args.resume:
        parser.error("checkpoint already exists; pass --resume to continue it")
    if args.resume and not args.checkpoint.is_file():
        parser.error(f"checkpoint does not exist for --resume: {args.checkpoint}")

    train = _read_manifest(args.train)
    validation = _read_manifest(args.validation) if args.validation else None
    if validation and (validation.model_revision, validation.layer) != (train.model_revision, train.layer):
        parser.error("training and validation captures must come from the same model revision and layer")
    schedule = TrainingConfig(
        steps=args.steps, warmup_steps=min(20, args.steps - int(0.2 * args.steps)),
        query_tile_size=args.query_tile_size, key_tile_size=args.key_tile_size, node_tile_size=args.node_tile_size,
    )
    geometry = ZHAConfig(chunk_size=args.chunk_size, depth=args.depth, num_references=args.references)
    if not _has_eligible_queries(train.captures, geometry.chunk_size):
        parser.error("training manifest has no documents with eligible queries (length > chunk_size + 1)")
    if validation and not _has_eligible_queries(validation.captures, geometry.chunk_size):
        parser.error("validation manifest has no documents with eligible queries (length > chunk_size + 1)")
    first = _read_capture(train.captures[0])
    if first.keys.ndim != 4:
        parser.error("capture keys must have shape [B,Hkv,T,D]")
    torch.manual_seed(args.seed)
    router = ZHA(geometry, kv_heads=first.keys.shape[1], head_dim=first.keys.shape[-1], device=args.device)
    del first
    trainer = ReferenceTrainer(router, schedule)
    identity = {
        "manifest": train.fingerprint, "model_revision": train.model_revision, "layer": train.layer,
        "epochs": args.epochs, "tokens_per_update": args.tokens_per_update,
    }
    cursor = cumulative = 0
    limit = len(train.captures) * args.epochs
    if args.resume:
        state = trainer.load_checkpoint(args.checkpoint)
        if state is None or state.get("source") != identity:
            parser.error("training manifest and token budget must match the checkpoint")
        cursor, cumulative = state["cursor"], state["cumulative_train_tokens"]
        if not 0 <= cursor <= limit or cumulative < 0:
            parser.error("invalid training cursor or token count in checkpoint")

    def validate() -> None:
        active: list[Capture] = []
        try:
            metrics = trainer.evaluate(_batches(validation.captures, active))
        except ValueError as error:
            if active and "must be finite" in str(error):
                raise ValueError(f"nonfinite validation loss in capture {active[0].path}") from error
            raise
        _log("validation", trainer.completed_steps, metrics, sum(capture.tokens for capture in validation.captures), cumulative)

    def next_plan() -> tuple[list[Capture], int, int] | None:
        if trainer.completed_steps >= schedule.steps or cursor >= limit:
            return None
        selected, next_cursor, tokens, has_eligible = _plan_update(
            train.captures, cursor, limit, args.tokens_per_update, geometry.chunk_size,
        )
        return (selected, next_cursor, tokens) if has_eligible else None

    plan = next_plan()
    if validation and plan is not None:
        validate()
    ran_steps = False
    while plan is not None:
        selected, cursor, tokens = plan
        counts = eligibility_counts(
            ((length, capture.query_heads) for capture in selected for length in capture.lengths), geometry,
        )
        active: list[Capture] = []
        try:
            metrics = trainer.step(_batches(selected, active), eligible_counts=counts)
        except ValueError as error:
            if active and "must be finite" in str(error):
                raise ValueError(f"nonfinite training loss in capture {active[0].path}") from error
            raise
        cumulative += tokens
        trainer.save_checkpoint(
            args.checkpoint,
            data_state={"cursor": cursor, "source": identity, "cumulative_train_tokens": cumulative},
        )
        _log("train", trainer.completed_steps, metrics, tokens, cumulative)
        ran_steps = True
        plan = next_plan()
    if validation and ran_steps:
        validate()

if __name__ == "__main__":
    main()
