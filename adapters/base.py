"""Shared router bundle, request-owned KV/tree cache, and multi-layer trainer."""

from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import torch
from torch import Tensor, nn

from zha.config import TrainingConfig, ZHAConfig
from zha.module import ZHA
from zha.train import (
    AttentionBatch,
    DistillationMetrics,
    _counts,
    _document_groups,
    _measure,
    wsd_learning_rate,
)
from zha.tree import RotateQueries, TreeLevel, TreeState

try:
    from transformers.cache_utils import Cache as _HFCacheBase
except ImportError:
    class _HFCacheBase:
        """Fallback cache base when transformers is not installed."""

@dataclass(frozen=True)
class BackboneFingerprint:
    """Architectural identity used to reject mismatched router checkpoints."""

    model_type: str
    num_layers: int
    layer_indices: tuple[int, ...]
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    hidden_size: int | None = None
    rope_theta: float | None = None
    model_name_or_path: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.model_type, str) or not self.model_type:
            raise ValueError("model_type must be a non-empty string")
        for name in ("num_layers", "num_attention_heads", "num_key_value_heads", "head_dim"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.hidden_size is not None and (
            isinstance(self.hidden_size, bool) or not isinstance(self.hidden_size, int) or self.hidden_size < 1
        ):
            raise ValueError("hidden_size must be a positive integer when provided")
        if len(self.layer_indices) != self.num_layers or len(set(self.layer_indices)) != self.num_layers:
            raise ValueError("layer_indices must contain num_layers unique layer indices")
        if any(isinstance(i, bool) or not isinstance(i, int) or i < 0 for i in self.layer_indices):
            raise ValueError("layer_indices must contain nonnegative integers")
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError("num_attention_heads must be divisible by num_key_value_heads")
        if self.rope_theta is not None and (isinstance(self.rope_theta, bool) or self.rope_theta <= 0):
            raise ValueError("rope_theta must be positive when provided")

    def matches(self, other: "BackboneFingerprint") -> bool:
        return (
            self.model_type == other.model_type
            and self.num_layers == other.num_layers
            and self.layer_indices == other.layer_indices
            and self.num_attention_heads == other.num_attention_heads
            and self.num_key_value_heads == other.num_key_value_heads
            and self.head_dim == other.head_dim
            and self.hidden_size == other.hidden_size
            and self.rope_theta == other.rope_theta
        )

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["layer_indices"] = list(self.layer_indices)
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "BackboneFingerprint":
        return cls(
            model_type=data["model_type"],
            num_layers=data["num_layers"],
            layer_indices=tuple(data["layer_indices"]),
            num_attention_heads=data["num_attention_heads"],
            num_key_value_heads=data["num_key_value_heads"],
            head_dim=data["head_dim"],
            hidden_size=data.get("hidden_size"),
            rope_theta=data.get("rope_theta"),
            model_name_or_path=data.get("model_name_or_path"),
        )

def _atomic_save(payload: dict[str, Any], path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        torch.save(payload, tmp_path)
        os.replace(tmp_path, target)
    finally:
        tmp_path.unlink(missing_ok=True)

class RouterBundle(nn.Module):
    """Per-layer ZHA routers paired with backbone identity and atomic persistence."""

    def __init__(
        self,
        fingerprint: BackboneFingerprint,
        config: ZHAConfig,
        *,
        dtype: torch.dtype = torch.float32,
        devices: dict[int, torch.device | str] | torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self.fingerprint = fingerprint
        self.config = config
        self.routers = nn.ModuleDict()
        for layer_idx in fingerprint.layer_indices:
            layer_device = devices[layer_idx] if isinstance(devices, dict) else devices
            self.routers[str(layer_idx)] = ZHA(
                config,
                kv_heads=fingerprint.num_key_value_heads,
                head_dim=fingerprint.head_dim,
                device=layer_device,
                dtype=dtype,
            )

    @property
    def layer_indices(self) -> tuple[int, ...]:
        return self.fingerprint.layer_indices

    def router_for(self, layer_idx: int) -> ZHA:
        return self.routers[str(layer_idx)]

    def trainable_parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def _export_routers(self) -> dict[int, Tensor]:
        return {idx: self.router_for(idx).reference_queries.detach().cpu() for idx in self.layer_indices}

    def _apply_payload(self, payload: dict[str, Any]) -> None:
        if payload.get("version") != 1:
            raise ValueError("unsupported checkpoint version")
        saved_fp = BackboneFingerprint.from_dict(payload["fingerprint"])
        if not self.fingerprint.matches(saved_fp):
            raise ValueError(
                f"router checkpoint backbone {saved_fp.model_type} "
                f"(layers={saved_fp.num_layers}, kv_heads={saved_fp.num_key_value_heads}, "
                f"head_dim={saved_fp.head_dim}) does not match target backbone"
            )
        if payload["geometry"] != asdict(self.config):
            raise ValueError("checkpoint geometry does not match this RouterBundle")
        saved_routers = payload["routers"]
        for idx in self.layer_indices:
            if idx not in saved_routers:
                raise ValueError(f"checkpoint is missing layer {idx}")
            ref = self.router_for(idx).reference_queries
            if saved_routers[idx].shape != ref.shape or saved_routers[idx].dtype != ref.dtype:
                raise ValueError(f"layer {idx} reference shape/dtype does not match checkpoint")
        with torch.no_grad():
            for idx in self.layer_indices:
                ref = self.router_for(idx).reference_queries
                ref.copy_(saved_routers[idx].to(device=ref.device, dtype=ref.dtype))

    @torch.no_grad()
    def initialize_from_queries(self, layer_queries: dict[int, Tensor], *, seed: int = 0) -> None:
        """Seed references from L2-normalized pre-RoPE backbone queries per KV group."""
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise TypeError("seed must be an integer")
        num_q = self.fingerprint.num_attention_heads
        num_kv = self.fingerprint.num_key_value_heads
        head_dim = self.fingerprint.head_dim
        group_size = num_q // num_kv
        num_refs = self.config.num_references
        gen = torch.Generator(device="cpu").manual_seed(seed)

        for idx in self.layer_indices:
            if idx not in layer_queries:
                raise ValueError(f"missing pre-RoPE queries for layer {idx}")
            q = layer_queries[idx]
            if q.ndim != 4 or q.shape[1] != num_q or q.shape[-1] != head_dim:
                raise ValueError(f"layer {idx} queries must have shape [B, {num_q}, T, {head_dim}]")
            ref_param = self.router_for(idx).reference_queries
            grouped = q.detach().to(device="cpu", dtype=ref_param.dtype)
            grouped = grouped.reshape(q.shape[0], num_kv, group_size, q.shape[2], head_dim)
            grouped = grouped.permute(1, 0, 2, 3, 4).reshape(num_kv, -1, head_dim)
            pool_size = grouped.shape[1]
            if pool_size < 1:
                raise ValueError(f"layer {idx} query pool must be non-empty")

            sampled = torch.empty((num_kv, num_refs, head_dim), dtype=ref_param.dtype)
            for kv in range(num_kv):
                choice = (
                    torch.randperm(pool_size, generator=gen)[:num_refs]
                    if pool_size >= num_refs
                    else torch.randint(0, pool_size, (num_refs,), generator=gen)
                )
                vectors = grouped[kv, choice]
                sampled[kv] = vectors / vectors.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            ref_param.copy_(sampled.to(device=ref_param.device, dtype=ref_param.dtype))

    def save(self, path: str | Path, *, metadata: dict[str, Any] | None = None) -> None:
        """Atomically save router references together with backbone fingerprint."""
        _atomic_save(
            {
                "version": 1,
                "fingerprint": self.fingerprint.to_dict(),
                "geometry": asdict(self.config),
                "routers": self._export_routers(),
                "metadata": metadata,
            },
            path,
        )

    def load_into(self, path: str | Path) -> dict[str, Any] | None:
        """Load saved references into this bundle, rejecting backbone or geometry mismatches."""
        payload = torch.load(path, map_location="cpu", weights_only=True)
        self._apply_payload(payload)
        return payload.get("metadata")

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        expected_fingerprint: BackboneFingerprint | None = None,
        devices: dict[int, torch.device | str] | torch.device | str | None = None,
    ) -> "RouterBundle":
        """Load a RouterBundle from disk, optionally verifying backbone compatibility."""
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if payload.get("version") != 1:
            raise ValueError("unsupported checkpoint version")
        saved_fp = BackboneFingerprint.from_dict(payload["fingerprint"])
        if expected_fingerprint is not None and not expected_fingerprint.matches(saved_fp):
            raise ValueError("router checkpoint belongs to a different backbone")
        first_ref = payload["routers"][saved_fp.layer_indices[0]]
        bundle = cls(saved_fp, ZHAConfig(**payload["geometry"]), dtype=first_ref.dtype, devices=devices)
        bundle._apply_payload(payload)
        return bundle

def _map_tree_state(state: TreeState, fn: Callable[[Tensor], Tensor]) -> TreeState:
    def map_level(level: TreeLevel) -> TreeLevel:
        return TreeLevel(
            level=level.level,
            keys=fn(level.keys).clone(),
            biases=fn(level.biases).clone(),
            spans=level.spans.clone(),
            end_positions=fn(level.end_positions).clone(),
        )

    return TreeState(
        chunk_size=state.chunk_size,
        max_depth=state.max_depth,
        sequence_length=state.sequence_length,
        sink_index=state.sink_index,
        levels=tuple(map_level(level) for level in state.levels),
        pending=tuple(map_level(level) for level in state.pending),
    )

def reorder_tree_state(state: TreeState, indices: Tensor) -> TreeState:
    """Reorder a TreeState along its batch dimension without aliasing buffers."""
    return _map_tree_state(state, lambda t: t.index_select(0, indices.to(device=t.device, dtype=torch.long)))

def repeat_tree_state(state: TreeState, repeats: int) -> TreeState:
    """Repeat a TreeState along its batch dimension without aliasing buffers."""
    return _map_tree_state(state, lambda t: t.repeat_interleave(repeats, dim=0))

class ZHACache(_HFCacheBase):
    """Request-owned raw KV and per-layer ZHA tree cache."""

    is_compileable = False

    def __init__(self, layer_indices: tuple[int, ...]) -> None:
        self.layer_indices = layer_indices
        self.key_cache: dict[int, Tensor] = {}
        self.value_cache: dict[int, Tensor] = {}
        self.tree_cache: dict[int, TreeState] = {}
        self._seen_tokens = 0

    def __len__(self) -> int:
        return len(self.key_cache)

    def __bool__(self) -> bool:
        return True

    def reset(self) -> None:
        self.key_cache.clear()
        self.value_cache.clear()
        self.tree_cache.clear()
        self._seen_tokens = 0

    def get_seq_length(self, layer_idx: int | None = 0) -> int:
        idx = (self.layer_indices[0] if self.layer_indices else 0) if layer_idx is None else layer_idx
        return int(self.key_cache[idx].shape[2]) if idx in self.key_cache else 0

    def get_max_cache_shape(self) -> int | None:
        return None

    def get_mask_sizes(self, cache_position: Tensor, layer_idx: int) -> tuple[int, int]:
        return self.get_seq_length(layer_idx) + int(cache_position.shape[0]), 0

    def update(
        self,
        key_states: Tensor,
        value_states: Tensor,
        layer_idx: int,
        cache_kwargs: dict[str, Any] | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Append raw K/V once per forward call and return the full cache."""
        del cache_kwargs
        if layer_idx not in self.key_cache:
            self.key_cache[layer_idx] = key_states
            self.value_cache[layer_idx] = value_states
        else:
            self.key_cache[layer_idx] = torch.cat((self.key_cache[layer_idx], key_states), dim=2)
            self.value_cache[layer_idx] = torch.cat((self.value_cache[layer_idx], value_states), dim=2)
        if not self.layer_indices or layer_idx == self.layer_indices[0]:
            self._seen_tokens = int(self.key_cache[layer_idx].shape[2])
        return self.key_cache[layer_idx], self.value_cache[layer_idx]

    def update_tree(
        self,
        layer_idx: int,
        router: ZHA,
        new_keys: Tensor,
        positions: Tensor,
        *,
        rotate_queries: RotateQueries | None = None,
    ) -> TreeState:
        """Build or incrementally extend this layer's ZHA tree."""
        if layer_idx not in self.tree_cache:
            state = router.build_tree(new_keys, positions, rotate_queries=rotate_queries)
        else:
            state = self.tree_cache[layer_idx]
            for offset in range(new_keys.shape[2]):
                state = router.append_tree(
                    state,
                    new_keys[:, :, offset : offset + 1],
                    positions[..., offset : offset + 1],
                    rotate_queries=rotate_queries,
                )
        self.tree_cache[layer_idx] = state
        return state

    def batch_select_indices(self, indices: Tensor) -> None:
        for idx in list(self.key_cache):
            row_idx = indices.to(device=self.key_cache[idx].device, dtype=torch.long)
            self.key_cache[idx] = self.key_cache[idx].index_select(0, row_idx)
            self.value_cache[idx] = self.value_cache[idx].index_select(0, row_idx)
        for idx in list(self.tree_cache):
            self.tree_cache[idx] = reorder_tree_state(self.tree_cache[idx], indices)

    def batch_repeat_interleave(self, repeats: int) -> None:
        if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 1:
            raise ValueError("repeats must be a positive integer")
        for idx in list(self.key_cache):
            self.key_cache[idx] = self.key_cache[idx].repeat_interleave(repeats, dim=0)
            self.value_cache[idx] = self.value_cache[idx].repeat_interleave(repeats, dim=0)
        for idx in list(self.tree_cache):
            self.tree_cache[idx] = repeat_tree_state(self.tree_cache[idx], repeats)

    def crop(self, max_length: int) -> None:
        raise NotImplementedError("cache eviction and speculative rollback are not supported by ZHACache")

    def reorder_cache(self, beam_idx: Tensor) -> None:
        raise NotImplementedError("beam search is not supported by ZHACache")

@dataclass(frozen=True)
class MultiLayerMetrics:
    """Per-layer and layer-averaged distillation metrics for one optimizer update."""

    per_layer: dict[int, DistillationMetrics]

    @property
    def mean_loss(self) -> Tensor:
        losses = [m.loss.detach().to(device="cpu", dtype=torch.float64) for m in self.per_layer.values()]
        return torch.stack(losses).mean()

class MultiLayerReferenceTrainer:
    """Joint AdamW + WSD trainer for all layers in a RouterBundle (Paper Section III-B)."""

    def __init__(
        self,
        bundle: RouterBundle,
        config: TrainingConfig | None = None,
        *,
        rotate_queries: dict[int, RotateQueries | None] | RotateQueries | None = None,
    ) -> None:
        self.bundle = bundle
        self.config = config if config is not None else TrainingConfig()
        self.rotate_queries = rotate_queries
        self.completed_steps = 0
        self._in_step = False
        self._planned_counts: tuple[int, ...] | None = None
        self._layer_calls: dict[int, int] = {}
        self._step_sums: dict[int, Tensor] = {}
        self._step_counts: dict[int, tuple[int, ...]] = {}
        self.optimizer = torch.optim.AdamW(
            [bundle.router_for(i).reference_queries for i in bundle.layer_indices],
            lr=self.config.learning_rate,
            betas=(0.9, 0.95),
            eps=1e-15,
            weight_decay=0.0,
        )

    def _rotation_for(self, layer_idx: int) -> RotateQueries | None:
        return self.rotate_queries.get(layer_idx) if isinstance(self.rotate_queries, dict) else self.rotate_queries

    def begin_step(self, *, planned_counts: tuple[int, ...] | None = None) -> None:
        """Start an accumulation window for one joint optimizer update."""
        if self._in_step:
            raise RuntimeError("a training step is already in progress")
        if self.completed_steps >= self.config.steps:
            raise ValueError("training schedule is complete")
        if planned_counts is not None and (
            len(planned_counts) != self.bundle.config.depth
            or any(type(c) is not int or c < 0 for c in planned_counts)
            or not any(planned_counts)
        ):
            raise ValueError("planned_counts must give nonnegative integers with at least one eligible query")
        for idx in self.bundle.layer_indices:
            if not self.bundle.router_for(idx).reference_queries.requires_grad:
                raise ValueError(f"layer {idx} reference_queries must require gradients")
        self.optimizer.zero_grad(set_to_none=True)
        self._planned_counts = planned_counts
        self._layer_calls = {idx: 0 for idx in self.bundle.layer_indices}
        self._step_sums = {
            idx: self.bundle.router_for(idx).reference_queries.new_zeros(self.bundle.config.depth)
            for idx in self.bundle.layer_indices
        }
        self._step_counts = {idx: (0,) * self.bundle.config.depth for idx in self.bundle.layer_indices}
        self._in_step = True

    def abort_step(self) -> None:
        self.optimizer.zero_grad(set_to_none=True)
        self._planned_counts = None
        self._layer_calls.clear()
        self._step_sums.clear()
        self._step_counts.clear()
        self._in_step = False

    @torch.inference_mode(False)
    @torch.enable_grad()
    def accumulate_layer(
        self,
        layer_idx: int,
        batch: AttentionBatch,
        *,
        planned_counts: tuple[int, ...] | None = None,
        rotate_queries: RotateQueries | None = None,
    ) -> DistillationMetrics:
        """Run tiled KL backward for one layer on one microbatch and accumulate grads."""
        if not self._in_step:
            raise RuntimeError("call begin_step() before accumulate_layer()")
        router = self.bundle.router_for(layer_idx)
        rotation = self._rotation_for(layer_idx) if rotate_queries is None else rotate_queries
        effective_planned = self._planned_counts if planned_counts is None else planned_counts
        if effective_planned is None and self._layer_calls[layer_idx] > 0:
            raise ValueError("pass planned_counts to begin_step() when accumulating multiple microbatches per update")
        docs = list(_document_groups(batch, router))
        self._layer_calls[layer_idx] += 1
        if effective_planned is None and not any(_counts(docs, router)):
            return DistillationMetrics(router.reference_queries.new_zeros(router.config.depth), (0,) * router.config.depth)
        metrics = _measure(
            router,
            docs,
            self.config,
            rotation,
            backward=True,
            planned_counts=effective_planned,
            check_finite=False,
            verify_counts=False,
        )
        self._step_sums[layer_idx] = self._step_sums[layer_idx] + metrics.sums.detach()
        self._step_counts[layer_idx] = tuple(
            a + b for a, b in zip(self._step_counts[layer_idx], metrics.counts, strict=True)
        )
        return metrics

    @torch.inference_mode(False)
    @torch.enable_grad()
    def finish_step(self) -> MultiLayerMetrics:
        """Average gradients across layers, clip global norm, and apply AdamW step."""
        if not self._in_step:
            raise RuntimeError("call begin_step() before finish_step()")
        try:
            num_layers = len(self.bundle.layer_indices)
            per_layer: dict[int, DistillationMetrics] = {}
            params: list[nn.Parameter] = []
            loss_tensors: list[Tensor] = []
            for idx in self.bundle.layer_indices:
                counts = self._step_counts[idx]
                if self._planned_counts is not None and counts != self._planned_counts:
                    raise ValueError(f"layer {idx} eligibility {counts} != planned_counts {self._planned_counts}")
                if not any(counts):
                    raise ValueError(f"layer {idx} had no eligible queries in this step")
                metrics = DistillationMetrics(self._step_sums[idx], counts)
                per_layer[idx] = metrics
                loss_tensors.append(metrics.sums)
                params.append(self.bundle.router_for(idx).reference_queries)

            if len({p.device for p in params}) == 1:
                if not torch.isfinite(torch.stack(loss_tensors)).all():
                    for idx, metrics in per_layer.items():
                        if not torch.isfinite(metrics.sums).all():
                            raise ValueError(f"distillation loss must be finite (layer {idx})")
                    raise ValueError("distillation loss must be finite")
                grads = [p.grad for p in params if p.grad is not None]
                if grads:
                    torch._foreach_div_(grads, num_layers)
                torch.nn.utils.clip_grad_norm_(params, max_norm=self.config.grad_clip, error_if_nonfinite=True)
            else:
                total_sq = 0.0
                for idx, (metrics, p) in enumerate(zip(per_layer.values(), params, strict=True)):
                    if not torch.isfinite(metrics.loss):
                        raise ValueError(f"distillation loss must be finite (layer {idx})")
                    if p.grad is not None:
                        p.grad.div_(num_layers)
                        if not torch.isfinite(p.grad).all():
                            raise RuntimeError("nonfinite gradient detected in reference_queries")
                        total_sq += float(p.grad.detach().float().pow(2).sum().item())
                total_norm = total_sq ** 0.5
                if total_norm > self.config.grad_clip:
                    clip_coef = self.config.grad_clip / (total_norm + 1e-6)
                    for p in params:
                        if p.grad is not None:
                            p.grad.mul_(clip_coef)

            lr = wsd_learning_rate(self.completed_steps, self.config)
            for group in self.optimizer.param_groups:
                group["lr"] = lr
            self.optimizer.step()
            self.completed_steps += 1
        except Exception:
            self.abort_step()
            raise
        self._planned_counts = None
        self._layer_calls.clear()
        self._step_sums.clear()
        self._step_counts.clear()
        self._in_step = False
        return MultiLayerMetrics(per_layer=per_layer)

    @torch.no_grad()
    def evaluate_layer(
        self,
        layer_idx: int,
        batches: Iterable[AttentionBatch],
        *,
        rotate_queries: RotateQueries | None = None,
    ) -> DistillationMetrics:
        """Compute held-out KL for one layer without updating parameters."""
        router = self.bundle.router_for(layer_idx)
        rotation = self._rotation_for(layer_idx) if rotate_queries is None else rotate_queries
        sums = router.reference_queries.new_zeros(router.config.depth)
        counts = (0,) * router.config.depth
        for batch_index, batch in enumerate(batches):
            metrics = _measure(router, list(_document_groups(batch, router)), self.config, rotation)
            if not torch.isfinite(metrics.sums).all():
                raise ValueError(f"evaluation distillation loss must be finite (layer {layer_idx}, batch {batch_index})")
            sums = sums + metrics.sums
            counts = tuple(a + b for a, b in zip(counts, metrics.counts, strict=True))
        if not any(counts):
            raise ValueError(f"evaluation requires at least one eligible query (layer {layer_idx})")
        return DistillationMetrics(sums, counts)

    def save_checkpoint(self, path: str | Path, *, data_state: dict[str, Any] | None = None) -> None:
        """Atomically save bundle, optimizer, RNG, and caller sampler state."""
        device = self.bundle.router_for(self.bundle.layer_indices[0]).reference_queries.device
        _atomic_save(
            {
                "version": 1,
                "fingerprint": self.bundle.fingerprint.to_dict(),
                "geometry": asdict(self.bundle.config),
                "config": asdict(self.config),
                "routers": self.bundle._export_routers(),
                "optimizer": self.optimizer.state_dict(),
                "completed_steps": self.completed_steps,
                "cpu_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
                "data_state": data_state,
            },
            path,
        )

    def load_checkpoint(self, path: str | Path) -> dict[str, Any] | None:
        """Restore training state and return saved caller data_state."""
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if payload.get("config") != asdict(self.config):
            raise ValueError("checkpoint training settings must match the trainer")
        step = payload["completed_steps"]
        if not 0 <= step <= self.config.steps:
            raise ValueError("checkpoint has an invalid step count")
        self.bundle._apply_payload(payload)
        self.optimizer.load_state_dict(payload["optimizer"])
        self.completed_steps = step
        torch.set_rng_state(payload["cpu_rng"])
        device = self.bundle.router_for(self.bundle.layer_indices[0]).reference_queries.device
        if device.type == "cuda" and payload["cuda_rng"] is not None:
            torch.cuda.set_rng_state(payload["cuda_rng"], device)
        return payload["data_state"]
