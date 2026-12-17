"""Shared adapter abstractions, multi-layer router bundles, caches, and training."""

from abc import ABC, abstractmethod
from collections.abc import Iterable
from dataclasses import asdict, dataclass
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import torch
from torch import Tensor, nn

from zha.config import TrainingConfig, ZHAConfig
from zha.module import ZHA
from zha.train import AttentionBatch, DistillationMetrics, _counts, _document_sums, _documents, _measure, eligibility_counts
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
        """Return True when two fingerprints describe the same backbone architecture."""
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
    with NamedTemporaryFile(dir=target.parent, delete=False) as temporary:
        temp_path = Path(temporary.name)
    try:
        torch.save(payload, temp_path)
        os.replace(temp_path, target)
    finally:
        temp_path.unlink(missing_ok=True)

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
        if not isinstance(fingerprint, BackboneFingerprint):
            raise TypeError("fingerprint must be a BackboneFingerprint")
        if not isinstance(config, ZHAConfig):
            raise TypeError("config must be a ZHAConfig")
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
        key = str(layer_idx)
        if key not in self.routers:
            raise KeyError(f"layer {layer_idx} is not managed by this RouterBundle")
        return self.routers[key]

    def trainable_parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    @torch.no_grad()
    def initialize_from_queries(
        self,
        layer_queries: dict[int, Tensor],
        *,
        seed: int = 0,
    ) -> None:
        """Seed references from L2-normalized pre-RoPE backbone queries per KV group."""
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise TypeError("seed must be an integer")
        num_q = self.fingerprint.num_attention_heads
        num_kv = self.fingerprint.num_key_value_heads
        head_dim = self.fingerprint.head_dim
        group_size = num_q // num_kv
        num_refs = self.config.num_references
        generator = torch.Generator(device="cpu").manual_seed(seed)

        for layer_idx in self.layer_indices:
            if layer_idx not in layer_queries:
                raise ValueError(f"missing pre-RoPE queries for layer {layer_idx}")
            queries = layer_queries[layer_idx]
            if queries.ndim != 4 or queries.shape[1] != num_q or queries.shape[-1] != head_dim:
                raise ValueError(f"layer {layer_idx} queries must have shape [B, {num_q}, T, {head_dim}]")
            router = self.router_for(layer_idx)
            ref_param = router.reference_queries
            # Group queries by KV head: [Hkv, B * group_size * T, D].
            grouped = queries.detach().to(device="cpu", dtype=ref_param.dtype)
            grouped = grouped.reshape(queries.shape[0], num_kv, group_size, queries.shape[2], head_dim)
            grouped = grouped.permute(1, 0, 2, 3, 4).reshape(num_kv, -1, head_dim)
            pool_size = grouped.shape[1]
            if pool_size < 1:
                raise ValueError(f"layer {layer_idx} query pool must be non-empty")

            sampled = torch.empty((num_kv, num_refs, head_dim), dtype=ref_param.dtype)
            for kv in range(num_kv):
                if pool_size >= num_refs:
                    choice = torch.randperm(pool_size, generator=generator)[:num_refs]
                else:
                    choice = torch.randint(0, pool_size, (num_refs,), generator=generator)
                vectors = grouped[kv, choice]
                norms = vectors.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                sampled[kv] = vectors / norms
            ref_param.copy_(sampled.to(device=ref_param.device, dtype=ref_param.dtype))

    def save(self, path: str | Path, *, metadata: dict[str, Any] | None = None) -> None:
        """Atomically save router references together with backbone fingerprint."""
        payload = {
            "version": 1,
            "fingerprint": self.fingerprint.to_dict(),
            "geometry": asdict(self.config),
            "routers": {
                layer_idx: self.router_for(layer_idx).reference_queries.detach().cpu()
                for layer_idx in self.layer_indices
            },
            "metadata": metadata,
        }
        _atomic_save(payload, path)

    def load_into(self, path: str | Path) -> dict[str, Any] | None:
        """Load saved references into this bundle, rejecting backbone or geometry mismatches."""
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if payload.get("version") != 1:
            raise ValueError("unsupported router bundle version")
        saved_fp = BackboneFingerprint.from_dict(payload["fingerprint"])
        if not self.fingerprint.matches(saved_fp):
            raise ValueError(
                f"router checkpoint backbone {saved_fp.model_type} "
                f"(layers={saved_fp.num_layers}, kv_heads={saved_fp.num_key_value_heads}, "
                f"head_dim={saved_fp.head_dim}) does not match target backbone"
            )
        if payload["geometry"] != asdict(self.config):
            raise ValueError("router checkpoint geometry does not match this RouterBundle")
        saved_routers = payload["routers"]
        for layer_idx in self.layer_indices:
            if layer_idx not in saved_routers:
                raise ValueError(f"router checkpoint is missing layer {layer_idx}")
            ref = self.router_for(layer_idx).reference_queries
            saved_ref = saved_routers[layer_idx]
            if saved_ref.shape != ref.shape or saved_ref.dtype != ref.dtype:
                raise ValueError(f"layer {layer_idx} reference shape/dtype does not match checkpoint")
        with torch.no_grad():
            for layer_idx in self.layer_indices:
                ref = self.router_for(layer_idx).reference_queries
                ref.copy_(saved_routers[layer_idx].to(device=ref.device, dtype=ref.dtype))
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
            raise ValueError("unsupported router bundle version")
        saved_fp = BackboneFingerprint.from_dict(payload["fingerprint"])
        if expected_fingerprint is not None and not expected_fingerprint.matches(saved_fp):
            raise ValueError("router checkpoint belongs to a different backbone")
        config = ZHAConfig(**payload["geometry"])
        first_ref = payload["routers"][saved_fp.layer_indices[0]]
        bundle = cls(saved_fp, config, dtype=first_ref.dtype, devices=devices)
        bundle.load_into(path)
        return bundle

def _reorder_tree_level(level: TreeLevel, indices: Tensor) -> TreeLevel:
    idx = indices.to(device=level.keys.device, dtype=torch.long)
    return TreeLevel(
        level=level.level,
        keys=level.keys.index_select(0, idx).clone(),
        biases=level.biases.index_select(0, idx).clone(),
        spans=level.spans.clone(),
        end_positions=level.end_positions.index_select(0, idx).clone(),
    )

def _repeat_tree_level(level: TreeLevel, repeats: int) -> TreeLevel:
    return TreeLevel(
        level=level.level,
        keys=level.keys.repeat_interleave(repeats, dim=0).clone(),
        biases=level.biases.repeat_interleave(repeats, dim=0).clone(),
        spans=level.spans.clone(),
        end_positions=level.end_positions.repeat_interleave(repeats, dim=0).clone(),
    )

def reorder_tree_state(state: TreeState, indices: Tensor) -> TreeState:
    """Reorder a TreeState along its batch dimension without aliasing buffers."""
    return TreeState(
        chunk_size=state.chunk_size,
        max_depth=state.max_depth,
        sequence_length=state.sequence_length,
        sink_index=state.sink_index,
        levels=tuple(_reorder_tree_level(level, indices) for level in state.levels),
        pending=tuple(_reorder_tree_level(level, indices) for level in state.pending),
    )

def repeat_tree_state(state: TreeState, repeats: int) -> TreeState:
    """Repeat a TreeState along its batch dimension without aliasing buffers."""
    return TreeState(
        chunk_size=state.chunk_size,
        max_depth=state.max_depth,
        sequence_length=state.sequence_length,
        sink_index=state.sink_index,
        levels=tuple(_repeat_tree_level(level, repeats) for level in state.levels),
        pending=tuple(_repeat_tree_level(level, repeats) for level in state.pending),
    )

class ZHACacheBase(_HFCacheBase):
    """Request-owned raw KV and per-layer ZHA tree cache.

    Tree state lives strictly on this cache instance, never on attention modules.
    Explicitly rejects unsupported cache eviction and beam-search reordering.
    """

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
        """Clear all stored KV tensors and ZHA trees for a fresh request."""
        self.key_cache.clear()
        self.value_cache.clear()
        self.tree_cache.clear()
        self._seen_tokens = 0

    def get_seq_length(self, layer_idx: int | None = 0) -> int:
        if layer_idx is None:
            layer_idx = self.layer_indices[0] if self.layer_indices else 0
        if layer_idx in self.key_cache:
            return int(self.key_cache[layer_idx].shape[2])
        return 0

    def get_max_cache_shape(self) -> int | None:
        return None

    def get_mask_sizes(self, cache_position: Tensor, layer_idx: int) -> tuple[int, int]:
        kv_offset = 0
        query_length = int(cache_position.shape[0])
        kv_length = self.get_seq_length(layer_idx) + query_length
        return kv_length, kv_offset

    def update(
        self,
        key_states: Tensor,
        value_states: Tensor,
        layer_idx: int,
        cache_kwargs: dict[str, Any] | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Append raw K/V exactly once per forward call and return the full cache."""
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
            self.tree_cache[layer_idx] = state
            return state
        state = self.tree_cache[layer_idx]
        step_tokens = new_keys.shape[2]
        if step_tokens == 1:
            state = router.append_tree(state, new_keys, positions, rotate_queries=rotate_queries)
        else:
            # Chunked prefill: append one token at a time using the O(1) amortized buffer path.
            for offset in range(step_tokens):
                pos_slice = positions[..., offset : offset + 1]
                key_slice = new_keys[:, :, offset : offset + 1]
                state = router.append_tree(state, key_slice, pos_slice, rotate_queries=rotate_queries)
        self.tree_cache[layer_idx] = state
        return state

    def batch_select_indices(self, indices: Tensor) -> None:
        """Reorder active batch rows consistently across raw KV and ZHA trees."""
        for layer_idx in list(self.key_cache):
            idx = indices.to(device=self.key_cache[layer_idx].device, dtype=torch.long)
            self.key_cache[layer_idx] = self.key_cache[layer_idx].index_select(0, idx)
            self.value_cache[layer_idx] = self.value_cache[layer_idx].index_select(0, idx)
        for layer_idx in list(self.tree_cache):
            self.tree_cache[layer_idx] = reorder_tree_state(self.tree_cache[layer_idx], indices)

    def batch_repeat_interleave(self, repeats: int) -> None:
        """Repeat active batch rows consistently across raw KV and ZHA trees."""
        if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 1:
            raise ValueError("repeats must be a positive integer")
        for layer_idx in list(self.key_cache):
            self.key_cache[layer_idx] = self.key_cache[layer_idx].repeat_interleave(repeats, dim=0)
            self.value_cache[layer_idx] = self.value_cache[layer_idx].repeat_interleave(repeats, dim=0)
        for layer_idx in list(self.tree_cache):
            self.tree_cache[layer_idx] = repeat_tree_state(self.tree_cache[layer_idx], repeats)

    def crop(self, max_length: int) -> None:
        raise NotImplementedError("cache eviction and speculative rollback are not supported by ZHACacheBase")

    def reorder_cache(self, beam_idx: Tensor) -> None:
        raise NotImplementedError("beam search is not supported by ZHACacheBase")

@dataclass(frozen=True)
class MultiLayerMetrics:
    """Per-layer and layer-averaged distillation metrics for one optimizer update."""

    per_layer: dict[int, DistillationMetrics]

    @property
    def mean_loss(self) -> Tensor:
        losses = [metrics.loss.detach().to(device="cpu", dtype=torch.float64) for metrics in self.per_layer.values()]
        return torch.stack(losses).mean()

class MultiLayerReferenceTrainer:
    """Joint AdamW + WSD trainer for all layers in a RouterBundle (Paper Section III-B).

    Averages KL across all adapted layers and clips the global L2 gradient norm
    across all layers' reference_queries to config.grad_clip (1.0 by default).
    Supports layer-by-layer streaming accumulation so only one layer's Q/K lives
    in VRAM at a time during online distillation.
    """

    def __init__(
        self,
        bundle: RouterBundle,
        config: TrainingConfig | None = None,
        *,
        rotate_queries: dict[int, RotateQueries | None] | RotateQueries | None = None,
    ) -> None:
        if not isinstance(bundle, RouterBundle):
            raise TypeError("bundle must be a RouterBundle")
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
        if isinstance(self.rotate_queries, dict):
            return self.rotate_queries.get(layer_idx)
        return self.rotate_queries

    def _learning_rate(self) -> float:
        update = self.completed_steps + 1
        config = self.config
        decay = int(config.steps * config.decay_fraction)
        if config.warmup_steps > 0 and update <= config.warmup_steps:
            return config.learning_rate * update / config.warmup_steps
        if decay > 0 and update > config.steps - decay:
            fraction = (config.steps - update) / decay
            return config.learning_rate * (config.final_lr_ratio + (1 - config.final_lr_ratio) * fraction)
        return config.learning_rate

    def begin_step(self, *, planned_counts: tuple[int, ...] | None = None) -> None:
        """Start an accumulation window for one joint optimizer update."""
        if self._in_step:
            raise RuntimeError("a training step is already in progress")
        if self.completed_steps >= self.config.steps:
            raise ValueError("training schedule is complete")
        if planned_counts is not None and (
            len(planned_counts) != self.bundle.config.depth
            or any(type(count) is not int or count < 0 for count in planned_counts)
        ):
            raise ValueError("planned_counts must give a nonnegative integer for each level")
        if planned_counts is not None and not any(planned_counts):
            raise ValueError("planned_counts must have at least one eligible query")
        for layer_idx in self.bundle.layer_indices:
            if not self.bundle.router_for(layer_idx).reference_queries.requires_grad:
                raise ValueError(f"layer {layer_idx} reference_queries must require gradients")
        self.optimizer.zero_grad(set_to_none=True)
        self._planned_counts = planned_counts
        self._layer_calls = {layer_idx: 0 for layer_idx in self.bundle.layer_indices}
        self._step_sums = {
            layer_idx: self.bundle.router_for(layer_idx).reference_queries.new_zeros(self.bundle.config.depth)
            for layer_idx in self.bundle.layer_indices
        }
        self._step_counts = {
            layer_idx: (0,) * self.bundle.config.depth
            for layer_idx in self.bundle.layer_indices
        }
        self._in_step = True

    def abort_step(self) -> None:
        """Clear partial gradients if an error occurs mid-step."""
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
            raise ValueError(
                "pass planned_counts to begin_step() when accumulating multiple microbatches per update"
            )
        docs = list(_documents(batch, router))
        counts = _counts(docs, router)
        self._layer_calls[layer_idx] += 1
        if not any(counts):
            return DistillationMetrics(router.reference_queries.new_zeros(router.config.depth), counts)
        if effective_planned is None:
            metrics = _measure(router, docs, self.config, rotation, backward=True)
        else:
            if len(effective_planned) != router.config.depth or any(
                type(c) is not int or c < 0 for c in effective_planned
            ):
                raise ValueError("planned_counts must give a nonnegative integer for each level")
            ref = router.reference_queries
            scales = tuple(1.0 / max(1, total) for total in effective_planned)
            sums = ref.new_zeros(router.config.depth)
            with torch.autocast(device_type=ref.device.type, enabled=False):
                for doc in docs:
                    if doc.keys.shape[2] > router.config.chunk_size + 1:
                        doc_sums = _document_sums(router, doc, self.config, rotation, scales)
                        if not torch.isfinite(doc_sums).all():
                            raise ValueError(f"distillation loss must be finite (layer {layer_idx})")
                        sums = sums + doc_sums
            metrics = DistillationMetrics(sums, counts)

        if not torch.isfinite(metrics.sums).all():
            raise ValueError(f"distillation loss must be finite (layer {layer_idx})")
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
            for layer_idx in self.bundle.layer_indices:
                counts = self._step_counts[layer_idx]
                if self._planned_counts is not None and counts != self._planned_counts:
                    raise ValueError(
                        f"layer {layer_idx} observed eligibility {counts} does not match "
                        f"planned_counts {self._planned_counts}"
                    )
                if not any(counts):
                    raise ValueError(f"layer {layer_idx} had no eligible queries in this step")
                metrics = DistillationMetrics(self._step_sums[layer_idx], counts)
                if not torch.isfinite(metrics.loss):
                    raise ValueError(f"distillation loss must be finite (layer {layer_idx})")
                per_layer[layer_idx] = metrics
                param = self.bundle.router_for(layer_idx).reference_queries
                if param.grad is not None:
                    param.grad.div_(num_layers)
                params.append(param)

            # Clip global L2 norm across all layers (handles single- or multi-device bundles).
            total_sq = 0.0
            for param in params:
                if param.grad is None:
                    continue
                if not torch.isfinite(param.grad).all():
                    raise RuntimeError("nonfinite gradient detected in reference_queries")
                total_sq += float(param.grad.detach().float().pow(2).sum().item())
            total_norm = total_sq ** 0.5
            if total_norm > self.config.grad_clip:
                clip_coef = self.config.grad_clip / (total_norm + 1e-6)
                for param in params:
                    if param.grad is not None:
                        param.grad.mul_(clip_coef)

            lr = self._learning_rate()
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
            metrics = _measure(router, list(_documents(batch, router)), self.config, rotation)
            if not torch.isfinite(metrics.sums).all():
                raise ValueError(f"evaluation distillation loss must be finite (layer {layer_idx}, batch {batch_index})")
            sums = sums + metrics.sums
            counts = tuple(a + b for a, b in zip(counts, metrics.counts, strict=True))
        if not any(counts):
            raise ValueError(f"evaluation requires at least one eligible query (layer {layer_idx})")
        return DistillationMetrics(sums, counts)

    def save_checkpoint(self, path: str | Path, *, data_state: dict[str, Any] | None = None) -> None:
        """Atomically save bundle, optimizer, RNG, and caller sampler state."""
        first_ref = self.bundle.router_for(self.bundle.layer_indices[0]).reference_queries
        device = first_ref.device
        payload = {
            "version": 1,
            "fingerprint": self.bundle.fingerprint.to_dict(),
            "geometry": asdict(self.bundle.config),
            "config": asdict(self.config),
            "routers": {
                layer_idx: self.bundle.router_for(layer_idx).reference_queries.detach().cpu()
                for layer_idx in self.bundle.layer_indices
            },
            "optimizer": self.optimizer.state_dict(),
            "completed_steps": self.completed_steps,
            "cpu_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
            "data_state": data_state,
        }
        _atomic_save(payload, path)

    def load_checkpoint(self, path: str | Path) -> dict[str, Any] | None:
        """Restore training state and return saved caller data_state."""
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if payload.get("version") != 1:
            raise ValueError("unsupported checkpoint version")
        saved_fp = BackboneFingerprint.from_dict(payload["fingerprint"])
        if not self.bundle.fingerprint.matches(saved_fp):
            raise ValueError("checkpoint belongs to a different backbone")
        if payload["geometry"] != asdict(self.bundle.config) or payload["config"] != asdict(self.config):
            raise ValueError("checkpoint geometry and training settings must match the trainer")
        step = payload["completed_steps"]
        if not 0 <= step <= self.config.steps:
            raise ValueError("checkpoint has an invalid step count")
        for layer_idx in self.bundle.layer_indices:
            saved_ref = payload["routers"][layer_idx]
            current_ref = self.bundle.router_for(layer_idx).reference_queries
            if saved_ref.shape != current_ref.shape or saved_ref.dtype != current_ref.dtype:
                raise ValueError(f"layer {layer_idx} reference shape/dtype does not match checkpoint")
        with torch.no_grad():
            for layer_idx in self.bundle.layer_indices:
                ref = self.bundle.router_for(layer_idx).reference_queries
                ref.copy_(payload["routers"][layer_idx].to(device=ref.device, dtype=ref.dtype))
        self.optimizer.load_state_dict(payload["optimizer"])
        self.completed_steps = step
        torch.set_rng_state(payload["cpu_rng"])
        first_device = self.bundle.router_for(self.bundle.layer_indices[0]).reference_queries.device
        if first_device.type == "cuda" and payload["cuda_rng"] is not None:
            torch.cuda.set_rng_state(payload["cuda_rng"], first_device)
        return payload["data_state"]

class BaseModelAdapter(ABC):
    """Contract bridging a backbone model family into model-independent ZHA."""

    @abstractmethod
    def fingerprint(self, model: nn.Module) -> BackboneFingerprint:
        """Extract and validate the architectural fingerprint of model."""

    @abstractmethod
    def make_rotate_queries(self, model: nn.Module, layer_idx: int = 0) -> RotateQueries:
        """Return the model's exact positional rotation callback for reference queries."""

    @abstractmethod
    def create_bundle(
        self,
        model: nn.Module,
        config: ZHAConfig,
        *,
        dtype: torch.dtype = torch.float32,
    ) -> RouterBundle:
        """Allocate a RouterBundle aligned with each adapted layer's device."""

    @abstractmethod
    def create_cache(self, model: nn.Module) -> ZHACacheBase:
        """Create a fresh request-owned KV + ZHA tree cache for model."""

    @abstractmethod
    def install(
        self,
        model: nn.Module,
        bundle: RouterBundle,
        *,
        query_tile_size: int = 32,
        p: float | None = None,
    ) -> nn.Module:
        """Replace adapted attention modules in place with ZHA wrappers."""

    @abstractmethod
    def uninstall(self, model: nn.Module) -> nn.Module:
        """Restore original native attention modules in place."""
