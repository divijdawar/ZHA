"""Model-independent ZHA distillation from captured causal attention Q/K."""

import os
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass
from math import sqrt
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from torch import Tensor
from torch.nn.functional import pad
from torch.utils.checkpoint import checkpoint

from .config import TrainingConfig, ZHAConfig
from .module import ZHA
from .tree import RotateQueries

@dataclass(frozen=True)
class AttentionBatch:
    """Queries [B,Hq,T,D] and keys [B,Hkv,T,D] at the native attention input.

    Each row is one independent document. Optional integer lengths mark its
    valid prefix, excluding right padding. Optional positions [T] or [B,T]
    are native position IDs for the reference rotation callback. A custom
    integer head_to_kv map [Hq] overrides contiguous GQA. Captures may live
    on CPU, and the trainer moves each valid document to the router device.
    """

    queries: Tensor
    keys: Tensor
    lengths: Tensor | None = None
    positions: Tensor | None = None
    head_to_kv: Tensor | None = None

@dataclass(frozen=True)
class DistillationMetrics:
    """KL sums and eligible query-head counts by level, starting at level 1."""

    sums: Tensor
    counts: tuple[int, ...]

    @property
    def per_level(self) -> Tensor:
        return self.sums / self.sums.new_tensor(self.counts).clamp_min(1)

    @property
    def loss(self) -> Tensor:
        return self.per_level.sum()

def _documents(batch: AttentionBatch, router: ZHA) -> Iterator[AttentionBatch]:
    q, k = batch.queries, batch.keys
    if q.ndim != 4 or k.ndim != 4 or not q.is_floating_point() or not k.is_floating_point():
        raise ValueError("queries and keys must be four-dimensional floating tensors")
    rows, heads, length, dim = q.shape
    if min(q.shape) < 1 or k.shape != (rows, router.kv_heads, length, dim) or dim != router.head_dim:
        raise ValueError("queries and keys must match each other and the router geometry")

    integer_types = (torch.int32, torch.int64)
    lengths = batch.lengths
    if lengths is None:
        valid_lengths = (length,) * rows
    else:
        if lengths.shape != (rows,) or lengths.dtype not in integer_types:
            raise ValueError("lengths must be an integer tensor of shape [B]")
        valid_lengths = lengths.tolist()
        if any(not 0 <= count <= length for count in valid_lengths):
            raise ValueError("lengths must be within the captured sequence")

    positions = batch.positions
    if positions is not None:
        if positions.shape == (length,):
            positions = positions.expand(rows, length)
        if positions.shape != (rows, length) or positions.dtype not in integer_types:
            raise ValueError("positions must be integer IDs of shape [T] or [B,T]")

    mapping = batch.head_to_kv
    if mapping is None:
        if heads % router.kv_heads:
            raise ValueError("Hq must be divisible by Hkv unless head_to_kv is provided")
        mapping = torch.arange(heads) // (heads // router.kv_heads)
    elif mapping.shape != (heads,) or mapping.dtype not in integer_types:
        raise ValueError("head_to_kv must be an integer tensor of shape [Hq]")
    if ((mapping < 0) | (mapping >= router.kv_heads)).any():
        raise ValueError("head_to_kv contains an invalid KV head index")

    for row, count in enumerate(valid_lengths):
        if count:
            yield AttentionBatch(
                q[row:row + 1, :, :count].detach(),
                k[row:row + 1, :, :count].detach(),
                positions=positions[row:row + 1, :count] if positions is not None else None,
                head_to_kv=mapping,
            )

def eligibility_counts(lengths_and_heads: Iterable[tuple[int, int]], config: ZHAConfig) -> tuple[int, ...]:
    """Count eligible query heads from (valid_length, query_heads) per document."""
    widths = [config.chunk_size ** level for level in range(1, config.depth + 1)]
    counts = [0] * config.depth
    for length, heads in lengths_and_heads:
        for index, width in enumerate(widths):
            counts[index] += heads * max(0, length - width - 1)
    return tuple(counts)

def _counts(documents: Iterable[AttentionBatch], router: ZHA) -> tuple[int, ...]:
    return eligibility_counts(((doc.keys.shape[2], doc.queries.shape[1]) for doc in documents), router.config)

def _stream_documents(batches: Iterable[AttentionBatch], router: ZHA) -> Iterator[AttentionBatch]:
    for batch in batches:
        yield from _documents(batch, router)
        del batch

def _pool_log_mass(log_mass: Tensor, width: int) -> Tensor:
    """Pool a contiguous axis, including its potentially incomplete last group."""
    remainder = (-log_mass.shape[-1]) % width
    if remainder:
        log_mass = pad(log_mass, (0, remainder), value=-torch.inf)
    return log_mass.unflatten(-1, (-1, width)).logsumexp(-1)

def _head_groups(
    mapping: Tensor,
    kv_heads: int,
    device: torch.device,
) -> tuple[tuple[tuple[int, Tensor], ...], Tensor | None, int | None]:
    mapping_list = mapping.tolist()
    heads = len(mapping_list)
    if heads % kv_heads == 0:
        group_size = heads // kv_heads
        if mapping_list == [head // group_size for head in range(heads)]:
            return (), None, group_size
    grouped: list[list[int]] = [[] for _ in range(kv_heads)]
    for head, kv_head in enumerate(mapping_list):
        grouped[kv_head].append(head)
    groups = tuple((kv, torch.tensor(head_ids, device=device)) for kv, head_ids in enumerate(grouped) if head_ids)
    order = [head for head_ids in grouped for head in head_ids]
    restore = torch.tensor(order, device=device).argsort()
    return groups, restore, None

def _teacher_leaf_logits(
    queries: Tensor,
    q_grouped: Tensor | None,
    query_groups: tuple[tuple[int, Tensor], ...],
    restore: Tensor | None,
    keys: Tensor,
    query_ids: Tensor,
    query_first: int,
    end: int,
    chunk_size: int,
    key_tile_size: int,
    group_size: int | None,
) -> tuple[Tensor, Tensor]:
    heads, q_len, dim = queries.shape
    kv_heads = keys.shape[0]
    scale = 1.0 / sqrt(dim)
    if group_size is not None:
        assert q_grouped is not None
        sink = (q_grouped.view(kv_heads, group_size, q_len, dim) * keys[:, None, :1, :]).sum(-1, keepdim=True).reshape(heads, q_len, 1) * scale
    else:
        assert restore is not None
        sink_parts = [(q_grp * keys[kv, :1][None]).sum(-1, keepdim=True) * scale for kv, q_grp in query_groups]
        sink = torch.cat(sink_parts, dim=0).index_select(0, restore)

    # Start at token 1 and align tile boundaries to leaf chunks.
    tile_width = max(1, key_tile_size // chunk_size) * chunk_size
    leaves = []
    for first in range(1, end, tile_width):
        stop = min(first + tile_width, end)
        tile_k = keys[:, first:stop]
        if group_size is not None:
            assert q_grouped is not None
            logits = torch.matmul(q_grouped, tile_k.transpose(-1, -2)).reshape(heads, q_len, stop - first) * scale
        else:
            assert restore is not None
            parts = [torch.matmul(q_grp, tile_k[kv].transpose(-1, -2)) * scale for kv, q_grp in query_groups]
            logits = torch.cat(parts, dim=0).index_select(0, restore)
        if stop > query_first + 1:
            future = torch.arange(first, stop, device=keys.device) > query_ids[:, None]
            logits = logits.masked_fill(future, -torch.inf)
        leaves.append(_pool_log_mass(logits, chunk_size))
    return sink, torch.cat(leaves, dim=-1)

def _score_node_block_gqa(keys: Tensor, biases: Tensor, q_grouped: Tensor, group_size: int, q_len: int) -> Tensor:
    kv_heads, nodes, refs, dim = keys.shape
    k_cast = keys.to(q_grouped.dtype).reshape(kv_heads, nodes * refs, dim)
    logits = (torch.matmul(q_grouped, k_cast.transpose(-1, -2)) / sqrt(dim)).view(kv_heads, group_size, q_len, nodes, refs)
    return (logits + biases.to(q_grouped.dtype)[:, None, None]).amax(-1).reshape(kv_heads * group_size, q_len, nodes)

def _score_node_block(keys: Tensor, biases: Tensor, query_groups: tuple[tuple[int, Tensor], ...]) -> Tensor:
    nodes, refs, dim = keys.shape[1:]
    scale = 1.0 / sqrt(dim)
    scores = []
    for kv, q_grp in query_groups:
        g, q_len, _ = q_grp.shape
        k_kv = keys[kv].to(q_grp.dtype).reshape(nodes * refs, dim)
        logits = (torch.matmul(q_grp.reshape(g * q_len, dim), k_kv.transpose(0, 1)) * scale).view(g, q_len, nodes, refs)
        scores.append((logits + biases[kv].to(q_grp.dtype)[None, None]).amax(-1))
    return torch.cat(scores, dim=0)

def _student_logits(
    q_grouped: Tensor | None,
    query_groups: tuple[tuple[int, Tensor], ...],
    restore: Tensor | None,
    group_size: int | None,
    q_len: int,
    k_blocks: tuple[Tensor, ...],
    b_blocks: tuple[Tensor, ...],
    count: int,
    node_tile_size: int,
) -> Tensor:
    num_blocks = (count + node_tile_size - 1) // node_tile_size
    use_ckpt = num_blocks > 1 and torch.is_grad_enabled()
    blocks = []
    for idx in range(num_blocks):
        key_block, bias_block = k_blocks[idx], b_blocks[idx]
        if idx == num_blocks - 1:
            rem = count - idx * node_tile_size
            if rem < key_block.shape[1]:
                key_block = key_block[:, :rem]
                bias_block = bias_block[:, :rem]
        if group_size is not None:
            assert q_grouped is not None
            if use_ckpt:
                reduced = checkpoint(
                    _score_node_block_gqa, key_block, bias_block, q_grouped, group_size, q_len,
                    use_reentrant=False, preserve_rng_state=False,
                )
            else:
                reduced = _score_node_block_gqa(key_block, bias_block, q_grouped, group_size, q_len)
        elif use_ckpt:
            # Recompute the per-reference scores in backward, one block at a time.
            reduced = checkpoint(
                _score_node_block, key_block, bias_block, query_groups,
                use_reentrant=False, preserve_rng_state=False,
            )
        else:
            reduced = _score_node_block(key_block, bias_block, query_groups)
        blocks.append(reduced)
    combined = blocks[0] if len(blocks) == 1 else torch.cat(blocks, dim=-1)
    if restore is not None:
        return combined.index_select(0, restore)
    return combined

def _log_distributions(
    q_grouped: Tensor | None,
    query_groups: tuple[tuple[int, Tensor], ...],
    restore: Tensor | None,
    group_size: int | None,
    q_len: int,
    k_blocks: tuple[Tensor, ...],
    b_blocks: tuple[Tensor, ...],
    sink: Tensor,
    masses: Tensor,
    query_ids: Tensor,
    end: int,
    width: int,
    node_tile_size: int,
) -> tuple[Tensor, Tensor]:
    """Teacher and predicted log probabilities with identical bucket support."""
    visible_chunks = (query_ids - 1) // width
    complete = (end - 2) // width
    indices = torch.arange(masses.shape[-1], device=masses.device)
    summarized = indices < visible_chunks[:, None]
    teacher = masses[..., :complete].masked_fill(~summarized[..., :complete], -torch.inf)
    tail = masses.masked_fill(summarized, -torch.inf).logsumexp(-1, keepdim=True)

    predicted = _student_logits(
        q_grouped, query_groups, restore, group_size, q_len, k_blocks, b_blocks, complete, node_tile_size,
    )
    predicted = predicted.masked_fill(~summarized[..., :complete], -torch.inf)
    teacher_log = torch.cat((sink, teacher, tail), dim=-1).log_softmax(dim=-1)
    predicted_log = torch.cat((sink, predicted, tail), dim=-1).log_softmax(dim=-1)
    return teacher_log, predicted_log

def _kl_sum(teacher_log: Tensor, predicted_log: Tensor, eligible: Tensor) -> Tensor:
    # Mask missing buckets before subtracting their log probabilities.
    missing = teacher_log.isneginf()
    difference = teacher_log.masked_fill(missing, 0) - predicted_log.masked_fill(missing, 0)
    return (teacher_log.exp() * difference).sum(-1).masked_fill(~eligible, 0).sum()

def _training_input(tensor: Tensor, device: torch.device) -> Tensor:
    detached = tensor.detach().to(device)
    return detached.clone() if detached.is_inference() and torch.is_grad_enabled() else detached

def _document_sums(
    router: ZHA, doc: AttentionBatch, config: TrainingConfig,
    rotate_queries: RotateQueries | None, scales: tuple[float, ...] | None,
) -> Tensor:
    """With scales, free each loss tile after accumulating block-local summary gradients."""
    references = router.reference_queries
    device = references.device
    q, k = _training_input(doc.queries[0], device), _training_input(doc.keys, device)
    dtype = torch.float64 if torch.float64 in (q.dtype, k.dtype, references.dtype) else torch.float32
    positions = _training_input(doc.positions, device) if doc.positions is not None else None
    groups, restore, group_size = _head_groups(doc.head_to_kv, router.kv_heads, device)
    state = router.build_tree(k, positions, rotate_queries=rotate_queries)

    # Split each level into node_tile_size leaf blocks once so early query tiles
    # never allocate or accumulate gradients for unseen future nodes.
    node_tile = config.node_tile_size
    level_blocks: list[tuple[tuple[Tensor, ...], tuple[Tensor, ...]]] = []
    for level in state.levels:
        k_splits = level.keys[0].split(node_tile, dim=1)
        b_splits = level.biases[0].split(node_tile, dim=1)
        if scales is not None:
            k_splits = tuple(blk.detach().requires_grad_() for blk in k_splits)
            b_splits = tuple(blk.detach().requires_grad_() for blk in b_splits)
        level_blocks.append((k_splits, b_splits))

    sums = [torch.zeros((), device=device, dtype=dtype) for _ in range(router.config.depth)]
    chunk_size, length = state.chunk_size, state.sequence_length
    kv_heads = router.kv_heads
    q, k = q.to(dtype), k[0].to(dtype)
    for first in range(chunk_size + 1, length, config.query_tile_size):
        end = min(first + config.query_tile_size, length)
        queries = q[:, first:end]
        q_len = end - first
        if group_size is not None:
            q_grouped = queries.reshape(kv_heads, group_size * q_len, queries.shape[-1])
            query_groups: tuple[tuple[int, Tensor], ...] = ()
        else:
            q_grouped = None
            query_groups = tuple((kv, queries.index_select(0, head_ids)) for kv, head_ids in groups)
        query_ids = torch.arange(first, end, device=device)
        sink, masses = _teacher_leaf_logits(
            queries, q_grouped, query_groups, restore, k, query_ids, first, end,
            chunk_size, config.key_tile_size, group_size,
        )
        for index, (k_blocks, b_blocks) in enumerate(level_blocks):
            width = chunk_size ** (index + 1)
            if end <= width + 1:
                break
            if index:
                masses = _pool_log_mass(masses, chunk_size)
            teacher, predicted = _log_distributions(
                q_grouped, query_groups, restore, group_size, q_len,
                k_blocks, b_blocks, sink, masses, query_ids, end, width, node_tile,
            )
            loss = _kl_sum(teacher, predicted, query_ids > width)
            if scales is not None:
                (loss * scales[index]).backward()
                loss = loss.detach()
            sums[index] = sums[index] + loss

    if scales is not None and level_blocks:
        original: list[Tensor] = []
        grads: list[Tensor] = []
        for orig_level, (k_blocks, b_blocks) in zip(state.levels, level_blocks, strict=True):
            if any(blk.grad is not None for blk in k_blocks):
                grad_k = torch.cat(
                    [blk.grad if blk.grad is not None else torch.zeros_like(blk) for blk in k_blocks], dim=1,
                ).unsqueeze(0)
                grad_b = torch.cat(
                    [blk.grad if blk.grad is not None else torch.zeros_like(blk) for blk in b_blocks], dim=1,
                ).unsqueeze(0)
                original.extend((orig_level.keys, orig_level.biases))
                grads.extend((grad_k, grad_b))
        if original:
            torch.autograd.backward(original, grads)
    return torch.stack(sums)

def _measure(
    router: ZHA, documents: Iterable[AttentionBatch], config: TrainingConfig,
    rotate_queries: RotateQueries | None, *, backward: bool = False,
    planned_counts: tuple[int, ...] | None = None,
) -> DistillationMetrics:
    counts = planned_counts if planned_counts is not None else _counts(documents, router)
    if backward and not any(counts):
        raise ValueError("an optimizer step requires at least one eligible query")
    scales = tuple(1 / max(1, count) for count in counts) if backward else None
    ref = router.reference_queries
    sums = ref.new_zeros(router.config.depth)
    observed = [0] * router.config.depth
    with torch.autocast(device_type=ref.device.type, enabled=False):
        for doc in documents:
            if planned_counts is not None:
                for index, count in enumerate(_counts((doc,), router)):
                    observed[index] += count
            if doc.keys.shape[2] > router.config.chunk_size + 1:
                doc_sums = _document_sums(router, doc, config, rotate_queries, scales)
                if not torch.isfinite(doc_sums).all():
                    raise ValueError("distillation loss must be finite")
                sums = sums + doc_sums
            # Release this document before requesting another capture.
            del doc
    if planned_counts is not None and tuple(observed) != planned_counts:
        raise ValueError("observed eligibility does not match the planned counts")
    if not backward and torch.is_grad_enabled() and not any(counts):
        sums = sums + ref.sum() * 0
    return DistillationMetrics(sums, counts)

def distillation_loss(
    router: ZHA, batch: AttentionBatch, config: TrainingConfig | None = None, *,
    rotate_queries: RotateQueries | None = None,
) -> DistillationMetrics:
    """Differentiable reference loss for small runs and gradient verification."""
    config = config if config is not None else TrainingConfig()
    return _measure(router, list(_documents(batch, router)), config, rotate_queries)

class ReferenceTrainer:
    """Train one layer's shared reference queries with local teacher supervision.

    Each step consumes the microbatches for one optimizer update. The caller
    owns capture generation and sampler order. Use data_state to checkpoint
    a sampler cursor or other weights-only-safe input state.
    """

    def __init__(
        self, router: ZHA, config: TrainingConfig | None = None, *,
        rotate_queries: RotateQueries | None = None,
    ) -> None:
        self.router = router
        self.config = config if config is not None else TrainingConfig()
        self.rotate_queries = rotate_queries
        self.completed_steps = 0
        self.optimizer = torch.optim.AdamW(
            [router.reference_queries], lr=self.config.learning_rate, betas=(0.9, 0.95),
            eps=1e-15, weight_decay=0.0,
        )

    def _learning_rate(self) -> float:
        update = self.completed_steps + 1
        config = self.config
        decay = int(config.steps * config.decay_fraction)
        if update <= config.warmup_steps:
            return config.learning_rate * update / config.warmup_steps
        if update > config.steps - decay:
            fraction = (config.steps - update) / decay
            return config.learning_rate * (config.final_lr_ratio + (1 - config.final_lr_ratio) * fraction)
        return config.learning_rate

    @torch.inference_mode(False)
    @torch.enable_grad()
    def step(
        self, batches: Iterable[AttentionBatch], *, eligible_counts: tuple[int, ...] | None = None,
    ) -> DistillationMetrics:
        """Run one update, streaming when given planned per-level eligibility."""
        if self.completed_steps >= self.config.steps:
            raise ValueError("training schedule is complete")
        if not self.router.reference_queries.requires_grad:
            raise ValueError("router.reference_queries must require gradients")
        if eligible_counts is not None and (
            len(eligible_counts) != self.router.config.depth
            or any(type(count) is not int or count < 0 for count in eligible_counts)
        ):
            raise ValueError("eligible_counts must give a nonnegative integer for each level")
        documents = _stream_documents(batches, self.router)
        self.optimizer.zero_grad(set_to_none=True)
        try:
            metrics = _measure(
                self.router, documents if eligible_counts is not None else list(documents),
                self.config, self.rotate_queries, backward=True, planned_counts=eligible_counts,
            )
            if not torch.isfinite(metrics.loss):
                raise ValueError("distillation loss must be finite")
            torch.nn.utils.clip_grad_norm_(
                [self.router.reference_queries], max_norm=self.config.grad_clip, error_if_nonfinite=True,
            )
        except Exception:
            self.optimizer.zero_grad(set_to_none=True)
            raise
        self.optimizer.param_groups[0]["lr"] = self._learning_rate()
        self.optimizer.step()
        self.completed_steps += 1
        return metrics

    @torch.no_grad()
    def evaluate(self, batches: Iterable[AttentionBatch]) -> DistillationMetrics:
        """Report held-out KL and counts without updating references."""
        sums = self.router.reference_queries.new_zeros(self.router.config.depth)
        counts = (0,) * self.router.config.depth
        for batch_index, batch in enumerate(batches):
            try:
                metrics = _measure(self.router, list(_documents(batch, self.router)), self.config, self.rotate_queries)
            except ValueError as error:
                if "distillation loss must be finite" in str(error):
                    raise ValueError(f"evaluation distillation loss must be finite (batch {batch_index})") from error
                raise
            if not torch.isfinite(metrics.sums).all():
                raise ValueError(f"evaluation distillation loss must be finite (batch {batch_index})")
            sums = sums + metrics.sums
            counts = tuple(a + b for a, b in zip(counts, metrics.counts, strict=True))
            del batch
        if not any(counts):
            raise ValueError("evaluation requires at least one eligible query")
        result = DistillationMetrics(sums, counts)
        if not torch.isfinite(result.loss):
            raise ValueError("evaluation distillation loss must be finite")
        return result

    def save_checkpoint(self, path: str | Path, *, data_state: dict | None = None) -> None:
        """Atomically save references, optimizer, RNG state, and caller data state."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        device = self.router.reference_queries.device
        payload = {
            "version": 1,
            "geometry": asdict(self.router.config),
            "config": asdict(self.config),
            "router": self.router.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "completed_steps": self.completed_steps,
            "cpu_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
            "data_state": data_state,
        }
        with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
            temp_path = Path(temporary.name)
        try:
            torch.save(payload, temp_path)
            os.replace(temp_path, path)
        finally:
            temp_path.unlink(missing_ok=True)

    def load_checkpoint(self, path: str | Path) -> dict | None:
        """Restore an update boundary and return the caller's saved data state."""
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if payload["version"] != 1:
            raise ValueError("unsupported checkpoint version")
        saved_config = {"node_tile_size": TrainingConfig().node_tile_size, **payload["config"]}
        if payload["geometry"] != asdict(self.router.config) or saved_config != asdict(self.config):
            raise ValueError("checkpoint geometry and training settings must match the trainer")
        step = payload["completed_steps"]
        if not 0 <= step <= self.config.steps:
            raise ValueError("checkpoint has an invalid step count")
        saved_refs = payload["router"]["reference_queries"]
        current_refs = self.router.reference_queries
        if saved_refs.shape != current_refs.shape or saved_refs.dtype != current_refs.dtype:
            raise ValueError("checkpoint reference shape and dtype must match the trainer")
        self.router.load_state_dict(payload["router"])
        self.optimizer.load_state_dict(payload["optimizer"])
        self.completed_steps = step
        torch.set_rng_state(payload["cpu_rng"])
        device = self.router.reference_queries.device
        if device.type == "cuda" and payload["cuda_rng"] is not None:
            torch.cuda.set_rng_state(payload["cuda_rng"], device)
        return payload["data_state"]

if __name__ == "__main__":
    from .train_cli import main

    main()
