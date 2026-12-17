"""Model-independent ZHA distillation from captured causal attention Q/K."""

from collections.abc import Iterable, Iterator
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from math import sqrt
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from torch import Tensor
from torch.nn.functional import pad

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

def wsd_learning_rate(completed_steps: int, config: TrainingConfig) -> float:
    """Warmup-stable-decay learning rate for update index completed_steps + 1."""
    update = completed_steps + 1
    decay = int(config.steps * config.decay_fraction)
    if config.warmup_steps > 0 and update <= config.warmup_steps:
        return config.learning_rate * update / config.warmup_steps
    if decay > 0 and update > config.steps - decay:
        fraction = (config.steps - update) / decay
        return config.learning_rate * (config.final_lr_ratio + (1 - config.final_lr_ratio) * fraction)
    return config.learning_rate

def _document_groups(batch: AttentionBatch, router: ZHA) -> Iterator[AttentionBatch]:
    """Yield valid documents grouped by identical length to batch GPU work."""
    q, k = batch.queries, batch.keys
    if q.ndim != 4 or k.ndim != 4 or not q.is_floating_point() or not k.is_floating_point():
        raise ValueError("queries and keys must be four-dimensional floating tensors")
    rows, heads, length, dim = q.shape
    if min(q.shape) < 1 or k.shape != (rows, router.kv_heads, length, dim) or dim != router.head_dim:
        raise ValueError("queries and keys must match each other and the router geometry")

    integer_types = (torch.int32, torch.int64)
    if batch.lengths is None:
        valid_lengths = (length,) * rows
    else:
        if batch.lengths.shape != (rows,) or batch.lengths.dtype not in integer_types:
            raise ValueError("lengths must be an integer tensor of shape [B]")
        valid_lengths = tuple(batch.lengths.tolist())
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
    else:
        if mapping.shape != (heads,) or mapping.dtype not in integer_types:
            raise ValueError("head_to_kv must be an integer tensor of shape [Hq]")
        if ((mapping < 0) | (mapping >= router.kv_heads)).any():
            raise ValueError("head_to_kv contains an invalid KV head index")

    if all(count == length for count in valid_lengths):
        yield AttentionBatch(q.detach(), k.detach(), positions=positions, head_to_kv=mapping)
        return

    by_length: dict[int, list[int]] = {}
    for row, count in enumerate(valid_lengths):
        if count:
            by_length.setdefault(count, []).append(row)
    for count, row_ids in by_length.items():
        if len(row_ids) == 1:
            row = row_ids[0]
            yield AttentionBatch(
                q[row : row + 1, :, :count].detach(),
                k[row : row + 1, :, :count].detach(),
                positions=positions[row : row + 1, :count] if positions is not None else None,
                head_to_kv=mapping,
            )
        else:
            idx = torch.tensor(row_ids, device=q.device, dtype=torch.long)
            k_idx = idx if k.device == q.device else idx.to(k.device)
            p_idx = idx.to(positions.device) if positions is not None and positions.device != q.device else idx
            yield AttentionBatch(
                q.index_select(0, idx)[:, :, :count].detach(),
                k.index_select(0, k_idx)[:, :, :count].detach(),
                positions=positions.index_select(0, p_idx)[:, :count] if positions is not None else None,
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
    return eligibility_counts(
        ((doc.keys.shape[2], doc.queries.shape[1]) for doc in documents for _ in range(doc.queries.shape[0])),
        router.config,
    )

def _stream_documents(batches: Iterable[AttentionBatch], router: ZHA) -> Iterator[AttentionBatch]:
    for batch in batches:
        yield from _document_groups(batch, router)
        del batch

def _pool_log_mass(log_mass: Tensor, width: int) -> Tensor:
    """Pool a contiguous axis, including its potentially incomplete last group."""
    remainder = (-log_mass.shape[-1]) % width
    if remainder:
        log_mass = pad(log_mass, (0, remainder), value=-torch.inf)
    return log_mass.unflatten(-1, (-1, width)).logsumexp(-1)

def _head_groups(
    mapping: Tensor | None,
    heads: int,
    kv_heads: int,
    device: torch.device,
) -> tuple[tuple[tuple[int, Tensor], ...], Tensor | None, int | None]:
    if mapping is None:
        return (), None, heads // kv_heads
    mapping_list = mapping.tolist()
    if heads % kv_heads == 0:
        group_size = heads // kv_heads
        if mapping_list == [head // group_size for head in range(heads)]:
            return (), None, group_size
    grouped: list[list[int]] = [[] for _ in range(kv_heads)]
    for head, kv_head in enumerate(mapping_list):
        grouped[kv_head].append(head)
    groups = tuple((kv, torch.tensor(head_ids, device=device)) for kv, head_ids in enumerate(grouped) if head_ids)
    order = [head for head_ids in grouped for head in head_ids]
    return groups, torch.tensor(order, device=device).argsort(), None

def _teacher_leaf_logits(
    q_scaled: Tensor,
    q_grouped_mm: Tensor | None,
    query_groups: tuple[tuple[int, Tensor, Tensor, Tensor], ...],
    restore: Tensor | None,
    keys_mm: Tensor,
    keys_sink: Tensor,
    query_ids: Tensor,
    query_first: int,
    end: int,
    chunk_size: int,
    key_tile_size: int,
    group_size: int | None,
    acc_dtype: torch.dtype,
) -> tuple[Tensor, Tensor]:
    batch_size, heads, q_len, dim = q_scaled.shape
    kv_heads = keys_mm.shape[1]
    if group_size is not None:
        sink = (
            q_scaled.view(batch_size, kv_heads, group_size, q_len, dim) * keys_sink[:, :, None, :, :]
        ).sum(-1, keepdim=True).reshape(batch_size, heads, q_len, 1)
    else:
        assert restore is not None
        sink_parts = [
            (q_grp * keys_sink[:, kv][:, None]).sum(-1, keepdim=True)
            for kv, _, q_grp, _ in query_groups
        ]
        sink = torch.cat(sink_parts, dim=1).index_select(1, restore)

    tile_width = max(1, key_tile_size // chunk_size) * chunk_size
    leaves = []
    for first in range(1, end, tile_width):
        stop = min(first + tile_width, end)
        tile_len = stop - first
        tile_k = keys_mm[:, :, first:stop]
        if group_size is not None:
            assert q_grouped_mm is not None
            k_flat = tile_k.reshape(batch_size * kv_heads, tile_len, dim)
            logits = torch.matmul(q_grouped_mm, k_flat.transpose(-1, -2)).to(acc_dtype).reshape(
                batch_size, heads, q_len, tile_len,
            )
        else:
            assert restore is not None
            parts = [
                torch.matmul(q_flat_mm, tile_k[:, kv].transpose(-1, -2)).to(acc_dtype).view(
                    batch_size, q_grp.shape[1], q_len, tile_len,
                )
                for kv, _, q_grp, q_flat_mm in query_groups
            ]
            logits = torch.cat(parts, dim=1).index_select(1, restore)
        if stop > query_first + 1:
            logits = logits.masked_fill(torch.arange(first, stop, device=keys_mm.device) > query_ids[:, None], -torch.inf)
        leaves.append(_pool_log_mass(logits, chunk_size))
    return sink, torch.cat(leaves, dim=-1)

def _score_nodes_blocks(
    q_flat_mm: Tensor,
    keys: Tensor,
    biases: Tensor,
    complete: int,
    node_tile_size: int,
    group_size: int,
    q_len: int,
    acc_dtype: torch.dtype,
    *,
    return_argmax: bool,
) -> tuple[Tensor, list[tuple[int, int, Tensor]]]:
    """Score [M, N, R, D] summary nodes against pre-scaled [M, G * Q, D] queries in blocks."""
    m, _, num_refs, dim = keys.shape
    mm_dtype = q_flat_mm.dtype
    idx_dtype = torch.uint8 if num_refs <= 256 else torch.int64
    max_blocks: list[Tensor] = []
    argmax_blocks: list[tuple[int, int, Tensor]] = []
    for b_start in range(0, complete, node_tile_size):
        b_end = min(b_start + node_tile_size, complete)
        n_blk = b_end - b_start
        k_blk = keys[:, b_start:b_end].to(mm_dtype).reshape(m, n_blk * num_refs, dim)
        b_blk = biases[:, b_start:b_end].to(acc_dtype)
        ref_logits = torch.matmul(q_flat_mm, k_blk.transpose(-1, -2)).to(acc_dtype).view(
            m, group_size, q_len, n_blk, num_refs,
        ) + b_blk[:, None, None]
        if return_argmax:
            blk_max, blk_idx = ref_logits.max(dim=-1)
            max_blocks.append(blk_max)
            argmax_blocks.append((b_start, b_end, blk_idx.to(idx_dtype)))
        else:
            max_blocks.append(ref_logits.amax(dim=-1))
    scores = max_blocks[0] if len(max_blocks) == 1 else torch.cat(max_blocks, dim=-1)
    return scores, argmax_blocks

def _accumulate_group_grads(
    q_flat_mm: Tensor,
    d_pred: Tensor,
    argmax_blocks: list[tuple[int, int, Tensor]],
    grad_k: Tensor,
    grad_b: Tensor,
    level_scale: float,
) -> None:
    """Accumulate analytical summary key/bias gradients from unscaled [M, G, Q, N] d_pred."""
    m, group_size, q_len, _ = d_pred.shape
    num_refs, dim = grad_k.shape[2], grad_k.shape[3]
    mm_dtype = q_flat_mm.dtype
    acc_dtype = d_pred.dtype
    for b_start, b_end, blk_idx in argmax_blocks:
        n_blk = b_end - b_start
        d_blk = d_pred[..., b_start:b_end]
        if num_refs == 1:
            d_ref = d_blk.unsqueeze(-1)
        else:
            d_ref = torch.zeros((m, group_size, q_len, n_blk, num_refs), device=d_pred.device, dtype=acc_dtype)
            d_ref.scatter_(-1, blk_idx.to(torch.int64).unsqueeze(-1), d_blk.unsqueeze(-1))
        grad_b[:, b_start:b_end].add_(d_ref.sum(dim=(1, 2)), alpha=level_scale)
        d_ref_flat = d_ref.reshape(m, group_size * q_len, n_blk * num_refs).to(mm_dtype)
        grad_k_blk = torch.matmul(d_ref_flat.transpose(1, 2), q_flat_mm).to(acc_dtype)
        grad_k[:, b_start:b_end].add_(grad_k_blk.view(m, n_blk, num_refs, dim), alpha=level_scale)

def _level_kl(
    q_grouped_mm: Tensor | None,
    query_groups: tuple[tuple[int, Tensor, Tensor, Tensor], ...],
    restore: Tensor | None,
    batch_size: int,
    kv_heads: int,
    group_size: int | None,
    q_len: int,
    level_keys: Tensor,
    level_biases: Tensor,
    sink: Tensor,
    masses: Tensor,
    query_ids: Tensor,
    end: int,
    width: int,
    node_tile_size: int,
    *,
    grad_k: Tensor | None = None,
    grad_b: Tensor | None = None,
    level_scale: float | None = None,
) -> Tensor:
    """Compute per-level KL; when level_scale is set, also accumulate analytical grads."""
    analytical = level_scale is not None
    acc_dtype = sink.dtype
    complete = (end - 2) // width
    visible_chunks = (query_ids - 1) // width
    summarized = torch.arange(masses.shape[-1], device=masses.device) < visible_chunks[:, None]
    vis_mask = summarized[:, :complete]
    teacher_mid = masses[..., :complete].masked_fill(~vis_mask, -torch.inf)
    tail = masses.masked_fill(summarized, -torch.inf).logsumexp(-1, keepdim=True)
    teacher_log = torch.cat((sink, teacher_mid, tail), dim=-1).log_softmax(dim=-1)
    teacher_prob = teacher_log.exp()

    if group_size is not None:
        assert q_grouped_mm is not None
        scores, argmax_blocks = _score_nodes_blocks(
            q_grouped_mm,
            level_keys.flatten(0, 1),
            level_biases.flatten(0, 1),
            complete,
            node_tile_size,
            group_size,
            q_len,
            acc_dtype,
            return_argmax=analytical,
        )
        predicted_mid = scores.reshape(batch_size, kv_heads * group_size, q_len, complete)
    else:
        assert restore is not None
        group_scores: list[Tensor] = []
        group_state: list[tuple[int, Tensor, Tensor, list[tuple[int, int, Tensor]]]] = []
        for kv, head_ids, q_grp, q_flat_mm in query_groups:
            scores, blocks = _score_nodes_blocks(
                q_flat_mm,
                level_keys[:, kv],
                level_biases[:, kv],
                complete,
                node_tile_size,
                q_grp.shape[1],
                q_len,
                acc_dtype,
                return_argmax=analytical,
            )
            group_scores.append(scores)
            if analytical:
                group_state.append((kv, head_ids, q_flat_mm, blocks))
        predicted_mid = torch.cat(group_scores, dim=1).index_select(1, restore)

    predicted_mid = predicted_mid.masked_fill(~vis_mask, -torch.inf)
    predicted_log = torch.cat((sink, predicted_mid, tail), dim=-1).log_softmax(dim=-1)

    eligible = query_ids > width
    missing = teacher_log.isneginf()
    difference = teacher_log.masked_fill(missing, 0.0) - predicted_log.masked_fill(missing, 0.0)
    loss = (teacher_prob * difference).sum(-1).masked_fill(~eligible, 0.0).sum()

    if analytical:
        assert grad_k is not None and grad_b is not None and level_scale is not None
        # Keep d_pred unscaled before low-precision matmul to avoid underflow; apply level_scale in FP32 add_.
        d_pred = (predicted_log[..., 1:-1].exp() - teacher_prob[..., 1:-1]).masked_fill(
            ~(eligible[:, None] & vis_mask), 0.0,
        )
        if group_size is not None:
            assert q_grouped_mm is not None
            _accumulate_group_grads(
                q_grouped_mm,
                d_pred.reshape(batch_size * kv_heads, group_size, q_len, complete),
                argmax_blocks,
                grad_k.view(batch_size * kv_heads, *grad_k.shape[2:]),
                grad_b.view(batch_size * kv_heads, *grad_b.shape[2:]),
                level_scale,
            )
        else:
            for kv, head_ids, q_flat_mm, blocks in group_state:
                _accumulate_group_grads(
                    q_flat_mm,
                    d_pred.index_select(1, head_ids),
                    blocks,
                    grad_k[:, kv],
                    grad_b[:, kv],
                    level_scale,
                )
    return loss

def _training_input(tensor: Tensor, device: torch.device) -> Tensor:
    detached = tensor.detach().to(device)
    return detached.clone() if detached.is_inference() and torch.is_grad_enabled() else detached

def _document_sums(
    router: ZHA, doc: AttentionBatch, config: TrainingConfig,
    rotate_queries: RotateQueries | None, scales: tuple[float, ...] | None,
) -> Tensor:
    """Compute per-level KL sums; with scales, accumulate exact summary grads analytically."""
    references = router.reference_queries
    device = references.device
    q_in, k_in = _training_input(doc.queries, device), _training_input(doc.keys, device)
    batch_size, heads, length, dim = q_in.shape
    dtype = torch.float64 if torch.float64 in (q_in.dtype, k_in.dtype, references.dtype) else torch.float32
    use_bf16_mm = (
        dtype == torch.float32
        and q_in.dtype == torch.bfloat16
        and k_in.dtype == torch.bfloat16
        and (scales is not None or not torch.is_grad_enabled())
    )
    mm_dtype = torch.bfloat16 if use_bf16_mm else dtype

    positions = _training_input(doc.positions, device) if doc.positions is not None else None
    groups, restore, group_size = _head_groups(doc.head_to_kv, heads, router.kv_heads, device)
    state = router.build_tree(k_in, positions, rotate_queries=rotate_queries)

    chunk_size, kv_heads = state.chunk_size, router.kv_heads
    scale = 1.0 / sqrt(dim)
    sums = [torch.zeros((), device=device, dtype=dtype) for _ in range(router.config.depth)]
    k_mm = k_in if k_in.dtype == mm_dtype else k_in.to(mm_dtype)
    k_sink = k_in[:, :, :1].to(dtype)

    if scales is not None:
        level_pairs = [(level.keys.detach().to(dtype), level.biases.detach().to(dtype)) for level in state.levels]
        grad_ks = [torch.zeros_like(lk) for lk, _ in level_pairs]
        grad_bs = [torch.zeros_like(lb) for _, lb in level_pairs]
        touched = [False] * len(level_pairs)
    else:
        level_pairs = [(level.keys, level.biases) for level in state.levels]
        grad_ks = grad_bs = touched = []

    with torch.no_grad() if scales is not None else nullcontext():
        for first in range(chunk_size + 1, length, config.query_tile_size):
            end = min(first + config.query_tile_size, length)
            q_scaled = q_in[:, :, first:end].to(dtype) * scale
            q_len = end - first
            if group_size is not None:
                q_grouped_mm = q_scaled.to(mm_dtype).reshape(batch_size * kv_heads, group_size * q_len, dim)
                query_groups: tuple[tuple[int, Tensor, Tensor, Tensor], ...] = ()
            else:
                q_grouped_mm = None
                query_groups = tuple(
                    (
                        kv,
                        head_ids,
                        q_grp := q_scaled.index_select(1, head_ids),
                        q_grp.to(mm_dtype).reshape(batch_size, q_grp.shape[1] * q_len, dim),
                    )
                    for kv, head_ids in groups
                )
            query_ids = torch.arange(first, end, device=device)
            sink, masses = _teacher_leaf_logits(
                q_scaled, q_grouped_mm, query_groups, restore, k_mm, k_sink, query_ids, first, end,
                chunk_size, config.key_tile_size, group_size, dtype,
            )
            for index, (lk, lb) in enumerate(level_pairs):
                width = chunk_size ** (index + 1)
                if end <= width + 1:
                    break
                if index:
                    masses = _pool_log_mass(masses, chunk_size)
                if scales is not None:
                    touched[index] = True
                sums[index] = sums[index] + _level_kl(
                    q_grouped_mm, query_groups, restore, batch_size, kv_heads, group_size, q_len,
                    lk, lb, sink, masses, query_ids, end, width, config.node_tile_size,
                    grad_k=grad_ks[index] if scales is not None else None,
                    grad_b=grad_bs[index] if scales is not None else None,
                    level_scale=scales[index] if scales is not None else None,
                )

    if scales is not None:
        original: list[Tensor] = []
        grads: list[Tensor] = []
        for index, orig_level in enumerate(state.levels):
            if touched[index]:
                original.extend((orig_level.keys, orig_level.biases))
                grads.extend((grad_ks[index].to(orig_level.keys.dtype), grad_bs[index].to(orig_level.biases.dtype)))
        if original:
            torch.autograd.backward(original, grads)
    return torch.stack(sums)

def _measure(
    router: ZHA, documents: Iterable[AttentionBatch], config: TrainingConfig,
    rotate_queries: RotateQueries | None, *, backward: bool = False,
    planned_counts: tuple[int, ...] | None = None,
    check_finite: bool = True,
    verify_counts: bool = True,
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
                if check_finite and not torch.isfinite(doc_sums).all():
                    raise ValueError("distillation loss must be finite")
                sums = sums + doc_sums
            del doc
    if planned_counts is not None and verify_counts and tuple(observed) != planned_counts:
        raise ValueError("observed eligibility does not match the planned counts")
    if not backward and torch.is_grad_enabled() and not any(counts):
        sums = sums + ref.sum() * 0
    return DistillationMetrics(sums, tuple(observed) if (planned_counts is not None and not verify_counts) else counts)

def distillation_loss(
    router: ZHA, batch: AttentionBatch, config: TrainingConfig | None = None, *,
    rotate_queries: RotateQueries | None = None,
) -> DistillationMetrics:
    """Differentiable reference loss for small runs and gradient verification."""
    config = config if config is not None else TrainingConfig()
    return _measure(router, list(_document_groups(batch, router)), config, rotate_queries)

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
        return wsd_learning_rate(self.completed_steps, self.config)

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
                metrics = _measure(self.router, list(_document_groups(batch, self.router)), self.config, self.rotate_queries)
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
