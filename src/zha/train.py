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
from .kernels import (
    can_use_triton_node_ops,
    can_use_triton_teacher_leaf_lse,
    triton_accumulate_node_grads,
    triton_score_nodes_max_kl,
    triton_teacher_leaf_lse,
)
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

    nonzero = [(count, row) for row, count in enumerate(valid_lengths) if count > 0]
    if not nonzero:
        return
    nonzero.sort(key=lambda pair: -pair[0])
    buckets: list[list[tuple[int, int]]] = []
    for pair in nonzero:
        if buckets and pair[0] * 2 >= buckets[-1][0][0]:
            buckets[-1].append(pair)
        else:
            buckets.append([pair])

    for bucket in buckets:
        max_len = bucket[0][0]
        row_ids = [row for _, row in bucket]
        kept_lengths = [count for count, _ in bucket]
        bucket_lengths = None if all(count == max_len for count in kept_lengths) else torch.tensor(kept_lengths, dtype=torch.int64)
        if row_ids == list(range(rows)):
            yield AttentionBatch(
                q[:, :, :max_len].detach(),
                k[:, :, :max_len].detach(),
                lengths=bucket_lengths,
                positions=positions[:, :max_len] if positions is not None else None,
                head_to_kv=mapping,
            )
        elif len(row_ids) == 1:
            row = row_ids[0]
            yield AttentionBatch(
                q[row : row + 1, :, :max_len].detach(),
                k[row : row + 1, :, :max_len].detach(),
                lengths=bucket_lengths,
                positions=positions[row : row + 1, :max_len] if positions is not None else None,
                head_to_kv=mapping,
            )
        else:
            idx = torch.tensor(row_ids, device=q.device, dtype=torch.long)
            k_idx = idx if k.device == q.device else idx.to(k.device)
            p_idx = idx.to(positions.device) if positions is not None and positions.device != q.device else idx
            yield AttentionBatch(
                q.index_select(0, idx)[:, :, :max_len].detach(),
                k.index_select(0, k_idx)[:, :, :max_len].detach(),
                lengths=bucket_lengths,
                positions=positions.index_select(0, p_idx)[:, :max_len] if positions is not None else None,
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
    pairs: list[tuple[int, int]] = []
    for doc in documents:
        heads = doc.queries.shape[1]
        if doc.lengths is None:
            pairs.extend((doc.keys.shape[2], heads) for _ in range(doc.queries.shape[0]))
        else:
            pairs.extend((int(length), heads) for length in doc.lengths.tolist())
    return eligibility_counts(pairs, router.config)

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
    all_pos: Tensor,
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
            diag_start = max(first, query_first + 1)
            logits[..., diag_start - first :].masked_fill_(all_pos[diag_start:stop] > query_ids[:, None], -torch.inf)
        leaves.append(_pool_log_mass(logits, chunk_size))
    return sink, leaves[0] if len(leaves) == 1 else torch.cat(leaves, dim=-1)

def _score_block(
    q_flat_mm: Tensor,
    keys_mm: Tensor,
    biases: Tensor,
    b_start: int,
    b_end: int,
    group_size: int,
    q_len: int,
    acc_dtype: torch.dtype,
    *,
    return_argmax: bool,
    idx_dtype: torch.dtype,
) -> tuple[Tensor, Tensor | None]:
    """Score one pre-cast [M, N_blk, R, D] node block against [M, G * Q, D] queries."""
    m, _, num_refs, dim = keys_mm.shape
    n_blk = b_end - b_start
    k_blk = keys_mm[:, b_start:b_end].reshape(m, n_blk * num_refs, dim)
    b_blk = biases[:, b_start:b_end]
    ref_logits = torch.matmul(q_flat_mm, k_blk.transpose(-1, -2)).to(acc_dtype).view(
        m, group_size, q_len, n_blk, num_refs,
    )
    ref_logits.add_(b_blk[:, None, None])
    if return_argmax:
        blk_max, blk_idx = ref_logits.max(dim=-1)
        return blk_max, blk_idx.to(idx_dtype)
    return ref_logits.amax(dim=-1), None

def _score_nodes_blocks_autograd(
    q_flat_mm: Tensor,
    keys: Tensor,
    biases: Tensor,
    complete: int,
    node_tile_size: int,
    group_size: int,
    q_len: int,
    acc_dtype: torch.dtype,
) -> Tensor:
    """Differentiable block scoring for the direct autograd distillation_loss path."""
    m, _, num_refs, dim = keys.shape
    mm_dtype = q_flat_mm.dtype
    max_blocks: list[Tensor] = []
    for b_start in range(0, complete, node_tile_size):
        b_end = min(b_start + node_tile_size, complete)
        n_blk = b_end - b_start
        k_blk = keys[:, b_start:b_end].to(mm_dtype).reshape(m, n_blk * num_refs, dim)
        b_blk = biases[:, b_start:b_end].to(acc_dtype)
        ref_logits = torch.matmul(q_flat_mm, k_blk.transpose(-1, -2)).to(acc_dtype).view(
            m, group_size, q_len, n_blk, num_refs,
        ) + b_blk[:, None, None]
        max_blocks.append(ref_logits.amax(dim=-1))
    return max_blocks[0] if len(max_blocks) == 1 else torch.cat(max_blocks, dim=-1)

def _accumulate_group_grads_block(
    q_flat_mm: Tensor,
    d_blk_m: Tensor,
    blk_idx: Tensor,
    b_start: int,
    b_end: int,
    grad_k: Tensor,
    grad_b: Tensor,
    level_scale: float,
    n_offsets: Tensor | None,
) -> None:
    """Accumulate analytical summary key/bias gradients for one [M, G, Q, n_blk] block."""
    m, group_size, q_len, n_blk = d_blk_m.shape
    num_refs, dim = grad_k.shape[2], grad_k.shape[3]
    mm_dtype = q_flat_mm.dtype
    acc_dtype = d_blk_m.dtype
    if num_refs == 1:
        grad_b[:, b_start:b_end, 0].add_(d_blk_m.sum(dim=(1, 2)), alpha=level_scale)
        d_ref_flat = d_blk_m.reshape(m, group_size * q_len, n_blk).to(mm_dtype)
    else:
        assert n_offsets is not None
        idx_i64 = blk_idx.to(torch.int64)
        flat_len = group_size * q_len * n_blk
        gb_blk = torch.zeros((m, n_blk * num_refs), device=d_blk_m.device, dtype=acc_dtype)
        flat_idx = (idx_i64 + n_offsets[:n_blk]).reshape(m, flat_len)
        gb_blk.scatter_add_(1, flat_idx, d_blk_m.reshape(m, flat_len))
        grad_b[:, b_start:b_end].add_(gb_blk.view(m, n_blk, num_refs), alpha=level_scale)
        d_ref = torch.zeros((m, group_size, q_len, n_blk, num_refs), device=d_blk_m.device, dtype=mm_dtype)
        d_ref.scatter_(-1, idx_i64.unsqueeze(-1), d_blk_m.to(mm_dtype).unsqueeze(-1))
        d_ref_flat = d_ref.reshape(m, group_size * q_len, n_blk * num_refs)
    grad_k_blk = torch.matmul(d_ref_flat.transpose(1, 2), q_flat_mm).to(acc_dtype)
    grad_k[:, b_start:b_end].add_(grad_k_blk.view(m, n_blk, num_refs, dim), alpha=level_scale)

def _level_kl(
    q_tile: Tensor,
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
    teacher_lse: Tensor | None,
    all_pos: Tensor,
    query_ids: Tensor,
    query_first: int,
    end: int,
    width: int,
    node_tile_size: int,
    row_lengths: Tensor | None,
    n_offsets: Tensor | None,
    scale: float,
    *,
    use_triton_nodes: bool = False,
    grad_k: Tensor | None = None,
    grad_b: Tensor | None = None,
    level_scale: float | None = None,
) -> Tensor:
    """Compute per-level KL; when level_scale is set, also accumulate analytical grads."""
    analytical = level_scale is not None
    acc_dtype = sink.dtype
    heads = sink.shape[1]
    complete = (end - 2) // width
    visible_chunks = (query_ids - 1) // width
    min_vis = (query_first - 1) // width
    tail_masses = masses[..., min_vis:]
    if min_vis == complete and tail_masses.shape[-1] == 1:
        tail = tail_masses
    else:
        tail_mask = all_pos[min_vis : masses.shape[-1]] >= visible_chunks[:, None]
        tail = tail_masses.masked_fill(~tail_mask, -torch.inf).logsumexp(-1, keepdim=True)

    has_ineligible = row_lengths is not None or query_first <= width
    eligible = query_ids > width
    if row_lengths is not None:
        eligible = eligible[None, None, :] & (query_ids[None, None, :] < row_lengths[:, None, None])

    if not torch.is_grad_enabled():
        assert teacher_lse is not None
        const_lse = torch.logaddexp(sink, tail)
        if use_triton_nodes:
            assert group_size is not None
            scores, argmax, pred_lse, kl_per_q = triton_score_nodes_max_kl(
                q_tile, level_keys, level_biases, masses, teacher_lse, const_lse,
                query_first, width, complete, group_size, scale, store_scores=analytical,
            )
            if analytical:
                assert scores is not None and argmax is not None
                assert grad_k is not None and grad_b is not None and level_scale is not None
                triton_accumulate_node_grads(
                    q_tile, scores, argmax, masses, teacher_lse, pred_lse, row_lengths,
                    grad_k, grad_b, query_first, width, complete, group_size, scale, level_scale,
                )
            if has_ineligible:
                kl_per_q.masked_fill_(~eligible, 0.0)
            return kl_per_q.sum()
        pred_lse = const_lse
        num_refs = level_keys.shape[3]
        idx_dtype = torch.uint8 if num_refs <= 256 else torch.int64
        keys_flat = level_keys.flatten(0, 1) if group_size is not None else level_keys
        biases_flat = level_biases.flatten(0, 1) if group_size is not None else level_biases
        saved_blocks: list[tuple[int, int, Tensor | None, Tensor, Tensor | list[Tensor] | None]] = []
        kl_mid = None if analytical else torch.zeros((batch_size, heads, q_len), device=masses.device, dtype=acc_dtype)

        for b_start in range(0, complete, node_tile_size):
            b_end = min(b_start + node_tile_size, complete)
            n_blk = b_end - b_start
            vis_blk = None if b_end <= min_vis else (all_pos[b_start:b_end] < visible_chunks[:, None])
            if group_size is not None:
                assert q_grouped_mm is not None
                blk_max, blk_idx = _score_block(
                    q_grouped_mm, keys_flat, biases_flat, b_start, b_end, group_size, q_len, acc_dtype,
                    return_argmax=analytical, idx_dtype=idx_dtype,
                )
                blk_scores = blk_max.reshape(batch_size, heads, q_len, n_blk)
                stored_idx: Tensor | list[Tensor] | None = blk_idx
            else:
                assert restore is not None
                part_scores: list[Tensor] = []
                part_indices: list[Tensor] = []
                for kv, _, q_grp, q_flat_mm in query_groups:
                    blk_max, blk_idx = _score_block(
                        q_flat_mm, level_keys[:, kv], level_biases[:, kv], b_start, b_end, q_grp.shape[1],
                        q_len, acc_dtype, return_argmax=analytical, idx_dtype=idx_dtype,
                    )
                    part_scores.append(blk_max)
                    if analytical:
                        assert blk_idx is not None
                        part_indices.append(blk_idx)
                blk_scores = torch.cat(part_scores, dim=1).index_select(1, restore)
                stored_idx = part_indices if analytical else None

            if vis_blk is not None:
                blk_scores.masked_fill_(~vis_blk, -torch.inf)
            pred_lse = torch.logaddexp(pred_lse, blk_scores.logsumexp(-1, keepdim=True))
            if analytical:
                saved_blocks.append((b_start, b_end, vis_blk, blk_scores, stored_idx))
            else:
                assert kl_mid is not None
                a_blk = masses[..., b_start:b_end]
                valid_t = ~a_blk.isneginf()
                if vis_blk is not None:
                    valid_t = vis_blk & valid_t
                p_blk = (a_blk - teacher_lse).exp()
                kl_mid.add_(torch.where(valid_t, p_blk * (a_blk - blk_scores), 0.0).sum(-1))

        if not analytical:
            assert kl_mid is not None
            kl_mid.add_((pred_lse - teacher_lse).squeeze(-1))
            if has_ineligible:
                kl_mid.masked_fill_(~eligible, 0.0)
            return kl_mid.sum()

        assert grad_k is not None and grad_b is not None and level_scale is not None
        grad_k_flat = grad_k.view(batch_size * kv_heads, *grad_k.shape[2:]) if group_size is not None else grad_k
        grad_b_flat = grad_b.view(batch_size * kv_heads, *grad_b.shape[2:]) if group_size is not None else grad_b
        p_const = torch.where(const_lse.isneginf(), 0.0, (const_lse - teacher_lse).exp())
        kl_per_q = (p_const * (pred_lse - teacher_lse)).squeeze(-1)
        while saved_blocks:
            b_start, b_end, vis_blk, blk_scores, stored_idx = saved_blocks.pop(0)
            n_blk = b_end - b_start
            a_blk = masses[..., b_start:b_end]
            t_log_blk = a_blk - teacher_lse
            p_log_blk = blk_scores - pred_lse
            p_blk = t_log_blk.exp()
            valid_t = ~a_blk.isneginf()
            if vis_blk is not None:
                p_blk.masked_fill_(~vis_blk, 0.0)
                valid_t = vis_blk & valid_t
            kl_per_q.add_(torch.where(valid_t, p_blk * (t_log_blk - p_log_blk), 0.0).sum(-1))
            # Keep d_blk unscaled before low-precision matmul to avoid underflow; apply level_scale in FP32 add_.
            d_blk = p_log_blk.exp()
            d_blk.sub_(p_blk)
            if vis_blk is not None:
                mask = (eligible[..., None] & vis_blk) if has_ineligible else vis_blk
                d_blk.masked_fill_(~mask, 0.0)
            elif has_ineligible:
                d_blk.masked_fill_(~eligible[..., None], 0.0)
            if group_size is not None:
                assert q_grouped_mm is not None and isinstance(stored_idx, Tensor)
                _accumulate_group_grads_block(
                    q_grouped_mm,
                    d_blk.reshape(batch_size * kv_heads, group_size, q_len, n_blk),
                    stored_idx,
                    b_start,
                    b_end,
                    grad_k_flat,
                    grad_b_flat,
                    level_scale,
                    n_offsets,
                )
            else:
                assert isinstance(stored_idx, list)
                for (kv, head_ids, _, q_flat_mm), blk_idx in zip(query_groups, stored_idx, strict=True):
                    _accumulate_group_grads_block(
                        q_flat_mm,
                        d_blk.index_select(1, head_ids),
                        blk_idx,
                        b_start,
                        b_end,
                        grad_k[:, kv],
                        grad_b[:, kv],
                        level_scale,
                        n_offsets,
                    )
        if has_ineligible:
            kl_per_q.masked_fill_(~eligible, 0.0)
        return kl_per_q.sum()

    vis_mask = all_pos[:complete] < visible_chunks[:, None]
    teacher_mid = masses[..., :complete].masked_fill(~vis_mask, -torch.inf)
    teacher_log = torch.cat((sink, teacher_mid, tail), dim=-1).log_softmax(dim=-1)
    teacher_prob = teacher_log.exp()

    if group_size is not None:
        assert q_grouped_mm is not None
        scores = _score_nodes_blocks_autograd(
            q_grouped_mm,
            level_keys.flatten(0, 1),
            level_biases.flatten(0, 1),
            complete,
            node_tile_size,
            group_size,
            q_len,
            acc_dtype,
        )
        predicted_mid = scores.reshape(batch_size, heads, q_len, complete)
    else:
        assert restore is not None
        group_scores = [
            _score_nodes_blocks_autograd(
                q_flat_mm,
                level_keys[:, kv],
                level_biases[:, kv],
                complete,
                node_tile_size,
                q_grp.shape[1],
                q_len,
                acc_dtype,
            )
            for kv, _, q_grp, q_flat_mm in query_groups
        ]
        predicted_mid = torch.cat(group_scores, dim=1).index_select(1, restore)

    predicted_mid = predicted_mid.masked_fill(~vis_mask, -torch.inf)
    predicted_log = torch.cat((sink, predicted_mid, tail), dim=-1).log_softmax(dim=-1)
    missing = teacher_log.isneginf()
    difference = teacher_log.masked_fill(missing, 0.0) - predicted_log.masked_fill(missing, 0.0)
    return (teacher_prob * difference).sum(-1).masked_fill(~eligible, 0.0).sum()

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
    row_lengths = _training_input(doc.lengths, device) if doc.lengths is not None else None
    groups, restore, group_size = _head_groups(doc.head_to_kv, heads, router.kv_heads, device)
    chunk_size, kv_heads = router.config.chunk_size, router.kv_heads
    num_refs = router.config.num_references
    scale = 1.0 / sqrt(dim)
    sums = [torch.zeros((), device=device, dtype=dtype) for _ in range(router.config.depth)]
    all_pos = torch.arange(length, device=device, dtype=torch.long)
    streaming = scales is not None or not torch.is_grad_enabled()
    use_triton_teacher = (
        streaming
        and group_size is not None
        and can_use_triton_teacher_leaf_lse(q_in, k_in, chunk_size, dtype)
    )
    k_mm = None if use_triton_teacher else (k_in if k_in.dtype == mm_dtype else k_in.to(mm_dtype))
    k_sink = None if use_triton_teacher else k_in[:, :, :1].to(dtype)

    n_offsets = None
    recompute_tree = scales is not None and router.config.depth > 1
    if scales is not None:
        # For deep trees (depth > 1), build under no_grad and rebuild once for backward so
        # tree intermediates do not overlap with the query-tile VRAM peak.
        with torch.no_grad() if recompute_tree else nullcontext():
            state = router.build_tree(k_in, positions, rotate_queries=rotate_queries)
        saved_levels = () if recompute_tree else state.levels
        level_pairs = [(level.keys.detach().to(mm_dtype), level.biases.detach().to(dtype)) for level in state.levels]
        grad_ks = [
            torch.zeros((batch_size, kv_heads, lk.shape[2], lk.shape[3], dim), device=device, dtype=dtype)
            for lk, _ in level_pairs
        ]
        grad_bs = [torch.zeros_like(lb) for _, lb in level_pairs]
        touched = [False] * len(level_pairs)
        del state
    elif not torch.is_grad_enabled():
        state = router.build_tree(k_in, positions, rotate_queries=rotate_queries)
        saved_levels = ()
        level_pairs = [(level.keys.to(mm_dtype), level.biases.to(dtype)) for level in state.levels]
        grad_ks = grad_bs = touched = []
        del state
    else:
        state = router.build_tree(k_in, positions, rotate_queries=rotate_queries)
        saved_levels = ()
        level_pairs = [(level.keys, level.biases) for level in state.levels]
        grad_ks = grad_bs = touched = []

    use_triton_nodes = (
        streaming
        and group_size is not None
        and bool(level_pairs)
        and can_use_triton_node_ops(q_in, level_pairs[0][0], num_refs, dtype)
    )
    if scales is not None and num_refs > 1 and not use_triton_nodes:
        n_offsets = torch.arange(config.node_tile_size, device=device, dtype=torch.int64) * num_refs

    with torch.no_grad() if scales is not None else nullcontext():
        for first in range(chunk_size + 1, length, config.query_tile_size):
            end = min(first + config.query_tile_size, length)
            q_tile = q_in[:, :, first:end]
            q_len = end - first
            query_ids = all_pos[first:end]
            if use_triton_teacher:
                assert group_size is not None
                sink, masses, teacher_lse = triton_teacher_leaf_lse(
                    q_tile, k_in, first, end, chunk_size, group_size, scale,
                )
                q_grouped_mm: Tensor | None = (
                    None
                    if use_triton_nodes
                    else (q_tile * scale).to(mm_dtype).reshape(batch_size * kv_heads, group_size * q_len, dim)
                )
                query_groups: tuple[tuple[int, Tensor, Tensor, Tensor], ...] = ()
            else:
                assert k_mm is not None and k_sink is not None
                q_scaled = q_tile.to(dtype) * scale
                if group_size is not None:
                    q_grouped_mm = q_scaled.to(mm_dtype).reshape(batch_size * kv_heads, group_size * q_len, dim)
                    query_groups = ()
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
                sink, masses = _teacher_leaf_logits(
                    q_scaled, q_grouped_mm, query_groups, restore, k_mm, k_sink, all_pos, query_ids, first, end,
                    chunk_size, config.key_tile_size, group_size, dtype,
                )
                teacher_lse = torch.logaddexp(sink, masses.logsumexp(-1, keepdim=True)) if streaming else None
            for index, (lk, lb) in enumerate(level_pairs):
                width = chunk_size ** (index + 1)
                if end <= width + 1:
                    break
                if index:
                    masses = _pool_log_mass(masses, chunk_size)
                if scales is not None:
                    touched[index] = True
                sums[index] = sums[index] + _level_kl(
                    q_tile, q_grouped_mm, query_groups, restore, batch_size, kv_heads, group_size, q_len,
                    lk, lb, sink, masses, teacher_lse, all_pos, query_ids, first, end, width,
                    config.node_tile_size, row_lengths, n_offsets, scale,
                    use_triton_nodes=use_triton_nodes,
                    grad_k=grad_ks[index] if scales is not None else None,
                    grad_b=grad_bs[index] if scales is not None else None,
                    level_scale=scales[index] if scales is not None else None,
                )

    if scales is not None and any(touched):
        del level_pairs, k_mm, k_sink
        orig_levels = (
            router.build_tree(k_in, positions, rotate_queries=rotate_queries).levels
            if recompute_tree
            else saved_levels
        )
        original: list[Tensor] = []
        grads: list[Tensor] = []
        for index, orig_level in enumerate(orig_levels):
            if touched[index]:
                original.extend((orig_level.keys, orig_level.biases))
                grads.extend((grad_ks[index].to(orig_level.keys.dtype), grad_bs[index].to(orig_level.biases.dtype)))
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
