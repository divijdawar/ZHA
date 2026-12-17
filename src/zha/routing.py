"""Model-independent causal routing through a ZHA key-summary tree."""

from dataclasses import dataclass
from math import sqrt

import torch
from torch import Tensor

from .tree import TreeLevel, TreeState

_NODE_BLOCK_SIZE = 256
_DENSE_SCORE_LIMIT = 512

@dataclass(frozen=True)
class Selection:
    """Packed token selections, with rows ordered by (batch, query, query head).

    token_indices: [nnz], logical indices into each batch element's KV cache.
    row_offsets: [B * Q * Hq + 1], offsets delimiting each selection.
    shape: (B, Q, Hq); row = (batch * Q + query) * Hq + head.
    """

    token_indices: Tensor
    row_offsets: Tensor
    shape: tuple[int, int, int]

def _build_head_groups(
    mapping: list[int],
    heads: int,
    kv_heads: int,
    device: torch.device,
) -> tuple[int | None, tuple[tuple[int, Tensor], ...], Tensor | None]:
    if heads % kv_heads == 0:
        group_size = heads // kv_heads
        if mapping == [head // group_size for head in range(heads)]:
            groups = tuple(
                (kv, torch.arange(kv * group_size, (kv + 1) * group_size, dtype=torch.long, device=device))
                for kv in range(kv_heads)
            )
            return group_size, groups, None
    grouped: list[list[int]] = [[] for _ in range(kv_heads)]
    for head, kv in enumerate(mapping):
        grouped[kv].append(head)
    groups = tuple((kv, torch.tensor(head_ids, dtype=torch.long, device=device)) for kv, head_ids in enumerate(grouped) if head_ids)
    order = [head for head_ids in grouped for head in head_ids]
    restore = torch.tensor(order, dtype=torch.long, device=device).argsort()
    return None, groups, restore

def _score_contiguous(
    q_bqh: Tensor,
    level: TreeLevel,
    count: int,
    group_size: int | None,
    groups: tuple[tuple[int, Tensor], ...],
    restore: Tensor | None,
    scale: float,
) -> Tensor:
    """Score nodes 0..count-1 for all (B, Q, Hq) rows in bounded node blocks."""
    batch, q_len, heads, dim = q_bqh.shape
    kv_heads = level.keys.shape[1]
    refs = level.keys.shape[3]
    dtype = q_bqh.dtype
    q_bhq = q_bqh.transpose(1, 2)
    if group_size is not None:
        q_g = q_bhq.reshape(batch, kv_heads, group_size * q_len, dim)
        parts = []
        for start in range(0, count, _NODE_BLOCK_SIZE):
            stop = min(start + _NODE_BLOCK_SIZE, count)
            blk = stop - start
            k_blk = level.keys[:, :, start:stop].to(dtype=dtype).reshape(batch, kv_heads, blk * refs, dim)
            b_blk = level.biases[:, :, start:stop].to(dtype=dtype)
            logits = (torch.matmul(q_g, k_blk.transpose(-1, -2)) * scale).view(batch, kv_heads, group_size, q_len, blk, refs)
            parts.append((logits + b_blk[:, :, None, None]).amax(dim=-1).reshape(batch, heads, q_len, blk))
        return torch.cat(parts, dim=-1).transpose(1, 2).reshape(batch * q_len * heads, count)

    group_scores = []
    for kv, head_ids in groups:
        g = head_ids.numel()
        q_g = q_bhq.index_select(1, head_ids).reshape(batch, g * q_len, dim)
        parts = []
        for start in range(0, count, _NODE_BLOCK_SIZE):
            stop = min(start + _NODE_BLOCK_SIZE, count)
            blk = stop - start
            k_blk = level.keys[:, kv, start:stop].to(dtype=dtype).reshape(batch, blk * refs, dim)
            b_blk = level.biases[:, kv, start:stop].to(dtype=dtype)
            logits = (torch.matmul(q_g, k_blk.transpose(-1, -2)) * scale).view(batch, g, q_len, blk, refs)
            parts.append((logits + b_blk[:, None, None]).amax(dim=-1))
        group_scores.append(torch.cat(parts, dim=-1))
    assert restore is not None
    return torch.cat(group_scores, dim=1).index_select(1, restore).transpose(1, 2).reshape(batch * q_len * heads, count)

def _score_candidates(
    q_bqh: Tensor,
    level: TreeLevel,
    cand_ids: Tensor,
    cand_valid: Tensor,
    max_vis: int,
    group_size: int | None,
    groups: tuple[tuple[int, Tensor], ...],
    restore: Tensor | None,
    scale: float,
) -> Tensor:
    """Score padded candidate node IDs [N, K]; invalid entries receive -inf."""
    batch, q_len, heads, dim = q_bqh.shape
    num_rows, width = cand_ids.shape
    if max_vis <= _DENSE_SCORE_LIMIT or int(cand_valid.sum().item()) * 4 >= num_rows * max_vis:
        dense = _score_contiguous(q_bqh, level, max_vis, group_size, groups, restore, scale)
        safe_ids = cand_ids.clamp(0, max_vis - 1)
        return dense.gather(1, safe_ids).masked_fill(~cand_valid, -torch.inf)

    # Sparse large frontier: score each (batch, kv_head) candidate union once.
    dtype = q_bqh.dtype
    device = q_bqh.device
    refs = level.keys.shape[3]
    out_bqh = torch.full((batch, q_len, heads, width), -torch.inf, dtype=dtype, device=device)
    ids_bqh = cand_ids.view(batch, q_len, heads, width)
    val_bqh = cand_valid.view(batch, q_len, heads, width)
    for b in range(batch):
        for kv, head_ids in groups:
            g = head_ids.numel()
            val_g = val_bqh[b].index_select(1, head_ids).reshape(q_len * g, width)
            flat_valid = val_g.reshape(-1)
            if not flat_valid.any():
                continue
            ids_g = ids_bqh[b].index_select(1, head_ids).reshape(-1)
            unique_ids, inverse = ids_g[flat_valid].unique(return_inverse=True)
            num_unique = unique_ids.numel()
            q_g = q_bqh[b].index_select(1, head_ids).reshape(q_len * g, dim)
            parts = []
            for start in range(0, num_unique, _NODE_BLOCK_SIZE):
                stop = min(start + _NODE_BLOCK_SIZE, num_unique)
                blk_ids = unique_ids[start:stop]
                blk = blk_ids.numel()
                k_blk = level.keys[b, kv].index_select(0, blk_ids).to(dtype=dtype).reshape(blk * refs, dim)
                b_blk = level.biases[b, kv].index_select(0, blk_ids).to(dtype=dtype)
                logits = (q_g @ k_blk.transpose(0, 1) * scale).view(q_len * g, blk, refs)
                parts.append((logits + b_blk[None]).amax(dim=-1))
            union_scores = torch.cat(parts, dim=-1)
            row_idx = torch.arange(q_len * g, device=device)[:, None].expand(q_len * g, width).reshape(-1)[flat_valid]
            scores_flat = torch.full((q_len * g * width,), -torch.inf, dtype=dtype, device=device)
            scores_flat[flat_valid] = union_scores[row_idx, inverse]
            out_bqh[b].index_copy_(1, head_ids, scores_flat.view(q_len, g, width))
    return out_bqh.reshape(num_rows, width)

def _batched_top_p(
    cand_ids: Tensor,
    cand_valid: Tensor,
    scores: Tensor,
    p: float,
    sentinel: int,
    *,
    check_finite: bool,
) -> tuple[Tensor, Tensor]:
    """Select crossing prefixes across all rows and pack kept IDs ascending."""
    if check_finite and not torch.isfinite(scores.masked_fill(~cand_valid, 0.0)).all():
        raise ValueError("routing scores must be finite")
    masked = scores.masked_fill(~cand_valid, -torch.inf)
    sorted_scores, order = masked.sort(dim=-1, descending=True, stable=True)
    sorted_valid = cand_valid.gather(1, order)
    # Accumulate unnormalized masses in FP64 (where supported) to avoid division
    # rounding and FP32 prefix-sum drift at exact crossings.
    accum_dtype = sorted_scores.dtype if sorted_scores.device.type == "mps" else torch.float64
    shifted = sorted_scores.to(dtype=accum_dtype)
    peak = shifted[:, :1].masked_fill(~sorted_valid[:, :1], 0.0)
    masses = (shifted - peak).masked_fill(~sorted_valid, -torch.inf).exp()
    cumulative = masses.cumsum(dim=-1)
    keep = sorted_valid.clone()
    if cand_ids.shape[1] > 1:
        keep[:, 1:] = sorted_valid[:, 1:] & (cumulative[:, :-1] < cumulative[:, -1:] * p)
    kept_ids = cand_ids.gather(1, order)
    packed = kept_ids.masked_fill(~keep, sentinel).sort(dim=-1).values
    max_keep = int(keep.sum(dim=-1).max().item())
    selected_ids = packed[:, :max_keep]
    return selected_ids, selected_ids < sentinel

def _pack_full_prefixes(cutoffs: Tensor, heads: int) -> Selection:
    batch, q_len = cutoffs.shape
    device = cutoffs.device
    lengths = (cutoffs + 1).unsqueeze(-1).expand(batch, q_len, heads).reshape(-1)
    row_offsets = torch.cat((lengths.new_zeros(1), lengths.cumsum(dim=0)))
    total = int(row_offsets[-1].item())
    starts = torch.repeat_interleave(row_offsets[:-1], lengths)
    token_indices = torch.arange(total, dtype=torch.long, device=device) - starts
    return Selection(token_indices, row_offsets, (batch, q_len, heads))

@torch.no_grad()
def route(
    queries: Tensor,
    state: TreeState,
    query_indices: Tensor,
    p: float = 0.95,
    head_to_kv: Tensor | None = None,
    *,
    check_finite: bool = True,
) -> Selection:
    """Return causal token selections for prefill queries or a decode query.

    queries: [B, Hq, Q, D], after native normalization and positional encoding.
    query_indices: [Q] or [B, Q], inclusive logical cache cutoffs, not RoPE IDs.
    head_to_kv: optional integer [Hq] mapping; defaults to contiguous GQA groups.
        Index metadata may be on CPU or the query device and is read on CPU.
    check_finite: verify candidate routing scores are finite once per level.
        Set False on CUDA to skip the per-level host synchronization.

    The state must come from prefill/append_decode_tree, with equal-length,
    unpadded sequences and sink index 0. Selections remain independent per head.
    Only strictly prior complete chunks enter routing; the query's current chunk
    (including its closing token) is retained unconditionally.
    """
    if not state.pending or state.sequence_length < 1 or state.sink_index != 0:
        raise ValueError("state must be initialized by prefill with sink index 0")
    if queries.ndim != 4 or not queries.is_floating_point():
        raise ValueError("queries must be floating point with shape [B, Hq, Q, D]")
    batch, heads, count, dim = queries.shape
    if min(batch, heads, count, dim) < 1:
        raise ValueError("queries dimensions must be nonzero")
    cached = state.pending[0].keys
    if batch != cached.shape[0] or dim != cached.shape[-1]:
        raise ValueError("queries must match the tree batch size and key dimension")
    if queries.device != cached.device:
        raise ValueError("queries and the tree must be on the same device")
    if isinstance(p, bool) or not isinstance(p, (int, float)) or not 0 < p <= 1:
        raise ValueError("p must satisfy 0 < p <= 1")

    if query_indices.shape == (count,):
        query_indices = query_indices.unsqueeze(0).expand(batch, -1)
    if query_indices.shape != (batch, count) or query_indices.dtype not in (torch.int32, torch.int64):
        raise ValueError("query_indices must be integer cache indices with shape [Q] or [B, Q]")
    cutoffs_list = query_indices.detach().cpu().tolist()
    if any(index < 0 or index >= state.sequence_length for row in cutoffs_list for index in row):
        raise ValueError("query_indices must be within the cached sequence")

    kv_heads = cached.shape[1]
    if head_to_kv is None:
        if heads % kv_heads:
            raise ValueError("Hq must be divisible by Hkv unless head_to_kv is provided")
        mapping = [head // (heads // kv_heads) for head in range(heads)]
    else:
        if head_to_kv.shape != (heads,) or head_to_kv.dtype not in (torch.int32, torch.int64):
            raise ValueError("head_to_kv must be an integer tensor with shape [Hq]")
        mapping = head_to_kv.detach().cpu().tolist()
        if any(head < 0 or head >= kv_heads for head in mapping):
            raise ValueError("head_to_kv contains an invalid KV head index")

    device = queries.device
    cutoffs = query_indices.detach().to(device=device, dtype=torch.long)
    chunk_size = state.chunk_size
    depth = len(state.levels)
    max_cutoff = max(index for row in cutoffs_list for index in row)
    if p == 1 or depth == 0 or max_cutoff <= chunk_size:
        return _pack_full_prefixes(cutoffs, heads)

    num_rows = batch * count * heads
    group_size, groups, restore = _build_head_groups(mapping, heads, kv_heads, device)
    offsets = torch.arange(chunk_size, dtype=torch.long, device=device)
    prior = (cutoffs - 1).clamp_min(0)
    visible = [prior.new_zeros((batch, count))]
    for level in range(1, depth + 1):
        visible.append(prior // (chunk_size ** level))
    visible.append(prior.new_zeros((batch, count)))

    score_dtype = torch.float64 if torch.float64 in (queries.dtype, state.levels[0].keys.dtype) else torch.float32
    q_bqh = queries.transpose(1, 2).to(dtype=score_dtype)
    scale = 1.0 / sqrt(dim)
    selected_ids = torch.empty((num_rows, 0), dtype=torch.long, device=device)
    selected_valid = torch.empty((num_rows, 0), dtype=torch.bool, device=device)

    with torch.autocast(device_type=device.type, enabled=False):
        for level in range(depth, 0, -1):
            tree_level = state.levels[level - 1]
            vis_cur = visible[level].unsqueeze(-1).expand(batch, count, heads).reshape(num_rows)
            par_start = chunk_size * visible[level + 1].unsqueeze(-1).expand(batch, count, heads).reshape(num_rows)
            par_count = vis_cur - par_start
            max_par = int(par_count.max().item())
            num_selected = selected_ids.shape[1]

            if num_selected == 0:
                if max_par == 0:
                    continue
                cand_ids = torch.arange(max_par, dtype=torch.long, device=device).unsqueeze(0).expand(num_rows, max_par)
                cand_valid = cand_ids < vis_cur[:, None]
                scores = _score_contiguous(q_bqh, tree_level, max_par, group_size, groups, restore, scale)
            else:
                child_ids = (selected_ids[:, :, None] * chunk_size + offsets[None, None, :]).reshape(num_rows, num_selected * chunk_size)
                child_valid = selected_valid[:, :, None].expand(num_rows, num_selected, chunk_size).reshape(num_rows, num_selected * chunk_size)
                if max_par > 0:
                    par_off = torch.arange(max_par, dtype=torch.long, device=device).unsqueeze(0)
                    par_ids = par_start[:, None] + par_off
                    par_valid = par_off < par_count[:, None]
                    cand_ids = torch.cat((child_ids, par_ids), dim=1)
                    cand_valid = torch.cat((child_valid, par_valid), dim=1)
                else:
                    cand_ids, cand_valid = child_ids, child_valid
                max_vis = int(vis_cur.max().item())
                scores = _score_candidates(
                    q_bqh, tree_level, cand_ids, cand_valid, max_vis, group_size, groups, restore, scale,
                )

            selected_ids, selected_valid = _batched_top_p(
                cand_ids, cand_valid, scores, p, sentinel=tree_level.keys.shape[2], check_finite=check_finite,
            )

    vis_1 = visible[1].unsqueeze(-1).expand(batch, count, heads).reshape(num_rows)
    cut_flat = cutoffs.unsqueeze(-1).expand(batch, count, heads).reshape(num_rows)
    tail_start = 1 + chunk_size * vis_1
    tail_len = (cut_flat + 1 - tail_start).clamp_min(0)
    leaf_counts = selected_valid.sum(dim=-1)
    leaf_token_counts = leaf_counts * chunk_size
    row_lens = 1 + leaf_token_counts + tail_len
    row_offsets = torch.cat((row_lens.new_zeros(1), row_lens.cumsum(dim=0)))
    total = int(row_offsets[-1].item())
    token_indices = torch.empty(total, dtype=torch.long, device=device)

    # Selected leaf IDs are already sorted and strictly disjoint from sink and tail.
    token_indices[row_offsets[:-1]] = state.sink_index
    total_leaf_tokens = int(leaf_token_counts.sum().item())
    if total_leaf_tokens > 0:
        leaf_starts = 1 + selected_ids[selected_valid] * chunk_size
        leaf_tokens = (leaf_starts[:, None] + offsets[None, :]).reshape(-1)
        leaf_offsets = torch.cat((leaf_token_counts.new_zeros(1), leaf_token_counts.cumsum(dim=0)))
        within_leaf = torch.arange(total_leaf_tokens, dtype=torch.long, device=device) - torch.repeat_interleave(
            leaf_offsets[:-1], leaf_token_counts,
        )
        leaf_pos = torch.repeat_interleave(row_offsets[:-1] + 1, leaf_token_counts) + within_leaf
        token_indices[leaf_pos] = leaf_tokens

    total_tail = int(tail_len.sum().item())
    if total_tail > 0:
        tail_offsets = torch.cat((tail_len.new_zeros(1), tail_len.cumsum(dim=0)))
        within_tail = torch.arange(total_tail, dtype=torch.long, device=device) - torch.repeat_interleave(
            tail_offsets[:-1], tail_len,
        )
        tail_pos = torch.repeat_interleave(row_offsets[:-1] + 1 + leaf_token_counts, tail_len) + within_tail
        token_indices[tail_pos] = torch.repeat_interleave(tail_start, tail_len) + within_tail

    return Selection(token_indices, row_offsets, (batch, count, heads))
