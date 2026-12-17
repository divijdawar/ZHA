"""Differentiable prefill and decode construction for ZHA key-summary trees."""

from collections.abc import Callable
from dataclasses import dataclass
from math import sqrt

import torch
from torch import Tensor

RotateQueries = Callable[[Tensor, Tensor], Tensor]

@dataclass(frozen=True)
class TreeLevel:
    """Nodes at one level; level 0 denotes raw keys.

    keys: [B, Hkv, N, R, D]; raw keys have R=1 for broadcasting.
    biases: [B, Hkv, N, R].
    spans: [N, 2], half-open indices into the original token sequence.
    end_positions: [B, N], native position IDs of each span's final token.
    """

    level: int
    keys: Tensor
    biases: Tensor
    spans: Tensor
    end_positions: Tensor

@dataclass(frozen=True)
class TreeState:
    """Complete summary levels and pending groups for prefill and decode, excluding sink 0.

    levels[i] contains complete nodes at level i+1.
    pending[i] holds the leftover children for constructing level i+1.
    Construction stops when no complete parent can be formed. The last
    complete level is retained even if its nodes have no parent.
    Raw KV remains owned by the caller.
    """

    levels: tuple[TreeLevel, ...]
    pending: tuple[TreeLevel, ...]
    chunk_size: int
    max_depth: int
    sequence_length: int
    sink_index: int = 0

class _LevelBuffer:
    """Geometric-capacity copy-on-write storage for append-only tree levels."""

    def __init__(self, keys: Tensor, biases: Tensor, spans: Tensor, end_positions: Tensor, used: int) -> None:
        self.keys = keys
        self.biases = biases
        self.spans = spans
        self.end_positions = end_positions
        self.used = used

    @property
    def capacity(self) -> int:
        return self.keys.shape[2]

def _next_capacity(needed: int) -> int:
    return max(8, 1 << (needed - 1).bit_length())

def _slice_nodes(nodes: TreeLevel, start: int, *, clone: bool = False) -> TreeLevel:
    keys = nodes.keys[:, :, start:]
    biases = nodes.biases[:, :, start:]
    spans = nodes.spans[start:]
    end_positions = nodes.end_positions[:, start:]
    if clone:
        # Detach the tiny remainder from a much larger prefill storage buffer.
        keys = keys.clone()
        spans = spans.clone()
        end_positions = end_positions.clone()
    return TreeLevel(
        level=nodes.level,
        keys=keys,
        biases=biases,
        spans=spans,
        end_positions=end_positions,
    )

def _summarize_children(
    keys: Tensor,
    biases: Tensor,
    references: Tensor,
    *,
    zero_biases: bool = False,
) -> tuple[Tensor, Tensor]:
    """Merge C children per reference; raw keys broadcast their R=1 axis."""
    keys = keys.to(dtype=references.dtype)
    scale = 1.0 / sqrt(keys.shape[-1])
    if keys.shape[-2] == 1:
        raw_keys = keys.squeeze(-2)
        scores = torch.matmul(references, raw_keys.transpose(-1, -2)) * scale
        if zero_biases:
            log_weights = torch.log_softmax(scores, dim=-1)
        else:
            biases_t = biases.to(dtype=references.dtype).transpose(-1, -2)
            log_weights = torch.log_softmax(scores + biases_t, dim=-1)
        weights = log_weights.exp()
        summary_keys = torch.matmul(weights, raw_keys)
    else:
        keys_r = keys.transpose(-3, -2)
        scores = torch.matmul(references.unsqueeze(-2), keys_r.transpose(-1, -2)).squeeze(-2) * scale
        if zero_biases:
            log_weights = torch.log_softmax(scores, dim=-1)
        else:
            biases_t = biases.to(dtype=references.dtype).transpose(-1, -2)
            log_weights = torch.log_softmax(scores + biases_t, dim=-1)
        weights = log_weights.exp()
        summary_keys = torch.matmul(weights.unsqueeze(-2), keys_r).squeeze(-2)
    safe_log_weights = log_weights.masked_fill(log_weights.isneginf(), 0.0)
    if zero_biases:
        summary_biases = -(weights * safe_log_weights).sum(dim=-1)
    else:
        summary_biases = (weights * (biases_t - safe_log_weights)).sum(dim=-1)
    return summary_keys, summary_biases

def _append_nodes(existing: TreeLevel, incoming: TreeLevel) -> TreeLevel:
    if existing.keys.shape[2] == 0:
        return incoming
    return TreeLevel(
        level=existing.level,
        keys=torch.cat((existing.keys, incoming.keys), dim=2),
        biases=torch.cat((existing.biases, incoming.biases), dim=2),
        spans=torch.cat((existing.spans, incoming.spans), dim=0),
        end_positions=torch.cat((existing.end_positions, incoming.end_positions), dim=1),
    )

def _append_level(
    existing: TreeLevel,
    incoming: TreeLevel,
    buf: _LevelBuffer | None,
) -> tuple[TreeLevel, _LevelBuffer | None]:
    old_n = existing.keys.shape[2]
    add_n = incoming.keys.shape[2]
    if old_n == 0:
        return incoming, None
    if add_n == 0:
        return existing, buf
    if torch.is_grad_enabled() or existing.keys.requires_grad or incoming.keys.requires_grad:
        return _append_nodes(existing, incoming), None

    needed = old_n + add_n
    if buf is not None and buf.used == old_n and needed <= buf.capacity:
        buf.keys[:, :, old_n:needed].copy_(incoming.keys)
        buf.biases[:, :, old_n:needed].copy_(incoming.biases)
        buf.spans[old_n:needed].copy_(incoming.spans)
        buf.end_positions[:, old_n:needed].copy_(incoming.end_positions)
        buf.used = needed
    else:
        cap = _next_capacity(needed)
        keys_buf = existing.keys.new_empty((*existing.keys.shape[:2], cap, *existing.keys.shape[3:]))
        biases_buf = existing.biases.new_empty((*existing.biases.shape[:2], cap, *existing.biases.shape[3:]))
        spans_buf = existing.spans.new_empty((cap, 2))
        pos_buf = existing.end_positions.new_empty((existing.end_positions.shape[0], cap))
        keys_buf[:, :, :old_n].copy_(existing.keys)
        keys_buf[:, :, old_n:needed].copy_(incoming.keys)
        biases_buf[:, :, :old_n].copy_(existing.biases)
        biases_buf[:, :, old_n:needed].copy_(incoming.biases)
        spans_buf[:old_n].copy_(existing.spans)
        spans_buf[old_n:needed].copy_(incoming.spans)
        pos_buf[:, :old_n].copy_(existing.end_positions)
        pos_buf[:, old_n:needed].copy_(incoming.end_positions)
        buf = _LevelBuffer(keys_buf, biases_buf, spans_buf, pos_buf, needed)

    level = TreeLevel(
        level=existing.level,
        keys=buf.keys[:, :, :needed],
        biases=buf.biases[:, :, :needed],
        spans=buf.spans[:needed],
        end_positions=buf.end_positions[:, :needed],
    )
    return level, buf

def _build_parents(
    children: TreeLevel,
    references: Tensor,
    chunk_size: int,
    rotate_queries: RotateQueries | None,
) -> TreeLevel:
    """Build complete parents with the same positional and merge rules in both paths."""
    batch, heads, count, child_refs, dim = children.keys.shape
    count //= chunk_size
    complete = count * chunk_size
    end_positions = children.end_positions[:, chunk_size - 1:complete:chunk_size]
    zero_biases = children.level == 0 and not children.biases.requires_grad
    inverse_rotate = getattr(rotate_queries, "_inverse_rotate", None) if rotate_queries is not None else None
    with torch.autocast(device_type=children.keys.device.type, enabled=False):
        if (
            zero_biases
            and child_refs == 1
            and chunk_size < references.shape[1]
            and inverse_rotate is not None
            and not children.keys.requires_grad
        ):
            # When C < R and rotation is orthogonal RoPE, <R(p) r, k> = <r, R(-p) k>
            # avoids expanding and rotating [Hkv, R, D] references across every node.
            raw_keys = children.keys[:, :, :complete].squeeze(-2).reshape(batch, heads, count, chunk_size, dim).to(references.dtype)
            with torch.no_grad():
                rot_keys = inverse_rotate(raw_keys, end_positions)
            if rot_keys.shape != raw_keys.shape or rot_keys.dtype != references.dtype or rot_keys.device != references.device:
                raise ValueError("rotate_queries inverse must preserve key shape, dtype, and device")
            scores = torch.matmul(references[None, :, None], rot_keys.transpose(-1, -2)) * (1.0 / sqrt(dim))
            log_weights = torch.log_softmax(scores, dim=-1)
            weights = log_weights.exp()
            summary_keys = torch.matmul(weights, raw_keys)
            safe_log_weights = log_weights.masked_fill(log_weights.isneginf(), 0.0)
            summary_biases = -(weights * safe_log_weights).sum(dim=-1)
        else:
            node_references = references[None, :, None, :, :].expand(batch, heads, count, -1, -1)
            if rotate_queries is not None:
                rotated = rotate_queries(node_references, end_positions)
                if (rotated.shape != node_references.shape or rotated.dtype != references.dtype or rotated.device != references.device):
                    raise ValueError("rotate_queries must preserve query shape, dtype, and device")
                node_references = rotated

            grouped_keys = children.keys[:, :, :complete].reshape(batch, heads, count, chunk_size, child_refs, dim)
            grouped_biases = children.biases[:, :, :complete].reshape(batch, heads, count, chunk_size, child_refs)
            summary_keys, summary_biases = _summarize_children(
                grouped_keys, grouped_biases, node_references, zero_biases=zero_biases,
            )
    spans = torch.stack((children.spans[:complete:chunk_size, 0], children.spans[chunk_size - 1:complete:chunk_size, 1]), dim=-1)
    return TreeLevel(children.level + 1, summary_keys, summary_biases, spans, end_positions)

def prefill(
    keys: Tensor,
    reference_queries: Tensor,
    chunk_size: int,
    depth: int,
    positions: Tensor | None = None,
    rotate_queries: RotateQueries | None = None,
) -> TreeState:
    """Build complete nodes bottom-up for an equal-length, unpadded batch.

    keys: [B, Hkv, T, D], after native key normalization and positional encoding.
    reference_queries: [Hkv, R, D], shared across nodes and tree levels.
    positions: [T] or [B, T]; defaults to 0..T-1.
    rotate_queries: optional native RoPE callback (queries, end_positions).
        Receives queries [B, Hkv, N, R, D] and positions [B, N]; must return
        the same query shape, dtype, and device. Required for RoPE models.

    The sink at token index 0 is excluded from construction. All input tokens
    must be valid; padding and packed documents are not supported yet.
    Reductions and summaries use FP32, or FP64 when either input is FP64.
    Construction preserves gradients to references through every level.
    """
    if keys.ndim != 4 or not keys.is_floating_point():
        raise ValueError("keys must be floating point with shape [B, Hkv, T, D]")
    batch, heads, length, dim = keys.shape
    if min(batch, heads, length, dim) < 1:
        raise ValueError("keys dimensions must be nonzero")
    if (
        reference_queries.ndim != 3
        or reference_queries.shape[0] != heads
        or reference_queries.shape[-1] != dim
        or reference_queries.shape[1] < 1
        or not reference_queries.is_floating_point()
    ):
        raise ValueError("reference_queries must have shape [Hkv, R, D] with R >= 1")
    if reference_queries.device != keys.device:
        raise ValueError("keys and reference_queries must be on the same device")
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 2:
        raise ValueError("chunk_size must be an integer >= 2")
    if isinstance(depth, bool) or not isinstance(depth, int) or depth < 1:
        raise ValueError("depth must be an integer >= 1")

    if positions is None:
        positions = torch.arange(length, device=keys.device).expand(batch, -1)
    elif positions.shape == (length,):
        positions = positions.unsqueeze(0).expand(batch, -1)
    if positions.shape != (batch, length):
        raise ValueError("positions must have shape [T] or [B, T]")
    if positions.device != keys.device or positions.dtype not in (torch.int32, torch.int64):
        raise ValueError("positions must be integer IDs on the same device as keys")

    dtype = (torch.float64 if torch.float64 in (keys.dtype, reference_queries.dtype) else torch.float32)
    references = reference_queries.to(dtype=dtype)
    indices = torch.arange(1, length, device=keys.device)
    children = TreeLevel(
        level=0,
        keys=keys[:, :, 1:, None, :],
        biases=torch.zeros((), dtype=dtype, device=keys.device).expand(batch, heads, length - 1, 1),
        spans=torch.stack((indices, indices + 1), dim=-1),
        end_positions=positions[:, 1:],
    )
    levels: list[TreeLevel] = []
    pending: list[TreeLevel] = []

    for level_index in range(depth):
        count = children.keys.shape[2] // chunk_size
        complete = count * chunk_size
        pending.append(_slice_nodes(children, complete, clone=(level_index == 0 and not children.keys.requires_grad)))
        if count == 0:
            break

        children = _build_parents(children, references, chunk_size, rotate_queries)
        levels.append(children)

    return TreeState(tuple(levels), tuple(pending), chunk_size, depth, length)

def append_decode_tree(
    state: TreeState,
    new_keys: Tensor,
    reference_queries: Tensor,
    positions: Tensor,
    rotate_queries: RotateQueries | None = None,
) -> TreeState:
    """Append one key per batch element and propagate newly completed groups.

    new_keys: [B, Hkv, 1, D], with the same native encoding/dtype as prefill.
    positions: [1] or [B, 1], native IDs with the prefill position dtype.
    References and rotation settings must remain unchanged for the cache's
    lifetime. Raw K/V cache updates remain the caller's responsibility.

    Returns a new state without mutating the input state. Existing summaries
    are reused; only complete new groups are summarized. Growing level storage
    uses geometric-capacity copy-on-write buffers when gradients are disabled.
    """
    if not state.pending or state.sequence_length < 1:
        raise ValueError("state must be initialized by prefill")
    previous = state.pending[0]
    if new_keys.ndim != 4 or new_keys.shape[2] != 1 or not new_keys.is_floating_point():
        raise ValueError("new_keys must be floating point with shape [B, Hkv, 1, D]")
    batch, heads, _, dim = new_keys.shape
    if (batch, heads, dim) != (previous.keys.shape[0], previous.keys.shape[1], previous.keys.shape[-1]):
        raise ValueError("new_keys must preserve the prefill batch, head count, and head dimension")
    if new_keys.dtype != previous.keys.dtype or new_keys.device != previous.keys.device:
        raise ValueError("new_keys must preserve the prefill key dtype and device")
    if (
        reference_queries.ndim != 3
        or reference_queries.shape[0] != heads
        or reference_queries.shape[-1] != dim
        or reference_queries.shape[1] < 1
        or not reference_queries.is_floating_point()
    ):
        raise ValueError("reference_queries must have shape [Hkv, R, D] with R >= 1")
    if reference_queries.device != new_keys.device:
        raise ValueError("new_keys and reference_queries must be on the same device")
    if state.levels and reference_queries.shape[1] != state.levels[0].keys.shape[3]:
        raise ValueError("reference count must match the existing summaries")
    dtype = (torch.float64 if torch.float64 in (new_keys.dtype, reference_queries.dtype) else torch.float32)
    if dtype != previous.biases.dtype:
        raise ValueError("reference_queries must preserve the prefill accumulation dtype")

    if positions.shape == (1,):
        positions = positions.unsqueeze(0).expand(batch, -1)
    if positions.shape != (batch, 1):
        raise ValueError("positions must have shape [1] or [B, 1]")
    if positions.device != new_keys.device or positions.dtype != previous.end_positions.dtype:
        raise ValueError("positions must preserve the prefill position dtype and device")

    incoming = TreeLevel(
        level=0,
        keys=new_keys.unsqueeze(3),
        biases=previous.biases.new_zeros((batch, heads, 1, 1)),
        spans=torch.arange(state.sequence_length, state.sequence_length + 2, device=new_keys.device).unsqueeze(0),
        end_positions=positions,
    )
    references = reference_queries.to(dtype=dtype)
    levels, pending = list(state.levels), list(state.pending)
    prev_buffers: tuple[_LevelBuffer | None, ...] = getattr(state, "_buffers", (None,) * len(levels))
    buffers: list[_LevelBuffer | None] = list(prev_buffers)

    for index in range(state.max_depth):
        children = _append_nodes(pending[index], incoming) if index < len(pending) else incoming
        complete = (children.keys.shape[2] // state.chunk_size) * state.chunk_size
        remainder = _slice_nodes(children, complete)
        if index < len(pending):
            pending[index] = remainder
        else:
            pending.append(remainder)
        if complete == 0:
            break

        incoming = _build_parents(children, references, state.chunk_size, rotate_queries)
        if index < len(levels):
            merged, buf = _append_level(levels[index], incoming, buffers[index])
            levels[index] = merged
            buffers[index] = buf
        else:
            levels.append(incoming)
            buffers.append(None)

    result = TreeState(tuple(levels), tuple(pending), state.chunk_size, state.max_depth, state.sequence_length + 1, state.sink_index)
    object.__setattr__(result, "_buffers", tuple(buffers))
    return result
