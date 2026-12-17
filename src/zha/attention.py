"""PyTorch reference attention over the original KV tokens selected by routing."""

from math import sqrt

import torch
from torch import Tensor

from .routing import Selection

def sparse_attention(
    queries: Tensor,
    keys: Tensor,
    values: Tensor,
    selection: Selection,
    head_to_kv: Tensor | None = None,
) -> Tensor:
    """Return attention outputs [B, Hq, Q, Dv] in the values' dtype.

    queries: [B, Hq, Q, D], keys: [B, Hkv, T, D], values: [B, Hkv, T, Dv].
    Q/K must already have the model's normalization and positional encoding.
    selection: packed rows in (batch, query, query head) order, as from route().
        Each row must contain nonempty, unique token indices on the Q/K/V device.
        Selections define the entire mask; causality is provided by route().
    head_to_kv: optional integer [Hq] mapping, identical to the mapping used in
        route(). Defaults to contiguous GQA groups.

    Gradients flow through Q/K/V, not through the discrete selection. Accumulate
    in FP32 (FP64 if any input is FP64), including under autocast. This row-wise
    reference reads offsets/head mappings on CPU and is not a fused GPU kernel.
    """
    if any(tensor.ndim != 4 or not tensor.is_floating_point() for tensor in (queries, keys, values)):
        raise ValueError("Q/K/V must be floating point tensors with four dimensions")
    if min(*queries.shape, *keys.shape, *values.shape) < 1:
        raise ValueError("Q/K/V dimensions must be nonzero")
    batch, heads, count, dim = queries.shape
    kv_heads, length = keys.shape[1:3]
    if keys.shape[0] != batch or keys.shape[-1] != dim or values.shape[:3] != keys.shape[:3]:
        raise ValueError("Q/K must match batch/key dimension; K/V must match batch, heads, and length")
    if keys.device != queries.device or values.device != queries.device:
        raise ValueError("Q/K/V must be on the same device")
    if selection.shape != (batch, count, heads):
        raise ValueError("selection.shape must match (B, Q, Hq)")

    indices, row_offsets = selection.token_indices, selection.row_offsets
    integer_types = (torch.int32, torch.int64)
    if indices.ndim != 1 or indices.dtype not in integer_types or indices.device != queries.device:
        raise ValueError("token_indices must be a 1D integer tensor on the Q/K/V device")
    if row_offsets.shape != (batch * count * heads + 1,) or row_offsets.dtype not in integer_types:
        raise ValueError("row_offsets must be an integer tensor with shape [B * Q * Hq + 1]")
    offsets = row_offsets.detach().cpu().tolist()
    if offsets[0] != 0 or offsets[-1] != indices.numel() or any(end <= start for start, end in zip(offsets, offsets[1:])):
        raise ValueError("row_offsets must span token_indices with a nonempty selection per row")
    if ((indices < 0) | (indices >= length)).any():
        raise ValueError("token_indices must be within the KV cache")

    if head_to_kv is None:
        if heads % kv_heads:
            raise ValueError("Hq must be divisible by Hkv unless head_to_kv is provided")
        mapping = [head // (heads // kv_heads) for head in range(heads)]
    else:
        if head_to_kv.shape != (heads,) or head_to_kv.dtype not in integer_types:
            raise ValueError("head_to_kv must be an integer tensor with shape [Hq]")
        mapping = head_to_kv.detach().cpu().tolist()
        if any(head < 0 or head >= kv_heads for head in mapping):
            raise ValueError("head_to_kv contains an invalid KV head index")

    dtype = torch.float64 if any(tensor.dtype == torch.float64 for tensor in (queries, keys, values)) else torch.float32
    rows = []
    with torch.autocast(device_type=queries.device.type, enabled=False):
        for b in range(batch):
            for q in range(count):
                for head, kv_head in enumerate(mapping):
                    row = (b * count + q) * heads + head
                    token_ids = indices[offsets[row]:offsets[row + 1]]
                    if token_ids.unique().numel() != token_ids.numel():
                        raise ValueError("token_indices must be unique within each row")
                    query = queries[b, head, q].to(dtype=dtype)
                    selected_keys = keys[b, kv_head].index_select(0, token_ids).to(dtype=dtype)
                    selected_values = values[b, kv_head].index_select(0, token_ids).to(dtype=dtype)
                    scores = torch.mv(selected_keys, query) / sqrt(dim)
                    weights = torch.softmax(scores, dim=0)
                    rows.append(weights @ selected_values)
    output = torch.stack(rows).reshape(batch, count, heads, values.shape[-1])
    return output.transpose(1, 2).to(dtype=values.dtype)
