"""Precision, input contracts, and resource limits on public entry points."""

import pytest
import torch
from torch.nn.functional import scaled_dot_product_attention

from zha import Selection, ZHA, ZHAConfig, append_decode_tree, prefill, route, sparse_attention

def _layer(*, kv_heads=1, dtype=torch.float32, **config):
    layer = ZHA(ZHAConfig(**({"chunk_size": 2, "num_references": 2} | config)),
                kv_heads=kv_heads, head_dim=4, device="cpu", dtype=dtype)
    with torch.no_grad():
        layer.reference_queries.zero_()
    return layer

@pytest.fixture
def close_scores():
    layer = _layer(p=0.49)
    keys = torch.zeros(1, 1, 6, 4)
    keys[..., 0] = torch.tensor([0.0, 0.999, 0.999, 1.0, 1.0, 0.0])
    queries = torch.zeros(1, 1, 1, 4)
    queries[..., 0] = 2.0
    return layer, keys, queries

def test_per_call_threshold_overrides_route_and_forward(close_scores):
    layer, keys, queries = close_scores
    state = layer.build_tree(keys)
    cutoff = torch.tensor([5])
    values = torch.tensor([0.0, -3.0, 1.0, 7.0, 10.0, 2.0]).reshape(1, 1, 6, 1)

    sparse_ids = [0, 3, 4, 5]
    assert layer.route(queries, state, cutoff).token_indices.tolist() == sparse_ids
    assert layer.route(queries, state, cutoff, p=1).token_indices.tolist() == list(range(6))
    output = layer(queries, keys, values, state, cutoff, p=1)
    torch.testing.assert_close(output, scaled_dot_product_attention(queries, keys, values))
    assert layer.route(queries, state, cutoff).token_indices.tolist() == sparse_ids

@torch.no_grad()
def test_exported_tree_build_and_append_preserve_fp32_under_autocast(close_scores):
    layer, keys, _ = close_scores
    positions = torch.arange(6, dtype=torch.int32) + 51
    expected = layer.build_tree(keys, positions)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        built = prefill(keys, layer.reference_queries, 2, 1, positions)
        incremental = prefill(keys[:, :, :2], layer.reference_queries, 2, 1, positions[:2])
        wrapped = layer.build_tree(keys[:, :, :2], positions[:2])
        for index in range(2, 6):
            incoming, position = keys[:, :, index:index + 1], positions[index:index + 1]
            incremental = append_decode_tree(incremental, incoming, layer.reference_queries, position)
            wrapped = layer.append_tree(wrapped, incoming, position)
    for tree in (built, incremental, wrapped):
        for actual, target in zip(tree.levels + tree.pending, expected.levels + expected.pending, strict=True):
            for field in ("keys", "biases", "spans", "end_positions"):
                torch.testing.assert_close(getattr(actual, field), getattr(target, field), rtol=0, atol=0)

def test_exported_route_preserves_close_score_order_under_autocast(close_scores):
    layer, keys, queries = close_scores
    state = layer.build_tree(keys)
    cutoff = torch.tensor([5], dtype=torch.int32)
    ordinary = route(queries, state, cutoff, p=0.49)
    assert ordinary.token_indices.tolist() == [0, 3, 4, 5]
    with torch.autocast("cpu", dtype=torch.bfloat16):
        for result in (route(queries, state, cutoff, p=0.49), layer.route(queries, state, cutoff)):
            torch.testing.assert_close(result.token_indices, ordinary.token_indices, rtol=0, atol=0)
            torch.testing.assert_close(result.row_offsets, ordinary.row_offsets, rtol=0, atol=0)

@pytest.mark.parametrize("autocast", [False, True], ids=["no-autocast", "autocast"])
@pytest.mark.parametrize(
    "q_dtype,k_dtype,v_dtype,summary_dtype",
    [
        pytest.param(torch.float32, torch.float32, torch.float32, torch.float32, id="fp32"),
        pytest.param(torch.bfloat16, torch.bfloat16, torch.bfloat16, torch.float32, id="bf16"),
        pytest.param(torch.float32, torch.float64, torch.float64, torch.float64, id="mixed-fp64"),
    ],
)
def test_noncontiguous_inference_and_gradients_match_dense(q_dtype, k_dtype, v_dtype, summary_dtype, autocast):
    generator = torch.Generator().manual_seed(23)
    queries = torch.randn(2, 1, 2, 8, generator=generator).to(q_dtype)[..., ::2].requires_grad_()
    keys = torch.randn(2, 1, 5, 8, generator=generator).to(k_dtype)[..., ::2].requires_grad_()
    values = torch.randn(2, 1, 5, 6, generator=generator).to(v_dtype)[..., ::2].requires_grad_()
    inputs = queries, keys, values
    assert all(not tensor.is_contiguous() for tensor in inputs)
    layer = _layer(p=1)
    cutoffs = torch.tensor([[1, 3], [2, 4]])
    mask = torch.arange(5) <= cutoffs[:, None, :, None]
    dense_inputs = tuple(tensor.detach().double().requires_grad_() for tensor in inputs)
    expected = scaled_dot_product_attention(*dense_inputs, attn_mask=mask)
    upstream = torch.linspace(-0.7, 0.9, expected.numel(), dtype=v_dtype).reshape_as(expected)
    expected_gradients = torch.autograd.grad(expected, dense_inputs, upstream.double())

    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
        with torch.no_grad():
            state = layer.build_tree(keys)
            exported = prefill(keys, layer.reference_queries, 2, 1)
        selected = route(queries, exported, cutoffs, p=1)
        module_selected = layer.route(queries, state, cutoffs)
        results = (layer(*inputs, state, cutoffs), sparse_attention(*inputs, selected))

    for tree in (state, exported):
        assert tree.levels[0].keys.dtype == tree.levels[0].biases.dtype == summary_dtype
        assert tree.pending[0].keys.dtype == k_dtype
    torch.testing.assert_close(state.levels[0].keys, exported.levels[0].keys, rtol=0, atol=0)
    torch.testing.assert_close(selected.row_offsets, module_selected.row_offsets, rtol=0, atol=0)
    torch.testing.assert_close(selected.token_indices, module_selected.token_indices, rtol=0, atol=0)
    for output in results:
        assert output.dtype == v_dtype
        torch.testing.assert_close(output, expected.to(v_dtype))
        gradients = torch.autograd.grad(output, inputs, upstream)
        for actual, target in zip(gradients, expected_gradients, strict=True):
            # K/V gradient contributions from different rows can round before summation.
            tolerance = dict(rtol=2e-2, atol=2e-3) if actual.dtype == torch.bfloat16 else {}
            torch.testing.assert_close(actual, target.to(actual.dtype), **tolerance)

@pytest.mark.parametrize(
    "field,value,message",
    [
        ("chunk_size", 1, "chunk_size"),
        ("depth", 0, "depth"),
        ("num_references", 0, "num_references"),
        ("max_gather_bytes", 0, "max_gather_bytes"),
        ("p", 0.0, "p must satisfy"),
        ("p", float("nan"), "p must satisfy"),
        ("backend", "unknown", "reference backend"),
    ],
)
def test_config_rejects_invalid_settings(field, value, message):
    with pytest.raises(ValueError, match=message):
        ZHAConfig(**{field: value})

@pytest.mark.parametrize(
    "cutoffs,message",
    [
        (torch.tensor([-1]), "within the cached sequence"),
        (torch.tensor([6]), "within the cached sequence"),
        (torch.tensor([2.0]), "integer cache indices"),
        (torch.tensor([0, 2]), "integer cache indices"),
    ],
)
def test_route_rejects_invalid_cutoffs(close_scores, cutoffs, message):
    layer, keys, queries = close_scores
    state = layer.build_tree(keys)
    with pytest.raises(ValueError, match=message):
        layer.route(queries, state, cutoffs)
    with pytest.raises(ValueError, match=message):
        route(queries, state, cutoffs)

@pytest.mark.parametrize(
    "mapping,message",
    [
        (None, "Hq must be divisible"),
        (torch.tensor([0, 1]), "head_to_kv must be an integer tensor"),
        (torch.tensor([0.0, 1.0, 0.0]), "head_to_kv must be an integer tensor"),
        (torch.tensor([0, -1, 0]), "invalid KV head index"),
        (torch.tensor([0, 2, 0]), "invalid KV head index"),
    ],
)
def test_public_routing_and_attention_reject_invalid_head_maps(mapping, message):
    layer = _layer(kv_heads=2)
    queries = torch.zeros(1, 3, 1, 4)
    keys = torch.zeros(1, 2, 3, 4)
    values = torch.zeros(1, 2, 3, 3)
    state = layer.build_tree(keys)
    cutoffs = torch.tensor([2])
    selection = Selection(torch.tensor([0, 0, 0]), torch.arange(4), (1, 1, 3))
    with pytest.raises(ValueError, match=message):
        layer.route(queries, state, cutoffs, head_to_kv=mapping)
    with pytest.raises(ValueError, match=message):
        route(queries, state, cutoffs, head_to_kv=mapping)
    with pytest.raises(ValueError, match=message):
        sparse_attention(queries, keys, values, selection, head_to_kv=mapping)

@pytest.mark.parametrize("positions,message", [
    (torch.arange(5), "positions must have shape"),
    (torch.arange(6, dtype=torch.float32), "positions must be integer IDs"),
])
def test_tree_build_rejects_invalid_positions(close_scores, positions, message):
    layer, keys, _ = close_scores
    with pytest.raises(ValueError, match=message):
        layer.build_tree(keys, positions)
    with pytest.raises(ValueError, match=message):
        prefill(keys, layer.reference_queries, 2, 1, positions)

def test_tree_build_rejects_callback_with_wrong_shape(close_scores):
    layer, keys, _ = close_scores

    def wrong_shape(queries, _positions):
        return queries[..., :1]

    with pytest.raises(ValueError, match="rotate_queries must preserve query shape"):
        layer.build_tree(keys, rotate_queries=wrong_shape)

@pytest.mark.parametrize(
    "step_size,key_dtype,positions,message",
    [
        (2, torch.float32, torch.tensor([2]), "new_keys must be floating point with shape"),
        (1, torch.float64, torch.tensor([2]), "preserve the prefill key dtype"),
        (1, torch.float32, torch.tensor([2, 3]), "positions must have shape"),
        (1, torch.float32, torch.tensor([2], dtype=torch.int32), "preserve the prefill position dtype"),
    ],
)
def test_append_rejects_incompatible_keys_or_positions(close_scores, step_size, key_dtype, positions, message):
    layer, keys, _ = close_scores
    state = layer.build_tree(keys[:, :, :2])
    incoming = keys[:, :, 2:2 + step_size].to(key_dtype)
    with pytest.raises(ValueError, match=message):
        layer.append_tree(state, incoming, positions)
    with pytest.raises(ValueError, match=message):
        append_decode_tree(state, incoming, layer.reference_queries, positions)

@pytest.mark.parametrize("short_cache,message", [
    ("keys", "KV cache length must match the tree sequence length"),
    ("values", "values must have shape"),
])
def test_forward_rejects_desynchronized_cache(close_scores, short_cache, message):
    layer, keys, queries = close_scores
    state = layer.build_tree(keys)
    values = torch.ones(1, 1, keys.shape[2], 3)
    if short_cache == "keys":
        keys = keys[:, :, :-1]
    else:
        values = values[:, :, :-1]
    with pytest.raises(ValueError, match=message):
        layer(queries, keys, values, state, torch.tensor([3]))

@pytest.fixture
def manual_attention_inputs():
    return torch.zeros(1, 1, 2, 1), torch.zeros(1, 1, 3, 1), torch.tensor([[[[0.0], [2.0], [4.0]]]])

def test_manual_selection_allows_unsorted_ids_and_reuse_across_rows(manual_attention_inputs):
    selection = Selection(torch.tensor([1, 0, 1, 2], dtype=torch.int32),
                          torch.tensor([0, 2, 4], dtype=torch.int32), (1, 2, 1))
    output = sparse_attention(*manual_attention_inputs, selection)
    torch.testing.assert_close(output, torch.tensor([[[[1.0], [3.0]]]]), rtol=0, atol=0)

@pytest.mark.parametrize(
    "ids,offsets,message",
    [
        ([0, 1], [0, 0, 2], "nonempty selection per row"),
        ([0, 1], [0, 3, 2], "nonempty selection per row"),
        ([0, 1], [1, 2, 3], "row_offsets must span"),
        ([0, 1], [0, 1, 3], "row_offsets must span"),
        ([0, 1], [0, 2], "row_offsets must be an integer tensor"),
        ([-1, 0], [0, 1, 2], "within the KV cache"),
        ([0, 3], [0, 1, 2], "within the KV cache"),
        ([0, 0, 1], [0, 2, 3], "unique within each row"),
    ],
)
def test_attention_rejects_invalid_manual_selection(manual_attention_inputs, ids, offsets, message):
    selection = Selection(torch.tensor(ids), torch.tensor(offsets), (1, 2, 1))
    with pytest.raises(ValueError, match=message):
        sparse_attention(*manual_attention_inputs, selection)

@pytest.mark.parametrize("dtype,row_bytes", [
    (torch.float32, 112),
    (torch.float64, 224),
    (torch.bfloat16, 112),
], ids=["fp32", "fp64", "bf16-accumulates-fp32"])
def test_gather_budget_boundary_is_per_row_in_accumulation_dtype(dtype, row_bytes):
    # Two rows have two and four tokens; only the largest row must fit.
    queries = torch.zeros(1, 1, 2, 4, dtype=dtype)
    keys = torch.zeros(1, 1, 4, 4, dtype=dtype)
    values = torch.ones(1, 1, 4, 3, dtype=dtype)
    cutoffs = torch.tensor([1, 3])
    layer = _layer(p=1, max_gather_bytes=row_bytes)
    state = layer.build_tree(keys)
    output = layer(queries, keys, values, state, cutoffs)
    torch.testing.assert_close(output, torch.ones(1, 1, 2, 3, dtype=dtype), rtol=0, atol=0)
    limited = _layer(p=1, max_gather_bytes=row_bytes - 1)
    with pytest.raises(ValueError, match="a selected row exceeds max_gather_bytes"):
        limited(queries, keys, values, state, cutoffs)

def test_route_rejects_bool_threshold(close_scores):
    layer, keys, queries = close_scores
    state = layer.build_tree(keys)
    cutoff = torch.tensor([4])
    with pytest.raises(ValueError, match="p must satisfy"):
        route(queries, state, cutoff, p=True)
    with pytest.raises(ValueError, match="p must satisfy"):
        layer.route(queries, state, cutoff, p=True)

def test_forward_rejects_mismatched_key_batch_before_routing(close_scores, monkeypatch):
    layer, keys, queries = close_scores
    state = layer.build_tree(keys)
    bad_keys = keys.expand(2, -1, -1, -1)
    bad_values = torch.ones(2, 1, keys.shape[2], 3)

    def fail_if_called(*_args, **_kwargs):
        raise AssertionError("route should not run when key batch mismatches the tree")

    monkeypatch.setattr(layer, "route", fail_if_called)
    with pytest.raises(ValueError, match="KV cache batch size must match"):
        layer(queries, bad_keys, bad_values, state, torch.tensor([4]))
