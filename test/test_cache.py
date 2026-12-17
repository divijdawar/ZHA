"""Causality and request-local decode through the public module."""

import pytest
import torch

from zha import ZHA, ZHAConfig

def _rotate(queries, positions):
    angle = 0.11 * positions[:, None, :, None, None].to(queries.dtype)
    x, y = queries[..., ::2], queries[..., 1::2]
    return torch.stack((x * angle.cos() - y * angle.sin(), x * angle.sin() + y * angle.cos()), dim=-1).flatten(-2)

@pytest.fixture
def layer():
    config = ZHAConfig(chunk_size=2, depth=3, num_references=2, p=0.63)
    layer = ZHA(config, kv_heads=2, head_dim=4, device="cpu", dtype=torch.float64)
    generator = torch.Generator().manual_seed(127)
    with torch.no_grad():
        layer.reference_queries.copy_(torch.randn(2, 2, 4, generator=generator, dtype=torch.float64))
    return layer

def _prompt(seed, offset):
    generator = torch.Generator().manual_seed(seed)
    keys = torch.randn(2, 2, 12, 4, generator=generator, dtype=torch.float64)
    values = torch.randn(2, 2, 12, 3, generator=generator, dtype=torch.float64)
    queries = torch.randn(2, 3, 12, 4, generator=generator, dtype=torch.float64)
    positions = torch.arange(12) + torch.tensor([[offset], [offset + 41]])
    return queries, keys, values, positions

def _assert_routes_equal(actual, expected):
    assert actual.shape == expected.shape
    torch.testing.assert_close(actual.row_offsets, expected.row_offsets, rtol=0, atol=0)
    torch.testing.assert_close(actual.token_indices, expected.token_indices, rtol=0, atol=0)

@pytest.mark.parametrize("rotate_queries", [None, _rotate], ids=["unrotated", "rotated"])
@torch.no_grad()
def test_interleaved_decode_matches_fresh_prefill_and_full_prompt(layer, rotate_queries):
    prompts = [_prompt(57, 101), _prompt(71, 227)]
    mapping = torch.tensor([1, 0, 1], dtype=torch.int32)
    full_trees = [layer.build_tree(k, pos, rotate_queries=rotate_queries) for _, k, _, pos in prompts]
    caches = []
    for _, keys, values, positions in prompts:
        raw_keys, raw_values = keys[:, :, :1], values[:, :, :1]
        tree = layer.build_tree(raw_keys, positions[:, :1], rotate_queries=rotate_queries)
        caches.append((raw_keys, raw_values, tree))

    for cutoff in range(prompts[0][1].shape[2]):
        for request, (queries, keys, values, positions) in enumerate(prompts):
            q = queries[:, :, cutoff:cutoff + 1]
            index = torch.tensor([cutoff])
            raw_keys, raw_values, tree = caches[request]
            if cutoff:
                new_key, new_value = keys[:, :, cutoff:cutoff + 1], values[:, :, cutoff:cutoff + 1]
                tree = layer.append_tree(tree, new_key, positions[:, cutoff:cutoff + 1], rotate_queries=rotate_queries)
                raw_keys = torch.cat((raw_keys, new_key), dim=2)
                raw_values = torch.cat((raw_values, new_value), dim=2)
                caches[request] = (raw_keys, raw_values, tree)

            route = layer.route(q, tree, index, head_to_kv=mapping)
            output = layer(q, raw_keys, raw_values, tree, index, head_to_kv=mapping)
            prefix_keys, prefix_values = keys[:, :, :cutoff + 1], values[:, :, :cutoff + 1]
            rebuilt = layer.build_tree(prefix_keys, positions[:, :cutoff + 1], rotate_queries=rotate_queries)
            for expected_keys, expected_values, expected_tree in (
                (prefix_keys, prefix_values, rebuilt),
                (keys, values, full_trees[request]),
            ):
                _assert_routes_equal(route, layer.route(q, expected_tree, index, head_to_kv=mapping))
                expected = layer(q, expected_keys, expected_values, expected_tree, index, head_to_kv=mapping)
                torch.testing.assert_close(output, expected, rtol=1e-11, atol=1e-12)

    # A full-prompt comparison at p=1 would bypass traversal entirely.
    assert (route.row_offsets.diff() < raw_keys.shape[2]).any()

@pytest.mark.parametrize("changed_tensor", ["keys", "values"])
@torch.no_grad()
def test_changing_future_tokens_preserves_earlier_routes_and_outputs(layer, changed_tensor):
    queries, keys, values, positions = _prompt(57, 101)
    # Cutoff 7 is just before token 8 completes the first level-3 node.
    cutoffs = torch.tensor([[3, 7], [6, 7]])
    queries = torch.stack([query[:, row] for query, row in zip(queries, cutoffs, strict=True)])
    mapping = torch.tensor([1, 0, 1])
    tree = layer.build_tree(keys, positions, rotate_queries=_rotate)
    selection = layer.route(queries, tree, cutoffs, head_to_kv=mapping)
    output = layer(queries, keys, values, tree, cutoffs, head_to_kv=mapping)
    assert (selection.row_offsets.diff().reshape(2, 2, 3) < cutoffs[..., None] + 1).any()

    changed_keys, changed_values = keys.clone(), values.clone()
    changed = changed_keys if changed_tensor == "keys" else changed_values
    for batch, row in enumerate(cutoffs):
        future = changed[batch, :, row.max().item() + 1:]
        future.mul_(-100).add_(300)

    changed_tree = layer.build_tree(changed_keys, positions, rotate_queries=_rotate)
    _assert_routes_equal(selection, layer.route(queries, changed_tree, cutoffs, head_to_kv=mapping))
    changed_output = layer(queries, changed_keys, changed_values, changed_tree, cutoffs, head_to_kv=mapping)
    torch.testing.assert_close(output, changed_output, rtol=0, atol=0)
