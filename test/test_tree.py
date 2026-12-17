"""Independent checks for ZHA summaries, prefill, and decode tree state."""

import math
from dataclasses import asdict

import pytest
import torch

from zha.tree import _summarize_children, append_decode_tree, prefill

_DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))]

def _summary_oracle(keys, biases, references):
    """FP64 scalar oracle; recover bias from log Z minus the reference dot product."""
    keys = keys.detach().cpu().double()
    biases = biases.detach().cpu().double()
    references = references.detach().cpu().double()
    shape = references.shape
    children, child_refs, dim = keys.shape[-3:]
    refs = shape[-2]
    keys = keys.reshape(-1, children, child_refs, dim)
    biases = biases.reshape(-1, children, child_refs)
    references = references.reshape(-1, refs, dim)
    summary_keys = torch.empty_like(references)
    summary_biases = torch.empty(references.shape[:-1], dtype=torch.float64)

    for group in range(references.shape[0]):
        for ref in range(refs):
            child_ref = 0 if child_refs == 1 else ref
            query = references[group, ref].tolist()
            vectors = [keys[group, child, child_ref].tolist() for child in range(children)]
            scores = [math.fsum(q * k for q, k in zip(query, vector)) / math.sqrt(dim) + biases[group, child, child_ref].item() for child, vector in enumerate(vectors)]
            maximum = max(scores)
            masses = [math.exp(score - maximum) for score in scores]
            normalizer = math.fsum(masses)
            weights = [mass / normalizer for mass in masses]
            vector = [math.fsum(weight * child[d] for weight, child in zip(weights, vectors)) for d in range(dim)]
            summary_keys[group, ref] = torch.tensor(vector, dtype=torch.float64)
            summary_biases[group, ref] = maximum + math.log(normalizer) - math.fsum(q * k for q, k in zip(query, vector)) / math.sqrt(dim)

    return summary_keys.reshape(shape), summary_biases.reshape(shape[:-1])

def _rotate_references(queries, positions):
    """Deterministic orthogonal rotation with a distinct angle at each node end."""
    angles = positions[:, None, :, None, None].to(dtype=queries.dtype) * 0.17
    even, odd = queries[..., ::2], queries[..., 1::2]
    return torch.stack((even * angles.cos() - odd * angles.sin(), even * angles.sin() + odd * angles.cos()),dim=-1,).flatten(-2)

@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("refs", [1, 4])
@pytest.mark.parametrize("raw", [True, False], ids=["raw", "summary"])
def test_summary_matches_scalar_oracle(device, refs, raw):
    generator = torch.Generator().manual_seed(0)
    children, child_refs, dim = 3, 1 if raw else refs, 5
    # Distinct batches, heads, and groups expose indexing/broadcasting mistakes.
    keys = torch.randn(2, 2, 2, children, child_refs, dim, generator=generator, dtype=torch.float64)
    biases = torch.zeros(keys.shape[:-1], dtype=torch.float64) if raw else torch.randn(keys.shape[:-1], generator=generator, dtype=torch.float64)
    references = torch.randn(2, 2, 2, refs, dim, generator=generator, dtype=torch.float64)
    expected_keys, expected_biases = _summary_oracle(keys, biases, references)
    actual_keys, actual_biases = _summarize_children(keys.to(device), biases.to(device), references.to(device))
    assert actual_keys.shape == references.shape
    assert actual_biases.shape == references.shape[:-1]
    torch.testing.assert_close(actual_keys.cpu(), expected_keys, rtol=1e-11, atol=1e-12)
    torch.testing.assert_close(actual_biases.cpu(), expected_biases, rtol=1e-11, atol=1e-12)

@pytest.mark.parametrize("children", [1, 3, 8])
def test_identical_children_preserve_key_and_add_log_count(children):
    # C=1 checks the private merge's identity case; public trees require C>=2.
    key = torch.tensor([[2.0, -1.0, 0.5], [-3.0, 2.0, 1.0]], dtype=torch.float64)
    bias = torch.tensor([-1.25, 0.75], dtype=torch.float64)
    references = torch.tensor([[1.0, 2.0, -1.0], [-0.5, 0.25, 3.0]], dtype=torch.float64)
    actual_keys, actual_biases = _summarize_children(key.expand(children, -1, -1), bias.expand(children, -1), references)
    torch.testing.assert_close(actual_keys, key, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(actual_biases, bias + math.log(children), rtol=1e-12, atol=1e-12)

@pytest.mark.parametrize("biased", [False, True])
def test_zero_references_weight_children_only_by_bias(biased):
    keys = torch.tensor([[[1.0, 0.0], [-1.0, 2.0]], [[2.0, 3.0], [0.0, 1.0]], [[5.0, -1.0], [4.0, -2.0]]], dtype=torch.float64,)
    masses = torch.tensor([[1.0, 3.0], [2.0, 2.0], [3.0, 1.0]], dtype=torch.float64)
    if not biased:
        masses = torch.ones_like(masses)
    actual_keys, actual_biases = _summarize_children(keys, masses.log(), torch.zeros(2, 2, dtype=torch.float64))
    expected_keys = torch.stack([sum(masses[child, ref] * keys[child, ref] for child in range(3)) / masses[:, ref].sum() for ref in range(2)])
    torch.testing.assert_close(actual_keys, expected_keys, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(actual_biases, masses.sum(0).log(), rtol=1e-12, atol=1e-12)

@pytest.mark.parametrize("raw", [True, False], ids=["raw", "summary"])
def test_summary_plane_is_tangent_to_child_log_mass(raw):
    generator = torch.Generator().manual_seed(11)
    refs, dim = 2, 5
    keys = torch.randn(3, 1 if raw else refs, dim, generator=generator, dtype=torch.float64)
    biases = torch.zeros(keys.shape[:-1], dtype=torch.float64) if raw else torch.randn(keys.shape[:-1], generator=generator, dtype=torch.float64)
    references = torch.randn(refs, dim, generator=generator, dtype=torch.float64, requires_grad=True)
    summary_keys, summary_biases = _summarize_children(keys, biases, references)
    masses = torch.stack([torch.logsumexp(keys[:, 0 if raw else ref] @ references[ref] / math.sqrt(dim) + biases[:, 0 if raw else ref], dim=0,) for ref in range(refs)])
    planes = (summary_keys * references).sum(-1) / math.sqrt(dim) + summary_biases
    torch.testing.assert_close(planes, masses, rtol=1e-12, atol=1e-12)
    derivative, = torch.autograd.grad(masses.sum(), references)
    torch.testing.assert_close(derivative, summary_keys / math.sqrt(dim), rtol=1e-12, atol=1e-12)

@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("scores", [[-1000.0, 0.0, 1000.0], [-1000.0, -1000.0, -1000.0], [1000.0, 1000.0, 1000.0], [-1000.0, -999.0, -998.0],])
def test_extreme_finite_logits_have_finite_summaries_and_gradients(dtype, scores):
    keys = torch.tensor(scores, dtype=dtype).reshape(-1, 1, 1).requires_grad_()
    biases = torch.zeros(len(scores), 1, dtype=dtype, requires_grad=True)
    references = torch.ones(1, 1, dtype=dtype, requires_grad=True)
    expected = _summary_oracle(keys, biases, references)
    actual = _summarize_children(keys, biases, references)
    tolerance = dict(rtol=2e-6, atol=2e-4) if dtype == torch.float32 else dict(rtol=1e-11, atol=1e-12)
    for result, target in zip(actual, expected):
        assert torch.isfinite(result).all()
        torch.testing.assert_close(result.double(), target, **tolerance)
    gradients = torch.autograd.grad(sum(result.sum() for result in actual), (keys, biases, references))
    assert all(torch.isfinite(gradient).all() for gradient in gradients)

@pytest.mark.parametrize("chunk_size,depth,refs", [(2, 3, 3), (3, 2, 1), (3, 3, 2)])
def test_recursive_summaries_match_direct_raw_oracle_without_rotation(chunk_size, depth, refs):
    generator = torch.Generator().manual_seed(23)
    keys = torch.randn(2, 2, 2 * chunk_size ** depth + 2, 4, generator=generator, dtype=torch.float64)
    references = torch.randn(2, refs, 4, generator=generator, dtype=torch.float64)
    state = prefill(keys, references, chunk_size, depth)
    for level_index, level in enumerate(state.levels, start=1):
        width = chunk_size ** level_index
        for batch in range(2):
            for head in range(2):
                for node in range(level.keys.shape[2]):
                    start = 1 + node * width
                    raw_keys = keys[batch, head, start:start + width, None, :]
                    expected_keys, expected_biases = _summary_oracle(raw_keys, torch.zeros(width, 1, dtype=torch.float64), references[head])
                    torch.testing.assert_close(level.keys[batch, head, node], expected_keys, rtol=1e-11, atol=1e-12)
                    torch.testing.assert_close(level.biases[batch, head, node], expected_biases, rtol=1e-11, atol=1e-12)

@pytest.mark.parametrize("rotated", [False, True], ids=["unrotated", "rotated"])
@pytest.mark.parametrize("seed", [3, 17])
def test_summary_planes_lower_bound_raw_log_mass_at_all_levels(rotated, seed):
    generator = torch.Generator().manual_seed(seed)
    keys = torch.randn(2, 2, 20, 4, generator=generator, dtype=torch.float64)
    references = torch.randn(2, 3, 4, generator=generator, dtype=torch.float64)
    positions = torch.arange(20).expand(2, -1) + torch.tensor([[0], [100]])
    probes = torch.cat((torch.zeros(1, 4, dtype=torch.float64), torch.randn(8, 4, generator=generator, dtype=torch.float64), 3 * torch.randn(8, 4, generator=generator, dtype=torch.float64),))
    state = prefill(keys, references, 3, 2, positions=positions, rotate_queries=_rotate_references if rotated else None,)
    for level_index, level in enumerate(state.levels, start=1):
        width = 3 ** level_index
        for batch in range(2):
            for head in range(2):
                for node in range(level.keys.shape[2]):
                    start = 1 + node * width
                    raw = keys[batch, head, start:start + width]
                    raw_mass = torch.logsumexp(probes @ raw.T / math.sqrt(4), dim=-1)
                    planes = probes @ level.keys[batch, head, node].T / math.sqrt(4)
                    estimate = (planes + level.biases[batch, head, node]).max(-1).values
                    assert (estimate <= raw_mass + 1e-10).all(), (f"Lower bound violated at level={level_index}, batch={batch}, head={head}, node={node}")

def _tree_inputs(length):
    generator = torch.Generator().manual_seed(59)
    keys = torch.randn(2, 2, length, 4, generator=generator, dtype=torch.float64)
    references = torch.randn(2, 3, 4, generator=generator, dtype=torch.float64)
    token_ids = torch.arange(length)
    positions = torch.stack((7 + token_ids.square(), 101 + 3 * token_ids))
    return keys, references, positions

def _assert_level_layout(level, index, width, first_node, stop_node, positions):
    starts = 1 + width * torch.arange(first_node, stop_node)
    ends = starts + width
    assert level.level == index
    assert level.keys.shape[2] == stop_node - first_node
    assert level.biases.shape == level.keys.shape[:-1]
    torch.testing.assert_close(level.spans, torch.stack((starts, ends), dim=-1))
    torch.testing.assert_close(level.end_positions, positions[:, ends - 1])

def _assert_tree_layout(state, keys, positions, chunk_size, depth):
    length = keys.shape[2]
    assert (state.chunk_size, state.max_depth, state.sequence_length, state.sink_index) == (
        chunk_size, depth, length, 0,
    )
    counts = [(length - 1) // chunk_size ** level for level in range(depth + 1)]
    built_depth = sum(count > 0 for count in counts[1:])
    assert len(state.levels) == built_depth
    assert len(state.pending) == min(depth, built_depth + 1)

    for index, level in enumerate(state.levels, start=1):
        _assert_level_layout(level, index, chunk_size ** index, 0, counts[index], positions)

    for index, pending in enumerate(state.pending):
        first_node = chunk_size * counts[index + 1]
        _assert_level_layout(pending, index, chunk_size ** index, first_node, counts[index], positions)
        if index == 0:
            expected_keys = keys[:, :, 1 + first_node:, None, :]
            expected_biases = torch.zeros_like(expected_keys[..., 0])
        else:
            children = state.levels[index - 1]
            expected_keys = children.keys[:, :, first_node:]
            expected_biases = children.biases[:, :, first_node:]
        torch.testing.assert_close(pending.keys, expected_keys, rtol=0, atol=0)
        torch.testing.assert_close(pending.biases, expected_biases, rtol=0, atol=0)

@pytest.mark.parametrize("chunk_size,depth", [(2, 3), (3, 2)])
@pytest.mark.parametrize("rotate_queries", [None, _rotate_references], ids=["unrotated", "rotated"])
def test_append_matches_prefill_at_every_prefix(chunk_size, depth, rotate_queries):
    # Build two top-level nodes to exercise both creating and extending every level.
    length = 2 * chunk_size ** depth + 2
    keys, references, positions = _tree_inputs(length)
    sink_keys, sink_positions = keys[:, :, :1], positions[:, :1]
    incremental = prefill(sink_keys, references, chunk_size, depth, sink_positions, rotate_queries)
    _assert_tree_layout(incremental, sink_keys, sink_positions, chunk_size, depth)

    for prefix_length in range(2, length + 1):
        prefix_keys = keys[:, :, :prefix_length]
        prefix_positions = positions[:, :prefix_length]
        rebuilt = prefill(prefix_keys, references, chunk_size, depth, prefix_positions, rotate_queries)
        _assert_tree_layout(rebuilt, prefix_keys, prefix_positions, chunk_size, depth)

        snapshot = asdict(incremental)
        updated = append_decode_tree(
            incremental, prefix_keys[:, :, -1:], references, prefix_positions[:, -1:], rotate_queries,
        )
        torch.testing.assert_close(asdict(incremental), snapshot, rtol=0, atol=0)
        torch.testing.assert_close(
            asdict(updated), asdict(rebuilt), rtol=1e-11, atol=1e-12,
            msg=lambda message: f"Tree state after {prefix_length} tokens\n{message}",
        )
        incremental = updated

def _rotate_at_position(references, position):
    angle = 0.17 * position
    cosine, sine = math.cos(angle), math.sin(angle)
    rotation = references.new_tensor([[cosine, sine], [-sine, cosine]])
    return (references.unflatten(-1, (-1, 2)) @ rotation).flatten(-2)

def test_rotated_prefill_matches_recursive_scalar_oracle():
    chunk_size, depth, length = 2, 3, 20
    keys, references, positions = _tree_inputs(length)
    batch, heads = keys.shape[:2]
    state = prefill(keys, references, chunk_size, depth, positions, _rotate_references)
    assert len(state.levels) == depth

    # Derive each level from oracle children. After rotation, child planes were
    # fitted at their own end positions, so re-evaluate them at the parent reference.
    expected_keys = keys[:, :, 1:, None, :]
    expected_biases = torch.zeros_like(expected_keys[..., 0])
    for index, level in enumerate(state.levels, start=1):
        width = chunk_size ** index
        count = (length - 1) // width
        node_references = torch.stack([
            torch.stack([_rotate_at_position(references, position) for position in batch_ends], dim=1)
            for batch_ends in positions[:, width::width].tolist()
        ])

        complete = count * chunk_size
        child_keys = expected_keys[:, :, :complete].reshape(
            batch, heads, count, chunk_size, *expected_keys.shape[-2:],
        )
        child_biases = expected_biases[:, :, :complete].reshape(child_keys.shape[:-1])
        expected_keys, expected_biases = _summary_oracle(child_keys, child_biases, node_references)
        torch.testing.assert_close(level.keys, expected_keys, rtol=1e-11, atol=1e-12)
        torch.testing.assert_close(level.biases, expected_biases, rtol=1e-11, atol=1e-12)

@pytest.mark.parametrize("raw", [True, False], ids=["raw", "summary"])
def test_summary_gradcheck_for_keys_biases_and_references(raw):
    generator = torch.Generator().manual_seed(31)
    child_refs = 1 if raw else 2
    keys = torch.randn(2, child_refs, 2, generator=generator, dtype=torch.float64, requires_grad=True)
    biases = torch.randn(2, child_refs, generator=generator, dtype=torch.float64, requires_grad=True)
    references = torch.randn(2, 2, generator=generator, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(_summarize_children, (keys, biases, references))

def test_recursive_gradients_match_direct_raw_calculation():
    generator = torch.Generator().manual_seed(41)
    keys = torch.randn(1, 1, 9, 3, generator=generator, dtype=torch.float64, requires_grad=True)
    references = torch.randn(1, 2, 3, generator=generator, dtype=torch.float64, requires_grad=True)
    key_coefficients = torch.randn(2, 3, generator=generator, dtype=torch.float64)
    bias_coefficients = torch.randn(2, generator=generator, dtype=torch.float64)
    top = prefill(keys, references, 2, 3).levels[-1]
    tree_loss = ((top.keys[0, 0, 0] * key_coefficients).sum() + (top.biases[0, 0, 0] * bias_coefficients).sum())

    raw = keys[0, 0, 1:]
    scores = torch.stack([raw @ query / math.sqrt(3) for query in references[0]])
    log_mass = torch.logsumexp(scores, dim=-1)
    weights = (scores - log_mass[:, None]).exp()
    direct_keys = torch.stack([(weights[ref, :, None] * raw).sum(0) for ref in range(2)])
    direct_biases = log_mass - (references[0] * direct_keys).sum(-1) / math.sqrt(3)
    direct_loss = (direct_keys * key_coefficients).sum() + (direct_biases * bias_coefficients).sum()
    tree_gradients = torch.autograd.grad(tree_loss, (keys, references))
    direct_gradients = torch.autograd.grad(direct_loss, (keys, references))
    for actual, expected in zip(tree_gradients, direct_gradients):
        torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-12)
    assert torch.count_nonzero(tree_gradients[0][:, :, 0]) == 0
    assert tree_gradients[0][:, :, 1:].abs().sum() > 0
    assert tree_gradients[1].abs().sum() > 0

def test_extreme_fp32_score_gap_avoids_zero_times_inf_nan():
    keys = torch.tensor([[[-2e38]], [[2e38]]], dtype=torch.float32, requires_grad=True)
    biases = torch.zeros(2, 1, dtype=torch.float32, requires_grad=True)
    references = torch.ones(1, 1, dtype=torch.float32, requires_grad=True)
    summary_keys, summary_biases = _summarize_children(keys, biases, references)
    assert torch.isfinite(summary_keys).all()
    assert torch.isfinite(summary_biases).all()
    torch.testing.assert_close(summary_biases, torch.zeros_like(summary_biases), rtol=0, atol=0)
    gradients = torch.autograd.grad(summary_keys.sum() + summary_biases.sum(), (keys, biases, references))
    assert all(torch.isfinite(gradient).all() for gradient in gradients)

@pytest.mark.parametrize("kwargs,message", [
    ({"chunk_size": True, "depth": 1}, "chunk_size"),
    ({"chunk_size": 2, "depth": True}, "depth"),
])
def test_prefill_rejects_bool_geometry(kwargs, message):
    keys = torch.randn(1, 1, 5, 4)
    references = torch.randn(1, 2, 4)
    with pytest.raises(ValueError, match=message):
        prefill(keys, references, **kwargs)

def test_append_copy_on_write_branching_and_unpinned_prefill():
    import weakref

    generator = torch.Generator().manual_seed(83)
    keys = torch.randn(1, 2, 100, 4, generator=generator, dtype=torch.float64)
    refs = torch.randn(2, 2, 4, generator=generator, dtype=torch.float64)
    storage = weakref.ref(keys.untyped_storage())
    with torch.no_grad():
        state = prefill(keys, refs, 4, 2)
    del keys
    assert storage() is None

    k_base = torch.randn(1, 2, 5, 4, generator=generator, dtype=torch.float64)
    with torch.no_grad():
        base = prefill(k_base, refs, 2, 2)
        # Advance once so base_next owns a geometric-capacity buffer with spare slots.
        k_mid = torch.randn(1, 2, 2, 4, generator=generator, dtype=torch.float64)
        mid = append_decode_tree(base, k_mid[:, :, :1], refs, torch.tensor([5]))
        mid = append_decode_tree(mid, k_mid[:, :, 1:2], refs, torch.tensor([6]))
        mid_snapshot = asdict(mid)
        branch_a_keys = torch.randn(1, 2, 2, 4, generator=generator, dtype=torch.float64)
        branch_b_keys = torch.randn(1, 2, 2, 4, generator=generator, dtype=torch.float64)
        branch_a = append_decode_tree(mid, branch_a_keys[:, :, :1], refs, torch.tensor([7]))
        branch_a = append_decode_tree(branch_a, branch_a_keys[:, :, 1:2], refs, torch.tensor([8]))
        branch_b = append_decode_tree(mid, branch_b_keys[:, :, :1], refs, torch.tensor([7]))
        branch_b = append_decode_tree(branch_b, branch_b_keys[:, :, 1:2], refs, torch.tensor([8]))
        expected_a = prefill(torch.cat((k_base, k_mid, branch_a_keys), dim=2), refs, 2, 2)
        expected_b = prefill(torch.cat((k_base, k_mid, branch_b_keys), dim=2), refs, 2, 2)
    torch.testing.assert_close(asdict(mid), mid_snapshot, rtol=0, atol=0)
    torch.testing.assert_close(asdict(branch_a), asdict(expected_a), rtol=1e-11, atol=1e-12)
    torch.testing.assert_close(asdict(branch_b), asdict(expected_b), rtol=1e-11, atol=1e-12)
