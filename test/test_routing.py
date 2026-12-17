import math
from itertools import accumulate

import pytest
import torch
from zha import ZHA, ZHAConfig

@pytest.fixture(params=[torch.float64, torch.float32], ids=["fp64", "fp32"])
def dtype(request):
    return request.param

def _dot(left, right):
    return math.fsum(a * b for a, b in zip(left, right, strict=True))

def _span_score(keys, query, references):
    """Evaluate the tangents of the raw span's log mass at fixed references."""
    scale = math.sqrt(len(query))
    estimates = []
    for reference in references:
        logits = [_dot(reference, key) / scale for key in keys]
        peak = max(logits)
        masses = [math.exp(logit - peak) for logit in logits]
        total = math.fsum(masses)
        delta = [q - r for q, r in zip(query, reference, strict=True)]
        # The tangent slope is the softmax-weighted mean key divided by sqrt(D).
        change = math.fsum(
            mass * _dot(delta, key) for mass, key in zip(masses, keys, strict=True)
        ) / (total * scale)
        estimates.append(peak + math.log(total) + change)
    return max(estimates)

def _crossing_prefix(scores, p):
    ranked = sorted(scores, key=lambda span: (-scores[span], span[0]))
    if not ranked:
        return []
    peak = scores[ranked[0]]
    masses = [math.exp(scores[span] - peak) for span in ranked]
    threshold = p * math.fsum(masses)
    for count in range(1, len(ranked) + 1):
        if math.fsum(masses[:count]) >= threshold:
            return ranked[:count]
    return ranked

def _routing_row(keys, query, references, cutoff, config):
    """Enumerate half-open spans from the cutoff independently of TreeState."""
    parents, kept = [], []
    for level in range(config.depth, 0, -1):
        width = config.chunk_size ** level
        spans = [(start, start + width) for start in range(1, cutoff + 1 - width, width)]
        rejected = [parent for parent in parents if parent not in kept]
        scores = {}
        for start, end in spans:
            if any(parent_start <= start and end <= parent_end for parent_start, parent_end in rejected):
                continue
            scores[start, end] = _span_score(keys[start:end], query, references)
        kept = _crossing_prefix(scores, config.p)
        parents = spans

    tokens = [0]
    for start, end in sorted(kept):
        tokens.extend(range(start, end))
    tail_start = parents[-1][1] if parents else 1
    tokens.extend(range(tail_start, cutoff + 1))
    return tokens

def _routing_oracle(queries, keys, references, cutoffs, config, mapping):
    cutoffs = cutoffs.expand(queries.shape[0], -1).tolist()
    if config.p == 1:
        return [list(range(cutoff + 1)) for row in cutoffs for cutoff in row for _ in mapping]

    queries, keys, references = (tensor.detach().double().tolist() for tensor in (queries, keys, references))
    rows = []
    for batch, batch_cutoffs in enumerate(cutoffs):
        for query, cutoff in enumerate(batch_cutoffs):
            for head, kv_head in enumerate(mapping):
                rows.append(_routing_row(
                    keys[batch][kv_head], queries[batch][head][query], references[kv_head], cutoff, config,
                ))
    return rows

def _dense_attention_oracle(queries, keys, values, mask, mapping):
    q, k, v = (tensor.detach().double().requires_grad_() for tensor in (queries, keys, values))
    kv_indices = torch.tensor(mapping)
    scores = q @ k.index_select(1, kv_indices).transpose(-1, -2) / math.sqrt(q.shape[-1])
    weights = scores.masked_fill(~mask, -torch.inf).softmax(dim=-1)
    return weights @ v.index_select(1, kv_indices), (q, k, v)

def _assert_inference(
    queries, keys, references, cutoffs, expected_rows, *,
    chunk_size, depth, p, mapping=(0,), explicit_mapping=False,
):
    batch, heads, count, dim = queries.shape
    length = keys.shape[2]
    config = ZHAConfig(chunk_size=chunk_size, depth=depth, num_references=references.shape[1], p=p)
    rows = _routing_oracle(queries, keys, references, cutoffs, config, mapping)
    assert rows == expected_rows

    # Build the dense mask in packed row order from the oracle's IDs.
    mask = torch.zeros(batch, count, heads, length, dtype=torch.bool)
    for row, indices in zip(mask.view(-1, length), rows, strict=True):
        row[indices] = True
    mask = mask.transpose(1, 2)
    values = torch.randn(*keys.shape[:-1], 3, generator=torch.Generator().manual_seed(67), dtype=keys.dtype)
    expected, dense_inputs = _dense_attention_oracle(queries, keys, values, mask, mapping)

    layer = ZHA(config, kv_heads=keys.shape[1], head_dim=dim, device="cpu", dtype=keys.dtype)
    with torch.no_grad():
        layer.reference_queries.copy_(references)
    q, k, v = (tensor.detach().clone().requires_grad_() for tensor in (queries, keys, values))
    head_to_kv = torch.tensor(mapping) if explicit_mapping else None
    state = layer.build_tree(k)
    selection = layer.route(q, state, cutoffs, head_to_kv=head_to_kv)
    assert selection.shape == (batch, count, heads)
    assert selection.row_offsets.tolist() == list(accumulate(map(len, rows), initial=0))
    assert selection.token_indices.tolist() == [index for row in rows for index in row]

    output = layer(q, k, v, state, cutoffs, head_to_kv=head_to_kv)
    assert output.shape == (batch, heads, count, values.shape[-1])
    assert output.dtype == values.dtype
    tolerance = dict(rtol=1e-10, atol=1e-12) if keys.dtype == torch.float64 else dict(rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(output.double(), expected, **tolerance)

    upstream = torch.linspace(-0.6, 1.1, output.numel(), dtype=output.dtype).reshape_as(output)
    q_grad, k_grad, v_grad, reference_grad = torch.autograd.grad(
        output, (q, k, v, layer.reference_queries), upstream, allow_unused=True,
    )
    assert reference_grad is None
    dense_grads = torch.autograd.grad(expected, dense_inputs, upstream.double())
    for name, actual, target in zip(("Q", "K", "V"), (q_grad, k_grad, v_grad), dense_grads, strict=True):
        assert actual is not None, f"Missing {name} gradient"
        torch.testing.assert_close(
            actual.double(), target, **tolerance,
            msg=lambda message: f"{name} gradient\n{message}",
        )

    for kv_head in range(keys.shape[1]):
        sharing_heads = [head for head, mapped in enumerate(mapping) if mapped == kv_head]
        unused = ~mask[:, sharing_heads].any(dim=(1, 2))
        assert torch.count_nonzero(k_grad[:, kv_head][unused]) == 0
        assert torch.count_nonzero(v_grad[:, kv_head][unused]) == 0

def test_sink_only_inference(dtype):
    queries = torch.tensor([[[[1.0, 0.25]]]], dtype=dtype)
    keys = torch.tensor([[[[-0.75, 1.5]]]], dtype=dtype)
    references = torch.tensor([[[0.5, -1.0]]], dtype=dtype)
    _assert_inference(
        queries, keys, references, torch.tensor([0]), [[0]], chunk_size=2, depth=3, p=0.50,
    )

@pytest.mark.parametrize(
    "chunk_logits,p,selected",
    [
        pytest.param([0.0] * 4, 0.50, [*range(7), 13], id="exact-crossing-with-ties"),
        pytest.param([0.0] * 4, 0.51, [*range(10), 13], id="just-above-crossing"),
        pytest.param([0.0, 0.0, 8.0, 0.0], 0.95, [0, 7, 8, 9, 13], id="peaked"),
        pytest.param([0.0, 0.0, 1.0, 0.0], 0.60, [0, 1, 2, 3, 7, 8, 9, 13], id="scale-sensitive"),
    ],
)
def test_sparse_top_p_inference(dtype, chunk_logits, p, selected):
    # D=4 and q[0]=2 make the first coordinate each token's scaled logit.
    keys = torch.zeros(1, 1, 14, 4, dtype=dtype)
    keys[0, 0, :, 0] = torch.tensor(
        [-0.5, *[logit for logit in chunk_logits for _ in range(3)], 0.25], dtype=dtype,
    )
    queries = torch.tensor([[[[2.0, 0.0, 0.0, 0.0]]]], dtype=dtype)
    _assert_inference(
        queries, keys, queries.reshape(1, 1, 4), torch.tensor([13]), [selected],
        chunk_size=3, depth=1, p=p,
    )

@pytest.mark.parametrize(
    "parentless_mass,last_row",
    [
        pytest.param(4.0, [0, 1, 2, 9, 10, 11], id="parentless-selected"),
        pytest.param(0.25, [0, 1, 2, 3, 4, 11], id="parentless-pruned"),
    ],
)
def test_parentless_chunks_compete_with_surviving_children(dtype, parentless_mass, last_row):
    # The two visible parents have relative masses 6 and 5.25. The second
    # parent's stronger leaf would win the next stage if it re-entered.
    chunk_masses = [3.0, 3.0, 5.0, 0.25, parentless_mass]
    keys = torch.tensor(
        [-1.0, *[math.log(mass) for mass in chunk_masses for _ in range(2)], -2.0, 15.0], dtype=dtype,
    ).reshape(1, 1, 13, 1)
    queries = torch.ones(1, 1, 3, 1, dtype=dtype)
    references = torch.ones(1, 1, 1, dtype=dtype)
    # The early cutoffs have no visible upper-level nodes in this full-prompt tree.
    _assert_inference(
        queries, keys, references, torch.tensor([1, 3, 11]), [[0, 1], [0, 1, 2, 3], last_row],
        chunk_size=2, depth=2, p=0.52,
    )

@pytest.mark.parametrize(
    "mapping,explicit_mapping,first_batch_chunks",
    [
        pytest.param((0, 0, 1, 1), False, (1, 0, 1, 0), id="default-gqa"),
        pytest.param((1, 0, 1, 0), True, (0, 0, 1, 1), id="explicit-mapping"),
    ],
)
def test_query_heads_route_independently_with_shared_kv(dtype, mapping, explicit_mapping, first_batch_chunks):
    generator = torch.Generator().manual_seed(23)
    keys = torch.randn(2, 2, 7, 4, generator=generator, dtype=dtype) / 4
    keys[..., 0] = torch.tensor([
        [[-0.25, 0.0, 0.0, -4.0, 4.0, 0.5, -0.5], [0.5, -4.0, 4.0, 0.0, 0.0, -0.5, 0.25]],
        [[0.75, -3.0, 5.0, 0.5, 0.5, 1.0, -1.0], [-0.75, 0.25, 0.25, -5.0, 3.0, -1.5, 0.75]],
    ], dtype=dtype)
    references = torch.zeros(2, 2, 4, dtype=dtype)
    references[:, :, 0] = torch.tensor([-2.0, 2.0], dtype=dtype)
    # Positive queries win on the second reference's plane for the spread-out
    # chunk. Zero queries favor the chunk with identical first coordinates.
    queries = torch.zeros(2, 4, 2, 4, dtype=dtype)
    queries[:, [0, 3], :, 0] = 2.0

    chunks = ([1, 2], [3, 4])
    first_batch = [[0, *chunks[index], 5] for index in first_batch_chunks]
    second_batch = [[0, *chunks[1 - index], 5] for index in first_batch_chunks]
    rows = first_batch + [row + [6] for row in first_batch] + [[0, 1, 2, 3, 4]] * 4 + second_batch
    _assert_inference(
        queries, keys, references, torch.tensor([[5, 6], [4, 5]]), rows,
        chunk_size=2, depth=1, p=0.60, mapping=mapping, explicit_mapping=explicit_mapping,
    )

def test_no_pruning_matches_full_causal_attention(dtype):
    generator = torch.Generator().manual_seed(11)
    queries = torch.randn(2, 1, 3, 4, generator=generator, dtype=dtype)
    keys = torch.randn(2, 1, 7, 4, generator=generator, dtype=dtype)
    references = torch.randn(1, 2, 4, generator=generator, dtype=dtype)
    _assert_inference(
        queries, keys, references, torch.tensor([0, 3, 5]), [[0], list(range(4)), list(range(6))] * 2,
        chunk_size=2, depth=2, p=1.0,
    )

def test_current_chunk_retained_at_chunk_fill_boundary(dtype):
    # At cutoff 4 with C=2, [3, 4] is the query's current chunk and must stay
    # mandatory even when its tangent summary scores far below [1, 2].
    keys = torch.tensor([[[[0.0, 0.0], [0.0, 2.0], [0.0, 2.0], [-10.0, 0.0], [0.0, 10.0]]]], dtype=dtype)
    values = torch.tensor([[[[0.0], [0.0], [0.0], [0.0], [1.0]]]], dtype=dtype)
    queries = torch.tensor([[[[0.0, 10.0]]]], dtype=dtype)
    layer = ZHA(ZHAConfig(chunk_size=2, depth=1, num_references=1, p=0.95), kv_heads=1, head_dim=2, dtype=dtype)
    with torch.no_grad():
        layer.reference_queries.copy_(torch.tensor([[[-1.0, 0.0]]], dtype=dtype))
    state = layer.build_tree(keys)
    cutoff = torch.tensor([4])
    selection = layer.route(queries, state, cutoff)
    assert selection.token_indices.tolist() == [0, 1, 2, 3, 4]
    output = layer(queries, keys, values, state, cutoff)
    dense = layer(queries, keys, values, state, cutoff, p=1.0)
    torch.testing.assert_close(output, dense, rtol=1e-6, atol=1e-6)

@pytest.mark.parametrize("num_chunks,p,expected", [
    (25, 0.8, 20),
    (10, 0.8, 8),
    (10, 0.9, 9),
    (100, 0.8, 80),
    (49, 7 / 49, 7),
])
def test_fp32_top_p_exact_crossings(num_chunks, p, expected):
    chunk_size = 2
    length = 1 + num_chunks * chunk_size + 1
    layer = ZHA(ZHAConfig(chunk_size=chunk_size, depth=1, num_references=1, p=p), kv_heads=1, head_dim=2, dtype=torch.float32)
    with torch.no_grad():
        layer.reference_queries.zero_()
    keys = torch.zeros(1, 1, length, 2, dtype=torch.float32)
    queries = torch.zeros(1, 1, 1, 2, dtype=torch.float32)
    state = layer.build_tree(keys)
    selection = layer.route(queries, state, torch.tensor([length - 1]))
    # Selected tokens = sink (1) + expected chunks * chunk_size + current token (1).
    assert selection.token_indices.tolist() == [0, *range(1, 1 + expected * chunk_size), length - 1]

@pytest.mark.parametrize("mapping", [None, (1, 0, 1)], ids=["contiguous-gqa", "custom-map"])
def test_vectorized_route_sparse_union_branch_and_mixed_cutoffs(mapping):
    from zha import route

    # 550 leaf chunks (> _DENSE_SCORE_LIMIT=512) with C=2 exercises the sparse union path.
    chunk_size, depth, num_chunks = 2, 3, 550
    length = 1 + num_chunks * chunk_size + 1
    heads = 4 if mapping is None else len(mapping)
    generator = torch.Generator().manual_seed(91)
    keys = torch.randn(2, 2, length, 4, generator=generator, dtype=torch.float64)
    # Plant a single strong chunk per (batch, kv_head) so top-p keeps a sparse frontier.
    keys[0, 0, 21:23, 0] += 12.0
    keys[0, 1, 801:803, 0] += 12.0
    keys[1, 0, 401:403, 0] += 12.0
    keys[1, 1, 951:953, 0] += 12.0
    queries = torch.randn(2, heads, 3, 4, generator=generator, dtype=torch.float64) * 0.2
    queries[..., 0] = 2.0
    refs = torch.zeros(2, 2, 4, dtype=torch.float64)
    refs[:, :, 0] = torch.tensor([1.5, -0.5], dtype=torch.float64)

    config = ZHAConfig(chunk_size=chunk_size, depth=depth, num_references=2, p=0.60)
    layer = ZHA(config, kv_heads=2, head_dim=4, dtype=torch.float64)
    with torch.no_grad():
        layer.reference_queries.copy_(refs)
    state = layer.build_tree(keys)
    # Mix a sink-only cutoff (0), a mid-tree cutoff (5), and a full-length cutoff.
    cutoffs = torch.tensor([[0, 5, length - 1], [1, 3, length - 1]])
    head_to_kv = torch.tensor(mapping) if mapping is not None else None
    actual = layer.route(queries, state, cutoffs, head_to_kv=head_to_kv)
    resolved_map = tuple(h // 2 for h in range(heads)) if mapping is None else mapping
    expected_rows = _routing_oracle(queries, keys, refs, cutoffs, config, resolved_map)
    assert actual.row_offsets.tolist() == list(accumulate(map(len, expected_rows), initial=0))
    assert actual.token_indices.tolist() == [idx for row in expected_rows for idx in row]

    bad_queries = queries.clone()
    bad_queries[0, 0, 2, 0] = float("nan")
    with pytest.raises(ValueError, match="routing scores must be finite"):
        route(bad_queries, state, cutoffs, p=0.60, head_to_kv=head_to_kv)
