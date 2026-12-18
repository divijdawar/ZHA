"""Tests for the fused Triton teacher_leaf_lse kernel and dispatch guards."""

import ast
from math import sqrt
from pathlib import Path

import pytest
import torch

from zha import ZHA, ZHAConfig
from zha.kernels import (
    TRITON_AVAILABLE,
    can_use_triton_node_ops,
    can_use_triton_teacher_leaf_lse,
    triton_accumulate_node_grads,
    triton_score_nodes_max_kl,
    triton_teacher_leaf_lse,
)
import zha.train as train_mod
from zha.train import AttentionBatch, ReferenceTrainer, TrainingConfig, _teacher_leaf_logits

_NEEDS_TRITON_CUDA = pytest.mark.skipif(
    not (TRITON_AVAILABLE and torch.cuda.is_available()),
    reason="CUDA + Triton unavailable",
)

def _pytorch_reference_teacher(
    q_tile: torch.Tensor,
    keys: torch.Tensor,
    query_first: int,
    end: int,
    chunk_size: int,
    group_size: int,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    bsz, heads, q_len, dim = q_tile.shape
    kv_heads = keys.shape[1]
    q_f32 = q_tile.float() * scale
    k_f32 = keys.float()
    all_pos = torch.arange(keys.shape[2], device=keys.device, dtype=torch.long)
    query_ids = all_pos[query_first:end]
    q_grouped = q_f32.reshape(bsz * kv_heads, group_size * q_len, dim)
    sink, masses = _teacher_leaf_logits(
        q_f32, q_grouped, (), None, k_f32, k_f32[:, :, :1], all_pos, query_ids,
        query_first, end, chunk_size, 4096, group_size, torch.float32,
    )
    teacher_lse = torch.logaddexp(sink, masses.logsumexp(-1, keepdim=True))
    return sink, masses, teacher_lse

def test_kernels_ast_has_no_break_or_continue_and_fallback_guards(monkeypatch) -> None:
    source = Path(train_mod.__file__).with_name("kernels.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    kernel_names = {
        "_teacher_leaf_lse_large_chunk_kernel",
        "_teacher_leaf_lse_small_chunk_kernel",
        "_score_nodes_max_kl_kernel",
        "_accumulate_node_grads_kernel",
    }
    kernel_fns = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name in kernel_names
    ]
    assert {fn.name for fn in kernel_fns} == kernel_names
    for fn in kernel_fns:
        forbidden = [n for n in ast.walk(fn) if isinstance(n, (ast.Break, ast.Continue))]
        assert not forbidden, f"Triton kernel {fn.name} must not contain break/continue"

    q_cpu = torch.randn(1, 4, 8, 64, dtype=torch.bfloat16)
    k_cpu = torch.randn(1, 2, 16, 64, dtype=torch.bfloat16)
    lk_cpu = torch.randn(1, 2, 4, 16, 64, dtype=torch.bfloat16)
    assert not can_use_triton_teacher_leaf_lse(q_cpu, k_cpu, 4, torch.float32)
    assert not can_use_triton_node_ops(q_cpu, lk_cpu, 16, torch.float32)

    monkeypatch.setattr("zha.kernels.TRITON_AVAILABLE", False)
    with pytest.raises(RuntimeError, match="triton is not available"):
        triton_teacher_leaf_lse(q_cpu, k_cpu, 5, 13, 4, 2, 1.0 / sqrt(64))

def test_dispatch_helper_routes_through_triton_path_on_train_and_eval(monkeypatch) -> None:
    gen = torch.Generator().manual_seed(123)
    q = torch.randn(2, 8, 35, 32, generator=gen, dtype=torch.bfloat16)
    k = torch.randn(2, 2, 35, 32, generator=gen, dtype=torch.bfloat16)
    zha_cfg = ZHAConfig(chunk_size=4, depth=2, num_references=4)
    ref_init = torch.randn(2, 4, 32, generator=torch.Generator().manual_seed(127), dtype=torch.float32)

    base_router = ZHA(zha_cfg, kv_heads=2, head_dim=32)
    hook_router = ZHA(zha_cfg, kv_heads=2, head_dim=32)
    with torch.no_grad():
        base_router.reference_queries.copy_(ref_init)
        hook_router.reference_queries.copy_(ref_init)

    tcfg = TrainingConfig(query_tile_size=11, key_tile_size=16, node_tile_size=4)
    batch = AttentionBatch(q, k)
    base_metrics = ReferenceTrainer(base_router, tcfg).step([batch])

    calls: list[tuple[int, int, int, int]] = []

    def fake_triton(q_tile, keys, query_first, end, chunk_size, group_size, scale):
        calls.append((query_first, end, chunk_size, group_size))
        return _pytorch_reference_teacher(q_tile, keys, query_first, end, chunk_size, group_size, scale)

    monkeypatch.setattr(train_mod, "can_use_triton_teacher_leaf_lse", lambda *_args: True)
    monkeypatch.setattr(train_mod, "triton_teacher_leaf_lse", fake_triton)

    hook_trainer = ReferenceTrainer(hook_router, tcfg)
    hook_metrics = hook_trainer.step([batch])
    assert calls == [(5, 16, 4, 4), (16, 27, 4, 4), (27, 35, 4, 4)]
    torch.testing.assert_close(hook_metrics.loss, base_metrics.loss, rtol=2e-2, atol=2e-2)
    cos = torch.nn.functional.cosine_similarity(
        hook_router.reference_queries.grad.flatten(),
        base_router.reference_queries.grad.flatten(),
        dim=0,
    )
    assert float(cos.item()) > 0.999

    calls.clear()
    eval_metrics = hook_trainer.evaluate([batch])
    assert len(calls) == 3
    assert torch.isfinite(eval_metrics.loss)

@pytest.mark.parametrize("depth,expected_builds", [(1, 1), (2, 2)])
def test_build_tree_recompute_only_for_deep_trees(depth: int, expected_builds: int) -> None:
    router = ZHA(ZHAConfig(chunk_size=4, depth=depth, num_references=4), kv_heads=2, head_dim=16)
    orig_build = router.build_tree
    count = 0

    def spy_build(*args, **kwargs):
        nonlocal count
        count += 1
        return orig_build(*args, **kwargs)

    router.build_tree = spy_build  # type: ignore[method-assign]
    gen = torch.Generator().manual_seed(211 + depth)
    batch = AttentionBatch(
        torch.randn(1, 4, 24, 16, generator=gen, dtype=torch.bfloat16),
        torch.randn(1, 2, 24, 16, generator=gen, dtype=torch.bfloat16),
    )
    ReferenceTrainer(router, TrainingConfig(query_tile_size=8)).step([batch])
    assert count == expected_builds

def _pytorch_reference_node_ops(
    q_tile, level_keys, level_biases, masses, teacher_lse, const_lse,
    row_lengths, query_first, width, complete, group_size, scale, level_scale,
):
    bsz, heads, q_len, dim = q_tile.shape
    kv_heads = level_keys.shape[1]
    num_refs = level_keys.shape[3]
    q_f = q_tile.float().view(bsz, kv_heads, group_size, q_len, dim) * scale
    k_f = level_keys[:, :, :complete].float()
    b_f = level_biases[:, :, :complete].float()
    ref_logits = torch.einsum("bkgqd,bknrd->bkgqnr", q_f, k_f) + b_f[:, :, None, None]
    blk_max, blk_idx = ref_logits.max(dim=-1)
    scores = blk_max.reshape(bsz, heads, q_len, complete)
    argmax = blk_idx.reshape(bsz, heads, q_len, complete).to(torch.uint8)
    q_pos = torch.arange(query_first, query_first + q_len, device=q_tile.device)
    vis = torch.arange(complete, device=q_tile.device)[None, :] < ((q_pos - 1) // width)[:, None]
    scores = scores.masked_fill(~vis, -torch.inf)
    pred_lse = torch.logaddexp(const_lse, scores.logsumexp(-1, keepdim=True))
    a = masses[..., :complete]
    valid_t = vis & ~a.isneginf()
    p_t = torch.where(valid_t, (a - teacher_lse).exp(), 0.0)
    kl_per_q = torch.where(valid_t, p_t * (a - scores), 0.0).sum(-1) + (pred_lse - teacher_lse).squeeze(-1)

    elig = q_pos > width
    if row_lengths is not None:
        elig = elig[None, None, :] & (q_pos[None, None, :] < row_lengths[:, None, None])
    else:
        elig = elig[None, None, :]
    d = ((scores - pred_lse).exp() - p_t).masked_fill(~(elig[..., None] & vis), 0.0)
    d_ref = torch.zeros((bsz, heads, q_len, complete, num_refs), device=q_tile.device, dtype=torch.float32)
    d_ref.scatter_(-1, argmax.long().unsqueeze(-1), d.unsqueeze(-1))
    d_ref_g = d_ref.view(bsz, kv_heads, group_size, q_len, complete, num_refs)
    grad_b = torch.zeros_like(level_biases, dtype=torch.float32)
    grad_k = torch.zeros_like(level_keys, dtype=torch.float32)
    grad_b[:, :, :complete] = d_ref_g.sum(dim=(2, 3)) * level_scale
    grad_k[:, :, :complete] = torch.einsum("bkgqnr,bkgqd->bknrd", d_ref_g, q_f) * level_scale
    return scores, argmax, pred_lse, kl_per_q, grad_k, grad_b

def test_dispatch_routes_through_triton_node_ops_on_train_and_eval(monkeypatch) -> None:
    gen = torch.Generator().manual_seed(401)
    q = torch.randn(2, 8, 35, 32, generator=gen, dtype=torch.bfloat16)
    k = torch.randn(2, 2, 35, 32, generator=gen, dtype=torch.bfloat16)
    lengths = torch.tensor([35, 29], dtype=torch.int64)
    cfg = ZHAConfig(chunk_size=4, depth=2, num_references=6)
    init = torch.randn(2, 6, 32, generator=torch.Generator().manual_seed(409), dtype=torch.float32)
    r_base, r_hook = ZHA(cfg, kv_heads=2, head_dim=32), ZHA(cfg, kv_heads=2, head_dim=32)
    with torch.no_grad():
        r_base.reference_queries.copy_(init)
        r_hook.reference_queries.copy_(init)
    tcfg = TrainingConfig(query_tile_size=11, key_tile_size=16, node_tile_size=3)
    batch = AttentionBatch(q, k, lengths=lengths)
    m_base = ReferenceTrainer(r_base, tcfg).step([batch])

    score_calls = grad_calls = 0
    cache: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    def fake_score(q_tile, lk, lb, masses, tlse, clse, qf, width, complete, gs, scale, *, store_scores):
        nonlocal score_calls
        score_calls += 1
        s, a, plse, kl, _, _ = _pytorch_reference_node_ops(
            q_tile, lk, lb, masses, tlse, clse, None, qf, width, complete, gs, scale, 1.0,
        )
        cache[score_calls] = (lk, lb, clse)
        return (s, a, plse, kl) if store_scores else (None, None, plse, kl)

    def fake_grad(q_tile, s, a, masses, tlse, plse, rlen, gk, gb, qf, width, complete, gs, scale, lscale):
        nonlocal grad_calls
        grad_calls += 1
        lk, lb, clse = cache[score_calls]
        _, _, _, _, dgk, dgb = _pytorch_reference_node_ops(
            q_tile, lk, lb, masses, tlse, clse, rlen, qf, width, complete, gs, scale, lscale,
        )
        gk.add_(dgk)
        gb.add_(dgb)

    monkeypatch.setattr(train_mod, "can_use_triton_node_ops", lambda *_args: True)
    monkeypatch.setattr(train_mod, "triton_score_nodes_max_kl", fake_score)
    monkeypatch.setattr(train_mod, "triton_accumulate_node_grads", fake_grad)
    monkeypatch.setattr(train_mod, "can_use_triton_teacher_leaf_lse", lambda *_args: True)
    monkeypatch.setattr(train_mod, "triton_teacher_leaf_lse", _pytorch_reference_teacher)

    tr = ReferenceTrainer(r_hook, tcfg)
    m_hook = tr.step([batch])
    assert score_calls == grad_calls and score_calls > 0
    torch.testing.assert_close(m_hook.loss, m_base.loss, rtol=2e-2, atol=2e-2)
    cos = torch.nn.functional.cosine_similarity(
        r_hook.reference_queries.grad.flatten(),
        r_base.reference_queries.grad.flatten(),
        dim=0,
    )
    assert float(cos.item()) > 0.995
    # FP32-accumulated node logits also closely match the exact FP32 autograd reference.
    r_fp32 = ZHA(cfg, kv_heads=2, head_dim=32)
    with torch.no_grad():
        r_fp32.reference_queries.copy_(init)
    fp32_loss = train_mod.distillation_loss(r_fp32, AttentionBatch(q.float(), k.float(), lengths=lengths)).loss
    fp32_grad, = torch.autograd.grad(fp32_loss, r_fp32.reference_queries)
    cos_fp32 = torch.nn.functional.cosine_similarity(
        r_hook.reference_queries.grad.flatten(), fp32_grad.flatten(), dim=0,
    )
    assert float(cos_fp32.item()) > 0.999
    prev_grad = grad_calls
    tr.evaluate([batch])
    assert grad_calls == prev_grad

@pytest.mark.parametrize("key_tile_size", [4, 8, 64])
def test_fallback_diagonal_mask_matches_across_key_tiles(key_tile_size: int) -> None:
    gen = torch.Generator().manual_seed(313)
    q = torch.randn(2, 4, 25, 16, generator=gen, dtype=torch.float64)
    k = torch.randn(2, 2, 25, 16, generator=gen, dtype=torch.float64)
    all_pos = torch.arange(25, dtype=torch.long)
    query_first, end, chunk_size, group_size = 5, 22, 4, 2
    q_scaled = q[:, :, query_first:end] / sqrt(16)
    q_grouped = q_scaled.reshape(4, group_size * (end - query_first), 16)
    query_ids = all_pos[query_first:end]
    sink, masses = _teacher_leaf_logits(
        q_scaled, q_grouped, (), None, k, k[:, :, :1], all_pos, query_ids,
        query_first, end, chunk_size, key_tile_size, group_size, torch.float64,
    )
    ref_sink, ref_masses = _teacher_leaf_logits(
        q_scaled, q_grouped, (), None, k, k[:, :, :1], all_pos, query_ids,
        query_first, end, chunk_size, 1, group_size, torch.float64,
    )
    torch.testing.assert_close(sink, ref_sink, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(masses, ref_masses, rtol=1e-12, atol=1e-12)

@_NEEDS_TRITON_CUDA
@pytest.mark.parametrize("chunk_size", [2, 4, 8, 16, 32, 64, 128, 256])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("head_dim,group_size", [(48, 1), (128, 4)])
def test_triton_teacher_leaf_lse_matches_pytorch_cuda(
    chunk_size: int,
    dtype: torch.dtype,
    head_dim: int,
    group_size: int,
) -> None:
    torch.manual_seed(42 + chunk_size + head_dim)
    bsz, kv_heads = 2, 2
    heads = kv_heads * group_size
    seq_len = max(chunk_size * 3 + 37, 195)
    q_full = torch.randn(bsz, heads, seq_len, head_dim, device="cuda", dtype=dtype)
    k_full = torch.randn(bsz, kv_heads, seq_len, head_dim, device="cuda", dtype=dtype)
    scale = 1.0 / sqrt(head_dim)

    assert can_use_triton_teacher_leaf_lse(q_full, k_full, chunk_size, torch.float32)
    assert not can_use_triton_teacher_leaf_lse(q_full, k_full, 3, torch.float32)
    assert not can_use_triton_teacher_leaf_lse(q_full.float(), k_full.float(), chunk_size, torch.float32)

    for query_first, q_len in ((chunk_size + 1, 1), (chunk_size + 1, 65), (chunk_size + 17, 130)):
        end = min(query_first + q_len, seq_len)
        q_tile = q_full[:, :, query_first:end]  # intentionally non-contiguous slice
        got_sink, got_masses, got_lse = triton_teacher_leaf_lse(
            q_tile, k_full, query_first, end, chunk_size, group_size, scale,
        )
        ref_sink, ref_masses, ref_lse = _pytorch_reference_teacher(
            q_tile, k_full, query_first, end, chunk_size, group_size, scale,
        )
        atol = 3e-2 if dtype == torch.bfloat16 else 1e-2
        rtol = 1e-2 if dtype == torch.bfloat16 else 5e-3
        torch.testing.assert_close(got_sink, ref_sink, rtol=rtol, atol=atol)
        torch.testing.assert_close(got_lse, ref_lse, rtol=rtol, atol=atol)
        assert torch.equal(got_masses.isneginf(), ref_masses.isneginf())
        finite = torch.isfinite(ref_masses)
        torch.testing.assert_close(got_masses[finite], ref_masses[finite], rtol=rtol, atol=atol)

@_NEEDS_TRITON_CUDA
def test_triton_teacher_leaf_lse_end_to_end_and_nan_propagation(monkeypatch) -> None:
    torch.manual_seed(99)
    q = torch.randn(2, 8, 600, 128, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(2, 2, 600, 128, device="cuda", dtype=torch.bfloat16)
    for chunk_size, depth in ((256, 1), (4, 3)):
        cfg = ZHAConfig(chunk_size=chunk_size, depth=depth, num_references=16)
        init = torch.randn(2, 16, 128, device="cuda", dtype=torch.float32)
        r_tri = ZHA(cfg, kv_heads=2, head_dim=128, device="cuda")
        r_ref = ZHA(cfg, kv_heads=2, head_dim=128, device="cuda")
        with torch.no_grad():
            r_tri.reference_queries.copy_(init)
            r_ref.reference_queries.copy_(init)
        tcfg = TrainingConfig(query_tile_size=128, key_tile_size=512, node_tile_size=64)
        batch = AttentionBatch(q, k)

        m_tri = ReferenceTrainer(r_tri, tcfg).step([batch])
        e_tri = ReferenceTrainer(r_tri, tcfg).evaluate([batch])
        with monkeypatch.context() as mp:
            mp.setattr(train_mod, "can_use_triton_teacher_leaf_lse", lambda *_args: False)
            mp.setattr(train_mod, "can_use_triton_node_ops", lambda *_args: False)
            m_ref = ReferenceTrainer(r_ref, tcfg).step([batch])
            e_ref = ReferenceTrainer(r_ref, tcfg).evaluate([batch])

        torch.testing.assert_close(m_tri.loss, m_ref.loss, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(e_tri.loss, e_ref.loss, rtol=2e-2, atol=2e-2)
        cos = torch.nn.functional.cosine_similarity(
            r_tri.reference_queries.grad.flatten(),
            r_ref.reference_queries.grad.flatten(),
            dim=0,
        )
        assert float(cos.item()) > 0.999

    k_nan = k.clone()
    k_nan[0, 0, 10, 0] = float("nan")
    _, masses_nan, lse_nan = triton_teacher_leaf_lse(q[:, :, 257:321], k_nan, 257, 321, 256, 4, 1.0 / sqrt(128))
    assert torch.isnan(masses_nan[0, :4, :, 0]).all()
    assert torch.isnan(lse_nan[0, :4, :, 0]).all()

@_NEEDS_TRITON_CUDA
@pytest.mark.parametrize("num_refs", [1, 4, 6, 16, 64])
@pytest.mark.parametrize("complete", [1, 17, 130])
@pytest.mark.parametrize("head_dim", [48, 128])
@pytest.mark.parametrize("with_lengths", [False, True])
def test_triton_node_score_and_grad_matches_pytorch_cuda(
    num_refs: int,
    complete: int,
    head_dim: int,
    with_lengths: bool,
) -> None:
    torch.manual_seed(500 + num_refs * 7 + complete)
    bsz, kv_heads, group_size, q_len = 2, 2, 4, 73
    heads = kv_heads * group_size
    width = 4
    total_nodes = complete + 5
    query_first = max(width + 1, (complete - 3) * width + 2)
    scale = 1.0 / sqrt(head_dim)
    level_scale = 0.015

    q_full = torch.randn(bsz, heads, query_first + q_len + 4, head_dim, device="cuda", dtype=torch.bfloat16)
    q_tile = q_full[:, :, query_first : query_first + q_len]
    lk = torch.randn(bsz, kv_heads, total_nodes, num_refs, head_dim, device="cuda", dtype=torch.bfloat16)
    lb = torch.randn(bsz, kv_heads, total_nodes, num_refs, device="cuda", dtype=torch.float32) * 0.5
    masses = torch.randn(bsz, heads, q_len, complete + 1, device="cuda", dtype=torch.float32)
    q_pos = torch.arange(query_first, query_first + q_len, device="cuda")
    vis = torch.arange(complete, device="cuda")[None, :] < ((q_pos - 1) // width)[:, None]
    masses[..., :complete] = masses[..., :complete].masked_fill(~vis, -torch.inf)
    sink = torch.randn(bsz, heads, q_len, 1, device="cuda", dtype=torch.float32)
    teacher_lse = torch.logaddexp(sink, masses.logsumexp(-1, keepdim=True))
    tail_mask = torch.arange(complete + 1, device="cuda")[None, :] >= ((q_pos - 1) // width)[:, None]
    tail = masses.masked_fill(~tail_mask, -torch.inf).logsumexp(-1, keepdim=True)
    const_lse = torch.logaddexp(sink, tail)
    row_lengths = torch.tensor([query_first + q_len, query_first + 31], device="cuda", dtype=torch.int64) if with_lengths else None

    assert can_use_triton_node_ops(q_tile, lk, num_refs, torch.float32)
    got_s, got_a, got_plse, got_kl = triton_score_nodes_max_kl(
        q_tile, lk, lb, masses, teacher_lse, const_lse, query_first, width, complete, group_size, scale, store_scores=True,
    )
    eval_s, eval_a, eval_plse, eval_kl = triton_score_nodes_max_kl(
        q_tile, lk, lb, masses, teacher_lse, const_lse, query_first, width, complete, group_size, scale, store_scores=False,
    )
    assert eval_s is None and eval_a is None
    assert got_s is not None and got_a is not None
    torch.testing.assert_close(eval_plse, got_plse, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(eval_kl, got_kl, rtol=1e-5, atol=1e-5)

    got_gk = torch.zeros_like(lk, dtype=torch.float32)
    got_gb = torch.zeros_like(lb, dtype=torch.float32)
    triton_accumulate_node_grads(
        q_tile, got_s, got_a, masses, teacher_lse, got_plse, row_lengths,
        got_gk, got_gb, query_first, width, complete, group_size, scale, level_scale,
    )

    ref_s, _, ref_plse, ref_kl, ref_gk, ref_gb = _pytorch_reference_node_ops(
        q_tile, lk, lb, masses, teacher_lse, const_lse,
        row_lengths, query_first, width, complete, group_size, scale, level_scale,
    )
    assert torch.equal(got_s.isneginf(), ref_s.isneginf())
    fin = torch.isfinite(ref_s)
    torch.testing.assert_close(got_s[fin], ref_s[fin], rtol=1e-2, atol=3e-2)
    torch.testing.assert_close(got_plse, ref_plse, rtol=1e-2, atol=3e-2)
    torch.testing.assert_close(got_kl, ref_kl, rtol=2e-2, atol=5e-2)
    torch.testing.assert_close(got_gb, ref_gb, rtol=2e-2, atol=2e-2)
    cos = torch.nn.functional.cosine_similarity(got_gk.flatten(), ref_gk.flatten(), dim=0)
    assert float(cos.item()) > 0.995
