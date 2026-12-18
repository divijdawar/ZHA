"""Tests for the fused Triton teacher_leaf_lse kernel and dispatch guards."""

import ast
from math import sqrt
from pathlib import Path

import pytest
import torch

from zha import ZHA, ZHAConfig
from zha.kernels import TRITON_AVAILABLE, can_use_triton_teacher_leaf_lse, triton_teacher_leaf_lse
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
    kernel_fns = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name.startswith("_teacher_leaf_lse_")
    ]
    assert len(kernel_fns) == 2
    for fn in kernel_fns:
        forbidden = [n for n in ast.walk(fn) if isinstance(n, (ast.Break, ast.Continue))]
        assert not forbidden, f"Triton kernel {fn.name} must not contain break/continue"

    q_cpu = torch.randn(1, 4, 8, 64, dtype=torch.bfloat16)
    k_cpu = torch.randn(1, 2, 16, 64, dtype=torch.bfloat16)
    assert not can_use_triton_teacher_leaf_lse(q_cpu, k_cpu, 4, torch.float32)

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
