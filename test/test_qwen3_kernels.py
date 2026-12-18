"""Tests for fused Qwen3 backbone Triton kernels and fallback guards."""

import ast
from pathlib import Path

import pytest
import torch
from torch import Tensor, nn
import torch.nn.functional as F

from adapters import Qwen3Adapter, apply_rotary_pos_emb
import adapters.qwen3_kernels as qk_mod
from adapters.qwen3_kernels import (
    TRITON_AVAILABLE,
    can_use_triton_add_rms_norm,
    can_use_triton_qk_norm_rope,
    can_use_triton_rms_norm,
    can_use_triton_swiglu,
    triton_add_rms_norm_,
    triton_qk_norm_rope,
    triton_rms_norm,
    triton_swiglu_,
)
from zha.train import AttentionBatch

_NEEDS_TRITON_CUDA = pytest.mark.skipif(
    not (TRITON_AVAILABLE and torch.cuda.is_available()),
    reason="CUDA + Triton unavailable",
)

def ref_rms_norm(x: Tensor, weight: Tensor, eps: float) -> Tensor:
    in_dtype = x.dtype
    x_f32 = x.to(torch.float32)
    var = x_f32.pow(2).mean(dim=-1, keepdim=True)
    return weight * (x_f32 * torch.rsqrt(var + eps)).to(in_dtype)

def ref_add_rms_norm_(residual: Tensor, delta: Tensor, weight: Tensor, eps: float) -> Tensor:
    residual.add_(delta)
    return ref_rms_norm(residual, weight, eps)

def ref_qk_norm_rope(
    q: Tensor,
    k: Tensor,
    q_weight: Tensor,
    k_weight: Tensor,
    cos: Tensor,
    sin: Tensor,
    q_eps: float,
    k_eps: float,
) -> tuple[Tensor, Tensor]:
    q_n = ref_rms_norm(q, q_weight, q_eps).transpose(1, 2)
    k_n = ref_rms_norm(k, k_weight, k_eps).transpose(1, 2)
    return apply_rotary_pos_emb(q_n, k_n, cos, sin)

def ref_swiglu_(gate: Tensor, up: Tensor) -> Tensor:
    gate.copy_(F.silu(gate) * up)
    return gate

def _tolerances(dtype: torch.dtype) -> tuple[float, float]:
    if dtype == torch.bfloat16:
        return 2e-2, 2e-2
    if dtype == torch.float16:
        return 3e-3, 3e-3
    return 1e-5, 1e-5

def test_qwen3_kernels_ast_and_cpu_guards(monkeypatch) -> None:
    source = Path(qk_mod.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    kernel_names = {
        "_rms_norm_kernel",
        "_add_rms_norm_inplace_kernel",
        "_qk_norm_rope_kernel",
        "_swiglu_inplace_kernel",
    }
    kernel_fns = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name in kernel_names
    ]
    assert {fn.name for fn in kernel_fns} == kernel_names
    for fn in kernel_fns:
        forbidden = [n for n in ast.walk(fn) if isinstance(n, (ast.Break, ast.Continue))]
        assert not forbidden, f"Triton kernel {fn.name} must not contain break/continue"

    x = torch.randn(2, 8, 64, dtype=torch.bfloat16)
    w = torch.randn(64, dtype=torch.bfloat16)
    q = torch.randn(2, 8, 4, 16, dtype=torch.bfloat16)
    k = torch.randn(2, 8, 2, 16, dtype=torch.bfloat16)
    qw = torch.randn(16, dtype=torch.bfloat16)
    cos = torch.randn(1, 8, 16, dtype=torch.bfloat16)
    assert not can_use_triton_rms_norm(x, w)
    assert not can_use_triton_add_rms_norm(x, x.clone(), w)
    assert not can_use_triton_qk_norm_rope(q, k, qw, qw, cos, cos)
    assert not can_use_triton_swiglu(x, x.clone())

    monkeypatch.setattr(qk_mod, "TRITON_AVAILABLE", False)
    with pytest.raises(RuntimeError, match="triton is not available"):
        triton_rms_norm(x, w, 1e-6)
    with pytest.raises(RuntimeError, match="triton is not available"):
        triton_add_rms_norm_(x.clone(), x, w, 1e-6)
    with pytest.raises(RuntimeError, match="triton is not available"):
        triton_qk_norm_rope(q, k, qw, qw, cos, cos, 1e-6, 1e-6)
    with pytest.raises(RuntimeError, match="triton is not available"):
        triton_swiglu_(x.clone(), x)

@_NEEDS_TRITON_CUDA
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("shape", [(0, 128), (1, 1), (2, 17, 128), (3, 19, 300), (2, 1025, 2560)])
@pytest.mark.parametrize("non_contig", [False, True])
def test_triton_rms_norm_parity(dtype: torch.dtype, shape: tuple[int, ...], non_contig: bool) -> None:
    torch.manual_seed(11)
    if non_contig and len(shape) == 3 and shape[1] > 1:
        x = torch.randn(shape[0], shape[1] * 2, shape[2], device="cuda", dtype=dtype)[:, ::2, :]
    else:
        x = torch.randn(shape, device="cuda", dtype=dtype)
    w = torch.randn(shape[-1], device="cuda", dtype=dtype)
    assert can_use_triton_rms_norm(x, w)
    got = triton_rms_norm(x, w, 1e-6)
    ref = ref_rms_norm(x, w, 1e-6)
    rtol, atol = _tolerances(dtype)
    torch.testing.assert_close(got, ref, rtol=rtol, atol=atol)

@_NEEDS_TRITON_CUDA
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("shape", [(0, 256), (2, 13, 300), (2, 513, 2560)])
@pytest.mark.parametrize("non_contig_delta", [False, True])
def test_triton_add_rms_norm_parity(dtype: torch.dtype, shape: tuple[int, ...], non_contig_delta: bool) -> None:
    torch.manual_seed(23)
    res = torch.randn(shape, device="cuda", dtype=dtype)
    if non_contig_delta and len(shape) == 3 and shape[1] > 1:
        delta = torch.randn(shape[0], shape[1] * 2, shape[2], device="cuda", dtype=dtype)[:, ::2, :]
    else:
        delta = torch.randn(shape, device="cuda", dtype=dtype)
    w = torch.randn(shape[-1], device="cuda", dtype=dtype)
    res_ref = res.clone()
    assert can_use_triton_add_rms_norm(res, delta, w)
    got = triton_add_rms_norm_(res, delta, w, 1e-6)
    ref = ref_add_rms_norm_(res_ref, delta, w, 1e-6)
    rtol, atol = _tolerances(dtype)
    torch.testing.assert_close(res, res_ref, rtol=rtol, atol=atol)
    torch.testing.assert_close(got, ref, rtol=rtol, atol=atol)
    if res.numel() > 0:
        assert not can_use_triton_add_rms_norm(res, res, w)

@_NEEDS_TRITON_CUDA
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize(
    "bsz,seq_len,hq,hkv,dim,broadcast_rope",
    [
        (2, 0, 4, 2, 64, True),
        (1, 1, 4, 4, 64, False),
        (2, 13, 8, 2, 96, True),
        (2, 513, 32, 8, 128, True),
        (2, 67, 8, 2, 128, False),
        (1, 33, 4, 2, 256, True),
    ],
)
def test_triton_qk_norm_rope_parity(
    dtype: torch.dtype,
    bsz: int,
    seq_len: int,
    hq: int,
    hkv: int,
    dim: int,
    broadcast_rope: bool,
) -> None:
    torch.manual_seed(37)
    q = torch.randn(bsz, seq_len, hq, dim, device="cuda", dtype=dtype)
    k = torch.randn(bsz, seq_len, hkv, dim, device="cuda", dtype=dtype)
    qw = torch.randn(dim, device="cuda", dtype=dtype)
    kw = torch.randn(dim, device="cuda", dtype=dtype)
    bc = 1 if broadcast_rope else bsz
    # Independent angles across both halves keep c0 != c1 and s0 != s1 while staying on [-1, 1] like RoPE.
    angles = torch.randn(bc, seq_len, dim, device="cuda", dtype=torch.float32) * 10.0
    cos = angles.cos().to(dtype)
    sin = angles.sin().to(dtype)
    assert can_use_triton_qk_norm_rope(q, k, qw, kw, cos, sin)
    got_q, got_k = triton_qk_norm_rope(q, k, qw, kw, cos, sin, 1e-6, 1e-5)
    ref_q, ref_k = ref_qk_norm_rope(q, k, qw, kw, cos, sin, 1e-6, 1e-5)
    ref_q_f32, ref_k_f32 = apply_rotary_pos_emb(
        ref_rms_norm(q, qw, 1e-6).transpose(1, 2).float(),
        ref_rms_norm(k, kw, 1e-5).transpose(1, 2).float(),
        cos.float(),
        sin.float(),
    )
    assert got_q.is_contiguous() and got_k.is_contiguous()
    rtol, atol = _tolerances(dtype)
    torch.testing.assert_close(got_q, ref_q_f32.to(dtype), rtol=rtol, atol=atol)
    torch.testing.assert_close(got_k, ref_k_f32.to(dtype), rtol=rtol, atol=atol)
    # Eager low-precision RoPE rounds q*cos and rotate_half(q)*sin separately before adding (up to 1-2 extra ULPs).
    eager_atol = 6.5e-2 if dtype == torch.bfloat16 else (8e-3 if dtype == torch.float16 else atol)
    torch.testing.assert_close(got_q, ref_q, rtol=rtol, atol=eager_atol)
    torch.testing.assert_close(got_k, ref_k, rtol=rtol, atol=eager_atol)

@_NEEDS_TRITON_CUDA
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("shape", [(0, 64), (1, 1, 7), (2, 129, 9728)])
@pytest.mark.parametrize("non_contig_up", [False, True])
def test_triton_swiglu_parity(dtype: torch.dtype, shape: tuple[int, ...], non_contig_up: bool) -> None:
    torch.manual_seed(53)
    gate = torch.randn(shape, device="cuda", dtype=dtype)
    if non_contig_up and len(shape) == 3 and shape[1] > 1:
        up = torch.randn(shape[0], shape[1] * 2, shape[2], device="cuda", dtype=dtype)[:, ::2, :]
    else:
        up = torch.randn(shape, device="cuda", dtype=dtype)
    gate_ref = gate.clone()
    assert can_use_triton_swiglu(gate, up)
    got = triton_swiglu_(gate, up)
    assert got.data_ptr() == gate.data_ptr()
    ref = ref_swiglu_(gate_ref, up)
    rtol, atol = _tolerances(dtype)
    torch.testing.assert_close(got, ref, rtol=rtol, atol=atol)

@_NEEDS_TRITON_CUDA
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_qwen3_inline_fused_stream_matches_eager_hook_on_cuda(dtype: torch.dtype) -> None:
    from test.test_qwen3_adapter import _TinyQwen3RMSNorm, _build_tiny_qwen3

    class _HFLikeRMSNorm(nn.Module):
        def __init__(self, weight: Tensor, eps: float) -> None:
            super().__init__()
            self.weight = nn.Parameter(weight.detach().clone())
            self.variance_epsilon = eps

        def forward(self, x: Tensor) -> Tensor:
            return ref_rms_norm(x, self.weight, self.variance_epsilon)

    model = _build_tiny_qwen3(
        seed=71,
        dtype=torch.float32,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=3,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=128,
    )
    for layer in model.model.layers:
        layer.mlp.act_fn = nn.SiLU()
    for parent in model.modules():
        for child_name, child in list(parent.named_children()):
            if isinstance(child, _TinyQwen3RMSNorm):
                setattr(parent, child_name, _HFLikeRMSNorm(child.weight, child.eps))
    model = model.to(device="cuda", dtype=dtype).eval()
    for param in model.parameters():
        param.requires_grad_(False)
    adapter = Qwen3Adapter()
    tokens = torch.randint(0, model.config.vocab_size, (2, 131), device="cuda")

    model.config._attn_implementation = "eager"
    eager_out: dict[int, AttentionBatch] = {}
    adapter.stream_layer_qk(model, tokens, lambda i, b: eager_out.__setitem__(i, b))
    model.config._attn_implementation = "sdpa"

    fused_out: dict[int, AttentionBatch] = {}
    adapter.stream_layer_qk(model, tokens, lambda i, b: fused_out.__setitem__(i, b))
    rtol, atol = (1e-4, 1e-4) if dtype == torch.float32 else (3e-2, 5e-2)
    for idx in range(3):
        torch.testing.assert_close(fused_out[idx].queries, eager_out[idx].queries, rtol=rtol, atol=atol)
        torch.testing.assert_close(fused_out[idx].keys, eager_out[idx].keys, rtol=rtol, atol=atol)
