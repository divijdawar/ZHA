"""Fused Triton kernels for frozen Qwen3 backbone execution during ZHA distillation."""

import torch
from torch import Tensor

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]

TRITON_AVAILABLE = triton is not None and tl is not None

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_MAX_RMS_NORM_DIM = 16384
_MAX_QK_HEAD_DIM = 512
_SWIGLU_BLOCK_SIZE = 1024

def _next_block_size(size: int) -> int:
    return max(16, 1 << (size - 1).bit_length())

def _rms_norm_num_warps(block_h: int) -> int:
    if block_h <= 1024:
        return 4
    if block_h <= 8192:
        return 8
    return 16

def can_use_triton_rms_norm(x: Tensor, weight: Tensor) -> bool:
    """Return True when the fused Triton RMSNorm kernel supports these inputs."""
    if not TRITON_AVAILABLE:
        return False
    if not (x.is_cuda and weight.is_cuda and x.device == weight.device):
        return False
    if x.dtype != weight.dtype or x.dtype not in _SUPPORTED_DTYPES:
        return False
    if x.ndim < 1 or weight.ndim != 1 or x.shape[-1] != weight.shape[0]:
        return False
    return 1 <= weight.shape[0] <= _MAX_RMS_NORM_DIM

def can_use_triton_add_rms_norm(residual: Tensor, delta: Tensor, weight: Tensor) -> bool:
    """Return True when the fused in-place residual-add + RMSNorm kernel supports these inputs."""
    if not can_use_triton_rms_norm(residual, weight):
        return False
    if not (delta.is_cuda and delta.device == residual.device and delta.dtype == residual.dtype):
        return False
    if delta.shape != residual.shape or not residual.is_contiguous():
        return False
    return residual.numel() == 0 or residual.data_ptr() != delta.data_ptr()

def can_use_triton_qk_norm_rope(
    q: Tensor,
    k: Tensor,
    q_weight: Tensor,
    k_weight: Tensor,
    cos: Tensor,
    sin: Tensor,
) -> bool:
    """Return True when the fused QK-norm + RoPE + transpose kernel supports these inputs."""
    if not TRITON_AVAILABLE:
        return False
    tensors = (q, k, q_weight, k_weight, cos, sin)
    if not all(t.is_cuda and t.device == q.device for t in tensors):
        return False
    if q.dtype not in _SUPPORTED_DTYPES or not all(t.dtype == q.dtype for t in tensors):
        return False
    if q.ndim != 4 or k.ndim != 4 or q_weight.ndim != 1 or k_weight.ndim != 1:
        return False
    if cos.ndim != 3 or sin.ndim != 3 or cos.shape != sin.shape:
        return False
    bsz, seq_len, _, head_dim = q.shape
    if k.shape[0] != bsz or k.shape[1] != seq_len or k.shape[3] != head_dim:
        return False
    if q_weight.shape[0] != head_dim or k_weight.shape[0] != head_dim:
        return False
    if cos.shape[0] not in (1, bsz) or cos.shape[1] != seq_len or cos.shape[2] != head_dim:
        return False
    return 2 <= head_dim <= _MAX_QK_HEAD_DIM and head_dim % 2 == 0

def can_use_triton_swiglu(gate: Tensor, up: Tensor) -> bool:
    """Return True when the fused in-place SwiGLU kernel supports these inputs."""
    if not TRITON_AVAILABLE:
        return False
    if not (gate.is_cuda and up.is_cuda and gate.device == up.device):
        return False
    if gate.dtype != up.dtype or gate.dtype not in _SUPPORTED_DTYPES:
        return False
    return gate.shape == up.shape and gate.is_contiguous()

if TRITON_AVAILABLE:

    @triton.jit
    def _rms_norm_kernel(
        x_ptr,
        w_ptr,
        y_ptr,
        stride_xm,
        stride_ym,
        eps,
        H: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK_H)
        mask = cols < H
        x = tl.load(x_ptr + row * stride_xm + cols, mask=mask, other=0.0)
        x_f32 = x.to(tl.float32)
        var = tl.sum(x_f32 * x_f32, axis=0) * (1.0 / H)
        rstd = 1.0 / tl.sqrt(var + eps)
        w = tl.load(w_ptr + cols, mask=mask, other=0.0)
        normed = (x_f32 * rstd).to(x.dtype)
        y = (normed.to(tl.float32) * w.to(tl.float32)).to(x.dtype)
        tl.store(y_ptr + row * stride_ym + cols, y, mask=mask)

    @triton.jit
    def _add_rms_norm_inplace_kernel(
        r_ptr,
        d_ptr,
        w_ptr,
        y_ptr,
        stride_rm,
        stride_dm,
        stride_ym,
        eps,
        H: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK_H)
        mask = cols < H
        r_offs = row * stride_rm + cols
        r = tl.load(r_ptr + r_offs, mask=mask, other=0.0)
        d = tl.load(d_ptr + row * stride_dm + cols, mask=mask, other=0.0)
        summed = (r.to(tl.float32) + d.to(tl.float32)).to(r.dtype)
        tl.store(r_ptr + r_offs, summed, mask=mask)
        s_f32 = summed.to(tl.float32)
        var = tl.sum(s_f32 * s_f32, axis=0) * (1.0 / H)
        rstd = 1.0 / tl.sqrt(var + eps)
        w = tl.load(w_ptr + cols, mask=mask, other=0.0)
        normed = (s_f32 * rstd).to(r.dtype)
        y = (normed.to(tl.float32) * w.to(tl.float32)).to(r.dtype)
        tl.store(y_ptr + row * stride_ym + cols, y, mask=mask)

    @triton.jit
    def _qk_norm_rope_kernel(
        q_ptr,
        k_ptr,
        qw_ptr,
        kw_ptr,
        cos_ptr,
        sin_ptr,
        qo_ptr,
        ko_ptr,
        stride_qb,
        stride_qt,
        stride_qh,
        stride_kb,
        stride_kt,
        stride_kh,
        stride_cb,
        stride_ct,
        stride_sb,
        stride_st,
        stride_oqb,
        stride_oqh,
        stride_oqt,
        stride_okb,
        stride_okh,
        stride_okt,
        seq_len,
        num_q_heads,
        num_kv_heads,
        q_eps,
        k_eps,
        HALF: tl.constexpr,
        BLOCK_HALF: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        pid_t = tl.program_id(0).to(tl.int64)
        pid_b = tl.program_id(1).to(tl.int64)
        t_offs = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        d_offs = tl.arange(0, BLOCK_HALF)
        t_mask = t_offs < seq_len
        d_mask = d_offs < HALF
        mask = t_mask[:, None] & d_mask[None, :]
        inv_d = 1.0 / (2.0 * HALF)

        c_ptrs = cos_ptr + pid_b * stride_cb + t_offs[:, None] * stride_ct + d_offs[None, :]
        s_ptrs = sin_ptr + pid_b * stride_sb + t_offs[:, None] * stride_st + d_offs[None, :]
        c0 = tl.load(c_ptrs, mask=mask, other=0.0).to(tl.float32)
        c1 = tl.load(c_ptrs + HALF, mask=mask, other=0.0).to(tl.float32)
        s0 = tl.load(s_ptrs, mask=mask, other=0.0).to(tl.float32)
        s1 = tl.load(s_ptrs + HALF, mask=mask, other=0.0).to(tl.float32)

        qw0 = tl.load(qw_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        qw1 = tl.load(qw_ptr + HALF + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        q_ptrs = q_ptr + pid_b * stride_qb + t_offs[:, None] * stride_qt + d_offs[None, :]
        qo_ptrs = qo_ptr + pid_b * stride_oqb + t_offs[:, None] * stride_oqt + d_offs[None, :]
        for _ in range(0, num_q_heads):
            x0 = tl.load(q_ptrs, mask=mask, other=0.0)
            x1 = tl.load(q_ptrs + HALF, mask=mask, other=0.0)
            x0_f32 = x0.to(tl.float32)
            x1_f32 = x1.to(tl.float32)
            var = (tl.sum(x0_f32 * x0_f32, axis=1) + tl.sum(x1_f32 * x1_f32, axis=1)) * inv_d
            rstd = (1.0 / tl.sqrt(var + q_eps))[:, None]
            n0 = ((x0_f32 * rstd).to(x0.dtype).to(tl.float32) * qw0[None, :]).to(x0.dtype).to(tl.float32)
            n1 = ((x1_f32 * rstd).to(x1.dtype).to(tl.float32) * qw1[None, :]).to(x1.dtype).to(tl.float32)
            y0 = (n0 * c0 - n1 * s0).to(x0.dtype)
            y1 = (n1 * c1 + n0 * s1).to(x1.dtype)
            tl.store(qo_ptrs, y0, mask=mask)
            tl.store(qo_ptrs + HALF, y1, mask=mask)
            q_ptrs = q_ptrs + stride_qh
            qo_ptrs = qo_ptrs + stride_oqh

        kw0 = tl.load(kw_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        kw1 = tl.load(kw_ptr + HALF + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        k_ptrs = k_ptr + pid_b * stride_kb + t_offs[:, None] * stride_kt + d_offs[None, :]
        ko_ptrs = ko_ptr + pid_b * stride_okb + t_offs[:, None] * stride_okt + d_offs[None, :]
        for _ in range(0, num_kv_heads):
            x0 = tl.load(k_ptrs, mask=mask, other=0.0)
            x1 = tl.load(k_ptrs + HALF, mask=mask, other=0.0)
            x0_f32 = x0.to(tl.float32)
            x1_f32 = x1.to(tl.float32)
            var = (tl.sum(x0_f32 * x0_f32, axis=1) + tl.sum(x1_f32 * x1_f32, axis=1)) * inv_d
            rstd = (1.0 / tl.sqrt(var + k_eps))[:, None]
            n0 = ((x0_f32 * rstd).to(x0.dtype).to(tl.float32) * kw0[None, :]).to(x0.dtype).to(tl.float32)
            n1 = ((x1_f32 * rstd).to(x1.dtype).to(tl.float32) * kw1[None, :]).to(x1.dtype).to(tl.float32)
            y0 = (n0 * c0 - n1 * s0).to(x0.dtype)
            y1 = (n1 * c1 + n0 * s1).to(x1.dtype)
            tl.store(ko_ptrs, y0, mask=mask)
            tl.store(ko_ptrs + HALF, y1, mask=mask)
            k_ptrs = k_ptrs + stride_kh
            ko_ptrs = ko_ptrs + stride_okh

    @triton.jit
    def _swiglu_inplace_kernel(
        gate_ptr,
        up_ptr,
        n_elements,
        BLOCK_SIZE: tl.constexpr,
    ):
        offs = tl.program_id(0).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        g_raw = tl.load(gate_ptr + offs, mask=mask, other=0.0)
        u_raw = tl.load(up_ptr + offs, mask=mask, other=0.0)
        g = g_raw.to(tl.float32)
        silu_g = (g * tl.sigmoid(g)).to(g_raw.dtype)
        out = (silu_g.to(tl.float32) * u_raw.to(tl.float32)).to(g_raw.dtype)
        tl.store(gate_ptr + offs, out, mask=mask)

def triton_rms_norm(x: Tensor, weight: Tensor, eps: float) -> Tensor:
    """Apply Qwen3-style RMSNorm (FP32 variance, cast before weight multiply)."""
    if not TRITON_AVAILABLE:
        raise RuntimeError("triton is not available")
    if x.ndim < 1 or weight.ndim != 1 or x.shape[-1] != weight.shape[0]:
        raise ValueError("x[..., H] and weight[H] must agree on the last dimension")
    hidden = int(x.shape[-1])
    if hidden < 1 or hidden > _MAX_RMS_NORM_DIM:
        raise ValueError(f"hidden size must be in 1..{_MAX_RMS_NORM_DIM}")
    if x.numel() == 0:
        return torch.empty_like(x)
    x_c = x if x.is_contiguous() else x.contiguous()
    w_c = weight if weight.is_contiguous() else weight.contiguous()
    x_2d = x_c.view(-1, hidden)
    out = torch.empty_like(x_2d)
    block_h = _next_block_size(hidden)
    with torch.cuda.device(x_c.device):
        _rms_norm_kernel[(x_2d.shape[0],)](
            x_2d, w_c, out,
            x_2d.stride(0), out.stride(0),
            float(eps),
            H=hidden,
            BLOCK_H=block_h,
            num_warps=_rms_norm_num_warps(block_h),
        )
    return out.view(x.shape)

def triton_add_rms_norm_(residual: Tensor, delta: Tensor, weight: Tensor, eps: float) -> Tensor:
    """Update residual in place (residual += delta) and return RMSNorm(residual)."""
    if not TRITON_AVAILABLE:
        raise RuntimeError("triton is not available")
    if not residual.is_contiguous():
        raise ValueError("residual must be contiguous for in-place fused add_rms_norm")
    if delta.shape != residual.shape or weight.ndim != 1 or residual.shape[-1] != weight.shape[0]:
        raise ValueError("residual, delta, and weight shapes must match")
    hidden = int(residual.shape[-1])
    if hidden < 1 or hidden > _MAX_RMS_NORM_DIM:
        raise ValueError(f"hidden size must be in 1..{_MAX_RMS_NORM_DIM}")
    if residual.numel() == 0:
        return torch.empty_like(residual)
    if residual.data_ptr() == delta.data_ptr():
        raise ValueError("residual and delta must not alias")
    d_c = delta if delta.is_contiguous() else delta.contiguous()
    w_c = weight if weight.is_contiguous() else weight.contiguous()
    r_2d = residual.view(-1, hidden)
    d_2d = d_c.view(-1, hidden)
    out = torch.empty_like(r_2d)
    block_h = _next_block_size(hidden)
    with torch.cuda.device(residual.device):
        _add_rms_norm_inplace_kernel[(r_2d.shape[0],)](
            r_2d, d_2d, w_c, out,
            r_2d.stride(0), d_2d.stride(0), out.stride(0),
            float(eps),
            H=hidden,
            BLOCK_H=block_h,
            num_warps=_rms_norm_num_warps(block_h),
        )
    return out.view(residual.shape)

def triton_qk_norm_rope(
    q: Tensor,
    k: Tensor,
    q_weight: Tensor,
    k_weight: Tensor,
    cos: Tensor,
    sin: Tensor,
    q_eps: float,
    k_eps: float,
) -> tuple[Tensor, Tensor]:
    """Fuse QK RMSNorm, RoPE (rotate_half), and [B, T, H, D] -> [B, H, T, D] transpose."""
    if not TRITON_AVAILABLE:
        raise RuntimeError("triton is not available")
    if q.ndim != 4 or k.ndim != 4 or cos.ndim != 3 or sin.ndim != 3:
        raise ValueError("expected q/k [B, T, H, D] and cos/sin [1|B, T, D]")
    bsz, seq_len, num_q_heads, head_dim = q.shape
    num_kv_heads = k.shape[2]
    if head_dim < 2 or head_dim > _MAX_QK_HEAD_DIM or head_dim % 2 != 0:
        raise ValueError(f"head_dim must be even and in 2..{_MAX_QK_HEAD_DIM}")
    q_out = torch.empty((bsz, num_q_heads, seq_len, head_dim), device=q.device, dtype=q.dtype)
    k_out = torch.empty((bsz, num_kv_heads, seq_len, head_dim), device=k.device, dtype=k.dtype)
    if bsz == 0 or seq_len == 0:
        return q_out, k_out
    q_c = q if q.stride(-1) == 1 else q.contiguous()
    k_c = k if k.stride(-1) == 1 else k.contiguous()
    cos_c = cos if cos.stride(-1) == 1 else cos.contiguous()
    sin_c = sin if sin.stride(-1) == 1 else sin.contiguous()
    qw_c = q_weight if q_weight.is_contiguous() else q_weight.contiguous()
    kw_c = k_weight if k_weight.is_contiguous() else k_weight.contiguous()

    half = head_dim // 2
    block_half = _next_block_size(half)
    block_t = 4 if (bsz * seq_len <= 8192 or block_half >= 256) else 8
    num_warps = 2 if block_half <= 32 else (4 if block_half <= 128 else 8)
    grid = ((seq_len + block_t - 1) // block_t, bsz)
    stride_cb = 0 if cos_c.shape[0] == 1 else cos_c.stride(0)
    stride_sb = 0 if sin_c.shape[0] == 1 else sin_c.stride(0)

    with torch.cuda.device(q_c.device):
        _qk_norm_rope_kernel[grid](
            q_c, k_c, qw_c, kw_c, cos_c, sin_c, q_out, k_out,
            q_c.stride(0), q_c.stride(1), q_c.stride(2),
            k_c.stride(0), k_c.stride(1), k_c.stride(2),
            stride_cb, cos_c.stride(1),
            stride_sb, sin_c.stride(1),
            q_out.stride(0), q_out.stride(1), q_out.stride(2),
            k_out.stride(0), k_out.stride(1), k_out.stride(2),
            seq_len, num_q_heads, num_kv_heads,
            float(q_eps), float(k_eps),
            HALF=half,
            BLOCK_HALF=block_half,
            BLOCK_T=block_t,
            num_warps=num_warps,
        )
    return q_out, k_out

def triton_swiglu_(gate: Tensor, up: Tensor) -> Tensor:
    """Compute gate = silu(gate) * up in place and return gate."""
    if not TRITON_AVAILABLE:
        raise RuntimeError("triton is not available")
    if not gate.is_contiguous():
        raise ValueError("gate must be contiguous for in-place fused SwiGLU")
    if gate.shape != up.shape:
        raise ValueError("gate and up must have identical shapes")
    n_elements = gate.numel()
    if n_elements == 0:
        return gate
    up_c = up if up.is_contiguous() else up.contiguous()
    grid = ((n_elements + _SWIGLU_BLOCK_SIZE - 1) // _SWIGLU_BLOCK_SIZE,)
    with torch.cuda.device(gate.device):
        _swiglu_inplace_kernel[grid](
            gate.view(-1), up_c.view(-1), n_elements,
            BLOCK_SIZE=_SWIGLU_BLOCK_SIZE,
            num_warps=4,
        )
    return gate
