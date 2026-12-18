"""Fused Triton kernels for ZHA distillation with safe CPU/non-Triton fallback."""

from math import log
import torch
from torch import Tensor

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]

TRITON_AVAILABLE = triton is not None and tl is not None

_LN2 = log(2.0)
_LOG2E = 1.0 / _LN2
_BLOCK_M = 64
_BLOCK_N = 64
_SMALL_CHUNK_SIZES = frozenset((2, 4, 8, 16, 32))
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16)

def can_use_triton_teacher_leaf_lse(
    queries: Tensor,
    keys: Tensor,
    chunk_size: int,
    acc_dtype: torch.dtype,
) -> bool:
    """Return True when the fused Triton teacher_leaf_lse kernel supports these inputs."""
    if not TRITON_AVAILABLE:
        return False
    if not (queries.is_cuda and keys.is_cuda and queries.device == keys.device):
        return False
    if acc_dtype != torch.float32:
        return False
    if queries.dtype != keys.dtype or queries.dtype not in _SUPPORTED_DTYPES:
        return False
    head_dim = queries.shape[-1]
    if head_dim < 1 or head_dim > 256:
        return False
    return chunk_size in _SMALL_CHUNK_SIZES or (chunk_size >= _BLOCK_N and chunk_size % _BLOCK_N == 0)

def _next_block_d(head_dim: int) -> int:
    return max(16, 1 << (head_dim - 1).bit_length())

if TRITON_AVAILABLE:

    @triton.jit
    def _teacher_leaf_lse_large_chunk_kernel(
        q_ptr,
        k_ptr,
        sink_ptr,
        masses_ptr,
        lse_ptr,
        stride_qb,
        stride_qh,
        stride_qt,
        stride_qd,
        stride_kb,
        stride_kh,
        stride_kt,
        stride_kd,
        stride_sb,
        stride_sh,
        stride_sq,
        stride_mb,
        stride_mh,
        stride_mq,
        stride_mc,
        stride_lb,
        stride_lh,
        stride_lq,
        heads,
        group_size,
        q_len,
        query_first,
        end,
        n_chunks,
        num_q_blocks,
        head_dim,
        scale,
        scale_log2,
        CHUNK_SIZE: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
        EVEN_D: tl.constexpr,
    ):
        """Fused sink + causal chunk logsumexp + total LSE for chunk_size divisible by BLOCK_N."""
        pid_bh = tl.program_id(0)
        # Schedule the longest causal query blocks first to minimize tail-wave imbalance.
        pid_m = num_q_blocks - 1 - tl.program_id(1)
        pid_b = pid_bh // heads
        pid_h = pid_bh - pid_b * heads
        pid_kv = pid_h // group_size

        pid_b64 = pid_b.to(tl.int64)
        pid_h64 = pid_h.to(tl.int64)
        pid_kv64 = pid_kv.to(tl.int64)

        q_base = q_ptr + pid_b64 * stride_qb + pid_h64 * stride_qh
        k_base = k_ptr + pid_b64 * stride_kb + pid_kv64 * stride_kh
        s_base = sink_ptr + pid_b64 * stride_sb + pid_h64 * stride_sh
        m_base = masses_ptr + pid_b64 * stride_mb + pid_h64 * stride_mh
        l_base = lse_ptr + pid_b64 * stride_lb + pid_h64 * stride_lh

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = tl.arange(0, BLOCK_N)
        offs_d = tl.arange(0, BLOCK_D)
        mask_m = offs_m < q_len
        q_pos = query_first + offs_m

        q_ptrs = q_base + offs_m[:, None] * stride_qt + offs_d[None, :] * stride_qd
        if EVEN_D:
            q = tl.load(q_ptrs, mask=mask_m[:, None], other=0.0)
            k0 = tl.load(k_base + offs_d * stride_kd)
        else:
            mask_d = offs_d < head_dim
            q = tl.load(q_ptrs, mask=mask_m[:, None] & mask_d[None, :], other=0.0)
            k0 = tl.load(k_base + offs_d * stride_kd, mask=mask_d, other=0.0)

        sink = tl.sum(q.to(tl.float32) * k0.to(tl.float32)[None, :], axis=1) * scale
        tl.store(s_base + offs_m * stride_sq, sink, mask=mask_m)

        ln2 = 0.6931471805599453
        log2e = 1.4426950408889634
        m_tot = sink * log2e
        l_tot = tl.full((BLOCK_M,), 1.0, dtype=tl.float32)

        q_min_pos = query_first + pid_m * BLOCK_M
        q_max_pos = tl.minimum(q_min_pos + BLOCK_M, end) - 1
        full_chunks = tl.minimum(q_min_pos // CHUNK_SIZE, n_chunks)
        max_c = tl.minimum((q_max_pos - 1) // CHUNK_SIZE + 1, n_chunks)

        # 1) Strictly causal prefix chunks: all keys are valid and <= q_min_pos.
        for c in range(0, full_chunks):
            m_c = tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32)
            l_c = tl.zeros((BLOCK_M,), dtype=tl.float32)
            chunk_start = 1 + c * CHUNK_SIZE
            for sub in range(0, CHUNK_SIZE, BLOCK_N):
                k_pos = chunk_start + sub + offs_n
                k_ptrs = k_base + k_pos[:, None] * stride_kt + offs_d[None, :] * stride_kd
                if EVEN_D:
                    k = tl.load(k_ptrs)
                else:
                    k = tl.load(k_ptrs, mask=(offs_d < head_dim)[None, :], other=0.0)
                scores = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * scale_log2
                m_blk = tl.max(scores, axis=1)
                m_new = tl.maximum(m_c, m_blk)
                m_new_safe = tl.where(m_new == -float("inf"), 0.0, m_new)
                alpha = tl.where(m_c == -float("inf"), 0.0, tl.exp2(m_c - m_new_safe))
                l_c = l_c * alpha + tl.sum(tl.exp2(scores - m_new_safe[:, None]), axis=1)
                m_c = m_new

            m_c_inf = m_c == -float("inf")
            lse_c = tl.where(m_c_inf, -float("inf"), (m_c + tl.log2(tl.where(m_c_inf, 1.0, l_c))) * ln2)
            tl.store(m_base + offs_m * stride_mq + c * stride_mc, lse_c, mask=mask_m)

            mt_new = tl.maximum(m_tot, m_c)
            mt_safe = tl.where(mt_new == -float("inf"), 0.0, mt_new)
            w_tot = tl.where(m_tot == -float("inf"), 0.0, tl.exp2(m_tot - mt_safe))
            w_c = tl.where(m_c_inf, 0.0, tl.exp2(m_c - mt_safe))
            l_tot = l_tot * w_tot + l_c * w_c
            m_tot = mt_new

        # 2) Diagonal chunks overlapping [q_min_pos, q_max_pos] or end.
        for c in range(full_chunks, max_c):
            m_c = tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32)
            l_c = tl.zeros((BLOCK_M,), dtype=tl.float32)
            chunk_start = 1 + c * CHUNK_SIZE
            for sub in range(0, CHUNK_SIZE, BLOCK_N):
                k_start = chunk_start + sub
                if k_start <= q_max_pos:
                    k_pos = k_start + offs_n
                    mask_n = k_pos < end
                    k_ptrs = k_base + k_pos[:, None] * stride_kt + offs_d[None, :] * stride_kd
                    if EVEN_D:
                        k = tl.load(k_ptrs, mask=mask_n[:, None], other=0.0)
                    else:
                        k = tl.load(k_ptrs, mask=mask_n[:, None] & (offs_d < head_dim)[None, :], other=0.0)
                    scores = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * scale_log2
                    causal = (k_pos[None, :] <= q_pos[:, None]) & mask_n[None, :]
                    scores = tl.where(causal, scores, -float("inf"))
                    m_blk = tl.max(scores, axis=1)
                    m_new = tl.maximum(m_c, m_blk)
                    m_new_safe = tl.where(m_new == -float("inf"), 0.0, m_new)
                    alpha = tl.where(m_c == -float("inf"), 0.0, tl.exp2(m_c - m_new_safe))
                    l_c = l_c * alpha + tl.sum(tl.exp2(scores - m_new_safe[:, None]), axis=1)
                    m_c = m_new

            m_c_inf = m_c == -float("inf")
            lse_c = tl.where(m_c_inf, -float("inf"), (m_c + tl.log2(tl.where(m_c_inf, 1.0, l_c))) * ln2)
            tl.store(m_base + offs_m * stride_mq + c * stride_mc, lse_c, mask=mask_m)

            mt_new = tl.maximum(m_tot, m_c)
            mt_safe = tl.where(mt_new == -float("inf"), 0.0, mt_new)
            w_tot = tl.where(m_tot == -float("inf"), 0.0, tl.exp2(m_tot - mt_safe))
            w_c = tl.where(m_c_inf, 0.0, tl.exp2(m_c - mt_safe))
            l_tot = l_tot * w_tot + l_c * w_c
            m_tot = mt_new

        # 3) Strictly future chunks: fill with -inf without loading K.
        offs_cf = tl.arange(0, 64)
        neg_inf = tl.full((BLOCK_M, 64), -float("inf"), dtype=tl.float32)
        for c_start in range(max_c, n_chunks, 64):
            c_offs = c_start + offs_cf
            tl.store(
                m_base + offs_m[:, None] * stride_mq + c_offs[None, :] * stride_mc,
                neg_inf,
                mask=mask_m[:, None] & (c_offs[None, :] < n_chunks),
            )

        m_tot_inf = m_tot == -float("inf")
        lse_tot = tl.where(m_tot_inf, -float("inf"), (m_tot + tl.log2(tl.where(m_tot_inf, 1.0, l_tot))) * ln2)
        tl.store(l_base + offs_m * stride_lq, lse_tot, mask=mask_m)

    @triton.jit
    def _teacher_leaf_lse_small_chunk_kernel(
        q_ptr,
        k_ptr,
        sink_ptr,
        masses_ptr,
        lse_ptr,
        stride_qb,
        stride_qh,
        stride_qt,
        stride_qd,
        stride_kb,
        stride_kh,
        stride_kt,
        stride_kd,
        stride_sb,
        stride_sh,
        stride_sq,
        stride_mb,
        stride_mh,
        stride_mq,
        stride_mc,
        stride_lb,
        stride_lh,
        stride_lq,
        heads,
        group_size,
        q_len,
        query_first,
        end,
        n_chunks,
        num_k_blocks,
        num_q_blocks,
        head_dim,
        scale,
        scale_log2,
        CHUNK_SIZE: tl.constexpr,
        CHUNKS_PER_BLOCK: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
        EVEN_D: tl.constexpr,
    ):
        """Fused sink + causal chunk logsumexp + total LSE for power-of-2 chunk_size < BLOCK_N."""
        pid_bh = tl.program_id(0)
        pid_m = num_q_blocks - 1 - tl.program_id(1)
        pid_b = pid_bh // heads
        pid_h = pid_bh - pid_b * heads
        pid_kv = pid_h // group_size

        pid_b64 = pid_b.to(tl.int64)
        pid_h64 = pid_h.to(tl.int64)
        pid_kv64 = pid_kv.to(tl.int64)

        q_base = q_ptr + pid_b64 * stride_qb + pid_h64 * stride_qh
        k_base = k_ptr + pid_b64 * stride_kb + pid_kv64 * stride_kh
        s_base = sink_ptr + pid_b64 * stride_sb + pid_h64 * stride_sh
        m_base = masses_ptr + pid_b64 * stride_mb + pid_h64 * stride_mh
        l_base = lse_ptr + pid_b64 * stride_lb + pid_h64 * stride_lh

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = tl.arange(0, BLOCK_N)
        offs_c = tl.arange(0, CHUNKS_PER_BLOCK)
        offs_d = tl.arange(0, BLOCK_D)
        mask_m = offs_m < q_len
        q_pos = query_first + offs_m

        q_ptrs = q_base + offs_m[:, None] * stride_qt + offs_d[None, :] * stride_qd
        if EVEN_D:
            q = tl.load(q_ptrs, mask=mask_m[:, None], other=0.0)
            k0 = tl.load(k_base + offs_d * stride_kd)
        else:
            mask_d = offs_d < head_dim
            q = tl.load(q_ptrs, mask=mask_m[:, None] & mask_d[None, :], other=0.0)
            k0 = tl.load(k_base + offs_d * stride_kd, mask=mask_d, other=0.0)

        sink = tl.sum(q.to(tl.float32) * k0.to(tl.float32)[None, :], axis=1) * scale
        tl.store(s_base + offs_m * stride_sq, sink, mask=mask_m)

        ln2 = 0.6931471805599453
        log2e = 1.4426950408889634
        m_tot = sink * log2e
        l_tot = tl.full((BLOCK_M,), 1.0, dtype=tl.float32)

        q_min_pos = query_first + pid_m * BLOCK_M
        q_max_pos = tl.minimum(q_min_pos + BLOCK_M, end) - 1
        full_k_blocks = tl.minimum(q_min_pos // BLOCK_N, num_k_blocks)
        max_k_blocks = tl.minimum((q_max_pos - 1) // BLOCK_N + 1, num_k_blocks)

        # 1) Strictly causal prefix K blocks: no causal or bounds mask on K.
        for kb in range(0, full_k_blocks):
            k_pos = 1 + kb * BLOCK_N + offs_n
            k_ptrs = k_base + k_pos[:, None] * stride_kt + offs_d[None, :] * stride_kd
            if EVEN_D:
                k = tl.load(k_ptrs)
            else:
                k = tl.load(k_ptrs, mask=(offs_d < head_dim)[None, :], other=0.0)
            scores = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * scale_log2
            s_3d = tl.reshape(scores, (BLOCK_M, CHUNKS_PER_BLOCK, CHUNK_SIZE))
            m_c = tl.max(s_3d, axis=2)
            m_c_inf = m_c == -float("inf")
            m_c_safe = tl.where(m_c_inf, 0.0, m_c)
            l_c = tl.sum(tl.exp2(s_3d - m_c_safe[:, :, None]), axis=2)
            lse_c = tl.where(m_c_inf, -float("inf"), (m_c + tl.log2(tl.where(m_c_inf, 1.0, l_c))) * ln2)
            c_offs = kb * CHUNKS_PER_BLOCK + offs_c
            tl.store(m_base + offs_m[:, None] * stride_mq + c_offs[None, :] * stride_mc, lse_c, mask=mask_m[:, None])

            m_blk = tl.max(m_c, axis=1)
            mt_new = tl.maximum(m_tot, m_blk)
            mt_safe = tl.where(mt_new == -float("inf"), 0.0, mt_new)
            w_tot = tl.where(m_tot == -float("inf"), 0.0, tl.exp2(m_tot - mt_safe))
            w_c = tl.where(m_c_inf, 0.0, tl.exp2(m_c - mt_safe[:, None]))
            l_tot = l_tot * w_tot + tl.sum(l_c * w_c, axis=1)
            m_tot = mt_new

        # 2) Diagonal K blocks overlapping [q_min_pos, q_max_pos] or end.
        for kb in range(full_k_blocks, max_k_blocks):
            k_pos = 1 + kb * BLOCK_N + offs_n
            mask_n = k_pos < end
            k_ptrs = k_base + k_pos[:, None] * stride_kt + offs_d[None, :] * stride_kd
            if EVEN_D:
                k = tl.load(k_ptrs, mask=mask_n[:, None], other=0.0)
            else:
                k = tl.load(k_ptrs, mask=mask_n[:, None] & (offs_d < head_dim)[None, :], other=0.0)
            scores = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * scale_log2
            causal = (k_pos[None, :] <= q_pos[:, None]) & mask_n[None, :]
            scores = tl.where(causal, scores, -float("inf"))
            s_3d = tl.reshape(scores, (BLOCK_M, CHUNKS_PER_BLOCK, CHUNK_SIZE))
            m_c = tl.max(s_3d, axis=2)
            m_c_inf = m_c == -float("inf")
            m_c_safe = tl.where(m_c_inf, 0.0, m_c)
            l_c = tl.sum(tl.exp2(s_3d - m_c_safe[:, :, None]), axis=2)
            lse_c = tl.where(m_c_inf, -float("inf"), (m_c + tl.log2(tl.where(m_c_inf, 1.0, l_c))) * ln2)
            c_offs = kb * CHUNKS_PER_BLOCK + offs_c
            tl.store(
                m_base + offs_m[:, None] * stride_mq + c_offs[None, :] * stride_mc,
                lse_c,
                mask=mask_m[:, None] & (c_offs[None, :] < n_chunks),
            )

            m_blk = tl.max(m_c, axis=1)
            mt_new = tl.maximum(m_tot, m_blk)
            mt_safe = tl.where(mt_new == -float("inf"), 0.0, mt_new)
            w_tot = tl.where(m_tot == -float("inf"), 0.0, tl.exp2(m_tot - mt_safe))
            w_c = tl.where(m_c_inf, 0.0, tl.exp2(m_c - mt_safe[:, None]))
            l_tot = l_tot * w_tot + tl.sum(l_c * w_c, axis=1)
            m_tot = mt_new

        # 3) Strictly future K blocks: fill with -inf without loading K.
        neg_inf = tl.full((BLOCK_M, CHUNKS_PER_BLOCK), -float("inf"), dtype=tl.float32)
        for kb in range(max_k_blocks, num_k_blocks):
            c_offs = kb * CHUNKS_PER_BLOCK + offs_c
            tl.store(
                m_base + offs_m[:, None] * stride_mq + c_offs[None, :] * stride_mc,
                neg_inf,
                mask=mask_m[:, None] & (c_offs[None, :] < n_chunks),
            )

        m_tot_inf = m_tot == -float("inf")
        lse_tot = tl.where(m_tot_inf, -float("inf"), (m_tot + tl.log2(tl.where(m_tot_inf, 1.0, l_tot))) * ln2)
        tl.store(l_base + offs_m * stride_lq, lse_tot, mask=mask_m)

def triton_teacher_leaf_lse(
    queries: Tensor,
    keys: Tensor,
    query_first: int,
    end: int,
    chunk_size: int,
    group_size: int,
    scale: float,
) -> tuple[Tensor, Tensor, Tensor]:
    """Compute FP32 (sink, leaf_chunk_lse, teacher_lse) for queries [B, Hq, Q, D] and keys [B, Hkv, T, D].

    Assumes queries correspond to contiguous positions [query_first, end) with
    query_first >= 1 and end == query_first + Q <= T, using contiguous GQA grouping.
    """
    if not TRITON_AVAILABLE:
        raise RuntimeError("triton is not available")
    batch_size, heads, q_len, head_dim = queries.shape
    if query_first < 1 or q_len < 1 or end != query_first + q_len or end > keys.shape[2]:
        raise ValueError("require 1 <= query_first, q_len >= 1, and end == query_first + q_len <= T")
    if queries.stride(-1) != 1:
        queries = queries.contiguous()
    if keys.stride(-1) != 1:
        keys = keys.contiguous()

    n_chunks = (end - 2) // chunk_size + 1
    sink = torch.empty((batch_size, heads, q_len, 1), device=queries.device, dtype=torch.float32)
    masses = torch.empty((batch_size, heads, q_len, n_chunks), device=queries.device, dtype=torch.float32)
    teacher_lse = torch.empty((batch_size, heads, q_len, 1), device=queries.device, dtype=torch.float32)

    block_d = _next_block_d(head_dim)
    even_d = head_dim == block_d
    num_stages = 2 if block_d <= 128 else 1
    num_warps = 4
    num_q_blocks = (q_len + _BLOCK_M - 1) // _BLOCK_M
    grid = (batch_size * heads, num_q_blocks)
    scale_f = float(scale)
    scale_log2 = float(scale * _LOG2E)

    with torch.cuda.device(queries.device):
        if chunk_size in _SMALL_CHUNK_SIZES:
            num_k_blocks = (end - 2) // _BLOCK_N + 1
            _teacher_leaf_lse_small_chunk_kernel[grid](
                queries, keys, sink, masses, teacher_lse,
                queries.stride(0), queries.stride(1), queries.stride(2), queries.stride(3),
                keys.stride(0), keys.stride(1), keys.stride(2), keys.stride(3),
                sink.stride(0), sink.stride(1), sink.stride(2),
                masses.stride(0), masses.stride(1), masses.stride(2), masses.stride(3),
                teacher_lse.stride(0), teacher_lse.stride(1), teacher_lse.stride(2),
                heads, group_size, q_len, query_first, end, n_chunks, num_k_blocks, num_q_blocks,
                head_dim, scale_f, scale_log2,
                CHUNK_SIZE=chunk_size,
                CHUNKS_PER_BLOCK=_BLOCK_N // chunk_size,
                BLOCK_M=_BLOCK_M,
                BLOCK_N=_BLOCK_N,
                BLOCK_D=block_d,
                EVEN_D=even_d,
                num_warps=num_warps,
                num_stages=num_stages,
            )
        else:
            _teacher_leaf_lse_large_chunk_kernel[grid](
                queries, keys, sink, masses, teacher_lse,
                queries.stride(0), queries.stride(1), queries.stride(2), queries.stride(3),
                keys.stride(0), keys.stride(1), keys.stride(2), keys.stride(3),
                sink.stride(0), sink.stride(1), sink.stride(2),
                masses.stride(0), masses.stride(1), masses.stride(2), masses.stride(3),
                teacher_lse.stride(0), teacher_lse.stride(1), teacher_lse.stride(2),
                heads, group_size, q_len, query_first, end, n_chunks, num_q_blocks,
                head_dim, scale_f, scale_log2,
                CHUNK_SIZE=chunk_size,
                BLOCK_M=_BLOCK_M,
                BLOCK_N=_BLOCK_N,
                BLOCK_D=block_d,
                EVEN_D=even_d,
                num_warps=num_warps,
                num_stages=num_stages,
            )
    return sink, masses, teacher_lse
