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
_MAX_TRITON_REFS = 64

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

def can_use_triton_node_ops(
    queries: Tensor,
    level_keys: Tensor,
    num_refs: int,
    acc_dtype: torch.dtype,
) -> bool:
    """Return True when the fused Triton node score/KL and grad kernels support these inputs."""
    if not TRITON_AVAILABLE:
        return False
    if not (queries.is_cuda and level_keys.is_cuda and queries.device == level_keys.device):
        return False
    if acc_dtype != torch.float32:
        return False
    if queries.dtype != level_keys.dtype or queries.dtype not in _SUPPORTED_DTYPES:
        return False
    head_dim = queries.shape[-1]
    return 1 <= head_dim <= 256 and 1 <= num_refs <= _MAX_TRITON_REFS

def _next_block_d(head_dim: int) -> int:
    return max(16, 1 << (head_dim - 1).bit_length())

if TRITON_AVAILABLE:

    def _prune_teacher_large_configs(configs, named_args, **kwargs):
        block_d = named_args.get("BLOCK_D", kwargs.get("BLOCK_D", 128))
        chunk_size = named_args.get("CHUNK_SIZE", kwargs.get("CHUNK_SIZE", 64))
        pruned = [
            cfg for cfg in configs
            if chunk_size % cfg.kwargs["BLOCK_N"] == 0
            and (cfg.kwargs["BLOCK_M"] + cfg.kwargs["BLOCK_N"] * cfg.num_stages) * block_d * 2 <= 96 * 1024
        ]
        return pruned or [triton.Config({"BLOCK_M": 64, "BLOCK_N": 64}, num_warps=4, num_stages=1)]

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_M": 64, "BLOCK_N": 64}, num_warps=4, num_stages=2),
            triton.Config({"BLOCK_M": 64, "BLOCK_N": 64}, num_warps=4, num_stages=3),
            triton.Config({"BLOCK_M": 128, "BLOCK_N": 64}, num_warps=4, num_stages=2),
            triton.Config({"BLOCK_M": 64, "BLOCK_N": 128}, num_warps=4, num_stages=2),
        ],
        key=["CHUNK_SIZE", "BLOCK_D"],
        prune_configs_by={"early_config_prune": _prune_teacher_large_configs},
    )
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
        num_q_blocks = tl.cdiv(q_len, BLOCK_M)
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

    @triton.jit
    def _score_nodes_max_kl_kernel(
        q_ptr,
        k_ptr,
        b_ptr,
        masses_ptr,
        tlse_ptr,
        clse_ptr,
        scores_ptr,
        argmax_ptr,
        plse_ptr,
        kl_ptr,
        stride_qb,
        stride_qh,
        stride_qt,
        stride_qd,
        stride_kb,
        stride_kh,
        stride_kn,
        stride_kr,
        stride_kd,
        stride_bb,
        stride_bh,
        stride_bn,
        stride_br,
        stride_mb,
        stride_mh,
        stride_mq,
        stride_mn,
        stride_tlb,
        stride_tlh,
        stride_tlq,
        stride_clb,
        stride_clh,
        stride_clq,
        stride_sb,
        stride_sh,
        stride_sq,
        stride_sn,
        stride_ab,
        stride_ah,
        stride_aq,
        stride_an,
        stride_plb,
        stride_plh,
        stride_plq,
        stride_klb,
        stride_klh,
        stride_klq,
        heads,
        group_size,
        q_len,
        query_first,
        width,
        complete,
        num_refs,
        num_n_blocks,
        num_q_blocks,
        head_dim,
        scale,
        STORE_SCORES: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_R: tl.constexpr,
        NODES_PER_BLOCK: tl.constexpr,
        BLOCK_D: tl.constexpr,
        EVEN_D: tl.constexpr,
        EVEN_R: tl.constexpr,
    ):
        """Fused node scoring, max/argmax over R, causal masking, pred_lse, and KL sum."""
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
        b_base = b_ptr + pid_b64 * stride_bb + pid_kv64 * stride_bh
        m_base = masses_ptr + pid_b64 * stride_mb + pid_h64 * stride_mh
        tl_base = tlse_ptr + pid_b64 * stride_tlb + pid_h64 * stride_tlh
        cl_base = clse_ptr + pid_b64 * stride_clb + pid_h64 * stride_clh
        s_base = scores_ptr + pid_b64 * stride_sb + pid_h64 * stride_sh
        a_base = argmax_ptr + pid_b64 * stride_ab + pid_h64 * stride_ah
        pl_base = plse_ptr + pid_b64 * stride_plb + pid_h64 * stride_plh
        kl_base = kl_ptr + pid_b64 * stride_klb + pid_h64 * stride_klh

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_nr = tl.arange(0, BLOCK_N)
        offs_nl = offs_nr // BLOCK_R
        offs_rl = offs_nr % BLOCK_R
        offs_nb = tl.arange(0, NODES_PER_BLOCK)
        offs_d = tl.arange(0, BLOCK_D)
        mask_m = offs_m < q_len
        q_pos = query_first + offs_m
        vis_chunks = (q_pos - 1) // width

        q_ptrs = q_base + offs_m[:, None] * stride_qt + offs_d[None, :] * stride_qd
        if EVEN_D:
            q = tl.load(q_ptrs, mask=mask_m[:, None], other=0.0)
        else:
            q = tl.load(q_ptrs, mask=mask_m[:, None] & (offs_d < head_dim)[None, :], other=0.0)

        ln2 = 0.6931471805599453
        log2e = 1.4426950408889634
        t_lse = tl.load(tl_base + offs_m * stride_tlq, mask=mask_m, other=0.0)
        c_lse = tl.load(cl_base + offs_m * stride_clq, mask=mask_m, other=0.0)
        m_pred = c_lse * log2e
        l_pred = tl.full((BLOCK_M,), 1.0, dtype=tl.float32)
        kl_mid = tl.zeros((BLOCK_M,), dtype=tl.float32)

        q_min_pos = query_first + pid_m * BLOCK_M
        q_max_pos = tl.minimum(q_min_pos + BLOCK_M, query_first + q_len) - 1
        min_vis_q = (q_min_pos - 1) // width
        max_vis_q = (q_max_pos - 1) // width
        full_n_blocks = tl.minimum(min_vis_q // NODES_PER_BLOCK, num_n_blocks)
        max_n_blocks = tl.minimum((max_vis_q + NODES_PER_BLOCK - 1) // NODES_PER_BLOCK, num_n_blocks)

        # 1) Strictly visible prefix node blocks: no causal or node-bounds mask.
        for nb in range(0, full_n_blocks):
            n_start = nb * NODES_PER_BLOCK
            n_idx = n_start + offs_nl
            k_ptrs = k_base + n_idx[:, None] * stride_kn + offs_rl[:, None] * stride_kr + offs_d[None, :] * stride_kd
            b_ptrs = b_base + n_idx * stride_bn + offs_rl * stride_br
            if EVEN_R:
                if EVEN_D:
                    k = tl.load(k_ptrs)
                else:
                    k = tl.load(k_ptrs, mask=(offs_d < head_dim)[None, :], other=0.0)
                b = tl.load(b_ptrs)
                ref_logits = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * scale + b[None, :]
            else:
                mask_r = offs_rl < num_refs
                if EVEN_D:
                    k = tl.load(k_ptrs, mask=mask_r[:, None], other=0.0)
                else:
                    k = tl.load(k_ptrs, mask=mask_r[:, None] & (offs_d < head_dim)[None, :], other=0.0)
                b = tl.load(b_ptrs, mask=mask_r, other=-float("inf"))
                ref_logits = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * scale + b[None, :]
                ref_logits = tl.where(mask_r[None, :], ref_logits, -float("inf"))

            if BLOCK_R == 1:
                blk_max = ref_logits
                blk_idx = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.uint8)
            elif NODES_PER_BLOCK == 1:
                if STORE_SCORES:
                    bm_1d, bi_1d = tl.max(ref_logits, axis=1, return_indices=True, return_indices_tie_break_left=True)
                    blk_max = bm_1d[:, None]
                    blk_idx = bi_1d[:, None].to(tl.uint8)
                else:
                    blk_max = tl.max(ref_logits, axis=1)[:, None]
                    blk_idx = tl.zeros((BLOCK_M, 1), dtype=tl.uint8)
            else:
                r_3d = tl.reshape(ref_logits, (BLOCK_M, NODES_PER_BLOCK, BLOCK_R))
                if STORE_SCORES:
                    blk_max, bi = tl.max(r_3d, axis=2, return_indices=True, return_indices_tie_break_left=True)
                    blk_idx = bi.to(tl.uint8)
                else:
                    blk_max = tl.max(r_3d, axis=2)
                    blk_idx = tl.zeros((BLOCK_M, NODES_PER_BLOCK), dtype=tl.uint8)

            n_offs = n_start + offs_nb
            if STORE_SCORES:
                tl.store(s_base + offs_m[:, None] * stride_sq + n_offs[None, :] * stride_sn, blk_max, mask=mask_m[:, None])
                tl.store(a_base + offs_m[:, None] * stride_aq + n_offs[None, :] * stride_an, blk_idx, mask=mask_m[:, None])

            b_log2 = blk_max * log2e
            m_blk = tl.max(b_log2, axis=1)
            m_new = tl.maximum(m_pred, m_blk)
            m_safe = tl.where(m_new == -float("inf"), 0.0, m_new)
            w_prev = tl.where(m_pred == -float("inf"), 0.0, tl.exp2(m_pred - m_safe))
            l_pred = l_pred * w_prev + tl.sum(tl.exp2(b_log2 - m_safe[:, None]), axis=1)
            m_pred = m_new

            a_n = tl.load(m_base + offs_m[:, None] * stride_mq + n_offs[None, :] * stride_mn, mask=mask_m[:, None], other=-float("inf"))
            valid_t = a_n != -float("inf")
            p_n = tl.where(valid_t, tl.exp2((a_n - t_lse[:, None]) * log2e), 0.0)
            kl_mid += tl.sum(tl.where(valid_t, p_n * (a_n - blk_max), 0.0), axis=1)

        # 2) Diagonal node blocks overlapping vis_chunks or complete.
        for nb in range(full_n_blocks, max_n_blocks):
            n_start = nb * NODES_PER_BLOCK
            n_idx = n_start + offs_nl
            mask_nr = n_idx < complete
            if not EVEN_R:
                mask_nr = mask_nr & (offs_rl < num_refs)
            k_ptrs = k_base + n_idx[:, None] * stride_kn + offs_rl[:, None] * stride_kr + offs_d[None, :] * stride_kd
            b_ptrs = b_base + n_idx * stride_bn + offs_rl * stride_br
            if EVEN_D:
                k = tl.load(k_ptrs, mask=mask_nr[:, None], other=0.0)
            else:
                k = tl.load(k_ptrs, mask=mask_nr[:, None] & (offs_d < head_dim)[None, :], other=0.0)
            b = tl.load(b_ptrs, mask=mask_nr, other=-float("inf"))
            ref_logits = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * scale + b[None, :]
            ref_logits = tl.where(mask_nr[None, :], ref_logits, -float("inf"))

            if BLOCK_R == 1:
                blk_max = ref_logits
                blk_idx = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.uint8)
            elif NODES_PER_BLOCK == 1:
                if STORE_SCORES:
                    bm_1d, bi_1d = tl.max(ref_logits, axis=1, return_indices=True, return_indices_tie_break_left=True)
                    blk_max = bm_1d[:, None]
                    blk_idx = bi_1d[:, None].to(tl.uint8)
                else:
                    blk_max = tl.max(ref_logits, axis=1)[:, None]
                    blk_idx = tl.zeros((BLOCK_M, 1), dtype=tl.uint8)
            else:
                r_3d = tl.reshape(ref_logits, (BLOCK_M, NODES_PER_BLOCK, BLOCK_R))
                if STORE_SCORES:
                    blk_max, bi = tl.max(r_3d, axis=2, return_indices=True, return_indices_tie_break_left=True)
                    blk_idx = bi.to(tl.uint8)
                else:
                    blk_max = tl.max(r_3d, axis=2)
                    blk_idx = tl.zeros((BLOCK_M, NODES_PER_BLOCK), dtype=tl.uint8)

            n_offs = n_start + offs_nb
            mask_n = n_offs < complete
            vis = mask_n[None, :] & (n_offs[None, :] < vis_chunks[:, None])
            blk_max = tl.where(vis, blk_max, -float("inf"))
            if STORE_SCORES:
                store_mask = mask_m[:, None] & mask_n[None, :]
                tl.store(s_base + offs_m[:, None] * stride_sq + n_offs[None, :] * stride_sn, blk_max, mask=store_mask)
                tl.store(a_base + offs_m[:, None] * stride_aq + n_offs[None, :] * stride_an, blk_idx, mask=store_mask)

            b_log2 = blk_max * log2e
            m_blk = tl.max(b_log2, axis=1)
            m_new = tl.maximum(m_pred, m_blk)
            m_safe = tl.where(m_new == -float("inf"), 0.0, m_new)
            w_prev = tl.where(m_pred == -float("inf"), 0.0, tl.exp2(m_pred - m_safe))
            l_pred = l_pred * w_prev + tl.sum(tl.exp2(b_log2 - m_safe[:, None]), axis=1)
            m_pred = m_new

            a_n = tl.load(m_base + offs_m[:, None] * stride_mq + n_offs[None, :] * stride_mn, mask=mask_m[:, None] & mask_n[None, :], other=-float("inf"))
            valid_t = vis & (a_n != -float("inf"))
            p_n = tl.where(valid_t, tl.exp2((a_n - t_lse[:, None]) * log2e), 0.0)
            kl_mid += tl.sum(tl.where(valid_t, p_n * (a_n - blk_max), 0.0), axis=1)

        # 3) Strictly future node blocks: fill scores with -inf if storing.
        if STORE_SCORES:
            neg_inf = tl.full((BLOCK_M, NODES_PER_BLOCK), -float("inf"), dtype=tl.float32)
            zero_idx = tl.zeros((BLOCK_M, NODES_PER_BLOCK), dtype=tl.uint8)
            for nb in range(max_n_blocks, num_n_blocks):
                n_offs = nb * NODES_PER_BLOCK + offs_nb
                store_mask = mask_m[:, None] & (n_offs[None, :] < complete)
                tl.store(s_base + offs_m[:, None] * stride_sq + n_offs[None, :] * stride_sn, neg_inf, mask=store_mask)
                tl.store(a_base + offs_m[:, None] * stride_aq + n_offs[None, :] * stride_an, zero_idx, mask=store_mask)

        m_pred_inf = m_pred == -float("inf")
        p_lse = tl.where(m_pred_inf, -float("inf"), (m_pred + tl.log2(tl.where(m_pred_inf, 1.0, l_pred))) * ln2)
        tl.store(pl_base + offs_m * stride_plq, p_lse, mask=mask_m)
        tl.store(kl_base + offs_m * stride_klq, kl_mid + (p_lse - t_lse), mask=mask_m)

    @triton.jit
    def _accumulate_node_grads_kernel(
        q_ptr,
        scores_ptr,
        argmax_ptr,
        masses_ptr,
        tlse_ptr,
        plse_ptr,
        lengths_ptr,
        gk_ptr,
        gb_ptr,
        stride_qb,
        stride_qh,
        stride_qt,
        stride_qd,
        stride_sb,
        stride_sh,
        stride_sq,
        stride_sn,
        stride_ab,
        stride_ah,
        stride_aq,
        stride_an,
        stride_mb,
        stride_mh,
        stride_mq,
        stride_mn,
        stride_tlb,
        stride_tlh,
        stride_tlq,
        stride_plb,
        stride_plh,
        stride_plq,
        stride_gkb,
        stride_gkh,
        stride_gkn,
        stride_gkr,
        stride_gkd,
        stride_gbb,
        stride_gbh,
        stride_gbn,
        stride_gbr,
        kv_heads,
        group_size,
        q_len,
        query_first,
        width,
        complete,
        num_refs,
        head_dim,
        level_scale,
        k_scale,
        HAS_LENGTHS: tl.constexpr,
        SINGLE_REF: tl.constexpr,
        EVEN_R: tl.constexpr,
        EVEN_D: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_NR: tl.constexpr,
        BLOCK_R: tl.constexpr,
        NODES_PER_BLOCK: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Accumulate FP32 grad_k and grad_b in place across packed (node, ref) tiles."""
        pid_n = tl.program_id(0)
        pid_bkv = tl.program_id(1)
        pid_b = pid_bkv // kv_heads
        pid_kv = pid_bkv - pid_b * kv_heads

        n_start = pid_n * NODES_PER_BLOCK
        if HAS_LENGTHS:
            row_len = tl.load(lengths_ptr + pid_b).to(tl.int32)
        else:
            row_len = query_first + q_len

        first_vis_pos = 1 + (n_start + 1) * width
        q_start = tl.maximum(0, first_vis_pos - query_first)
        q_stop = tl.minimum(q_len, tl.maximum(0, row_len - query_first))

        if q_start < q_stop:
            offs_d = tl.arange(0, BLOCK_D)
            offs_r = tl.arange(0, BLOCK_R).to(tl.uint8)
            offs_nb = tl.arange(0, NODES_PER_BLOCK)
            n_offs = n_start + offs_nb
            mask_n = n_offs < complete
            acc_k = tl.zeros((BLOCK_NR, BLOCK_D), dtype=tl.float32)
            acc_b = tl.zeros((BLOCK_NR,), dtype=tl.float32)
            log2e = 1.4426950408889634
            pid_b64 = pid_b.to(tl.int64)
            pid_kv64 = pid_kv.to(tl.int64)

            for g in range(0, group_size):
                h64 = (pid_kv * group_size + g).to(tl.int64)
                q_base = q_ptr + pid_b64 * stride_qb + h64 * stride_qh
                s_base = scores_ptr + pid_b64 * stride_sb + h64 * stride_sh
                a_base = argmax_ptr + pid_b64 * stride_ab + h64 * stride_ah
                m_base = masses_ptr + pid_b64 * stride_mb + h64 * stride_mh
                tl_base = tlse_ptr + pid_b64 * stride_tlb + h64 * stride_tlh
                pl_base = plse_ptr + pid_b64 * stride_plb + h64 * stride_plh

                for q0 in range(q_start, q_stop, BLOCK_M):
                    offs_m = q0 + tl.arange(0, BLOCK_M)
                    mask_m = offs_m < q_stop
                    q_ptrs = q_base + offs_m[:, None] * stride_qt + offs_d[None, :] * stride_qd
                    if EVEN_D:
                        q_blk = tl.load(q_ptrs, mask=mask_m[:, None], other=0.0)
                    else:
                        q_blk = tl.load(q_ptrs, mask=mask_m[:, None] & (offs_d < head_dim)[None, :], other=0.0)

                    vis_chunks = (query_first + offs_m - 1) // width
                    t_lse = tl.load(tl_base + offs_m * stride_tlq, mask=mask_m, other=0.0)
                    p_lse = tl.load(pl_base + offs_m * stride_plq, mask=mask_m, other=0.0)

                    if NODES_PER_BLOCK == 1:
                        valid_m = mask_m & (n_start < vis_chunks)
                        s_val = tl.load(s_base + offs_m * stride_sq + n_start * stride_sn, mask=valid_m, other=-float("inf"))
                        m_val = tl.load(m_base + offs_m * stride_mq + n_start * stride_mn, mask=valid_m, other=-float("inf"))
                        idx = tl.load(a_base + offs_m * stride_aq + n_start * stride_an, mask=valid_m, other=255)
                        d_val = tl.where(valid_m, tl.exp2((s_val - p_lse) * log2e) - tl.exp2((m_val - t_lse) * log2e), 0.0)
                        d_nr = tl.where(offs_r[:, None] == idx[None, :], d_val[None, :], 0.0)
                    elif SINGLE_REF:
                        valid_mn = mask_m[:, None] & mask_n[None, :] & (n_offs[None, :] < vis_chunks[:, None])
                        s_val = tl.load(s_base + offs_m[:, None] * stride_sq + n_offs[None, :] * stride_sn, mask=valid_mn, other=-float("inf"))
                        m_val = tl.load(m_base + offs_m[:, None] * stride_mq + n_offs[None, :] * stride_mn, mask=valid_mn, other=-float("inf"))
                        d_mn = tl.where(valid_mn, tl.exp2((s_val - p_lse[:, None]) * log2e) - tl.exp2((m_val - t_lse[:, None]) * log2e), 0.0)
                        d_nr = tl.trans(d_mn)
                    else:
                        valid_mn = mask_m[:, None] & mask_n[None, :] & (n_offs[None, :] < vis_chunks[:, None])
                        s_val = tl.load(s_base + offs_m[:, None] * stride_sq + n_offs[None, :] * stride_sn, mask=valid_mn, other=-float("inf"))
                        m_val = tl.load(m_base + offs_m[:, None] * stride_mq + n_offs[None, :] * stride_mn, mask=valid_mn, other=-float("inf"))
                        idx_mn = tl.load(a_base + offs_m[:, None] * stride_aq + n_offs[None, :] * stride_an, mask=valid_mn, other=255)
                        d_mn = tl.where(valid_mn, tl.exp2((s_val - p_lse[:, None]) * log2e) - tl.exp2((m_val - t_lse[:, None]) * log2e), 0.0)
                        d_nm = tl.trans(d_mn)
                        idx_nm = tl.trans(idx_mn)
                        d_3d = tl.where(idx_nm[:, None, :] == offs_r[None, :, None], d_nm[:, None, :], 0.0)
                        d_nr = tl.reshape(d_3d, (BLOCK_NR, BLOCK_M))

                    acc_b += tl.sum(d_nr, axis=1)
                    acc_k = tl.dot(d_nr.to(q_blk.dtype), q_blk, acc=acc_k, out_dtype=tl.float32)

            offs_nr = tl.arange(0, BLOCK_NR)
            offs_nl = offs_nr // BLOCK_R
            offs_rl = offs_nr % BLOCK_R
            n_idx = n_start + offs_nl
            mask_nr = n_idx < complete
            if not EVEN_R:
                mask_nr = mask_nr & (offs_rl < num_refs)

            gb_base = gb_ptr + pid_b64 * stride_gbb + pid_kv64 * stride_gbh
            gb_ptrs = gb_base + n_idx * stride_gbn + offs_rl * stride_gbr
            tl.store(gb_ptrs, tl.load(gb_ptrs, mask=mask_nr, other=0.0) + acc_b * level_scale, mask=mask_nr)

            gk_base = gk_ptr + pid_b64 * stride_gkb + pid_kv64 * stride_gkh
            gk_ptrs = gk_base + n_idx[:, None] * stride_gkn + offs_rl[:, None] * stride_gkr + offs_d[None, :] * stride_gkd
            if EVEN_D:
                tl.store(gk_ptrs, tl.load(gk_ptrs, mask=mask_nr[:, None], other=0.0) + acc_k * k_scale, mask=mask_nr[:, None])
            else:
                mask_nrd = mask_nr[:, None] & (offs_d < head_dim)[None, :]
                tl.store(gk_ptrs, tl.load(gk_ptrs, mask=mask_nrd, other=0.0) + acc_k * k_scale, mask=mask_nrd)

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
            large_grid = lambda meta: (batch_size * heads, triton.cdiv(q_len, meta["BLOCK_M"]))
            _teacher_leaf_lse_large_chunk_kernel[large_grid](
                queries, keys, sink, masses, teacher_lse,
                queries.stride(0), queries.stride(1), queries.stride(2), queries.stride(3),
                keys.stride(0), keys.stride(1), keys.stride(2), keys.stride(3),
                sink.stride(0), sink.stride(1), sink.stride(2),
                masses.stride(0), masses.stride(1), masses.stride(2), masses.stride(3),
                teacher_lse.stride(0), teacher_lse.stride(1), teacher_lse.stride(2),
                heads, group_size, q_len, query_first, end, n_chunks,
                head_dim, scale_f, scale_log2,
                CHUNK_SIZE=chunk_size,
                BLOCK_D=block_d,
                EVEN_D=even_d,
            )
    return sink, masses, teacher_lse

def triton_score_nodes_max_kl(
    queries: Tensor,
    level_keys: Tensor,
    level_biases: Tensor,
    masses: Tensor,
    teacher_lse: Tensor,
    const_lse: Tensor,
    query_first: int,
    width: int,
    complete: int,
    group_size: int,
    scale: float,
    *,
    store_scores: bool,
) -> tuple[Tensor | None, Tensor | None, Tensor, Tensor]:
    """Compute (scores, argmax, pred_lse, kl_per_q) across all complete nodes in one launch."""
    if not TRITON_AVAILABLE:
        raise RuntimeError("triton is not available")
    batch_size, heads, q_len, head_dim = queries.shape
    num_refs = level_keys.shape[3]
    if complete < 1 or q_len < 1 or complete > level_keys.shape[2]:
        raise ValueError("require q_len >= 1 and 1 <= complete <= level_keys.shape[2]")
    if queries.stride(-1) != 1:
        queries = queries.contiguous()
    if level_keys.stride(-1) != 1:
        level_keys = level_keys.contiguous()
    if level_biases.stride(-1) != 1:
        level_biases = level_biases.contiguous()

    pred_lse = torch.empty((batch_size, heads, q_len, 1), device=queries.device, dtype=torch.float32)
    kl_per_q = torch.empty((batch_size, heads, q_len), device=queries.device, dtype=torch.float32)
    if store_scores:
        scores = torch.empty((batch_size, heads, q_len, complete), device=queries.device, dtype=torch.float32)
        argmax = torch.empty((batch_size, heads, q_len, complete), device=queries.device, dtype=torch.uint8)
        scores_arg, argmax_arg = scores, argmax
    else:
        scores = argmax = None
        scores_arg = torch.empty((1, 1, 1, 1), device=queries.device, dtype=torch.float32)
        argmax_arg = torch.empty((1, 1, 1, 1), device=queries.device, dtype=torch.uint8)

    block_r = 1 if num_refs == 1 else (1 << (num_refs - 1).bit_length())
    nodes_per_block = _BLOCK_N // block_r
    block_d = _next_block_d(head_dim)
    num_n_blocks = (complete + nodes_per_block - 1) // nodes_per_block
    num_q_blocks = (q_len + _BLOCK_M - 1) // _BLOCK_M
    num_stages = 2 if block_d <= 128 else 1
    grid = (batch_size * heads, num_q_blocks)

    with torch.cuda.device(queries.device):
        _score_nodes_max_kl_kernel[grid](
            queries, level_keys, level_biases, masses, teacher_lse, const_lse,
            scores_arg, argmax_arg, pred_lse, kl_per_q,
            queries.stride(0), queries.stride(1), queries.stride(2), queries.stride(3),
            level_keys.stride(0), level_keys.stride(1), level_keys.stride(2), level_keys.stride(3), level_keys.stride(4),
            level_biases.stride(0), level_biases.stride(1), level_biases.stride(2), level_biases.stride(3),
            masses.stride(0), masses.stride(1), masses.stride(2), masses.stride(3),
            teacher_lse.stride(0), teacher_lse.stride(1), teacher_lse.stride(2),
            const_lse.stride(0), const_lse.stride(1), const_lse.stride(2),
            scores_arg.stride(0), scores_arg.stride(1), scores_arg.stride(2), scores_arg.stride(3),
            argmax_arg.stride(0), argmax_arg.stride(1), argmax_arg.stride(2), argmax_arg.stride(3),
            pred_lse.stride(0), pred_lse.stride(1), pred_lse.stride(2),
            kl_per_q.stride(0), kl_per_q.stride(1), kl_per_q.stride(2),
            heads, group_size, q_len, query_first, width, complete, num_refs, num_n_blocks, num_q_blocks,
            head_dim, float(scale),
            STORE_SCORES=store_scores,
            BLOCK_M=_BLOCK_M,
            BLOCK_N=_BLOCK_N,
            BLOCK_R=block_r,
            NODES_PER_BLOCK=nodes_per_block,
            BLOCK_D=block_d,
            EVEN_D=(head_dim == block_d),
            EVEN_R=(num_refs == block_r),
            num_warps=4,
            num_stages=num_stages,
        )
    return scores, argmax, pred_lse, kl_per_q

def triton_accumulate_node_grads(
    queries: Tensor,
    scores: Tensor,
    argmax: Tensor,
    masses: Tensor,
    teacher_lse: Tensor,
    pred_lse: Tensor,
    row_lengths: Tensor | None,
    grad_k: Tensor,
    grad_b: Tensor,
    query_first: int,
    width: int,
    complete: int,
    group_size: int,
    scale: float,
    level_scale: float,
) -> None:
    """Accumulate FP32 grad_k [B, Hkv, N, R, D] and grad_b [B, Hkv, N, R] in place."""
    if not TRITON_AVAILABLE:
        raise RuntimeError("triton is not available")
    batch_size, _, q_len, head_dim = queries.shape
    kv_heads = grad_k.shape[1]
    num_refs = grad_k.shape[3]
    if complete < 1 or q_len < 1 or complete > grad_k.shape[2]:
        raise ValueError("require q_len >= 1 and 1 <= complete <= grad_k.shape[2]")
    if queries.stride(-1) != 1:
        queries = queries.contiguous()

    block_d = _next_block_d(head_dim)
    block_r = 1 if num_refs == 1 else (1 << (num_refs - 1).bit_length())
    total_bkv = batch_size * kv_heads
    if block_r == 64:
        block_nr = 64
    elif total_bkv * ((complete + (64 // block_r) - 1) // (64 // block_r)) >= 116:
        block_nr = 64
    elif total_bkv * ((complete + (32 // block_r) - 1) // (32 // block_r)) >= 58:
        block_nr = 32
    else:
        block_nr = max(16, block_r)
    if block_d > 128 and block_r <= 32:
        block_nr = min(block_nr, 32)
    nodes_per_block = block_nr // block_r
    if block_d > 128:
        num_warps = 8 if block_nr >= 32 else 4
        num_stages = 1
    else:
        num_warps = 8 if block_nr == 64 else 4
        num_stages = 2
    num_n_blocks = (complete + nodes_per_block - 1) // nodes_per_block
    grid = (num_n_blocks, total_bkv)
    has_lengths = row_lengths is not None
    lengths_arg = (
        row_lengths.contiguous()
        if row_lengths is not None
        else torch.empty((1,), device=queries.device, dtype=torch.int64)
    )

    with torch.cuda.device(queries.device):
        _accumulate_node_grads_kernel[grid](
            queries, scores, argmax, masses, teacher_lse, pred_lse, lengths_arg, grad_k, grad_b,
            queries.stride(0), queries.stride(1), queries.stride(2), queries.stride(3),
            scores.stride(0), scores.stride(1), scores.stride(2), scores.stride(3),
            argmax.stride(0), argmax.stride(1), argmax.stride(2), argmax.stride(3),
            masses.stride(0), masses.stride(1), masses.stride(2), masses.stride(3),
            teacher_lse.stride(0), teacher_lse.stride(1), teacher_lse.stride(2),
            pred_lse.stride(0), pred_lse.stride(1), pred_lse.stride(2),
            grad_k.stride(0), grad_k.stride(1), grad_k.stride(2), grad_k.stride(3), grad_k.stride(4),
            grad_b.stride(0), grad_b.stride(1), grad_b.stride(2), grad_b.stride(3),
            kv_heads, group_size, q_len, query_first, width, complete, num_refs, head_dim,
            float(level_scale), float(level_scale * scale),
            HAS_LENGTHS=has_lengths,
            SINGLE_REF=(num_refs == 1),
            EVEN_R=(num_refs == block_r),
            EVEN_D=(head_dim == block_d),
            BLOCK_M=_BLOCK_M,
            BLOCK_NR=block_nr,
            BLOCK_R=block_r,
            NODES_PER_BLOCK=nodes_per_block,
            BLOCK_D=block_d,
            num_warps=num_warps,
            num_stages=num_stages,
        )
