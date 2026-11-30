"""Paged GQA Attention backends: PyTorch reference and fixed-block deterministic Triton kernel."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import torch
import triton
import triton.language as tl

if TYPE_CHECKING:
    from rollinfer.runner.forward_batch import LayerKVView

AttentionBackend = Literal["torch", "triton"]


def _select_fixed_block_n(page_size: int, fixed_block_n: int | None = None) -> int:
    """Validate or pick a power-of-2 BLOCK_N <= page_size dividing page_size.

    Requiring BLOCK_N | page_size guarantees:
    1. Every token in [k_base, k_base + BLOCK_N) belongs to the exact same physical page.
    2. SWA k_block_start // page_size == k_start // page_size, so evicted (-1) pages
       strictly before k_start // page_size are never touched.
    """
    if fixed_block_n is not None:
        if (
            fixed_block_n < 1
            or (fixed_block_n & (fixed_block_n - 1)) != 0
            or fixed_block_n > page_size
            or page_size % fixed_block_n != 0
        ):
            raise ValueError(
                f"fixed_block_n={fixed_block_n} must be a power of 2 <= page_size={page_size} "
                f"and divide page_size"
            )
        return fixed_block_n
    for cand in (64, 32, 16, 8, 4, 2, 1):
        if cand <= page_size and page_size % cand == 0:
            return cand
    return 1


def _validate_readable_pages(
    positions: torch.Tensor,
    kv_view: LayerKVView,
    query_start_loc: torch.Tensor,
    sliding_window: int | None,
) -> None:
    """Raise RuntimeError loudly if any readable page in [k_start, k_end) is evicted (-1)."""
    q_starts = query_start_loc.tolist()
    seq_lens = kv_view.seq_lens.tolist()
    page_size = kv_view.page_size
    device = positions.device

    for b, kv_len in enumerate(seq_lens):
        q_start = q_starts[b]
        q_end = q_starts[b + 1]
        if q_start == q_end:
            continue
        q_pos = positions[q_start:q_end]
        min_q = int(q_pos.min().item())
        max_q = int(q_pos.max().item())
        k_start = max(0, min_q - sliding_window + 1) if sliding_window is not None else 0
        k_end = min(max_q + 1, kv_len)
        if k_end <= k_start:
            continue
        first_page = k_start // page_size
        last_page = (k_end - 1) // page_size
        page_indices = torch.arange(first_page, last_page + 1, dtype=torch.int64, device=device)
        phys_pages = kv_view.page_table[b, page_indices]
        if bool((phys_pages < 0).any().item()):
            raise RuntimeError(
                f"Invalid evicted KV page (-1) encountered in readable range "
                f"[{k_start}, {k_end}) for sequence index {b} "
                f"(sliding_window={sliding_window})"
            )


def paged_attention_torch(
    q: torch.Tensor,  # [T, num_heads, head_dim]
    positions: torch.Tensor,  # [T] int64 logical positions of queries
    kv_view: LayerKVView,
    query_start_loc: torch.Tensor,  # [B + 1] int32
    scale: float,
    sliding_window: int | None = None,
) -> torch.Tensor:
    """Deterministic PyTorch reference paged GQA attention (FP32 score/softmax accum).

    For SWA layers, only physical pages covering [k_start, k_end) where
    k_start = max(0, min(q_pos) - sliding_window + 1) and k_end = min(max(q_pos) + 1, kv_len)
    are indexed. Any -1 page ID encountered inside the readable range raises RuntimeError.
    """
    num_tokens, num_heads, head_dim = q.shape
    num_kv_heads = kv_view.k_cache.shape[2]
    if num_heads % num_kv_heads != 0:
        raise ValueError(
            f"num_heads={num_heads} must be divisible by num_kv_heads={num_kv_heads}"
        )
    kv_group_size = num_heads // num_kv_heads
    page_size = kv_view.page_size
    device = q.device

    out = torch.empty((num_tokens, num_heads, head_dim), dtype=q.dtype, device=device)
    q_starts = query_start_loc.tolist()
    seq_lens = kv_view.seq_lens.tolist()

    for b, kv_len in enumerate(seq_lens):
        q_start = q_starts[b]
        q_end = q_starts[b + 1]
        if q_start == q_end:
            continue

        q_b = q[q_start:q_end]  # [q_len, num_heads, head_dim]
        q_pos = positions[q_start:q_end]  # [q_len]

        min_q_pos = int(q_pos.min().item())
        max_q_pos = int(q_pos.max().item())
        k_start = (
            max(0, min_q_pos - sliding_window + 1)
            if sliding_window is not None
            else 0
        )
        k_end = min(max_q_pos + 1, kv_len)

        k_pos = torch.arange(k_start, k_end, dtype=torch.int64, device=device)
        logical_pages = torch.div(k_pos, page_size, rounding_mode="floor")
        offsets = k_pos % page_size
        phys_pages = kv_view.page_table[b, logical_pages].long()

        # Guard explicitly against evicted (-1) pages inside the readable KV range.
        if bool((phys_pages < 0).any().item()):
            raise RuntimeError(
                f"Invalid evicted KV page (-1) encountered in readable range "
                f"[{k_start}, {k_end}) for sequence index {b} "
                f"(sliding_window={sliding_window})"
            )

        k_b = kv_view.k_cache[phys_pages, offsets]  # [k_span, num_kv_heads, head_dim]
        v_b = kv_view.v_cache[phys_pages, offsets]  # [k_span, num_kv_heads, head_dim]

        if kv_group_size > 1:
            k_b = k_b.repeat_interleave(kv_group_size, dim=1)
            v_b = v_b.repeat_interleave(kv_group_size, dim=1)

        # Compute attention logits and softmax in FP32 for deterministic stability.
        scores = torch.einsum("qhd,khd->hqk", q_b.float(), k_b.float()) * scale

        dist = q_pos[:, None] - k_pos[None, :]  # [q_len, k_span]
        mask = dist >= 0
        if sliding_window is not None:
            mask = mask & (dist < sliding_window)

        scores = scores.masked_fill(~mask.unsqueeze(0), float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        out_b = torch.einsum("hqk,khd->qhd", probs, v_b.float())
        out[q_start:q_end] = out_b.to(q.dtype)

    return out


@triton.jit
def _write_kv_paged_kernel(
    k_ptr,
    v_ptr,
    k_cache_ptr,
    v_cache_ptr,
    slot_mapping_ptr,
    stride_kt,
    stride_kh,
    stride_kd,
    stride_vt,
    stride_vh,
    stride_vd,
    stride_kcs,
    stride_kch,
    stride_kcd,
    stride_vcs,
    stride_vch,
    stride_vcd,
    head_dim: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    tok_idx = tl.program_id(0)
    kv_head_idx = tl.program_id(1)
    slot = tl.load(slot_mapping_ptr + tok_idx).to(tl.int64)
    d_offs = tl.arange(0, BLOCK_D)
    d_mask = d_offs < head_dim

    k_val = tl.load(
        k_ptr + tok_idx * stride_kt + kv_head_idx * stride_kh + d_offs * stride_kd,
        mask=d_mask,
        other=0.0,
    ).to(k_cache_ptr.dtype.element_ty)
    v_val = tl.load(
        v_ptr + tok_idx * stride_vt + kv_head_idx * stride_vh + d_offs * stride_vd,
        mask=d_mask,
        other=0.0,
    ).to(v_cache_ptr.dtype.element_ty)

    tl.store(
        k_cache_ptr + slot * stride_kcs + kv_head_idx * stride_kch + d_offs * stride_kcd,
        k_val,
        mask=d_mask,
    )
    tl.store(
        v_cache_ptr + slot * stride_vcs + kv_head_idx * stride_vch + d_offs * stride_vcd,
        v_val,
        mask=d_mask,
    )


def write_kv_paged(
    k_cache: torch.Tensor,  # [num_pages, page_size, num_kv_heads, head_dim]
    v_cache: torch.Tensor,  # [num_pages, page_size, num_kv_heads, head_dim]
    slot_mapping: torch.Tensor,  # [T] int32 or int64
    k: torch.Tensor,  # [T, num_kv_heads, head_dim]
    v: torch.Tensor,  # [T, num_kv_heads, head_dim]
) -> None:
    """Write K and V into paged KV caches in a single fused Triton kernel on CUDA."""
    num_tokens, num_kv_heads, head_dim = k.shape
    if num_tokens == 0:
        return
    if not k_cache.is_cuda:
        slots = slot_mapping.long()
        k_flat = k_cache.view(-1, num_kv_heads, head_dim)
        v_flat = v_cache.view(-1, num_kv_heads, head_dim)
        k_flat.index_copy_(0, slots, k.to(k_flat.dtype))
        v_flat.index_copy_(0, slots, v.to(v_flat.dtype))
        return

    k_flat = k_cache.view(-1, num_kv_heads, head_dim)
    v_flat = v_cache.view(-1, num_kv_heads, head_dim)
    block_d = max(16, triton.next_power_of_2(head_dim))
    _write_kv_paged_kernel[(num_tokens, num_kv_heads)](
        k,
        v,
        k_flat,
        v_flat,
        slot_mapping,
        k.stride(0),
        k.stride(1),
        k.stride(2),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        k_flat.stride(0),
        k_flat.stride(1),
        k_flat.stride(2),
        v_flat.stride(0),
        v_flat.stride(1),
        v_flat.stride(2),
        head_dim=head_dim,
        BLOCK_D=block_d,
        num_warps=4,
    )


@triton.jit(do_not_specialize=["stride_pt_b"])
def _paged_attention_gqa_decode_mma_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    page_table_ptr,
    seq_lens_ptr,
    positions_ptr,
    token_to_seq_ptr,
    out_ptr,
    stride_qt,
    stride_qh,
    stride_qd,
    stride_kp,
    stride_ks,
    stride_kh,
    stride_kd,
    stride_vp,
    stride_vs,
    stride_vh,
    stride_vd,
    stride_pt_b,
    stride_pt_p,
    stride_ot,
    stride_oh,
    stride_od,
    scale,
    kv_group_size: tl.constexpr,
    page_size: tl.constexpr,
    head_dim: tl.constexpr,
    sliding_window: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    USE_LOW_PREC_MMA: tl.constexpr,
):
    """GQA-head-packed Decode kernel loading K/V once per KV head with deterministic MMA.

    Uses native BF16/FP16 Tensor Core MMA (with FP32 accumulation) for low-precision inputs
    and IEEE FP32 tl.dot for FP32 inputs. Bitwise identical (torch.equal) to
    _paged_attention_qtiled_prefill_mma_kernel for identical (Q, K, V, positions, dtype, BLOCK_N).
    """
    tok_idx = tl.program_id(0)
    kv_head_idx = tl.program_id(1)
    g_blk = tl.program_id(2)

    seq_idx = tl.load(token_to_seq_ptr + tok_idx)
    q_pos = tl.load(positions_ptr + tok_idx).to(tl.int32)
    kv_len = tl.load(seq_lens_ptr + seq_idx)
    k_end = tl.minimum(q_pos + 1, kv_len)

    if sliding_window > 0:
        k_start = tl.maximum(0, q_pos - sliding_window + 1)
        k_block_start = (k_start // BLOCK_N) * BLOCK_N
    else:
        k_start = 0
        k_block_start = 0

    g_local = g_blk * BLOCK_M + tl.arange(0, BLOCK_M)
    g_mask = g_local < kv_group_size
    head_offs = kv_head_idx * kv_group_size + g_local
    d_offs = tl.arange(0, BLOCK_D)
    d_mask = d_offs < head_dim

    q_raw = tl.load(
        q_ptr
        + tok_idx * stride_qt
        + head_offs[:, None] * stride_qh
        + d_offs[None, :] * stride_qd,
        mask=g_mask[:, None] & d_mask[None, :],
        other=0.0,
    )
    q_tile = q_raw if USE_LOW_PREC_MMA else q_raw.to(tl.float32)

    m_i = tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)
    n_offs = tl.arange(0, BLOCK_N)

    for k_base in range(k_block_start, k_end, BLOCK_N):
        logical_page = k_base // page_size
        page_off_base = k_base % page_size
        phys_page = tl.load(
            page_table_ptr + seq_idx * stride_pt_b + logical_page * stride_pt_p
        )
        k_positions = k_base + n_offs
        valid_k = (k_positions >= k_start) & (k_positions < k_end)
        slot_offs = page_off_base + n_offs
        kv_mask = valid_k[:, None] & d_mask[None, :]

        k_raw = tl.load(
            k_cache_ptr
            + phys_page * stride_kp
            + slot_offs[:, None] * stride_ks
            + kv_head_idx * stride_kh
            + d_offs[None, :] * stride_kd,
            mask=kv_mask,
            other=0.0,
        )
        if USE_LOW_PREC_MMA:
            scores = (
                tl.dot(q_tile, tl.trans(k_raw.to(q_tile.dtype)), out_dtype=tl.float32)
                * scale
            )
        else:
            scores = (
                tl.dot(q_tile, tl.trans(k_raw.to(tl.float32)), input_precision="ieee")
                * scale
            )
        valid_mn = g_mask[:, None] & valid_k[None, :]
        scores = tl.where(valid_mn, scores, -float("inf"))

        m_block = tl.max(scores, axis=1)
        m_new = tl.maximum(m_i, m_block)
        has_valid = tl.max(valid_mn.to(tl.int32), axis=1) > 0
        m_new = tl.where(has_valid, m_new, m_i)
        alpha = tl.where(has_valid & (m_i > -float("inf")), tl.exp(m_i - m_new), 1.0)
        p = tl.where(valid_mn, tl.exp(scores - m_new[:, None]), 0.0)

        v_raw = tl.load(
            v_cache_ptr
            + phys_page * stride_vp
            + slot_offs[:, None] * stride_vs
            + kv_head_idx * stride_vh
            + d_offs[None, :] * stride_vd,
            mask=kv_mask,
            other=0.0,
        )
        if USE_LOW_PREC_MMA:
            acc = acc * alpha[:, None] + tl.dot(
                p.to(q_tile.dtype), v_raw.to(q_tile.dtype), out_dtype=tl.float32
            )
        else:
            acc = acc * alpha[:, None] + tl.dot(
                p, v_raw.to(tl.float32), input_precision="ieee"
            )
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_new

    out_tile = (acc / l_i[:, None]).to(out_ptr.dtype.element_ty)
    tl.store(
        out_ptr
        + tok_idx * stride_ot
        + head_offs[:, None] * stride_oh
        + d_offs[None, :] * stride_od,
        out_tile,
        mask=g_mask[:, None] & d_mask[None, :],
    )


@triton.jit(do_not_specialize=["stride_pt_b"])
def _paged_attention_qtiled_prefill_mma_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    page_table_ptr,
    seq_lens_ptr,
    positions_ptr,
    query_start_loc_ptr,
    out_ptr,
    stride_qt,
    stride_qh,
    stride_qd,
    stride_kp,
    stride_ks,
    stride_kh,
    stride_kd,
    stride_vp,
    stride_vs,
    stride_vh,
    stride_vd,
    stride_pt_b,
    stride_pt_p,
    stride_ot,
    stride_oh,
    stride_od,
    scale,
    kv_group_size: tl.constexpr,
    page_size: tl.constexpr,
    head_dim: tl.constexpr,
    sliding_window: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    USE_LOW_PREC_MMA: tl.constexpr,
):
    """Q-tiled Prefill kernel sharing K/V loads across BLOCK_M queries with deterministic MMA.

    Guarantees bitwise equality (torch.equal) with _paged_attention_gqa_decode_mma_kernel across
    Full Prefill, Chunked Prefill, and Step-by-Step Decode for any model with page_size >= 16.
    """
    seq_idx = tl.program_id(0)
    q_blk = tl.program_id(1)
    head_idx = tl.program_id(2)
    kv_head_idx = head_idx // kv_group_size

    q_start = tl.load(query_start_loc_ptr + seq_idx)
    q_end = tl.load(query_start_loc_ptr + seq_idx + 1)
    q_len = q_end - q_start
    if q_blk * BLOCK_M >= q_len:
        return

    kv_len = tl.load(seq_lens_ptr + seq_idx)
    m_local = q_blk * BLOCK_M + tl.arange(0, BLOCK_M)
    m_valid = m_local < q_len
    tok_offs = q_start + m_local
    q_pos = tl.load(positions_ptr + tok_offs, mask=m_valid, other=0).to(tl.int32)

    k_end_m = tl.minimum(q_pos + 1, kv_len)
    if sliding_window > 0:
        k_start_m = tl.maximum(0, q_pos - sliding_window + 1)
    else:
        k_start_m = tl.zeros((BLOCK_M,), dtype=tl.int32)

    tile_k_end = tl.max(tl.where(m_valid, k_end_m, 0), axis=0)
    tile_k_start_min = tl.min(tl.where(m_valid, k_start_m, tile_k_end), axis=0)
    tile_k_block_start = (tile_k_start_min // BLOCK_N) * BLOCK_N

    d_offs = tl.arange(0, BLOCK_D)
    d_mask = d_offs < head_dim
    q_raw = tl.load(
        q_ptr
        + tok_offs[:, None] * stride_qt
        + head_idx * stride_qh
        + d_offs[None, :] * stride_qd,
        mask=m_valid[:, None] & d_mask[None, :],
        other=0.0,
    )
    q_tile = q_raw if USE_LOW_PREC_MMA else q_raw.to(tl.float32)

    m_i = tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)
    n_offs = tl.arange(0, BLOCK_N)

    for k_base in range(tile_k_block_start, tile_k_end, BLOCK_N):
        logical_page = k_base // page_size
        page_off_base = k_base % page_size
        phys_page = tl.load(
            page_table_ptr + seq_idx * stride_pt_b + logical_page * stride_pt_p
        )
        k_positions = k_base + n_offs
        any_k_valid = (k_positions >= tile_k_start_min) & (k_positions < tile_k_end)
        slot_offs = page_off_base + n_offs
        kv_mask = any_k_valid[:, None] & d_mask[None, :]

        k_raw = tl.load(
            k_cache_ptr
            + phys_page * stride_kp
            + slot_offs[:, None] * stride_ks
            + kv_head_idx * stride_kh
            + d_offs[None, :] * stride_kd,
            mask=kv_mask,
            other=0.0,
        )
        if USE_LOW_PREC_MMA:
            scores = (
                tl.dot(q_tile, tl.trans(k_raw.to(q_tile.dtype)), out_dtype=tl.float32)
                * scale
            )
        else:
            scores = (
                tl.dot(q_tile, tl.trans(k_raw.to(tl.float32)), input_precision="ieee")
                * scale
            )
        valid_mn = (
            m_valid[:, None]
            & (k_positions[None, :] >= k_start_m[:, None])
            & (k_positions[None, :] < k_end_m[:, None])
        )
        has_valid = tl.max(valid_mn.to(tl.int32), axis=1) > 0
        scores = tl.where(valid_mn, scores, -float("inf"))

        m_block = tl.max(scores, axis=1)
        m_new = tl.where(has_valid, tl.maximum(m_i, m_block), m_i)
        alpha = tl.where(has_valid & (m_i > -float("inf")), tl.exp(m_i - m_new), 1.0)
        p = tl.where(valid_mn, tl.exp(scores - m_new[:, None]), 0.0)

        v_raw = tl.load(
            v_cache_ptr
            + phys_page * stride_vp
            + slot_offs[:, None] * stride_vs
            + kv_head_idx * stride_vh
            + d_offs[None, :] * stride_vd,
            mask=kv_mask,
            other=0.0,
        )
        if USE_LOW_PREC_MMA:
            acc = acc * alpha[:, None] + tl.dot(
                p.to(q_tile.dtype), v_raw.to(q_tile.dtype), out_dtype=tl.float32
            )
        else:
            acc = acc * alpha[:, None] + tl.dot(
                p, v_raw.to(tl.float32), input_precision="ieee"
            )
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_new

    out_tile = (acc / l_i[:, None]).to(out_ptr.dtype.element_ty)
    tl.store(
        out_ptr
        + tok_offs[:, None] * stride_ot
        + head_idx * stride_oh
        + d_offs[None, :] * stride_od,
        out_tile,
        mask=m_valid[:, None] & d_mask[None, :],
    )


@triton.jit(do_not_specialize=["stride_pt_b"])
def _paged_attention_fixed_block_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    page_table_ptr,
    seq_lens_ptr,
    positions_ptr,
    token_to_seq_ptr,
    out_ptr,
    stride_qt,
    stride_qh,
    stride_qd,
    stride_kp,
    stride_ks,
    stride_kh,
    stride_kd,
    stride_vp,
    stride_vs,
    stride_vh,
    stride_vd,
    stride_pt_b,
    stride_pt_p,
    stride_ot,
    stride_oh,
    stride_od,
    scale,
    kv_group_size: tl.constexpr,
    page_size: tl.constexpr,
    head_dim: tl.constexpr,
    sliding_window: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    tok_idx = tl.program_id(0)
    head_idx = tl.program_id(1)
    kv_head_idx = head_idx // kv_group_size

    seq_idx = tl.load(token_to_seq_ptr + tok_idx)
    q_pos = tl.load(positions_ptr + tok_idx).to(tl.int32)
    kv_len = tl.load(seq_lens_ptr + seq_idx)

    # Causal upper bound: never scan future positions k > q_pos.
    k_end = tl.minimum(q_pos + 1, kv_len)

    # Fixed BLOCK_N aligned lower bound (BLOCK_N | page_size guarantees we stay inside
    # the valid SWA logical page >= k_start // page_size).
    if sliding_window > 0:
        k_start = tl.maximum(0, q_pos - sliding_window + 1)
        k_block_start = (k_start // BLOCK_N) * BLOCK_N
    else:
        k_start = 0
        k_block_start = 0

    d_offs = tl.arange(0, BLOCK_D)
    d_mask = d_offs < head_dim

    q_vec = tl.load(
        q_ptr + tok_idx * stride_qt + head_idx * stride_qh + d_offs * stride_qd,
        mask=d_mask,
        other=0.0,
    ).to(tl.float32)

    m_i = -float("inf")
    l_i = 0.0
    acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    n_offs = tl.arange(0, BLOCK_N)

    for k_base in range(k_block_start, k_end, BLOCK_N):
        logical_page = k_base // page_size
        page_off_base = k_base % page_size
        phys_page = tl.load(
            page_table_ptr + seq_idx * stride_pt_b + logical_page * stride_pt_p
        )

        k_positions = k_base + n_offs
        valid_k = (k_positions >= k_start) & (k_positions < k_end)
        slot_offs = page_off_base + n_offs
        kv_mask = valid_k[:, None] & d_mask[None, :]

        k_tile = tl.load(
            k_cache_ptr
            + phys_page * stride_kp
            + slot_offs[:, None] * stride_ks
            + kv_head_idx * stride_kh
            + d_offs[None, :] * stride_kd,
            mask=kv_mask,
            other=0.0,
        ).to(tl.float32)

        scores = tl.sum(k_tile * q_vec[None, :], axis=1) * scale
        scores = tl.where(valid_k, scores, -float("inf"))

        m_block = tl.max(scores, axis=0)
        m_new = tl.maximum(m_i, m_block)
        alpha = tl.exp(m_i - m_new)
        p = tl.where(valid_k, tl.exp(scores - m_new), 0.0)

        v_tile = tl.load(
            v_cache_ptr
            + phys_page * stride_vp
            + slot_offs[:, None] * stride_vs
            + kv_head_idx * stride_vh
            + d_offs[None, :] * stride_vd,
            mask=kv_mask,
            other=0.0,
        ).to(tl.float32)

        acc = acc * alpha + tl.sum(p[:, None] * v_tile, axis=0)
        l_i = l_i * alpha + tl.sum(p, axis=0)
        m_i = m_new

    out_vec = (acc / l_i).to(out_ptr.dtype.element_ty)
    tl.store(
        out_ptr + tok_idx * stride_ot + head_idx * stride_oh + d_offs * stride_od,
        out_vec,
        mask=d_mask,
    )


def paged_attention_triton(
    q: torch.Tensor,  # [T, num_heads, head_dim]
    positions: torch.Tensor,  # [T] int64
    kv_view: LayerKVView,
    query_start_loc: torch.Tensor,  # [B + 1] int32
    scale: float,
    sliding_window: int | None = None,
    token_to_seq: torch.Tensor | None = None,
    fixed_block_n: int | None = None,
    skip_host_validation: bool = False,
) -> torch.Tensor:
    """Batch-invariant fixed-block Triton PagedAttention for Bitwise Prefill/Decode parity.

    Each (token, head) program scans [k_block_start, min(q_pos + 1, kv_len)) in fixed
    BLOCK_N steps, yielding bitwise identical (torch.equal) outputs across full Prefill,
    chunked Prefill, single-token Decode, and full-sequence training forward for identical
    (Q, K, V, positions, dtype, BLOCK_N).

    When skip_host_validation=True (used inside CUDA Graph capture/replay), host-side
    .tolist()/.item() validation is skipped because the caller validates readable pages
    on CPU before launching graph.replay().
    """
    if not q.is_cuda:
        return paged_attention_torch(
            q=q,
            positions=positions,
            kv_view=kv_view,
            query_start_loc=query_start_loc,
            scale=scale,
            sliding_window=sliding_window,
        )

    num_tokens, num_heads, head_dim = q.shape
    num_kv_heads = kv_view.k_cache.shape[2]
    if num_heads % num_kv_heads != 0:
        raise ValueError(
            f"num_heads={num_heads} must be divisible by num_kv_heads={num_kv_heads}"
        )
    if num_tokens == 0:
        return torch.empty_like(q)

    block_n = _select_fixed_block_n(kv_view.page_size, fixed_block_n)
    if not skip_host_validation:
        _validate_readable_pages(positions, kv_view, query_start_loc, sliding_window)

    if token_to_seq is None:
        if skip_host_validation:
            raise ValueError(
                "token_to_seq must be pre-supplied when skip_host_validation=True"
            )
        q_starts = query_start_loc.tolist()
        t2s_list: list[int] = []
        for b in range(len(q_starts) - 1):
            t2s_list.extend([b] * (q_starts[b + 1] - q_starts[b]))
        token_to_seq = torch.tensor(t2s_list, dtype=torch.int32, device=q.device)
    else:
        token_to_seq = token_to_seq.to(dtype=torch.int32, device=q.device).contiguous()

    q_c = q.contiguous()
    pos_c = positions.contiguous()
    pt_c = kv_view.page_table.contiguous()
    sl_c = kv_view.seq_lens.contiguous()
    out = torch.empty_like(q_c)

    block_d = max(16, triton.next_power_of_2(head_dim))
    swa_val = 0 if sliding_window is None else int(sliding_window)
    kv_group_size = num_heads // num_kv_heads
    batch_size = int(query_start_loc.shape[0]) - 1

    if block_n >= 16:
        # Unified deterministic MMA path for page_size >= 16:
        # - BF16/FP16 uses native Tensor Core MMA (out_dtype=float32) -> 10x+ faster & bitwise equal.
        # - FP32 uses IEEE tl.dot (BLOCK_M=16) -> full FP32 precision & bitwise equal.
        use_low_prec_mma = q_c.dtype in (torch.bfloat16, torch.float16)
        if num_tokens == batch_size:
            g_blocks = triton.cdiv(kv_group_size, 16)
            _paged_attention_gqa_decode_mma_kernel[
                (num_tokens, num_kv_heads, g_blocks)
            ](
                q_c,
                kv_view.k_cache,
                kv_view.v_cache,
                pt_c,
                sl_c,
                pos_c,
                token_to_seq,
                out,
                q_c.stride(0),
                q_c.stride(1),
                q_c.stride(2),
                kv_view.k_cache.stride(0),
                kv_view.k_cache.stride(1),
                kv_view.k_cache.stride(2),
                kv_view.k_cache.stride(3),
                kv_view.v_cache.stride(0),
                kv_view.v_cache.stride(1),
                kv_view.v_cache.stride(2),
                kv_view.v_cache.stride(3),
                pt_c.stride(0),
                pt_c.stride(1),
                out.stride(0),
                out.stride(1),
                out.stride(2),
                float(scale),
                kv_group_size=kv_group_size,
                page_size=kv_view.page_size,
                head_dim=head_dim,
                sliding_window=swa_val,
                BLOCK_M=16,
                BLOCK_N=block_n,
                BLOCK_D=block_d,
                USE_LOW_PREC_MMA=use_low_prec_mma,
                num_warps=4,
            )
        else:
            block_m = 32 if use_low_prec_mma else 16
            if batch_size == 1:
                max_q_len = num_tokens
            elif kv_view.max_q_len is not None:
                max_q_len = kv_view.max_q_len
            else:
                max_q_len = int((query_start_loc[1:] - query_start_loc[:-1]).max().item())
            q_blocks = triton.cdiv(max_q_len, block_m)
            qsl_c = query_start_loc.contiguous()
            _paged_attention_qtiled_prefill_mma_kernel[
                (batch_size, q_blocks, num_heads)
            ](
                q_c,
                kv_view.k_cache,
                kv_view.v_cache,
                pt_c,
                sl_c,
                pos_c,
                qsl_c,
                out,
                q_c.stride(0),
                q_c.stride(1),
                q_c.stride(2),
                kv_view.k_cache.stride(0),
                kv_view.k_cache.stride(1),
                kv_view.k_cache.stride(2),
                kv_view.k_cache.stride(3),
                kv_view.v_cache.stride(0),
                kv_view.v_cache.stride(1),
                kv_view.v_cache.stride(2),
                kv_view.v_cache.stride(3),
                pt_c.stride(0),
                pt_c.stride(1),
                out.stride(0),
                out.stride(1),
                out.stride(2),
                float(scale),
                kv_group_size=kv_group_size,
                page_size=kv_view.page_size,
                head_dim=head_dim,
                sliding_window=swa_val,
                BLOCK_M=block_m,
                BLOCK_N=block_n,
                BLOCK_D=block_d,
                USE_LOW_PREC_MMA=use_low_prec_mma,
                num_warps=4,
            )
        return out

    _paged_attention_fixed_block_kernel[(num_tokens, num_heads)](
        q_c,
        kv_view.k_cache,
        kv_view.v_cache,
        pt_c,
        sl_c,
        pos_c,
        token_to_seq,
        out,
        q_c.stride(0),
        q_c.stride(1),
        q_c.stride(2),
        kv_view.k_cache.stride(0),
        kv_view.k_cache.stride(1),
        kv_view.k_cache.stride(2),
        kv_view.k_cache.stride(3),
        kv_view.v_cache.stride(0),
        kv_view.v_cache.stride(1),
        kv_view.v_cache.stride(2),
        kv_view.v_cache.stride(3),
        pt_c.stride(0),
        pt_c.stride(1),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        float(scale),
        kv_group_size=kv_group_size,
        page_size=kv_view.page_size,
        head_dim=head_dim,
        sliding_window=swa_val,
        BLOCK_N=block_n,
        BLOCK_D=block_d,
        num_warps=4,
    )
    return out


def paged_attention(
    q: torch.Tensor,
    positions: torch.Tensor,
    kv_view: LayerKVView,
    query_start_loc: torch.Tensor,
    scale: float,
    sliding_window: int | None = None,
    deterministic: bool = True,
    backend: AttentionBackend = "torch",
    token_to_seq: torch.Tensor | None = None,
    fixed_block_n: int | None = None,
    skip_host_validation: bool = False,
) -> torch.Tensor:
    """Dispatch paged GQA attention to PyTorch reference or fixed-block Triton kernel."""
    _ = deterministic
    if backend == "torch":
        return paged_attention_torch(
            q=q,
            positions=positions,
            kv_view=kv_view,
            query_start_loc=query_start_loc,
            scale=scale,
            sliding_window=sliding_window,
        )
    if backend == "triton":
        return paged_attention_triton(
            q=q,
            positions=positions,
            kv_view=kv_view,
            query_start_loc=query_start_loc,
            scale=scale,
            sliding_window=sliding_window,
            token_to_seq=token_to_seq,
            fixed_block_n=fixed_block_n,
            skip_host_validation=skip_host_validation,
        )
    raise ValueError(f"Unsupported attention backend: {backend}")
