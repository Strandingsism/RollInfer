"""Paged GQA Attention backend with Full and Sliding Window Attention support."""

from __future__ import annotations

import torch

from rollinfer.runner.forward_batch import LayerKVView


def paged_attention_torch(
    q: torch.Tensor,  # [T, num_heads, head_dim]
    positions: torch.Tensor,  # [T] int64 logical positions of queries
    kv_view: LayerKVView,
    query_start_loc: torch.Tensor,  # [B + 1] int32
    scale: float,
    sliding_window: int | None = None,
) -> torch.Tensor:
    """Deterministic PyTorch reference paged GQA attention (FP32 score/softmax accum).

    For SWA layers, only physical pages covering [k_start, kv_len) where
    k_start = max(0, min(q_pos) - sliding_window + 1) are indexed, allowing older
    out-of-window SWA pages to be evicted (-1). Any -1 page ID encountered inside
    the readable range raises RuntimeError loudly instead of silently indexing -1.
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

        if sliding_window is not None:
            min_q_pos = int(q_pos.min().item())
            k_start = max(0, min_q_pos - sliding_window + 1)
        else:
            k_start = 0

        k_pos = torch.arange(k_start, kv_len, dtype=torch.int64, device=device)
        logical_pages = torch.div(k_pos, page_size, rounding_mode="floor")
        offsets = k_pos % page_size
        phys_pages = kv_view.page_table[b, logical_pages].long()

        # Guard explicitly against evicted (-1) pages inside the readable KV range.
        if bool((phys_pages < 0).any().item()):
            raise RuntimeError(
                f"Invalid evicted KV page (-1) encountered in readable range "
                f"[{k_start}, {kv_len}) for sequence index {b} "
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


def paged_attention(
    q: torch.Tensor,
    positions: torch.Tensor,
    kv_view: LayerKVView,
    query_start_loc: torch.Tensor,
    scale: float,
    sliding_window: int | None = None,
    deterministic: bool = True,
) -> torch.Tensor:
    """Entry point for paged attention (deterministic PyTorch reference backend)."""
    _ = deterministic
    return paged_attention_torch(
        q=q,
        positions=positions,
        kv_view=kv_view,
        query_start_loc=query_start_loc,
        scale=scale,
        sliding_window=sliding_window,
    )
