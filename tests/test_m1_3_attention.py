"""M1-3 attention and foundation tests: fixed-block Triton PagedAttention bitwise parity & step seeds."""

from __future__ import annotations

import math

import pytest
import torch

from rollinfer.kernels.attention import paged_attention_torch, paged_attention_triton
from rollinfer.protocol.tito import SamplingParams
from rollinfer.runner.forward_batch import LayerKVView
from rollinfer.runner.sampler import SampleSpec, Sampler, derive_step_seed

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required for Triton attention tests"
)


@pytest.mark.parametrize("sliding_window", [None, 4, 7])
@pytest.mark.parametrize("page_size,block_n", [(4, 4), (16, 16), (16, 8)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_triton_paged_attention_matches_torch_and_is_bitwise_mode_invariant(
    sliding_window: int | None,
    page_size: int,
    block_n: int,
    dtype: torch.dtype,
) -> None:
    """Verify Triton vs PyTorch parity AND exact torch.equal across Full/Chunked/Decode/Training."""
    device = torch.device("cuda")
    torch.manual_seed(701)

    seq_len = 23
    num_heads = 8
    num_kv_heads = 2
    head_dim = 64
    scale = 1.0 / math.sqrt(head_dim)

    q_all = torch.randn((seq_len, num_heads, head_dim), device=device, dtype=dtype)
    k_all = torch.randn((seq_len, num_kv_heads, head_dim), device=device, dtype=dtype)
    v_all = torch.randn((seq_len, num_kv_heads, head_dim), device=device, dtype=dtype)

    num_pages = (seq_len + page_size - 1) // page_size
    # Non-trivial scrambled physical page order to exercise paging indirection.
    phys_order = list(reversed(range(num_pages + 2)))[:num_pages]
    k_cache = torch.zeros((num_pages + 2, page_size, num_kv_heads, head_dim), device=device, dtype=dtype)
    v_cache = torch.zeros_like(k_cache)

    for pos in range(seq_len):
        lp = pos // page_size
        off = pos % page_size
        pp = phys_order[lp]
        k_cache[pp, off] = k_all[pos]
        v_cache[pp, off] = v_all[pos]

    page_table = torch.tensor([phys_order], dtype=torch.int32, device=device)
    positions_all = torch.arange(seq_len, dtype=torch.int64, device=device)
    kv_view_full = LayerKVView(
        k_cache=k_cache,
        v_cache=v_cache,
        page_size=page_size,
        page_table=page_table,
        slot_mapping=torch.empty(0, dtype=torch.int32, device=device),
        seq_lens=torch.tensor([seq_len], dtype=torch.int32, device=device),
    )
    q_starts_full = torch.tensor([0, seq_len], dtype=torch.int32, device=device)

    # 1. Full Prefill / Training-style single forward pass.
    out_torch = paged_attention_torch(
        q_all, positions_all, kv_view_full, q_starts_full, scale=scale, sliding_window=sliding_window
    )
    out_triton_full = paged_attention_triton(
        q_all,
        positions_all,
        kv_view_full,
        q_starts_full,
        scale=scale,
        sliding_window=sliding_window,
        fixed_block_n=block_n,
    )
    tol = 1e-5 if dtype == torch.float32 else 1e-2
    assert torch.allclose(out_triton_full, out_torch, atol=tol, rtol=tol), (
        f"Triton vs PyTorch mismatch (W={sliding_window}, P={page_size}, BN={block_n}, {dtype}): "
        f"max_diff={(out_triton_full - out_torch).abs().max().item()}"
    )

    # 2. Chunked Prefill (chunks of 9, 7, 7) MUST be bitwise identical (torch.equal) to Full Prefill!
    chunk_outs: list[torch.Tensor] = []
    for c_start, c_end in [(0, 9), (9, 16), (16, seq_len)]:
        kv_view_chunk = LayerKVView(
            k_cache=k_cache,
            v_cache=v_cache,
            page_size=page_size,
            page_table=page_table,
            slot_mapping=torch.empty(0, dtype=torch.int32, device=device),
            seq_lens=torch.tensor([c_end], dtype=torch.int32, device=device),
        )
        out_c = paged_attention_triton(
            q_all[c_start:c_end],
            positions_all[c_start:c_end],
            kv_view_chunk,
            torch.tensor([0, c_end - c_start], dtype=torch.int32, device=device),
            scale=scale,
            sliding_window=sliding_window,
            fixed_block_n=block_n,
        )
        chunk_outs.append(out_c)
    out_triton_chunked = torch.cat(chunk_outs, dim=0)
    assert torch.equal(out_triton_chunked, out_triton_full), (
        f"Chunked vs Full Prefill bitwise drift (W={sliding_window}, P={page_size}, BN={block_n}, {dtype})"
    )

    # 3. Step-by-step Decode (1 token at a time, WITH out-of-window SWA pages set to -1!)
    # MUST ALSO be bitwise identical (torch.equal) to Full Prefill!
    decode_outs: list[torch.Tensor] = []
    for pos in range(seq_len):
        pt_row = list(phys_order)
        if sliding_window is not None:
            k_start = max(0, pos - sliding_window + 1)
            min_valid_page = k_start // page_size
            for lp in range(min_valid_page):
                pt_row[lp] = -1  # Simulate evicted out-of-window SWA pages!
        kv_view_dec = LayerKVView(
            k_cache=k_cache,
            v_cache=v_cache,
            page_size=page_size,
            page_table=torch.tensor([pt_row], dtype=torch.int32, device=device),
            slot_mapping=torch.empty(0, dtype=torch.int32, device=device),
            seq_lens=torch.tensor([pos + 1], dtype=torch.int32, device=device),
        )
        out_d = paged_attention_triton(
            q_all[pos : pos + 1],
            positions_all[pos : pos + 1],
            kv_view_dec,
            torch.tensor([0, 1], dtype=torch.int32, device=device),
            scale=scale,
            sliding_window=sliding_window,
            fixed_block_n=block_n,
        )
        decode_outs.append(out_d)
    out_triton_decode = torch.cat(decode_outs, dim=0)
    assert torch.equal(out_triton_decode, out_triton_full), (
        f"Decode vs Full Prefill bitwise drift (W={sliding_window}, P={page_size}, BN={block_n}, {dtype})"
    )


def test_triton_paged_attention_guards_invalid_block_n_and_minus_one() -> None:
    device = torch.device("cuda")
    k_buf = torch.zeros((2, 16, 2, 32), device=device, dtype=torch.float32)
    v_buf = torch.zeros_like(k_buf)
    q = torch.randn((4, 4, 32), device=device, dtype=torch.float32)
    q_pos = torch.tensor([20, 21, 22, 23], dtype=torch.int64, device=device)
    q_starts = torch.tensor([0, 4], dtype=torch.int32, device=device)

    # BLOCK_N=32 > page_size=16 must be rejected upfront.
    good_view = LayerKVView(
        k_cache=k_buf,
        v_cache=v_buf,
        page_size=16,
        page_table=torch.tensor([[-1, 0]], dtype=torch.int32, device=device),
        slot_mapping=torch.empty(0, dtype=torch.int32, device=device),
        seq_lens=torch.tensor([24], dtype=torch.int32, device=device),
    )
    with pytest.raises(ValueError, match="fixed_block_n"):
        paged_attention_triton(
            q, q_pos, good_view, q_starts, scale=1.0, sliding_window=4, fixed_block_n=32
        )

    # Tampered -1 inside readable SWA range [17, 24) (page 1) must raise RuntimeError!
    bad_view = LayerKVView(
        k_cache=k_buf,
        v_cache=v_buf,
        page_size=16,
        page_table=torch.tensor([[-1, -1]], dtype=torch.int32, device=device),
        slot_mapping=torch.empty(0, dtype=torch.int32, device=device),
        seq_lens=torch.tensor([24], dtype=torch.int32, device=device),
    )
    with pytest.raises(RuntimeError, match="evicted KV page \\(-1\\)"):
        paged_attention_triton(
            q, q_pos, bad_view, q_starts, scale=1.0, sliding_window=4, fixed_block_n=16
        )


def test_sampler_step_seed_progression_avoids_repeated_draws() -> None:
    """Verify derive_step_seed advances RNG cleanly across consecutive decode steps."""
    device = torch.device("cuda")
    sampler = Sampler()
    uniform_logits = torch.zeros((1, 64), dtype=torch.float32, device=device)
    params = SamplingParams(temperature=1.0, seeds=[42])

    draws = [
        int(
            sampler.sample(
                uniform_logits, [SampleSpec(params=params, num_samples=1, gen_step=step)]
            ).token_ids[0][0].item()
        )
        for step in range(8)
    ]
    # 8 consecutive draws from 64 uniform tokens must NOT all collapse to the exact same token!
    assert len(set(draws)) > 1
    assert derive_step_seed(42, 0) != derive_step_seed(42, 1)
    assert derive_step_seed(42, 1) != derive_step_seed(42, 2)
