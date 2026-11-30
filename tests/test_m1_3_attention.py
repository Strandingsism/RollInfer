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


@pytest.mark.parametrize("head_dim", [128, 256])
@pytest.mark.parametrize("sliding_window", [None, 24])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_qtiled_prefill_and_gqa_decode_ieee_bitwise_parity(
    head_dim: int,
    sliding_window: int | None,
    dtype: torch.dtype,
) -> None:
    """Verify Q-tiled Prefill (BM=32/16) and GQA-packed Decode (BM=16) are bitwise equal (torch.equal)."""
    device = torch.device("cuda")
    torch.manual_seed(123)
    page_size = 16
    num_heads = 8
    num_kv_heads = 2
    seq_len = 53  # Spans multiple pages & non-multiple-of-BM/BN tail tiles!
    num_pages = 8
    scale = head_dim**-0.5

    q = torch.randn((seq_len, num_heads, head_dim), dtype=dtype, device=device)
    k = torch.randn((seq_len, num_kv_heads, head_dim), dtype=dtype, device=device)
    v = torch.randn((seq_len, num_kv_heads, head_dim), dtype=dtype, device=device)

    # Non-contiguous physical page order (with evicted -1 slots outside readable SWA range on Decode).
    phys_order = [5, 2, 7, 0]
    k_cache = torch.zeros((num_pages, page_size, num_kv_heads, head_dim), dtype=dtype, device=device)
    v_cache = torch.zeros_like(k_cache)
    for pos in range(seq_len):
        lp = pos // page_size
        off = pos % page_size
        k_cache[phys_order[lp], off] = k[pos]
        v_cache[phys_order[lp], off] = v[pos]

    pt = torch.tensor([phys_order], dtype=torch.int32, device=device)
    sl = torch.tensor([seq_len], dtype=torch.int32, device=device)
    all_pos = torch.arange(seq_len, dtype=torch.int64, device=device)
    t2s_all = torch.zeros((seq_len,), dtype=torch.int32, device=device)
    qsl_all = torch.tensor([0, seq_len], dtype=torch.int32, device=device)
    view_all = LayerKVView(k_cache, v_cache, page_size, pt, all_pos.to(torch.int32), sl, max_q_len=seq_len)

    # 1. Full Prefill (Q-tiled IEEE kernel)
    out_full = paged_attention_triton(
        q, all_pos, view_all, qsl_all, scale=scale, sliding_window=sliding_window, token_to_seq=t2s_all
    )

    # 2. Chunked Prefill (19 + 17 + 17)
    chunks = [(0, 19), (19, 36), (36, seq_len)]
    chunk_outs = []
    for s0, s1 in chunks:
        c_pos = all_pos[s0:s1]
        c_t2s = torch.zeros((s1 - s0,), dtype=torch.int32, device=device)
        c_qsl = torch.tensor([0, s1 - s0], dtype=torch.int32, device=device)
        c_view = LayerKVView(k_cache, v_cache, page_size, pt, c_pos.to(torch.int32), sl, max_q_len=s1 - s0)
        chunk_outs.append(
            paged_attention_triton(
                q[s0:s1], c_pos, c_view, c_qsl, scale=scale, sliding_window=sliding_window, token_to_seq=c_t2s
            )
        )
    out_chunked = torch.cat(chunk_outs, dim=0)

    # 3. Step-by-step Decode (GQA-head-packed IEEE kernel)
    dec_outs = []
    qsl_one = torch.tensor([0, 1], dtype=torch.int32, device=device)
    t2s_one = torch.zeros((1,), dtype=torch.int32, device=device)
    for pos_i in range(seq_len):
        d_pos = all_pos[pos_i : pos_i + 1]
        d_view = LayerKVView(k_cache, v_cache, page_size, pt, d_pos.to(torch.int32), sl)
        dec_outs.append(
            paged_attention_triton(
                q[pos_i : pos_i + 1], d_pos, d_view, qsl_one, scale=scale, sliding_window=sliding_window, token_to_seq=t2s_one
            )
        )
    out_decode = torch.cat(dec_outs, dim=0)

    # Exact bitwise equality across all three execution patterns!
    assert torch.equal(out_full, out_chunked)
    assert torch.equal(out_full, out_decode)

    # Also check numerical accuracy vs PyTorch FP32 reference.
    out_ref = paged_attention_torch(q, all_pos, view_all, qsl_all, scale=scale, sliding_window=sliding_window)
    atol = 1e-4 if dtype == torch.float32 else 2e-2
    assert torch.allclose(out_full, out_ref, atol=atol, rtol=1e-3)


def test_sampler_fast_topp_matches_exact_logprobs_on_peaked_and_flat_logits() -> None:
    """Verify fast top-256 short-circuit AND flat-distribution fallback match exact sampling_logprobs."""
    from rollinfer.runner.sampler import _apply_top_k_top_p

    device = torch.device("cuda")
    torch.manual_seed(7)
    vocab = 2048
    # Row 0: peaked real-LLM-like logits (covered by top-256); Row 1: flat uniform (hits exact fallback).
    row0 = torch.randn(vocab, device=device, dtype=torch.float32) * 3.0
    row0[42] += 8.0
    row0[99] += 7.5
    row1 = torch.zeros(vocab, device=device, dtype=torch.float32)
    logits = torch.stack([row0, row1], dim=0)

    params0 = SamplingParams(temperature=0.8, top_p=0.95, seeds=[11, 22, 33, 44])
    params1 = SamplingParams(temperature=0.8, top_p=0.95, seeds=[55, 66])
    sampler = Sampler()
    out = sampler.sample(
        logits,
        [
            SampleSpec(params=params0, num_samples=4, return_model_logprobs=True, gen_step=1),
            SampleSpec(params=params1, num_samples=2, return_model_logprobs=True, gen_step=1),
        ],
    )
    for row_idx, params in enumerate((params0, params1)):
        exact_filtered = _apply_top_k_top_p(logits[row_idx] / params.temperature, -1, params.top_p)
        exact_log_dist = torch.nn.functional.log_softmax(exact_filtered, dim=-1)
        exact_raw_dist = torch.nn.functional.log_softmax(logits[row_idx], dim=-1)
        toks = out.token_ids[row_idx]
        assert torch.allclose(out.sampling_logprobs[row_idx], exact_log_dist.index_select(0, toks), atol=1e-5)
        assert out.model_logprobs[row_idx] is not None
        assert torch.allclose(out.model_logprobs[row_idx], exact_raw_dist.index_select(0, toks), atol=1e-5)


def test_sampler_fast_top_p_isolated_from_batch_peers_with_top_k() -> None:
    """Mixing top_k > 0 and top_p < 1 rows in one batch must never alter each other's distributions."""
    from rollinfer.runner.sampler import _apply_top_k_top_p

    device = torch.device("cuda")
    torch.manual_seed(123)
    vocab = 2048

    # Construct a row whose top-256 sums to ~0.78 (> top_p=0.6) while leaving ~0.22 tail mass
    # outside top-256, so erroneous top-256 renormalization would visibly shrink the top_p nucleus.
    row_tp = torch.zeros(vocab, device=device, dtype=torch.float32)
    row_tp[:256] = torch.linspace(3.4, 2.5, 256, device=device)
    probs_top256 = torch.softmax(row_tp, dim=-1)[:256].sum().item()
    assert 0.65 < probs_top256 < 0.90

    # Peer rows: top_k=1, top_k=5 (peaked), and unfiltered top_k=-1/top_p=1.0.
    row_tk1 = torch.randn(vocab, device=device, dtype=torch.float32)
    row_tk5_peaked = torch.full((vocab,), -50.0, device=device, dtype=torch.float32)
    row_tk5_peaked[0] = 0.0
    row_tk5_peaked[1:5] = torch.tensor([-12.0, -13.0, -14.0, -15.0], device=device)
    row_unfiltered = torch.randn(vocab, device=device, dtype=torch.float32)

    spec_tp = SampleSpec(
        params=SamplingParams(temperature=1.0, top_k=-1, top_p=0.6, seeds=[101, 202, 303, 404]),
        num_samples=4,
        return_model_logprobs=True,
        gen_step=0,
    )
    spec_tk1 = SampleSpec(
        params=SamplingParams(temperature=1.0, top_k=1, top_p=1.0, seeds=[505]),
        num_samples=1,
        return_model_logprobs=True,
        gen_step=0,
    )
    spec_tk5 = SampleSpec(
        params=SamplingParams(temperature=1.0, top_k=5, top_p=1.0, seeds=[606, 707]),
        num_samples=2,
        return_model_logprobs=True,
        gen_step=0,
    )
    spec_unfiltered = SampleSpec(
        params=SamplingParams(temperature=1.0, top_k=-1, top_p=1.0, seeds=[808]),
        num_samples=1,
        return_model_logprobs=True,
        gen_step=0,
    )

    sampler = Sampler()
    out_tp_solo = sampler.sample(row_tp.unsqueeze(0), [spec_tp])
    out_tk5_solo = sampler.sample(row_tk5_peaked.unsqueeze(0), [spec_tk5])
    out_mixed = sampler.sample(
        torch.stack([row_tp, row_tk1, row_tk5_peaked, row_unfiltered], dim=0),
        [spec_tp, spec_tk1, spec_tk5, spec_unfiltered],
    )

    # Row 0 (top_p=0.6, top_k=-1) must be bitwise identical solo vs batched with top_k=1 peer.
    assert torch.equal(out_tp_solo.token_ids[0], out_mixed.token_ids[0])
    assert torch.equal(out_tp_solo.sampling_logprobs[0], out_mixed.sampling_logprobs[0])
    assert out_tp_solo.model_logprobs[0] is not None and out_mixed.model_logprobs[0] is not None
    assert torch.equal(out_tp_solo.model_logprobs[0], out_mixed.model_logprobs[0])

    # Verify exact match against full-vocab reference filtering.
    exact_tp = torch.nn.functional.log_softmax(
        _apply_top_k_top_p(row_tp, top_k=-1, top_p=0.6), dim=-1
    )
    assert torch.allclose(
        out_mixed.sampling_logprobs[0],
        exact_tp.index_select(0, out_mixed.token_ids[0]),
        atol=1e-5,
    )

    # Row 2 (top_k=5, top_p=1.0) must also be unaffected by the top_p=0.6 peer.
    assert torch.equal(out_tk5_solo.token_ids[0], out_mixed.token_ids[2])
    assert torch.equal(out_tk5_solo.sampling_logprobs[0], out_mixed.sampling_logprobs[2])
