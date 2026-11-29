"""M1-1 Phase A tests: PyTorch Dory alignment, pool isolation, early-exit, bitwise, and sampler."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from rollinfer.kernels.dory_ops import justnorm_torch, slerp_alpha_torch
from rollinfer.models.base import StateKind
from rollinfer.models.dory import DoryConfig, DoryForCausalLM
from rollinfer.protocol.tito import SamplingParams
from rollinfer.runner.forward_batch import BatchMode, ForwardBatch, SimpleKVCache
from rollinfer.runner.model_runner import LoopModelRunner
from rollinfer.runner.sampler import SampleSpec, Sampler


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _make_small_dory_config(
    kv_mode: str = "per_loop",
    default_loops: int = 2,
    max_loops: int = 4,
) -> DoryConfig:
    """Small 8-layer Dory covering prelude/core/coda + full_attn/sliding_attn/mlp."""
    return DoryConfig(
        vocab_size=256,
        hidden_size=128,
        num_hidden_layers=8,
        intermediate_size=256,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        max_position_embeddings=128,
        sliding_window=4,
        layer_types=[
            "sliding_attention",  # 0: prelude SWA
            "mlp",  # 1: prelude MLP
            "sliding_attention",  # 2: core SWA
            "mlp",  # 3: core MLP
            "full_attention",  # 4: core Full
            "mlp",  # 5: core MLP
            "full_attention",  # 6: coda Full
            "mlp",  # 7: coda MLP
        ],
        n_input_layers=2,
        n_recurrent_layers=4,
        n_output_layers=2,
        n_recurrent_loops=default_loops,
        max_recurrent_loops=max_loops,
        recurrent_kv_cache_mode=kv_mode,  # type: ignore[arg-type]
    )


def _init_random_dory(
    config: DoryConfig, device: torch.device, dtype: torch.dtype, seed: int = 42
) -> DoryForCausalLM:
    """Initialize a Dory model with deterministic non-trivial random weights."""
    torch.manual_seed(seed)
    model = DoryForCausalLM(config, ops_backend="torch").to(device=device, dtype=dtype)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if param.ndim >= 2:
                torch.nn.init.normal_(param, mean=0.0, std=0.05)
            elif "alpha" in name or "sqk" in name or "s_gate" in name or "suv" in name:
                param.fill_(config.initializer_range)
                param.add_(torch.randn_like(param) * (config.initializer_range * 0.25))
            elif "logit_scale" in name:
                param.fill_(config.initializer_range)
                param.add_(torch.randn_like(param) * (config.initializer_range * 0.1))
    model.eval()
    return model


class _DenseReferenceDoryRunner:
    """Independent unpaged dense reference matching vllm/model_executor/models/dory.py."""

    def __init__(self, model: DoryForCausalLM) -> None:
        self.model = model
        self.config = model.config
        self.kv_store: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}

    def _run_layer(
        self,
        layer_idx: int,
        positions: torch.Tensor,
        h: torch.Tensor,
        pass_idx: int,
    ) -> torch.Tensor:
        layer = self.model.backbone.layers[layer_idx]
        residual = h
        if not layer.is_attention:
            out = layer.mixer(h)
            return slerp_alpha_torch(residual, out, layer.mlp_alpha, layer._alpha_scale)

        attn = layer.mixer
        qkv = attn.qkv_proj(h)
        q, k, v = qkv.split([attn.q_size, attn.kv_size, attn.kv_size], dim=-1)
        gate = attn.g_proj(h)

        t = q.shape[0]
        q = q.view(t, attn.num_heads, attn.head_dim)
        k = k.view(t, attn.num_kv_heads, attn.head_dim)
        v = v.view(t, attn.num_kv_heads, attn.head_dim)
        q, k = attn.rotary_emb(positions, q, k)

        sqk = (attn.sqk.float() * attn._sqk_factor).view(
            1, attn.num_heads, attn.head_dim
        )
        q = (sqk.square() * justnorm_torch(q).float()).to(q.dtype)
        k = justnorm_torch(k)

        n_in = self.config.n_input_layers
        n_rec = self.config.n_recurrent_layers
        assert n_rec is not None
        in_core = n_in <= layer_idx < n_in + n_rec
        eff_pass = (
            pass_idx
            if (in_core and self.config.recurrent_kv_cache_mode == "per_loop")
            else 0
        )
        key = (layer_idx, eff_pass)

        if key in self.kv_store:
            prev_k, prev_v = self.kv_store[key]
            # For last_loop within the same step, overwrite the current step's tail slice.
            start_pos = int(positions[0].item())
            if start_pos < prev_k.shape[0]:
                full_k = torch.cat([prev_k[:start_pos], k], dim=0)
                full_v = torch.cat([prev_v[:start_pos], v], dim=0)
            else:
                full_k = torch.cat([prev_k, k], dim=0)
                full_v = torch.cat([prev_v, v], dim=0)
        else:
            full_k, full_v = k, v
        self.kv_store[key] = (full_k, full_v)

        kv_len = full_k.shape[0]
        k_pos = torch.arange(kv_len, dtype=torch.int64, device=h.device)
        rep = attn.num_heads // attn.num_kv_heads
        k_exp = full_k.repeat_interleave(rep, dim=1) if rep > 1 else full_k
        v_exp = full_v.repeat_interleave(rep, dim=1) if rep > 1 else full_v

        scores = torch.einsum("qhd,khd->hqk", q.float(), k_exp.float()) * (
            1.0 / math.sqrt(attn.head_dim)
        )
        dist = positions[:, None] - k_pos[None, :]
        mask = dist >= 0
        if attn.sliding_window is not None:
            mask = mask & (dist < attn.sliding_window)
        scores = scores.masked_fill(~mask.unsqueeze(0), float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        out = torch.einsum("hqk,khd->qhd", probs, v_exp.float()).to(q.dtype)
        out = out.reshape(t, attn.q_size)

        sg = (attn.s_gate.float() * attn._s_gate_factor).square()
        out = (out.float() * torch.sigmoid(gate.float() * sg)).to(out.dtype)
        out = justnorm_torch(out)
        out = attn.o_proj(out)
        return slerp_alpha_torch(residual, out, layer.attn_alpha, layer._alpha_scale)

    @torch.inference_mode()
    def step(
        self, token_ids: list[int], start_pos: int, loop_budget: int
    ) -> torch.Tensor:
        device = next(self.model.parameters()).device
        ids = torch.tensor(token_ids, dtype=torch.int64, device=device)
        positions = torch.arange(
            start_pos, start_pos + len(token_ids), dtype=torch.int64, device=device
        )
        c = self.config
        n_in = c.n_input_layers
        n_rec = c.n_recurrent_layers
        assert n_rec is not None

        h = self.model.backbone.embeddings(ids)
        for i in range(n_in):
            h = self._run_layer(i, positions, h, pass_idx=0)
        input_h = h
        state = input_h
        for p in range(loop_budget):
            h = justnorm_torch(state + input_h)
            for i in range(n_in, n_in + n_rec):
                h = self._run_layer(i, positions, h, pass_idx=p)
            state = justnorm_torch(h)
        h = state
        for i in range(n_in + n_rec, c.num_hidden_layers):
            h = self._run_layer(i, positions, h, pass_idx=0)
        return self.model.compute_logits(h[-1:])


@pytest.mark.parametrize("kv_mode", ["per_loop", "last_loop"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_dory_numeric_alignment_with_dense_reference(
    kv_mode: str, dtype: torch.dtype
) -> None:
    """Criterion 1: Prefill + multi-step Decode matches independent dense Dory math."""
    device = _device()
    cfg = _make_small_dory_config(kv_mode=kv_mode, default_loops=3, max_loops=4)
    model = _init_random_dory(cfg, device=device, dtype=dtype, seed=101)
    runner = LoopModelRunner(model, device=device, dtype=dtype, ops_backend="torch")
    kv_cache = SimpleKVCache(
        runner.state_plan,
        num_pages_per_pool=16,
        page_size=4,
        device=device,
        dtype=dtype,
    )
    ref = _DenseReferenceDoryRunner(model)

    prompt = [3, 17, 42, 99, 7, 128, 15]  # 7 tokens crosses page_size=4 and SWA=4
    loop_budget = 3
    kv_cache.reserve_seq(seq_id=0, total_len=len(prompt), loop_budget=loop_budget)
    prefill_batch = ForwardBatch.from_sequences(
        mode=BatchMode.PREFILL,
        seq_ids=[0],
        token_ids_per_seq=[prompt],
        start_positions=[0],
        loop_budgets=[loop_budget],
        device=device,
    )
    out_prefill = runner.forward(prefill_batch, kv_cache).logits
    ref_prefill = ref.step(prompt, start_pos=0, loop_budget=loop_budget)

    tol = 1e-5 if dtype == torch.float32 else 2e-2
    assert torch.allclose(out_prefill, ref_prefill, atol=tol, rtol=tol), (
        f"Prefill mismatch ({kv_mode}, {dtype}): "
        f"max_diff={(out_prefill - ref_prefill).abs().max().item()}"
    )

    # Verify KV pool isolation: budget=3 sequence does NOT allocate pass 3 pool in per_loop.
    if kv_mode == "per_loop":
        assert kv_cache.has_seq_in_pool((StateKind.KV_FULL, "core", 2), 0)
        assert not kv_cache.has_seq_in_pool((StateKind.KV_FULL, "core", 3), 0)

    # Run 4 decode steps crossing additional page boundaries (total length 7 -> 11).
    pos = len(prompt)
    next_tok = int(torch.argmax(out_prefill[0]).item())
    for _ in range(4):
        kv_cache.reserve_seq(seq_id=0, total_len=pos + 1, loop_budget=loop_budget)
        dec_batch = ForwardBatch.from_sequences(
            mode=BatchMode.DECODE,
            seq_ids=[0],
            token_ids_per_seq=[[next_tok]],
            start_positions=[pos],
            loop_budgets=[loop_budget],
            device=device,
        )
        out_dec = runner.forward(dec_batch, kv_cache).logits
        ref_dec = ref.step([next_tok], start_pos=pos, loop_budget=loop_budget)
        assert torch.allclose(out_dec, ref_dec, atol=tol, rtol=tol), (
            f"Decode pos={pos} mismatch ({kv_mode}, {dtype}): "
            f"max_diff={(out_dec - ref_dec).abs().max().item()}"
        )
        next_tok = int(torch.argmax(out_dec[0]).item())
        pos += 1


@pytest.mark.parametrize("kv_mode", ["per_loop", "last_loop"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_heterogeneous_loop_early_exit_numerical_equivalence(
    kv_mode: str, dtype: torch.dtype
) -> None:
    """Criterion 2 (Early-exit correctness): mixed budgets [1, 2, 4] match solo runs."""
    device = _device()
    cfg = _make_small_dory_config(kv_mode=kv_mode, default_loops=2, max_loops=4)
    model = _init_random_dory(cfg, device=device, dtype=dtype, seed=202)
    runner = LoopModelRunner(model, device=device, dtype=dtype, ops_backend="torch")

    prompts = [
        [10, 20, 30, 40, 50, 60, 70],  # len 7, budget 1
        [11, 21, 31, 41, 51],  # len 5, budget 2
        [12, 22, 32, 42, 52, 62, 72, 82, 92],  # len 9, budget 4
    ]
    budgets = [1, 2, 4]
    decode_tokens = [
        [101, 102, 103],
        [111, 112, 113],
        [121, 122, 123],
    ]

    # 1. Mixed batched run with heterogeneous early-exit compaction.
    mixed_kv = SimpleKVCache(
        runner.state_plan, num_pages_per_pool=32, page_size=4, device=device, dtype=dtype
    )
    for sid, (p, b) in enumerate(zip(prompts, budgets, strict=True)):
        mixed_kv.reserve_seq(sid, len(p), loop_budget=b)

    # Confirm pool-aware allocation: seq 0 (budget=1) never touches pass 1/2/3 pools.
    if kv_mode == "per_loop":
        assert not mixed_kv.has_seq_in_pool((StateKind.KV_SWA, "core", 1), 0)
        assert mixed_kv.has_seq_in_pool((StateKind.KV_SWA, "core", 1), 1)
        assert not mixed_kv.has_seq_in_pool((StateKind.KV_SWA, "core", 2), 1)
        assert mixed_kv.has_seq_in_pool((StateKind.KV_SWA, "core", 3), 2)

    mixed_prefill = runner.forward(
        ForwardBatch.from_sequences(
            mode=BatchMode.PREFILL,
            seq_ids=[0, 1, 2],
            token_ids_per_seq=prompts,
            start_positions=[0, 0, 0],
            loop_budgets=budgets,
            device=device,
        ),
        mixed_kv,
    ).logits

    mixed_decodes: list[torch.Tensor] = []
    cur_lens = [len(p) for p in prompts]
    for step_idx in range(3):
        step_toks = [[decode_tokens[i][step_idx]] for i in range(3)]
        for i in range(3):
            mixed_kv.reserve_seq(i, cur_lens[i] + 1, loop_budget=budgets[i])
        out = runner.forward(
            ForwardBatch.from_sequences(
                mode=BatchMode.DECODE,
                seq_ids=[0, 1, 2],
                token_ids_per_seq=step_toks,
                start_positions=cur_lens,
                loop_budgets=budgets,
                device=device,
            ),
            mixed_kv,
        ).logits
        mixed_decodes.append(out)
        cur_lens = [x + 1 for x in cur_lens]

    # 2. Solo runs per sequence with identical model weights.
    tol = 1e-4 if dtype == torch.float32 else 3e-2
    for seq_idx in range(3):
        solo_kv = SimpleKVCache(
            runner.state_plan,
            num_pages_per_pool=16,
            page_size=4,
            device=device,
            dtype=dtype,
        )
        p = prompts[seq_idx]
        b = budgets[seq_idx]
        solo_kv.reserve_seq(0, len(p), loop_budget=b)
        solo_prefill = runner.forward(
            ForwardBatch.from_sequences(
                mode=BatchMode.PREFILL,
                seq_ids=[0],
                token_ids_per_seq=[p],
                start_positions=[0],
                loop_budgets=[b],
                device=device,
            ),
            solo_kv,
        ).logits
        assert torch.allclose(mixed_prefill[seq_idx : seq_idx + 1], solo_prefill, atol=tol, rtol=tol), (
            f"Mixed vs solo Prefill mismatch seq={seq_idx} ({kv_mode}, {dtype}): "
            f"max_diff={(mixed_prefill[seq_idx:seq_idx+1] - solo_prefill).abs().max().item()}"
        )

        pos = len(p)
        for step_idx in range(3):
            tok = decode_tokens[seq_idx][step_idx]
            solo_kv.reserve_seq(0, pos + 1, loop_budget=b)
            solo_dec = runner.forward(
                ForwardBatch.from_sequences(
                    mode=BatchMode.DECODE,
                    seq_ids=[0],
                    token_ids_per_seq=[[tok]],
                    start_positions=[pos],
                    loop_budgets=[b],
                    device=device,
                ),
                solo_kv,
            ).logits
            assert torch.allclose(
                mixed_decodes[step_idx][seq_idx : seq_idx + 1], solo_dec, atol=tol, rtol=tol
            ), (
                f"Mixed vs solo Decode mismatch seq={seq_idx} step={step_idx} ({kv_mode}, {dtype}): "
                f"max_diff={(mixed_decodes[step_idx][seq_idx:seq_idx+1] - solo_dec).abs().max().item()}"
            )
            pos += 1


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_bitwise_determinism_fixed_batch(dtype: torch.dtype) -> None:
    """Criterion 3 (Bitwise determinism): identical batch + layout gives torch.equal."""
    device = _device()
    cfg = _make_small_dory_config(kv_mode="per_loop", default_loops=2, max_loops=4)
    model = _init_random_dory(cfg, device=device, dtype=dtype, seed=303)
    runner = LoopModelRunner(model, device=device, dtype=dtype, ops_backend="torch")

    prompts = [[5, 6, 7, 8, 9, 10], [15, 16, 17, 18]]
    budgets = [2, 4]
    decode_steps = [[[21], [31]], [[22], [32]], [[23], [33]]]

    def _run_once() -> list[torch.Tensor]:
        kv = SimpleKVCache(
            runner.state_plan,
            num_pages_per_pool=16,
            page_size=4,
            device=device,
            dtype=dtype,
        )
        for sid, (p, b) in enumerate(zip(prompts, budgets, strict=True)):
            kv.reserve_seq(sid, len(p), loop_budget=b)
        outputs = [
            runner.forward(
                ForwardBatch.from_sequences(
                    mode=BatchMode.PREFILL,
                    seq_ids=[0, 1],
                    token_ids_per_seq=prompts,
                    start_positions=[0, 0],
                    loop_budgets=budgets,
                    device=device,
                    deterministic=True,
                ),
                kv,
            ).logits
        ]
        cur_lens = [len(p) for p in prompts]
        for step_toks in decode_steps:
            for sid in range(2):
                kv.reserve_seq(sid, cur_lens[sid] + 1, loop_budget=budgets[sid])
            outputs.append(
                runner.forward(
                    ForwardBatch.from_sequences(
                        mode=BatchMode.DECODE,
                        seq_ids=[0, 1],
                        token_ids_per_seq=step_toks,
                        start_positions=cur_lens,
                        loop_budgets=budgets,
                        device=device,
                        deterministic=True,
                    ),
                    kv,
                ).logits
            )
            cur_lens = [x + 1 for x in cur_lens]
        return outputs

    run_a = _run_once()
    run_b = _run_once()
    for step_idx, (la, lb) in enumerate(zip(run_a, run_b, strict=True)):
        assert torch.equal(la, lb), f"Bitwise drift detected at step {step_idx} ({dtype})"


def test_decoupled_forward_and_multi_branch_sampler() -> None:
    """Criterion 4: one forward logits row -> G independent branch samples & exact logprobs."""
    device = _device()
    cfg = _make_small_dory_config(kv_mode="per_loop", default_loops=2, max_loops=2)
    model = _init_random_dory(cfg, device=device, dtype=torch.float32, seed=404)
    runner = LoopModelRunner(model, device=device, dtype=torch.float32)
    kv = SimpleKVCache(
        runner.state_plan, num_pages_per_pool=8, page_size=4, device=device, dtype=torch.float32
    )
    kv.reserve_seq(0, total_len=5, loop_budget=2)

    fwd_out = runner.forward(
        ForwardBatch.from_sequences(
            mode=BatchMode.PREFILL,
            seq_ids=[0],
            token_ids_per_seq=[[1, 2, 3, 4, 5]],
            start_positions=[0],
            loop_budgets=[2],
            device=device,
        ),
        kv,
    )
    assert fwd_out.logits.shape == (1, cfg.vocab_size)
    assert fwd_out.logits.dtype == torch.float32

    sampler = Sampler()
    seeds = [100 + i for i in range(8)]
    params = SamplingParams(temperature=0.8, top_k=32, top_p=0.9, seeds=seeds)
    fork_out = sampler.sample(
        fwd_out.logits,
        [SampleSpec(params=params, num_samples=8, return_model_logprobs=True)],
    )

    toks = fork_out.token_ids[0]
    samp_lps = fork_out.sampling_logprobs[0]
    mod_lps = fork_out.model_logprobs[0]
    assert toks.shape == (8,)
    assert samp_lps.shape == (8,)
    assert mod_lps is not None and mod_lps.shape == (8,)

    # Each branch i inside n=8 must exactly match sampling n=1 with seed seeds[i].
    for i, seed in enumerate(seeds):
        solo_params = SamplingParams(temperature=0.8, top_k=32, top_p=0.9, seeds=[seed])
        solo_out = sampler.sample(
            fwd_out.logits,
            [SampleSpec(params=solo_params, num_samples=1, return_model_logprobs=True)],
        )
        assert torch.equal(toks[i : i + 1], solo_out.token_ids[0])
        assert torch.equal(samp_lps[i : i + 1], solo_out.sampling_logprobs[0])
        assert solo_out.model_logprobs[0] is not None
        assert torch.equal(mod_lps[i : i + 1], solo_out.model_logprobs[0])

    # Verify strict separation on greedy T=0 with exact synthetic logits [2, 1, 0]:
    # sampling_logprob == 0.0 (deterministic choice), model_logprob == log_softmax([2,1,0])[0].
    toy_logits = torch.tensor([[2.0, 1.0, 0.0]], dtype=torch.float32, device=device)
    greedy_default = sampler.sample(
        toy_logits,
        [SampleSpec(params=SamplingParams(temperature=0.0), num_samples=3)],
    )
    assert greedy_default.token_ids[0].tolist() == [0, 0, 0]
    assert torch.equal(
        greedy_default.sampling_logprobs[0],
        torch.zeros((3,), dtype=torch.float32, device=device),
    )
    assert greedy_default.model_logprobs[0] is None

    greedy_with_model_lp = sampler.sample(
        toy_logits,
        [
            SampleSpec(
                params=SamplingParams(temperature=0.0),
                num_samples=3,
                return_model_logprobs=True,
            )
        ],
    )
    expected_raw_lp = F.log_softmax(toy_logits[0], dim=-1)[0].item()
    assert torch.equal(
        greedy_with_model_lp.sampling_logprobs[0],
        torch.zeros((3,), dtype=torch.float32, device=device),
    )
    assert greedy_with_model_lp.model_logprobs[0] is not None
    assert torch.allclose(
        greedy_with_model_lp.model_logprobs[0],
        torch.full((3,), expected_raw_lp, device=device),
        atol=1e-6,
    )
