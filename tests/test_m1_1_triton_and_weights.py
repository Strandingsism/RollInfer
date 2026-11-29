"""M1-1 Phase B tests: Triton fused kernels, end-to-end Triton parity, and in-place weight update."""

from __future__ import annotations

import pytest
import torch

from rollinfer.kernels.dory_ops import (
    justnorm_torch,
    justnorm_triton,
    slerp_alpha_torch,
    slerp_alpha_triton,
)
from rollinfer.kernels.loop_ops import (
    compact_rows_torch,
    compact_rows_triton,
    scatter_rows_torch,
    scatter_rows_triton,
)
from rollinfer.models.dory import DoryConfig, DoryForCausalLM
from rollinfer.runner.forward_batch import BatchMode, ForwardBatch, SimpleKVCache
from rollinfer.runner.model_runner import LoopModelRunner

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required for Triton kernel tests"
)


def _make_small_dory_config(kv_mode: str = "per_loop") -> DoryConfig:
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
            "sliding_attention",
            "mlp",
            "sliding_attention",
            "mlp",
            "full_attention",
            "mlp",
            "full_attention",
            "mlp",
        ],
        n_input_layers=2,
        n_recurrent_layers=4,
        n_output_layers=2,
        n_recurrent_loops=2,
        max_recurrent_loops=4,
        recurrent_kv_cache_mode=kv_mode,  # type: ignore[arg-type]
    )


def _init_random_dory(
    config: DoryConfig,
    dtype: torch.dtype,
    seed: int,
    ops_backend: str = "torch",
) -> DoryForCausalLM:
    torch.manual_seed(seed)
    model = DoryForCausalLM(config, ops_backend=ops_backend).to(  # type: ignore[arg-type]
        device="cuda", dtype=dtype
    )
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


@pytest.mark.parametrize("shape", [(7, 32), (13, 192), (9, 2560), (5, 4096), (4, 7168)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_justnorm_triton_matches_torch(
    shape: tuple[int, int], dtype: torch.dtype
) -> None:
    torch.manual_seed(11)
    x = torch.randn(shape, device="cuda", dtype=dtype)
    ref = justnorm_torch(x)
    out = justnorm_triton(x)
    tol = 1e-6 if dtype == torch.float32 else 2e-3
    assert torch.allclose(out, ref, atol=tol, rtol=tol), (
        f"justnorm mismatch shape={shape} dtype={dtype}: "
        f"max_diff={(out - ref).abs().max().item()}"
    )


@pytest.mark.parametrize("shape", [(7, 128), (11, 2560), (4, 5120)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_slerp_alpha_triton_matches_torch(
    shape: tuple[int, int], dtype: torch.dtype
) -> None:
    torch.manual_seed(22)
    a = torch.randn(shape, device="cuda", dtype=dtype)
    b = torch.randn(shape, device="cuda", dtype=dtype)
    alpha = torch.randn(shape[-1], device="cuda", dtype=dtype) * 0.02
    alpha_scale = 2.5

    ref = slerp_alpha_torch(a, b, alpha, alpha_scale=alpha_scale)
    out = slerp_alpha_triton(a, b, alpha, alpha_scale=alpha_scale)
    tol = 1e-5 if dtype == torch.float32 else 5e-3
    assert torch.allclose(out, ref, atol=tol, rtol=tol), (
        f"slerp_alpha mismatch shape={shape} dtype={dtype}: "
        f"max_diff={(out - ref).abs().max().item()}"
    )


@pytest.mark.parametrize("hidden", [128, 2560])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_compact_and_scatter_triton_exact(hidden: int, dtype: torch.dtype) -> None:
    torch.manual_seed(33)
    src = torch.randn((16, hidden), device="cuda", dtype=dtype)
    keep_idx = torch.tensor([1, 4, 7, 12, 15], dtype=torch.int64, device="cuda")

    comp_ref = compact_rows_torch(src, keep_idx)
    comp_out = compact_rows_triton(src, keep_idx)
    assert torch.equal(comp_out, comp_ref)

    dst_ref = torch.zeros((16, hidden), device="cuda", dtype=dtype)
    dst_out = torch.zeros((16, hidden), device="cuda", dtype=dtype)
    dst_idx = torch.tensor([14, 2, 9, 0, 11], dtype=torch.int64, device="cuda")
    scatter_rows_torch(dst_ref, comp_ref, dst_idx)
    scatter_rows_triton(dst_out, comp_out, dst_idx)
    assert torch.equal(dst_out, dst_ref)

    # Empty edge case should succeed without launching invalid grids.
    empty_idx = torch.empty((0,), dtype=torch.int64, device="cuda")
    assert compact_rows_triton(src, empty_idx).shape == (0, hidden)
    scatter_rows_triton(dst_out, comp_out[:0], empty_idx)
    assert torch.equal(dst_out, dst_ref)


@pytest.mark.parametrize("kv_mode", ["per_loop", "last_loop"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_e2e_dory_triton_matches_torch_and_is_bitwise_deterministic(
    kv_mode: str, dtype: torch.dtype
) -> None:
    cfg = _make_small_dory_config(kv_mode=kv_mode)
    model = _init_random_dory(cfg, dtype=dtype, seed=77, ops_backend="torch")
    device = torch.device("cuda")

    prompts = [[3, 9, 15, 21, 27, 33], [4, 8, 12, 16], [5, 10, 15, 20, 25, 30, 35, 40]]
    budgets = [1, 2, 4]
    decode_steps = [[[51], [61], [71]], [[52], [62], [72]]]

    def _run(backend: str) -> list[torch.Tensor]:
        model.set_ops_backend(backend)  # type: ignore[arg-type]
        runner = LoopModelRunner(
            model, device=device, dtype=dtype, ops_backend=backend  # type: ignore[arg-type]
        )
        kv = SimpleKVCache(
            runner.state_plan, num_pages_per_pool=32, page_size=4, device=device, dtype=dtype
        )
        for sid, (p, b) in enumerate(zip(prompts, budgets, strict=True)):
            kv.reserve_seq(sid, len(p), loop_budget=b)
        outs = [
            runner.forward(
                ForwardBatch.from_sequences(
                    mode=BatchMode.PREFILL,
                    seq_ids=[0, 1, 2],
                    token_ids_per_seq=prompts,
                    start_positions=[0, 0, 0],
                    loop_budgets=budgets,
                    device=device,
                ),
                kv,
            ).logits
        ]
        cur_lens = [len(p) for p in prompts]
        for step_toks in decode_steps:
            for sid in range(3):
                kv.reserve_seq(sid, cur_lens[sid] + 1, loop_budget=budgets[sid])
            outs.append(
                runner.forward(
                    ForwardBatch.from_sequences(
                        mode=BatchMode.DECODE,
                        seq_ids=[0, 1, 2],
                        token_ids_per_seq=step_toks,
                        start_positions=cur_lens,
                        loop_budgets=budgets,
                        device=device,
                    ),
                    kv,
                ).logits
            )
            cur_lens = [x + 1 for x in cur_lens]
        return outs

    torch_outs = _run("torch")
    triton_outs_a = _run("triton")
    triton_outs_b = _run("triton")

    tol = 1e-4 if dtype == torch.float32 else 2e-2
    for step_idx, (t_ref, t_a, t_b) in enumerate(
        zip(torch_outs, triton_outs_a, triton_outs_b, strict=True)
    ):
        assert torch.allclose(t_a, t_ref, atol=tol, rtol=tol), (
            f"Triton vs PyTorch e2e mismatch step={step_idx} ({kv_mode}, {dtype}): "
            f"max_diff={(t_a - t_ref).abs().max().item()}"
        )
        assert torch.equal(t_a, t_b), (
            f"Triton e2e bitwise drift at step={step_idx} ({kv_mode}, {dtype})"
        )


def _export_unstacked_hf_weights(
    model: DoryForCausalLM,
) -> list[tuple[str, torch.Tensor]]:
    """Export model parameters in unstacked HuggingFace Dory shard format."""
    c = model.config
    q_size = c.num_attention_heads * c.head_dim
    kv_size = c.num_key_value_heads * c.head_dim
    ffn = c.intermediate_size

    exported: list[tuple[str, torch.Tensor]] = []
    for name, param in model.named_parameters():
        cpu_w = param.detach().clone().cpu()
        if ".qkv_proj." in name:
            q, k, v = cpu_w.split([q_size, kv_size, kv_size], dim=0)
            exported.append((name.replace(".qkv_proj.", ".q_proj."), q))
            exported.append((name.replace(".qkv_proj.", ".k_proj."), k))
            exported.append((name.replace(".qkv_proj.", ".v_proj."), v))
        elif ".gate_up_proj." in name:
            g, u = cpu_w.split([ffn, ffn], dim=0)
            exported.append((name.replace(".gate_up_proj.", ".gate_proj."), g))
            exported.append((name.replace(".gate_up_proj.", ".up_proj."), u))
        else:
            exported.append((name, cpu_w))
    return exported


def test_inplace_weight_update_preserves_data_ptrs_and_bitwise_restores() -> None:
    cfg = _make_small_dory_config(kv_mode="per_loop")
    device = torch.device("cuda")
    dtype = torch.bfloat16

    model_v1 = _init_random_dory(cfg, dtype=dtype, seed=1001, ops_backend="triton")
    model_v2 = _init_random_dory(cfg, dtype=dtype, seed=2002, ops_backend="triton")

    v1_stacked = [(k, v.detach().clone().cpu()) for k, v in model_v1.named_parameters()]
    v2_unstacked = _export_unstacked_hf_weights(model_v2)

    runner = LoopModelRunner(model_v1, device=device, dtype=dtype, ops_backend="triton")
    ptrs_before = {name: param.data_ptr() for name, param in model_v1.named_parameters()}

    def _eval_prompt() -> torch.Tensor:
        kv = SimpleKVCache(
            runner.state_plan, num_pages_per_pool=8, page_size=4, device=device, dtype=dtype
        )
        kv.reserve_seq(0, total_len=6, loop_budget=2)
        return runner.forward(
            ForwardBatch.from_sequences(
                mode=BatchMode.PREFILL,
                seq_ids=[0],
                token_ids_per_seq=[[2, 4, 6, 8, 10, 12]],
                start_positions=[0],
                loop_budgets=[2],
                device=device,
            ),
            kv,
        ).logits

    logits_v1 = _eval_prompt()

    # Load v2 from unstacked HF shards in-place.
    loaded_v2 = runner.update_weights_inplace(v2_unstacked)
    assert loaded_v2 == set(ptrs_before.keys())
    ptrs_after_v2 = {
        name: param.data_ptr() for name, param in model_v1.named_parameters()
    }
    assert ptrs_after_v2 == ptrs_before, "In-place weight update changed GPU data_ptr()"

    logits_v2 = _eval_prompt()
    assert not torch.allclose(logits_v1, logits_v2, atol=1e-2)

    # Compare against fresh model_v2 directly.
    runner_v2 = LoopModelRunner(
        model_v2, device=device, dtype=dtype, ops_backend="triton"
    )
    kv_v2 = SimpleKVCache(
        runner_v2.state_plan, num_pages_per_pool=8, page_size=4, device=device, dtype=dtype
    )
    kv_v2.reserve_seq(0, total_len=6, loop_budget=2)
    expected_v2 = runner_v2.forward(
        ForwardBatch.from_sequences(
            mode=BatchMode.PREFILL,
            seq_ids=[0],
            token_ids_per_seq=[[2, 4, 6, 8, 10, 12]],
            start_positions=[0],
            loop_budgets=[2],
            device=device,
        ),
        kv_v2,
    ).logits
    assert torch.equal(logits_v2, expected_v2)

    # Restore v1 in-place and confirm exact bitwise restoration + preserved pointers.
    loaded_v1 = runner.update_weights_inplace(v1_stacked)
    assert loaded_v1 == set(ptrs_before.keys())
    assert {
        name: param.data_ptr() for name, param in model_v1.named_parameters()
    } == ptrs_before
    logits_v1_restored = _eval_prompt()
    assert torch.equal(logits_v1, logits_v1_restored)

    # Guard rails: reject unknown key and wrong shape.
    with pytest.raises(ValueError, match="Unknown Dory weight"):
        runner.update_weights_inplace([("backbone.nonexistent.weight", torch.zeros(1))])
    with pytest.raises(ValueError, match="shape"):
        runner.update_weights_inplace([("lm_head.logit_scale", torch.zeros(3))])
