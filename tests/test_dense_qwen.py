"""Unit and GPU tests for Dense Qwen2/Qwen3 adapter, Triton RMSNorm/SiLU, and single-graph CUDA Graph."""

from __future__ import annotations

import pytest
import torch

from rollinfer.engine import EngineConfig, RolloutEngineCore, SegmentedPrefixTree, StatePool
from rollinfer.kernels.norm_ops import (
    fused_add_rms_norm,
    fused_add_rms_norm_torch,
    rms_norm,
    rms_norm_torch,
    silu_and_mul,
    silu_and_mul_torch,
)
from rollinfer.models import QwenConfig, QwenForCausalLM
from rollinfer.protocol import (
    GenerateReq,
    PauseCmd,
    ResumeCmd,
    SamplingParams,
    UpdateWeightsCmd,
)
from rollinfer.runner.cuda_graph import CUDAGraphConfig
from rollinfer.runner.forward_batch import BatchMode, ForwardBatch
from rollinfer.runner.model_runner import LoopModelRunner

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required for Qwen Dense GPU tests"
)


def _make_small_qwen3_config(tie_word_embeddings: bool = True) -> QwenConfig:
    return QwenConfig(
        model_type="qwen3",
        vocab_size=256,
        hidden_size=128,
        num_hidden_layers=4,
        intermediate_size=384,
        num_attention_heads=8,
        num_key_value_heads=4,
        head_dim=32,  # Intentionally q_size=256 != hidden_size=128 (matches real Qwen3-0.6B!)
        max_position_embeddings=256,
        rms_norm_eps=1e-6,
        rope_theta=1_000_000.0,
        attention_bias=False,
        qk_norm=True,
        tie_word_embeddings=tie_word_embeddings,
    )


def _init_qwen(cfg: QwenConfig, seed: int, dtype: torch.dtype) -> QwenForCausalLM:
    torch.manual_seed(seed)
    model = QwenForCausalLM(cfg, ops_backend="triton", attention_backend="triton").to(
        device="cuda", dtype=dtype
    )
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "norm" in name:
                p.fill_(1.0)
                p.add_(torch.randn_like(p) * 0.05)
            else:
                torch.nn.init.normal_(p, mean=0.0, std=0.04)
    model.eval()
    return model


def test_triton_rmsnorm_and_silu_mul_match_torch() -> None:
    torch.manual_seed(0)
    for dtype, atol in ((torch.float32, 1e-5), (torch.bfloat16, 1.5e-2)):
        for cols in (128, 1024):
            x = torch.randn(7, cols, device="cuda", dtype=dtype)
            r = torch.randn(7, cols, device="cuda", dtype=dtype)
            w = torch.randn(cols, device="cuda", dtype=dtype)

            y_tri = rms_norm(x, w, eps=1e-6, backend="triton")
            y_ref = rms_norm_torch(x, w, eps=1e-6)
            assert torch.allclose(y_tri, y_ref, atol=atol, rtol=1e-3)

            yn_tri, ro_tri = fused_add_rms_norm(x, r, w, eps=1e-6, backend="triton")
            yn_ref, ro_ref = fused_add_rms_norm_torch(x, r, w, eps=1e-6)
            assert torch.allclose(yn_tri, yn_ref, atol=atol, rtol=1e-3)
            assert torch.allclose(ro_tri, ro_ref, atol=atol, rtol=1e-3)

        gu = torch.randn(5, 2 * 3072, device="cuda", dtype=dtype)
        s_tri = silu_and_mul(gu, backend="triton")
        s_ref = silu_and_mul_torch(gu)
        assert torch.allclose(s_tri, s_ref, atol=atol, rtol=1e-3)


def test_qwen3_sharded_weight_loader_and_triton_vs_torch_parity() -> None:
    cfg = _make_small_qwen3_config(tie_word_embeddings=True)
    m_tri = _init_qwen(cfg, seed=11, dtype=torch.float32)

    # Export in HuggingFace unstacked format (q_proj/k_proj/v_proj + gate_proj/up_proj + redundant lm_head.weight).
    q_size = cfg.num_attention_heads * (cfg.head_dim or 0)
    kv_size = cfg.num_key_value_heads * (cfg.head_dim or 0)
    ffn = cfg.intermediate_size
    hf_weights: list[tuple[str, torch.Tensor]] = []
    for name, p in m_tri.named_parameters():
        cpu_p = p.detach().clone().cpu()
        if ".qkv_proj." in name:
            q, k, v = cpu_p.split([q_size, kv_size, kv_size], dim=0)
            hf_weights.append((name.replace(".qkv_proj.", ".q_proj."), q))
            hf_weights.append((name.replace(".qkv_proj.", ".k_proj."), k))
            hf_weights.append((name.replace(".qkv_proj.", ".v_proj."), v))
        elif ".gate_up_proj." in name:
            g, u = cpu_p.split([ffn, ffn], dim=0)
            hf_weights.append((name.replace(".gate_up_proj.", ".gate_proj."), g))
            hf_weights.append((name.replace(".gate_up_proj.", ".up_proj."), u))
        else:
            hf_weights.append((name, cpu_p))
    # Include redundant tied lm_head.weight to verify loader skips it cleanly.
    hf_weights.append(("lm_head.weight", m_tri.model.embed_tokens.weight.detach().clone().cpu()))

    m_ref = QwenForCausalLM(cfg, ops_backend="torch", attention_backend="torch").to(
        device="cuda", dtype=torch.float32
    )
    m_ref.load_weights_inplace(hf_weights, require_complete=True)
    m_ref.eval()

    device = torch.device("cuda")
    runner_tri = LoopModelRunner(m_tri, device=device, dtype=torch.float32, ops_backend="triton")
    runner_ref = LoopModelRunner(m_ref, device=device, dtype=torch.float32, ops_backend="torch")
    pool_tri = StatePool(runner_tri.state_plan, 16, page_size=8, device=device, dtype=torch.float32)
    pool_ref = StatePool(runner_ref.state_plan, 16, page_size=8, device=device, dtype=torch.float32)
    tree_tri = SegmentedPrefixTree(pool_tri, kv_mode="per_loop")
    tree_ref = SegmentedPrefixTree(pool_ref, kv_mode="per_loop")

    toks = [1, 5, 9, 17, 23, 42, 77, 100, 12]
    tree_tri.match_and_create_branch(0, "s0", toks, loop_budget=1)
    tree_ref.match_and_create_branch(0, "s0", toks, loop_budget=1)
    tree_tri.prepare_step(0, len(toks), 0)
    tree_ref.prepare_step(0, len(toks), 0)

    batch = ForwardBatch.from_sequences(
        mode=BatchMode.PREFILL,
        seq_ids=[0],
        token_ids_per_seq=[toks],
        start_positions=[0],
        loop_budgets=[1],
        device=device,
    )
    out_tri = runner_tri.forward(batch, pool_tri).logits
    out_ref = runner_ref.forward(batch, pool_ref).logits
    assert torch.allclose(out_tri, out_ref, atol=1e-4, rtol=1e-4)


def test_qwen3_single_graph_cuda_graph_padded_isolation_and_zero_recapture() -> None:
    cfg = _make_small_qwen3_config(tie_word_embeddings=True)
    m_eager = _init_qwen(cfg, seed=21, dtype=torch.bfloat16)
    m_cg = _init_qwen(cfg, seed=21, dtype=torch.bfloat16)
    m_v1 = _init_qwen(cfg, seed=22, dtype=torch.bfloat16)
    w_v1 = [(k, v.detach().clone().cpu()) for k, v in m_v1.named_parameters()]

    device = torch.device("cuda")
    eng_eager = RolloutEngineCore(
        model=m_eager,
        config=EngineConfig(
            replica_id="q-eager",
            page_size=8,
            num_pages_per_pool=32,
            ops_backend="triton",
            attention_backend="triton",
        ),
        device=device,
        dtype=torch.bfloat16,
    )
    cg_cfg = CUDAGraphConfig(
        enabled=True, batch_buckets=(1, 2, 4), max_pages_per_seq=16, warmup_iters=2
    )
    eng_cg = RolloutEngineCore(
        model=m_cg,
        config=EngineConfig(
            replica_id="q-cg",
            page_size=8,
            num_pages_per_pool=32,
            ops_backend="triton",
            attention_backend="triton",
            cuda_graph=cg_cfg,
        ),
        device=device,
        dtype=torch.bfloat16,
        weight_loader=lambda uri: w_v1,
    )
    # Single-graph Dense mode captures exactly 1 graph per batch bucket (3 total, NOT 3*3=9).
    assert eng_cg.runner.cuda_graph_capture_count == 3

    # Submit B=3 (padded into B_cap=4) with greedy decode and verify exact token parity vs Eager.
    reqs = [
        GenerateReq(
            req_id=f"r-{i}",
            rollout_ids=[f"b-{i}"],
            token_ids=[10 + i, 20 + i, 30 + i, 40 + i],
            n=1,
            sampling_params=SamplingParams(max_new_tokens=8, temperature=0.0),
        )
        for i in range(3)
    ]
    for r in reqs:
        eng_eager.submit(r)
        eng_cg.submit(r)

    done_e: dict[str, list[int]] = {}
    done_c: dict[str, list[int]] = {}
    while len(done_e) < 3:
        for resp in eng_eager.step():
            done_e[resp.req_id] = resp.branches[0].output_token_ids
    while len(done_c) < 3:
        for resp in eng_cg.step():
            done_c[resp.req_id] = resp.branches[0].output_token_ids
    assert done_e == done_c

    # In-place weight update v0 -> v1 must NOT recapture CUDA Graphs!
    ack_p, _ = eng_cg.pause(PauseCmd(cmd_id="p-1"))
    assert ack_p.ok
    ack_u = eng_cg.update_weights(
        UpdateWeightsCmd(cmd_id="u-1", target_policy_version=1, source_uri="mem://v1")
    )
    assert ack_u.ok
    ack_r = eng_cg.resume(ResumeCmd(cmd_id="r-1", new_policy_version=1))
    assert ack_r.ok
    assert eng_cg.runner.cuda_graph_capture_count == 3

    # Verify post-update generation succeeds with v1 tag and n=2 atomic fork.
    eng_cg.submit(
        GenerateReq(
            req_id="fork-v1",
            rollout_ids=["fv0", "fv1"],
            token_ids=[1, 2, 3, 4],
            n=2,
            sampling_params=SamplingParams(max_new_tokens=4, temperature=0.0),
        )
    )
    resps = []
    while not resps:
        resps = eng_cg.step()
    assert len(resps[0].branches) == 2
    assert resps[0].branches[0].token_versions[0].policy_version == 1
