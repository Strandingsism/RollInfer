"""M1-4 Phase B GPU tests: 3-stage segmented Decode CUDA Graph, multi-pad isolation, and v0(A)->v1(B)->v2(A) zero-recapture."""

from __future__ import annotations

import pytest
import torch

from rollinfer.engine import (
    EVICTED_PAGE_ID,
    EngineConfig,
    RolloutEngineCore,
    SegmentedPrefixTree,
    StatePool,
)
from rollinfer.models.dory import DoryConfig, DoryForCausalLM
from rollinfer.protocol import (
    GenerateReq,
    PauseCmd,
    PauseMode,
    ResumeCmd,
    SamplingParams,
    UpdateWeightsCmd,
)
from rollinfer.runner.cuda_graph import CUDAGraphConfig
from rollinfer.runner.forward_batch import BatchMode, ForwardBatch
from rollinfer.runner.model_runner import LoopModelRunner

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required for CUDA Graph tests"
)


def _make_dory_config(kv_mode: str = "per_loop") -> DoryConfig:
    return DoryConfig(
        vocab_size=128,
        hidden_size=128,
        num_hidden_layers=8,
        intermediate_size=256,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        max_position_embeddings=128,
        sliding_window=8,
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


def _init_dory(
    config: DoryConfig, dtype: torch.dtype, seed: int
) -> DoryForCausalLM:
    torch.manual_seed(seed)
    model = DoryForCausalLM(
        config, ops_backend="triton", attention_backend="triton"
    ).to(device="cuda", dtype=dtype)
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


def _clone_dory(src: DoryForCausalLM) -> DoryForCausalLM:
    dst = DoryForCausalLM(
        src.config,
        ops_backend=src.ops_backend,
        attention_backend=src.attention_backend,
    ).to(device=next(src.parameters()).device, dtype=next(src.parameters()).dtype)
    dst.load_state_dict(src.state_dict())
    dst.eval()
    return dst


@pytest.mark.parametrize("kv_mode", ["per_loop", "last_loop"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_segmented_cuda_graph_multiple_padded_rows_kv_and_logits_parity(
    kv_mode: str, dtype: torch.dtype
) -> None:
    """Verify B=5 inside bucket B_cap=8 (3 padded rows!) with heterogeneous early exit
    [1, 1, 2, 2, 4] shrinking 5(cap=8) -> 3(cap=4) -> 1(cap=1):
    - Both logits AND real-sequence GPU KV tensors match Eager cleanly!
    - No padded-row write race or real KV corruption.
    """
    device = torch.device("cuda")
    cfg = _make_dory_config(kv_mode=kv_mode)
    model_eager = _init_dory(cfg, dtype=dtype, seed=950)
    model_graph = _clone_dory(model_eager)

    cg_cfg = CUDAGraphConfig(
        enabled=True, batch_buckets=(1, 2, 4, 8), max_pages_per_seq=16, warmup_iters=2
    )
    runner_eager = LoopModelRunner(
        model_eager, device=device, dtype=dtype, ops_backend="triton"
    )
    runner_graph = LoopModelRunner(
        model_graph,
        device=device,
        dtype=dtype,
        ops_backend="triton",
        cuda_graph_config=cg_cfg,
    )

    page_size = 4
    pool_eager = StatePool(
        runner_eager.state_plan,
        num_pages_per_pool=48,
        page_size=page_size,
        device=device,
        dtype=dtype,
    )
    pool_graph = StatePool(
        runner_graph.state_plan,
        num_pages_per_pool=48,
        page_size=page_size,
        device=device,
        dtype=dtype,
        max_graph_batch_size=cg_cfg.max_bucket,
    )
    runner_graph.capture_cuda_graphs(pool_graph)
    assert runner_graph.cuda_graph_capture_count > 0

    tree_eager = SegmentedPrefixTree(pool_eager, kv_mode=kv_mode, current_policy_version=0)  # type: ignore[arg-type]
    tree_graph = SegmentedPrefixTree(pool_graph, kv_mode=kv_mode, current_policy_version=0)  # type: ignore[arg-type]

    # 5 sequences -> entry bucket B_cap=8 (3 padded rows!), heterogeneous budgets [1,1,2,2,4].
    prompts = [
        [1, 2, 3, 4, 5],
        [6, 7, 8, 9],
        [10, 11, 12, 13, 14, 15],
        [16, 17, 18, 19, 20],
        [21, 22, 23, 24, 25, 26, 27],
    ]
    budgets = [1, 1, 2, 2, 4]
    decode_steps = [
        [[30], [31], [32], [33], [34]],
        [[40], [41], [42], [43], [44]],
        [[50], [51], [52], [53], [54]],
        [[60], [61], [62], [63], [64]],
    ]

    # Prefill both (Eager for both since CUDA Graph is Decode-only).
    for sid, (p, b) in enumerate(zip(prompts, budgets, strict=True)):
        for tree in (tree_eager, tree_graph):
            tree.match_and_create_branch(sid, f"r-{sid}", p, loop_budget=b)
            tree.prepare_step(sid, new_total_len=len(p), earliest_query_pos=0)

    prefill_batch = ForwardBatch.from_sequences(
        mode=BatchMode.PREFILL,
        seq_ids=list(range(5)),
        token_ids_per_seq=prompts,
        start_positions=[0] * 5,
        loop_budgets=budgets,
        device=device,
    )
    _ = runner_eager.forward(prefill_batch, pool_eager)
    _ = runner_graph.forward(prefill_batch, pool_graph)
    for sid in range(5):
        pool_eager.mark_step_committed(sid)
        pool_graph.mark_step_committed(sid)

    # Run 4 Decode steps comparing Eager vs Segmented CUDA Graph logits AND real KV tensors.
    cur_lens = [len(p) for p in prompts]
    tol = 1e-4 if dtype == torch.float32 else 3e-2
    for step_idx, step_toks in enumerate(decode_steps):
        for sid in range(5):
            tree_eager.prepare_step(sid, cur_lens[sid] + 1, earliest_query_pos=cur_lens[sid])
            tree_graph.prepare_step(sid, cur_lens[sid] + 1, earliest_query_pos=cur_lens[sid])

        dec_batch = ForwardBatch.from_sequences(
            mode=BatchMode.DECODE,
            seq_ids=list(range(5)),
            token_ids_per_seq=step_toks,
            start_positions=cur_lens,
            loop_budgets=budgets,
            device=device,
        )
        out_eager = runner_eager.forward(dec_batch, pool_eager).logits
        out_graph = runner_graph.forward(dec_batch, pool_graph).logits
        for sid in range(5):
            pool_eager.mark_step_committed(sid)
            pool_graph.mark_step_committed(sid)

        assert torch.allclose(out_graph, out_eager, atol=tol, rtol=tol), (
            f"CUDA Graph vs Eager logits mismatch step={step_idx} ({kv_mode}, {dtype}): "
            f"max_diff={(out_graph - out_eager).abs().max().item()}"
        )
        cur_lens = [x + 1 for x in cur_lens]

    # Compare every real sequence's live GPU KV cache pages directly between Eager and Graph!
    kv_tol = 1e-4 if dtype == torch.float32 else 3e-2
    for sid in range(5):
        st_e = pool_eager.get_active_seq(sid)
        st_g = pool_graph.get_active_seq(sid)
        for spec in runner_eager.state_plan.layer_specs:
            num_p = (
                budgets[sid]
                if spec.stage == "core" and spec.kv_mode == "per_loop"
                else 1
            )
            for p_idx in range(num_p):
                pk = pool_eager.pool_key_for_layer_pass(spec.physical_layer, p_idx)
                ke, ve = pool_eager.get_layer_buffers(spec.physical_layer, p_idx)
                kg, vg = pool_graph.get_layer_buffers(spec.physical_layer, p_idx)
                pages_e = st_e.pool_pages[pk]
                pages_g = st_g.pool_pages[pk]
                assert len(pages_e) == len(pages_g)
                for lp, (pe, pg) in enumerate(zip(pages_e, pages_g, strict=True)):
                    if pe == EVICTED_PAGE_ID:
                        assert pg == EVICTED_PAGE_ID
                        continue
                    valid_in_page = min(page_size, st_e.committed_len - lp * page_size)
                    assert torch.allclose(
                        kg[pg, :valid_in_page], ke[pe, :valid_in_page], atol=kv_tol, rtol=kv_tol
                    )
                    assert torch.allclose(
                        vg[pg, :valid_in_page], ve[pe, :valid_in_page], atol=kv_tol, rtol=kv_tol
                    )

    for sid in range(5):
        tree_eager.release_branch_without_commit(sid)
        tree_graph.release_branch_without_commit(sid)
    pool_eager.verify_integrity()
    pool_graph.verify_integrity()


def test_cuda_graph_zero_recapture_monotonic_v0A_v1B_v2A() -> None:
    """Engine-level zero-recapture test: v0(A) -> v1(B) -> v2(A) with strictly increasing versions,
    rebuilding Prefill KV under each version and replaying the exact same captured graphs!
    """
    cfg = _make_dory_config(kv_mode="per_loop")
    model_a = _init_dory(cfg, dtype=torch.bfloat16, seed=960)
    model_b = _init_dory(cfg, dtype=torch.bfloat16, seed=961)
    weights_a = [(k, v.detach().clone().cpu()) for k, v in model_a.named_parameters()]
    weights_b = [(k, v.detach().clone().cpu()) for k, v in model_b.named_parameters()]

    cg_cfg = CUDAGraphConfig(
        enabled=True, batch_buckets=(1, 2, 4), max_pages_per_seq=16, warmup_iters=2
    )
    engine = RolloutEngineCore(
        model=model_a,
        config=EngineConfig(
            page_size=4,
            num_pages_per_pool=48,
            ops_backend="triton",
            attention_backend="triton",
            cuda_graph=cg_cfg,
        ),
        device=torch.device("cuda"),
        dtype=torch.bfloat16,
    )
    ptrs_initial = {k: p.data_ptr() for k, p in model_a.named_parameters()}
    cap_count_initial = engine.runner.cuda_graph_capture_count
    assert cap_count_initial > 0

    def _run_batch(tag: str) -> list[list[int]]:
        for idx, (prompt, budget) in enumerate(
            [([1, 2, 3, 4, 5], 1), ([6, 7, 8, 9], 2), ([10, 11, 12, 13, 14], 4)]
        ):
            engine.submit(
                GenerateReq(
                    req_id=f"{tag}-{idx}",
                    rollout_ids=[f"r-{tag}-{idx}"],
                    token_ids=prompt,
                    n=1,
                    rollout_start_ts=float(idx),
                    loop_budget=budget,
                    sampling_params=SamplingParams(max_new_tokens=4, temperature=0.0),
                )
            )
        resps = []
        while engine.scheduler.has_work():
            resps.extend(engine.step())
        by_id = {r.req_id: r for r in resps}
        return [by_id[f"{tag}-{i}"].branches[0].output_token_ids for i in range(3)]

    # v0(A): capture already done, run Prefill + Decode via captured graphs.
    out_v0_a = _run_batch("v0")
    assert engine.runner.cuda_graph_capture_count == cap_count_initial

    # v0(A) -> v1(B): in-place update flushes v0 KV, ZERO graph re-capture!
    assert engine.pause(PauseCmd(cmd_id="p1", mode=PauseMode.PREEMPT_RETURN))[0].ok
    assert engine.update_weights(
        UpdateWeightsCmd(cmd_id="u1", target_policy_version=1, source_uri="mem://b"),
        weights=weights_b,
    ).ok
    assert engine.resume(ResumeCmd(cmd_id="r1", new_policy_version=1)).ok
    assert {k: p.data_ptr() for k, p in model_a.named_parameters()} == ptrs_initial

    out_v1_b = _run_batch("v1")
    assert engine.runner.cuda_graph_capture_count == cap_count_initial
    assert out_v1_b != out_v0_a

    # v1(B) -> v2(A): strictly monotonic version 2 restores weights A, flushes v1 KV, ZERO re-capture!
    assert engine.pause(PauseCmd(cmd_id="p2", mode=PauseMode.PREEMPT_RETURN))[0].ok
    assert engine.update_weights(
        UpdateWeightsCmd(cmd_id="u2", target_policy_version=2, source_uri="mem://a"),
        weights=weights_a,
    ).ok
    assert engine.resume(ResumeCmd(cmd_id="r2", new_policy_version=2)).ok
    assert {k: p.data_ptr() for k, p in model_a.named_parameters()} == ptrs_initial

    out_v2_a = _run_batch("v2")
    assert engine.runner.cuda_graph_capture_count == cap_count_initial
    # Exact restoration under fresh v2 KV confirms zero stale KV and zero graph drift!
    assert out_v2_a == out_v0_a

    engine.prefix_tree.clear_all_unlocked()
    engine.state_pool.verify_integrity()


def test_cuda_graph_minus_one_host_guard_and_eager_fallback() -> None:
    """Verify host-side -1 guard raises loudly before replay and B > max_bucket falls back to Eager."""
    device = torch.device("cuda")
    cfg = _make_dory_config(kv_mode="per_loop")
    model = _init_dory(cfg, dtype=torch.float32, seed=962)
    cg_cfg = CUDAGraphConfig(
        enabled=True, batch_buckets=(1, 2), max_pages_per_seq=8, warmup_iters=2
    )
    runner = LoopModelRunner(
        model, device=device, dtype=torch.float32, ops_backend="triton", cuda_graph_config=cg_cfg
    )
    pool = StatePool(
        runner.state_plan,
        num_pages_per_pool=32,
        page_size=4,
        device=device,
        dtype=torch.float32,
        max_graph_batch_size=cg_cfg.max_bucket,
    )
    runner.capture_cuda_graphs(pool)
    tree = SegmentedPrefixTree(pool, kv_mode="per_loop", current_policy_version=0)

    # 1. B=3 > max_bucket=2 falls back to Eager cleanly without crashing!
    for sid in range(3):
        tree.match_and_create_branch(sid, f"r-{sid}", [1, 2, 3, 4], loop_budget=2)
        tree.prepare_step(sid, new_total_len=4, earliest_query_pos=0)
    _ = runner.forward(
        ForwardBatch.from_sequences(
            mode=BatchMode.PREFILL,
            seq_ids=[0, 1, 2],
            token_ids_per_seq=[[1, 2, 3, 4]] * 3,
            start_positions=[0, 0, 0],
            loop_budgets=[2, 2, 2],
            device=device,
        ),
        pool,
    )
    for sid in range(3):
        pool.mark_step_committed(sid)
        tree.prepare_step(sid, new_total_len=5, earliest_query_pos=4)

    out_fallback = runner.forward(
        ForwardBatch.from_sequences(
            mode=BatchMode.DECODE,
            seq_ids=[0, 1, 2],
            token_ids_per_seq=[[5], [6], [7]],
            start_positions=[4, 4, 4],
            loop_budgets=[2, 2, 2],
            device=device,
        ),
        pool,
    ).logits
    assert out_fallback.shape == (3, cfg.vocab_size)
    for sid in range(3):
        pool.mark_step_committed(sid)

    # 2. Tamper readable page 0 of seq 0 to -1 -> CUDA Graph path (B=1 <= max_bucket=2) MUST raise!
    tree.prepare_step(0, new_total_len=6, earliest_query_pos=5)
    st0 = pool.get_active_seq(0)
    full_pk = next(pk for pk in st0.pool_pages if pk[0].value == "kv_full" and pk[1] == "coda")
    saved_pid = st0.pool_pages[full_pk][0]
    st0.pool_pages[full_pk][0] = EVICTED_PAGE_ID
    try:
        with pytest.raises(RuntimeError, match="evicted KV page \\(-1\\)"):
            runner.forward(
                ForwardBatch.from_sequences(
                    mode=BatchMode.DECODE,
                    seq_ids=[0],
                    token_ids_per_seq=[[8]],
                    start_positions=[5],
                    loop_budgets=[2],
                    device=device,
                ),
                pool,
            )
    finally:
        st0.pool_pages[full_pk][0] = saved_pid
        pool.abort_step_reservation(0)
        for sid in range(3):
            tree.release_branch_without_commit(sid)
    pool.verify_integrity()
