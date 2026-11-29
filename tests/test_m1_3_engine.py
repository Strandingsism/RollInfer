"""M1-3 end-to-end GPU tests: RolloutScheduler, RolloutEngineCore, OOM/weight failures, and dual ZMQ."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import msgspec
import pytest
import torch
import zmq

from rollinfer.engine import EngineConfig, PoolKey, RolloutEngineCore
from rollinfer.models.base import StateKind
from rollinfer.models.dory import DoryConfig, DoryForCausalLM
from rollinfer.protocol import (
    ControlAck,
    FinishReason,
    GenerateReq,
    GenerateResp,
    HealthCmd,
    PauseCmd,
    PauseMode,
    ReplicaState,
    ResumeCmd,
    SamplingParams,
    UpdateWeightsCmd,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required for M1-3 GPU engine tests"
)


def _make_dory_config(
    kv_mode: str = "per_loop",
    sliding_window: int = 8,
    max_loops: int = 4,
) -> DoryConfig:
    return DoryConfig(
        vocab_size=128,
        hidden_size=128,
        num_hidden_layers=8,
        intermediate_size=256,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        max_position_embeddings=128,
        sliding_window=sliding_window,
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
        max_recurrent_loops=max_loops,
        recurrent_kv_cache_mode=kv_mode,  # type: ignore[arg-type]
    )


def _init_dory(
    config: DoryConfig, dtype: torch.dtype = torch.float32, seed: int = 800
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


def _export_unstacked_hf_weights(
    model: DoryForCausalLM,
) -> list[tuple[str, torch.Tensor]]:
    c = model.config
    q_size = c.num_attention_heads * c.head_dim
    kv_size = c.num_key_value_heads * c.head_dim
    ffn = c.intermediate_size

    out: list[tuple[str, torch.Tensor]] = []
    for name, param in model.named_parameters():
        cpu_w = param.detach().clone().cpu()
        if ".qkv_proj." in name:
            q, k, v = cpu_w.split([q_size, kv_size, kv_size], dim=0)
            out.append((name.replace(".qkv_proj.", ".q_proj."), q))
            out.append((name.replace(".qkv_proj.", ".k_proj."), k))
            out.append((name.replace(".qkv_proj.", ".v_proj."), v))
        elif ".gate_up_proj." in name:
            g, u = cpu_w.split([ffn, ffn], dim=0)
            out.append((name.replace(".gate_up_proj.", ".gate_proj."), g))
            out.append((name.replace(".gate_up_proj.", ".up_proj."), u))
        else:
            out.append((name, cpu_w))
    return out


def _drain_engine(
    engine: RolloutEngineCore, max_steps: int = 200
) -> list[GenerateResp]:
    collected: list[GenerateResp] = []
    for _ in range(max_steps):
        if not engine.scheduler.has_work():
            break
        collected.extend(engine.step())
    assert not engine.scheduler.has_work(), "Engine did not drain within max_steps"
    return collected


def test_staleness_scheduling_heterogeneous_loops_and_step_seeds() -> None:
    """Criterion 2: older rollout_start_ts goes first, mixed loop_budget=[1,2,4], exact logprobs."""
    cfg = _make_dory_config(sliding_window=32)
    model = _init_dory(cfg, dtype=torch.bfloat16, seed=801)
    engine = RolloutEngineCore(
        model=model,
        config=EngineConfig(
            page_size=4,
            num_pages_per_pool=64,
            max_prefill_batch_size=1,  # Force 1 prefill per admission to observe strict ordering
            max_decode_batch_size=16,
            max_decode_steps_before_prefill=1,
            ops_backend="triton",
            attention_backend="triton",
        ),
        device=torch.device("cuda"),
        dtype=torch.bfloat16,
    )

    # Submit youngest first, oldest second, middle n=4 third.
    engine.submit(
        GenerateReq(
            req_id="young",
            rollout_ids=["r-young"],
            token_ids=[1, 2, 3, 4, 5],
            n=1,
            rollout_start_ts=500.0,
            loop_budget=4,
            sampling_params=SamplingParams(max_new_tokens=3, temperature=0.0),
        )
    )
    engine.submit(
        GenerateReq(
            req_id="old",
            rollout_ids=["r-old"],
            token_ids=[6, 7, 8, 9, 10],
            n=1,
            rollout_start_ts=10.0,
            loop_budget=1,
            sampling_params=SamplingParams(max_new_tokens=3, temperature=0.0),
            return_model_logprobs=True,
        )
    )
    engine.submit(
        GenerateReq(
            req_id="mid-g4",
            rollout_ids=["r-m0", "r-m1", "r-m2", "r-m3"],
            token_ids=[11, 12, 13, 14, 15, 16],
            n=4,
            group_id="grp-1",
            rollout_start_ts=100.0,
            loop_budget=2,
            sampling_params=SamplingParams(
                max_new_tokens=4,
                temperature=1.0,
                top_p=0.95,
                seeds=[101, 102, 103, 104],
            ),
            return_model_logprobs=True,
        )
    )

    # First step must admit the oldest trajectory ("old", start_ts=10.0)!
    engine.step()
    active_rids = [b.rollout_id for b in engine.scheduler._active_branches.values()]
    assert active_rids == ["r-old"]

    resps = _drain_engine(engine)
    by_id = {r.req_id: r for r in resps}
    assert set(by_id.keys()) == {"old", "mid-g4", "young"}

    # Greedy old request must have sampling_logprobs == 0.0 and non-None model_logprobs < 0.
    old_b = by_id["old"].branches[0]
    assert len(old_b.output_token_ids) == 3
    assert old_b.finish_reason == FinishReason.LENGTH
    assert old_b.sampling_logprobs == [0.0, 0.0, 0.0]
    assert old_b.model_logprobs is not None and all(x < 0.0 for x in old_b.model_logprobs)

    # n=4 mid request produces 4 branches with 4 tokens each and valid spans.
    mid_resp = by_id["mid-g4"]
    assert len(mid_resp.branches) == 4
    for bi, br in enumerate(mid_resp.branches):
        assert br.rollout_id == f"r-m{bi}"
        assert len(br.output_token_ids) == 4
        assert br.finish_reason == FinishReason.LENGTH
        assert br.model_logprobs is not None and len(br.model_logprobs) == 4
        assert len(br.token_versions) == 1 and br.token_versions[0].length == 4

    assert engine.last_step_id > 0
    engine.prefix_tree.clear_all_unlocked()
    engine.state_pool.verify_integrity()
    for pk in engine.state_pool.pool_keys:
        assert engine.state_pool.free_page_count(pk) == engine.state_pool.get_pool_meta(pk).num_pages


def test_decode_batch_second_branch_oom_rollback_and_single_seq_error() -> None:
    """Must-have test 1: branch A reserves, branch B OOMs -> abort A, preempt young B, finish A;
    plus single-sequence exceeds-capacity returns ERROR without infinite retry.
    """
    cfg = _make_dory_config(sliding_window=32)
    model = _init_dory(cfg, dtype=torch.float32, seed=802)

    # Page size=4, capacity=3 pages per pool (12 tokens total across ALL sequences):
    # - Prefill seq A (len=4 -> 1 page) and seq B (len=4 -> 1 page) -> 2 pages used, 1 free.
    # - Decode step 1: both A and B need a 2nd page (pos=4 crosses page boundary!):
    #   A takes the 3rd page (reserved_len=5), B hits OutOfPagesError!
    #   Scheduler must abort A's reservation, preempt younger B, then let A succeed cleanly!
    engine = RolloutEngineCore(
        model=model,
        config=EngineConfig(
            page_size=4,
            num_pages_per_pool=3,
            max_prefill_batch_size=4,
            max_decode_batch_size=4,
            oom_preempt_mode=PauseMode.PREEMPT_RETURN,
            ops_backend="triton",
            attention_backend="triton",
        ),
        device=torch.device("cuda"),
        dtype=torch.float32,
    )

    engine.submit(
        GenerateReq(
            req_id="old-A",
            rollout_ids=["rA"],
            token_ids=[1, 2, 3, 4],  # 1 full page
            n=1,
            rollout_start_ts=10.0,
            loop_budget=2,
            sampling_params=SamplingParams(max_new_tokens=3, temperature=0.0),
        )
    )
    engine.submit(
        GenerateReq(
            req_id="young-B",
            rollout_ids=["rB"],
            token_ids=[5, 6, 7, 8],  # 1 full page
            n=1,
            rollout_start_ts=200.0,
            loop_budget=2,
            sampling_params=SamplingParams(max_new_tokens=3, temperature=0.0),
        )
    )

    resps = _drain_engine(engine)
    by_id = {r.req_id: r for r in resps}
    assert by_id["young-B"].branches[0].finish_reason == FinishReason.PREEMPTED
    assert len(by_id["young-B"].branches[0].output_token_ids) == 1
    assert by_id["old-A"].branches[0].finish_reason == FinishReason.LENGTH
    assert len(by_id["old-A"].branches[0].output_token_ids) == 3

    # Clear cached tree before testing single-sequence exceeds-capacity ERROR.
    engine.prefix_tree.clear_all_unlocked()

    # Case 2a: Single Prefill prompt length 14 > capacity 12 (3 pages * 4) -> immediate ERROR!
    engine.submit(
        GenerateReq(
            req_id="too-long-prefill",
            rollout_ids=["r-big-p"],
            token_ids=list(range(1, 15)),
            n=1,
            rollout_start_ts=1.0,
            loop_budget=2,
            sampling_params=SamplingParams(max_new_tokens=2, temperature=0.0),
        )
    )
    err_prefill = _drain_engine(engine)
    assert len(err_prefill) == 1
    assert err_prefill[0].req_id == "too-long-prefill"
    assert err_prefill[0].branches[0].finish_reason == FinishReason.ERROR
    assert err_prefill[0].error_msg is not None

    # Case 2b: Single Decode sequence starts at 10 tokens (3 pages) and tries to cross 12 -> ERROR!
    engine.prefix_tree.clear_all_unlocked()
    engine.submit(
        GenerateReq(
            req_id="too-long-decode",
            rollout_ids=["r-big-d"],
            token_ids=list(range(1, 11)),  # 10 tokens -> 3 pages (full capacity)
            n=1,
            rollout_start_ts=2.0,
            loop_budget=2,
            sampling_params=SamplingParams(max_new_tokens=6, temperature=0.0),
        )
    )
    err_decode = _drain_engine(engine)
    assert len(err_decode) == 1
    assert err_decode[0].req_id == "too-long-decode"
    assert err_decode[0].branches[0].finish_reason == FinishReason.ERROR
    assert err_decode[0].error_msg is not None

    engine.prefix_tree.clear_all_unlocked()
    engine.state_pool.verify_integrity()
    for pk in engine.state_pool.pool_keys:
        assert engine.state_pool.free_page_count(pk) == engine.state_pool.get_pool_meta(pk).num_pages


def test_weight_update_incomplete_shard_and_mid_copy_failure_forbids_resume() -> None:
    """Must-have test 2:
    (a) Missing K/V shard or bad key caught in Phase 1 with ZERO GPU mutation; RESUME(v1) rejected.
    (b) Simulated Phase 2 mid-copy GPU failure (after Q written) transitions to UNHEALTHY;
        subsequent RESUME(v0) and RESUME(v1) are BOTH rejected!
    """
    cfg = _make_dory_config(sliding_window=16)
    model_v0 = _init_dory(cfg, dtype=torch.bfloat16, seed=803)
    model_v1 = _init_dory(cfg, dtype=torch.bfloat16, seed=804)
    v1_unstacked = _export_unstacked_hf_weights(model_v1)

    engine = RolloutEngineCore(
        model=model_v0,
        config=EngineConfig(page_size=4, num_pages_per_pool=16),
        device=torch.device("cuda"),
        dtype=torch.bfloat16,
    )
    v0_snapshot = {k: p.detach().clone() for k, p in model_v0.named_parameters()}

    ack_pause, _ = engine.pause(PauseCmd(cmd_id="p1"))
    assert ack_pause.ok and ack_pause.state == ReplicaState.PAUSING

    # (a) Drop k_proj and v_proj of layer 0 (Q-only shard!) -> must fail Phase 1 cleanly!
    incomplete_shards = [
        (name, w)
        for name, w in v1_unstacked
        if name not in (
            "backbone.layers.0.mixer.k_proj.weight",
            "backbone.layers.0.mixer.v_proj.weight",
        )
    ]
    ack_bad_shard = engine.update_weights(
        UpdateWeightsCmd(cmd_id="u-bad1", target_policy_version=1, source_uri="mem://bad"),
        weights=incomplete_shards,
    )
    assert not ack_bad_shard.ok
    assert ack_bad_shard.state == ReplicaState.PAUSING
    assert ack_bad_shard.policy_version == 0
    assert ack_bad_shard.error_msg is not None and "Incomplete shards" in ack_bad_shard.error_msg

    # Verify ZERO GPU bytes were modified (even Q of layer 0 is still exact v0!).
    for name, param in model_v0.named_parameters():
        assert torch.equal(param.detach(), v0_snapshot[name]), f"Param {name} mutated on Phase 1 failure!"

    # Also test Q followed by an unknown parameter name -> still ZERO GPU bytes mutated!
    bad_key_stream = v1_unstacked[:2] + [("backbone.illegal_key.weight", torch.zeros(1))]
    ack_bad_key = engine.update_weights(
        UpdateWeightsCmd(cmd_id="u-bad2", target_policy_version=1, source_uri="mem://bad2"),
        weights=bad_key_stream,
    )
    assert not ack_bad_key.ok and ack_bad_key.state == ReplicaState.PAUSING
    for name, param in model_v0.named_parameters():
        assert torch.equal(param.detach(), v0_snapshot[name])

    # RESUME(v1) MUST be rejected because committed version is still 0!
    ack_res_wrong = engine.resume(ResumeCmd(cmd_id="r-wrong", new_policy_version=1))
    assert not ack_res_wrong.ok
    assert engine.state == ReplicaState.PAUSING

    # (b) Simulate Phase 2 mid-copy GPU failure: write first tensor (Q), then crash on second (K)!
    orig_copy = model_v0._copy_staged_weights

    def _failing_half_copy(staged):
        # Actually mutate the first parameter in-place on GPU, then simulate device copy error.
        _, param0, sl0, w0 = staged[0]
        src0 = w0.to(device=param0.device, dtype=param0.dtype)
        if sl0 is None:
            param0.data.copy_(src0)
        else:
            param0.data[sl0].copy_(src0)
        raise RuntimeError("Simulated CUDA memcpy failure on 2nd shard")

    model_v0._copy_staged_weights = _failing_half_copy  # type: ignore[method-assign]
    try:
        ack_corrupt = engine.update_weights(
            UpdateWeightsCmd(cmd_id="u-crash", target_policy_version=1, source_uri="mem://crash"),
            weights=v1_unstacked,
        )
    finally:
        model_v0._copy_staged_weights = orig_copy  # type: ignore[method-assign]

    assert not ack_corrupt.ok
    assert ack_corrupt.state == ReplicaState.UNHEALTHY
    assert engine.state == ReplicaState.UNHEALTHY
    assert engine.weights_corrupted is True

    # BOTH RESUME(0) and RESUME(1) MUST be strictly rejected!
    assert not engine.resume(ResumeCmd(cmd_id="r0", new_policy_version=0)).ok
    assert not engine.resume(ResumeCmd(cmd_id="r1", new_policy_version=1)).ok
    assert engine.state == ReplicaState.UNHEALTHY

    # HealthCmd reports UNHEALTHY and submit() is forbidden!
    ack_health, _ = engine.handle_control_cmd(HealthCmd(cmd_id="h1"))
    assert not ack_health.ok
    assert ack_health.state == ReplicaState.UNHEALTHY
    assert ack_health.health is not None and ack_health.health.state == ReplicaState.UNHEALTHY
    with pytest.raises(RuntimeError, match="UNHEALTHY"):
        engine.submit(
            GenerateReq(
                req_id="blocked",
                rollout_ids=["rb"],
                token_ids=[1, 2],
                sampling_params=SamplingParams(max_new_tokens=1),
            )
        )


def test_n4_mid_pause_with_partial_finished_and_single_survivor_lease() -> None:
    """Must-have test 3:
    (a) n=4 where one branch hits STOP early (frees its GPU pages immediately), remaining 3
        hit PAUSE(PREEMPT_RETURN) -> single GenerateResp carries STOP + PREEMPTED accurately.
    (b) n=3 where 2 branches STOP on token 0 -> single-survivor fast path updates rollout_id
        on StatePool so tree lease is attached to the surviving rollout_id!
    """
    cfg = _make_dory_config(sliding_window=32)
    model = _init_dory(cfg, dtype=torch.float32, seed=805)

    # First probe the exact first 2 tokens sampled by n=4 with seeds [10, 11, 12, 13].
    probe_engine = RolloutEngineCore(
        model=model,
        config=EngineConfig(page_size=4, num_pages_per_pool=64),
        device=torch.device("cuda"),
        dtype=torch.float32,
    )
    prompt = [2, 4, 6, 8, 10, 12]
    seeds = [10, 11, 12, 13]
    probe_engine.submit(
        GenerateReq(
            req_id="probe",
            rollout_ids=["p0", "p1", "p2", "p3"],
            token_ids=prompt,
            n=4,
            sampling_params=SamplingParams(max_new_tokens=5, temperature=1.0, seeds=seeds),
        )
    )
    probe_resp = _drain_engine(probe_engine)[0]
    # Pick a stop token that branch 0 hits at step 1 (output_token_ids[1]) and not all others hit on step 0.
    stop_tok = probe_resp.branches[0].output_token_ids[1]

    # Now run real test with stop_tok configured and PAUSE after 2 steps (Prefill + 1 Decode).
    engine = RolloutEngineCore(
        model=model,
        config=EngineConfig(page_size=4, num_pages_per_pool=64, keep_lease_on_finish=True),
        device=torch.device("cuda"),
        dtype=torch.float32,
    )
    engine.submit(
        GenerateReq(
            req_id="n4-mixed",
            rollout_ids=["r0", "r1", "r2", "r3"],
            token_ids=prompt,
            n=4,
            group_id="g-mix",
            rollout_start_ts=50.0,
            sampling_params=SamplingParams(
                max_new_tokens=6,
                temperature=1.0,
                seeds=seeds,
                stop_token_ids=[stop_tok],
            ),
        )
    )
    # Step 1: Prefill (samples token 0 for all 4 branches, forks active survivors).
    resps_s1 = engine.step()
    assert resps_s1 == []
    # Step 2: Decode 1 (branch 0 hits stop_tok and immediately releases its GPU pages!).
    resps_s2 = engine.step()
    assert resps_s2 == []
    tracker = engine.scheduler._requests["n4-mixed"]
    assert 0 in tracker.completed_branches
    assert tracker.completed_branches[0].finish_reason == FinishReason.STOP
    assert engine.scheduler.num_running_branches < 4

    # PAUSE(PREEMPT_RETURN) preempts remaining active branches and emits the complete n=4 response!
    ack_p, preempted = engine.pause(PauseCmd(cmd_id="p-n4", mode=PauseMode.PREEMPT_RETURN))
    assert ack_p.ok
    assert engine.scheduler.num_running_branches == 0
    assert len(preempted) == 1
    resp = preempted[0]
    assert resp.req_id == "n4-mixed"
    assert len(resp.branches) == 4
    assert resp.branches[0].finish_reason == FinishReason.STOP
    assert resp.branches[0].output_token_ids[-1] == stop_tok
    preempted_branches = [b for b in resp.branches if b.finish_reason == FinishReason.PREEMPTED]
    assert len(preempted_branches) >= 1
    for b in resp.branches:
        assert sum(s.length for s in b.token_versions) == len(b.output_token_ids)

    engine.prefix_tree.clear_all_unlocked()
    engine.state_pool.verify_integrity()

    # (b) Single-survivor fast path: choose stop_token_ids so ONLY branch 1 survives token 0!
    assert engine.resume(ResumeCmd(cmd_id="res-b", new_policy_version=0)).ok
    tok0_per_branch = [probe_resp.branches[i].output_token_ids[0] for i in range(4)]
    # Find 3 branches where branch 1's first token differs from the other two.
    surv_cand = None
    for a in range(4):
        for b in range(4):
            for c in range(4):
                if len({a, b, c}) == 3 and tok0_per_branch[b] not in (
                    tok0_per_branch[a],
                    tok0_per_branch[c],
                ):
                    surv_cand = (a, b, c)
                    break
            if surv_cand:
                break
        if surv_cand:
            break
    assert surv_cand is not None, "Expected distinct first tokens among 4 seeds"
    ia, ib, ic = surv_cand

    engine.submit(
        GenerateReq(
            req_id="single-surv",
            rollout_ids=["r-stop-a", "r-survive-b", "r-stop-c"],
            token_ids=prompt,
            n=3,
            rollout_start_ts=77.0,
            sampling_params=SamplingParams(
                max_new_tokens=3,
                temperature=1.0,
                seeds=[seeds[ia], seeds[ib], seeds[ic]],
                stop_token_ids=[tok0_per_branch[ia], tok0_per_branch[ic]],
            ),
        )
    )
    # After Prefill, ONLY branch 1 ("r-survive-b") remains active via single-survivor fast path!
    engine.step()
    assert engine.scheduler.num_running_branches == 1
    only_sid = next(iter(engine.scheduler._active_branches.keys()))
    assert engine.state_pool.get_active_seq(only_sid).rollout_id == "r-survive-b"

    surv_resps = _drain_engine(engine)
    assert len(surv_resps) == 1
    assert surv_resps[0].branches[0].finish_reason == FinishReason.STOP
    assert surv_resps[0].branches[1].finish_reason == FinishReason.LENGTH
    assert surv_resps[0].branches[2].finish_reason == FinishReason.STOP

    # Verify the tree lease was attached to "r-survive-b" (NOT "r-stop-a")!
    all_leased_rids: set[str] = set()
    for root in engine.prefix_tree._roots.values():
        stack = list(root.children.values())
        while stack:
            node = stack.pop()
            all_leased_rids.update(node.leases.keys())
            stack.extend(node.children.values())
    assert "r-survive-b" in all_leased_rids
    assert "r-stop-a" not in all_leased_rids

    engine.prefix_tree.clear_all_unlocked()
    engine.state_pool.verify_integrity()


def test_partial_rollout_preempt_return_and_multi_branch_retract_resume() -> None:
    """Criteria 3 & 4: PREEMPT_RETURN + inplace v0->v1 + resume, and n=4 multi-branch RETRACT_RESUME."""
    cfg = _make_dory_config(sliding_window=32)
    model_v0 = _init_dory(cfg, dtype=torch.bfloat16, seed=806)
    model_v1 = _init_dory(cfg, dtype=torch.bfloat16, seed=807)
    v1_unstacked = _export_unstacked_hf_weights(model_v1)

    engine = RolloutEngineCore(
        model=model_v0,
        config=EngineConfig(page_size=4, num_pages_per_pool=64),
        device=torch.device("cuda"),
        dtype=torch.bfloat16,
    )
    ptrs_v0 = {k: p.data_ptr() for k, p in model_v0.named_parameters()}
    prompt = [3, 6, 9, 12, 15]

    # Part A: PREEMPT_RETURN -> inplace v0->v1 -> stitched continuation under v1.
    engine.submit(
        GenerateReq(
            req_id="pr-1",
            rollout_ids=["r-pr"],
            token_ids=prompt,
            n=1,
            rollout_start_ts=10.0,
            sampling_params=SamplingParams(max_new_tokens=6, temperature=0.8, seeds=[55]),
        )
    )
    for _ in range(3):  # Prefill + 2 Decode -> 3 generated tokens under v0
        assert engine.step() == []

    ack_p, preempted = engine.pause(PauseCmd(cmd_id="p-pr", mode=PauseMode.PREEMPT_RETURN))
    assert ack_p.ok and len(preempted) == 1
    part_b = preempted[0].branches[0]
    assert part_b.finish_reason == FinishReason.PREEMPTED
    assert len(part_b.output_token_ids) == 3
    assert len(part_b.token_versions) == 1
    assert part_b.token_versions[0].policy_version == 0
    assert part_b.token_versions[0].length == 3

    ack_u = engine.update_weights(
        UpdateWeightsCmd(cmd_id="u1", target_policy_version=1, source_uri="mem://v1"),
        weights=v1_unstacked,
    )
    assert ack_u.ok and ack_u.policy_version == 1
    assert {k: p.data_ptr() for k, p in model_v0.named_parameters()} == ptrs_v0
    # Stale v0 KV pages must all have been evicted immediately!
    for pk in engine.state_pool.pool_keys:
        assert engine.state_pool.free_page_count(pk) == engine.state_pool.get_pool_meta(pk).num_pages

    assert engine.resume(ResumeCmd(cmd_id="r1", new_policy_version=1)).ok

    # Upstream stitches partial tokens back onto prompt and continues 3 more tokens under v1.
    engine.submit(
        GenerateReq(
            req_id="pr-1-cont",
            rollout_ids=["r-pr"],
            token_ids=prompt + part_b.output_token_ids,
            n=1,
            rollout_start_ts=10.0,
            sampling_params=SamplingParams(max_new_tokens=3, temperature=0.8, seeds=[56]),
        )
    )
    cont_resp = _drain_engine(engine)[0]
    cont_b = cont_resp.branches[0]
    assert cont_b.finish_reason == FinishReason.LENGTH
    assert len(cont_b.output_token_ids) == 3
    assert len(cont_b.token_versions) == 1
    assert cont_b.token_versions[0].policy_version == 1
    assert cont_b.token_versions[0].length == 3

    # Part B: n=4 multi-branch RETRACT_RESUME across v1 -> v2 weight update!
    model_v2 = _init_dory(cfg, dtype=torch.bfloat16, seed=808)
    v2_unstacked = _export_unstacked_hf_weights(model_v2)

    engine.submit(
        GenerateReq(
            req_id="retract-n4",
            rollout_ids=["rt0", "rt1", "rt2", "rt3"],
            token_ids=prompt,
            n=4,
            group_id="g-rt",
            rollout_start_ts=20.0,
            sampling_params=SamplingParams(
                max_new_tokens=5, temperature=1.0, seeds=[201, 202, 203, 204]
            ),
        )
    )
    # Run 2 steps under v1 (each of the 4 branches generates 2 tokens).
    assert engine.step() == []
    assert engine.step() == []
    assert engine.scheduler.num_running_branches == 4

    ack_p2, emitted_rt = engine.pause(
        PauseCmd(cmd_id="p-rt", mode=PauseMode.RETRACT_RESUME)
    )
    assert ack_p2.ok and emitted_rt == []
    assert engine.scheduler.num_running_branches == 0
    assert engine.scheduler.num_waiting == 4  # All 4 branches frozen individually by branch_index!

    assert engine.update_weights(
        UpdateWeightsCmd(cmd_id="u2", target_policy_version=2, source_uri="mem://v2"),
        weights=v2_unstacked,
    ).ok
    assert engine.resume(ResumeCmd(cmd_id="r2", new_policy_version=2)).ok

    rt_resps = _drain_engine(engine)
    assert len(rt_resps) == 1
    rt_resp = rt_resps[0]
    assert rt_resp.req_id == "retract-n4"
    assert len(rt_resp.branches) == 4
    for bi, br in enumerate(rt_resp.branches):
        assert br.rollout_id == f"rt{bi}"
        assert br.finish_reason == FinishReason.LENGTH
        assert len(br.output_token_ids) == 5
        assert len(br.token_versions) == 2
        assert br.token_versions[0].policy_version == 1
        assert br.token_versions[0].length == 2
        assert br.token_versions[1].policy_version == 2
        assert br.token_versions[1].start_offset == 2
        assert br.token_versions[1].length == 3

    engine.prefix_tree.clear_all_unlocked()
    engine.state_pool.verify_integrity()
    for pk in engine.state_pool.pool_keys:
        assert engine.state_pool.free_page_count(pk) == engine.state_pool.get_pool_meta(pk).num_pages


def test_dual_zmq_channels_pause_ack_ordering_update_weights_and_health(
    tmp_path: Path,
) -> None:
    """Criterion 6: dual ZMQ ROUTER sockets (Data + Control), PAUSE ACK ordering, online update_weights, HealthCmd."""
    cfg = _make_dory_config(sliding_window=32)
    model_v0 = _init_dory(cfg, dtype=torch.bfloat16, seed=809)
    model_v1 = _init_dory(cfg, dtype=torch.bfloat16, seed=810)
    weight_store = {"mem://v1": _export_unstacked_hf_weights(model_v1)}

    engine = RolloutEngineCore(
        model=model_v0,
        config=EngineConfig(replica_id="zmq-rep-0", page_size=4, num_pages_per_pool=64),
        device=torch.device("cuda"),
        dtype=torch.bfloat16,
        weight_loader=lambda uri: weight_store[uri],
    )

    data_addr = f"ipc://{tmp_path / 'data.sock'}"
    ctrl_addr = f"ipc://{tmp_path / 'ctrl.sock'}"
    stop_event = threading.Event()
    ready_event = threading.Event()

    server_thread = threading.Thread(
        target=engine.run_zmq_loop,
        kwargs={
            "data_bind_addr": data_addr,
            "control_bind_addr": ctrl_addr,
            "stop_event": stop_event,
            "ready_event": ready_event,
            "poll_timeout_ms": 2,
        },
        daemon=True,
    )
    server_thread.start()
    assert ready_event.wait(timeout=5.0)

    ctx = zmq.Context()
    data_client = ctx.socket(zmq.DEALER)
    ctrl_client = ctx.socket(zmq.REQ)
    data_client.setsockopt(zmq.LINGER, 0)
    ctrl_client.setsockopt(zmq.LINGER, 0)
    data_client.setsockopt(zmq.RCVTIMEO, 5000)
    ctrl_client.setsockopt(zmq.RCVTIMEO, 5000)
    data_client.connect(data_addr)
    ctrl_client.connect(ctrl_addr)

    def _send_ctrl(cmd) -> ControlAck:
        ctrl_client.send(msgspec.msgpack.encode(cmd))
        return msgspec.msgpack.decode(ctrl_client.recv(), type=ControlAck)

    try:
        # 1. HealthCmd before any request.
        h0 = _send_ctrl(HealthCmd(cmd_id="h0"))
        assert h0.ok and h0.state == ReplicaState.READY
        assert h0.health is not None and h0.health.last_step_id == 0

        # 2. Submit a long request over Data ZMQ; wait until at least 2 GPU steps have run.
        long_req = GenerateReq(
            req_id="zmq-long",
            rollout_ids=["rz-0"],
            token_ids=[1, 2, 3, 4, 5, 6],
            n=1,
            sampling_params=SamplingParams(max_new_tokens=40, temperature=0.8, seeds=[77]),
        )
        data_client.send(msgspec.msgpack.encode(long_req))

        deadline = time.monotonic() + 5.0
        step_seen = 0
        while time.monotonic() < deadline:
            h_mid = _send_ctrl(HealthCmd(cmd_id="h-mid"))
            assert h_mid.health is not None
            step_seen = h_mid.health.last_step_id
            if step_seen >= 2:
                break
            time.sleep(0.005)
        assert step_seen >= 2

        # 3. Send PAUSE(PREEMPT_RETURN) over Control ZMQ -> ACK guarantees PREEMPTED frame
        # is already queued onto Data ZMQ!
        p_ack = _send_ctrl(PauseCmd(cmd_id="p-zmq", mode=PauseMode.PREEMPT_RETURN))
        assert p_ack.ok and p_ack.state == ReplicaState.PAUSING

        resp_preempt = msgspec.msgpack.decode(data_client.recv(), type=GenerateResp)
        assert resp_preempt.req_id == "zmq-long"
        b_pre = resp_preempt.branches[0]
        assert b_pre.finish_reason == FinishReason.PREEMPTED
        assert 1 <= len(b_pre.output_token_ids) < 40

        # 4. Update weights online via source_uri + RESUME(v1).
        u_ack = _send_ctrl(
            UpdateWeightsCmd(cmd_id="u-zmq", target_policy_version=1, source_uri="mem://v1")
        )
        assert u_ack.ok and u_ack.policy_version == 1

        r_ack = _send_ctrl(ResumeCmd(cmd_id="r-zmq", new_policy_version=1))
        assert r_ack.ok and r_ack.state == ReplicaState.READY and r_ack.policy_version == 1

        # 5. Send continuation request over Data ZMQ under v1.
        cont_req = GenerateReq(
            req_id="zmq-cont",
            rollout_ids=["rz-0"],
            token_ids=long_req.token_ids + b_pre.output_token_ids,
            n=1,
            sampling_params=SamplingParams(max_new_tokens=3, temperature=0.0),
        )
        data_client.send(msgspec.msgpack.encode(cont_req))
        resp_cont = msgspec.msgpack.decode(data_client.recv(), type=GenerateResp)
        assert resp_cont.req_id == "zmq-cont"
        assert resp_cont.branches[0].finish_reason == FinishReason.LENGTH
        assert len(resp_cont.branches[0].output_token_ids) == 3
        assert resp_cont.branches[0].token_versions[0].policy_version == 1

        h_end = _send_ctrl(HealthCmd(cmd_id="h-end"))
        assert h_end.health is not None and h_end.health.last_step_id > step_seen
    finally:
        stop_event.set()
        server_thread.join(timeout=5.0)
        data_client.close()
        ctrl_client.close()
        ctx.term()

    assert not server_thread.is_alive()
    engine.prefix_tree.clear_all_unlocked()
    engine.state_pool.verify_integrity()


def test_regression_same_version_weight_update_rejected_and_cmd_id_idempotent() -> None:
    """Regression 1: strictly increasing policy_version prevents mixing new weights with old KV;
    retried UpdateWeightsCmd with the same cmd_id replays cached ACK without rewriting weights.
    """
    cfg = _make_dory_config(sliding_window=32)
    model_v0 = _init_dory(cfg, dtype=torch.float32, seed=820)
    model_v7_a = _init_dory(cfg, dtype=torch.float32, seed=821)
    model_v7_b = _init_dory(cfg, dtype=torch.float32, seed=822)
    w_a = _export_unstacked_hf_weights(model_v7_a)
    w_b = _export_unstacked_hf_weights(model_v7_b)

    engine = RolloutEngineCore(
        model=model_v0,
        config=EngineConfig(page_size=4, num_pages_per_pool=32),
        device=torch.device("cuda"),
        dtype=torch.float32,
    )
    prompt = [2, 5, 8, 11, 14, 17]

    # Advance v0 -> v7 with weights A and cache the 6-token prompt under v7.
    assert engine.pause(PauseCmd(cmd_id="p0"))[0].ok
    ack_u7 = engine.update_weights(
        UpdateWeightsCmd(cmd_id="u-7", target_policy_version=7, source_uri="mem://a"),
        weights=w_a,
    )
    assert ack_u7.ok and ack_u7.policy_version == 7
    assert engine.resume(ResumeCmd(cmd_id="r7", new_policy_version=7)).ok

    engine.submit(
        GenerateReq(
            req_id="v7-run",
            rollout_ids=["r7"],
            token_ids=prompt,
            n=1,
            sampling_params=SamplingParams(max_new_tokens=1, temperature=0.0),
        )
    )
    tok_a = _drain_engine(engine)[0].branches[0].output_token_ids[0]

    # Pause and attempt to overwrite version 7 again with different weights B -> MUST be rejected!
    assert engine.pause(PauseCmd(cmd_id="p7"))[0].ok
    snap_a = {k: p.detach().clone() for k, p in model_v0.named_parameters()}
    ack_dup_ver = engine.update_weights(
        UpdateWeightsCmd(cmd_id="u-7-overwrite", target_policy_version=7, source_uri="mem://b"),
        weights=w_b,
    )
    assert not ack_dup_ver.ok and ack_dup_ver.policy_version == 7
    for k, p in model_v0.named_parameters():
        assert torch.equal(p.detach(), snap_a[k])

    # Idempotent retry of original cmd_id="u-7" replays original ACK without touching weights!
    def _must_not_be_called(uri: str):
        raise AssertionError(f"weight_loader should not be called on idempotent replay: {uri}")

    engine.weight_loader = _must_not_be_called
    ack_replay = engine.update_weights(
        UpdateWeightsCmd(cmd_id="u-7", target_policy_version=7, source_uri="mem://a")
    )
    assert ack_replay == ack_u7

    # Reusing cmd_id="u-7" for a DIFFERENT version must fail.
    assert not engine.update_weights(
        UpdateWeightsCmd(cmd_id="u-7", target_policy_version=8, source_uri="mem://b"),
        weights=w_b,
    ).ok

    # Strictly newer version 8 succeeds, flushes stale v7 KV, and matches a cold run of weights B!
    assert engine.update_weights(
        UpdateWeightsCmd(cmd_id="u-8", target_policy_version=8, source_uri="mem://b"),
        weights=w_b,
    ).ok
    assert engine.resume(ResumeCmd(cmd_id="r8", new_policy_version=8)).ok
    engine.submit(
        GenerateReq(
            req_id="v8-run",
            rollout_ids=["r8"],
            token_ids=prompt,
            n=1,
            sampling_params=SamplingParams(max_new_tokens=1, temperature=0.0),
        )
    )
    tok_b_engine = _drain_engine(engine)[0].branches[0].output_token_ids[0]

    cold_engine = RolloutEngineCore(
        model=model_v7_b,
        config=EngineConfig(page_size=4, num_pages_per_pool=32, initial_policy_version=8),
        device=torch.device("cuda"),
        dtype=torch.float32,
    )
    cold_engine.submit(
        GenerateReq(
            req_id="cold-b",
            rollout_ids=["rc"],
            token_ids=prompt,
            n=1,
            sampling_params=SamplingParams(max_new_tokens=1, temperature=0.0),
        )
    )
    tok_b_cold = _drain_engine(cold_engine)[0].branches[0].output_token_ids[0]
    assert tok_b_engine == tok_b_cold
    assert tok_a >= 0  # sanity check

    engine.prefix_tree.clear_all_unlocked()
    engine.state_pool.verify_integrity()


def test_regression_zmq_duplicate_req_id_preserves_original_client_route(
    tmp_path: Path,
) -> None:
    """Regression 2: duplicate req_id from client 2 returns error to client 2 without breaking client 1."""
    cfg = _make_dory_config(sliding_window=32)
    model = _init_dory(cfg, dtype=torch.bfloat16, seed=823)
    engine = RolloutEngineCore(
        model=model,
        config=EngineConfig(replica_id="zmq-dup", page_size=4, num_pages_per_pool=64),
        device=torch.device("cuda"),
        dtype=torch.bfloat16,
    )

    data_addr = f"ipc://{tmp_path / 'dup_data.sock'}"
    ctrl_addr = f"ipc://{tmp_path / 'dup_ctrl.sock'}"
    stop_event = threading.Event()
    ready_event = threading.Event()

    server = threading.Thread(
        target=engine.run_zmq_loop,
        kwargs={
            "data_bind_addr": data_addr,
            "control_bind_addr": ctrl_addr,
            "stop_event": stop_event,
            "ready_event": ready_event,
            "poll_timeout_ms": 2,
        },
        daemon=True,
    )
    server.start()
    assert ready_event.wait(timeout=5.0)

    ctx = zmq.Context()
    c1 = ctx.socket(zmq.DEALER)
    c2 = ctx.socket(zmq.DEALER)
    ctrl = ctx.socket(zmq.REQ)
    for sock in (c1, c2, ctrl):
        sock.setsockopt(zmq.LINGER, 0)
        sock.setsockopt(zmq.RCVTIMEO, 5000)
    c1.connect(data_addr)
    c2.connect(data_addr)
    ctrl.connect(ctrl_addr)

    try:
        req1 = GenerateReq(
            req_id="shared-id",
            rollout_ids=["r1"],
            token_ids=[1, 2, 3, 4, 5],
            n=1,
            sampling_params=SamplingParams(max_new_tokens=20, temperature=0.0),
        )
        c1.send(msgspec.msgpack.encode(req1))

        # Wait until client 1's request is actively running in the engine.
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            ctrl.send(msgspec.msgpack.encode(HealthCmd(cmd_id="h-dup")))
            ack = msgspec.msgpack.decode(ctrl.recv(), type=ControlAck)
            if ack.health is not None and ack.health.running_reqs >= 1:
                break
            time.sleep(0.002)

        # Client 2 submits a duplicate req_id while client 1 is still running.
        req2_dup = GenerateReq(
            req_id="shared-id",
            rollout_ids=["r2"],
            token_ids=[6, 7, 8],
            n=1,
            sampling_params=SamplingParams(max_new_tokens=3, temperature=0.0),
        )
        c2.send(msgspec.msgpack.encode(req2_dup))

        resp2 = msgspec.msgpack.decode(c2.recv(), type=GenerateResp)
        assert resp2.req_id == "shared-id"
        assert resp2.error_msg is not None and "Duplicate req_id" in resp2.error_msg
        assert resp2.branches == []

        # Client 1 MUST still receive its complete 20-token response without timing out!
        resp1 = msgspec.msgpack.decode(c1.recv(), type=GenerateResp)
        assert resp1.req_id == "shared-id"
        assert resp1.error_msg is None
        assert len(resp1.branches) == 1
        assert resp1.branches[0].finish_reason == FinishReason.LENGTH
        assert len(resp1.branches[0].output_token_ids) == 20
    finally:
        stop_event.set()
        server.join(timeout=5.0)
        for sock in (c1, c2, ctrl):
            sock.close()
        ctx.term()

    assert not server.is_alive()
    engine.prefix_tree.clear_all_unlocked()
    engine.state_pool.verify_integrity()


def test_regression_oob_token_rejected_upfront_and_forward_error_cleans_kv() -> None:
    """Regression 3: out-of-range token_ids rejected at enqueue; forward errors release all KV pages."""
    cfg = _make_dory_config(sliding_window=16)
    model = _init_dory(cfg, dtype=torch.float32, seed=824)
    engine = RolloutEngineCore(
        model=model,
        config=EngineConfig(page_size=4, num_pages_per_pool=16),
        device=torch.device("cuda"),
        dtype=torch.float32,
    )

    # (a) Out-of-range token IDs (== vocab_size and < 0) rejected upfront before touching KV.
    for bad_toks in ([1, cfg.vocab_size], [-1, 2]):
        with pytest.raises(ValueError, match="out of valid range"):
            engine.submit(
                GenerateReq(
                    req_id="oob",
                    rollout_ids=["r-oob"],
                    token_ids=bad_toks,
                    sampling_params=SamplingParams(max_new_tokens=2),
                )
            )
    assert engine.scheduler.num_waiting == 0
    assert engine.scheduler.num_running_branches == 0
    for pk in engine.state_pool.pool_keys:
        assert engine.state_pool.free_page_count(pk) == engine.state_pool.get_pool_meta(pk).num_pages

    # (b) Synthetic exception during Prefill forward releases all staged KV pages cleanly.
    orig_forward = engine.runner.forward

    def _boom_forward(*args, **kwargs):
        raise RuntimeError("Simulated GPU forward crash")

    engine.submit(
        GenerateReq(
            req_id="prefill-crash",
            rollout_ids=["r-pc"],
            token_ids=[1, 2, 3, 4, 5],
            sampling_params=SamplingParams(max_new_tokens=3),
        )
    )
    engine.runner.forward = _boom_forward  # type: ignore[method-assign]
    try:
        with pytest.raises(RuntimeError, match="Simulated GPU forward crash"):
            engine.step()
    finally:
        engine.runner.forward = orig_forward  # type: ignore[method-assign]

    assert engine.scheduler.num_waiting == 0
    assert engine.scheduler.num_running_branches == 0
    assert engine.scheduler.num_active_requests == 0
    engine.state_pool.verify_integrity()
    for pk in engine.state_pool.pool_keys:
        assert engine.state_pool.free_page_count(pk) == engine.state_pool.get_pool_meta(pk).num_pages

    # (c) Synthetic exception during Decode forward reverts reservations cleanly so seq can finish!
    engine.submit(
        GenerateReq(
            req_id="decode-crash",
            rollout_ids=["r-dc"],
            token_ids=[1, 2, 3, 4],
            sampling_params=SamplingParams(max_new_tokens=3, temperature=0.0),
        )
    )
    # Step 1 (Prefill) succeeds cleanly.
    assert engine.step() == []
    assert engine.scheduler.num_running_branches == 1

    # Step 2 (Decode) fails mid-forward -> must revert reservation back to committed_len == 4.
    engine.runner.forward = _boom_forward  # type: ignore[method-assign]
    try:
        with pytest.raises(RuntimeError, match="Simulated GPU forward crash"):
            engine.step()
    finally:
        engine.runner.forward = orig_forward  # type: ignore[method-assign]

    sid = next(iter(engine.scheduler._active_branches.keys()))
    st = engine.state_pool.get_active_seq(sid)
    assert st.committed_len == 4 and st.reserved_len == 4
    engine.state_pool.verify_integrity()

    # After recovery, Decode resumes cleanly to completion with zero page leak!
    resps = _drain_engine(engine)
    assert len(resps) == 1 and len(resps[0].branches[0].output_token_ids) == 3
    engine.prefix_tree.clear_all_unlocked()
    engine.state_pool.verify_integrity()
    for pk in engine.state_pool.pool_keys:
        assert engine.state_pool.free_page_count(pk) == engine.state_pool.get_pool_meta(pk).num_pages


def test_regression_retracted_branch_forward_error_does_not_wedge_request() -> None:
    """Regression 4: forward failure while resuming a retracted branch restores it instead of wedging req_id."""
    cfg = _make_dory_config(sliding_window=16)
    model = _init_dory(cfg, dtype=torch.float32, seed=825)
    engine = RolloutEngineCore(
        model=model,
        config=EngineConfig(page_size=4, num_pages_per_pool=32),
        device=torch.device("cuda"),
        dtype=torch.float32,
    )

    engine.submit(
        GenerateReq(
            req_id="ret-err",
            rollout_ids=["re-0", "re-1"],
            token_ids=[1, 2, 3, 4],
            n=2,
            sampling_params=SamplingParams(max_new_tokens=3, temperature=1.0, seeds=[31, 32]),
        )
    )
    # Run Prefill (1st token generated) then retract both branches via RETRACT_RESUME.
    assert engine.step() == []
    assert engine.pause(PauseCmd(cmd_id="p-re", mode=PauseMode.RETRACT_RESUME))[0].ok
    assert engine.resume(ResumeCmd(cmd_id="r-re", new_policy_version=0)).ok
    assert engine.scheduler.num_waiting == 2

    # Inject a one-shot forward crash during retracted-branch recovery Prefill.
    orig_forward = engine.runner.forward

    def _boom(*args, **kwargs):
        raise RuntimeError("Transient recovery forward failure")

    engine.runner.forward = _boom  # type: ignore[method-assign]
    try:
        with pytest.raises(RuntimeError, match="Transient recovery forward failure"):
            engine.step()
    finally:
        engine.runner.forward = orig_forward  # type: ignore[method-assign]

    # KV pages must be 100% clean AND retracted branches must remain queued (NOT orphaned!).
    engine.state_pool.verify_integrity()
    assert engine.scheduler.num_running_branches == 0
    assert engine.scheduler.num_waiting == 2
    assert len(engine.scheduler._requests["ret-err"].retracted_branches) == 2

    # Restoring forward lets the recovered branches drain cleanly and releases req_id!
    resps = _drain_engine(engine)
    assert len(resps) == 1
    assert resps[0].req_id == "ret-err"
    assert len(resps[0].branches) == 2
    assert all(b.finish_reason == FinishReason.LENGTH and len(b.output_token_ids) == 3 for b in resps[0].branches)
    assert engine.scheduler.num_active_requests == 0

    # Reusing the same req_id after completion must succeed (was not wedged).
    engine.submit(
        GenerateReq(
            req_id="ret-err",
            rollout_ids=["re-again"],
            token_ids=[1, 2, 3],
            n=1,
            sampling_params=SamplingParams(max_new_tokens=2, temperature=0.0),
        )
    )
    assert engine.step() == []
    assert engine.pause(PauseCmd(cmd_id="p-re2", mode=PauseMode.RETRACT_RESUME))[0].ok
    assert engine.resume(ResumeCmd(cmd_id="r-re2", new_policy_version=0)).ok
    engine.runner.forward = _boom  # type: ignore[method-assign]
    try:
        with pytest.raises(RuntimeError):
            engine.step()
    finally:
        engine.runner.forward = orig_forward  # type: ignore[method-assign]
    # Calling PAUSE(PREEMPT_RETURN) after crash also settles the restored branch cleanly!
    ack_p, preempted = engine.pause(PauseCmd(cmd_id="p-clear", mode=PauseMode.PREEMPT_RETURN))
    assert ack_p.ok and len(preempted) == 1
    assert preempted[0].branches[0].finish_reason == FinishReason.PREEMPTED
    assert engine.scheduler.num_active_requests == 0

    engine.prefix_tree.clear_all_unlocked()
    engine.state_pool.verify_integrity()


def test_regression_max_position_embeddings_guard_in_enqueue_decode_and_zmq(
    tmp_path: Path,
) -> None:
    """Regression 5: enforce max_position_embeddings=4 at enqueue, Decode, RETRACT_RESUME, and ZMQ."""
    cfg = DoryConfig(
        vocab_size=64,
        hidden_size=64,
        num_hidden_layers=8,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=4,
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
        max_recurrent_loops=2,
        recurrent_kv_cache_mode="per_loop",
    )
    model = _init_dory(cfg, dtype=torch.float32, seed=826)
    engine = RolloutEngineCore(
        model=model,
        config=EngineConfig(replica_id="pos-limit", page_size=4, num_pages_per_pool=16),
        device=torch.device("cuda"),
        dtype=torch.float32,
    )

    # (a) 5 legal tokens > max_position_embeddings=4 rejected upfront at submit().
    with pytest.raises(ValueError, match="max_position_embeddings=4"):
        engine.submit(
            GenerateReq(
                req_id="too-long-pos",
                rollout_ids=["r-pos"],
                token_ids=[1, 2, 3, 4, 5],
                sampling_params=SamplingParams(max_new_tokens=2),
            )
        )
    assert engine.scheduler.num_waiting == 0

    # (b) 3 tokens + max_new_tokens=5 hits pos=4 during Decode -> settles cleanly with ERROR.
    engine.submit(
        GenerateReq(
            req_id="decode-pos-overflow",
            rollout_ids=["r-dec-pos"],
            token_ids=[1, 2, 3],
            sampling_params=SamplingParams(max_new_tokens=5, temperature=0.0),
        )
    )
    resps_dec = _drain_engine(engine)
    assert len(resps_dec) == 1
    assert resps_dec[0].branches[0].finish_reason == FinishReason.ERROR
    assert resps_dec[0].error_msg is not None and "max_position_embeddings=4" in resps_dec[0].error_msg
    assert len(resps_dec[0].branches[0].output_token_ids) == 2

    # (c) 4 tokens + RETRACT_RESUME (all_token_ids grows to 5 > 4) -> settles with ERROR on resume.
    engine.submit(
        GenerateReq(
            req_id="retract-pos-overflow",
            rollout_ids=["r-ret-pos"],
            token_ids=[1, 2, 3, 4],
            sampling_params=SamplingParams(max_new_tokens=3, temperature=0.0),
        )
    )
    assert engine.step() == []  # Prefill runs at pos 0..3 -> valid, produces 1st token
    assert engine.pause(PauseCmd(cmd_id="p-pos", mode=PauseMode.RETRACT_RESUME))[0].ok
    assert engine.resume(ResumeCmd(cmd_id="r-pos", new_policy_version=0)).ok
    resps_ret = _drain_engine(engine)
    assert len(resps_ret) == 1
    assert resps_ret[0].branches[0].finish_reason == FinishReason.ERROR
    assert resps_ret[0].error_msg is not None and "max_position_embeddings=4" in resps_ret[0].error_msg

    # (d) Live dual ZMQ loop survives both 5-token prompt and Decode overflow, then serves valid req!
    data_addr = f"ipc://{tmp_path / 'pos_data.sock'}"
    ctrl_addr = f"ipc://{tmp_path / 'pos_ctrl.sock'}"
    stop_event = threading.Event()
    ready_event = threading.Event()
    server = threading.Thread(
        target=engine.run_zmq_loop,
        kwargs={
            "data_bind_addr": data_addr,
            "control_bind_addr": ctrl_addr,
            "stop_event": stop_event,
            "ready_event": ready_event,
            "poll_timeout_ms": 2,
        },
        daemon=True,
    )
    server.start()
    assert ready_event.wait(timeout=5.0)

    ctx = zmq.Context()
    client = ctx.socket(zmq.DEALER)
    client.setsockopt(zmq.LINGER, 0)
    client.setsockopt(zmq.RCVTIMEO, 5000)
    client.connect(data_addr)
    try:
        # 5-token prompt over ZMQ returns error response without crashing ZMQ loop!
        client.send(
            msgspec.msgpack.encode(
                GenerateReq(
                    req_id="zmq-pos-5",
                    rollout_ids=["rz5"],
                    token_ids=[1, 2, 3, 4, 5],
                    sampling_params=SamplingParams(max_new_tokens=2),
                )
            )
        )
        r5 = msgspec.msgpack.decode(client.recv(), type=GenerateResp)
        assert r5.req_id == "zmq-pos-5" and r5.error_msg is not None

        # Subsequent valid 2-token request succeeds on the exact same open ZMQ sockets!
        client.send(
            msgspec.msgpack.encode(
                GenerateReq(
                    req_id="zmq-pos-ok",
                    rollout_ids=["rz-ok"],
                    token_ids=[1, 2],
                    sampling_params=SamplingParams(max_new_tokens=2, temperature=0.0),
                )
            )
        )
        rok = msgspec.msgpack.decode(client.recv(), type=GenerateResp)
        assert rok.req_id == "zmq-pos-ok" and rok.error_msg is None
        assert rok.branches[0].finish_reason == FinishReason.LENGTH
        assert len(rok.branches[0].output_token_ids) == 2
    finally:
        stop_event.set()
        server.join(timeout=5.0)
        client.close()
        ctx.term()

    assert not server.is_alive()
    engine.prefix_tree.clear_all_unlocked()
    engine.state_pool.verify_integrity()
    for pk in engine.state_pool.pool_keys:
        assert engine.state_pool.free_page_count(pk) == engine.state_pool.get_pool_meta(pk).num_pages
