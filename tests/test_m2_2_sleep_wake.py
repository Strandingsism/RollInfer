"""M2-2 Layer 4 tests for RollInfer pure-PyTorch SLEEP/WAKE and two-stage version publication."""

from __future__ import annotations

import threading
from pathlib import Path

import msgspec
import pytest
import torch
from fastapi.testclient import TestClient

from rollinfer.engine.core import EngineConfig, RolloutEngineCore
from rollinfer.engine.state_pool import StatePool
from rollinfer.gateway.controller import GatewayConfig
from rollinfer.gateway.router import ReplicaEndpoint
from rollinfer.gateway.server import RolloutGateway, create_fastapi_app
from rollinfer.models.qwen import QwenConfig, QwenForCausalLM
from rollinfer.protocol.control import (
    PauseCmd,
    PauseMode,
    ReplicaState,
    ResumeCmd,
    SleepCmd,
    UpdateWeightsCmd,
    WakeCmd,
)
from rollinfer.protocol.tito import GenerateReq, GenerateResp, SamplingParams
from rollinfer.runner.cuda_graph import CUDAGraphConfig


def _tiny_qwen(seed: int = 7) -> QwenForCausalLM:
    torch.manual_seed(seed)
    cfg = QwenConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=128,
        tie_word_embeddings=True,
        qk_norm=True,
    )
    model = QwenForCausalLM(cfg)
    with torch.no_grad():
        for p in model.parameters():
            if p.ndim >= 2:
                p.normal_(0.0, 0.04)
    return model


def test_state_pool_release_and_allocate_kv_memory() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    model = _tiny_qwen()
    pool = StatePool(
        state_plan=model.get_state_plan(),
        num_pages_per_pool=64,
        page_size=16,
        device=device,
        dtype=dtype,
    )
    assert pool.is_kv_allocated
    if device.type == "cuda":
        torch.cuda.synchronize()
        alloc_before = torch.cuda.memory_allocated()
    else:
        alloc_before = 0

    pool.release_kv_memory()
    assert not pool.is_kv_allocated
    with pytest.raises(RuntimeError, match="sleeping"):
        pool.get_layer_buffers(0, 0)
    with pytest.raises(RuntimeError, match="sleeping"):
        pool.alloc_page(pool.pool_keys[0], policy_version=0)

    if device.type == "cuda":
        torch.cuda.synchronize()
        alloc_after_release = torch.cuda.memory_allocated()
        assert alloc_after_release < alloc_before

    pool.allocate_kv_memory()
    assert pool.is_kv_allocated
    k_buf, v_buf = pool.get_layer_buffers(0, 0)
    assert k_buf.device.type == device.type and v_buf.device.type == device.type


def test_engine_core_sleep_wake_state_machine_and_cuda_graph_release() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    cg_cfg = (
        CUDAGraphConfig(enabled=True, batch_buckets=(1, 2), max_pages_per_seq=8, warmup_iters=1)
        if device.type == "cuda"
        else CUDAGraphConfig(enabled=False)
    )
    model = _tiny_qwen(seed=11)
    core = RolloutEngineCore(
        model=model,
        config=EngineConfig(
            replica_id="r0",
            page_size=16,
            num_pages_per_pool=32,
            ops_backend="triton" if device.type == "cuda" else "torch",
            attention_backend="triton" if device.type == "cuda" else "torch",
            cuda_graph=cg_cfg,
        ),
        device=device,
        dtype=dtype,
    )
    if device.type == "cuda":
        assert core.runner.cuda_graph_capture_count > 0

    # Serve one v0 request to populate prefix tree before sleeping.
    core.submit(
        GenerateReq(
            req_id="req-v0",
            rollout_ids=["ro-v0"],
            token_ids=[1, 2, 3, 4],
            n=1,
            sampling_params=SamplingParams(max_new_tokens=3, temperature=0.0),
        )
    )
    resps: list[GenerateResp] = []
    while not resps:
        resps = core.step()
    assert resps[0].branches[0].token_versions[0].policy_version == 0

    # Pause -> Sleep both kv_cache and weights.
    pause_ack, _ = core.pause(PauseCmd(cmd_id="p0", mode=PauseMode.PREEMPT_RETURN))
    assert pause_ack.ok and pause_ack.state == ReplicaState.PAUSING

    bad_sleep = core.sleep(SleepCmd(cmd_id="s-bad", tags=["unknown"]))
    assert not bad_sleep.ok

    sleep_ack = core.sleep(SleepCmd(cmd_id="s0", tags=["kv_cache", "weights"]))
    assert sleep_ack.ok and sleep_ack.state == ReplicaState.SLEEPING
    assert core.sleeping_tags == frozenset({"kv_cache", "weights"})
    assert not core.state_pool.is_kv_allocated
    assert next(core.runner.model.parameters()).device.type == "cpu"
    if device.type == "cuda":
        assert core.runner.cuda_graph_capture_count == 0

    # Cannot update weights while weights are still sleeping, and cannot resume while sleeping.
    upd_fail = core.update_weights(
        UpdateWeightsCmd(cmd_id="u-fail", target_policy_version=1, source_uri="mem"),
        weights=[],
    )
    assert not upd_fail.ok
    assert not core.resume(ResumeCmd(cmd_id="res-fail", new_policy_version=0)).ok

    # Stage 1 wake: weights only -> enters WAKING (not PAUSING), resume still blocked!
    wake_w = core.wake(WakeCmd(cmd_id="w1", tags=["weights"]))
    assert wake_w.ok and wake_w.state == ReplicaState.WAKING
    assert core.sleeping_tags == frozenset({"kv_cache"})
    assert next(core.runner.model.parameters()).device.type == device.type
    assert not core.resume(ResumeCmd(cmd_id="res-fail2", new_policy_version=0)).ok

    # Update weights to v1 while WAKING (KV still sleeping).
    v1_weights = {
        k: (v.detach().cpu() + 0.01) for k, v in core.runner.model.state_dict().items()
    }
    upd_ok = core.update_weights(
        UpdateWeightsCmd(cmd_id="u1", target_policy_version=1, source_uri="mem"),
        weights=list(v1_weights.items()),
    )
    assert upd_ok.ok and upd_ok.state == ReplicaState.WAKING and upd_ok.policy_version == 1

    # Stage 2 wake: kv_cache -> enters PAUSING (recaptures CUDA Graphs if enabled).
    wake_kv = core.wake(WakeCmd(cmd_id="w2", tags=["kv_cache"]))
    assert wake_kv.ok and wake_kv.state == ReplicaState.PAUSING and wake_kv.policy_version == 1
    assert not core.sleeping_tags
    assert core.state_pool.is_kv_allocated
    if device.type == "cuda":
        assert core.runner.cuda_graph_capture_count > 0

    # Resume with stale v0 must be rejected; resume with committed v1 succeeds.
    assert not core.resume(ResumeCmd(cmd_id="res-v0", new_policy_version=0)).ok
    res_v1 = core.resume(ResumeCmd(cmd_id="res-v1", new_policy_version=1))
    assert res_v1.ok and res_v1.state == ReplicaState.READY and res_v1.policy_version == 1

    # Generate at v1 confirms full functionality after sleep/wake + weight update.
    core.submit(
        GenerateReq(
            req_id="req-v1",
            rollout_ids=["ro-v1"],
            token_ids=[1, 2, 3, 4],
            n=1,
            sampling_params=SamplingParams(max_new_tokens=3, temperature=0.0),
        )
    )
    resps_v1: list[GenerateResp] = []
    while not resps_v1:
        resps_v1 = core.step()
    assert resps_v1[0].branches[0].token_versions[0].policy_version == 1


@pytest.mark.asyncio
async def test_gateway_two_stage_staged_version_and_health_loop_skips_sleeping(
    tmp_path: Path,
) -> None:
    """Verify Gateway _staged_policy_version separation, HTTP sleep/wake endpoints,
    and health loop skipping SLEEPING/WAKING replicas."""
    data_addr = f"ipc://{tmp_path / 'data.sock'}"
    ctrl_addr = f"ipc://{tmp_path / 'ctrl.sock'}"

    model = _tiny_qwen(seed=29)
    v1_file = tmp_path / "weights_v1.pt"
    v1_sd = {k: (v.detach().cpu() + 0.02) for k, v in model.state_dict().items()}
    torch.save(v1_sd, v1_file)

    core = RolloutEngineCore(
        model=model,
        config=EngineConfig(
            replica_id="r0",
            page_size=16,
            num_pages_per_pool=32,
            ops_backend="torch",
            attention_backend="torch",
        ),
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    stop_ev = threading.Event()
    ready_ev = threading.Event()
    worker_thread = threading.Thread(
        target=core.run_zmq_loop,
        args=(data_addr, ctrl_addr, stop_ev, ready_ev),
        daemon=True,
    )
    worker_thread.start()
    assert ready_ev.wait(timeout=5.0)

    gateway = RolloutGateway(
        replicas=[ReplicaEndpoint(replica_id="r0", data_addr=data_addr, control_addr=ctrl_addr)],
        config=GatewayConfig(health_interval_sec=0.2, max_health_failures=1),
    )
    await gateway.start()

    try:
        app = create_fastapi_app(gateway)

        # 1. SLEEP both tags -> health reports SLEEPING, dispatch_locked=True, global_version=0.
        sleep_rep = await gateway.sleep(["kv_cache", "weights"])
        assert sleep_rep.ok
        assert sleep_rep.dispatch_locked
        assert sleep_rep.global_version == 0
        assert sleep_rep.staged_policy_version is None

        # Health check runs repeatedly while sleeping and must NEVER mark replica UNHEALTHY.
        await gateway.run_health_check_once()
        await gateway.run_health_check_once()
        health = gateway.get_health()
        assert health["replicas"]["r0"]["state"] == "SLEEPING"
        assert health["staged_policy_version"] is None

        # Cannot sync_weights directly while replica is SLEEPING.
        bad_upd = await gateway.sync_weights(1, str(v1_file), resume=False)
        assert not bad_upd.ok
        assert gateway.get_health()["replicas"]["r0"]["state"] == "SLEEPING"

        # 2. WAKE(["weights"], resume=True) must refuse resume while kv_cache is still sleeping,
        #    WITHOUT marking the replica UNHEALTHY!
        partial_resume = await gateway.wake(["weights"], resume=True)
        assert not partial_resume.ok
        assert partial_resume.dispatch_locked
        assert partial_resume.global_version == 0
        assert gateway.get_health()["replicas"]["r0"]["state"] == "WAKING"

        # Health check must skip WAKING too.
        await gateway.run_health_check_once()
        assert gateway.get_health()["replicas"]["r0"]["state"] == "WAKING"

        # 3. Staged UPDATE_WEIGHTS(v1, resume=False):
        #    global_version stays 0, staged_policy_version becomes 1, dispatch stays locked!
        staged_rep = await gateway.sync_weights(1, str(v1_file), resume=False)
        assert staged_rep.ok
        assert staged_rep.global_version == 0
        assert staged_rep.staged_policy_version == 1
        assert staged_rep.dispatch_locked
        assert staged_rep.resumed_replicas == []
        assert gateway.policy_version == 0
        assert gateway.staged_policy_version == 1

        # Re-staging same version v1 must be rejected as non-monotonic.
        dup_rep = await gateway.sync_weights(1, str(v1_file), resume=False)
        assert not dup_rep.ok and dup_rep.error_msg is not None and "strictly greater" in dup_rep.error_msg

        # 4. Final WAKE(["kv_cache"], resume=True):
        #    sends ResumeCmd(staged_version=1), advances global_policy_version=1, clears staged, unlocks!
        final_wake = await gateway.wake(["kv_cache"], resume=True)
        assert final_wake.ok
        assert final_wake.global_version == 1
        assert final_wake.staged_policy_version is None
        assert not final_wake.dispatch_locked
        assert gateway.policy_version == 1
        assert gateway.staged_policy_version is None
        assert gateway.get_health()["replicas"]["r0"]["state"] == "READY"

        # 5. Repeated WAKE on an already-READY replica must NOT evict it or lock dispatch!
        dup_wake_resume = await gateway.wake(["kv_cache"], resume=True)
        assert dup_wake_resume.ok
        assert not dup_wake_resume.dispatch_locked
        assert dup_wake_resume.global_version == 1
        assert gateway.get_health()["replicas"]["r0"]["state"] == "READY"

        dup_wake_no_resume = await gateway.wake(["weights"], resume=False)
        assert not dup_wake_no_resume.ok
        assert not dup_wake_no_resume.dispatch_locked
        assert gateway.get_health()["replicas"]["r0"]["state"] == "READY"

        # 6. Generation after two-stage wake and duplicate WAKE still runs at v1!
        resp = await gateway.generate(
            GenerateReq(
                req_id="gw-v1-req",
                rollout_ids=["gw-v1-b0"],
                token_ids=[1, 2, 3, 4],
                n=1,
                sampling_params=SamplingParams(max_new_tokens=3, temperature=0.0),
            )
        )
        assert resp.branches[0].token_versions[0].policy_version == 1

        # 7. Verify HTTP routes exist and decode cleanly.
        assert any(r.path == "/v1/control/sleep" for r in app.routes)
        assert any(r.path == "/v1/control/wake" for r in app.routes)
    finally:
        await gateway.close()
        stop_ev.set()
        worker_thread.join(timeout=5.0)
