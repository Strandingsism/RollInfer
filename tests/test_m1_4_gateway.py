"""M1-4 Phase A GPU tests: RolloutGateway 2-replica routing, sync_weights, ACK-before-Data, RESUME timeout, stall, and FastAPI."""

from __future__ import annotations

import asyncio
import threading
import time
from pathlib import Path

import httpx
import msgspec
import pytest
import torch
import zmq

from rollinfer.engine import EngineConfig, RolloutEngineCore
from rollinfer.gateway import (
    GatewayConfig,
    QueueFullError,
    ReplicaEndpoint,
    RolloutGateway,
    RolloutRouter,
    create_fastapi_app,
)
from rollinfer.models.dory import DoryConfig, DoryForCausalLM
from rollinfer.protocol import (
    BranchOutput,
    ControlAck,
    ControlCmd,
    FinishReason,
    GenerateReq,
    GenerateResp,
    HealthCmd,
    HealthSnapshot,
    PauseCmd,
    PauseMode,
    ReplicaState,
    ResumeCmd,
    SamplingParams,
    TokenVersionSpan,
    UpdateWeightsCmd,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required for M1-4 GPU Gateway tests"
)


def _make_dory_config() -> DoryConfig:
    return DoryConfig(
        vocab_size=128,
        hidden_size=128,
        num_hidden_layers=8,
        intermediate_size=256,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        max_position_embeddings=128,
        sliding_window=16,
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
        recurrent_kv_cache_mode="per_loop",
    )


def _init_dory(config: DoryConfig, seed: int) -> DoryForCausalLM:
    torch.manual_seed(seed)
    model = DoryForCausalLM(
        config, ops_backend="triton", attention_backend="triton"
    ).to(device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if param.ndim >= 2:
                torch.nn.init.normal_(param, mean=0.0, std=0.05)
            elif "alpha" in name or "sqk" in name or "s_gate" in name or "suv" in name:
                param.fill_(config.initializer_range)
                param.add_(torch.randn_like(param) * (config.initializer_range * 0.25))
            elif "logit_scale" in name:
                param.fill_(config.initializer_range)
    model.eval()
    return model


def _export_stacked_weights(model: DoryForCausalLM) -> list[tuple[str, torch.Tensor]]:
    return [(k, v.detach().clone().cpu()) for k, v in model.named_parameters()]


class _LiveReplicaHandle:
    """Helper managing a live RolloutEngineCore running in a background thread."""

    def __init__(
        self,
        replica_id: str,
        tmp_path: Path,
        model: DoryForCausalLM,
        weight_store: dict[str, list[tuple[str, torch.Tensor]]],
    ) -> None:
        self.replica_id = replica_id
        self.data_addr = f"ipc://{tmp_path / f'{replica_id}_data.sock'}"
        self.ctrl_addr = f"ipc://{tmp_path / f'{replica_id}_ctrl.sock'}"
        self.engine = RolloutEngineCore(
            model=model,
            config=EngineConfig(
                replica_id=replica_id,
                page_size=4,
                num_pages_per_pool=64,
                ops_backend="triton",
                attention_backend="triton",
            ),
            device=torch.device("cuda"),
            dtype=torch.bfloat16,
            weight_loader=lambda uri: weight_store[uri],
        )
        self.stop_event = threading.Event()
        self.ready_event = threading.Event()
        self.thread = threading.Thread(
            target=self.engine.run_zmq_loop,
            kwargs={
                "data_bind_addr": self.data_addr,
                "control_bind_addr": self.ctrl_addr,
                "stop_event": self.stop_event,
                "ready_event": self.ready_event,
                "poll_timeout_ms": 2,
            },
            daemon=True,
        )

    @property
    def endpoint(self) -> ReplicaEndpoint:
        return ReplicaEndpoint(
            replica_id=self.replica_id,
            data_addr=self.data_addr,
            control_addr=self.ctrl_addr,
        )

    def start(self) -> None:
        self.thread.start()
        assert self.ready_event.wait(timeout=5.0)

    def stop(self) -> None:
        self.stop_event.set()
        self.thread.join(timeout=5.0)
        assert not self.thread.is_alive()


def test_router_sticky_pending_prefixes_and_unified_branch_admission() -> None:
    """Verify 3-level routing, unified inflight_branches admission, and oversized n rejection."""
    eps = [
        ReplicaEndpoint("r0", "ipc:///tmp/r0d", "ipc:///tmp/r0c"),
        ReplicaEndpoint("r1", "ipc:///tmp/r1d", "ipc:///tmp/r1c"),
    ]
    router = RolloutRouter(
        replicas=eps,
        initial_policy_version=0,
        max_replica_branches=4,
        sticky_branch_bonus=2,
        pending_prefix_max_followers=1,
    )
    for rec in router.replicas.values():
        rec.state = ReplicaState.READY

    # Oversized n > max_replica_branches must be rejected immediately.
    bad_req = GenerateReq(
        req_id="too-wide",
        rollout_ids=[f"x{i}" for i in range(5)],
        token_ids=[1, 2, 3],
        n=5,
    )
    with pytest.raises(ValueError, match="exceeds max_replica_branches"):
        router.validate_request_capacity(bad_req)

    now = 100.0
    # Cold prefix request 1 lands on r0 and stakes (v0, loop=2, hash).
    req1 = GenerateReq(
        req_id="q1", rollout_ids=["roll-a"], token_ids=[10, 20, 30], n=1, loop_budget=2
    )
    t1 = router.select_replica(req1, now)
    assert t1 == "r0"
    router.record_dispatch(t1, req1, now)
    assert router.replicas["r0"].inflight_branches == 1

    # Follower 1 with same prefix + same loop_budget joins r0 via PendingPrefixes.
    req2 = GenerateReq(
        req_id="q2", rollout_ids=["roll-b"], token_ids=[10, 20, 30], n=1, loop_budget=2
    )
    t2 = router.select_replica(req2, now)
    assert t2 == "r0"
    router.record_dispatch(t2, req2, now)

    # Follower 2 exceeds pending_prefix_max_followers=1 -> spills over to least-loaded r1!
    req3 = GenerateReq(
        req_id="q3", rollout_ids=["roll-c"], token_ids=[10, 20, 30], n=1, loop_budget=2
    )
    t3 = router.select_replica(req3, now)
    assert t3 == "r1"
    router.record_dispatch(t3, req3, now)

    # Different loop_budget=4 does NOT collide with loop_budget=2 stake -> picks least-loaded r1.
    req_diff_loop = GenerateReq(
        req_id="q4", rollout_ids=["roll-d"], token_ids=[10, 20, 30], n=1, loop_budget=4
    )
    assert router.select_replica(req_diff_loop, now) == "r1"

    # Multi-turn parent_rollout_id="roll-a" sticks back to r0 even though r0 has more branches!
    req_child = GenerateReq(
        req_id="q5",
        rollout_ids=["roll-a-child"],
        parent_rollout_id="roll-a",
        token_ids=[10, 20, 30, 40],
        n=1,
        loop_budget=2,
    )
    assert router.select_replica(req_child, now) == "r0"

    # Unified branch admission checks current_branches + req.n <= max_replica_branches (no double count).
    # r0 has 2 branches, r1 has 1 branch -> n=4 cannot fit on either replica -> returns None!
    req_n4 = GenerateReq(
        req_id="q6",
        rollout_ids=["g0", "g1", "g2", "g3"],
        token_ids=[99, 98],
        n=4,
        loop_budget=2,
    )
    assert router.select_replica(req_n4, now) is None
    # Once r1 completes its 1 branch (inflight_branches == 0), n=4 fits cleanly on r1!
    router.record_completion("r1", 1, now)
    assert router.select_replica(req_n4, now) == "r1"

    # Replica with mismatched policy_version is strictly excluded from routing!
    router.replicas["r1"].policy_version = 1
    assert router.select_replica(req_n4, now) is None


async def test_gateway_two_replica_sync_weights_priority_queue_and_busy(
    tmp_path: Path,
) -> None:
    """Live 2-replica GPU test: priority queue ordering, BUSY cap, PAUSE -> drain -> update -> READY."""
    cfg = _make_dory_config()
    m0 = _init_dory(cfg, seed=901)
    m1 = _init_dory(cfg, seed=902)
    m_v1 = _init_dory(cfg, seed=903)
    weight_store = {"mem://v1": _export_stacked_weights(m_v1)}

    rep0 = _LiveReplicaHandle("rep-0", tmp_path, m0, weight_store)
    rep1 = _LiveReplicaHandle("rep-1", tmp_path, m1, weight_store)
    rep0.start()
    rep1.start()

    gw = RolloutGateway(
        replicas=[rep0.endpoint, rep1.endpoint],
        config=GatewayConfig(
            max_replica_branches=1,
            sticky_branch_bonus=0,
            max_queue_size=4,
            health_interval_sec=0.2,
            health_timeout_sec=5.0,
            control_rpc_timeout_sec=5.0,
            pause_drain_timeout_sec=3.0,
        ),
    )
    await gw.start()

    try:
        # 1. Saturate both 1-branch replicas with long requests, then enqueue young & old tasks.
        t_r0 = asyncio.create_task(
            gw.generate(
                GenerateReq(
                    req_id="fill-0",
                    rollout_ids=["f0"],
                    token_ids=[1, 2, 3, 4],
                    rollout_start_ts=50.0,
                    sampling_params=SamplingParams(max_new_tokens=30, temperature=0.0),
                )
            )
        )
        t_r1 = asyncio.create_task(
            gw.generate(
                GenerateReq(
                    req_id="fill-1",
                    rollout_ids=["f1"],
                    token_ids=[5, 6, 7, 8],
                    rollout_start_ts=60.0,
                    sampling_params=SamplingParams(max_new_tokens=30, temperature=0.0),
                )
            )
        )
        # Wait until both replicas have stepped at least once.
        for _ in range(100):
            await gw.run_health_check_once()
            h = gw.get_health()
            reps = h["replicas"]
            assert isinstance(reps, dict)
            if (
                reps["rep-0"]["last_step_id"] >= 1
                and reps["rep-1"]["last_step_id"] >= 1
            ):
                break
            await asyncio.sleep(0.01)

        # 2. Trigger synchronized pool-wide weight update while both replicas are actively decoding!
        # Queue a young (ts=500) and an old (ts=5) request while dispatch is locked.
        sync_task = asyncio.create_task(
            gw.sync_weights(target_version=1, source_uri="mem://v1", preempt_waiting=True)
        )
        await asyncio.sleep(0.005)
        t_young = asyncio.create_task(
            gw.generate(
                GenerateReq(
                    req_id="q-young",
                    rollout_ids=["ry"],
                    token_ids=[11, 12, 13],
                    rollout_start_ts=500.0,
                    sampling_params=SamplingParams(max_new_tokens=2, temperature=0.0),
                )
            )
        )
        t_old = asyncio.create_task(
            gw.generate(
                GenerateReq(
                    req_id="q-old",
                    rollout_ids=["ro"],
                    token_ids=[14, 15, 16],
                    rollout_start_ts=5.0,
                    sampling_params=SamplingParams(max_new_tokens=2, temperature=0.0),
                )
            )
        )

        report = await sync_task
        assert report.ok
        assert report.global_version == 1
        assert not report.dispatch_locked
        assert set(report.resumed_replicas) == {"rep-0", "rep-1"}
        assert report.failed_replicas == {}
        assert report.undrained_preempted_ids == []

        # Both in-flight v0 tasks must have returned cleanly with PREEMPTED (or LENGTH if finished first).
        resp_f0, resp_f1 = await asyncio.gather(t_r0, t_r1)
        for rf in (resp_f0, resp_f1):
            assert rf.branches[0].finish_reason in (
                FinishReason.PREEMPTED,
                FinishReason.LENGTH,
            )
            assert rf.branches[0].token_versions[0].policy_version == 0

        # Queued requests run cleanly under v1 after RESUME!
        resp_young, resp_old = await asyncio.gather(t_young, t_old)
        assert resp_old.branches[0].token_versions[0].policy_version == 1
        assert resp_young.branches[0].token_versions[0].policy_version == 1
        assert len(resp_old.branches[0].output_token_ids) == 2

        # Verify QueueFullError when max_queue_size=4 is exceeded under locked dispatch.
        gw.controller._dispatch_locked = True
        held_tasks = [
            asyncio.create_task(
                gw.generate(
                    GenerateReq(
                        req_id=f"busy-{i}",
                        rollout_ids=[f"b{i}"],
                        token_ids=[1, 2],
                        rollout_start_ts=float(100 - i),
                        sampling_params=SamplingParams(max_new_tokens=1, temperature=0.0),
                    )
                )
            )
            for i in range(4)
        ]
        await asyncio.sleep(0.01)
        with pytest.raises(QueueFullError):
            await gw.generate(
                GenerateReq(
                    req_id="busy-overflow",
                    rollout_ids=["bo"],
                    token_ids=[1, 2],
                    sampling_params=SamplingParams(max_new_tokens=1, temperature=0.0),
                )
            )
        # Oldest rollout_start_ts (97.0 = busy-3) sits at the head of the waiting queue!
        peeked = gw.controller.waiting_queue.peek()
        assert peeked is not None and peeked.req.req_id == "busy-3"

        gw.controller._dispatch_locked = False
        gw.controller._try_dispatch_queued()
        held_resps = await asyncio.gather(*held_tasks)
        assert len(held_resps) == 4
    finally:
        await gw.close()
        rep0.stop()
        rep1.stop()


class _FaultyStubReplica:
    """Configurable ZMQ stub replica for deterministic ACK-before-Data and RESUME-timeout tests."""

    def __init__(
        self,
        replica_id: str,
        tmp_path: Path,
        delay_preempt_data_sec: float = 0.0,
        drop_preempt_data: bool = False,
        fail_update_weights: bool = False,
        drop_resume: bool = False,
        hang_step_id: bool = False,
        data_reply_delay_sec: float | None = None,
        data_reply_tokens: list[int] | None = None,
    ) -> None:
        self.replica_id = replica_id
        self.data_addr = f"ipc://{tmp_path / f'{replica_id}_data.sock'}"
        self.ctrl_addr = f"ipc://{tmp_path / f'{replica_id}_ctrl.sock'}"
        self.delay_preempt_data_sec = delay_preempt_data_sec
        self.drop_preempt_data = drop_preempt_data
        self.fail_update_weights = fail_update_weights
        self.drop_resume = drop_resume
        self.hang_step_id = hang_step_id
        self.data_reply_delay_sec = data_reply_delay_sec
        self.data_reply_tokens = data_reply_tokens or [77]
        self.pause_count = 0
        self.seen_wire_req_ids: list[str] = []
        self.stop_event = threading.Event()
        self.ready_event = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    @property
    def endpoint(self) -> ReplicaEndpoint:
        return ReplicaEndpoint(self.replica_id, self.data_addr, self.ctrl_addr)

    def start(self) -> None:
        self.thread.start()
        assert self.ready_event.wait(timeout=5.0)

    def stop(self) -> None:
        self.stop_event.set()
        self.thread.join(timeout=5.0)

    def _run(self) -> None:
        ctx = zmq.Context()
        d_sock = ctx.socket(zmq.ROUTER)
        c_sock = ctx.socket(zmq.ROUTER)
        d_sock.setsockopt(zmq.LINGER, 0)
        c_sock.setsockopt(zmq.LINGER, 0)
        d_sock.bind(self.data_addr)
        c_sock.bind(self.ctrl_addr)

        state = ReplicaState.READY
        policy_ver = 0
        last_step = 5
        inflight: dict[str, tuple[list[bytes], GenerateReq]] = {}
        delayed_sends: list[tuple[float, list[bytes], GenerateResp]] = []

        poller = zmq.Poller()
        poller.register(c_sock, zmq.POLLIN)
        poller.register(d_sock, zmq.POLLIN)
        self.ready_event.set()

        try:
            while not self.stop_event.is_set():
                now = time.monotonic()
                still_delayed = []
                for send_at, prefix, resp in delayed_sends:
                    if now >= send_at:
                        d_sock.send_multipart([*prefix, msgspec.msgpack.encode(resp)])
                    else:
                        still_delayed.append((send_at, prefix, resp))
                delayed_sends = still_delayed

                events = dict(poller.poll(timeout=5))
                if c_sock in events:
                    frames = c_sock.recv_multipart()
                    prefix, payload = frames[:-1], frames[-1]
                    cmd = msgspec.msgpack.decode(payload, type=ControlCmd)
                    if isinstance(cmd, HealthCmd):
                        snap = HealthSnapshot(
                            replica_id=self.replica_id,
                            state=state,
                            policy_version=policy_ver,
                            last_step_id=last_step,
                            running_reqs=len(inflight),
                            waiting_reqs=0,
                            kv_usage_ratio=0.1,
                            timestamp=time.time(),
                        )
                        ack = ControlAck(
                            cmd_id=cmd.cmd_id,
                            replica_id=self.replica_id,
                            ok=state != ReplicaState.UNHEALTHY,
                            state=state,
                            policy_version=policy_ver,
                            health=snap,
                        )
                        c_sock.send_multipart([*prefix, msgspec.msgpack.encode(ack)])
                    elif isinstance(cmd, PauseCmd):
                        self.pause_count += 1
                        state = ReplicaState.PAUSING
                        pre_ids = list(inflight.keys())
                        ack = ControlAck(
                            cmd_id=cmd.cmd_id,
                            replica_id=self.replica_id,
                            ok=True,
                            state=state,
                            policy_version=policy_ver,
                            preempted_req_ids=pre_ids,
                        )
                        # Deliberately send Control ACK FIRST, then delay or drop Data ZMQ response!
                        c_sock.send_multipart([*prefix, msgspec.msgpack.encode(ack)])
                        for req_id in pre_ids:
                            d_prefix, req = inflight.pop(req_id)
                            if self.drop_preempt_data:
                                continue
                            resp = GenerateResp(
                                req_id=req_id,
                                group_id=req.group_id,
                                branches=[
                                    BranchOutput(
                                        rollout_id=rid,
                                        output_token_ids=[11, 22, 33],
                                        sampling_logprobs=[-0.1, -0.2, -0.3],
                                        token_versions=[
                                            TokenVersionSpan(
                                                start_offset=0,
                                                length=3,
                                                policy_version=policy_ver,
                                            )
                                        ],
                                        finish_reason=FinishReason.PREEMPTED,
                                    )
                                    for rid in req.rollout_ids
                                ],
                            )
                            delayed_sends.append(
                                (time.monotonic() + self.delay_preempt_data_sec, d_prefix, resp)
                            )
                    elif isinstance(cmd, UpdateWeightsCmd):
                        if self.fail_update_weights:
                            state = ReplicaState.UNHEALTHY
                            ack = ControlAck(
                                cmd_id=cmd.cmd_id,
                                replica_id=self.replica_id,
                                ok=False,
                                state=state,
                                policy_version=policy_ver,
                                error_msg="Injected weight failure",
                            )
                        else:
                            policy_ver = cmd.target_policy_version
                            ack = ControlAck(
                                cmd_id=cmd.cmd_id,
                                replica_id=self.replica_id,
                                ok=True,
                                state=ReplicaState.PAUSING,
                                policy_version=policy_ver,
                            )
                        c_sock.send_multipart([*prefix, msgspec.msgpack.encode(ack)])
                    elif isinstance(cmd, ResumeCmd):
                        if self.drop_resume:
                            # Simulate RESUME timeout (never send ACK).
                            continue
                        state = ReplicaState.READY
                        ack = ControlAck(
                            cmd_id=cmd.cmd_id,
                            replica_id=self.replica_id,
                            ok=True,
                            state=state,
                            policy_version=policy_ver,
                        )
                        c_sock.send_multipart([*prefix, msgspec.msgpack.encode(ack)])

                if d_sock in events:
                    frames = d_sock.recv_multipart()
                    prefix, payload = frames[:-1], frames[-1]
                    req = msgspec.msgpack.decode(payload, type=GenerateReq)
                    self.seen_wire_req_ids.append(req.req_id)
                    if self.data_reply_delay_sec is not None:
                        resp = GenerateResp(
                            req_id=req.req_id,
                            group_id=req.group_id,
                            branches=[
                                BranchOutput(
                                    rollout_id=rid,
                                    output_token_ids=list(self.data_reply_tokens),
                                    sampling_logprobs=[0.0] * len(self.data_reply_tokens),
                                    token_versions=[
                                        TokenVersionSpan(
                                            start_offset=0,
                                            length=len(self.data_reply_tokens),
                                            policy_version=policy_ver,
                                        )
                                    ],
                                    finish_reason=FinishReason.LENGTH,
                                )
                                for rid in req.rollout_ids
                            ],
                        )
                        delayed_sends.append(
                            (time.monotonic() + self.data_reply_delay_sec, prefix, resp)
                        )
                    else:
                        inflight[req.req_id] = (prefix, req)
        finally:
            d_sock.close()
            c_sock.close()
            ctx.term()


async def test_gateway_ack_before_data_and_resume_timeouts(tmp_path: Path) -> None:
    """Verify:
    (a) Control PAUSE ACK arrives 60ms BEFORE delayed Data PREEMPTED frame, followed by update failure:
        caller MUST still receive the exact 3-token PREEMPTED partial rollout (never dropped!).
    (b) Single replica RESUME timeout quarantines only the timed-out replica while healthy replica serves v1.
    (c) All-replica RESUME timeout keeps dispatch_locked=True and does NOT advance global version.
    """
    # (a) ACK-before-Data + subsequent UPDATE_WEIGHTS failure on stub replica.
    stub_late = _FaultyStubReplica(
        "stub-late",
        tmp_path,
        delay_preempt_data_sec=0.06,
        fail_update_weights=True,
    )
    stub_late.start()
    gw_a = RolloutGateway(
        replicas=[stub_late.endpoint],
        config=GatewayConfig(
            control_rpc_timeout_sec=1.0,
            pause_drain_timeout_sec=1.0,
            health_interval_sec=10.0,
        ),
    )
    await gw_a.start()
    try:
        req_task = asyncio.create_task(
            gw_a.generate(
                GenerateReq(
                    req_id="late-partial",
                    rollout_ids=["r-late"],
                    token_ids=[1, 2, 3],
                    sampling_params=SamplingParams(max_new_tokens=10),
                )
            )
        )
        await asyncio.sleep(0.03)
        report_a = await gw_a.sync_weights(target_version=1, source_uri="mem://v1")
        resp_late = await req_task

        # Even though stub-late subsequently failed UPDATE_WEIGHTS and became UNHEALTHY,
        # its delayed PREEMPTED partial rollout was drained intact before proceeding!
        assert resp_late.branches[0].finish_reason == FinishReason.PREEMPTED
        assert resp_late.branches[0].output_token_ids == [11, 22, 33]
        assert "late-partial" in report_a.drained_preempted_ids
        assert not report_a.ok and report_a.dispatch_locked
    finally:
        await gw_a.close()
        stub_late.stop()

    # (b) 1 live GPU replica + 1 stub that drops RESUME -> healthy replica resumes v1, stub evicted.
    cfg = _make_dory_config()
    m0 = _init_dory(cfg, seed=905)
    m_v1 = _init_dory(cfg, seed=906)
    weight_store = {"mem://v1": _export_stacked_weights(m_v1)}
    live0 = _LiveReplicaHandle("live-0", tmp_path, m0, weight_store)
    stub_no_resume = _FaultyStubReplica("stub-no-res", tmp_path, drop_resume=True)
    live0.start()
    stub_no_resume.start()

    gw_b = RolloutGateway(
        replicas=[live0.endpoint, stub_no_resume.endpoint],
        config=GatewayConfig(
            control_rpc_timeout_sec=0.3,
            pause_drain_timeout_sec=1.0,
            health_interval_sec=10.0,
        ),
    )
    await gw_b.start()
    try:
        rep_b = await gw_b.sync_weights(target_version=1, source_uri="mem://v1")
        assert rep_b.ok
        assert rep_b.global_version == 1
        assert not rep_b.dispatch_locked
        assert rep_b.resumed_replicas == ["live-0"]
        assert "stub-no-res" in rep_b.failed_replicas
        assert gw_b.controller.router.replicas["stub-no-res"].state == ReplicaState.UNHEALTHY

        # Live replica serves v1 cleanly after stub was removed.
        r_after = await gw_b.generate(
            GenerateReq(
                req_id="after-partial-fail",
                rollout_ids=["raf"],
                token_ids=[1, 2, 3],
                sampling_params=SamplingParams(max_new_tokens=2, temperature=0.0),
            )
        )
        assert r_after.branches[0].token_versions[0].policy_version == 1
    finally:
        await gw_b.close()
        live0.stop()
        stub_no_resume.stop()

    # (c) ALL replicas drop RESUME -> Gateway stays dispatch_locked=True & global_version stays 0!
    stub_all_0 = _FaultyStubReplica("all-drop-0", tmp_path, drop_resume=True)
    stub_all_1 = _FaultyStubReplica("all-drop-1", tmp_path, drop_resume=True)
    stub_all_0.start()
    stub_all_1.start()
    gw_c = RolloutGateway(
        replicas=[stub_all_0.endpoint, stub_all_1.endpoint],
        config=GatewayConfig(
            control_rpc_timeout_sec=0.25,
            health_interval_sec=10.0,
        ),
    )
    await gw_c.start()
    try:
        rep_c = await gw_c.sync_weights(target_version=1, source_uri="mem://v1")
        assert not rep_c.ok
        assert rep_c.dispatch_locked is True
        assert gw_c.dispatch_locked is True
        assert rep_c.global_version == 0
        assert gw_c.policy_version == 0
        assert set(rep_c.failed_replicas.keys()) == {"all-drop-0", "all-drop-1"}
    finally:
        await gw_c.close()
        stub_all_0.stop()
        stub_all_1.stop()


async def test_gateway_idle_to_busy_stall_reset_and_gpu_hang_eviction(
    tmp_path: Path,
) -> None:
    """Idle 40s -> first request MUST reset stall timer; true busy hang >30s marks UNHEALTHY."""
    stub_hang = _FaultyStubReplica("stub-hang", tmp_path, hang_step_id=True)
    stub_hang.start()
    gw = RolloutGateway(
        replicas=[stub_hang.endpoint],
        config=GatewayConfig(
            stall_timeout_sec=30.0,
            health_interval_sec=60.0,
        ),
    )
    await gw.start()
    try:
        t0 = time.monotonic()
        # Probe while idle at t0 and again after 40s of idleness (> 30s stall timeout!).
        await gw.run_health_check_once(now=t0)
        await gw.run_health_check_once(now=t0 + 40.0)
        rec = gw.controller.router.replicas["stub-hang"]
        assert rec.state == ReplicaState.READY
        assert rec.busy_since_ts is None

        # Now send first request at t0 + 40s -> idle->busy resets stall timer!
        req_task = asyncio.create_task(
            gw.generate(
                GenerateReq(
                    req_id="hang-req",
                    rollout_ids=["rh"],
                    token_ids=[1, 2, 3],
                    sampling_params=SamplingParams(max_new_tokens=5),
                )
            )
        )
        await asyncio.sleep(0.02)
        # Immediately after becoming busy, health check at +5s MUST keep replica READY (no false hang!).
        now_busy = time.monotonic()
        await gw.run_health_check_once(now=now_busy + 5.0)
        assert rec.state == ReplicaState.READY

        # Once stalled > 30s while busy with unchanged last_step_id -> marked UNHEALTHY & retryable error!
        await gw.run_health_check_once(now=now_busy + 35.0)
        assert rec.state == ReplicaState.UNHEALTHY
        err_resp = await req_task
        assert err_resp.error_msg is not None and "retryable" in err_resp.error_msg
    finally:
        await gw.close()
        stub_hang.stop()


async def test_gateway_fastapi_http_end_to_end(tmp_path: Path) -> None:
    """Verify FastAPI /v1/health, /v1/generate (200 & 400), and /v1/control/update_weights."""
    cfg = _make_dory_config()
    m0 = _init_dory(cfg, seed=910)
    m1 = _init_dory(cfg, seed=911)
    weight_store = {"mem://v1": _export_stacked_weights(m1)}
    rep = _LiveReplicaHandle("http-rep", tmp_path, m0, weight_store)
    rep.start()

    gw = RolloutGateway(
        replicas=[rep.endpoint],
        config=GatewayConfig(max_replica_branches=4, health_interval_sec=0.5),
    )
    await gw.start()
    app = create_fastapi_app(gw)

    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            r_health = await client.get("/v1/health")
            assert r_health.status_code == 200
            assert r_health.json()["global_policy_version"] == 0

            # Valid TITO generate request.
            req = GenerateReq(
                req_id="http-1",
                rollout_ids=["rh1"],
                token_ids=[1, 2, 3, 4],
                n=1,
                sampling_params=SamplingParams(max_new_tokens=3, temperature=0.0),
            )
            r_gen = await client.post(
                "/v1/generate",
                content=msgspec.json.encode(req),
                headers={"content-type": "application/json"},
            )
            assert r_gen.status_code == 200
            resp = msgspec.json.decode(r_gen.content, type=GenerateResp)
            assert len(resp.branches[0].output_token_ids) == 3
            assert resp.branches[0].token_versions[0].policy_version == 0

            # Oversized n > max_replica_branches -> HTTP 400.
            bad_req = GenerateReq(
                req_id="http-bad",
                rollout_ids=[f"b{i}" for i in range(6)],
                token_ids=[1, 2],
                n=6,
            )
            r_bad = await client.post(
                "/v1/generate",
                content=msgspec.json.encode(bad_req),
                headers={"content-type": "application/json"},
            )
            assert r_bad.status_code == 400

            # Sync weights v0 -> v1 over HTTP.
            r_upd = await client.post(
                "/v1/control/update_weights",
                json={"target_policy_version": 1, "source_uri": "mem://v1"},
            )
            assert r_upd.status_code == 200
            assert r_upd.json()["ok"] is True
            assert r_upd.json()["global_version"] == 1

            # Subsequent generate runs on v1.
            req2 = GenerateReq(
                req_id="http-2",
                rollout_ids=["rh2"],
                token_ids=[1, 2, 3, 4],
                n=1,
                sampling_params=SamplingParams(max_new_tokens=2, temperature=0.0),
            )
            r_gen2 = await client.post(
                "/v1/generate",
                content=msgspec.json.encode(req2),
                headers={"content-type": "application/json"},
            )
            assert r_gen2.status_code == 200
            resp2 = msgspec.json.decode(r_gen2.content, type=GenerateResp)
            assert resp2.branches[0].token_versions[0].policy_version == 1

            # Duplicate sync_weights at v1 over HTTP returns 409 without harming the healthy replica.
            r_dup = await client.post(
                "/v1/control/update_weights",
                json={"target_policy_version": 1, "source_uri": "mem://v1"},
            )
            assert r_dup.status_code == 409
            assert r_dup.json()["ok"] is False
            assert r_dup.json()["dispatch_locked"] is False
            assert gw.controller.router.replicas["http-rep"].state == ReplicaState.READY
    finally:
        await gw.close()
        rep.stop()


async def test_gateway_duplicate_sync_weights_preserves_healthy_replicas(
    tmp_path: Path,
) -> None:
    """Regression 1: repeating sync_weights(v7) at v7 must NOT PAUSE or mark replicas UNHEALTHY."""
    cfg = _make_dory_config()
    m0 = _init_dory(cfg, seed=920)
    m7 = _init_dory(cfg, seed=921)
    weight_store = {"mem://v7": _export_stacked_weights(m7)}
    live = _LiveReplicaHandle("live-v7", tmp_path, m0, weight_store)
    stub = _FaultyStubReplica("stub-v7", tmp_path)
    live.start()
    stub.start()

    gw = RolloutGateway(
        replicas=[live.endpoint, stub.endpoint],
        config=GatewayConfig(control_rpc_timeout_sec=2.0, health_interval_sec=10.0),
    )
    await gw.start()
    try:
        r_ok = await gw.sync_weights(target_version=7, source_uri="mem://v7")
        assert r_ok.ok and r_ok.global_version == 7
        assert stub.pause_count == 1

        # Re-invoking with target_version == 7 or < 7 must short-circuit BEFORE PAUSE.
        for bad_ver in (7, 6):
            r_dup = await gw.sync_weights(target_version=bad_ver, source_uri="mem://v7")
            assert not r_dup.ok
            assert r_dup.global_version == 7
            assert not r_dup.dispatch_locked
            assert r_dup.failed_replicas == {}
            assert r_dup.error_msg is not None and "strictly greater" in r_dup.error_msg
            assert stub.pause_count == 1  # Zero PAUSE commands sent!
            assert gw.controller.router.replicas["live-v7"].state == ReplicaState.READY
            assert gw.controller.router.replicas["stub-v7"].state == ReplicaState.READY

        # Live replica still serves v7 requests cleanly after rejected duplicate sync.
        gw.controller.router.replicas["stub-v7"].state = ReplicaState.UNHEALTHY
        resp = await gw.generate(
            GenerateReq(
                req_id="post-dup-sync",
                rollout_ids=["r0"],
                token_ids=[1, 2, 3],
                sampling_params=SamplingParams(max_new_tokens=2, temperature=0.0),
            )
        )
        assert resp.req_id == "post-dup-sync"
        assert resp.branches[0].token_versions[0].policy_version == 7
    finally:
        await gw.close()
        live.stop()
        stub.stop()


async def test_gateway_req_id_queue_dedup_and_late_retry_response_isolation(
    tmp_path: Path,
) -> None:
    """Regression 2:
    (a) Duplicate req_id while queued MUST be rejected upfront without overwriting the original.
    (b) After replica A fails and same req_id is retried on replica B, replica A's late response
        AND a spoofed cross-replica response must be ignored; B's real response resolves the retry
        and leaves zero residual inflight branch quota.
    """
    stub_a = _FaultyStubReplica(
        "stub-a",
        tmp_path,
        data_reply_delay_sec=0.10,
        data_reply_tokens=[111],
    )
    stub_b = _FaultyStubReplica(
        "stub-b",
        tmp_path,
        data_reply_delay_sec=0.14,
        data_reply_tokens=[222],
    )
    stub_a.start()
    stub_b.start()

    gw = RolloutGateway(
        replicas=[stub_a.endpoint, stub_b.endpoint],
        config=GatewayConfig(max_replica_branches=4, health_interval_sec=10.0),
    )
    await gw.start()
    try:
        # (a) Enqueue req_id="dup-q" while dispatch is locked; second identical req_id raises.
        gw.controller._dispatch_locked = True
        t_first = asyncio.create_task(
            gw.generate(
                GenerateReq(
                    req_id="dup-q",
                    rollout_ids=["d0"],
                    token_ids=[1, 2, 3],
                    sampling_params=SamplingParams(max_new_tokens=1),
                )
            )
        )
        await asyncio.sleep(0.01)
        with pytest.raises(ValueError, match="Duplicate active req_id"):
            await gw.generate(
                GenerateReq(
                    req_id="dup-q",
                    rollout_ids=["d0"],
                    token_ids=[4, 5, 6],
                    sampling_params=SamplingParams(max_new_tokens=1),
                )
            )
        gw.controller._dispatch_locked = False
        gw.controller._try_dispatch_queued()
        first_resp = await t_first
        assert first_resp.req_id == "dup-q"
        assert gw.controller.router.replicas["stub-a"].inflight_branches == 0
        assert gw.controller.router.replicas["stub-b"].inflight_branches == 0

        # (b) Force first attempt of req_id="retry-me" (n=2) onto stub-a, fail stub-a before its
        #     100ms response arrives, then immediately retry req_id="retry-me" onto stub-b!
        gw.controller.router.replicas["stub-b"].state = ReplicaState.PAUSING
        t_attempt1 = asyncio.create_task(
            gw.generate(
                GenerateReq(
                    req_id="retry-me",
                    rollout_ids=["b0", "b1"],
                    token_ids=[10, 20],
                    n=2,
                    sampling_params=SamplingParams(max_new_tokens=1),
                )
            )
        )
        await asyncio.sleep(0.02)
        assert gw.controller.router.replicas["stub-a"].inflight_branches == 2

        # Fail stub-a while its Data response [111] is still in-flight!
        gw.controller._mark_unhealthy("stub-a", "injected fault", fail_inflight=True)
        err_resp = await t_attempt1
        assert err_resp.req_id == "retry-me"
        assert all(b.finish_reason == FinishReason.ERROR for b in err_resp.branches)
        assert gw.controller.router.replicas["stub-a"].inflight_branches == 0

        # Bring stub-b READY and retry with the EXACT SAME client req_id="retry-me".
        gw.controller.router.replicas["stub-b"].state = ReplicaState.READY
        t_attempt2 = asyncio.create_task(
            gw.generate(
                GenerateReq(
                    req_id="retry-me",
                    rollout_ids=["b0", "b1"],
                    token_ids=[10, 20],
                    n=2,
                    sampling_params=SamplingParams(max_new_tokens=1),
                )
            )
        )
        await asyncio.sleep(0.02)
        assert gw.controller.router.replicas["stub-b"].inflight_branches == 2
        assert len(gw.controller._inflight_by_dispatch) == 1
        b_dispatch_id = next(iter(gw.controller._inflight_by_dispatch.keys()))

        # Directly inject a cross-replica spoof bearing stub-b's dispatch_id from stub-a:
        # source-replica check MUST reject it!
        gw.controller._on_data_response(
            "stub-a",
            GenerateResp(
                req_id=b_dispatch_id,
                group_id=None,
                branches=[
                    BranchOutput(
                        rollout_id="b0",
                        output_token_ids=[999],
                        sampling_logprobs=[0.0],
                        token_versions=[
                            TokenVersionSpan(start_offset=0, length=1, policy_version=0)
                        ],
                        finish_reason=FinishReason.LENGTH,
                    ),
                    BranchOutput(
                        rollout_id="b1",
                        output_token_ids=[999],
                        sampling_logprobs=[0.0],
                        token_versions=[
                            TokenVersionSpan(start_offset=0, length=1, policy_version=0)
                        ],
                        finish_reason=FinishReason.LENGTH,
                    ),
                ],
            ),
        )
        assert not t_attempt2.done()
        assert gw.controller.router.replicas["stub-b"].inflight_branches == 2

        # Wait for BOTH stub-a's late [111] (~100ms) and stub-b's genuine [222] (~140ms).
        resp_retry = await asyncio.wait_for(t_attempt2, timeout=1.0)
        assert resp_retry.req_id == "retry-me"
        assert [b.output_token_ids for b in resp_retry.branches] == [[222], [222]]
        assert gw.controller.router.replicas["stub-a"].inflight_branches == 0
        assert gw.controller.router.replicas["stub-b"].inflight_branches == 0
        assert len(gw.controller._inflight_by_dispatch) == 0
        assert len(gw.controller._active_client_req_ids) == 0
    finally:
        await gw.close()
        stub_a.stop()
        stub_b.stop()


async def test_gateway_queue_timeout_fires_when_all_replicas_unhealthy_or_locked(
    tmp_path: Path,
) -> None:
    """Regression 3: waiting queue timeout (10ms) must trigger promptly even when all
    replicas are UNHEALTHY, dispatch is locked, and health_interval_sec is long.
    """
    stub = _FaultyStubReplica("stub-dead", tmp_path)
    stub.start()
    gw = RolloutGateway(
        replicas=[stub.endpoint],
        config=GatewayConfig(
            default_queue_timeout_sec=0.01,
            health_interval_sec=30.0,
        ),
    )
    await gw.start()
    try:
        gw.controller._mark_unhealthy("stub-dead", "all replicas down")
        gw.controller._dispatch_locked = True

        t0 = time.monotonic()
        with pytest.raises(TimeoutError, match="timed out in Gateway queue"):
            await asyncio.wait_for(
                gw.generate(
                    GenerateReq(
                        req_id="q-expire-down",
                        rollout_ids=["qe"],
                        token_ids=[1, 2, 3],
                        sampling_params=SamplingParams(max_new_tokens=1),
                    ),
                    queue_timeout_sec=0.01,
                ),
                timeout=0.07,
            )
        elapsed = time.monotonic() - t0
        assert elapsed < 0.07
        assert len(gw.controller.waiting_queue) == 0
        assert "q-expire-down" not in gw.controller._active_client_req_ids

        # Also verify run_health_check_once(now=future) expires queued items when 0 targets exist.
        t_manual = asyncio.create_task(
            gw.generate(
                GenerateReq(
                    req_id="q-expire-manual",
                    rollout_ids=["qm"],
                    token_ids=[1, 2, 3],
                    sampling_params=SamplingParams(max_new_tokens=1),
                ),
                queue_timeout_sec=5.0,
            )
        )
        await asyncio.sleep(0.01)
        await gw.run_health_check_once(now=time.monotonic() + 10.0)
        with pytest.raises(TimeoutError):
            await t_manual
        assert "q-expire-manual" not in gw.controller._active_client_req_ids
    finally:
        await gw.close()
        stub.stop()


async def test_gateway_undrained_preempted_settles_with_retryable_error_and_single_quota_release(
    tmp_path: Path,
) -> None:
    """Regression 4: when PAUSE ACK declares a preempted req whose Data never arrives,
    but the replica still succeeds UPDATE_WEIGHTS + RESUME, the caller must receive a
    retryable ERROR response and branch quota must be released exactly once.
    """
    stub = _FaultyStubReplica("stub-drop", tmp_path, drop_preempt_data=True)
    stub.start()
    gw = RolloutGateway(
        replicas=[stub.endpoint],
        config=GatewayConfig(
            max_replica_branches=4,
            control_rpc_timeout_sec=1.0,
            pause_drain_timeout_sec=0.05,
            health_interval_sec=10.0,
        ),
    )
    await gw.start()
    try:
        t_lost = asyncio.create_task(
            gw.generate(
                GenerateReq(
                    req_id="lost-partial",
                    rollout_ids=["lp0", "lp1", "lp2"],
                    token_ids=[1, 2, 3],
                    n=3,
                    sampling_params=SamplingParams(max_new_tokens=10),
                )
            )
        )
        await asyncio.sleep(0.02)
        assert gw.controller.router.replicas["stub-drop"].inflight_branches == 3
        old_dispatch_id = next(iter(gw.controller._inflight_by_dispatch.keys()))

        # Replica reports preempted_req_ids in PAUSE ACK, drops Data, yet updates & resumes v1!
        report = await gw.sync_weights(target_version=1, source_uri="mem://v1")
        assert report.ok is True
        assert report.global_version == 1
        assert report.resumed_replicas == ["stub-drop"]
        assert report.drained_preempted_ids == []
        assert report.undrained_preempted_ids == ["lost-partial"]

        # Original caller MUST settle immediately with retryable ERROR (never hang!).
        lost_resp = await asyncio.wait_for(t_lost, timeout=0.2)
        assert lost_resp.req_id == "lost-partial"
        assert len(lost_resp.branches) == 3
        assert all(b.finish_reason == FinishReason.ERROR for b in lost_resp.branches)
        assert lost_resp.error_msg is not None and "retryable" in lost_resp.error_msg

        # Quota released exactly once and req_id freed for retry.
        assert gw.controller.router.replicas["stub-drop"].inflight_branches == 0
        assert len(gw.controller._inflight_by_dispatch) == 0
        assert "lost-partial" not in gw.controller._active_client_req_ids

        # Simulate a stray late Data response for old_dispatch_id arriving after timeout:
        # must be ignored and must NOT double-release quota.
        gw.controller._on_data_response(
            "stub-drop",
            GenerateResp(
                req_id=old_dispatch_id,
                group_id=None,
                branches=[],
            ),
        )
        assert gw.controller.router.replicas["stub-drop"].inflight_branches == 0

        # Caller can immediately retry the same req_id under v1 cleanly.
        stub.data_reply_delay_sec = 0.01
        stub.data_reply_tokens = [42]
        retry_resp = await asyncio.wait_for(
            gw.generate(
                GenerateReq(
                    req_id="lost-partial",
                    rollout_ids=["lp0", "lp1", "lp2"],
                    token_ids=[1, 2, 3],
                    n=3,
                    sampling_params=SamplingParams(max_new_tokens=1),
                )
            ),
            timeout=1.0,
        )
        assert retry_resp.req_id == "lost-partial"
        assert [b.output_token_ids for b in retry_resp.branches] == [[42], [42], [42]]
        assert retry_resp.branches[0].token_versions[0].policy_version == 1
        assert gw.controller.router.replicas["stub-drop"].inflight_branches == 0
    finally:
        await gw.close()
        stub.stop()
