"""Component 1 controller: dual async ZMQ channels, synchronized weight sync, and health probes."""

from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass, field

import msgspec
import zmq
import zmq.asyncio

from rollinfer.gateway.queue import PriorityWaitingQueue, QueuedRequest, QueueFullError
from rollinfer.gateway.router import ReplicaEndpoint, ReplicaRecord, RolloutRouter
from rollinfer.protocol.control import (
    ControlAck,
    ControlCmd,
    HealthCmd,
    PauseCmd,
    PauseMode,
    ReplicaState,
    ResumeCmd,
    UpdateWeightsCmd,
)
from rollinfer.protocol.tito import BranchOutput, FinishReason, GenerateReq, GenerateResp


@dataclass
class GatewayConfig:
    max_queue_size: int = 1024
    default_queue_timeout_sec: float | None = 60.0
    max_replica_branches: int = 32
    sticky_branch_bonus: int = 4
    max_kv_ratio: float = 0.85
    sticky_kv_ratio: float = 0.95
    balanced_spillover_gap: int = 8
    pending_prefix_ttl_sec: float = 15.0
    pending_prefix_max_followers: int = 8
    affinity_ttl_sec: float = 300.0
    health_interval_sec: float = 0.5
    health_timeout_sec: float = 2.0
    max_health_failures: int = 2
    stall_timeout_sec: float = 30.0
    control_rpc_timeout_sec: float = 10.0
    pause_drain_timeout_sec: float = 3.0
    initial_policy_version: int = 0


@dataclass
class WeightSyncReport:
    """Detailed per-replica outcome of a pool-wide synchronized weight update."""

    ok: bool
    target_version: int
    global_version: int
    dispatch_locked: bool
    resumed_replicas: list[str]
    failed_replicas: dict[str, str]
    drained_preempted_ids: list[str]
    undrained_preempted_ids: list[str]


@dataclass
class _InflightEntry:
    req: GenerateReq
    replica_id: str
    future: asyncio.Future[GenerateResp]
    dispatched_ts: float


class ReplicaController:
    """Async CPU control plane managing Data/Control ZMQ links to all RolloutEngineCore replicas."""

    def __init__(
        self,
        replicas: list[ReplicaEndpoint],
        config: GatewayConfig | None = None,
    ) -> None:
        self.config = config or GatewayConfig()
        self.router = RolloutRouter(
            replicas=replicas,
            initial_policy_version=self.config.initial_policy_version,
            max_replica_branches=self.config.max_replica_branches,
            sticky_branch_bonus=self.config.sticky_branch_bonus,
            max_kv_ratio=self.config.max_kv_ratio,
            sticky_kv_ratio=self.config.sticky_kv_ratio,
            balanced_spillover_gap=self.config.balanced_spillover_gap,
            pending_prefix_ttl_sec=self.config.pending_prefix_ttl_sec,
            pending_prefix_max_followers=self.config.pending_prefix_max_followers,
            affinity_ttl_sec=self.config.affinity_ttl_sec,
        )
        self.waiting_queue = PriorityWaitingQueue(max_size=self.config.max_queue_size)

        self._ctx: zmq.asyncio.Context | None = None
        self._data_socks: dict[str, zmq.asyncio.Socket] = {}
        self._ctrl_socks: dict[str, zmq.asyncio.Socket] = {}
        self._tasks: list[asyncio.Task[None]] = []
        self._running = False

        self._dispatch_locked = False
        self._sync_lock = asyncio.Lock()
        self._health_lock = asyncio.Lock()
        self._in_control_rpc: set[str] = set()
        self._next_enqueue_seq = 1

        self._inflight_reqs: dict[str, _InflightEntry] = {}
        self._inflight_by_replica: dict[str, set[str]] = {
            ep.replica_id: set() for ep in replicas
        }
        self._ctrl_futures: dict[str, asyncio.Future[ControlAck]] = {}
        self._drain_events: dict[str, asyncio.Event] = {}

    @property
    def dispatch_locked(self) -> bool:
        return self._dispatch_locked

    @property
    def policy_version(self) -> int:
        return self.router.global_policy_version

    async def start(self) -> None:
        if self._running:
            return
        self._ctx = zmq.asyncio.Context()
        for rid, rec in self.router.replicas.items():
            d_sock = self._ctx.socket(zmq.DEALER)
            c_sock = self._ctx.socket(zmq.DEALER)
            d_sock.setsockopt(zmq.LINGER, 0)
            c_sock.setsockopt(zmq.LINGER, 0)
            d_sock.connect(rec.data_addr)
            c_sock.connect(rec.control_addr)
            self._data_socks[rid] = d_sock
            self._ctrl_socks[rid] = c_sock

        self._running = True
        for rid in self.router.replicas:
            self._tasks.append(
                asyncio.create_task(self._data_recv_loop(rid), name=f"gw-data-{rid}")
            )
            self._tasks.append(
                asyncio.create_task(self._ctrl_recv_loop(rid), name=f"gw-ctrl-{rid}")
            )

        # Perform initial health probe so healthy replicas enter READY immediately.
        await self.run_health_check_once()
        self._tasks.append(
            asyncio.create_task(self._health_loop(), name="gw-health-loop")
        )

    async def close(self) -> None:
        self._running = False
        for t in self._tasks:
            t.cancel()
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks.clear()

        for item in self.waiting_queue.pop_all():
            if not item.future.done():
                item.future.set_exception(RuntimeError("Gateway shutting down"))
        for entry in list(self._inflight_reqs.values()):
            if not entry.future.done():
                entry.future.set_exception(RuntimeError("Gateway shutting down"))
        self._inflight_reqs.clear()
        for fut in self._ctrl_futures.values():
            if not fut.done():
                fut.set_exception(RuntimeError("Gateway shutting down"))
        self._ctrl_futures.clear()

        for sock in list(self._data_socks.values()) + list(self._ctrl_socks.values()):
            sock.close()
        self._data_socks.clear()
        self._ctrl_socks.clear()
        if self._ctx is not None:
            self._ctx.term()
            self._ctx = None

    # --- Background recv loops ---

    async def _data_recv_loop(self, replica_id: str) -> None:
        sock = self._data_socks[replica_id]
        while self._running:
            try:
                frames = await sock.recv_multipart()
            except asyncio.CancelledError:
                break
            except zmq.ZMQError:
                if not self._running:
                    break
                continue
            resp = msgspec.msgpack.decode(frames[-1], type=GenerateResp)
            self._on_data_response(replica_id, resp)

    def _on_data_response(self, replica_id: str, resp: GenerateResp) -> None:
        entry = self._inflight_reqs.pop(resp.req_id, None)
        self._inflight_by_replica[replica_id].discard(resp.req_id)
        now = time.monotonic()
        if entry is not None:
            self.router.record_completion(replica_id, entry.req.n, now)
            if not entry.future.done():
                entry.future.set_result(resp)
        ev = self._drain_events.pop(resp.req_id, None)
        if ev is not None:
            ev.set()
        self._try_dispatch_queued()

    async def _ctrl_recv_loop(self, replica_id: str) -> None:
        _ = replica_id
        sock = self._ctrl_socks[replica_id]
        while self._running:
            try:
                frames = await sock.recv_multipart()
            except asyncio.CancelledError:
                break
            except zmq.ZMQError:
                if not self._running:
                    break
                continue
            ack = msgspec.msgpack.decode(frames[-1], type=ControlAck)
            fut = self._ctrl_futures.pop(ack.cmd_id, None)
            if fut is not None and not fut.done():
                fut.set_result(ack)

    async def _send_control_rpc(
        self, replica_id: str, cmd: ControlCmd, timeout_sec: float
    ) -> ControlAck:
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[ControlAck] = loop.create_future()
        self._ctrl_futures[cmd.cmd_id] = fut
        sock = self._ctrl_socks[replica_id]
        await sock.send(msgspec.msgpack.encode(cmd))
        try:
            return await asyncio.wait_for(fut, timeout=timeout_sec)
        except TimeoutError:
            self._ctrl_futures.pop(cmd.cmd_id, None)
            raise

    # --- Dispatch and queueing ---

    def _dispatch_to_replica_sync(
        self, replica_id: str, req: GenerateReq, future: asyncio.Future[GenerateResp]
    ) -> None:
        """Synchronously register inflight state and queue Data ZMQ send without awaiting,
        guaranteeing zero race with sync_weights() setting _dispatch_locked = True.
        """
        now = time.monotonic()
        self.router.record_dispatch(replica_id, req, now)
        self._inflight_reqs[req.req_id] = _InflightEntry(
            req=req, replica_id=replica_id, future=future, dispatched_ts=now
        )
        self._inflight_by_replica[replica_id].add(req.req_id)
        payload = msgspec.msgpack.encode(req)
        # Non-blocking send onto DEALER queue (sync under single-threaded asyncio loop).
        self._data_socks[replica_id].send(payload, flags=zmq.NOBLOCK)

    def _expire_waiting_queue(self) -> None:
        now = time.monotonic()
        for expired in self.waiting_queue.pop_expired(now):
            if not expired.future.done():
                expired.future.set_exception(
                    TimeoutError(
                        f"Request '{expired.req.req_id}' timed out in Gateway queue"
                    )
                )

    def _try_dispatch_queued(self) -> None:
        if self._dispatch_locked or not self._running:
            return
        self._expire_waiting_queue()
        now = time.monotonic()
        requeue: list[QueuedRequest] = []
        while len(self.waiting_queue) > 0:
            item = self.waiting_queue.pop()
            assert item is not None
            if item.future.done():
                continue
            target = self.router.select_replica(item.req, now)
            if target is None:
                requeue.append(item)
                # Keep checking only if an older/smaller-n request could fit; preserve strict
                # head-of-line Staleness order by stopping once oldest cannot be admitted.
                break
            self._dispatch_to_replica_sync(target, item.req, item.future)
        for item in requeue:
            self.waiting_queue.push(item)

    async def generate(
        self, req: GenerateReq, queue_timeout_sec: float | None = None
    ) -> GenerateResp:
        """Submit a TITO GenerateReq through routing / priority queue and await response."""
        req.validate()
        self.router.validate_request_capacity(req)
        if req.req_id in self._inflight_reqs:
            raise ValueError(f"Duplicate in-flight req_id '{req.req_id}'")

        loop = asyncio.get_running_loop()
        fut: asyncio.Future[GenerateResp] = loop.create_future()
        now = time.monotonic()

        # Synchronous check + dispatch with zero await between lock check and ZMQ send.
        if not self._dispatch_locked and len(self.waiting_queue) == 0:
            target = self.router.select_replica(req, now)
            if target is not None:
                self._dispatch_to_replica_sync(target, req, fut)
                return await fut

        timeout = (
            self.config.default_queue_timeout_sec
            if queue_timeout_sec is None
            else queue_timeout_sec
        )
        queued = QueuedRequest(
            req=req,
            future=fut,
            enqueue_ts=now,
            enqueue_seq=self._next_enqueue_seq,
            timeout_sec=timeout,
        )
        self._next_enqueue_seq += 1
        self.waiting_queue.push(queued)
        self._try_dispatch_queued()
        return await fut

    # --- Failure isolation & health probing ---

    def _mark_unhealthy(self, replica_id: str, reason: str, fail_inflight: bool = True) -> None:
        rec = self.router.replicas[replica_id]
        rec.state = ReplicaState.UNHEALTHY
        rec.busy_since_ts = None
        if not fail_inflight:
            return
        remaining_ids = list(self._inflight_by_replica[replica_id])
        now = time.monotonic()
        for req_id in remaining_ids:
            entry = self._inflight_reqs.pop(req_id, None)
            self._inflight_by_replica[replica_id].discard(req_id)
            if entry is None:
                continue
            self.router.record_completion(replica_id, entry.req.n, now)
            if not entry.future.done():
                err_resp = GenerateResp(
                    req_id=entry.req.req_id,
                    group_id=entry.req.group_id,
                    branches=[
                        BranchOutput(
                            rollout_id=rid,
                            output_token_ids=[],
                            sampling_logprobs=[],
                            token_versions=[],
                            finish_reason=FinishReason.ERROR,
                        )
                        for rid in entry.req.rollout_ids
                    ],
                    error_msg=f"Replica '{replica_id}' unhealthy ({reason}); retryable",
                )
                entry.future.set_result(err_resp)
            ev = self._drain_events.pop(req_id, None)
            if ev is not None:
                ev.set()

    async def run_health_check_once(self, now: float | None = None) -> None:
        """Probe all non-UNHEALTHY replicas not currently under sync_weights control RPC."""
        async with self._health_lock:
            probe_now = time.monotonic() if now is None else now
            targets = [
                rid
                for rid, rec in self.router.replicas.items()
                if rec.state != ReplicaState.UNHEALTHY
                and rid not in self._in_control_rpc
            ]
            if not targets:
                return

            async def _probe_one(rid: str) -> None:
                rec = self.router.replicas[rid]
                cmd = HealthCmd(cmd_id=f"health-{rid}-{uuid.uuid4().hex[:8]}")
                try:
                    ack = await self._send_control_rpc(
                        rid, cmd, timeout_sec=self.config.health_timeout_sec
                    )
                except Exception as exc:
                    if rid in self._in_control_rpc or rec.state == ReplicaState.UNHEALTHY:
                        return
                    rec.consecutive_health_failures += 1
                    if rec.consecutive_health_failures >= self.config.max_health_failures:
                        self._mark_unhealthy(rid, f"health probe failed: {exc}")
                    return

                # Re-check after await: never revive an UNHEALTHY replica or clobber sync_weights.
                if rid in self._in_control_rpc or rec.state == ReplicaState.UNHEALTHY:
                    return

                rec.last_heartbeat_ts = probe_now
                if not ack.ok or ack.health is None or ack.state == ReplicaState.UNHEALTHY:
                    rec.consecutive_health_failures += 1
                    if (
                        ack.state == ReplicaState.UNHEALTHY
                        or rec.consecutive_health_failures >= self.config.max_health_failures
                    ):
                        self._mark_unhealthy(
                            rid, ack.error_msg or f"reported state={ack.state}"
                        )
                    return

                snap = ack.health
                rec.consecutive_health_failures = 0
                rec.state = snap.state
                rec.policy_version = snap.policy_version
                rec.running_reqs = snap.running_reqs
                rec.waiting_reqs = snap.waiting_reqs
                rec.kv_usage_ratio = snap.kv_usage_ratio

                # Stall detection: ONLY check READY replicas that are actively busy, and reset
                # last_step_advance_ts when transitioning idle -> busy!
                is_busy = (rec.state == ReplicaState.READY) and (
                    rec.running_reqs > 0 or rec.inflight_branches > 0
                )
                if not is_busy:
                    rec.busy_since_ts = None
                    rec.last_step_id = snap.last_step_id
                else:
                    if rec.busy_since_ts is None:
                        rec.busy_since_ts = probe_now
                        rec.last_step_advance_ts = probe_now
                        rec.last_step_id = snap.last_step_id
                    elif snap.last_step_id > rec.last_step_id:
                        rec.last_step_id = snap.last_step_id
                        rec.last_step_advance_ts = probe_now
                    elif (probe_now - rec.last_step_advance_ts) > self.config.stall_timeout_sec:
                        self._mark_unhealthy(
                            rid,
                            f"GPU step stalled at last_step_id={rec.last_step_id} "
                            f"for >{self.config.stall_timeout_sec}s",
                        )

            await asyncio.gather(*(_probe_one(rid) for rid in targets))
            self._expire_waiting_queue()
            self._try_dispatch_queued()

    async def _health_loop(self) -> None:
        while self._running:
            try:
                await asyncio.sleep(self.config.health_interval_sec)
                if not self._running:
                    break
                await self.run_health_check_once()
            except asyncio.CancelledError:
                break

    # --- Pool-wide synchronized weight update ---

    async def sync_weights(
        self,
        target_version: int,
        source_uri: str,
        pause_mode: PauseMode = PauseMode.PREEMPT_RETURN,
        preempt_waiting: bool = True,
    ) -> WeightSyncReport:
        """Synchronized pool-wide PAUSE -> drain PREEMPTED -> UPDATE_WEIGHTS -> confirmed RESUME.

        - Only replicas confirming RESUME(ok=True, state=READY, policy_version=target_version)
          return to routing.
        - Waits in a bounded drain window for all preempted_req_ids reported in PAUSE ACKs
          so ACK-before-Data delivery never drops partial rollouts.
        - If 0 replicas confirm READY, keeps dispatch_locked=True without advancing global version.
        """
        async with self._sync_lock:
            self._dispatch_locked = True
            target_rids = [
                rid
                for rid, rec in self.router.replicas.items()
                if rec.state != ReplicaState.UNHEALTHY
            ]
            self._in_control_rpc.update(target_rids)
            failed_replicas: dict[str, str] = {}
            paused_rids: list[str] = []
            expected_preempted: list[str] = []

            try:
                # 1. Broadcast PAUSE to all healthy replicas.
                async def _do_pause(rid: str) -> tuple[str, ControlAck | Exception]:
                    cmd = PauseCmd(
                        cmd_id=f"pause-{rid}-{uuid.uuid4().hex[:8]}",
                        mode=pause_mode,
                        preempt_waiting=preempt_waiting,
                    )
                    try:
                        ack = await self._send_control_rpc(
                            rid, cmd, timeout_sec=self.config.control_rpc_timeout_sec
                        )
                        return rid, ack
                    except Exception as exc:
                        return rid, exc

                pause_results = await asyncio.gather(
                    *(_do_pause(rid) for rid in target_rids)
                )
                for rid, res in pause_results:
                    if isinstance(res, Exception):
                        failed_replicas[rid] = f"PAUSE failed: {res}"
                        self._mark_unhealthy(rid, failed_replicas[rid], fail_inflight=False)
                    elif not res.ok or res.state != ReplicaState.PAUSING:
                        failed_replicas[rid] = (
                            f"PAUSE rejected: ok={res.ok}, state={res.state}, err={res.error_msg}"
                        )
                        self._mark_unhealthy(rid, failed_replicas[rid], fail_inflight=False)
                    else:
                        self.router.replicas[rid].state = ReplicaState.PAUSING
                        paused_rids.append(rid)
                        expected_preempted.extend(res.preempted_req_ids)

                # 2. Bounded drain window for Data ZMQ delivery of all ACK-reported PREEMPTED reqs
                #    (handles Control ACK arriving ahead of Data frames cleanly).
                drained_ids: list[str] = []
                undrained_ids: list[str] = []
                wait_events: dict[str, asyncio.Event] = {}
                for req_id in expected_preempted:
                    if req_id not in self._inflight_reqs:
                        drained_ids.append(req_id)
                    else:
                        ev = asyncio.Event()
                        self._drain_events[req_id] = ev
                        wait_events[req_id] = ev

                if wait_events:
                    deadline = time.monotonic() + self.config.pause_drain_timeout_sec
                    for req_id, ev in wait_events.items():
                        rem = max(0.0, deadline - time.monotonic())
                        try:
                            await asyncio.wait_for(ev.wait(), timeout=rem)
                            drained_ids.append(req_id)
                        except TimeoutError:
                            self._drain_events.pop(req_id, None)
                            if req_id not in self._inflight_reqs:
                                drained_ids.append(req_id)
                            else:
                                undrained_ids.append(req_id)

                # 3. Broadcast UPDATE_WEIGHTS to all successfully paused replicas.
                updated_rids: list[str] = []

                async def _do_update(rid: str) -> tuple[str, ControlAck | Exception]:
                    cmd = UpdateWeightsCmd(
                        cmd_id=f"upd-{rid}-v{target_version}-{uuid.uuid4().hex[:8]}",
                        target_policy_version=target_version,
                        source_uri=source_uri,
                    )
                    self.router.replicas[rid].state = ReplicaState.UPDATING_WEIGHTS
                    try:
                        ack = await self._send_control_rpc(
                            rid, cmd, timeout_sec=self.config.control_rpc_timeout_sec
                        )
                        return rid, ack
                    except Exception as exc:
                        return rid, exc

                update_results = await asyncio.gather(
                    *(_do_update(rid) for rid in paused_rids)
                )
                for rid, res in update_results:
                    if isinstance(res, Exception):
                        failed_replicas[rid] = f"UPDATE_WEIGHTS failed: {res}"
                        self._mark_unhealthy(rid, failed_replicas[rid], fail_inflight=False)
                    elif not res.ok or res.policy_version != target_version:
                        failed_replicas[rid] = (
                            f"UPDATE_WEIGHTS rejected: ok={res.ok}, state={res.state}, "
                            f"ver={res.policy_version}, err={res.error_msg}"
                        )
                        self._mark_unhealthy(rid, failed_replicas[rid], fail_inflight=False)
                    else:
                        rec = self.router.replicas[rid]
                        rec.state = ReplicaState.PAUSING
                        rec.policy_version = target_version
                        updated_rids.append(rid)

                # 4. Broadcast RESUME and admit ONLY replicas confirming READY @ target_version.
                resumed_rids: list[str] = []

                async def _do_resume(rid: str) -> tuple[str, ControlAck | Exception]:
                    cmd = ResumeCmd(
                        cmd_id=f"res-{rid}-v{target_version}-{uuid.uuid4().hex[:8]}",
                        new_policy_version=target_version,
                    )
                    try:
                        ack = await self._send_control_rpc(
                            rid, cmd, timeout_sec=self.config.control_rpc_timeout_sec
                        )
                        return rid, ack
                    except Exception as exc:
                        return rid, exc

                resume_results = await asyncio.gather(
                    *(_do_resume(rid) for rid in updated_rids)
                )
                for rid, res in resume_results:
                    if isinstance(res, Exception):
                        failed_replicas[rid] = f"RESUME failed: {res}"
                        self._mark_unhealthy(rid, failed_replicas[rid], fail_inflight=False)
                    elif (
                        not res.ok
                        or res.state != ReplicaState.READY
                        or res.policy_version != target_version
                    ):
                        failed_replicas[rid] = (
                            f"RESUME rejected: ok={res.ok}, state={res.state}, "
                            f"ver={res.policy_version}, err={res.error_msg}"
                        )
                        self._mark_unhealthy(rid, failed_replicas[rid], fail_inflight=False)
                    else:
                        rec = self.router.replicas[rid]
                        rec.state = ReplicaState.READY
                        rec.policy_version = target_version
                        rec.busy_since_ts = None
                        resumed_rids.append(rid)

                # 5. Fail only remaining UNRESOLVED inflight futures on failed replicas (never
                #    touch already-delivered PREEMPTED partial rollouts).
                for rid, reason in failed_replicas.items():
                    self._mark_unhealthy(rid, reason, fail_inflight=True)

                # 6. Advance global version and unlock dispatch ONLY if >= 1 replica confirmed READY.
                if resumed_rids:
                    self.router.on_policy_version_bumped(target_version)
                    self._dispatch_locked = False
                    ok = True
                else:
                    # Keep dispatch locked; do NOT advance global version when 0 replicas confirmed!
                    self._dispatch_locked = True
                    ok = False

                return WeightSyncReport(
                    ok=ok,
                    target_version=target_version,
                    global_version=self.router.global_policy_version,
                    dispatch_locked=self._dispatch_locked,
                    resumed_replicas=resumed_rids,
                    failed_replicas=failed_replicas,
                    drained_preempted_ids=drained_ids,
                    undrained_preempted_ids=undrained_ids,
                )
            finally:
                self._in_control_rpc.clear()
                if not self._dispatch_locked:
                    self._try_dispatch_queued()

    def get_health_summary(self) -> dict[str, object]:
        return {
            "global_policy_version": self.router.global_policy_version,
            "dispatch_locked": self._dispatch_locked,
            "queued_reqs": len(self.waiting_queue),
            "inflight_reqs": len(self._inflight_reqs),
            "replicas": {
                rid: {
                    "state": rec.state.value,
                    "policy_version": rec.policy_version,
                    "last_step_id": rec.last_step_id,
                    "running_reqs": rec.running_reqs,
                    "waiting_reqs": rec.waiting_reqs,
                    "inflight_branches": rec.inflight_branches,
                    "kv_usage_ratio": rec.kv_usage_ratio,
                }
                for rid, rec in self.router.replicas.items()
            },
        }
