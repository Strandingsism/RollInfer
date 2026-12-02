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
    SleepCmd,
    UpdateWeightsCmd,
    WakeCmd,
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
    error_msg: str | None = None
    staged_policy_version: int | None = None


@dataclass
class SleepWakeReport:
    """Outcome of a pool-wide SLEEP or WAKE control command."""

    ok: bool
    tags: list[str]
    global_version: int
    staged_policy_version: int | None
    dispatch_locked: bool
    failed_replicas: dict[str, str]
    error_msg: str | None = None


_VALID_SLEEP_TAGS = frozenset({"kv_cache", "weights"})
_SKIP_HEALTH_STATES = frozenset(
    {
        ReplicaState.UNHEALTHY,
        ReplicaState.PAUSING,
        ReplicaState.UPDATING_WEIGHTS,
        ReplicaState.SLEEPING,
        ReplicaState.WAKING,
    }
)


@dataclass
class _InflightEntry:
    dispatch_id: str
    client_req_id: str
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
        self._staged_policy_version: int | None = None
        self._sync_lock = asyncio.Lock()
        self._health_lock = asyncio.Lock()
        self._in_control_rpc: set[str] = set()
        self._next_enqueue_seq = 1
        self._next_dispatch_seq = 1

        # Client req_ids occupied from enqueue until terminal settlement.
        self._active_client_req_ids: set[str] = set()
        # Wire dispatch_id -> _InflightEntry (strictly unique per dispatch attempt).
        self._inflight_by_dispatch: dict[str, _InflightEntry] = {}
        self._inflight_by_replica: dict[str, set[str]] = {
            ep.replica_id: set() for ep in replicas
        }
        self._ctrl_futures: dict[str, asyncio.Future[ControlAck]] = {}
        self._drain_events: dict[str, asyncio.Event] = {}
        self._queue_expiry_timer: asyncio.TimerHandle | None = None

    @property
    def dispatch_locked(self) -> bool:
        return self._dispatch_locked

    @property
    def policy_version(self) -> int:
        return self.router.global_policy_version

    @property
    def staged_policy_version(self) -> int | None:
        return self._staged_policy_version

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
        if self._queue_expiry_timer is not None:
            self._queue_expiry_timer.cancel()
            self._queue_expiry_timer = None
        for t in self._tasks:
            t.cancel()
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks.clear()

        for item in self.waiting_queue.pop_all():
            self._active_client_req_ids.discard(item.req.req_id)
            if not item.future.done():
                item.future.set_exception(RuntimeError("Gateway shutting down"))
        for entry in list(self._inflight_by_dispatch.values()):
            self._active_client_req_ids.discard(entry.client_req_id)
            if not entry.future.done():
                entry.future.set_exception(RuntimeError("Gateway shutting down"))
        self._inflight_by_dispatch.clear()
        for s in self._inflight_by_replica.values():
            s.clear()
        self._active_client_req_ids.clear()
        self._drain_events.clear()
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
        dispatch_id = resp.req_id
        entry = self._inflight_by_dispatch.get(dispatch_id)
        if entry is None or entry.replica_id != replica_id:
            # Ignore late, duplicate, or cross-replica responses so they can never
            # resolve a retried attempt or corrupt branch accounting.
            return
        self._inflight_by_dispatch.pop(dispatch_id, None)
        self._inflight_by_replica[replica_id].discard(dispatch_id)
        self._active_client_req_ids.discard(entry.client_req_id)
        now = time.monotonic()
        self.router.record_completion(replica_id, entry.req.n, now)
        if not entry.future.done():
            client_resp = msgspec.structs.replace(resp, req_id=entry.client_req_id)
            entry.future.set_result(client_resp)
        ev = self._drain_events.pop(dispatch_id, None)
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
    ) -> str:
        """Synchronously send a unique per-dispatch wire ID and register inflight state
        without awaiting, guaranteeing zero race with sync_weights() setting _dispatch_locked.
        """
        dispatch_id = f"{req.req_id}::d{self._next_dispatch_seq}"
        self._next_dispatch_seq += 1
        wire_req = msgspec.structs.replace(req, req_id=dispatch_id)
        payload = msgspec.msgpack.encode(wire_req)
        # Non-blocking send onto DEALER queue (sync under single-threaded asyncio loop).
        self._data_socks[replica_id].send(payload, flags=zmq.NOBLOCK)
        now = time.monotonic()
        self.router.record_dispatch(replica_id, req, now)
        self._inflight_by_dispatch[dispatch_id] = _InflightEntry(
            dispatch_id=dispatch_id,
            client_req_id=req.req_id,
            req=req,
            replica_id=replica_id,
            future=future,
            dispatched_ts=now,
        )
        self._inflight_by_replica[replica_id].add(dispatch_id)
        return dispatch_id

    def _schedule_queue_expiry_timer(self) -> None:
        """Arm an event-driven timer for the earliest queued deadline, independent of
        replica liveness, health probe intervals, or dispatch lock state.
        """
        if self._queue_expiry_timer is not None:
            self._queue_expiry_timer.cancel()
            self._queue_expiry_timer = None
        if not self._running:
            return
        next_dl = self.waiting_queue.next_deadline()
        if next_dl is None:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        delay = max(0.0, next_dl - time.monotonic())
        self._queue_expiry_timer = loop.call_later(delay, self._on_queue_expiry_timer)

    def _on_queue_expiry_timer(self) -> None:
        self._queue_expiry_timer = None
        self._expire_waiting_queue()

    def _expire_waiting_queue(self, now: float | None = None) -> None:
        check_now = time.monotonic() if now is None else now
        for expired in self.waiting_queue.pop_expired(check_now):
            self._active_client_req_ids.discard(expired.req.req_id)
            if not expired.future.done():
                expired.future.set_exception(
                    TimeoutError(
                        f"Request '{expired.req.req_id}' timed out in Gateway queue"
                    )
                )
        self._schedule_queue_expiry_timer()

    def _try_dispatch_queued(self) -> None:
        # Always enforce waiting-queue expiration even while dispatch is locked or replicas are down.
        self._expire_waiting_queue()
        if self._dispatch_locked or not self._running:
            return
        now = time.monotonic()
        requeue: list[QueuedRequest] = []
        while len(self.waiting_queue) > 0:
            item = self.waiting_queue.pop()
            assert item is not None
            if item.future.done():
                self._active_client_req_ids.discard(item.req.req_id)
                continue
            target = self.router.select_replica(item.req, now)
            if target is None:
                requeue.append(item)
                # Preserve strict head-of-line Staleness order once oldest cannot be admitted.
                break
            self._dispatch_to_replica_sync(target, item.req, item.future)
        for item in requeue:
            self.waiting_queue.push(item)
        self._schedule_queue_expiry_timer()

    async def generate(
        self, req: GenerateReq, queue_timeout_sec: float | None = None
    ) -> GenerateResp:
        """Submit a TITO GenerateReq through routing / priority queue and await response."""
        req.validate()
        self.router.validate_request_capacity(req)
        if req.req_id in self._active_client_req_ids:
            raise ValueError(f"Duplicate active req_id '{req.req_id}'")

        loop = asyncio.get_running_loop()
        fut: asyncio.Future[GenerateResp] = loop.create_future()
        now = time.monotonic()
        # Reserve client req_id upfront from enqueue through terminal settlement.
        self._active_client_req_ids.add(req.req_id)

        # Synchronous check + dispatch with zero await between lock check and ZMQ send.
        if not self._dispatch_locked and len(self.waiting_queue) == 0:
            target = self.router.select_replica(req, now)
            if target is not None:
                try:
                    self._dispatch_to_replica_sync(target, req, fut)
                except Exception:
                    self._active_client_req_ids.discard(req.req_id)
                    raise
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
        try:
            self.waiting_queue.push(queued)
        except Exception:
            self._active_client_req_ids.discard(req.req_id)
            raise
        self._try_dispatch_queued()
        try:
            return await fut
        except asyncio.CancelledError:
            if self.waiting_queue.remove_by_future(fut):
                self._active_client_req_ids.discard(req.req_id)
                self._schedule_queue_expiry_timer()
            raise

    # --- Failure isolation & health probing ---

    def _fail_inflight_dispatch(self, dispatch_id: str, error_msg: str) -> bool:
        """Atomically settle one in-flight dispatch with a retryable ERROR GenerateResp,
        releasing branch quota and client req_id ownership exactly once.
        """
        entry = self._inflight_by_dispatch.pop(dispatch_id, None)
        if entry is None:
            return False
        self._inflight_by_replica[entry.replica_id].discard(dispatch_id)
        self._active_client_req_ids.discard(entry.client_req_id)
        ev = self._drain_events.pop(dispatch_id, None)
        self.router.record_completion(entry.replica_id, entry.req.n, time.monotonic())
        if not entry.future.done():
            err_resp = GenerateResp(
                req_id=entry.client_req_id,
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
                error_msg=error_msg,
            )
            entry.future.set_result(err_resp)
        if ev is not None:
            ev.set()
        return True

    def _mark_unhealthy(self, replica_id: str, reason: str, fail_inflight: bool = True) -> None:
        rec = self.router.replicas[replica_id]
        rec.state = ReplicaState.UNHEALTHY
        rec.busy_since_ts = None
        if not fail_inflight:
            return
        remaining_ids = list(self._inflight_by_replica[replica_id])
        error_msg = f"Replica '{replica_id}' unhealthy ({reason}); retryable"
        for dispatch_id in remaining_ids:
            self._fail_inflight_dispatch(dispatch_id, error_msg)

    async def run_health_check_once(self, now: float | None = None) -> None:
        """Probe active/starting replicas, skipping pausing/updating/sleeping/waking replicas."""
        async with self._health_lock:
            probe_now = time.monotonic() if now is None else now
            targets = [
                rid
                for rid, rec in self.router.replicas.items()
                if rec.state not in _SKIP_HEALTH_STATES
                and rid not in self._in_control_rpc
            ]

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

            if targets:
                await asyncio.gather(*(_probe_one(rid) for rid in targets))
            # Always expire waiting requests even when 0 replicas are healthy/probeable.
            self._expire_waiting_queue(now=probe_now)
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

    # --- Pool-wide synchronized weight update & SLEEP / WAKE ---

    async def _pause_and_drain(
        self,
        pause_rids: list[str],
        pause_mode: PauseMode,
        preempt_waiting: bool,
        failed_replicas: dict[str, str],
    ) -> tuple[list[str], list[str], list[str]]:
        """Broadcast PAUSE to pause_rids and drain all ACK-reported PREEMPTED frames."""
        if not pause_rids:
            return [], [], []
        pause_rids_set = set(pause_rids)
        paused_dispatch_meta: dict[str, tuple[str, str]] = {
            did: (entry.replica_id, entry.client_req_id)
            for did, entry in self._inflight_by_dispatch.items()
            if entry.replica_id in pause_rids_set
        }
        paused_rids: list[str] = []
        expected_preempted: list[tuple[str, str]] = []
        seen_preempted: set[str] = set()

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

        pause_results = await asyncio.gather(*(_do_pause(rid) for rid in pause_rids))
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
                for pre_did in res.preempted_req_ids:
                    meta = paused_dispatch_meta.get(pre_did)
                    if meta is not None and meta[0] != rid:
                        continue
                    if pre_did not in seen_preempted:
                        seen_preempted.add(pre_did)
                        expected_preempted.append((rid, pre_did))

        def _client_id_for(dispatch_id: str) -> str:
            meta = paused_dispatch_meta.get(dispatch_id)
            if meta is not None:
                return meta[1]
            entry = self._inflight_by_dispatch.get(dispatch_id)
            if entry is not None:
                return entry.client_req_id
            return dispatch_id

        drained_ids: list[str] = []
        undrained_ids: list[str] = []
        wait_events: dict[str, tuple[str, asyncio.Event]] = {}
        for rid, dispatch_id in expected_preempted:
            if dispatch_id not in self._inflight_by_dispatch:
                drained_ids.append(_client_id_for(dispatch_id))
            else:
                ev = asyncio.Event()
                self._drain_events[dispatch_id] = ev
                wait_events[dispatch_id] = (rid, ev)

        if wait_events:
            deadline = time.monotonic() + self.config.pause_drain_timeout_sec
            for dispatch_id, (rid, ev) in wait_events.items():
                rem = max(0.0, deadline - time.monotonic())
                try:
                    await asyncio.wait_for(ev.wait(), timeout=rem)
                    drained_ids.append(_client_id_for(dispatch_id))
                except TimeoutError:
                    self._drain_events.pop(dispatch_id, None)
                    settled = self._fail_inflight_dispatch(
                        dispatch_id,
                        f"Preempted partial rollout on replica '{rid}' timed out "
                        f"during PAUSE drain; retryable",
                    )
                    if settled:
                        undrained_ids.append(_client_id_for(dispatch_id))
                    else:
                        drained_ids.append(_client_id_for(dispatch_id))

        return paused_rids, drained_ids, undrained_ids

    async def sleep(
        self,
        tags: list[str],
        pause_mode: PauseMode = PauseMode.PREEMPT_RETURN,
        preempt_waiting: bool = True,
    ) -> SleepWakeReport:
        """Pause active replicas if needed, offload requested tags, and keep dispatch locked."""
        tag_set = set(tags)
        if not tag_set or not tag_set.issubset(_VALID_SLEEP_TAGS):
            return SleepWakeReport(
                ok=False,
                tags=list(tags),
                global_version=self.router.global_policy_version,
                staged_policy_version=self._staged_policy_version,
                dispatch_locked=self._dispatch_locked,
                failed_replicas={},
                error_msg=(
                    f"Invalid sleep tags {tags}; expected non-empty subset of "
                    f"{sorted(_VALID_SLEEP_TAGS)}"
                ),
            )

        async with self._sync_lock:
            target_rids = [
                rid
                for rid, rec in self.router.replicas.items()
                if rec.state != ReplicaState.UNHEALTHY
            ]
            if not target_rids:
                return SleepWakeReport(
                    ok=False,
                    tags=list(tags),
                    global_version=self.router.global_policy_version,
                    staged_policy_version=self._staged_policy_version,
                    dispatch_locked=self._dispatch_locked,
                    failed_replicas={},
                    error_msg="No healthy replicas available for sleep",
                )

            self._dispatch_locked = True
            self._in_control_rpc.update(target_rids)
            failed_replicas: dict[str, str] = {}
            slept_rids: list[str] = []

            try:
                need_pause = [
                    rid
                    for rid in target_rids
                    if self.router.replicas[rid].state
                    in (ReplicaState.READY, ReplicaState.STARTING)
                ]
                already_idle = [
                    rid for rid in target_rids if rid not in set(need_pause)
                ]
                paused_rids, _, _ = await self._pause_and_drain(
                    need_pause, pause_mode, preempt_waiting, failed_replicas
                )
                sleep_candidates = already_idle + paused_rids

                async def _do_sleep(rid: str) -> tuple[str, ControlAck | Exception]:
                    cmd = SleepCmd(
                        cmd_id=f"sleep-{rid}-{uuid.uuid4().hex[:8]}",
                        tags=list(tags),
                    )
                    try:
                        ack = await self._send_control_rpc(
                            rid, cmd, timeout_sec=self.config.control_rpc_timeout_sec
                        )
                        return rid, ack
                    except Exception as exc:
                        return rid, exc

                sleep_results = await asyncio.gather(
                    *(_do_sleep(rid) for rid in sleep_candidates)
                )
                for rid, res in sleep_results:
                    if isinstance(res, Exception):
                        failed_replicas[rid] = f"SLEEP failed: {res}"
                        self._mark_unhealthy(rid, failed_replicas[rid], fail_inflight=False)
                    elif not res.ok or res.state != ReplicaState.SLEEPING:
                        failed_replicas[rid] = (
                            f"SLEEP rejected: ok={res.ok}, state={res.state}, err={res.error_msg}"
                        )
                        self._mark_unhealthy(rid, failed_replicas[rid], fail_inflight=False)
                    else:
                        rec = self.router.replicas[rid]
                        rec.state = ReplicaState.SLEEPING
                        rec.kv_usage_ratio = 0.0
                        rec.busy_since_ts = None
                        slept_rids.append(rid)

                for rid, reason in failed_replicas.items():
                    self._mark_unhealthy(rid, reason, fail_inflight=True)

                return SleepWakeReport(
                    ok=bool(slept_rids),
                    tags=list(tags),
                    global_version=self.router.global_policy_version,
                    staged_policy_version=self._staged_policy_version,
                    dispatch_locked=self._dispatch_locked,
                    failed_replicas=failed_replicas,
                    error_msg=None if slept_rids else "All replicas failed to enter SLEEPING",
                )
            finally:
                self._in_control_rpc.clear()

    async def wake(
        self,
        tags: list[str],
        resume: bool = True,
    ) -> SleepWakeReport:
        """Wake requested tags on healthy replicas; if resume=True, publish staged version."""
        tag_set = set(tags)
        if not tag_set or not tag_set.issubset(_VALID_SLEEP_TAGS):
            return SleepWakeReport(
                ok=False,
                tags=list(tags),
                global_version=self.router.global_policy_version,
                staged_policy_version=self._staged_policy_version,
                dispatch_locked=self._dispatch_locked,
                failed_replicas={},
                error_msg=(
                    f"Invalid wake tags {tags}; expected non-empty subset of "
                    f"{sorted(_VALID_SLEEP_TAGS)}"
                ),
            )

        async with self._sync_lock:
            wake_rids = [
                rid
                for rid, rec in self.router.replicas.items()
                if rec.state
                in (ReplicaState.SLEEPING, ReplicaState.WAKING, ReplicaState.PAUSING)
            ]
            already_ready_rids = [
                rid
                for rid, rec in self.router.replicas.items()
                if rec.state == ReplicaState.READY
            ]
            if not wake_rids:
                if (
                    already_ready_rids
                    and resume
                    and self._staged_policy_version is None
                    and not self._dispatch_locked
                ):
                    return SleepWakeReport(
                        ok=True,
                        tags=list(tags),
                        global_version=self.router.global_policy_version,
                        staged_policy_version=None,
                        dispatch_locked=False,
                        failed_replicas={},
                    )
                err = (
                    f"Replicas {already_ready_rids} are already READY (not sleeping)"
                    if already_ready_rids
                    else "No sleeping/waking replicas available for wake"
                )
                return SleepWakeReport(
                    ok=False,
                    tags=list(tags),
                    global_version=self.router.global_policy_version,
                    staged_policy_version=self._staged_policy_version,
                    dispatch_locked=self._dispatch_locked,
                    failed_replicas={},
                    error_msg=err,
                )

            self._in_control_rpc.update(wake_rids)
            failed_replicas: dict[str, str] = {}
            woke_rids: list[str] = []

            try:
                async def _do_wake(rid: str) -> tuple[str, ControlAck | Exception]:
                    cmd = WakeCmd(
                        cmd_id=f"wake-{rid}-{uuid.uuid4().hex[:8]}",
                        tags=list(tags),
                    )
                    try:
                        ack = await self._send_control_rpc(
                            rid, cmd, timeout_sec=self.config.control_rpc_timeout_sec
                        )
                        return rid, ack
                    except Exception as exc:
                        return rid, exc

                wake_results = await asyncio.gather(
                    *(_do_wake(rid) for rid in wake_rids)
                )
                for rid, res in wake_results:
                    if isinstance(res, Exception):
                        failed_replicas[rid] = f"WAKE failed: {res}"
                        self._mark_unhealthy(rid, failed_replicas[rid], fail_inflight=False)
                    elif not res.ok or res.state not in (
                        ReplicaState.PAUSING,
                        ReplicaState.WAKING,
                    ):
                        failed_replicas[rid] = (
                            f"WAKE rejected: ok={res.ok}, state={res.state}, err={res.error_msg}"
                        )
                        self._mark_unhealthy(rid, failed_replicas[rid], fail_inflight=False)
                    else:
                        rec = self.router.replicas[rid]
                        rec.state = res.state
                        rec.policy_version = res.policy_version
                        woke_rids.append(rid)

                if not resume:
                    for rid, reason in failed_replicas.items():
                        self._mark_unhealthy(rid, reason, fail_inflight=True)
                    return SleepWakeReport(
                        ok=bool(woke_rids),
                        tags=list(tags),
                        global_version=self.router.global_policy_version,
                        staged_policy_version=self._staged_policy_version,
                        dispatch_locked=self._dispatch_locked,
                        failed_replicas=failed_replicas,
                        error_msg=None if woke_rids else "All replicas failed WAKE",
                    )

                resume_version = (
                    self._staged_policy_version
                    if self._staged_policy_version is not None
                    else self.router.global_policy_version
                )
                resume_candidates: list[str] = []
                not_fully_awake: list[str] = []
                for rid in woke_rids:
                    rec = self.router.replicas[rid]
                    if rec.state == ReplicaState.PAUSING and rec.policy_version == resume_version:
                        resume_candidates.append(rid)
                    else:
                        not_fully_awake.append(rid)

                resumed_rids: list[str] = []

                async def _do_resume(rid: str) -> tuple[str, ControlAck | Exception]:
                    cmd = ResumeCmd(
                        cmd_id=f"res-{rid}-v{resume_version}-{uuid.uuid4().hex[:8]}",
                        new_policy_version=resume_version,
                    )
                    try:
                        ack = await self._send_control_rpc(
                            rid, cmd, timeout_sec=self.config.control_rpc_timeout_sec
                        )
                        return rid, ack
                    except Exception as exc:
                        return rid, exc

                if resume_candidates:
                    resume_results = await asyncio.gather(
                        *(_do_resume(rid) for rid in resume_candidates)
                    )
                    for rid, res in resume_results:
                        if isinstance(res, Exception):
                            failed_replicas[rid] = f"RESUME failed: {res}"
                            self._mark_unhealthy(rid, failed_replicas[rid], fail_inflight=False)
                        elif (
                            not res.ok
                            or res.state != ReplicaState.READY
                            or res.policy_version != resume_version
                        ):
                            failed_replicas[rid] = (
                                f"RESUME rejected: ok={res.ok}, state={res.state}, "
                                f"ver={res.policy_version}, err={res.error_msg}"
                            )
                            self._mark_unhealthy(rid, failed_replicas[rid], fail_inflight=False)
                        else:
                            rec = self.router.replicas[rid]
                            rec.state = ReplicaState.READY
                            rec.policy_version = resume_version
                            rec.staged_policy_version = None
                            rec.busy_since_ts = None
                            resumed_rids.append(rid)

                for rid, reason in failed_replicas.items():
                    self._mark_unhealthy(rid, reason, fail_inflight=True)

                if resumed_rids:
                    if resume_version > self.router.global_policy_version:
                        self.router.on_policy_version_bumped(resume_version)
                    self._staged_policy_version = None
                    self._dispatch_locked = False
                    ok = True
                    err_msg = None
                else:
                    self._dispatch_locked = True
                    ok = False
                    err_msg = (
                        f"Replicas {not_fully_awake} are still partially awake (WAKING) or "
                        f"version-mismatched for resume v{resume_version}"
                        if not_fully_awake
                        else f"0 replicas confirmed READY at version {resume_version}"
                    )

                return SleepWakeReport(
                    ok=ok,
                    tags=list(tags),
                    global_version=self.router.global_policy_version,
                    staged_policy_version=self._staged_policy_version,
                    dispatch_locked=self._dispatch_locked,
                    failed_replicas=failed_replicas,
                    error_msg=err_msg,
                )
            finally:
                self._in_control_rpc.clear()
                self._try_dispatch_queued()

    async def sync_weights(
        self,
        target_version: int,
        source_uri: str,
        pause_mode: PauseMode = PauseMode.PREEMPT_RETURN,
        preempt_waiting: bool = True,
        resume: bool = True,
    ) -> WeightSyncReport:
        """Synchronized pool-wide PAUSE (if needed) -> UPDATE_WEIGHTS -> optional RESUME.

        - Supports two-stage colocate wake: when resume=False, loads target_version into WAKING
          or PAUSING replicas, records _staged_policy_version=target_version, keeps
          global_policy_version unchanged, and leaves dispatch_locked=True until wake(resume=True).
        - Validates target_version strictly > max(global_version, staged_version, replica versions).
        """
        async with self._sync_lock:
            target_rids = [
                rid
                for rid, rec in self.router.replicas.items()
                if rec.state != ReplicaState.UNHEALTHY
            ]
            # Validate strictly increasing target_version BEFORE pausing any healthy replica.
            ver_candidates = [self.router.global_policy_version]
            if self._staged_policy_version is not None:
                ver_candidates.append(self._staged_policy_version)
            for rid in target_rids:
                rec = self.router.replicas[rid]
                ver_candidates.append(rec.policy_version)
                if rec.staged_policy_version is not None:
                    ver_candidates.append(rec.staged_policy_version)
            min_required = max(ver_candidates)
            if target_version <= min_required:
                return WeightSyncReport(
                    ok=False,
                    target_version=target_version,
                    global_version=self.router.global_policy_version,
                    staged_policy_version=self._staged_policy_version,
                    dispatch_locked=self._dispatch_locked,
                    resumed_replicas=[],
                    failed_replicas={},
                    drained_preempted_ids=[],
                    undrained_preempted_ids=[],
                    error_msg=(
                        f"target_version ({target_version}) must be strictly greater than "
                        f"current policy_version ({min_required})"
                    ),
                )
            if not target_rids:
                return WeightSyncReport(
                    ok=False,
                    target_version=target_version,
                    global_version=self.router.global_policy_version,
                    staged_policy_version=self._staged_policy_version,
                    dispatch_locked=self._dispatch_locked,
                    resumed_replicas=[],
                    failed_replicas={},
                    drained_preempted_ids=[],
                    undrained_preempted_ids=[],
                    error_msg="No healthy replicas available for weight sync",
                )

            sleeping_rids = [
                rid
                for rid in target_rids
                if self.router.replicas[rid].state == ReplicaState.SLEEPING
            ]
            if sleeping_rids:
                return WeightSyncReport(
                    ok=False,
                    target_version=target_version,
                    global_version=self.router.global_policy_version,
                    staged_policy_version=self._staged_policy_version,
                    dispatch_locked=self._dispatch_locked,
                    resumed_replicas=[],
                    failed_replicas={},
                    drained_preempted_ids=[],
                    undrained_preempted_ids=[],
                    error_msg=(
                        f"Cannot update weights while replicas {sleeping_rids} are SLEEPING; "
                        "call wake(['weights'], resume=False) first"
                    ),
                )

            self._dispatch_locked = True
            self._in_control_rpc.update(target_rids)
            failed_replicas: dict[str, str] = {}

            try:
                # 1-2. PAUSE and drain only replicas that are READY/STARTING; WAKING/PAUSING
                #      replicas already have 0 running branches and proceed straight to UPDATE_WEIGHTS.
                need_pause = [
                    rid
                    for rid in target_rids
                    if self.router.replicas[rid].state
                    in (ReplicaState.READY, ReplicaState.STARTING)
                ]
                already_idle = [
                    rid
                    for rid in target_rids
                    if self.router.replicas[rid].state
                    in (ReplicaState.PAUSING, ReplicaState.WAKING)
                ]
                paused_rids, drained_ids, undrained_ids = await self._pause_and_drain(
                    need_pause, pause_mode, preempt_waiting, failed_replicas
                )
                update_candidates = already_idle + paused_rids

                # 3. Broadcast UPDATE_WEIGHTS to all ready candidates.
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
                    *(_do_update(rid) for rid in update_candidates)
                )
                for rid, res in update_results:
                    if isinstance(res, Exception):
                        failed_replicas[rid] = f"UPDATE_WEIGHTS failed: {res}"
                        self._mark_unhealthy(rid, failed_replicas[rid], fail_inflight=False)
                    elif (
                        not res.ok
                        or res.policy_version != target_version
                        or res.state not in (ReplicaState.PAUSING, ReplicaState.WAKING)
                    ):
                        failed_replicas[rid] = (
                            f"UPDATE_WEIGHTS rejected: ok={res.ok}, state={res.state}, "
                            f"ver={res.policy_version}, err={res.error_msg}"
                        )
                        self._mark_unhealthy(rid, failed_replicas[rid], fail_inflight=False)
                    else:
                        rec = self.router.replicas[rid]
                        rec.state = res.state
                        rec.policy_version = target_version
                        rec.staged_policy_version = target_version
                        updated_rids.append(rid)

                if not resume:
                    for rid, reason in failed_replicas.items():
                        self._mark_unhealthy(rid, reason, fail_inflight=True)
                    if updated_rids:
                        self._staged_policy_version = target_version
                        ok = True
                        err_msg = None
                    else:
                        ok = False
                        err_msg = "0 replicas loaded staged weights"
                    self._dispatch_locked = True
                    return WeightSyncReport(
                        ok=ok,
                        target_version=target_version,
                        global_version=self.router.global_policy_version,
                        staged_policy_version=self._staged_policy_version,
                        dispatch_locked=self._dispatch_locked,
                        resumed_replicas=[],
                        failed_replicas=failed_replicas,
                        drained_preempted_ids=drained_ids,
                        undrained_preempted_ids=undrained_ids,
                        error_msg=err_msg,
                    )

                # 4. Broadcast RESUME ONLY to fully awake (PAUSING) updated replicas.
                resumed_rids: list[str] = []
                resume_candidates = [
                    rid
                    for rid in updated_rids
                    if self.router.replicas[rid].state == ReplicaState.PAUSING
                ]
                still_waking = [
                    rid
                    for rid in updated_rids
                    if self.router.replicas[rid].state == ReplicaState.WAKING
                ]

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

                if resume_candidates:
                    resume_results = await asyncio.gather(
                        *(_do_resume(rid) for rid in resume_candidates)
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
                            rec.staged_policy_version = None
                            rec.busy_since_ts = None
                            resumed_rids.append(rid)

                # 5. Fail only remaining UNRESOLVED inflight futures on failed replicas.
                for rid, reason in failed_replicas.items():
                    self._mark_unhealthy(rid, reason, fail_inflight=True)

                # 6. Advance global version and unlock dispatch ONLY if >= 1 replica confirmed READY.
                if resumed_rids:
                    self.router.on_policy_version_bumped(target_version)
                    self._staged_policy_version = None
                    self._dispatch_locked = False
                    ok = True
                    err_msg = None
                else:
                    if still_waking:
                        self._staged_policy_version = target_version
                        err_msg = (
                            f"Replicas {still_waking} loaded v{target_version} while KV is sleeping; "
                            "call wake(['kv_cache'], resume=True) to publish"
                        )
                    else:
                        err_msg = None
                    self._dispatch_locked = True
                    ok = False

                return WeightSyncReport(
                    ok=ok,
                    target_version=target_version,
                    global_version=self.router.global_policy_version,
                    staged_policy_version=self._staged_policy_version,
                    dispatch_locked=self._dispatch_locked,
                    resumed_replicas=resumed_rids,
                    failed_replicas=failed_replicas,
                    drained_preempted_ids=drained_ids,
                    undrained_preempted_ids=undrained_ids,
                    error_msg=err_msg,
                )
            finally:
                self._in_control_rpc.clear()
                self._try_dispatch_queued()

    def get_health_summary(self) -> dict[str, object]:
        return {
            "global_policy_version": self.router.global_policy_version,
            "staged_policy_version": self._staged_policy_version,
            "dispatch_locked": self._dispatch_locked,
            "queued_reqs": len(self.waiting_queue),
            "inflight_reqs": len(self._inflight_by_dispatch),
            "replicas": {
                rid: {
                    "state": rec.state.value,
                    "policy_version": rec.policy_version,
                    "staged_policy_version": rec.staged_policy_version,
                    "last_step_id": rec.last_step_id,
                    "running_reqs": rec.running_reqs,
                    "waiting_reqs": rec.waiting_reqs,
                    "inflight_branches": rec.inflight_branches,
                    "kv_usage_ratio": rec.kv_usage_ratio,
                }
                for rid, rec in self.router.replicas.items()
            },
        }
