"""Component 2: RolloutEngineCore single-replica controller and dual-ZMQ loop."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import msgspec
import torch
import zmq
from safetensors.torch import load_file as safetensors_load_file

from rollinfer.engine.prefix_tree import KVMode, SegmentedPrefixTree
from rollinfer.engine.scheduler import RolloutScheduler
from rollinfer.engine.state_pool import PoolKey, StatePool
from rollinfer.kernels.attention import AttentionBackend
from rollinfer.kernels.dory_ops import OpsBackend
from rollinfer.models.base import LoopModel
from rollinfer.models.layers import WeightCopyError, iter_safetensors_dir
from rollinfer.protocol.control import (
    ControlAck,
    ControlCmd,
    HealthCmd,
    HealthSnapshot,
    PauseCmd,
    PauseMode,
    ReplicaState,
    ResumeCmd,
    SleepCmd,
    UpdateWeightsCmd,
    WakeCmd,
)
from rollinfer.protocol.tito import GenerateReq, GenerateResp
from rollinfer.runner.cuda_graph import CUDAGraphConfig
from rollinfer.runner.model_runner import LoopModelRunner
from rollinfer.runner.sampler import Sampler

WeightLoaderFn = Callable[[str], Iterable[tuple[str, torch.Tensor]]]


def default_weight_loader(source_uri: str) -> Iterable[tuple[str, torch.Tensor]]:
    """Load weights from a local HF checkpoint directory, .safetensors, or .pt/.bin path."""
    path_str = (
        source_uri[len("file://") :] if source_uri.startswith("file://") else source_uri
    )
    path = Path(path_str)
    if not path.exists():
        raise ValueError(f"Weight source path does not exist: '{source_uri}'")
    if path.is_dir():
        return iter_safetensors_dir(path)
    if path.suffix == ".safetensors":
        return list(safetensors_load_file(str(path), device="cpu").items())
    loaded = torch.load(str(path), map_location="cpu", weights_only=True)
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected state dict in '{source_uri}', got {type(loaded)}")
    return list(loaded.items())


@dataclass
class EngineConfig:
    """Configuration for a single RolloutEngineCore replica."""

    replica_id: str = "replica-0"
    page_size: int = 16
    num_pages_per_pool: int | dict[PoolKey, int] = 256
    max_prefill_batch_size: int = 8
    max_decode_batch_size: int = 64
    max_decode_steps_before_prefill: int = 4
    keep_lease_on_finish: bool = True
    lease_ttl_sec: float = 300.0
    oom_preempt_mode: PauseMode = PauseMode.PREEMPT_RETURN
    ops_backend: OpsBackend = "triton"
    attention_backend: AttentionBackend = "triton"
    initial_policy_version: int = 0
    cuda_graph: CUDAGraphConfig = CUDAGraphConfig(enabled=False)


class RolloutEngineCore:
    """Single-replica inference engine core with in-process API and dual ZMQ loop."""

    def __init__(
        self,
        model: LoopModel,
        config: EngineConfig,
        device: torch.device,
        dtype: torch.dtype,
        weight_loader: WeightLoaderFn | None = None,
    ) -> None:
        self.config = config
        self.device = device
        self.dtype = dtype
        self.weight_loader: WeightLoaderFn = weight_loader or default_weight_loader

        ops_backend: OpsBackend = (
            config.ops_backend if device.type == "cuda" else "torch"
        )
        attn_backend: AttentionBackend = (
            config.attention_backend if device.type == "cuda" else "torch"
        )
        model.set_ops_backend(ops_backend)
        model.set_attention_backend(attn_backend)

        cg_cfg = config.cuda_graph if device.type == "cuda" else CUDAGraphConfig(enabled=False)
        self.runner = LoopModelRunner(
            model=model,
            device=device,
            dtype=dtype,
            ops_backend=ops_backend,
            cuda_graph_config=cg_cfg,
        )
        self.sampler = Sampler()
        self.state_pool = StatePool(
            state_plan=self.runner.state_plan,
            num_pages_per_pool=config.num_pages_per_pool,
            page_size=config.page_size,
            device=device,
            dtype=dtype,
            max_graph_batch_size=cg_cfg.max_bucket if cg_cfg.enabled else 0,
        )
        if cg_cfg.enabled:
            self.runner.capture_cuda_graphs(self.state_pool)

        # Infer kv_mode from core layer specs (default per_loop).
        kv_mode: KVMode = "per_loop"
        for spec in self.runner.state_plan.layer_specs:
            if spec.stage == "core":
                kv_mode = spec.kv_mode
                break

        self.prefix_tree = SegmentedPrefixTree(
            state_pool=self.state_pool,
            kv_mode=kv_mode,
            current_policy_version=config.initial_policy_version,
        )
        self.scheduler = RolloutScheduler(
            runner=self.runner,
            sampler=self.sampler,
            state_pool=self.state_pool,
            prefix_tree=self.prefix_tree,
            max_prefill_batch_size=config.max_prefill_batch_size,
            max_decode_batch_size=config.max_decode_batch_size,
            max_decode_steps_before_prefill=config.max_decode_steps_before_prefill,
            keep_lease_on_finish=config.keep_lease_on_finish,
            lease_ttl_sec=config.lease_ttl_sec,
            oom_preempt_mode=config.oom_preempt_mode,
        )

        self._state: ReplicaState = ReplicaState.READY
        self._committed_policy_version: int = config.initial_policy_version
        self._weights_corrupted: bool = False
        self._last_step_id: int = 0
        self._sleeping_tags: set[str] = set()
        # Idempotency cache for committed UpdateWeightsCmd keyed by cmd_id.
        self._committed_weight_acks: dict[str, tuple[int, ControlAck]] = {}

    @property
    def state(self) -> ReplicaState:
        return self._state

    @property
    def sleeping_tags(self) -> frozenset[str]:
        return frozenset(self._sleeping_tags)

    @property
    def policy_version(self) -> int:
        return self._committed_policy_version

    @property
    def last_step_id(self) -> int:
        return self._last_step_id

    @property
    def weights_corrupted(self) -> bool:
        return self._weights_corrupted

    # --- In-process Python API ---

    def submit(self, req: GenerateReq) -> None:
        if self._state == ReplicaState.UNHEALTHY:
            raise RuntimeError("Cannot submit request to UNHEALTHY replica")
        self.scheduler.enqueue(req)

    def step(self) -> list[GenerateResp]:
        """Run one Prefill or Decode step when READY; returns newly finished responses."""
        if self._state != ReplicaState.READY:
            return []
        did_gpu_step, resps = self.scheduler.step()
        if did_gpu_step:
            self._last_step_id += 1
        return resps

    def pause(self, cmd: PauseCmd) -> tuple[ControlAck, list[GenerateResp]]:
        """Pause at 1-token step boundary, releasing all active GPU KV pages."""
        if self._state == ReplicaState.UNHEALTHY:
            return (
                ControlAck(
                    cmd_id=cmd.cmd_id,
                    replica_id=self.config.replica_id,
                    ok=False,
                    state=self._state,
                    policy_version=self._committed_policy_version,
                    error_msg="Replica is UNHEALTHY",
                ),
                [],
            )
        if self._state not in (ReplicaState.READY, ReplicaState.PAUSING):
            return (
                ControlAck(
                    cmd_id=cmd.cmd_id,
                    replica_id=self.config.replica_id,
                    ok=False,
                    state=self._state,
                    policy_version=self._committed_policy_version,
                    error_msg=f"Cannot pause from state {self._state}",
                ),
                [],
            )
        self._state = ReplicaState.PAUSING
        emitted = self.scheduler.pause_all(
            mode=cmd.mode, preempt_waiting=cmd.preempt_waiting
        )
        return (
            ControlAck(
                cmd_id=cmd.cmd_id,
                replica_id=self.config.replica_id,
                ok=True,
                state=self._state,
                policy_version=self._committed_policy_version,
                preempted_req_ids=[resp.req_id for resp in emitted],
            ),
            emitted,
        )

    def update_weights(
        self,
        cmd: UpdateWeightsCmd,
        weights: Iterable[tuple[str, torch.Tensor]] | None = None,
    ) -> ControlAck:
        """Apply two-stage in-place weight update while PAUSING with 0 active branches.

        - Phase 1 validation error (0 GPU bytes modified): stays PAUSING at old committed version.
        - Phase 2 GPU copy failure (potentially half-written weights): transitions to UNHEALTHY
          with _weights_corrupted=True, blocking any subsequent RESUME.
        """
        # Idempotent replay for retried UpdateWeightsCmd with the same cmd_id and version.
        cached = self._committed_weight_acks.get(cmd.cmd_id)
        if cached is not None:
            cached_ver, cached_ack = cached
            if cached_ver == cmd.target_policy_version:
                return cached_ack
            return ControlAck(
                cmd_id=cmd.cmd_id,
                replica_id=self.config.replica_id,
                ok=False,
                state=self._state,
                policy_version=self._committed_policy_version,
                error_msg=(
                    f"cmd_id='{cmd.cmd_id}' already committed version {cached_ver}, "
                    f"cannot reuse for version {cmd.target_policy_version}"
                ),
            )

        if self._weights_corrupted or self._state == ReplicaState.UNHEALTHY:
            return ControlAck(
                cmd_id=cmd.cmd_id,
                replica_id=self.config.replica_id,
                ok=False,
                state=ReplicaState.UNHEALTHY,
                policy_version=self._committed_policy_version,
                error_msg="Replica weights are corrupted; cannot update without restart",
            )
        if self._state not in (ReplicaState.PAUSING, ReplicaState.WAKING):
            return ControlAck(
                cmd_id=cmd.cmd_id,
                replica_id=self.config.replica_id,
                ok=False,
                state=self._state,
                policy_version=self._committed_policy_version,
                error_msg=(
                    f"update_weights requires state PAUSING or WAKING, got {self._state}"
                ),
            )
        if "weights" in self._sleeping_tags:
            return ControlAck(
                cmd_id=cmd.cmd_id,
                replica_id=self.config.replica_id,
                ok=False,
                state=self._state,
                policy_version=self._committed_policy_version,
                error_msg="Cannot update weights while 'weights' tag is sleeping",
            )
        if self.scheduler.num_running_branches > 0:
            return ControlAck(
                cmd_id=cmd.cmd_id,
                replica_id=self.config.replica_id,
                ok=False,
                state=self._state,
                policy_version=self._committed_policy_version,
                error_msg="Cannot update weights while active GPU branches remain",
            )
        if cmd.target_policy_version <= self._committed_policy_version:
            return ControlAck(
                cmd_id=cmd.cmd_id,
                replica_id=self.config.replica_id,
                ok=False,
                state=self._state,
                policy_version=self._committed_policy_version,
                error_msg=(
                    f"target_policy_version={cmd.target_policy_version} must be strictly "
                    f"greater than committed={self._committed_policy_version}"
                ),
            )

        prev_state = self._state
        self._state = ReplicaState.UPDATING_WEIGHTS
        try:
            weight_iter = (
                weights
                if weights is not None
                else self.weight_loader(cmd.source_uri)
            )
            self.runner.update_weights_inplace(weight_iter)
        except ValueError as exc:
            # Phase 1 validation failed before mutating any GPU parameter: replica stays
            # clean at _committed_policy_version in its prior state (PAUSING or WAKING).
            self._state = prev_state
            return ControlAck(
                cmd_id=cmd.cmd_id,
                replica_id=self.config.replica_id,
                ok=False,
                state=self._state,
                policy_version=self._committed_policy_version,
                error_msg=str(exc),
            )
        except (WeightCopyError, Exception) as exc:
            # Phase 2 GPU copy failed mid-update: quarantine replica to prevent corrupt rollouts.
            self._weights_corrupted = True
            self._state = ReplicaState.UNHEALTHY
            return ControlAck(
                cmd_id=cmd.cmd_id,
                replica_id=self.config.replica_id,
                ok=False,
                state=self._state,
                policy_version=self._committed_policy_version,
                error_msg=f"Weight update corrupted replica: {exc}",
            )

        self._committed_policy_version = cmd.target_policy_version
        if "kv_cache" not in self._sleeping_tags:
            self.prefix_tree.bump_policy_version(
                cmd.target_policy_version, evict_stale_immediately=True
            )
        else:
            self.prefix_tree.current_policy_version = cmd.target_policy_version
        self._state = prev_state
        ack = ControlAck(
            cmd_id=cmd.cmd_id,
            replica_id=self.config.replica_id,
            ok=True,
            state=self._state,
            policy_version=self._committed_policy_version,
        )
        self._committed_weight_acks[cmd.cmd_id] = (cmd.target_policy_version, ack)
        return ack

    def sleep(self, cmd: SleepCmd) -> ControlAck:
        """Offload KV cache and/or weights off GPU while PAUSING/SLEEPING/WAKING with 0 branches."""
        valid_tags = {"kv_cache", "weights"}
        if self._weights_corrupted or self._state == ReplicaState.UNHEALTHY:
            return ControlAck(
                cmd_id=cmd.cmd_id,
                replica_id=self.config.replica_id,
                ok=False,
                state=self._state,
                policy_version=self._committed_policy_version,
                error_msg="Cannot sleep unhealthy/corrupted replica",
            )
        tags = set(cmd.tags)
        if not tags or not tags.issubset(valid_tags):
            return ControlAck(
                cmd_id=cmd.cmd_id,
                replica_id=self.config.replica_id,
                ok=False,
                state=self._state,
                policy_version=self._committed_policy_version,
                error_msg=f"Invalid sleep tags {cmd.tags}; expected non-empty subset of {sorted(valid_tags)}",
            )
        if self._state not in (
            ReplicaState.PAUSING,
            ReplicaState.SLEEPING,
            ReplicaState.WAKING,
        ):
            return ControlAck(
                cmd_id=cmd.cmd_id,
                replica_id=self.config.replica_id,
                ok=False,
                state=self._state,
                policy_version=self._committed_policy_version,
                error_msg=f"sleep requires state PAUSING/SLEEPING/WAKING, got {self._state}",
            )
        if self.scheduler.num_running_branches > 0 or self.state_pool._active_seqs:
            return ControlAck(
                cmd_id=cmd.cmd_id,
                replica_id=self.config.replica_id,
                ok=False,
                state=self._state,
                policy_version=self._committed_policy_version,
                error_msg="Cannot sleep while active GPU branches remain",
            )

        if "kv_cache" in tags and "kv_cache" not in self._sleeping_tags:
            self.prefix_tree.clear_all_unlocked()
            self.runner.release_cuda_graphs()
            self.state_pool.release_kv_memory()
            self._sleeping_tags.add("kv_cache")

        if "weights" in tags and "weights" not in self._sleeping_tags:
            self.runner.release_cuda_graphs()
            self.runner.model.to("cpu")
            self._sleeping_tags.add("weights")

        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()

        self._state = ReplicaState.SLEEPING
        return ControlAck(
            cmd_id=cmd.cmd_id,
            replica_id=self.config.replica_id,
            ok=True,
            state=self._state,
            policy_version=self._committed_policy_version,
        )

    def wake(self, cmd: WakeCmd) -> ControlAck:
        """Restore weights and/or KV cache to GPU; transitions to PAUSING only when fully awake."""
        valid_tags = {"kv_cache", "weights"}
        if self._weights_corrupted or self._state == ReplicaState.UNHEALTHY:
            return ControlAck(
                cmd_id=cmd.cmd_id,
                replica_id=self.config.replica_id,
                ok=False,
                state=self._state,
                policy_version=self._committed_policy_version,
                error_msg="Cannot wake unhealthy/corrupted replica",
            )
        tags = set(cmd.tags)
        if not tags or not tags.issubset(valid_tags):
            return ControlAck(
                cmd_id=cmd.cmd_id,
                replica_id=self.config.replica_id,
                ok=False,
                state=self._state,
                policy_version=self._committed_policy_version,
                error_msg=f"Invalid wake tags {cmd.tags}; expected non-empty subset of {sorted(valid_tags)}",
            )
        if self._state not in (
            ReplicaState.SLEEPING,
            ReplicaState.WAKING,
            ReplicaState.PAUSING,
        ):
            return ControlAck(
                cmd_id=cmd.cmd_id,
                replica_id=self.config.replica_id,
                ok=False,
                state=self._state,
                policy_version=self._committed_policy_version,
                error_msg=f"wake requires state SLEEPING/WAKING/PAUSING, got {self._state}",
            )

        if "weights" in tags and "weights" in self._sleeping_tags:
            self.runner.model.to(device=self.device, dtype=self.dtype)
            self.runner.model.eval()
            self._sleeping_tags.discard("weights")

        if "kv_cache" in tags and "kv_cache" in self._sleeping_tags:
            self.state_pool.allocate_kv_memory()
            self.prefix_tree.clear_all_unlocked()
            self.prefix_tree.current_policy_version = self._committed_policy_version
            self._sleeping_tags.discard("kv_cache")

        if not self._sleeping_tags:
            if (
                self.runner.has_cuda_graph_enabled
                and self.runner.cuda_graph_capture_count == 0
            ):
                self.runner.capture_cuda_graphs(self.state_pool)
            self._state = ReplicaState.PAUSING
        else:
            self._state = ReplicaState.WAKING

        return ControlAck(
            cmd_id=cmd.cmd_id,
            replica_id=self.config.replica_id,
            ok=True,
            state=self._state,
            policy_version=self._committed_policy_version,
        )

    def resume(self, cmd: ResumeCmd) -> ControlAck:
        """Resume serving ONLY if healthy, PAUSING, fully awake, and version matches committed."""
        if (
            self._weights_corrupted
            or self._state != ReplicaState.PAUSING
            or self._sleeping_tags
        ):
            return ControlAck(
                cmd_id=cmd.cmd_id,
                replica_id=self.config.replica_id,
                ok=False,
                state=self._state,
                policy_version=self._committed_policy_version,
                error_msg=(
                    "Cannot resume corrupted/unhealthy replica"
                    if self._weights_corrupted
                    else (
                        f"Cannot resume with sleeping tags {sorted(self._sleeping_tags)}"
                        if self._sleeping_tags
                        else f"resume requires state PAUSING, got {self._state}"
                    )
                ),
            )
        if cmd.new_policy_version != self._committed_policy_version:
            return ControlAck(
                cmd_id=cmd.cmd_id,
                replica_id=self.config.replica_id,
                ok=False,
                state=self._state,
                policy_version=self._committed_policy_version,
                error_msg=(
                    f"Requested new_policy_version={cmd.new_policy_version} != "
                    f"committed_policy_version={self._committed_policy_version}"
                ),
            )
        self._state = ReplicaState.READY
        return ControlAck(
            cmd_id=cmd.cmd_id,
            replica_id=self.config.replica_id,
            ok=True,
            state=self._state,
            policy_version=self._committed_policy_version,
        )

    def get_health_snapshot(self) -> HealthSnapshot:
        return HealthSnapshot(
            replica_id=self.config.replica_id,
            state=self._state,
            policy_version=self._committed_policy_version,
            last_step_id=self._last_step_id,
            running_reqs=self.scheduler.num_running_branches,
            waiting_reqs=self.scheduler.num_waiting,
            kv_usage_ratio=self.state_pool.max_kv_usage_ratio(),
            timestamp=time.time(),
        )

    def handle_control_cmd(self, cmd: ControlCmd) -> tuple[ControlAck, list[GenerateResp]]:
        if isinstance(cmd, PauseCmd):
            return self.pause(cmd)
        if isinstance(cmd, SleepCmd):
            return self.sleep(cmd), []
        if isinstance(cmd, WakeCmd):
            return self.wake(cmd), []
        if isinstance(cmd, UpdateWeightsCmd):
            return self.update_weights(cmd), []
        if isinstance(cmd, ResumeCmd):
            return self.resume(cmd), []
        if isinstance(cmd, HealthCmd):
            snap = self.get_health_snapshot()
            return (
                ControlAck(
                    cmd_id=cmd.cmd_id,
                    replica_id=self.config.replica_id,
                    ok=self._state != ReplicaState.UNHEALTHY,
                    state=self._state,
                    policy_version=self._committed_policy_version,
                    health=snap,
                ),
                [],
            )
        return (
            ControlAck(
                cmd_id=cmd.cmd_id,
                replica_id=self.config.replica_id,
                ok=False,
                state=self._state,
                policy_version=self._committed_policy_version,
                error_msg=f"Unsupported control command: {type(cmd).__name__}",
            ),
            [],
        )

    # --- Dual ZMQ serving loop (Control channel prioritized between every GPU step) ---

    def run_zmq_loop(
        self,
        data_bind_addr: str,
        control_bind_addr: str,
        stop_event: threading.Event | None = None,
        ready_event: threading.Event | None = None,
        poll_timeout_ms: int = 5,
    ) -> None:
        """Serve Data (ROUTER) and Control (ROUTER) over two independent ZMQ sockets.

        Between every GPU step, Control frames are drained BEFORE Data frames:
        on PauseCmd, all PREEMPTED GenerateResp frames are sent onto data_sock BEFORE
        sending ControlAck on control_sock.
        """
        ctx = zmq.Context()
        data_sock = ctx.socket(zmq.ROUTER)
        control_sock = ctx.socket(zmq.ROUTER)
        data_sock.setsockopt(zmq.LINGER, 0)
        control_sock.setsockopt(zmq.LINGER, 0)
        data_sock.bind(data_bind_addr)
        control_sock.bind(control_bind_addr)

        poller = zmq.Poller()
        poller.register(control_sock, zmq.POLLIN)
        poller.register(data_sock, zmq.POLLIN)

        # Map req_id -> client routing prefix frames (supports both DEALER and REQ clients).
        req_routing: dict[str, list[bytes]] = {}

        def _send_data_resps(resps: list[GenerateResp]) -> None:
            for resp in resps:
                prefix = req_routing.pop(resp.req_id, None)
                if prefix is None:
                    continue
                payload = msgspec.msgpack.encode(resp)
                data_sock.send_multipart([*prefix, payload])

        if ready_event is not None:
            ready_event.set()

        try:
            while stop_event is None or not stop_event.is_set():
                # 1. Drain all pending Control commands first (higher priority than Data).
                while True:
                    try:
                        frames = control_sock.recv_multipart(flags=zmq.NOBLOCK)
                    except zmq.Again:
                        break
                    routing_prefix, payload = frames[:-1], frames[-1]
                    cmd = msgspec.msgpack.decode(payload, type=ControlCmd)
                    ack, preempted_resps = self.handle_control_cmd(cmd)
                    # Guarantee all PREEMPTED frames are queued onto Data ZMQ BEFORE Control ACK.
                    if preempted_resps:
                        _send_data_resps(preempted_resps)
                    control_sock.send_multipart(
                        [*routing_prefix, msgspec.msgpack.encode(ack)]
                    )

                # 2. When READY, ingest available Data requests and run one GPU step.
                if self._state == ReplicaState.READY:
                    while True:
                        try:
                            frames = data_sock.recv_multipart(flags=zmq.NOBLOCK)
                        except zmq.Again:
                            break
                        routing_prefix, payload = frames[:-1], frames[-1]
                        req = msgspec.msgpack.decode(payload, type=GenerateReq)
                        try:
                            self.submit(req)
                        except ValueError as exc:
                            err_resp = GenerateResp(
                                req_id=req.req_id,
                                group_id=req.group_id,
                                branches=[],
                                error_msg=str(exc),
                            )
                            data_sock.send_multipart(
                                [*routing_prefix, msgspec.msgpack.encode(err_resp)]
                            )
                        else:
                            # Register routing only after submit() succeeds so duplicate req_id
                            # rejections never overwrite or delete the original client's route.
                            req_routing[req.req_id] = routing_prefix

                    if self.scheduler.has_work():
                        resps = self.step()
                        if resps:
                            _send_data_resps(resps)
                        continue

                # 3. Idle or paused: sleep briefly on poller without busy spinning.
                poller.poll(timeout=poll_timeout_ms)
        finally:
            data_sock.close()
            control_sock.close()
            ctx.term()
