"""Control-plane commands, acknowledgments, and replica health snapshots."""

from enum import StrEnum

import msgspec


class ReplicaState(StrEnum):
    STARTING = "STARTING"
    READY = "READY"
    PAUSING = "PAUSING"
    UPDATING_WEIGHTS = "UPDATING_WEIGHTS"
    SLEEPING = "SLEEPING"
    WAKING = "WAKING"
    UNHEALTHY = "UNHEALTHY"


class PauseMode(StrEnum):
    # Default for RL: stop at 1-token step boundary, release local KV, return partial rollout.
    PREEMPT_RETURN = "preempt_return"
    # Optional: freeze locally and resume after weight update.
    RETRACT_RESUME = "retract_resume"


class PauseCmd(msgspec.Struct, kw_only=True, tag="pause"):
    cmd_id: str
    mode: PauseMode = PauseMode.PREEMPT_RETURN
    # When True, also return unstarted queued requests as empty PREEMPTED responses.
    preempt_waiting: bool = False


class ResumeCmd(msgspec.Struct, kw_only=True, tag="resume"):
    cmd_id: str
    new_policy_version: int


class UpdateWeightsCmd(msgspec.Struct, kw_only=True, tag="update_weights"):
    cmd_id: str
    target_policy_version: int
    source_uri: str


class SleepCmd(msgspec.Struct, kw_only=True, tag="sleep"):
    cmd_id: str
    tags: list[str]


class WakeCmd(msgspec.Struct, kw_only=True, tag="wake"):
    cmd_id: str
    tags: list[str]


class HealthCmd(msgspec.Struct, kw_only=True, tag="health"):
    cmd_id: str


ControlCmd = PauseCmd | ResumeCmd | UpdateWeightsCmd | SleepCmd | WakeCmd | HealthCmd


class HealthSnapshot(msgspec.Struct, kw_only=True):
    replica_id: str
    state: ReplicaState
    policy_version: int
    last_step_id: int
    running_reqs: int
    waiting_reqs: int
    kv_usage_ratio: float
    timestamp: float


class ControlAck(msgspec.Struct, kw_only=True):
    cmd_id: str
    replica_id: str
    ok: bool
    state: ReplicaState
    policy_version: int
    error_msg: str | None = None
    health: HealthSnapshot | None = None
    # Populated on PauseCmd ACK with the exact req_ids emitted as PREEMPTED on Data ZMQ.
    preempted_req_ids: list[str] = msgspec.field(default_factory=list)
