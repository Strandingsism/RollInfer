"""RL and Loop-aware Gateway router with sticky affinity, PendingPrefixes, and LoadBudget."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

from rollinfer.protocol.control import ReplicaState
from rollinfer.protocol.tito import GenerateReq

# Cold-prefix stake key isolates versions and loop budgets.
PrefixStakeKey = tuple[int, int, str]  # (policy_version, loop_budget, prefix_hash)


def hash_prefix(token_ids: list[int], max_tokens: int = 128) -> str:
    """Deterministic prefix hash for cold-prefix staking."""
    h = hashlib.blake2b(digest_size=12)
    for tok in token_ids[:max_tokens]:
        h.update(tok.to_bytes(4, byteorder="little", signed=True))
    return h.hexdigest()


@dataclass(frozen=True)
class ReplicaEndpoint:
    """Connection specification for one RolloutEngineCore replica."""

    replica_id: str
    data_addr: str
    control_addr: str


@dataclass
class ReplicaRecord:
    """Authoritative Gateway-side state and load snapshot for one replica."""

    replica_id: str
    data_addr: str
    control_addr: str
    state: ReplicaState = ReplicaState.STARTING
    policy_version: int = 0
    staged_policy_version: int | None = None
    last_step_id: int = 0
    running_reqs: int = 0
    waiting_reqs: int = 0
    kv_usage_ratio: float = 0.0
    # Gateway-tracked active in-flight branch count (sole concurrency unit; no double counting).
    inflight_branches: int = 0
    last_heartbeat_ts: float = 0.0
    busy_since_ts: float | None = None
    last_step_advance_ts: float = 0.0
    consecutive_health_failures: int = 0


@dataclass
class PendingPrefixStake:
    """SGLang-inspired cold-prefix stake with TTL and follower cap."""

    replica_id: str
    expire_ts: float
    followers: int = 0


class RolloutRouter:
    """Routes TITO requests across engine replicas with sticky affinity & PendingPrefixes."""

    def __init__(
        self,
        replicas: list[ReplicaEndpoint],
        initial_policy_version: int = 0,
        max_replica_branches: int = 32,
        sticky_branch_bonus: int = 4,
        max_kv_ratio: float = 0.85,
        sticky_kv_ratio: float = 0.95,
        balanced_spillover_gap: int = 8,
        pending_prefix_ttl_sec: float = 15.0,
        pending_prefix_max_followers: int = 8,
        affinity_ttl_sec: float = 300.0,
    ) -> None:
        if not replicas:
            raise ValueError("RolloutRouter requires at least one replica endpoint")
        self.global_policy_version = initial_policy_version
        self.max_replica_branches = max_replica_branches
        self.sticky_branch_bonus = sticky_branch_bonus
        self.max_kv_ratio = max_kv_ratio
        self.sticky_kv_ratio = sticky_kv_ratio
        self.balanced_spillover_gap = balanced_spillover_gap
        self.pending_prefix_ttl_sec = pending_prefix_ttl_sec
        self.pending_prefix_max_followers = pending_prefix_max_followers
        self.affinity_ttl_sec = affinity_ttl_sec

        self.replicas: dict[str, ReplicaRecord] = {
            ep.replica_id: ReplicaRecord(
                replica_id=ep.replica_id,
                data_addr=ep.data_addr,
                control_addr=ep.control_addr,
                state=ReplicaState.STARTING,
                policy_version=initial_policy_version,
            )
            for ep in replicas
        }
        # rollout_id -> (replica_id, expire_ts)
        self.rollout_affinity: dict[str, tuple[str, float]] = {}
        self.pending_prefixes: dict[PrefixStakeKey, PendingPrefixStake] = {}

    def validate_request_capacity(self, req: GenerateReq) -> None:
        """Reject requests whose atomic branch count n exceeds every replica's max capacity."""
        max_allowed = self.max_replica_branches
        if req.n > max_allowed:
            raise ValueError(
                f"Request '{req.req_id}' n={req.n} exceeds max_replica_branches={max_allowed}"
            )

    def _ready_replicas(self) -> list[ReplicaRecord]:
        """Only READY replicas matching the Gateway's global policy_version may serve traffic."""
        return [
            r
            for r in self.replicas.values()
            if r.state == ReplicaState.READY
            and r.policy_version == self.global_policy_version
        ]

    def _can_admit(
        self,
        rec: ReplicaRecord,
        req_n: int,
        is_sticky: bool,
        min_ready_branches: int,
    ) -> bool:
        branch_limit = self.max_replica_branches + (
            self.sticky_branch_bonus if is_sticky else 0
        )
        kv_limit = self.sticky_kv_ratio if is_sticky else self.max_kv_ratio
        if rec.inflight_branches + req_n > branch_limit:
            return False
        if rec.kv_usage_ratio >= kv_limit:
            return False
        if is_sticky and (rec.inflight_branches - min_ready_branches) > self.balanced_spillover_gap:
            return False
        return True

    def _lookup_affinity(self, rollout_id: str, now: float) -> str | None:
        entry = self.rollout_affinity.get(rollout_id)
        if entry is None:
            return None
        rid, exp = entry
        if exp <= now:
            self.rollout_affinity.pop(rollout_id, None)
            return None
        return rid

    def select_replica(self, req: GenerateReq, now: float) -> str | None:
        """Choose target replica via 3-level policy; returns None if cluster is saturated."""
        ready = self._ready_replicas()
        if not ready:
            return None
        ready_by_id = {r.replica_id: r for r in ready}
        min_branches = min(r.inflight_branches for r in ready)

        # Level 1: Multi-turn / parent-branch sticky affinity.
        affinity_candidates: list[str] = []
        if req.parent_rollout_id is not None:
            affinity_candidates.append(req.parent_rollout_id)
        affinity_candidates.append(req.rollout_ids[0])

        for rid_key in affinity_candidates:
            target_id = self._lookup_affinity(rid_key, now)
            if target_id is None:
                continue
            target_rec = ready_by_id.get(target_id)
            if target_rec is not None and self._can_admit(
                target_rec, req.n, is_sticky=True, min_ready_branches=min_branches
            ):
                return target_id

        # Level 2: Cold-prefix staking (PendingPrefixes) keyed by (version, loop_budget, hash).
        budget_key = req.loop_budget if req.loop_budget is not None else -1
        stake_key: PrefixStakeKey = (
            self.global_policy_version,
            budget_key,
            hash_prefix(req.token_ids),
        )
        stake = self.pending_prefixes.get(stake_key)
        if stake is not None:
            if stake.expire_ts <= now:
                self.pending_prefixes.pop(stake_key, None)
                stake = None
            else:
                stake_rec = ready_by_id.get(stake.replica_id)
                if (
                    stake_rec is not None
                    and stake.followers < self.pending_prefix_max_followers
                    and self._can_admit(
                        stake_rec,
                        req.n,
                        is_sticky=False,
                        min_ready_branches=min_branches,
                    )
                ):
                    stake.followers += 1
                    return stake_rec.replica_id

        # Level 3: Least-loaded admissible replica; register new cold-prefix stake.
        admissible = [
            r
            for r in ready
            if self._can_admit(
                r, req.n, is_sticky=False, min_ready_branches=min_branches
            )
        ]
        if not admissible:
            return None

        best = min(
            admissible,
            key=lambda r: (r.inflight_branches, r.kv_usage_ratio, r.replica_id),
        )
        self.pending_prefixes[stake_key] = PendingPrefixStake(
            replica_id=best.replica_id,
            expire_ts=now + self.pending_prefix_ttl_sec,
            followers=0,
        )
        return best.replica_id

    def record_dispatch(self, replica_id: str, req: GenerateReq, now: float) -> None:
        rec = self.replicas[replica_id]
        was_idle = rec.inflight_branches == 0 and rec.running_reqs == 0
        rec.inflight_branches += req.n
        if was_idle or rec.busy_since_ts is None:
            # Reset stall timer cleanly on idle -> busy transition.
            rec.busy_since_ts = now
            rec.last_step_advance_ts = now
        expire = now + self.affinity_ttl_sec
        for rid in req.rollout_ids:
            self.rollout_affinity[rid] = (replica_id, expire)

    def record_completion(self, replica_id: str, req_n: int, now: float) -> None:
        _ = now
        rec = self.replicas[replica_id]
        rec.inflight_branches = max(0, rec.inflight_branches - req_n)
        if rec.inflight_branches == 0 and rec.running_reqs == 0:
            rec.busy_since_ts = None

    def on_policy_version_bumped(self, new_version: int) -> None:
        self.global_policy_version = new_version
        self.pending_prefixes.clear()
