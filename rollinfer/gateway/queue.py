"""Gateway-side Staleness-ordered priority waiting queue."""

from __future__ import annotations

import asyncio
import heapq
from dataclasses import dataclass

from rollinfer.protocol.tito import GenerateReq, GenerateResp


class QueueFullError(RuntimeError):
    """Raised when the Gateway waiting queue reaches max_size."""


@dataclass
class QueuedRequest:
    """One request waiting at the Gateway door ordered by rollout_start_ts."""

    req: GenerateReq
    future: asyncio.Future[GenerateResp]
    enqueue_ts: float
    enqueue_seq: int
    timeout_sec: float | None = None

    @property
    def priority_key(self) -> tuple[float, int]:
        # Smaller rollout_start_ts (older multi-turn trajectory) jumps ahead.
        return (self.req.rollout_start_ts, self.enqueue_seq)

    @property
    def deadline_ts(self) -> float | None:
        if self.timeout_sec is None:
            return None
        return self.enqueue_ts + self.timeout_sec

    def is_expired(self, now: float) -> bool:
        return self.timeout_sec is not None and (now - self.enqueue_ts) >= self.timeout_sec


class PriorityWaitingQueue:
    """Min-heap priority queue ordered by (rollout_start_ts, enqueue_seq)."""

    def __init__(self, max_size: int = 1024) -> None:
        if max_size < 0:
            raise ValueError(f"max_size must be >= 0, got {max_size}")
        self.max_size = max_size
        self._heap: list[tuple[tuple[float, int], QueuedRequest]] = []

    def __len__(self) -> int:
        return len(self._heap)

    def push(self, item: QueuedRequest) -> None:
        if len(self._heap) >= self.max_size:
            raise QueueFullError(
                f"Gateway waiting queue is full (max_size={self.max_size})"
            )
        heapq.heappush(self._heap, (item.priority_key, item))

    def peek(self) -> QueuedRequest | None:
        if not self._heap:
            return None
        return self._heap[0][1]

    def pop(self) -> QueuedRequest | None:
        if not self._heap:
            return None
        return heapq.heappop(self._heap)[1]

    def next_deadline(self) -> float | None:
        """Return the earliest expiration timestamp across all queued requests."""
        earliest: float | None = None
        for _, item in self._heap:
            dl = item.deadline_ts
            if dl is not None and (earliest is None or dl < earliest):
                earliest = dl
        return earliest

    def remove_by_future(self, future: asyncio.Future[GenerateResp]) -> bool:
        """Remove a queued entry matching future (e.g., on caller cancellation)."""
        kept: list[tuple[tuple[float, int], QueuedRequest]] = []
        removed = False
        for entry in self._heap:
            if not removed and entry[1].future is future:
                removed = True
            else:
                kept.append(entry)
        if removed:
            heapq.heapify(kept)
            self._heap = kept
        return removed

    def pop_expired(self, now: float) -> list[QueuedRequest]:
        expired: list[QueuedRequest] = []
        kept: list[tuple[tuple[float, int], QueuedRequest]] = []
        for entry in self._heap:
            if entry[1].is_expired(now):
                expired.append(entry[1])
            else:
                kept.append(entry)
        if expired:
            heapq.heapify(kept)
            self._heap = kept
        return expired

    def pop_all(self) -> list[QueuedRequest]:
        out: list[QueuedRequest] = []
        while self._heap:
            out.append(heapq.heappop(self._heap)[1])
        return out
