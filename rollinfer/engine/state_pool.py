"""3D pool-aware GPU state pool implementing KVStateAccessor with transactional safety."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass

import torch

from rollinfer.kernels.attention import write_kv_paged
from rollinfer.models.base import LayerStateSpec, ModelStatePlan, StateKind
from rollinfer.runner.forward_batch import ForwardBatch, KVStateAccessor, LayerKVView

# Independent physical page namespace: (state_kind, stage, effective_pass_idx).
PoolKey = tuple[StateKind, str, int]
EvictCallback = Callable[[PoolKey, int], int]

EVICTED_PAGE_ID = -1


class OutOfPagesError(RuntimeError):
    """Raised when a KV pool cannot satisfy a page allocation even after eviction."""


@dataclass
class PagePoolMeta:
    """CPU-side physical page allocator and refcount tracker for one PoolKey."""

    pool_key: PoolKey
    num_pages: int
    page_size: int
    free_pages: deque[int]
    refcounts: list[int]
    page_policy_versions: list[int]
    layer_indices: tuple[int, ...]
    sliding_window: int | None


@dataclass
class ActiveSeqState:
    """Linear per-pool page tables with strictly separated committed vs reserved lengths."""

    seq_id: int
    rollout_id: str
    loop_budget: int
    policy_version: int
    committed_len: int  # Tokens whose KV is already written on GPU
    reserved_len: int  # Tokens reserved for the active forward step (>= committed_len)
    pool_pages: dict[PoolKey, list[int]]  # EVICTED_PAGE_ID (-1) marks evicted SWA page
    tail_cow: dict[PoolKey, bool]  # True while sharing parent's partial tail page read-only
    tail_valid_len: int  # Valid tokens in the shared partial tail page (committed_len % P)


class PoolTransaction:
    """All-or-nothing journal for multi-pool allocations and refcount mutations."""

    def __init__(self, state_pool: StatePool) -> None:
        self._pool = state_pool
        self._allocated: list[tuple[PoolKey, int]] = []
        self._inc_refs: list[tuple[PoolKey, int]] = []
        self._deferred_dec_refs: list[tuple[PoolKey, int]] = []
        self._pending_copies: list[tuple[PoolKey, int, int, int]] = []
        self._finalized = False

    def alloc(
        self,
        pool_key: PoolKey,
        policy_version: int,
        evict_fn: EvictCallback | None = None,
    ) -> int:
        pid = self._pool.alloc_page(pool_key, policy_version, evict_fn=evict_fn)
        self._allocated.append((pool_key, pid))
        return pid

    def inc_ref(self, pool_key: PoolKey, page_id: int) -> None:
        self._pool.inc_ref(pool_key, page_id)
        self._inc_refs.append((pool_key, page_id))

    def defer_dec_ref(self, pool_key: PoolKey, page_id: int) -> None:
        """Schedule a dec_ref to run only when commit() succeeds."""
        self._deferred_dec_refs.append((pool_key, page_id))

    def queue_copy(
        self, pool_key: PoolKey, src_page: int, dst_page: int, num_tokens: int
    ) -> None:
        if num_tokens > 0:
            self._pending_copies.append((pool_key, src_page, dst_page, num_tokens))

    def commit(self) -> None:
        if self._finalized:
            return
        for pool_key, src_page, dst_page, num_tokens in self._pending_copies:
            self._pool.copy_page_prefix(pool_key, src_page, dst_page, num_tokens)
        for pool_key, page_id in self._deferred_dec_refs:
            self._pool.dec_ref(pool_key, page_id)
        self._finalized = True

    def rollback(self) -> None:
        if self._finalized:
            return
        for pool_key, page_id in reversed(self._inc_refs):
            self._pool.dec_ref(pool_key, page_id)
        for pool_key, page_id in reversed(self._allocated):
            self._pool.dec_ref(pool_key, page_id)
        self._finalized = True


class StatePool(KVStateAccessor):
    """3D pool-aware GPU KV allocator with refcounting, CoW/eager tail copy, and SWA eviction."""

    def __init__(
        self,
        state_plan: ModelStatePlan,
        num_pages_per_pool: int | dict[PoolKey, int],
        page_size: int,
        device: torch.device,
        dtype: torch.dtype,
        max_graph_batch_size: int = 0,
    ) -> None:
        if page_size < 1:
            raise ValueError(f"page_size must be >= 1, got {page_size}")
        if max_graph_batch_size < 0:
            raise ValueError(
                f"max_graph_batch_size must be >= 0, got {max_graph_batch_size}"
            )
        self._state_plan = state_plan
        self._page_size = page_size
        self._device = device
        self._dtype = dtype
        # Reserve ceil(max_graph_batch_size / page_size) extra scratch pages at the tail of
        # each KV pool so every CUDA Graph padded row owns a unique, race-free write slot.
        self._num_scratch_pages = (
            (max_graph_batch_size + page_size - 1) // page_size
            if max_graph_batch_size > 0
            else 0
        )

        self._layer_specs: dict[int, LayerStateSpec] = {}
        self._pool_key_by_layer_pass: dict[tuple[int, int], PoolKey] = {}
        self._buffers: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}
        self._pools: dict[PoolKey, PagePoolMeta] = {}
        self._active_seqs: dict[int, ActiveSeqState] = {}

        # Group layers by PoolKey first so each PoolKey knows its full layer list.
        pool_layers: dict[PoolKey, list[int]] = {}
        pool_swa: dict[PoolKey, int | None] = {}
        layer_pass_entries: list[tuple[LayerStateSpec, int, PoolKey]] = []

        for spec in state_plan.layer_specs:
            if spec.state_kind not in (StateKind.KV_FULL, StateKind.KV_SWA):
                continue
            self._layer_specs[spec.physical_layer] = spec
            num_passes = (
                state_plan.max_loops
                if spec.stage == "core" and spec.kv_mode == "per_loop"
                else 1
            )
            for eff_pass in range(num_passes):
                pool_key: PoolKey = (spec.state_kind, spec.stage, eff_pass)
                self._pool_key_by_layer_pass[(spec.physical_layer, eff_pass)] = pool_key
                pool_layers.setdefault(pool_key, []).append(spec.physical_layer)
                if pool_key in pool_swa and pool_swa[pool_key] != spec.sliding_window:
                    raise ValueError(
                        f"Mixed sliding_window values inside pool {pool_key}: "
                        f"{pool_swa[pool_key]} vs {spec.sliding_window}"
                    )
                pool_swa[pool_key] = spec.sliding_window
                layer_pass_entries.append((spec, eff_pass, pool_key))

        for pool_key, layers in pool_layers.items():
            if isinstance(num_pages_per_pool, dict):
                n_pages = num_pages_per_pool[pool_key]
            else:
                n_pages = num_pages_per_pool
            if n_pages < 1:
                raise ValueError(f"num_pages must be >= 1 for pool {pool_key}")
            self._pools[pool_key] = PagePoolMeta(
                pool_key=pool_key,
                num_pages=n_pages,
                page_size=page_size,
                free_pages=deque(range(n_pages)),
                refcounts=[0] * n_pages,
                page_policy_versions=[-1] * n_pages,
                layer_indices=tuple(layers),
                sliding_window=pool_swa[pool_key],
            )

        self._layer_pass_entries = list(layer_pass_entries)
        self._routing_table: torch.Tensor | None = None
        self.skip_host_attention_validation: bool = False
        self._batch_validated: bool = False
        self._batch_q_lens: dict[int, int] = {}
        self._batch_pos_cache: dict[
            int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        ] = {}
        self._batch_layout_cache: dict[
            tuple[tuple[int, ...], int, tuple[tuple[int, ...], ...]],
            tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        ] = {}
        has_sconv = any(
            s.state_kind in (StateKind.SHORT_CONV_ATTN, StateKind.SHORT_CONV_MLP)
            for s in state_plan.layer_specs
        )
        self._boundary_states: dict[tuple[int, int, StateKind], torch.Tensor] | None = (
            {} if has_sconv else None
        )
        self._is_kv_allocated: bool = False
        self._allocate_buffers()

    def _allocate_buffers(self) -> None:
        self._buffers.clear()
        for spec, eff_pass, pool_key in self._layer_pass_entries:
            total_pages = self._pools[pool_key].num_pages + self._num_scratch_pages
            k_buf = torch.zeros(
                (total_pages, self._page_size, spec.num_kv_heads, spec.head_dim),
                dtype=self._dtype,
                device=self._device,
            )
            v_buf = torch.zeros(
                (total_pages, self._page_size, spec.num_kv_heads, spec.head_dim),
                dtype=self._dtype,
                device=self._device,
            )
            self._buffers[(spec.physical_layer, eff_pass)] = (k_buf, v_buf)

        if self._state_plan.num_moe_layers > 0:
            anchor_pages = next(iter(self._pools.values())).num_pages
            self._routing_table = torch.empty(
                (
                    anchor_pages,
                    self._page_size,
                    self._state_plan.num_moe_layers,
                    self._state_plan.max_loops,
                    self._state_plan.moe_top_k,
                ),
                dtype=torch.int16,
                device=self._device,
            )
        self._is_kv_allocated = True

    @property
    def is_kv_allocated(self) -> bool:
        return self._is_kv_allocated

    def release_kv_memory(self) -> None:
        """Release all GPU KV buffers and reset page metadata while keeping StatePool alive."""
        if self._active_seqs:
            raise RuntimeError(
                f"Cannot release KV memory with {len(self._active_seqs)} active sequences"
            )
        self._buffers.clear()
        self._batch_pos_cache.clear()
        self._batch_layout_cache.clear()
        self._batch_q_lens.clear()
        self._routing_table = None
        if self._boundary_states is not None:
            self._boundary_states.clear()
        for meta in self._pools.values():
            meta.free_pages = deque(range(meta.num_pages))
            meta.refcounts = [0] * meta.num_pages
            meta.page_policy_versions = [-1] * meta.num_pages
        self._is_kv_allocated = False
        if self._device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()

    def allocate_kv_memory(self) -> None:
        """Reallocate GPU KV tensors in place with original pool geometry."""
        if self._is_kv_allocated:
            return
        if self._active_seqs:
            raise RuntimeError("Cannot reallocate KV memory while active sequences exist")
        for meta in self._pools.values():
            meta.free_pages = deque(range(meta.num_pages))
            meta.refcounts = [0] * meta.num_pages
            meta.page_policy_versions = [-1] * meta.num_pages
        self._allocate_buffers()

    @property
    def page_size(self) -> int:
        return self._page_size

    @property
    def state_plan(self) -> ModelStatePlan:
        return self._state_plan

    @property
    def pool_keys(self) -> tuple[PoolKey, ...]:
        return tuple(self._pools.keys())

    @property
    def has_routing_table(self) -> bool:
        return self._routing_table is not None

    @property
    def has_boundary_states(self) -> bool:
        return self._boundary_states is not None

    def get_pool_meta(self, pool_key: PoolKey) -> PagePoolMeta:
        return self._pools[pool_key]

    @property
    def num_scratch_pages(self) -> int:
        return self._num_scratch_pages

    def scratch_base_page(self, pool_key: PoolKey) -> int:
        """Starting physical page ID of the dedicated CUDA Graph scratch region for pool_key."""
        if self._num_scratch_pages <= 0:
            raise RuntimeError(
                "StatePool was initialized with max_graph_batch_size=0 (no scratch pages)"
            )
        return self._pools[pool_key].num_pages

    def pool_key_for_layer_pass(self, physical_layer: int, pass_idx: int) -> PoolKey:
        eff_pass = self._effective_pass(physical_layer, pass_idx)
        return self._pool_key_by_layer_pass[(physical_layer, eff_pass)]

    def get_layer_buffers(
        self, physical_layer: int, pass_idx: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self._is_kv_allocated:
            raise RuntimeError("KV cache memory is released (sleeping)")
        eff_pass = self._effective_pass(physical_layer, pass_idx)
        return self._buffers[(physical_layer, eff_pass)]

    def get_pool_sliding_window(self, pool_key: PoolKey) -> int | None:
        return self._pools[pool_key].sliding_window

    def _effective_pass(self, physical_layer: int, pass_idx: int) -> int:
        spec = self._layer_specs[physical_layer]
        if spec.stage == "core" and spec.kv_mode == "per_loop":
            return pass_idx
        return 0

    def pools_for_loop_budget(self, loop_budget: int) -> list[PoolKey]:
        if loop_budget < 1 or loop_budget > self._state_plan.max_loops:
            raise ValueError(
                f"loop_budget={loop_budget} out of range [1, {self._state_plan.max_loops}]"
            )
        pools: list[PoolKey] = []
        for pool_key in self._pools:
            _, stage, eff_pass = pool_key
            if stage == "core" and eff_pass >= loop_budget:
                continue
            pools.append(pool_key)
        return pools

    # --- Physical page refcounting and GPU slice copy ---

    def alloc_page(
        self,
        pool_key: PoolKey,
        policy_version: int,
        evict_fn: EvictCallback | None = None,
    ) -> int:
        if not self._is_kv_allocated:
            raise RuntimeError("Cannot allocate KV page while KV cache memory is released (sleeping)")
        meta = self._pools[pool_key]
        if not meta.free_pages and evict_fn is not None:
            evict_fn(pool_key, 1)
        if not meta.free_pages:
            raise OutOfPagesError(
                f"KV pool {pool_key} out of physical pages "
                f"(capacity={meta.num_pages})"
            )
        pid = meta.free_pages.popleft()
        assert meta.refcounts[pid] == 0, f"Free page {pid} in {pool_key} had refcount!=0"
        meta.refcounts[pid] = 1
        meta.page_policy_versions[pid] = policy_version
        return pid

    def inc_ref(self, pool_key: PoolKey, page_id: int, delta: int = 1) -> None:
        if page_id < 0:
            raise ValueError(f"Cannot inc_ref sentinel page_id={page_id} in {pool_key}")
        meta = self._pools[pool_key]
        if meta.refcounts[page_id] <= 0:
            raise RuntimeError(
                f"Cannot inc_ref unallocated page {page_id} in pool {pool_key}"
            )
        meta.refcounts[page_id] += delta

    def dec_ref(self, pool_key: PoolKey, page_id: int, delta: int = 1) -> int:
        if page_id < 0:
            raise ValueError(f"Cannot dec_ref sentinel page_id={page_id} in {pool_key}")
        meta = self._pools[pool_key]
        if meta.refcounts[page_id] < delta:
            raise RuntimeError(
                f"Refcount underflow on page {page_id} in pool {pool_key}: "
                f"rc={meta.refcounts[page_id]}, delta={delta}"
            )
        meta.refcounts[page_id] -= delta
        if meta.refcounts[page_id] == 0:
            meta.page_policy_versions[page_id] = -1
            meta.free_pages.append(page_id)
        return meta.refcounts[page_id]

    def free_page_count(self, pool_key: PoolKey) -> int:
        return len(self._pools[pool_key].free_pages)

    def refcount(self, pool_key: PoolKey, page_id: int) -> int:
        return self._pools[pool_key].refcounts[page_id]

    def copy_page_prefix(
        self,
        pool_key: PoolKey,
        src_page_id: int,
        dst_page_id: int,
        num_tokens: int,
    ) -> None:
        """Copy [0:num_tokens] from src_page_id to dst_page_id across all layers in pool_key."""
        if num_tokens <= 0:
            return
        if num_tokens > self._page_size:
            raise ValueError(
                f"num_tokens={num_tokens} exceeds page_size={self._page_size}"
            )
        meta = self._pools[pool_key]
        eff_pass = pool_key[2]
        for layer_idx in meta.layer_indices:
            k_buf, v_buf = self._buffers[(layer_idx, eff_pass)]
            k_buf[dst_page_id, :num_tokens].copy_(k_buf[src_page_id, :num_tokens])
            v_buf[dst_page_id, :num_tokens].copy_(v_buf[src_page_id, :num_tokens])

    def verify_integrity(self) -> None:
        """Assert refcount and free-list invariants across every KV pool."""
        for pool_key, meta in self._pools.items():
            free_set = set(meta.free_pages)
            if len(free_set) != len(meta.free_pages):
                raise AssertionError(f"Duplicate page IDs in free_pages for {pool_key}")
            used_count = 0
            for pid, rc in enumerate(meta.refcounts):
                if rc < 0:
                    raise AssertionError(
                        f"Negative refcount {rc} for page {pid} in {pool_key}"
                    )
                if rc == 0:
                    if pid not in free_set:
                        raise AssertionError(
                            f"Page {pid} in {pool_key} has rc=0 but is missing from free_pages"
                        )
                else:
                    if pid in free_set:
                        raise AssertionError(
                            f"Page {pid} in {pool_key} has rc={rc} but is still in free_pages"
                        )
                    used_count += 1
            if used_count + len(free_set) != meta.num_pages:
                raise AssertionError(
                    f"Page leak detected in {pool_key}: "
                    f"used={used_count}, free={len(free_set)}, cap={meta.num_pages}"
                )

    # --- Active branch lifecycle ---

    def register_active_seq(self, state: ActiveSeqState) -> None:
        if state.seq_id in self._active_seqs:
            raise ValueError(f"seq_id={state.seq_id} is already registered")
        self._active_seqs[state.seq_id] = state

    def has_active_seq(self, seq_id: int) -> bool:
        return seq_id in self._active_seqs

    def get_active_seq(self, seq_id: int) -> ActiveSeqState:
        return self._active_seqs[seq_id]

    def set_active_rollout_id(self, seq_id: int, rollout_id: str) -> None:
        """Update rollout_id on an active sequence (used by n>1 single-survivor fast path)."""
        self._active_seqs[seq_id].rollout_id = rollout_id

    def max_kv_usage_ratio(self) -> float:
        """Return peak physical page utilization across all managed KV pools in [0.0, 1.0]."""
        if not self._pools:
            return 0.0
        peak = 0.0
        for meta in self._pools.values():
            used = meta.num_pages - len(meta.free_pages)
            ratio = used / meta.num_pages
            if ratio > peak:
                peak = ratio
        return peak

    def unregister_active_seq(self, seq_id: int) -> ActiveSeqState:
        return self._active_seqs.pop(seq_id)

    def prepare_step(
        self,
        seq_id: int,
        new_total_len: int,
        earliest_query_pos: int | None = None,
        evict_fn: EvictCallback | None = None,
    ) -> None:
        """Transactionally resolve CoW tail copy, allocate pages up to new_total_len,
        and release SWA pages strictly older than earliest_query_pos's sliding window.

        On OutOfPagesError in any pool, rolls back all allocations and refcount edits so
        the sequence remains cleanly at committed_len == reserved_len.
        """
        state = self._active_seqs[seq_id]
        if state.reserved_len != state.committed_len:
            raise RuntimeError(
                f"seq_id={seq_id} has uncommitted reservation "
                f"(committed={state.committed_len}, reserved={state.reserved_len})"
            )
        if earliest_query_pos is None:
            earliest_query_pos = state.committed_len
        if earliest_query_pos < 0 or earliest_query_pos > state.committed_len:
            raise ValueError(
                f"earliest_query_pos={earliest_query_pos} must be in "
                f"[0, committed_len={state.committed_len}]"
            )
        if new_total_len < state.committed_len or new_total_len <= earliest_query_pos:
            raise ValueError(
                f"Invalid new_total_len={new_total_len} for "
                f"committed_len={state.committed_len}, earliest_query_pos={earliest_query_pos}"
            )

        # Identify permanently expired SWA pages strictly before earliest_query_pos's
        # sliding window, WITHOUT mutating state.pool_pages or refcounts yet so any
        # downstream OutOfPagesError leaves SWA page tables and free_pages 100% intact.
        # If an SWA pool runs out of free pages, exclusively-owned (rc==1) expired pages
        # of this sequence can be staged for recycling and only take effect on commit().
        expired_by_pool: dict[PoolKey, list[tuple[int, int]]] = {}
        recyclable_by_pool: dict[PoolKey, deque[tuple[int, int]]] = {}
        for pool_key, pages in state.pool_pages.items():
            window = self._pools[pool_key].sliding_window
            if window is None:
                continue
            min_readable_pos = max(0, earliest_query_pos - window + 1)
            min_readable_page = min_readable_pos // self._page_size
            limit = min(min_readable_page, len(pages))
            exp_list: list[tuple[int, int]] = []
            rec_queue: deque[tuple[int, int]] = deque()
            for logical_p in range(limit):
                pid = pages[logical_p]
                if pid != EVICTED_PAGE_ID:
                    exp_list.append((logical_p, pid))
                    if self.refcount(pool_key, pid) == 1:
                        rec_queue.append((logical_p, pid))
            if exp_list:
                expired_by_pool[pool_key] = exp_list
            if rec_queue:
                recyclable_by_pool[pool_key] = rec_queue

        needed_pages = (new_total_len + self._page_size - 1) // self._page_size
        next_pool_pages: dict[PoolKey, list[int]] = {}
        next_tail_cow: dict[PoolKey, bool] = {}

        tx = PoolTransaction(self)
        try:
            for pool_key, orig_pages in state.pool_pages.items():
                pages_copy = list(orig_pages)
                cow_flag = state.tail_cow[pool_key]
                recycled_pids: set[int] = set()
                rec_queue = recyclable_by_pool.get(pool_key)

                # Mark expired SWA positions as evicted in the staged copy (committed only
                # if every pool succeeds).
                for logical_p, _ in expired_by_pool.get(pool_key, ()):
                    pages_copy[logical_p] = EVICTED_PAGE_ID

                def _alloc_or_recycle(pk: PoolKey) -> int:
                    # Strict priority: 1) free page -> 2) this seq's expired exclusive SWA page -> 3) tree eviction.
                    if self.free_page_count(pk) > 0:
                        return tx.alloc(pk, state.policy_version, evict_fn=None)
                    if rec_queue:
                        _, rec_pid = rec_queue.popleft()
                        recycled_pids.add(rec_pid)
                        return rec_pid
                    return tx.alloc(pk, state.policy_version, evict_fn=evict_fn)

                # Trigger CoW copy on the shared partial tail page before appending new tokens.
                if cow_flag and new_total_len > state.committed_len:
                    assert pages_copy, "tail_cow=True requires a shared tail page"
                    old_tail = pages_copy[-1]
                    assert old_tail != EVICTED_PAGE_ID
                    new_tail = _alloc_or_recycle(pool_key)
                    tx.queue_copy(pool_key, old_tail, new_tail, state.tail_valid_len)
                    tx.defer_dec_ref(pool_key, old_tail)
                    pages_copy[-1] = new_tail
                    cow_flag = False

                while len(pages_copy) < needed_pages:
                    new_pid = _alloc_or_recycle(pool_key)
                    pages_copy.append(new_pid)

                # Release any expired SWA pages that were not recycled, only on commit().
                for _, exp_pid in expired_by_pool.get(pool_key, ()):
                    if exp_pid not in recycled_pids:
                        tx.defer_dec_ref(pool_key, exp_pid)

                next_pool_pages[pool_key] = pages_copy
                next_tail_cow[pool_key] = cow_flag

            tx.commit()
        except Exception:
            tx.rollback()
            raise

        state.pool_pages = next_pool_pages
        state.tail_cow = next_tail_cow
        state.reserved_len = new_total_len

    def mark_step_committed(
        self, seq_id: int, new_committed_len: int | None = None
    ) -> None:
        """Advance committed_len after LoopModelRunner.forward() writes KV on GPU."""
        state = self._active_seqs[seq_id]
        target = state.reserved_len if new_committed_len is None else new_committed_len
        if target < state.committed_len or target > state.reserved_len:
            raise ValueError(
                f"new_committed_len={target} out of range "
                f"[{state.committed_len}, {state.reserved_len}]"
            )
        if target < state.reserved_len:
            keep_pages = (target + self._page_size - 1) // self._page_size
            for pool_key, pages in state.pool_pages.items():
                while len(pages) > keep_pages:
                    pid = pages.pop()
                    if pid != EVICTED_PAGE_ID:
                        self.dec_ref(pool_key, pid)
        state.committed_len = target
        state.reserved_len = target
        state.tail_valid_len = target % self._page_size
        if state.tail_valid_len == 0:
            for pool_key in state.tail_cow:
                state.tail_cow[pool_key] = False

    def abort_step_reservation(self, seq_id: int) -> None:
        """Revert an unexecuted prepare_step() reservation back to committed_len."""
        state = self._active_seqs[seq_id]
        if state.reserved_len == state.committed_len:
            return
        keep_pages = (state.committed_len + self._page_size - 1) // self._page_size
        for pool_key, pages in state.pool_pages.items():
            while len(pages) > keep_pages:
                pid = pages.pop()
                if pid != EVICTED_PAGE_ID:
                    self.dec_ref(pool_key, pid)
        state.reserved_len = state.committed_len

    # --- KVStateAccessor implementation ---

    @contextmanager
    def forward_batch_context(self, batch: ForwardBatch) -> Iterator[None]:
        """Validate readable/write pages once on CPU and deduplicate pool views across layers.

        Model-agnostic: eliminates O(num_layers) GPU->CPU .item()/.tolist() syncs and
        redundant page_table H2D transfers during Prefill and Eager Decode while preserving
        the exact evicted-page (-1) RuntimeError guard.
        """
        if batch.start_positions_cpu is None or batch.seq_q_lens_cpu is None:
            yield
            return

        page_size = self._page_size
        q_lens_map: dict[int, int] = {}
        for i, sid in enumerate(batch.seq_ids):
            state = self._active_seqs[sid]
            min_q = batch.start_positions_cpu[i]
            q_len = batch.seq_q_lens_cpu[i]
            q_lens_map[sid] = q_len
            max_q = min_q + q_len - 1
            seq_len = state.reserved_len

            write_first = min_q // page_size
            write_last = max_q // page_size
            for pk, pages in state.pool_pages.items():
                n_pages = len(pages)
                window = self._pools[pk].sliding_window
                k_start = max(0, min_q - window + 1) if window is not None else 0
                k_end = min(max_q + 1, seq_len)
                if k_end > k_start:
                    first_lp = k_start // page_size
                    last_lp = (k_end - 1) // page_size
                    for lp in range(first_lp, last_lp + 1):
                        if lp >= n_pages or pages[lp] < 0:
                            raise RuntimeError(
                                f"Invalid evicted KV page (-1) encountered in readable range "
                                f"[{k_start}, {k_end}) for sequence index {i} "
                                f"(sliding_window={window})"
                            )
                for lp in range(write_first, write_last + 1):
                    if lp >= n_pages or pages[lp] < 0:
                        raise RuntimeError(
                            f"Cannot write KV into evicted/unallocated page (-1) for pool {pk}"
                        )

        prev_skip = self.skip_host_attention_validation
        self.skip_host_attention_validation = True
        self._batch_validated = True
        self._batch_q_lens = q_lens_map
        self._batch_pos_cache.clear()
        self._batch_layout_cache.clear()
        try:
            yield
        finally:
            self.skip_host_attention_validation = prev_skip
            self._batch_validated = False
            self._batch_q_lens.clear()
            self._batch_pos_cache.clear()
            self._batch_layout_cache.clear()

    def get_layer_kv_view(
        self,
        physical_layer: int,
        pass_idx: int,
        seq_ids: tuple[int, ...],
        token_positions: torch.Tensor,
        token_to_seq: torch.Tensor,
    ) -> LayerKVView:
        eff_pass = self._effective_pass(physical_layer, pass_idx)
        pool_key = self._pool_key_by_layer_pass[(physical_layer, eff_pass)]
        k_cache, v_cache = self._buffers[(physical_layer, eff_pass)]

        seq_pages: list[list[int]] = []
        seq_lens_list: list[int] = []
        for sid in seq_ids:
            state = self._active_seqs[sid]
            seq_pages.append(state.pool_pages[pool_key])
            seq_lens_list.append(state.reserved_len)

        max_q_len: int | None = None
        if self._batch_validated:
            max_q_len = max((self._batch_q_lens.get(sid, 1) for sid in seq_ids), default=1)
            pos_id = id(token_positions)
            layout_key = tuple(tuple(p) for p in seq_pages)
            cache_key = (seq_ids, pos_id, layout_key)
            cached = self._batch_layout_cache.get(cache_key)
            if cached is not None:
                page_table, seq_lens, slot_mapping = cached
                return LayerKVView(
                    k_cache=k_cache,
                    v_cache=v_cache,
                    page_size=self._page_size,
                    page_table=page_table,
                    slot_mapping=slot_mapping,
                    seq_lens=seq_lens,
                    max_q_len=max_q_len,
                )

            pos_cached = self._batch_pos_cache.get(pos_id)
            if pos_cached is None:
                logical_pages = torch.div(
                    token_positions, self._page_size, rounding_mode="floor"
                ).long()
                page_offsets = token_positions % self._page_size
                self._batch_pos_cache[pos_id] = (
                    token_positions,
                    logical_pages,
                    page_offsets,
                )
            else:
                _, logical_pages, page_offsets = pos_cached

            max_pages = max(len(p) for p in seq_pages)
            page_table_rows = [
                p + [EVICTED_PAGE_ID] * (max_pages - len(p)) for p in seq_pages
            ]
            page_table = torch.tensor(
                page_table_rows, dtype=torch.int32, device=self._device
            )
            seq_lens = torch.tensor(
                seq_lens_list, dtype=torch.int32, device=self._device
            )
            phys_pages = page_table[token_to_seq.long(), logical_pages]
            slot_mapping = (
                phys_pages.to(torch.int64) * self._page_size + page_offsets
            ).to(torch.int32)
            self._batch_layout_cache[cache_key] = (page_table, seq_lens, slot_mapping)
            return LayerKVView(
                k_cache=k_cache,
                v_cache=v_cache,
                page_size=self._page_size,
                page_table=page_table,
                slot_mapping=slot_mapping,
                seq_lens=seq_lens,
                max_q_len=max_q_len,
            )

        max_pages = max(len(p) for p in seq_pages)
        # Pad unused trailing columns with EVICTED_PAGE_ID (-1) so OOB reads fail loudly.
        page_table_rows = [
            p + [EVICTED_PAGE_ID] * (max_pages - len(p)) for p in seq_pages
        ]
        page_table = torch.tensor(
            page_table_rows, dtype=torch.int32, device=self._device
        )
        seq_lens = torch.tensor(seq_lens_list, dtype=torch.int32, device=self._device)

        logical_pages = torch.div(
            token_positions, self._page_size, rounding_mode="floor"
        )
        page_offsets = token_positions % self._page_size
        phys_pages = page_table[token_to_seq.long(), logical_pages.long()]
        if bool((phys_pages < 0).any().item()):
            raise RuntimeError(
                f"Cannot write KV into evicted/unallocated page (-1) for pool {pool_key}"
            )
        slot_mapping = (
            phys_pages.to(torch.int64) * self._page_size + page_offsets
        ).to(torch.int32)

        return LayerKVView(
            k_cache=k_cache,
            v_cache=v_cache,
            page_size=self._page_size,
            page_table=page_table,
            slot_mapping=slot_mapping,
            seq_lens=seq_lens,
        )

    def write_kv(
        self,
        kv_view: LayerKVView,
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> None:
        write_kv_paged(kv_view.k_cache, kv_view.v_cache, kv_view.slot_mapping, k, v)
