"""RL and Loop-native segmented prefix tree backed by StatePool."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Literal

from rollinfer.engine.state_pool import (
    EVICTED_PAGE_ID,
    ActiveSeqState,
    OutOfPagesError,
    PoolKey,
    PoolTransaction,
    StatePool,
)

KVMode = Literal["per_loop", "last_loop"]
CopyMode = Literal["cow", "eager"]
# Separate tree roots by (policy_version, kv_mode, loop_budget) so identical prompts
# across versions or loop budgets coexist cleanly without cross-contaminating Coda KV.
RootKey = tuple[int, KVMode, int]


@dataclass
class TreeNode:
    """Contiguous completed token segment in the segmented prefix tree."""

    node_id: int
    root_key: RootKey
    parent: TreeNode | None
    start_pos: int
    token_ids: list[int]
    first_logical_page: int
    pool_page_ids: dict[PoolKey, list[int]]
    children: dict[int, TreeNode] = field(default_factory=dict)

    # RL lifecycle & eviction metadata
    lock_ref: int = 0
    leases: dict[str, tuple[float, float]] = field(default_factory=dict)
    last_access_ts: float = 0.0

    @property
    def is_root(self) -> bool:
        return self.parent is None

    @property
    def end_pos(self) -> int:
        return self.start_pos + len(self.token_ids)

    @property
    def policy_version(self) -> int:
        return self.root_key[0]

    @property
    def loop_budget(self) -> int:
        return self.root_key[2]


@dataclass(frozen=True)
class PrefixMatchResult:
    """Result of matching a prompt against SegmentedPrefixTree."""

    root_key: RootKey
    matched_node: TreeNode
    matched_len: int
    effective_prefix_len: int
    recompute_tokens: list[int]
    recompute_start_pos: int
    # Exact prefix tokens for [0, effective_prefix_len) so binding safely re-resolves
    # the live tree path even if another request split matched_node in between.
    matched_prefix_tokens: tuple[int, ...] = ()


class SegmentedPrefixTree:
    """Segmented Radix tree with whole-page sharing, CoW/eager tail copy, and RL eviction.

    M1-2 v1 scope:
    - Exact full-prefix hits only within identical (policy_version, kv_mode, loop_budget)
      roots under per_loop mode (avoids mixing 4-loop Coda KV into 2-loop requests).
    - 1-token tail rollback on 100% hit is restricted strictly to per_loop mode.
    - SWA readability is verified before returning any prefix hit.
    - Branch creation, CoW/extend, and n=G atomic fork are transactionally rolled back
      on OutOfPagesError.
    """

    def __init__(
        self,
        state_pool: StatePool,
        kv_mode: KVMode,
        current_policy_version: int = 0,
    ) -> None:
        self.state_pool = state_pool
        self.kv_mode: KVMode = kv_mode
        self.current_policy_version = current_policy_version
        self._next_node_id = 1
        self._roots: dict[RootKey, TreeNode] = {}
        # Maps active seq_id -> the TreeNode whose ancestor path has lock_ref incremented.
        self._active_pins: dict[int, TreeNode] = {}

    def _get_or_create_root(self, root_key: RootKey) -> TreeNode:
        root = self._roots.get(root_key)
        if root is None:
            root = TreeNode(
                node_id=self._next_node_id,
                root_key=root_key,
                parent=None,
                start_pos=0,
                token_ids=[],
                first_logical_page=0,
                pool_page_ids={},
                last_access_ts=time.monotonic(),
            )
            self._next_node_id += 1
            self._roots[root_key] = root
        return root

    def _inc_path_lock(self, node: TreeNode, delta: int = 1) -> None:
        cur: TreeNode | None = node
        while cur is not None and not cur.is_root:
            cur.lock_ref += delta
            cur = cur.parent

    def _dec_path_lock(self, node: TreeNode, delta: int = 1) -> None:
        cur: TreeNode | None = node
        while cur is not None and not cur.is_root:
            if cur.lock_ref < delta:
                raise RuntimeError(
                    f"lock_ref underflow on node {cur.node_id}: "
                    f"lock_ref={cur.lock_ref}, delta={delta}"
                )
            cur.lock_ref -= delta
            cur = cur.parent

    def _collect_linear_pages(
        self, leaf_node: TreeNode, prefix_len: int, pools: list[PoolKey]
    ) -> dict[PoolKey, list[int]]:
        """Assemble contiguous logical-to-physical page tables covering [0, prefix_len).

        Child nodes that copied and completed a partial parent tail page cleanly override
        the parent's partial page for that logical page index, preserving the invariant:
        every page before the final tail page is full and contiguous.
        """
        if prefix_len == 0:
            return {k: [] for k in pools}

        page_size = self.state_pool.page_size
        num_pages = (prefix_len + page_size - 1) // page_size

        chain: list[TreeNode] = []
        cur: TreeNode | None = leaf_node
        while cur is not None and not cur.is_root:
            chain.append(cur)
            cur = cur.parent
        chain.reverse()

        result: dict[PoolKey, list[int]] = {}
        for pool_key in pools:
            linear = [EVICTED_PAGE_ID] * num_pages
            for node in chain:
                node_pages = node.pool_page_ids.get(pool_key)
                if not node_pages:
                    continue
                for offset_idx, pid in enumerate(node_pages):
                    logical_p = node.first_logical_page + offset_idx
                    if logical_p >= num_pages:
                        break
                    linear[logical_p] = pid
            result[pool_key] = linear
        return result

    def _find_node_at_pos(self, leaf_node: TreeNode, target_pos: int) -> TreeNode:
        """Walk upward from leaf_node to locate the node covering target_pos."""
        cur = leaf_node
        while not cur.is_root and cur.start_pos >= target_pos:
            assert cur.parent is not None
            cur = cur.parent
        return cur

    def _check_readable_prefix(
        self,
        leaf_node: TreeNode,
        effective_prefix_len: int,
        pools: list[PoolKey],
    ) -> int:
        """Verify all KV_FULL and in-window KV_SWA pages required by recompute_start are intact.

        Returns the longest readable effective_prefix_len <= the requested value (or 0).
        """
        page_size = self.state_pool.page_size
        eff_len = effective_prefix_len

        while eff_len > 0:
            recompute_start = eff_len
            node_at_eff = self._find_node_at_pos(leaf_node, eff_len)
            linear_by_pool = self._collect_linear_pages(node_at_eff, eff_len, pools)
            last_logical_page = (eff_len - 1) // page_size

            bad_page = -1
            for pool_key in pools:
                window = self.state_pool.get_pool_sliding_window(pool_key)
                if window is None:
                    min_req_page = 0
                else:
                    min_readable_pos = max(0, recompute_start - window + 1)
                    min_req_page = min_readable_pos // page_size
                linear = linear_by_pool[pool_key]
                for lp in range(min_req_page, last_logical_page + 1):
                    if linear[lp] == EVICTED_PAGE_ID:
                        bad_page = max(bad_page, lp)

            if bad_page < 0:
                return eff_len
            # Roll back strictly before the missing page and re-verify.
            eff_len = min(eff_len - 1, bad_page * page_size)

        return 0

    def split_node(self, node: TreeNode, split_offset: int) -> TreeNode:
        """Zero-copy logical split of node at 0 < split_offset < len(node.token_ids).

        Returns the upper (parent) node covering [node.start_pos, split_pos).
        Only the single physical page straddling split_pos (when split_pos % P != 0)
        gets its refcount incremented; no GPU memory is copied or moved.
        """
        if node.is_root:
            raise ValueError("Cannot split root node")
        if not (0 < split_offset < len(node.token_ids)):
            raise ValueError(
                f"split_offset={split_offset} out of range (0, {len(node.token_ids)})"
            )
        parent = node.parent
        assert parent is not None

        page_size = self.state_pool.page_size
        orig_start = node.start_pos
        split_pos = orig_start + split_offset

        upper_first_page = orig_start // page_size
        upper_last_page = (split_pos - 1) // page_size
        lower_first_page = split_pos // page_size
        lower_last_page = (node.end_pos - 1) // page_size

        upper_pool_pages: dict[PoolKey, list[int]] = {}
        lower_pool_pages: dict[PoolKey, list[int]] = {}

        for pool_key, pages in node.pool_page_ids.items():
            u_end_idx = (upper_last_page - node.first_logical_page) + 1
            l_start_idx = lower_first_page - node.first_logical_page
            l_end_idx = (lower_last_page - node.first_logical_page) + 1

            u_slice = pages[:u_end_idx]
            l_slice = pages[l_start_idx:l_end_idx]
            upper_pool_pages[pool_key] = u_slice
            lower_pool_pages[pool_key] = l_slice

            # If split_pos lies inside a page, both upper and lower reference that page.
            if upper_last_page == lower_first_page:
                shared_pid = pages[l_start_idx]
                if shared_pid != EVICTED_PAGE_ID:
                    self.state_pool.inc_ref(pool_key, shared_pid)

        upper_tokens = node.token_ids[:split_offset]
        lower_tokens = node.token_ids[split_offset:]

        upper = TreeNode(
            node_id=self._next_node_id,
            root_key=node.root_key,
            parent=parent,
            start_pos=orig_start,
            token_ids=upper_tokens,
            first_logical_page=upper_first_page,
            pool_page_ids=upper_pool_pages,
            children={lower_tokens[0]: node},
            lock_ref=node.lock_ref,
            last_access_ts=node.last_access_ts,
        )
        self._next_node_id += 1

        # Rewire parent -> upper -> node (lower)
        parent.children[upper_tokens[0]] = upper
        node.parent = upper
        node.start_pos = split_pos
        node.token_ids = lower_tokens
        node.first_logical_page = lower_first_page
        node.pool_page_ids = lower_pool_pages
        return upper

    def match_prefix(
        self,
        token_ids: list[int],
        loop_budget: int,
        policy_version: int | None = None,
    ) -> PrefixMatchResult:
        """Match the longest valid prefix under (policy_version, kv_mode, loop_budget)."""
        if not token_ids:
            raise ValueError("token_ids must be non-empty")
        pv = self.current_policy_version if policy_version is None else policy_version
        root_key: RootKey = (pv, self.kv_mode, loop_budget)
        root = self._get_or_create_root(root_key)

        # M1-2 v1: last_loop prefix reuse and 1-token rollback are disabled to prevent
        # cross-chunk historical KV mismatch; kept as a dedicated follow-up milestone.
        if self.kv_mode != "per_loop":
            return PrefixMatchResult(
                root_key=root_key,
                matched_node=root,
                matched_len=0,
                effective_prefix_len=0,
                recompute_tokens=list(token_ids),
                recompute_start_pos=0,
                matched_prefix_tokens=(),
            )

        cur = root
        matched_len = 0
        total_len = len(token_ids)

        while matched_len < total_len:
            child = cur.children.get(token_ids[matched_len])
            if child is None:
                break
            seg = child.token_ids
            limit = min(len(seg), total_len - matched_len)
            same = 0
            while same < limit and seg[same] == token_ids[matched_len + same]:
                same += 1
            matched_len += same
            cur = child
            if same < len(seg):
                break

        # On 100% hit in per_loop mode, roll back 1 token so Prefill produces exact logits.
        raw_eff_len = matched_len - 1 if matched_len == total_len else matched_len

        pools = self.state_pool.pools_for_loop_budget(loop_budget)
        eff_len = self._check_readable_prefix(cur, raw_eff_len, pools)
        eff_node = self._find_node_at_pos(cur, eff_len) if eff_len > 0 else root

        now = time.monotonic()
        touch: TreeNode | None = eff_node
        while touch is not None and not touch.is_root:
            touch.last_access_ts = now
            touch = touch.parent

        return PrefixMatchResult(
            root_key=root_key,
            matched_node=eff_node,
            matched_len=matched_len,
            effective_prefix_len=eff_len,
            recompute_tokens=list(token_ids[eff_len:]),
            recompute_start_pos=eff_len,
            matched_prefix_tokens=tuple(token_ids[:eff_len]),
        )

    def _resolve_live_prefix_node(
        self, root_key: RootKey, prefix_tokens: tuple[int, ...]
    ) -> TreeNode:
        """Walk from root along prefix_tokens to find the live node covering len(prefix_tokens).

        Raises RuntimeError if any segment of the matched prefix was evicted since match_prefix().
        """
        root = self._get_or_create_root(root_key)
        target_len = len(prefix_tokens)
        cur = root
        pos = 0
        while pos < target_len:
            child = cur.children.get(prefix_tokens[pos])
            if child is None:
                raise RuntimeError(
                    f"Matched prefix under {root_key} is stale (evicted at pos={pos}/{target_len}); "
                    f"re-run match_prefix() or use match_and_create_branch()"
                )
            seg = child.token_ids
            need = min(len(seg), target_len - pos)
            if seg[:need] != list(prefix_tokens[pos : pos + need]):
                raise RuntimeError(
                    f"Matched prefix token mismatch at pos={pos} under {root_key}"
                )
            pos += need
            cur = child
        return cur

    def match_and_create_branch(
        self,
        seq_id: int,
        rollout_id: str,
        token_ids: list[int],
        loop_budget: int,
        policy_version: int | None = None,
        copy_mode: CopyMode = "cow",
    ) -> tuple[PrefixMatchResult, ActiveSeqState]:
        """Atomically match prefix and bind an active branch with no stale-match window."""
        if self.state_pool.has_active_seq(seq_id):
            raise ValueError(f"seq_id={seq_id} is already registered")
        match = self.match_prefix(
            token_ids=token_ids,
            loop_budget=loop_budget,
            policy_version=policy_version,
        )
        state = self.create_branch_from_match(
            seq_id=seq_id,
            rollout_id=rollout_id,
            match=match,
            copy_mode=copy_mode,
        )
        return match, state

    def create_branch_from_match(
        self,
        seq_id: int,
        rollout_id: str,
        match: PrefixMatchResult,
        copy_mode: CopyMode = "cow",
    ) -> ActiveSeqState:
        """Transactionally bind an active branch to a PrefixMatchResult.

        Validates duplicate seq_id upfront, re-resolves the live prefix node from root
        (immune to intervening split_node calls), and pins the source path BEFORE any
        allocation that could trigger eviction (rolling back the pin on failure).
        """
        if self.state_pool.has_active_seq(seq_id):
            raise ValueError(f"seq_id={seq_id} is already registered")

        pv, _, loop_budget = match.root_key
        pools = self.state_pool.pools_for_loop_budget(loop_budget)
        eff_len = match.effective_prefix_len

        if eff_len == 0:
            state = ActiveSeqState(
                seq_id=seq_id,
                rollout_id=rollout_id,
                loop_budget=loop_budget,
                policy_version=pv,
                committed_len=0,
                reserved_len=0,
                pool_pages={k: [] for k in pools},
                tail_cow={k: False for k in pools},
                tail_valid_len=0,
            )
            self.state_pool.register_active_seq(state)
            self._active_pins[seq_id] = self._get_or_create_root(match.root_key)
            return state

        # Re-resolve live node from root so intervening splits never produce stale offsets.
        if len(match.matched_prefix_tokens) == eff_len:
            prefix_node = self._resolve_live_prefix_node(
                match.root_key, match.matched_prefix_tokens
            )
        else:
            prefix_node = match.matched_node

        # Verify readability is still intact on the live path before pinning/allocating.
        if self._check_readable_prefix(prefix_node, eff_len, pools) != eff_len:
            raise RuntimeError(
                f"Matched prefix under {match.root_key} lost readable pages before bind"
            )

        page_size = self.state_pool.page_size
        tail_valid_len = eff_len % page_size
        num_full_pages = eff_len // page_size
        linear_by_pool = self._collect_linear_pages(prefix_node, eff_len, pools)

        branch_pages: dict[PoolKey, list[int]] = {}
        branch_cow: dict[PoolKey, bool] = {}

        # Pin the UNSPLIT source node BEFORE any tx.alloc() so neither the matched prefix
        # nor its unsplit suffix can be mutated or evicted if allocation fails with OOM.
        self._inc_path_lock(prefix_node, delta=1)
        tx = PoolTransaction(self.state_pool)
        try:
            for pool_key in pools:
                src_pages = linear_by_pool[pool_key]
                pages_out: list[int] = []
                for pid in src_pages[:num_full_pages]:
                    if pid != EVICTED_PAGE_ID:
                        tx.inc_ref(pool_key, pid)
                    pages_out.append(pid)

                if tail_valid_len > 0:
                    src_tail = src_pages[num_full_pages]
                    if src_tail == EVICTED_PAGE_ID:
                        raise RuntimeError(
                            f"Tail page unexpectedly evicted in pool {pool_key}"
                        )
                    if copy_mode == "cow":
                        tx.inc_ref(pool_key, src_tail)
                        pages_out.append(src_tail)
                        branch_cow[pool_key] = True
                    else:
                        dst_tail = tx.alloc(pool_key, pv, evict_fn=self.evict)
                        tx.queue_copy(pool_key, src_tail, dst_tail, tail_valid_len)
                        pages_out.append(dst_tail)
                        branch_cow[pool_key] = False
                else:
                    branch_cow[pool_key] = False

                branch_pages[pool_key] = pages_out

            tx.commit()
        except Exception:
            tx.rollback()
            self._dec_path_lock(prefix_node, delta=1)
            raise

        # Only split the tree node AFTER all allocations have committed cleanly.
        pinned_node = prefix_node
        if eff_len < prefix_node.end_pos:
            split_offset = eff_len - prefix_node.start_pos
            upper = self.split_node(prefix_node, split_offset)
            # split_node inherited our temporary +1 pin onto both upper and lower; release
            # the lower suffix's pin so only upper (and its ancestors) remain pinned by seq_id.
            prefix_node.lock_ref -= 1
            pinned_node = upper
        assert pinned_node.end_pos == eff_len

        state = ActiveSeqState(
            seq_id=seq_id,
            rollout_id=rollout_id,
            loop_budget=loop_budget,
            policy_version=pv,
            committed_len=eff_len,
            reserved_len=eff_len,
            pool_pages=branch_pages,
            tail_cow=branch_cow,
            tail_valid_len=tail_valid_len,
        )
        self.state_pool.register_active_seq(state)
        self._active_pins[seq_id] = pinned_node
        return state

    def prepare_step(
        self,
        seq_id: int,
        new_total_len: int,
        earliest_query_pos: int | None = None,
    ) -> None:
        """Prepare the next forward step for seq_id with automatic tree eviction on pressure."""
        self.state_pool.prepare_step(
            seq_id=seq_id,
            new_total_len=new_total_len,
            earliest_query_pos=earliest_query_pos,
            evict_fn=self.evict,
        )

    def fork_branch(
        self,
        parent_seq_id: int,
        child_seq_ids: list[int],
        child_rollout_ids: list[str],
        copy_mode: CopyMode = "eager",
    ) -> list[ActiveSeqState]:
        """Transactionally fork a committed branch into G child branches (Section 6.3.1).

        Only forks at parent.committed_len (rejects uncommitted reservations). If any
        pool hits OutOfPagesError mid-fork, all allocations and refcounts roll back cleanly
        and the parent branch remains untouched.
        """
        if not child_seq_ids or len(child_seq_ids) != len(child_rollout_ids):
            raise ValueError(
                "child_seq_ids and child_rollout_ids must be non-empty and equal length"
            )
        if len(set(child_seq_ids)) != len(child_seq_ids):
            raise ValueError("Duplicate seq_id in child_seq_ids")
        for cid in child_seq_ids:
            if self.state_pool.has_active_seq(cid):
                raise ValueError(f"Child seq_id={cid} is already active")

        parent = self.state_pool.get_active_seq(parent_seq_id)
        if parent.committed_len != parent.reserved_len:
            raise RuntimeError(
                f"Cannot fork parent seq_id={parent_seq_id} with uncommitted reservation "
                f"(committed={parent.committed_len}, reserved={parent.reserved_len})"
            )
        if parent.committed_len <= 0:
            raise ValueError("Cannot fork a branch with committed_len == 0")

        page_size = self.state_pool.page_size
        committed_len = parent.committed_len
        tail_valid_len = committed_len % page_size
        num_full_pages = committed_len // page_size
        pinned_node = self._active_pins[parent_seq_id]

        staged_children: list[ActiveSeqState] = []
        tx = PoolTransaction(self.state_pool)
        try:
            for cid, rid in zip(child_seq_ids, child_rollout_ids, strict=True):
                child_pages: dict[PoolKey, list[int]] = {}
                child_cow: dict[PoolKey, bool] = {}

                for pool_key, p_pages in parent.pool_pages.items():
                    pages_out: list[int] = []
                    for pid in p_pages[:num_full_pages]:
                        if pid != EVICTED_PAGE_ID:
                            tx.inc_ref(pool_key, pid)
                        pages_out.append(pid)

                    if tail_valid_len > 0:
                        src_tail = p_pages[num_full_pages]
                        if src_tail == EVICTED_PAGE_ID:
                            raise RuntimeError(
                                f"Parent tail page evicted in pool {pool_key}"
                            )
                        if copy_mode == "cow":
                            tx.inc_ref(pool_key, src_tail)
                            pages_out.append(src_tail)
                            child_cow[pool_key] = True
                        else:
                            dst_tail = tx.alloc(
                                pool_key, parent.policy_version, evict_fn=self.evict
                            )
                            tx.queue_copy(pool_key, src_tail, dst_tail, tail_valid_len)
                            pages_out.append(dst_tail)
                            child_cow[pool_key] = False
                    else:
                        child_cow[pool_key] = False

                    child_pages[pool_key] = pages_out

                staged_children.append(
                    ActiveSeqState(
                        seq_id=cid,
                        rollout_id=rid,
                        loop_budget=parent.loop_budget,
                        policy_version=parent.policy_version,
                        committed_len=committed_len,
                        reserved_len=committed_len,
                        pool_pages=child_pages,
                        tail_cow=child_cow,
                        tail_valid_len=tail_valid_len,
                    )
                )

            tx.commit()
        except Exception:
            tx.rollback()
            raise

        self._inc_path_lock(pinned_node, delta=len(staged_children))
        for child_state in staged_children:
            self.state_pool.register_active_seq(child_state)
            self._active_pins[child_state.seq_id] = pinned_node
        return staged_children

    def commit_and_release_branch(
        self,
        seq_id: int,
        full_token_ids: list[int],
        keep_lease: bool = False,
        rollout_start_ts: float = 0.0,
        lease_ttl_sec: float = 300.0,
    ) -> TreeNode:
        """Commit committed_len tokens into the prefix tree and release active branch locks."""
        state = self.state_pool.get_active_seq(seq_id)
        if state.committed_len != state.reserved_len:
            raise RuntimeError(
                f"Cannot commit seq_id={seq_id} with uncommitted reservation "
                f"(committed={state.committed_len}, reserved={state.reserved_len})"
            )
        if len(full_token_ids) != state.committed_len:
            raise ValueError(
                f"len(full_token_ids)={len(full_token_ids)} must equal "
                f"committed_len={state.committed_len}"
            )

        root_key: RootKey = (state.policy_version, self.kv_mode, state.loop_budget)
        root = self._get_or_create_root(root_key)
        now = time.monotonic()

        cur = root
        matched = 0
        total_len = len(full_token_ids)
        matched_chain: list[TreeNode] = []
        while matched < total_len:
            child = cur.children.get(full_token_ids[matched])
            if child is None:
                break
            seg = child.token_ids
            limit = min(len(seg), total_len - matched)
            same = 0
            while same < limit and seg[same] == full_token_ids[matched + same]:
                same += 1
            if same < len(seg):
                cur = self.split_node(child, same)
                matched += same
                matched_chain.append(cur)
                break
            matched += same
            cur = child
            matched_chain.append(cur)

        # Backfill any previously evicted (-1) SWA pages along the matched path using
        # valid recomputed physical pages from this branch (same root_key guarantees
        # identical policy_version, kv_mode, and loop_budget).
        for node in matched_chain:
            for pool_key, node_pages in node.pool_page_ids.items():
                seq_pages = state.pool_pages.get(pool_key)
                if not seq_pages:
                    continue
                for offset_idx, existing_pid in enumerate(node_pages):
                    if existing_pid != EVICTED_PAGE_ID:
                        continue
                    logical_p = node.first_logical_page + offset_idx
                    if logical_p >= len(seq_pages):
                        continue
                    candidate_pid = seq_pages[logical_p]
                    if candidate_pid != EVICTED_PAGE_ID:
                        self.state_pool.inc_ref(pool_key, candidate_pid)
                        node_pages[offset_idx] = candidate_pid

        leaf = cur
        if matched < total_len:
            page_size = self.state_pool.page_size
            first_lp = matched // page_size
            num_pages = (total_len + page_size - 1) // page_size

            node_pool_pages: dict[PoolKey, list[int]] = {}
            for pool_key, seq_pages in state.pool_pages.items():
                sliced = list(seq_pages[first_lp:num_pages])
                for pid in sliced:
                    if pid != EVICTED_PAGE_ID:
                        self.state_pool.inc_ref(pool_key, pid)
                node_pool_pages[pool_key] = sliced

            new_tokens = list(full_token_ids[matched:])
            leaf = TreeNode(
                node_id=self._next_node_id,
                root_key=root_key,
                parent=cur,
                start_pos=matched,
                token_ids=new_tokens,
                first_logical_page=first_lp,
                pool_page_ids=node_pool_pages,
                last_access_ts=now,
            )
            self._next_node_id += 1
            cur.children[new_tokens[0]] = leaf

        # Refresh timestamps along the committed path.
        touch: TreeNode | None = leaf
        while touch is not None and not touch.is_root:
            touch.last_access_ts = now
            touch = touch.parent

        if keep_lease and not leaf.is_root:
            leaf.leases[state.rollout_id] = (rollout_start_ts, now + lease_ttl_sec)

        # Release active sequence ownership and ancestor lock_ref.
        self.state_pool.unregister_active_seq(seq_id)
        old_pin = self._active_pins.pop(seq_id)
        self._dec_path_lock(old_pin, delta=1)
        for pool_key, seq_pages in state.pool_pages.items():
            for pid in seq_pages:
                if pid != EVICTED_PAGE_ID:
                    self.state_pool.dec_ref(pool_key, pid)

        return leaf

    def release_branch_without_commit(self, seq_id: int) -> None:
        """Immediately free an aborted or preempted active branch without tree insertion."""
        state = self.state_pool.unregister_active_seq(seq_id)
        old_pin = self._active_pins.pop(seq_id)
        self._dec_path_lock(old_pin, delta=1)
        for pool_key, seq_pages in state.pool_pages.items():
            for pid in seq_pages:
                if pid != EVICTED_PAGE_ID:
                    self.state_pool.dec_ref(pool_key, pid)

    def release_lease(self, rollout_id: str) -> None:
        """Remove an external tool-wait lease once the multi-turn rollout resumes or ends."""
        for root in self._roots.values():
            stack = list(root.children.values())
            while stack:
                node = stack.pop()
                node.leases.pop(rollout_id, None)
                stack.extend(node.children.values())

    def bump_policy_version(
        self, new_version: int, evict_stale_immediately: bool = False
    ) -> int:
        """Advance active policy version; optionally evict all unlocked stale leaves now."""
        if new_version < self.current_policy_version:
            raise ValueError(
                f"new_version={new_version} < current={self.current_policy_version}"
            )
        self.current_policy_version = new_version
        if not evict_stale_immediately:
            return 0
        reclaimed = 0
        while True:
            stale_leaves = [
                n
                for n in self._collect_evictable_leaves(pool_key=None)
                if n.policy_version < self.current_policy_version
            ]
            if not stale_leaves:
                break
            for leaf in stale_leaves:
                reclaimed += self._evict_leaf(leaf, target_pool=None)
        return reclaimed

    def _prune_expired_leases(self, node: TreeNode, now: float) -> None:
        expired = [rid for rid, (_, exp) in node.leases.items() if exp <= now]
        for rid in expired:
            node.leases.pop(rid, None)

    def _collect_evictable_leaves(self, pool_key: PoolKey | None) -> list[TreeNode]:
        now = time.monotonic()
        leaves: list[TreeNode] = []
        for root in self._roots.values():
            stack = list(root.children.values())
            while stack:
                node = stack.pop()
                self._prune_expired_leases(node, now)
                if node.children:
                    stack.extend(node.children.values())
                    continue
                if node.lock_ref > 0:
                    continue
                if pool_key is not None:
                    node_pages = node.pool_page_ids.get(pool_key, [])
                    if not any(pid != EVICTED_PAGE_ID for pid in node_pages):
                        continue
                leaves.append(node)
        return leaves

    def _evict_leaf(self, leaf: TreeNode, target_pool: PoolKey | None) -> int:
        assert not leaf.children and leaf.lock_ref == 0 and leaf.parent is not None
        parent = leaf.parent
        parent.children.pop(leaf.token_ids[0], None)

        freed_in_target = 0
        for pk, pages in leaf.pool_page_ids.items():
            for pid in pages:
                if pid == EVICTED_PAGE_ID:
                    continue
                new_rc = self.state_pool.dec_ref(pk, pid)
                if new_rc == 0 and (target_pool is None or pk == target_pool):
                    freed_in_target += 1
        leaf.pool_page_ids.clear()
        leaf.leases.clear()
        return freed_in_target

    def _leaf_eviction_key(self, leaf: TreeNode) -> tuple[int, float]:
        """Three-tier RL-aware eviction priority (smaller key is evicted first):
        Tier 0: Stale policy_version leaves without active lease (oldest LRU first).
        Tier 1: Current-version leaves without active lease (oldest LRU first).
        Tier 2: Leased leaves under hard OOM (largest/youngest rollout_start_ts first).
        """
        if not leaf.leases:
            tier = 0 if leaf.policy_version < self.current_policy_version else 1
            return (tier, leaf.last_access_ts)
        # Protect oldest multi-turn rollout (smallest rollout_start_ts) on this leaf:
        # evict leaves whose oldest protected rollout is youngest (largest start_ts).
        oldest_start_ts = min(start_ts for start_ts, _ in leaf.leases.values())
        return (2, -oldest_start_ts)

    def evict(self, pool_key: PoolKey, target_free_pages: int) -> int:
        """Evict unlocked leaves in 3-tier RL priority until target_free_pages are freed."""
        freed_total = 0
        while freed_total < target_free_pages:
            candidates = self._collect_evictable_leaves(pool_key)
            if not candidates:
                break
            victim = min(candidates, key=self._leaf_eviction_key)
            freed_total += self._evict_leaf(victim, target_pool=pool_key)
        return freed_total

    def clear_all_unlocked(self) -> int:
        """Evict every unlocked node across all roots (useful for reset/leak checks)."""
        freed = 0
        while True:
            leaves = self._collect_evictable_leaves(pool_key=None)
            if not leaves:
                break
            for leaf in leaves:
                freed += self._evict_leaf(leaf, target_pool=None)
        return freed
