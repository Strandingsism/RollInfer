"""Three-stage segmented CUDA Graph executor for Decode with early-exit bucket shrinking."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from rollinfer.kernels.dory_ops import OpsBackend
from rollinfer.kernels.loop_ops import compact_rows, scatter_rows
from rollinfer.models.base import LoopModel
from rollinfer.models.dory import DoryForCausalLM, DoryLoopCarry
from rollinfer.runner.forward_batch import (
    BatchMode,
    ForwardBatch,
    KVStateAccessor,
    LayerKVView,
    PassContext,
)

if TYPE_CHECKING:
    from rollinfer.engine.state_pool import PoolKey, StatePool

EVICTED_PAGE_ID: int = -1


@dataclass(frozen=True)
class CUDAGraphConfig:
    """Configuration for Decode three-stage segmented CUDA Graphs."""

    enabled: bool = False
    batch_buckets: tuple[int, ...] = (1, 2, 4, 8, 16)
    max_pages_per_seq: int = 64
    warmup_iters: int = 2

    def validate(self) -> None:
        if not self.enabled:
            return
        if not self.batch_buckets:
            raise ValueError("batch_buckets must be non-empty when CUDA Graph is enabled")
        if any(b < 1 for b in self.batch_buckets):
            raise ValueError(f"All batch_buckets must be >= 1, got {self.batch_buckets}")
        if self.max_pages_per_seq < 1:
            raise ValueError(f"max_pages_per_seq must be >= 1, got {self.max_pages_per_seq}")

    @property
    def max_bucket(self) -> int:
        return max(self.batch_buckets) if self.batch_buckets else 0


class _BucketBuffers:
    """Fixed-address GPU input/output tensors for one captured batch bucket B_cap."""

    def __init__(
        self,
        batch_cap: int,
        hidden_size: int,
        max_pages_per_seq: int,
        state_pool: StatePool,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        self.batch_cap = batch_cap
        self.max_pages_per_seq = max_pages_per_seq
        self.input_ids = torch.zeros((batch_cap,), dtype=torch.int64, device=device)
        self.positions = torch.zeros((batch_cap,), dtype=torch.int64, device=device)
        self.query_start_loc = torch.arange(
            batch_cap + 1, dtype=torch.int32, device=device
        )
        self.token_to_seq = torch.arange(batch_cap, dtype=torch.int32, device=device)

        self.core_state_in = torch.zeros(
            (batch_cap, hidden_size), dtype=dtype, device=device
        )
        self.core_input_h_in = torch.zeros(
            (batch_cap, hidden_size), dtype=dtype, device=device
        )
        self.coda_hidden_in = torch.zeros(
            (batch_cap, hidden_size), dtype=dtype, device=device
        )

        # Static per-PoolKey KV addressing tensors updated on host before graph.replay().
        self.page_tables: dict[PoolKey, torch.Tensor] = {}
        self.slot_mappings: dict[PoolKey, torch.Tensor] = {}
        self.seq_lens: dict[PoolKey, torch.Tensor] = {}
        page_size = state_pool.page_size

        for pk in state_pool.pool_keys:
            scratch_base = state_pool.scratch_base_page(pk)
            pt = torch.full(
                (batch_cap, max_pages_per_seq),
                EVICTED_PAGE_ID,
                dtype=torch.int32,
                device=device,
            )
            slots = torch.empty((batch_cap,), dtype=torch.int32, device=device)
            lens = torch.ones((batch_cap,), dtype=torch.int32, device=device)
            # Initialize every row to its unique per-row scratch slot for safe warmup/capture.
            for r in range(batch_cap):
                sp = scratch_base + (r // page_size)
                so = r % page_size
                pt[r, 0] = sp
                slots[r] = sp * page_size + so
            self.page_tables[pk] = pt
            self.slot_mappings[pk] = slots
            self.seq_lens[pk] = lens


class StaticGraphKVAccessor(KVStateAccessor):
    """Zero-allocation, zero-host-sync KVStateAccessor used inside CUDA Graph capture/replay."""

    skip_host_attention_validation: bool = True

    def __init__(self, state_pool: StatePool, buffers: _BucketBuffers) -> None:
        self._state_pool = state_pool
        self._buffers = buffers

    @property
    def page_size(self) -> int:
        return self._state_pool.page_size

    def get_layer_kv_view(
        self,
        physical_layer: int,
        pass_idx: int,
        seq_ids: tuple[int, ...],
        token_positions: torch.Tensor,
        token_to_seq: torch.Tensor,
    ) -> LayerKVView:
        _ = (seq_ids, token_positions, token_to_seq)
        pk = self._state_pool.pool_key_for_layer_pass(physical_layer, pass_idx)
        k_buf, v_buf = self._state_pool.get_layer_buffers(physical_layer, pass_idx)
        return LayerKVView(
            k_cache=k_buf,
            v_cache=v_buf,
            page_size=self._state_pool.page_size,
            page_table=self._buffers.page_tables[pk],
            slot_mapping=self._buffers.slot_mappings[pk],
            seq_lens=self._buffers.seq_lens[pk],
        )

    def write_kv(
        self,
        kv_view: LayerKVView,
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> None:
        num_kv_heads = kv_view.k_cache.shape[2]
        head_dim = kv_view.k_cache.shape[3]
        slots = kv_view.slot_mapping.long()
        k_flat = kv_view.k_cache.view(-1, num_kv_heads, head_dim)
        v_flat = kv_view.v_cache.view(-1, num_kv_heads, head_dim)
        k_flat.index_copy_(0, slots, k.to(k_flat.dtype))
        v_flat.index_copy_(0, slots, v.to(v_flat.dtype))


class SegmentedDecodeCUDAGraph:
    """Captures and replays Prelude, per-pass Core, and Coda graphs across batch buckets.

    Supports:
    - Heterogeneous loop_budget early exit with automatic bucket down-shifting between passes.
    - Isolated per-row scratch slots for padded rows (zero index_copy_ race, zero KV pollution).
    - Zero-recapture compatibility with in-place weight updates preserving parameter data_ptr().
    """

    def __init__(
        self,
        model: LoopModel,
        config: CUDAGraphConfig,
        device: torch.device,
        dtype: torch.dtype,
        ops_backend: OpsBackend = "triton",
    ) -> None:
        config.validate()
        self.model = model
        self.config = config
        self.device = device
        self.dtype = dtype
        self.ops_backend = ops_backend
        self.state_plan = model.get_state_plan()
        self.sorted_buckets = tuple(sorted(set(config.batch_buckets)))

        self._bound_state_pool: StatePool | None = None
        self._captured = False
        self._capture_count = 0
        self._graph_pool = None

        self._buckets: dict[int, _BucketBuffers] = {}
        self._prelude_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self._prelude_out_state: dict[int, torch.Tensor] = {}
        self._prelude_out_input_h: dict[int, torch.Tensor] = {}

        self._core_graphs: dict[tuple[int, int], torch.cuda.CUDAGraph] = {}
        self._core_out_state: dict[tuple[int, int], torch.Tensor] = {}

        self._coda_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self._coda_out_logits: dict[int, torch.Tensor] = {}

        self._prelude_pools: tuple[PoolKey, ...] = ()
        self._coda_pools: tuple[PoolKey, ...] = ()
        self._core_pools_by_pass: dict[int, tuple[PoolKey, ...]] = {}
        self._core_kv_per_loop: bool = True

    @property
    def is_captured(self) -> bool:
        return self._captured

    @property
    def capture_count(self) -> int:
        """Total number of captured CUDA Graph segments (remains constant after capture)."""
        return self._capture_count

    def _effective_core_pass(self, pass_idx: int) -> int:
        return pass_idx if self._core_kv_per_loop else 0

    def _select_bucket(self, batch_size: int) -> int | None:
        for b_cap in self.sorted_buckets:
            if batch_size <= b_cap:
                return b_cap
        return None

    def capture(self, state_pool: StatePool) -> None:
        """Warm up and capture all Prelude, per-pass Core, and Coda graphs for state_pool."""
        if not self.config.enabled:
            return
        if self.device.type != "cuda":
            raise RuntimeError("CUDA Graph capture requires a CUDA device")
        if not isinstance(self.model, DoryForCausalLM):
            raise NotImplementedError(
                "SegmentedDecodeCUDAGraph currently supports DoryForCausalLM"
            )
        if state_pool.num_scratch_pages * state_pool.page_size < self.config.max_bucket:
            raise ValueError(
                f"StatePool scratch capacity ({state_pool.num_scratch_pages * state_pool.page_size} slots) "
                f"is smaller than max CUDA Graph bucket ({self.config.max_bucket}); initialize "
                f"StatePool with max_graph_batch_size >= {self.config.max_bucket}"
            )
        if self.model.attention_backend != "triton":
            raise ValueError(
                "CUDA Graph capture requires attention_backend='triton' (host-sync-free)"
            )

        self._bound_state_pool = state_pool
        self._prelude_pools = tuple(
            pk for pk in state_pool.pool_keys if pk[1] == "prelude"
        )
        self._coda_pools = tuple(pk for pk in state_pool.pool_keys if pk[1] == "coda")

        self._core_kv_per_loop = True
        for spec in self.state_plan.layer_specs:
            if spec.stage == "core":
                self._core_kv_per_loop = spec.kv_mode == "per_loop"
                break

        core_passes = (
            range(self.state_plan.max_loops) if self._core_kv_per_loop else range(1)
        )
        self._core_pools_by_pass = {
            ep: tuple(
                pk for pk in state_pool.pool_keys if pk[1] == "core" and pk[2] == ep
            )
            for ep in core_passes
        }

        self._graph_pool = torch.cuda.graph_pool_handle()
        capture_stream = torch.cuda.Stream(device=self.device)
        torch.cuda.synchronize(self.device)

        with torch.inference_mode(), torch.cuda.stream(capture_stream):
            for b_cap in self.sorted_buckets:
                buf = _BucketBuffers(
                    batch_cap=b_cap,
                    hidden_size=self.state_plan.hidden_size,
                    max_pages_per_seq=self.config.max_pages_per_seq,
                    state_pool=state_pool,
                    device=self.device,
                    dtype=self.dtype,
                )
                self._buckets[b_cap] = buf
                static_kv = StaticGraphKVAccessor(state_pool, buf)

                dummy_batch = ForwardBatch(
                    mode=BatchMode.DECODE,
                    seq_ids=tuple(range(b_cap)),
                    input_ids=buf.input_ids,
                    positions=buf.positions,
                    query_start_loc=buf.query_start_loc,
                    token_to_seq=buf.token_to_seq,
                    loop_budgets=torch.ones((b_cap,), dtype=torch.int32, device=self.device),
                    token_loop_budgets=torch.ones(
                        (b_cap,), dtype=torch.int32, device=self.device
                    ),
                    max_loops_in_batch=1,
                    logits_indices=buf.token_to_seq,
                    deterministic=True,
                )

                # 1. Warmup & capture PreludeGraph[b_cap].
                for _ in range(self.config.warmup_iters):
                    _ = self.model.forward_prelude(
                        buf.input_ids, buf.positions, dummy_batch, static_kv
                    )
                g_pre = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g_pre, pool=self._graph_pool):
                    pre_carry = self.model.forward_prelude(
                        buf.input_ids, buf.positions, dummy_batch, static_kv
                    )
                assert isinstance(pre_carry, DoryLoopCarry)
                self._prelude_graphs[b_cap] = g_pre
                self._prelude_out_state[b_cap] = pre_carry.state
                self._prelude_out_input_h[b_cap] = pre_carry.input_h
                self._capture_count += 1

                # 2. Warmup & capture CorePassGraph[(eff_pass, b_cap)].
                for eff_pass in core_passes:
                    pass_ctx = PassContext(
                        pass_idx=eff_pass,
                        mode=BatchMode.DECODE,
                        seq_ids=tuple(range(b_cap)),
                        positions=buf.positions,
                        query_start_loc=buf.query_start_loc,
                        token_to_seq=buf.token_to_seq,
                        deterministic=True,
                    )
                    in_carry = DoryLoopCarry(
                        state=buf.core_state_in,
                        input_h=buf.core_input_h_in,
                        ops_backend=self.ops_backend,
                    )
                    for _ in range(self.config.warmup_iters):
                        _ = self.model.forward_core_pass(
                            eff_pass, in_carry, pass_ctx, static_kv
                        )
                    g_core = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g_core, pool=self._graph_pool):
                        core_carry = self.model.forward_core_pass(
                            eff_pass, in_carry, pass_ctx, static_kv
                        )
                    assert isinstance(core_carry, DoryLoopCarry)
                    self._core_graphs[(eff_pass, b_cap)] = g_core
                    self._core_out_state[(eff_pass, b_cap)] = core_carry.state
                    self._capture_count += 1

                # 3. Warmup & capture CodaGraph[b_cap] (includes compute_logits).
                for _ in range(self.config.warmup_iters):
                    h_c = self.model.forward_coda(
                        buf.coda_hidden_in, buf.positions, dummy_batch, static_kv
                    )
                    _ = self.model.compute_logits(h_c)
                g_coda = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g_coda, pool=self._graph_pool):
                    h_coda = self.model.forward_coda(
                        buf.coda_hidden_in, buf.positions, dummy_batch, static_kv
                    )
                    logits_coda = self.model.compute_logits(h_coda)
                self._coda_graphs[b_cap] = g_coda
                self._coda_out_logits[b_cap] = logits_coda
                self._capture_count += 1

        torch.cuda.current_stream(self.device).wait_stream(capture_stream)
        torch.cuda.synchronize(self.device)
        self._captured = True

    def can_execute(self, batch: ForwardBatch, kv_cache: KVStateAccessor) -> bool:
        if (
            not self._captured
            or self._bound_state_pool is None
            or batch.mode != BatchMode.DECODE
        ):
            return False
        if kv_cache is not self._bound_state_pool:
            return False
        batch_size = len(batch.seq_ids)
        if batch_size == 0 or batch.input_ids.shape[0] != batch_size:
            return False
        if self._select_bucket(batch_size) is None:
            return False
        max_len_allowed = self.config.max_pages_per_seq * kv_cache.page_size
        for sid in batch.seq_ids:
            if kv_cache.get_active_seq(sid).reserved_len > max_len_allowed:
                return False
        return True

    def _populate_pool_views(
        self,
        buf: _BucketBuffers,
        state_pool: StatePool,
        pool_keys: tuple[PoolKey, ...],
        seq_ids: list[int],
        positions_list: list[int],
    ) -> None:
        """Validate readable pages on host and copy real + unique-scratch rows into static buffers."""
        b_active = len(seq_ids)
        b_cap = buf.batch_cap
        page_size = state_pool.page_size
        max_pages = buf.max_pages_per_seq

        for pk in pool_keys:
            window = state_pool.get_pool_sliding_window(pk)
            scratch_base = state_pool.scratch_base_page(pk)

            pt_rows: list[list[int]] = []
            slots: list[int] = []
            lens: list[int] = []

            for i, sid in enumerate(seq_ids):
                st = state_pool.get_active_seq(sid)
                pages = st.pool_pages[pk]
                seq_len = st.reserved_len
                pos = positions_list[i]

                # Host-side readable-range -1 validation (matches Eager RuntimeError guard).
                k_start = max(0, pos - window + 1) if window is not None else 0
                k_end = min(pos + 1, seq_len)
                first_lp = k_start // page_size
                last_lp = (k_end - 1) // page_size
                for lp in range(first_lp, last_lp + 1):
                    if lp >= len(pages) or pages[lp] < 0:
                        raise RuntimeError(
                            f"Invalid evicted KV page (-1) encountered in readable range "
                            f"[{k_start}, {k_end}) for seq_id={sid} in pool {pk}"
                        )
                write_lp = pos // page_size
                if write_lp >= len(pages) or pages[write_lp] < 0:
                    raise RuntimeError(
                        f"Cannot write KV into evicted/unallocated page (-1) for seq_id={sid} in {pk}"
                    )

                pt_rows.append(pages + [EVICTED_PAGE_ID] * (max_pages - len(pages)))
                slots.append(pages[write_lp] * page_size + (pos % page_size))
                lens.append(seq_len)

            # Padded rows r in [b_active, b_cap): each gets its OWN UNIQUE scratch slot
            # so write_kv (index_copy_) has zero write-write race even with >= 2 padded rows!
            for r in range(b_active, b_cap):
                sp = scratch_base + (r // page_size)
                so = r % page_size
                row = [EVICTED_PAGE_ID] * max_pages
                row[0] = sp
                pt_rows.append(row)
                slots.append(sp * page_size + so)
                lens.append(1)

            buf.page_tables[pk].copy_(
                torch.tensor(pt_rows, dtype=torch.int32, device=self.device)
            )
            buf.slot_mappings[pk].copy_(
                torch.tensor(slots, dtype=torch.int32, device=self.device)
            )
            buf.seq_lens[pk].copy_(
                torch.tensor(lens, dtype=torch.int32, device=self.device)
            )

    @torch.inference_mode()
    def execute_decode(
        self, batch: ForwardBatch, state_pool: StatePool
    ) -> torch.Tensor:
        """Execute one Decode step through Prelude -> Core (early-exit shrinking) -> Coda graphs."""
        seq_ids = list(batch.seq_ids)
        b_total = len(seq_ids)
        b_cap = self._select_bucket(b_total)
        assert b_cap is not None
        buf_main = self._buckets[b_cap]

        positions_all = batch.positions.tolist()

        # Populate entry inputs & Prelude + Coda pool views into buf_main.
        buf_main.input_ids[:b_total].copy_(batch.input_ids)
        if b_total < b_cap:
            buf_main.input_ids[b_total:].zero_()
        buf_main.positions[:b_total].copy_(batch.positions)
        if b_total < b_cap:
            buf_main.positions[b_total:].zero_()

        self._populate_pool_views(
            buf_main,
            state_pool,
            self._prelude_pools + self._coda_pools,
            seq_ids,
            positions_all,
        )

        # Stage 1: Prelude graph replay.
        self._prelude_graphs[b_cap].replay()
        cur_state = self._prelude_out_state[b_cap][:b_total]
        cur_input_h = self._prelude_out_input_h[b_cap][:b_total]

        coda_inputs = torch.empty(
            (b_total, self.state_plan.hidden_size), dtype=self.dtype, device=self.device
        )

        active_seq_ids = list(seq_ids)
        active_positions_list = list(positions_all)
        active_positions_t = batch.positions
        active_budgets = batch.loop_budgets.tolist()
        active_orig_idx = list(range(b_total))

        # Stage 2: Per-pass Core graph replay with early-exit bucket down-shifting.
        for pass_idx in range(batch.max_loops_in_batch):
            b_active = len(active_seq_ids)
            b_cap_p = self._select_bucket(b_active)
            assert b_cap_p is not None
            eff_pass = self._effective_core_pass(pass_idx)
            buf_p = self._buckets[b_cap_p]

            buf_p.core_state_in[:b_active].copy_(cur_state)
            buf_p.core_input_h_in[:b_active].copy_(cur_input_h)
            buf_p.positions[:b_active].copy_(active_positions_t)
            if b_active < b_cap_p:
                buf_p.core_state_in[b_active:].zero_()
                buf_p.core_input_h_in[b_active:].zero_()
                buf_p.positions[b_active:].zero_()

            self._populate_pool_views(
                buf_p,
                state_pool,
                self._core_pools_by_pass[eff_pass],
                active_seq_ids,
                active_positions_list,
            )

            self._core_graphs[(eff_pass, b_cap_p)].replay()
            pass_out_state = self._core_out_state[(eff_pass, b_cap_p)][:b_active]

            completed_loops = pass_idx + 1
            done_local: list[int] = []
            done_orig: list[int] = []
            keep_local: list[int] = []

            next_seq_ids: list[int] = []
            next_pos_list: list[int] = []
            next_budgets: list[int] = []
            next_orig_idx: list[int] = []

            for i, (sid, pos_val, budget, orig_i) in enumerate(
                zip(
                    active_seq_ids,
                    active_positions_list,
                    active_budgets,
                    active_orig_idx,
                    strict=True,
                )
            ):
                if budget == completed_loops:
                    done_local.append(i)
                    done_orig.append(orig_i)
                else:
                    keep_local.append(i)
                    next_seq_ids.append(sid)
                    next_pos_list.append(pos_val)
                    next_budgets.append(budget)
                    next_orig_idx.append(orig_i)

            if done_local:
                done_local_t = torch.tensor(done_local, dtype=torch.int64, device=self.device)
                done_orig_t = torch.tensor(done_orig, dtype=torch.int64, device=self.device)
                done_hidden = compact_rows(
                    pass_out_state, done_local_t, backend=self.ops_backend
                )
                scatter_rows(coda_inputs, done_hidden, done_orig_t, backend=self.ops_backend)

            if not next_seq_ids:
                break

            if done_local:
                keep_local_t = torch.tensor(keep_local, dtype=torch.int64, device=self.device)
                cur_state = compact_rows(
                    pass_out_state, keep_local_t, backend=self.ops_backend
                )
                cur_input_h = compact_rows(
                    cur_input_h, keep_local_t, backend=self.ops_backend
                )
                active_positions_t = active_positions_t.index_select(0, keep_local_t)
                active_seq_ids = next_seq_ids
                active_positions_list = next_pos_list
                active_budgets = next_budgets
                active_orig_idx = next_orig_idx
            else:
                cur_state = pass_out_state

        # Stage 3: Restore full original positions & replay CodaGraph[b_cap].
        buf_main.coda_hidden_in[:b_total].copy_(coda_inputs)
        buf_main.positions[:b_total].copy_(batch.positions)
        if b_total < b_cap:
            buf_main.coda_hidden_in[b_total:].zero_()
            buf_main.positions[b_total:].zero_()

        self._coda_graphs[b_cap].replay()
        return self._coda_out_logits[b_cap][:b_total].clone()
