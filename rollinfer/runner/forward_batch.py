"""Logical forward batch descriptors and pool-aware KV cache views."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol

import torch

from rollinfer.models.base import LayerStateSpec, ModelStatePlan, StateKind


class BatchMode(StrEnum):
    PREFILL = "prefill"
    DECODE = "decode"


@dataclass(frozen=True)
class LayerKVView:
    """Physical KV storage and addressing bound to one (physical_layer, pass_idx) pool."""

    k_cache: torch.Tensor  # [num_pages, page_size, num_kv_heads, head_dim]
    v_cache: torch.Tensor  # [num_pages, page_size, num_kv_heads, head_dim]
    page_size: int
    page_table: torch.Tensor  # [B_active, max_pages] int32 in THIS KV pool
    slot_mapping: torch.Tensor  # [T_active] int32 write slots in THIS KV pool
    seq_lens: torch.Tensor  # [B_active] int32 valid KV lengths visible in THIS pool
    max_q_len: int | None = None  # Optional CPU hint avoiding GPU->CPU sync in multi-seq Prefill


class KVStateAccessor(Protocol):
    """Pool-aware KV state accessor shared by SimpleKVCache (M1-1) and StatePool (M1-2)."""

    @property
    def page_size(self) -> int: ...

    def get_layer_kv_view(
        self,
        physical_layer: int,
        pass_idx: int,
        seq_ids: tuple[int, ...],
        token_positions: torch.Tensor,
        token_to_seq: torch.Tensor,
    ) -> LayerKVView:
        """Resolve physical buffers, page table, write slots, and lengths for this layer/pass."""

    def write_kv(
        self,
        kv_view: LayerKVView,
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> None:
        """Write current-step K/V tensors into kv_view.slot_mapping."""


@dataclass
class ForwardBatch:
    """Purely logical forward batch; physical KV addressing is resolved per KV pool."""

    mode: BatchMode
    seq_ids: tuple[int, ...]
    input_ids: torch.Tensor  # [T] int64
    positions: torch.Tensor  # [T] int64
    query_start_loc: torch.Tensor  # [B + 1] int32
    token_to_seq: torch.Tensor  # [T] int32 (0..B-1)

    loop_budgets: torch.Tensor  # [B] int32
    token_loop_budgets: torch.Tensor  # [T] int32
    max_loops_in_batch: int

    logits_indices: torch.Tensor  # [B] int32
    deterministic: bool = True
    capture_routing: bool = False
    # Optional CPU metadata mirrors avoiding GPU->CPU .tolist() syncs on hot paths.
    input_ids_cpu: tuple[int, ...] | None = None
    start_positions_cpu: tuple[int, ...] | None = None
    seq_q_lens_cpu: tuple[int, ...] | None = None
    loop_budgets_cpu: tuple[int, ...] | None = None

    @classmethod
    def from_sequences(
        cls,
        mode: BatchMode,
        seq_ids: list[int] | tuple[int, ...],
        token_ids_per_seq: list[list[int]],
        start_positions: list[int],
        loop_budgets: list[int],
        device: torch.device,
        deterministic: bool = True,
        capture_routing: bool = False,
    ) -> ForwardBatch:
        """Build a ragged ForwardBatch from per-sequence token lists."""
        num_seqs = len(seq_ids)
        if not (
            len(token_ids_per_seq) == num_seqs
            and len(start_positions) == num_seqs
            and len(loop_budgets) == num_seqs
        ):
            raise ValueError("Sequence metadata lengths must all match len(seq_ids)")
        if num_seqs == 0:
            raise ValueError("ForwardBatch requires at least one sequence")

        flat_input_ids: list[int] = []
        flat_positions: list[int] = []
        flat_token_to_seq: list[int] = []
        flat_token_budgets: list[int] = []
        query_start_loc: list[int] = [0]
        logits_indices: list[int] = []
        seq_q_lens: list[int] = []

        cursor = 0
        for seq_idx, (toks, start_pos, budget) in enumerate(
            zip(token_ids_per_seq, start_positions, loop_budgets, strict=True)
        ):
            if not toks:
                raise ValueError(f"Sequence {seq_ids[seq_idx]} has empty token list")
            if budget < 1:
                raise ValueError(f"loop_budget must be >= 1, got {budget}")
            seq_len = len(toks)
            seq_q_lens.append(seq_len)
            flat_input_ids.extend(toks)
            flat_positions.extend(range(start_pos, start_pos + seq_len))
            flat_token_to_seq.extend([seq_idx] * seq_len)
            flat_token_budgets.extend([budget] * seq_len)
            cursor += seq_len
            query_start_loc.append(cursor)
            logits_indices.append(cursor - 1)

        # Pack int64 and int32 metadata into 2 batched H2D transfers instead of 7 separate copies.
        i64_packed = torch.tensor(
            [flat_input_ids, flat_positions], dtype=torch.int64, device=device
        )
        t_len = cursor
        qsl_end = num_seqs + 1
        t2s_end = qsl_end + t_len
        lb_end = t2s_end + num_seqs
        tlb_end = lb_end + t_len
        i32_packed = torch.tensor(
            query_start_loc
            + flat_token_to_seq
            + list(loop_budgets)
            + flat_token_budgets
            + logits_indices,
            dtype=torch.int32,
            device=device,
        )

        return cls(
            mode=mode,
            seq_ids=tuple(seq_ids),
            input_ids=i64_packed[0],
            positions=i64_packed[1],
            query_start_loc=i32_packed[:qsl_end],
            token_to_seq=i32_packed[qsl_end:t2s_end],
            loop_budgets=i32_packed[t2s_end:lb_end],
            token_loop_budgets=i32_packed[lb_end:tlb_end],
            max_loops_in_batch=max(loop_budgets),
            logits_indices=i32_packed[tlb_end:],
            deterministic=deterministic,
            capture_routing=capture_routing,
            input_ids_cpu=tuple(flat_input_ids),
            start_positions_cpu=tuple(start_positions),
            seq_q_lens_cpu=tuple(seq_q_lens),
            loop_budgets_cpu=tuple(loop_budgets),
        )


@dataclass
class PassContext:
    """Active subset view for a single Core pass after early-exit compaction."""

    pass_idx: int
    mode: BatchMode
    seq_ids: tuple[int, ...]
    positions: torch.Tensor  # [T_active] int64
    query_start_loc: torch.Tensor  # [B_active + 1] int32
    token_to_seq: torch.Tensor  # [T_active] int32 (0..B_active-1)
    deterministic: bool


# Pool key identifies an independent physical page namespace:
# (state_kind, stage, effective_pass_idx).
PoolKey = tuple[StateKind, str, int]


class SimpleKVCache:
    """M1-1 pool-aware paged KV cache with independent page tables per KV pool.

    Each (state_kind, stage, effective_pass_idx) pool maintains its own page allocator
    and per-sequence page table, exercising the same LayerKVView contract that M1-2's
    3D StatePool and PrefixTree will implement.
    """

    def __init__(
        self,
        state_plan: ModelStatePlan,
        num_pages_per_pool: int,
        page_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        if page_size < 1 or num_pages_per_pool < 1:
            raise ValueError("page_size and num_pages_per_pool must be >= 1")
        self._page_size = page_size
        self._num_pages_per_pool = num_pages_per_pool
        self._device = device
        self._dtype = dtype
        self._state_plan = state_plan

        self._layer_specs: dict[int, LayerStateSpec] = {}
        self._pool_keys_by_layer: dict[tuple[int, int], PoolKey] = {}
        self._buffers: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}
        self._free_pages: dict[PoolKey, list[int]] = {}
        self._pool_page_tables: dict[PoolKey, dict[int, list[int]]] = {}
        self._pool_seq_lens: dict[PoolKey, dict[int, int]] = {}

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
                self._pool_keys_by_layer[(spec.physical_layer, eff_pass)] = pool_key
                k_buf = torch.zeros(
                    (num_pages_per_pool, page_size, spec.num_kv_heads, spec.head_dim),
                    dtype=dtype,
                    device=device,
                )
                v_buf = torch.zeros(
                    (num_pages_per_pool, page_size, spec.num_kv_heads, spec.head_dim),
                    dtype=dtype,
                    device=device,
                )
                self._buffers[(spec.physical_layer, eff_pass)] = (k_buf, v_buf)
                if pool_key not in self._free_pages:
                    self._free_pages[pool_key] = list(
                        range(num_pages_per_pool - 1, -1, -1)
                    )
                    self._pool_page_tables[pool_key] = {}
                    self._pool_seq_lens[pool_key] = {}

    @property
    def page_size(self) -> int:
        return self._page_size

    def _effective_pass(self, physical_layer: int, pass_idx: int) -> int:
        spec = self._layer_specs[physical_layer]
        if spec.stage == "core" and spec.kv_mode == "per_loop":
            return pass_idx
        return 0

    def _pools_for_loop_budget(self, loop_budget: int) -> list[PoolKey]:
        """Return the exact KV pools required by a sequence running loop_budget passes."""
        if loop_budget < 1 or loop_budget > self._state_plan.max_loops:
            raise ValueError(
                f"loop_budget={loop_budget} out of range [1, {self._state_plan.max_loops}]"
            )
        pools: list[PoolKey] = []
        for pool_key in self._free_pages:
            _, stage, eff_pass = pool_key
            if stage == "core" and eff_pass >= loop_budget:
                continue
            pools.append(pool_key)
        return pools

    def reserve_seq(self, seq_id: int, total_len: int, loop_budget: int) -> None:
        """Allocate or extend physical pages for seq_id across all pools it uses."""
        if total_len < 1:
            raise ValueError(f"total_len must be >= 1, got {total_len}")
        needed_pages = (total_len + self._page_size - 1) // self._page_size
        for pool_key in self._pools_for_loop_budget(loop_budget):
            pages = self._pool_page_tables[pool_key].setdefault(seq_id, [])
            add_count = needed_pages - len(pages)
            if add_count > 0:
                free = self._free_pages[pool_key]
                if len(free) < add_count:
                    raise RuntimeError(
                        f"Out of KV pages in pool {pool_key}: "
                        f"need {add_count}, available {len(free)}"
                    )
                for _ in range(add_count):
                    pages.append(free.pop())
            self._pool_seq_lens[pool_key][seq_id] = total_len

    def free_seq(self, seq_id: int) -> None:
        """Release all physical pages held by seq_id across every pool."""
        for pool_key, tables in self._pool_page_tables.items():
            pages = tables.pop(seq_id, None)
            if pages is not None:
                self._free_pages[pool_key].extend(reversed(pages))
                self._pool_seq_lens[pool_key].pop(seq_id, None)

    def get_pool_page_ids(self, pool_key: PoolKey, seq_id: int) -> list[int]:
        """Inspect physical page IDs owned by seq_id in a specific pool."""
        return list(self._pool_page_tables[pool_key][seq_id])

    def has_seq_in_pool(self, pool_key: PoolKey, seq_id: int) -> bool:
        return seq_id in self._pool_page_tables[pool_key]

    def get_layer_kv_view(
        self,
        physical_layer: int,
        pass_idx: int,
        seq_ids: tuple[int, ...],
        token_positions: torch.Tensor,
        token_to_seq: torch.Tensor,
    ) -> LayerKVView:
        eff_pass = self._effective_pass(physical_layer, pass_idx)
        pool_key = self._pool_keys_by_layer[(physical_layer, eff_pass)]
        k_cache, v_cache = self._buffers[(physical_layer, eff_pass)]

        tables = self._pool_page_tables[pool_key]
        lens_map = self._pool_seq_lens[pool_key]

        seq_pages = [tables[sid] for sid in seq_ids]
        seq_lens_list = [lens_map[sid] for sid in seq_ids]
        max_pages = max(len(p) for p in seq_pages)

        page_table_rows = [
            p + [0] * (max_pages - len(p)) for p in seq_pages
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
        slot_mapping = (phys_pages.to(torch.int64) * self._page_size + page_offsets).to(
            torch.int32
        )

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
        num_kv_heads = kv_view.k_cache.shape[2]
        head_dim = kv_view.k_cache.shape[3]
        slots = kv_view.slot_mapping.long()
        k_flat = kv_view.k_cache.view(-1, num_kv_heads, head_dim)
        v_flat = kv_view.v_cache.view(-1, num_kv_heads, head_dim)
        k_flat.index_copy_(0, slots, k.to(k_flat.dtype))
        v_flat.index_copy_(0, slots, v.to(v_flat.dtype))
