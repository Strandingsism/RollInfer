"""Base interfaces for three-stage Looped Transformer models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Literal

import torch
from torch import nn

if TYPE_CHECKING:
    from rollinfer.runner.forward_batch import (
        ForwardBatch,
        KVStateAccessor,
        PassContext,
    )


class StateKind(StrEnum):
    """Physical state buffer kinds managed by RollInfer state pools."""

    KV_FULL = "kv_full"
    KV_SWA = "kv_swa"
    SHORT_CONV_ATTN = "short_conv_attn"  # Phase 2: Inkling 2 Mini
    SHORT_CONV_MLP = "short_conv_mlp"  # Phase 2: Inkling 2 Mini


@dataclass(frozen=True)
class LayerStateSpec:
    """State allocation specification for one physical layer."""

    physical_layer: int
    stage: Literal["prelude", "core", "coda"]
    state_kind: StateKind
    num_kv_heads: int = 0
    head_dim: int = 0
    sliding_window: int | None = None
    kv_mode: Literal["per_loop", "last_loop"] = "per_loop"
    conv_kernel_size: int | None = None


@dataclass(frozen=True)
class ModelStatePlan:
    """Complete model state layout consumed by SimpleKVCache (M1-1) and StatePool (M1-2)."""

    num_physical_layers: int
    default_loops: int
    max_loops: int
    hidden_size: int
    vocab_size: int
    layer_specs: tuple[LayerStateSpec, ...]
    max_position_embeddings: int = 8192
    num_moe_layers: int = 0
    moe_top_k: int = 0


class LoopCarry(ABC):
    """Per-token state carried across Core loop passes with early-exit compaction."""

    @abstractmethod
    def compact(self, keep_indices: torch.Tensor) -> LoopCarry:
        """Return a compacted carry containing only rows indexed by keep_indices."""

    @abstractmethod
    def extract_output(self, done_indices: torch.Tensor) -> torch.Tensor:
        """Extract hidden states [len(done_indices), hidden_size] ready for Coda."""


class LoopModel(nn.Module, ABC):
    """Abstract base class for Prelude -> Core (looped) -> Coda execution."""

    @abstractmethod
    def get_state_plan(self) -> ModelStatePlan:
        """Return the model's physical state plan."""

    @abstractmethod
    def forward_prelude(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        batch: ForwardBatch,
        kv_cache: KVStateAccessor,
    ) -> LoopCarry:
        """Execute embedding and prelude layers, returning initial Core carry."""

    @abstractmethod
    def forward_core_pass(
        self,
        pass_idx: int,
        carry: LoopCarry,
        pass_ctx: PassContext,
        kv_cache: KVStateAccessor,
    ) -> LoopCarry:
        """Execute a single recurrent pass over the currently active token subset."""

    @abstractmethod
    def forward_coda(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        batch: ForwardBatch,
        kv_cache: KVStateAccessor,
    ) -> torch.Tensor:
        """Execute output/coda layers over all reassembled batch tokens [T, H]."""

    @abstractmethod
    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Project selected hidden states [B, H] into FP32 scaled logits [B, V]."""

    @abstractmethod
    def load_weights_inplace(
        self, weights: Iterable[tuple[str, torch.Tensor]]
    ) -> set[str]:
        """Overwrite model parameters in-place without reallocating storage."""
