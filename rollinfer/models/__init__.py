"""Loop-native and Dense model adapters implementing the Prelude/Core/Coda interface."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from rollinfer.models.base import (
    LayerStateSpec,
    LoopCarry,
    LoopModel,
    ModelStatePlan,
    SingleTensorCarry,
    StateKind,
)
from rollinfer.models.dory import DoryConfig, DoryForCausalLM, DoryLoopCarry
from rollinfer.models.layers import (
    RMSNorm,
    RotaryEmbedding,
    WeightCopyError,
    iter_safetensors_dir,
)
from rollinfer.models.qwen import QwenConfig, QwenForCausalLM

if TYPE_CHECKING:
    from rollinfer.kernels.attention import AttentionBackend
    from rollinfer.kernels.dory_ops import OpsBackend


def load_model_from_pretrained(
    model_dir: str | Path,
    device: str | torch.device = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    ops_backend: OpsBackend = "triton",
    attention_backend: AttentionBackend = "triton",
    **config_overrides: Any,
) -> LoopModel:
    """Dispatch HuggingFace checkpoint loading by config.json['model_type']."""
    path = Path(model_dir)
    cfg_path = path / "config.json" if path.is_dir() else path
    with cfg_path.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    model_type = str(raw.get("model_type", "")).lower()
    if model_type == "dory":
        return DoryForCausalLM.from_pretrained(
            model_dir,
            device=device,
            dtype=dtype,
            ops_backend=ops_backend,
            attention_backend=attention_backend,
            **config_overrides,
        )
    if model_type in ("qwen2", "qwen3"):
        return QwenForCausalLM.from_pretrained(
            model_dir,
            device=device,
            dtype=dtype,
            ops_backend=ops_backend,
            attention_backend=attention_backend,
            **config_overrides,
        )
    raise ValueError(f"Unsupported RollInfer model_type: '{model_type}'")


__all__ = [
    "DoryConfig",
    "DoryForCausalLM",
    "DoryLoopCarry",
    "LayerStateSpec",
    "LoopCarry",
    "LoopModel",
    "ModelStatePlan",
    "QwenConfig",
    "QwenForCausalLM",
    "RMSNorm",
    "RotaryEmbedding",
    "SingleTensorCarry",
    "StateKind",
    "WeightCopyError",
    "iter_safetensors_dir",
    "load_model_from_pretrained",
]
