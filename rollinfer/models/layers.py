"""Shared model building blocks and safetensors utilities reused across model adapters."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import torch
from safetensors import safe_open
from torch import nn

from rollinfer.kernels.dory_ops import OpsBackend
from rollinfer.kernels.norm_ops import fused_add_rms_norm, rms_norm


class WeightCopyError(RuntimeError):
    """Raised when an error occurs during Phase 2 GPU weight copy (weights may be half-written)."""


def iter_safetensors_dir(model_dir: str | Path) -> Iterator[tuple[str, torch.Tensor]]:
    """Yield (name, tensor) pairs from a local .safetensors file or directory."""
    path = Path(model_dir)
    files = [path] if path.is_file() else sorted(path.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"No .safetensors files found in '{model_dir}'")
    for sf_path in files:
        with safe_open(str(sf_path), framework="pt", device="cpu") as f:
            for key in f.keys():
                yield key, f.get_tensor(key)


class RotaryEmbedding(nn.Module):
    """NeoX-style rotary position embedding supporting partial_rotary_factor.

    Stores only FP32 inv_freq [rotary_dim // 2] (O(D) memory instead of O(max_pos * D))
    and preserves exact FP32 precision across model.to(dtype=torch.bfloat16) transfers.
    """

    def __init__(
        self,
        head_dim: int,
        max_position: int,
        rope_theta: float = 10_000.0,
        partial_rotary_factor: float = 1.0,
    ) -> None:
        super().__init__()
        self.head_dim = head_dim
        self.max_position = max_position
        self.rotary_dim = int(head_dim * partial_rotary_factor)
        if self.rotary_dim % 2 != 0:
            raise ValueError(f"rotary_dim must be even, got {self.rotary_dim}")
        # Always construct exact FP32 inverse frequencies on CPU (safe under meta device).
        self._inv_freq_fp32 = 1.0 / (
            rope_theta
            ** (
                torch.arange(
                    0, self.rotary_dim, 2, dtype=torch.float32, device="cpu"
                )
                / self.rotary_dim
            )
        )
        self.register_buffer("inv_freq", self._inv_freq_fp32.clone(), persistent=False)

    def _apply(self, fn, recurse: bool = True):
        # Preserve exact FP32 inv_freq across dtype casts (e.g. .to(dtype=torch.bfloat16))
        # and initialize values after meta -> target device materialization (.to_empty).
        super()._apply(fn, recurse=recurse)
        if self.inv_freq.device.type != "meta":
            self.inv_freq = self._inv_freq_fp32.to(device=self.inv_freq.device)
        return self

    def _apply_one(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        x_rot = x[..., : self.rotary_dim].float()
        x1, x2 = x_rot.chunk(2, dim=-1)
        y1 = x1 * cos - x2 * sin
        y2 = x2 * cos + x1 * sin
        y_rot = torch.cat((y1, y2), dim=-1).to(x.dtype)
        if self.rotary_dim == self.head_dim:
            return y_rot
        return torch.cat((y_rot, x[..., self.rotary_dim :]), dim=-1)

    def forward(
        self,
        positions: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        inv_freq = (
            self.inv_freq
            if self.inv_freq.device == positions.device
            and self.inv_freq.dtype == torch.float32
            else self._inv_freq_fp32.to(device=positions.device)
        )
        freqs = positions.to(dtype=torch.float32).unsqueeze(-1) * inv_freq
        cos = freqs.cos().unsqueeze(1)  # [T, 1, rot//2]
        sin = freqs.sin().unsqueeze(1)
        return self._apply_one(q, cos, sin), self._apply_one(k, cos, sin)


class RMSNorm(nn.Module):
    """Standard RMSNorm layer supporting optional fused residual addition."""

    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
        ops_backend: OpsBackend = "torch",
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.eps = eps
        self.ops_backend: OpsBackend = ops_backend
        self.weight = nn.Parameter(torch.ones(hidden_size))

    def forward(
        self, x: torch.Tensor, residual: torch.Tensor | None = None
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            return rms_norm(x, self.weight, eps=self.eps, backend=self.ops_backend)
        return fused_add_rms_norm(
            x, residual, self.weight, eps=self.eps, backend=self.ops_backend
        )
