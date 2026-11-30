"""Fused Triton normalization and SwiGLU activation kernels for standard Dense models."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from rollinfer.kernels.dory_ops import OpsBackend


def rms_norm_torch(
    x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    """Reference PyTorch RMSNorm with FP32 variance accumulation."""
    xf = x.float()
    inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv_rms).to(x.dtype) * weight


def fused_add_rms_norm_torch(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference PyTorch fused residual add + RMSNorm matching vLLM/Qwen3."""
    updated = (x.float() + residual.float()).to(x.dtype)
    normed = rms_norm_torch(updated, weight, eps=eps)
    return normed, updated


def silu_and_mul_torch(gate_up: torch.Tensor) -> torch.Tensor:
    """Reference PyTorch SwiGLU activation over concatenated [gate, up]."""
    g, u = gate_up.chunk(2, dim=-1)
    return (F.silu(g.float()) * u.float()).to(gate_up.dtype)


@triton.jit
def _rms_norm_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    stride_x_row,
    stride_y_row,
    n_cols,
    eps,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < n_cols

    x = tl.load(x_ptr + row * stride_x_row + cols, mask=mask, other=0.0)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0)
    xf = x.to(tl.float32)
    mean_sq = tl.sum(xf * xf, axis=0) / n_cols
    inv_rms = tl.rsqrt(mean_sq + eps)
    y = (xf * inv_rms).to(x.dtype) * w
    tl.store(y_ptr + row * stride_y_row + cols, y, mask=mask)


@triton.jit
def _fused_add_rms_norm_kernel(
    x_ptr,
    res_ptr,
    w_ptr,
    y_ptr,
    res_out_ptr,
    stride_x_row,
    stride_res_row,
    stride_y_row,
    stride_res_out_row,
    n_cols,
    eps,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < n_cols

    x = tl.load(x_ptr + row * stride_x_row + cols, mask=mask, other=0.0)
    r = tl.load(res_ptr + row * stride_res_row + cols, mask=mask, other=0.0)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0)

    sum_val = (x.to(tl.float32) + r.to(tl.float32)).to(x.dtype)
    tl.store(res_out_ptr + row * stride_res_out_row + cols, sum_val, mask=mask)

    sf = sum_val.to(tl.float32)
    mean_sq = tl.sum(sf * sf, axis=0) / n_cols
    inv_rms = tl.rsqrt(mean_sq + eps)
    y = (sf * inv_rms).to(x.dtype) * w
    tl.store(y_ptr + row * stride_y_row + cols, y, mask=mask)


@triton.jit
def _silu_and_mul_kernel(
    gu_ptr,
    out_ptr,
    stride_gu_row,
    stride_out_row,
    half_cols,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    col_block = tl.program_id(1)
    cols = col_block * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = cols < half_cols

    g = tl.load(gu_ptr + row * stride_gu_row + cols, mask=mask, other=0.0).to(
        tl.float32
    )
    u = tl.load(
        gu_ptr + row * stride_gu_row + half_cols + cols, mask=mask, other=0.0
    ).to(tl.float32)
    sig = 1.0 / (1.0 + tl.exp(-g))
    y = (g * sig * u).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + row * stride_out_row + cols, y, mask=mask)


def rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    backend: OpsBackend = "torch",
) -> torch.Tensor:
    """Apply RMSNorm along the last dimension using torch or fused Triton."""
    if backend == "torch" or not x.is_cuda:
        return rms_norm_torch(x, weight, eps=eps)
    orig_shape = x.shape
    n_cols = orig_shape[-1]
    if n_cols > 8192:
        return rms_norm_torch(x, weight, eps=eps)
    x_2d = x.contiguous().view(-1, n_cols)
    n_rows = x_2d.shape[0]
    if n_rows == 0:
        return torch.empty_like(x)
    y_2d = torch.empty_like(x_2d)
    w_1d = weight.contiguous().view(n_cols)
    block_n = max(16, triton.next_power_of_2(n_cols))
    num_warps = 4 if block_n <= 1024 else 8
    _rms_norm_kernel[(n_rows,)](
        x_2d,
        w_1d,
        y_2d,
        x_2d.stride(0),
        y_2d.stride(0),
        n_cols,
        float(eps),
        BLOCK_N=block_n,
        num_warps=num_warps,
    )
    return y_2d.view(orig_shape)


def fused_add_rms_norm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    backend: OpsBackend = "torch",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused residual addition + RMSNorm returning (normed, updated_residual)."""
    if backend == "torch" or not x.is_cuda:
        return fused_add_rms_norm_torch(x, residual, weight, eps=eps)
    orig_shape = x.shape
    n_cols = orig_shape[-1]
    if n_cols > 8192:
        return fused_add_rms_norm_torch(x, residual, weight, eps=eps)
    x_2d = x.contiguous().view(-1, n_cols)
    r_2d = residual.contiguous().view(-1, n_cols)
    n_rows = x_2d.shape[0]
    if n_rows == 0:
        return torch.empty_like(x), torch.empty_like(residual)
    y_2d = torch.empty_like(x_2d)
    r_out_2d = torch.empty_like(r_2d)
    w_1d = weight.contiguous().view(n_cols)
    block_n = max(16, triton.next_power_of_2(n_cols))
    num_warps = 4 if block_n <= 1024 else 8
    _fused_add_rms_norm_kernel[(n_rows,)](
        x_2d,
        r_2d,
        w_1d,
        y_2d,
        r_out_2d,
        x_2d.stride(0),
        r_2d.stride(0),
        y_2d.stride(0),
        r_out_2d.stride(0),
        n_cols,
        float(eps),
        BLOCK_N=block_n,
        num_warps=num_warps,
    )
    return y_2d.view(orig_shape), r_out_2d.view(orig_shape)


def silu_and_mul(
    gate_up: torch.Tensor, backend: OpsBackend = "torch"
) -> torch.Tensor:
    """Compute silu(gate) * up over concatenated [..., 2 * intermediate_size]."""
    if backend == "torch" or not gate_up.is_cuda:
        return silu_and_mul_torch(gate_up)
    orig_shape = gate_up.shape
    two_ffn = orig_shape[-1]
    if two_ffn % 2 != 0:
        raise ValueError(f"Last dim must be even for silu_and_mul, got {two_ffn}")
    half_cols = two_ffn // 2
    gu_2d = gate_up.contiguous().view(-1, two_ffn)
    n_rows = gu_2d.shape[0]
    out_shape = (*orig_shape[:-1], half_cols)
    if n_rows == 0:
        return torch.empty(out_shape, dtype=gate_up.dtype, device=gate_up.device)
    out_2d = torch.empty((n_rows, half_cols), dtype=gate_up.dtype, device=gate_up.device)
    block_n = 1024
    grid = (n_rows, triton.cdiv(half_cols, block_n))
    _silu_and_mul_kernel[grid](
        gu_2d,
        out_2d,
        gu_2d.stride(0),
        out_2d.stride(0),
        half_cols,
        BLOCK_N=block_n,
        num_warps=4,
    )
    return out_2d.view(out_shape)
