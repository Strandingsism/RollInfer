"""Dory nGPT normalization and spherical linear interpolation (slerp) operators."""

from __future__ import annotations

from typing import Literal

import torch
import triton
import triton.language as tl

EPS = 1e-6

OpsBackend = Literal["torch", "triton"]


def justnorm_torch(x: torch.Tensor, eps: float = EPS) -> torch.Tensor:
    """Reference PyTorch nGPT L2 normalization along the last dimension (FP32 accum)."""
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).sum(dim=-1, keepdim=True) + eps)
    return y.to(x.dtype)


def slerp_norm_torch(
    a: torch.Tensor, b: torch.Tensor, lr: torch.Tensor, eps: float = EPS
) -> torch.Tensor:
    """Reference PyTorch normalized linear blend matching vLLM Dory slerp_norm."""
    ya = justnorm_torch(a, eps=eps).float()
    yb = justnorm_torch(b, eps=eps).float()
    return justnorm_torch(ya + lr.float() * (yb - ya), eps=eps).to(a.dtype)


def slerp_alpha_torch(
    residual: torch.Tensor,
    delta: torch.Tensor,
    alpha: torch.Tensor,
    alpha_scale: float,
    eps: float = EPS,
) -> torch.Tensor:
    """Reference PyTorch Dory residual update: slerp_norm(residual, delta, |alpha * scale|)."""
    lr = (alpha.float() * alpha_scale).abs()
    return slerp_norm_torch(residual, delta, lr, eps=eps)


@triton.jit
def _justnorm_single_pass_kernel(
    x_ptr,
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
    xf = x.to(tl.float32)
    sum_sq = tl.sum(xf * xf, axis=0)
    inv_norm = tl.rsqrt(sum_sq + eps)
    y = (xf * inv_norm).to(x.dtype)
    tl.store(y_ptr + row * stride_y_row + cols, y, mask=mask)


@triton.jit
def _justnorm_two_pass_kernel(
    x_ptr,
    y_ptr,
    stride_x_row,
    stride_y_row,
    n_cols,
    eps,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    sum_sq = tl.zeros((), dtype=tl.float32)
    for col_start in range(0, n_cols, BLOCK_N):
        cols = col_start + tl.arange(0, BLOCK_N)
        mask = cols < n_cols
        x = tl.load(x_ptr + row * stride_x_row + cols, mask=mask, other=0.0)
        xf = x.to(tl.float32)
        sum_sq += tl.sum(xf * xf, axis=0)

    inv_norm = tl.rsqrt(sum_sq + eps)
    for col_start in range(0, n_cols, BLOCK_N):
        cols = col_start + tl.arange(0, BLOCK_N)
        mask = cols < n_cols
        x = tl.load(x_ptr + row * stride_x_row + cols, mask=mask, other=0.0)
        y = (x.to(tl.float32) * inv_norm).to(x.dtype)
        tl.store(y_ptr + row * stride_y_row + cols, y, mask=mask)


def justnorm_triton(x: torch.Tensor, eps: float = EPS) -> torch.Tensor:
    """Fused Triton nGPT L2 normalization along the last dimension."""
    if not x.is_cuda:
        return justnorm_torch(x, eps=eps)
    orig_shape = x.shape
    n_cols = orig_shape[-1]
    x_2d = x.contiguous().view(-1, n_cols)
    n_rows = x_2d.shape[0]
    if n_rows == 0:
        return torch.empty_like(x)

    y_2d = torch.empty_like(x_2d)
    if n_cols <= 4096:
        block_n = max(16, triton.next_power_of_2(n_cols))
        num_warps = 4 if block_n <= 1024 else 8
        _justnorm_single_pass_kernel[(n_rows,)](
            x_2d,
            y_2d,
            x_2d.stride(0),
            y_2d.stride(0),
            n_cols,
            eps,
            BLOCK_N=block_n,
            num_warps=num_warps,
        )
    else:
        _justnorm_two_pass_kernel[(n_rows,)](
            x_2d,
            y_2d,
            x_2d.stride(0),
            y_2d.stride(0),
            n_cols,
            eps,
            BLOCK_N=2048,
            num_warps=8,
        )
    return y_2d.view(orig_shape)


@triton.jit
def _slerp_alpha_single_pass_kernel(
    a_ptr,
    b_ptr,
    alpha_ptr,
    y_ptr,
    stride_a_row,
    stride_b_row,
    stride_y_row,
    n_cols,
    alpha_scale,
    eps,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < n_cols

    a = tl.load(a_ptr + row * stride_a_row + cols, mask=mask, other=0.0)
    b = tl.load(b_ptr + row * stride_b_row + cols, mask=mask, other=0.0)
    alpha = tl.load(alpha_ptr + cols, mask=mask, other=0.0)

    af = a.to(tl.float32)
    bf = b.to(tl.float32)
    inv_a = tl.rsqrt(tl.sum(af * af, axis=0) + eps)
    inv_b = tl.rsqrt(tl.sum(bf * bf, axis=0) + eps)

    # Match reference rounding of intermediate justnorm(a) and justnorm(b).
    ya = (af * inv_a).to(a.dtype).to(tl.float32)
    yb = (bf * inv_b).to(b.dtype).to(tl.float32)

    lr = tl.abs(alpha.to(tl.float32) * alpha_scale)
    mix = tl.where(mask, ya + lr * (yb - ya), 0.0)
    inv_m = tl.rsqrt(tl.sum(mix * mix, axis=0) + eps)
    y = (mix * inv_m).to(a.dtype)
    tl.store(y_ptr + row * stride_y_row + cols, y, mask=mask)


@triton.jit
def _slerp_alpha_two_pass_kernel(
    a_ptr,
    b_ptr,
    alpha_ptr,
    y_ptr,
    stride_a_row,
    stride_b_row,
    stride_y_row,
    n_cols,
    alpha_scale,
    eps,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    sum_a = tl.zeros((), dtype=tl.float32)
    sum_b = tl.zeros((), dtype=tl.float32)
    for col_start in range(0, n_cols, BLOCK_N):
        cols = col_start + tl.arange(0, BLOCK_N)
        mask = cols < n_cols
        af = tl.load(a_ptr + row * stride_a_row + cols, mask=mask, other=0.0).to(
            tl.float32
        )
        bf = tl.load(b_ptr + row * stride_b_row + cols, mask=mask, other=0.0).to(
            tl.float32
        )
        sum_a += tl.sum(af * af, axis=0)
        sum_b += tl.sum(bf * bf, axis=0)

    inv_a = tl.rsqrt(sum_a + eps)
    inv_b = tl.rsqrt(sum_b + eps)

    sum_m = tl.zeros((), dtype=tl.float32)
    for col_start in range(0, n_cols, BLOCK_N):
        cols = col_start + tl.arange(0, BLOCK_N)
        mask = cols < n_cols
        a = tl.load(a_ptr + row * stride_a_row + cols, mask=mask, other=0.0)
        b = tl.load(b_ptr + row * stride_b_row + cols, mask=mask, other=0.0)
        alpha = tl.load(alpha_ptr + cols, mask=mask, other=0.0)
        ya = (a.to(tl.float32) * inv_a).to(a.dtype).to(tl.float32)
        yb = (b.to(tl.float32) * inv_b).to(b.dtype).to(tl.float32)
        lr = tl.abs(alpha.to(tl.float32) * alpha_scale)
        mix = tl.where(mask, ya + lr * (yb - ya), 0.0)
        sum_m += tl.sum(mix * mix, axis=0)

    inv_m = tl.rsqrt(sum_m + eps)
    for col_start in range(0, n_cols, BLOCK_N):
        cols = col_start + tl.arange(0, BLOCK_N)
        mask = cols < n_cols
        a = tl.load(a_ptr + row * stride_a_row + cols, mask=mask, other=0.0)
        b = tl.load(b_ptr + row * stride_b_row + cols, mask=mask, other=0.0)
        alpha = tl.load(alpha_ptr + cols, mask=mask, other=0.0)
        ya = (a.to(tl.float32) * inv_a).to(a.dtype).to(tl.float32)
        yb = (b.to(tl.float32) * inv_b).to(b.dtype).to(tl.float32)
        lr = tl.abs(alpha.to(tl.float32) * alpha_scale)
        mix = ya + lr * (yb - ya)
        y = (mix * inv_m).to(a.dtype)
        tl.store(y_ptr + row * stride_y_row + cols, y, mask=mask)


def slerp_alpha_triton(
    residual: torch.Tensor,
    delta: torch.Tensor,
    alpha: torch.Tensor,
    alpha_scale: float,
    eps: float = EPS,
) -> torch.Tensor:
    """Fused Triton Dory slerp_alpha residual update (single HBM pass for H <= 4096)."""
    if not residual.is_cuda:
        return slerp_alpha_torch(
            residual, delta, alpha, alpha_scale=alpha_scale, eps=eps
        )
    if residual.shape != delta.shape:
        raise ValueError(
            f"residual shape {tuple(residual.shape)} != delta shape {tuple(delta.shape)}"
        )
    orig_shape = residual.shape
    n_cols = orig_shape[-1]
    a_2d = residual.contiguous().view(-1, n_cols)
    b_2d = delta.contiguous().view(-1, n_cols)
    alpha_1d = alpha.contiguous().view(n_cols)
    n_rows = a_2d.shape[0]
    if n_rows == 0:
        return torch.empty_like(residual)

    y_2d = torch.empty_like(a_2d)
    if n_cols <= 4096:
        block_n = max(16, triton.next_power_of_2(n_cols))
        num_warps = 4 if block_n <= 1024 else 8
        _slerp_alpha_single_pass_kernel[(n_rows,)](
            a_2d,
            b_2d,
            alpha_1d,
            y_2d,
            a_2d.stride(0),
            b_2d.stride(0),
            y_2d.stride(0),
            n_cols,
            float(alpha_scale),
            eps,
            BLOCK_N=block_n,
            num_warps=num_warps,
        )
    else:
        _slerp_alpha_two_pass_kernel[(n_rows,)](
            a_2d,
            b_2d,
            alpha_1d,
            y_2d,
            a_2d.stride(0),
            b_2d.stride(0),
            y_2d.stride(0),
            n_cols,
            float(alpha_scale),
            eps,
            BLOCK_N=2048,
            num_warps=8,
        )
    return y_2d.view(orig_shape)


def justnorm(
    x: torch.Tensor, eps: float = EPS, backend: OpsBackend = "torch"
) -> torch.Tensor:
    """Dispatch nGPT justnorm to the requested backend."""
    if backend == "torch":
        return justnorm_torch(x, eps=eps)
    if backend == "triton":
        return justnorm_triton(x, eps=eps)
    raise ValueError(f"Unsupported justnorm backend: {backend}")


def slerp_alpha(
    residual: torch.Tensor,
    delta: torch.Tensor,
    alpha: torch.Tensor,
    alpha_scale: float,
    eps: float = EPS,
    backend: OpsBackend = "torch",
) -> torch.Tensor:
    """Dispatch Dory slerp_alpha residual update to the requested backend."""
    if backend == "torch":
        return slerp_alpha_torch(
            residual, delta, alpha, alpha_scale=alpha_scale, eps=eps
        )
    if backend == "triton":
        return slerp_alpha_triton(
            residual, delta, alpha, alpha_scale=alpha_scale, eps=eps
        )
    raise ValueError(f"Unsupported slerp_alpha backend: {backend}")
