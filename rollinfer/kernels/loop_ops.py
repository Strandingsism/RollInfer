"""Active-row compaction and output scatter operators for loop early-exit."""

from __future__ import annotations

from typing import Literal

import torch
import triton
import triton.language as tl

OpsBackend = Literal["torch", "triton"]


def compact_rows_torch(src: torch.Tensor, keep_indices: torch.Tensor) -> torch.Tensor:
    """Reference PyTorch row compaction: returns contiguous [len(keep_indices), H]."""
    return src.index_select(0, keep_indices.long()).contiguous()


def scatter_rows_torch(
    dst: torch.Tensor, src: torch.Tensor, dst_indices: torch.Tensor
) -> None:
    """Reference PyTorch in-place row scatter: dst[dst_indices] = src."""
    dst.index_copy_(0, dst_indices.long(), src.to(dst.dtype))


@triton.jit
def _compact_rows_kernel(
    src_ptr,
    keep_idx_ptr,
    dst_ptr,
    stride_src_row,
    stride_dst_row,
    n_cols,
    BLOCK_H: tl.constexpr,
):
    out_row = tl.program_id(0)
    col_block = tl.program_id(1)
    src_row = tl.load(keep_idx_ptr + out_row)

    cols = col_block * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = cols < n_cols
    val = tl.load(src_ptr + src_row * stride_src_row + cols, mask=mask)
    tl.store(dst_ptr + out_row * stride_dst_row + cols, val, mask=mask)


@triton.jit
def _scatter_rows_kernel(
    src_ptr,
    dst_idx_ptr,
    dst_ptr,
    stride_src_row,
    stride_dst_row,
    n_cols,
    BLOCK_H: tl.constexpr,
):
    in_row = tl.program_id(0)
    col_block = tl.program_id(1)
    dst_row = tl.load(dst_idx_ptr + in_row)

    cols = col_block * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = cols < n_cols
    val = tl.load(src_ptr + in_row * stride_src_row + cols, mask=mask)
    tl.store(dst_ptr + dst_row * stride_dst_row + cols, val, mask=mask)


def compact_rows_triton(src: torch.Tensor, keep_indices: torch.Tensor) -> torch.Tensor:
    """Triton active-row compaction kernel without host synchronization."""
    if not src.is_cuda:
        return compact_rows_torch(src, keep_indices)
    if src.ndim != 2:
        raise ValueError(f"Expected 2D src [N, H], got shape {tuple(src.shape)}")
    src_c = src.contiguous()
    idx_c = keep_indices.contiguous()
    n_out = idx_c.shape[0]
    n_cols = src_c.shape[1]
    dst = torch.empty((n_out, n_cols), dtype=src_c.dtype, device=src_c.device)
    if n_out == 0 or n_cols == 0:
        return dst

    block_h = 1024
    grid = (n_out, triton.cdiv(n_cols, block_h))
    _compact_rows_kernel[grid](
        src_c,
        idx_c,
        dst,
        src_c.stride(0),
        dst.stride(0),
        n_cols,
        BLOCK_H=block_h,
        num_warps=4,
    )
    return dst


def scatter_rows_triton(
    dst: torch.Tensor, src: torch.Tensor, dst_indices: torch.Tensor
) -> None:
    """Triton in-place row scatter kernel: dst[dst_indices] = src."""
    if not dst.is_cuda:
        scatter_rows_torch(dst, src, dst_indices)
        return
    if dst.ndim != 2 or src.ndim != 2:
        raise ValueError("Expected 2D dst and src tensors")
    if dst.shape[1] != src.shape[1]:
        raise ValueError(f"Column mismatch: dst={dst.shape[1]}, src={src.shape[1]}")
    if not dst.is_contiguous():
        scatter_rows_torch(dst, src, dst_indices)
        return

    src_c = src.to(dst.dtype).contiguous()
    idx_c = dst_indices.contiguous()
    n_in = idx_c.shape[0]
    n_cols = dst.shape[1]
    if n_in == 0 or n_cols == 0:
        return

    block_h = 1024
    grid = (n_in, triton.cdiv(n_cols, block_h))
    _scatter_rows_kernel[grid](
        src_c,
        idx_c,
        dst,
        src_c.stride(0),
        dst.stride(0),
        n_cols,
        BLOCK_H=block_h,
        num_warps=4,
    )


def compact_rows(
    src: torch.Tensor,
    keep_indices: torch.Tensor,
    backend: OpsBackend = "torch",
) -> torch.Tensor:
    """Dispatch active-row compaction to the requested backend."""
    if backend == "torch":
        return compact_rows_torch(src, keep_indices)
    if backend == "triton":
        return compact_rows_triton(src, keep_indices)
    raise ValueError(f"Unsupported compact_rows backend: {backend}")


def scatter_rows(
    dst: torch.Tensor,
    src: torch.Tensor,
    dst_indices: torch.Tensor,
    backend: OpsBackend = "torch",
) -> None:
    """Dispatch completed-row scatter to the requested backend."""
    if backend == "torch":
        scatter_rows_torch(dst, src, dst_indices)
        return
    if backend == "triton":
        scatter_rows_triton(dst, src, dst_indices)
        return
    raise ValueError(f"Unsupported scatter_rows backend: {backend}")
