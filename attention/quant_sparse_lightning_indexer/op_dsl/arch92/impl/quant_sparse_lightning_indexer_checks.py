# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# fmt: off

"""Host 侧输入校验与容量推导。"""

from __future__ import annotations

from typing import NamedTuple
import torch

from .quant_sparse_lightning_indexer_common import (
    CANDIDATE_BLOCK_SIZE,
    CANDIDATE_CAPACITY,
    LOGICAL_D,
    N1,
    N2,
    PACKED_D,)


class PaSequences(NamedTuple):
    cu_seqlens_q: object
    seqused_q: object
    seqused_k: object
    cmp_residual_k: object
    block_table: object
    output_idx_offset: object


class PaGeometry(NamedTuple):
    query_rows: object
    pa_block_size: object


class PaOptions(NamedTuple):
    mask_mode: object
    cmp_ratio: object


def validate_pa_dim0_stride(tensor: torch.Tensor, name: str) -> int:
    """校验 PA 内部轴连续，并返回允许带 padding 的第 0 轴 stride。"""
    strides = tuple(int(value) for value in tensor.stride())
    expected = [1]
    for dimension in reversed(tuple(int(value) for value in tensor.shape[1:])):
        expected.append(expected[-1] * dimension)
    expected_inner = tuple(reversed(expected[:-1]))
    if strides[1:] != expected_inner:
        raise ValueError(
            f"{name} only supports non-contiguous storage on axis 0; "
            f"expected inner strides {expected_inner}, got {strides[1:]}")
    if strides[0] < expected[-1]:
        raise ValueError(f"{name} axis-0 stride must be positive and non-overlapping")
    return strides[0]


def validate_query_auxiliary(w, descale_q, query_rows, n1):
    if tuple(w.shape) != (query_rows, n1) or w.dtype != torch.float32:
        raise ValueError("W must be FP32 with shape (T1,Nq)")
    if w.device.type != "npu":
        raise ValueError("W must be an NPU tensor")
    expected_q_scale = (query_rows, n1, LOGICAL_D // 64, 2)
    if descale_q is None or tuple(descale_q.shape) != expected_q_scale:
        raise ValueError("Descale_q is required with shape (T1,Nq,D/64,2)")
    scale_dtypes = (torch.uint8, torch.float8_e8m0fnu)
    if descale_q.dtype not in scale_dtypes or descale_q.device.type != "npu":
        raise TypeError("Descale_q must be an NPU E8M0/uint8 tensor")


def validate_compute_attributes(candidate_block_size, topk, mask_mode, cmp_ratio, max_seqlen_q):
    if int(candidate_block_size) != CANDIDATE_BLOCK_SIZE:
        raise ValueError("Candidate_block_size must be 8")
    if int(topk) < 1 or int(topk) > 8192:
        raise ValueError(f"topk must be in [1, 8192], got {topk}")
    if int(mask_mode) not in (0, 3):
        raise ValueError(f"mask_mode must be 0 or 3, got {mask_mode}")
    if int(cmp_ratio) < 1 or int(cmp_ratio) > 128:
        raise ValueError(f"cmp_ratio must be in [1, 128], got {cmp_ratio}")
    if not -1 <= int(max_seqlen_q) < 2**31:
        raise ValueError("Max_seqlen_q must be in [-1, 2147483647]")


def validate_candidate_inputs(candidate_block_indices, candidate_block_length, query_rows):
    if (
        candidate_block_indices.ndim != 3
        or tuple(candidate_block_indices.shape[:2]) != (query_rows, N2)
        or int(candidate_block_indices.shape[2]) != CANDIDATE_CAPACITY):
        raise ValueError("Candidate_block_indices must have shape (T1,1,2048)")
    if candidate_block_indices.dtype != torch.int32 or candidate_block_indices.device.type != "npu":
        raise TypeError("Candidate_block_indices must be an NPU int32 tensor")
    invalid_dtype_or_device = (
        candidate_block_length.dtype != torch.int32
        or candidate_block_length.device.type != "npu"
    )
    if (
        invalid_dtype_or_device
        or tuple(candidate_block_length.shape) != (query_rows, N2)
        or not candidate_block_length.is_contiguous()):
        raise ValueError("Candidate_block_length must be contiguous NPU int32 (T1,1)")


def validate_pa_sequences(sequences, geometry, options, fixed_batch):
    """校验 PA 序列与页表形状，返回 batch 数和逻辑 K 容量。"""
    (cu_seqlens_q, seqused_q, seqused_k, cmp_residual_k, block_table, output_idx_offset) = sequences
    query_rows, pa_block_size = geometry
    mask_mode, cmp_ratio = options
    if cu_seqlens_q is None:
        batch = fixed_batch
    else:
        invalid_input = (
            cu_seqlens_q.dtype != torch.int32
            or cu_seqlens_q.device.type != "npu"
            or cu_seqlens_q.ndim != 1)
        if invalid_input or int(cu_seqlens_q.numel()) < 2:
            raise ValueError("Cu_seqlens_q must be NPU int32 with shape (B+1,)")
        batch = int(cu_seqlens_q.numel()) - 1
    if seqused_q is not None:
        if (
            tuple(seqused_q.shape) != (batch,)
            or seqused_q.dtype != torch.int32
            or seqused_q.device.type != "npu"):
            raise ValueError("Seqused_q must be NPU int32 with shape (B,)")

    invalid_shape = (
        block_table.ndim != 2 or int(block_table.shape[0]) != batch or int(block_table.shape[1]) <= 0)
    if invalid_shape or block_table.dtype != torch.int32 or block_table.device.type != "npu":
        raise ValueError("Block_table must be nonempty NPU int32 (B,max_blocks)")
    logical_k_capacity = int(block_table.shape[1]) * pa_block_size
    if (
        tuple(seqused_k.shape) != (batch,)
        or seqused_k.dtype != torch.int32
        or seqused_k.device.type != "npu"):
        raise ValueError("Seqused_k must be NPU int32 with shape (B,)")

    needs_residual = int(mask_mode) == 3 and int(cmp_ratio) != 1
    if needs_residual:
        invalid_input = (
            cmp_residual_k is None
            or tuple(cmp_residual_k.shape) != (batch,)
            or cmp_residual_k.dtype != torch.int32)
        if invalid_input or cmp_residual_k.device.type != "npu":
            raise ValueError("Cmp_residual_k must be NPU int32 with shape (B,) for causal compression")
    elif cmp_residual_k is not None:
        raise ValueError("Cmp_residual_k must be None unless mask_mode=3 and cmp_ratio!=1")
    if output_idx_offset is not None:
        if (
            tuple(output_idx_offset.shape) != (query_rows, N2)
            or output_idx_offset.dtype != torch.int32
            or output_idx_offset.device.type != "npu"):
            raise ValueError("Output_idx_offset must be NPU int32 with shape (T1,1)")
    return batch, logical_k_capacity


def validate_query_heads(q, w, descale_q):
    if q.ndim not in (3, 4) or q.shape[-1] != PACKED_D or not 1 <= q.shape[-2] <= N1:
        raise ValueError("Q requires N1=1..32 and logical D=128")
    if w is None or tuple(w.shape) != tuple(q.shape[:-1]):
        raise ValueError("W must match the query token and head axes")
    if descale_q is None or tuple(descale_q.shape) != (*q.shape[:-1], 2, 2):
        raise ValueError("Descale_q must match the query token and head axes")
    if q.device.type != "npu" or w.device != q.device or descale_q.device != q.device:
        raise ValueError("Q, w and descale_q must share an NPU device")
    if (
        q.dtype != torch.uint8
        or w.dtype != torch.float32
        or descale_q.dtype not in (torch.uint8, torch.float8_e8m0fnu)):
        raise TypeError("Q/w/scale require packed MXFP4, FP32 and E8M0 storage")
    if not all(tensor.is_contiguous() for tensor in (q, w, descale_q)):
        raise ValueError("Q, w and descale_q must be contiguous")
    return int(q.shape[-2])


def _validate_tnd_sequence(tensor, name, device, count=None):
    if tensor is None or tensor.dtype != torch.int32 or tensor.ndim != 1:
        raise ValueError(f"{name} must be a one-dimensional int32 tensor")
    if tensor.device != device or device.type != "npu" or not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous on the input NPU device")
    if count is not None and tensor.numel() != count:
        raise ValueError(f"{name} must have {count} entries")


def validate_tnd_geometry(lengths, cu_q, cu_k, used_q, used_k, residual, *, topk, mask_mode, cmp_ratio,
                  fixed_batch=None):
    invalid_input = lengths.ndim != 2 or lengths.shape[1] != 1 or lengths.shape[0] <= 0
    invalid_input = invalid_input or lengths.dtype != torch.int32 or lengths.device.type != "npu"
    if invalid_input or not lengths.is_contiguous():
        raise ValueError("Candidate_block_length must be contiguous NPU int32 (T1,1), T1>0")
    device = lengths.device
    batch = fixed_batch
    if batch is None:
        _validate_tnd_sequence(cu_q, "cu_seqlens_q", device)
        if cu_q.numel() < 2:
            raise ValueError("Cu_seqlens_q must contain at least two boundaries")
        batch = cu_q.numel() - 1
        _validate_tnd_sequence(cu_k, "cu_seqlens_k", device, batch + 1)
    for name, tensor in (("seqused_q", used_q), ("seqused_k", used_k)):
        if tensor is not None:
            _validate_tnd_sequence(tensor, name, device, batch)
    if int(mask_mode) not in (0, 3) or not 1 <= int(cmp_ratio) <= 128:
        raise ValueError("Invalid mask_mode or cmp_ratio")
    if not 1 <= int(topk) <= 8192:
        raise ValueError(f"topk must be in [1, 8192], got {topk}")
    if int(mask_mode) == 3 and int(cmp_ratio) != 1:
        _validate_tnd_sequence(residual, "cmp_residual_k", device, batch)
    elif residual is not None:
        raise ValueError("Cmp_residual_k requires mask_mode=3 and cmp_ratio!=1")
    return batch
