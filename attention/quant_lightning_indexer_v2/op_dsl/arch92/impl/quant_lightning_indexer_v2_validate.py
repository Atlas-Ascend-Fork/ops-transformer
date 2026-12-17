# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


# fmt: off
"""Validation of QLIV2 tensor layouts, attributes and physical storage."""

from __future__ import annotations

import torch

from .quant_lightning_indexer_v2_common import (CANDIDATE_BLOCK_SIZE, KEY_SCALE_STORAGE_ROW_ELEMENTS,
                                                MAX_PA_BLOCK_SIZE, N1, N2, PACKED_D,
                                                PA_BLOCK_ALIGNMENT)
from .quant_lightning_indexer_v2_metadata_common import METADATA_ELEMENTS


def validate_inputs(q, k, w, descale_q, descale_k, cu_seqlens_q, cu_seqlens_k, seqused_k, block_table, layout_q,
                    layout_k):
    """Check required tensors for the requested layouts and return the public head count."""
    if q is None:
        raise TypeError("q must be a Tensor, got None")
    if k is None:
        raise TypeError("k must be a Tensor, got None")
    if w is None:
        raise TypeError("w (weights) must be a Tensor, got None")
    if descale_q is None:
        raise TypeError("descale_q (Q scale) must be a Tensor, got None")
    if descale_k is None:
        raise TypeError("descale_k (K scale) must be a Tensor, got None")
    if layout_q == "TND" and cu_seqlens_q is None:
        raise ValueError("When layout_q is TND, cu_seqlens_q must be provided.")
    if layout_k == "TND" and cu_seqlens_k is None:
        raise ValueError("When layout_k is TND, cu_seqlens_k must be provided.")
    if layout_k == "PA_BBND":
        if block_table is None:
            raise ValueError("block_table must be provided for PA_BBND")
        if seqused_k is None:
            raise ValueError("seqused_k must be provided for PA_BBND")
        if cu_seqlens_k is not None:
            raise ValueError("PA_BBND must not supply cu_seqlens_k")
    return _validate_query_heads(q, w, descale_q, layout_q)


def validate_metadata(metadata, device):
    invalid_type = metadata.dtype != torch.int32 or metadata.ndim != 1
    invalid_layout = (
        metadata.numel() != METADATA_ELEMENTS or not metadata.is_contiguous()
    )
    if invalid_type or invalid_layout:
        raise ValueError(f"Metadata must be contiguous int32 [{METADATA_ELEMENTS}] in ASC LI/LD boundary format")
    if metadata.device != device:
        raise ValueError("Metadata must be on the same device as q")


def _validate_pa_stride(tensor, name, expected_inner_strides, alignment):
    """Only the page stride may contain padding. All strides are in bytes for MXFP4/E8M0."""
    strides = tuple(int(step) for step in tensor.stride())
    if strides[1:] != expected_inner_strides:
        raise ValueError(f"{name} only supports non-contiguous storage on axis 0 in PA_BBND layout")
    stride0 = strides[0]
    if stride0 < int(tensor.shape[1]) * expected_inner_strides[0]:
        raise ValueError(f"{name} axis-0 stride must preserve non-overlapping PA pages")
    if stride0 % alignment != 0:
        raise ValueError(f"{name} axis-0 stride must be {alignment}-byte aligned")
    blocks = int(tensor.shape[0])
    if blocks <= 0:
        raise ValueError(f"{name} must contain at least one physical PA block")


def validate_sequence_tensor(name, tensor, shape, device):
    if tensor is None:
        return
    if tuple(tensor.shape) != tuple(shape):
        raise ValueError(f"{name} must have shape {tuple(shape)}")
    if tensor.dtype != torch.int32:
        raise TypeError(f"{name} must be int32")
    if tensor.device != device:
        raise ValueError(f"{name} must be on the same NPU as q")
    if not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous")


def validate_sequences(query, cu_seqlens_q, seqused_q, seqused_k, cmp_residual_k, block_table, output_idx_offset,
                       mask_mode, cmp_ratio, batch_size):
    """校验 PA 分页路径的序列边界、输出偏移与页表元信息。"""
    t = int(query.shape[0])
    if t <= 0:
        raise ValueError("Q must contain at least one T1 row")
    has_cu_seqlens_q = cu_seqlens_q is not None
    batch = int(cu_seqlens_q.numel()) - 1 if has_cu_seqlens_q else batch_size
    if batch <= 0:
        raise ValueError("Cu_seqlens_q must have shape (B+1,)")

    if has_cu_seqlens_q:
        validate_sequence_tensor("cu_seqlens_q", cu_seqlens_q, (batch + 1,), query.device)
    validate_sequence_tensor("output_idx_offset", output_idx_offset, (t, 1), query.device)
    validate_sequence_tensor("seqused_q", seqused_q, (batch,), query.device)
    validate_sequence_tensor("seqused_k", seqused_k, (batch,), query.device)
    if int(mask_mode) == 3 and int(cmp_ratio) != 1:
        if cmp_residual_k is None:
            raise ValueError("Cmp_residual_k is required for mask_mode=3 and cmp_ratio!=1")
        validate_sequence_tensor("cmp_residual_k", cmp_residual_k, (batch,), query.device)
    elif cmp_residual_k is not None:
        raise ValueError("Cmp_residual_k must be None unless mask_mode=3 and cmp_ratio!=1")
    if block_table is not None:
        if block_table.ndim != 2 or int(block_table.shape[0]) != batch:
            raise ValueError("Block_table must have shape (B,max_num_blocks_per_seq)")
        if block_table.dtype != torch.int32:
            raise TypeError("Block_table must be int32")
        if block_table.device != query.device:
            raise ValueError("Block_table must be on the same NPU as q")
        if not block_table.is_contiguous():
            raise ValueError("Block_table must be contiguous")

    return t, batch, has_cu_seqlens_q


def validate_candidate(candidate_topk_blocks, candidate_block_size):
    """Candidate 关闭与开启时分别校验配套属性。"""
    if candidate_topk_blocks == -1:
        if candidate_block_size != -1:
            raise ValueError("Candidate_block_size must be -1 when candidate is disabled")
    elif candidate_topk_blocks <= 0 or candidate_block_size != CANDIDATE_BLOCK_SIZE:
        raise ValueError("Candidate requires positive topk_blocks and block_size=8")


def validate_compute_attributes(topk, mask_mode, cmp_ratio):
    """校验选择容量、掩码模式与压缩比例的支持范围。"""
    if int(topk) < 1 or int(topk) > 8192:
        raise ValueError(f"topk must be in [1, 8192], got {topk}")
    if int(mask_mode) not in (0, 3):
        raise ValueError("Mask_mode must be 0 or 3")
    if int(cmp_ratio) < 1 or int(cmp_ratio) > 128:
        raise ValueError("Cmp_ratio must be in [1,128]")


def validate_key_storage(key, key_dequant_scale, block_table, tnd_layout):
    if tnd_layout:
        if block_table is not None:
            raise ValueError("Block_table must be None for TND K")
    else:
        pa_block_size = int(key.shape[1])
        if (
            pa_block_size <= 0
            or pa_block_size > MAX_PA_BLOCK_SIZE
            or pa_block_size % PA_BLOCK_ALIGNMENT != 0
        ):
            raise ValueError("PA block_size must be a multiple of 16 in (0, 1024]")
        _validate_pa_stride(key, "k", (PACKED_D, PACKED_D, 1), 32)
        _validate_pa_stride(key_dequant_scale, "descale_k", (KEY_SCALE_STORAGE_ROW_ELEMENTS, 4, 2, 1), 4)


def validate_key_contract(query, key, key_dequant_scale, quant_mode, layout_k, tnd_layout):
    if int(quant_mode) != 5:
        raise ValueError("Quant_lightning_indexer supports MXFP4 quant_mode=5")
    if layout_k not in ("PA_BBND", "TND"):
        raise ValueError("Expected TND or PA_BBND key storage")
    if key.dtype != torch.uint8:
        raise TypeError("Public k storage must be uint8 packed MXFP4")
    if key.ndim != (3 if tnd_layout else 4):
        raise ValueError("TND keys require rank 3 and PA_BBND keys require rank 4")
    if key.shape[-2] != N2 or key.shape[-1] != PACKED_D:
        raise ValueError("Keys require one head and 64 packed MXFP4 bytes per token")
    if key_dequant_scale.dtype != torch.uint8:
        raise TypeError("Descale_k must use uint8 E8M0 storage")
    expected_k_scale = tuple(key.shape[:-1]) + (2, 2)
    if tuple(key_dequant_scale.shape) != expected_k_scale:
        raise ValueError("Descale_k must have xlsx shape (block_num,block_size,N2,2,2)")
    if tnd_layout:
        if key.shape[0] <= 0 or key.stride() != (PACKED_D, PACKED_D, 1):
            raise ValueError("TND K requires positive T2 and contiguous token storage")
        if key_dequant_scale.stride() != (4, 4, 2, 1):
            raise ValueError("TND K scale requires contiguous token storage")
    if key.device != query.device or key_dequant_scale.device != query.device:
        raise ValueError("Q, k and descale_k must share an NPU device")


def _validate_query_heads(q, w, descale_q, layout_q):
    if layout_q not in ("TND", "BSND"):
        raise ValueError("Expected TND or BSND query layout")
    if q.ndim != (4 if layout_q == "BSND" else 3) or q.shape[-1] != PACKED_D or not 1 <= q.shape[-2] <= N1:
        raise ValueError("Q requires N1=1..32 and logical D=128")
    if tuple(w.shape) != tuple(q.shape[:-1]):
        raise ValueError("W must match the query token and head axes")
    if tuple(descale_q.shape) != (*q.shape[:-1], 2, 2):
        raise ValueError("Descale_q must match the query token and head axes")
    if q.device.type != "npu" or w.device != q.device or descale_q.device != q.device:
        raise ValueError("Q, w and descale_q must share an NPU device")
    if (
        q.dtype != torch.uint8
        or w.dtype != torch.float32
        or descale_q.dtype not in (torch.uint8, torch.float8_e8m0fnu)
    ):
        raise TypeError("Q/w/scale require packed MXFP4, FP32 and E8M0 storage")
    if not all(tensor.is_contiguous() for tensor in (q, w, descale_q)):
        raise ValueError("Q, w and descale_q must be contiguous")
    return int(q.shape[-2])
