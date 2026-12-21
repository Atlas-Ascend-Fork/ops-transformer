# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# fmt: off
"""QLIv2 宿主输入校验与 K 存储布局。"""

from __future__ import annotations

import torch

from . import quant_lightning_indexer_v2_common as qlicommon


N1 = 32


def validate_required_tensors(q, k, w, descale_q, descale_k):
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


def validate_layout_inputs(layout_q, layout_k, cu_seqlens_q, cu_seqlens_k, block_table, seqused_k):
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


def validate_bsnd_query(q, layout_k, cu_seqlens_q, cu_seqlens_k, output_idx_offset):
    if q.ndim != 4:
        raise ValueError("BSND Q must have shape (B,S1,Nq,64)")
    if layout_k not in ("PA_BBND", "BSND"):
        raise ValueError("BSND Q requires PA_BBND or BSND K")
    if cu_seqlens_q is not None or cu_seqlens_k is not None:
        raise ValueError("BSND inputs must not supply cu_seqlens_q/k")
    batch_size, query_length = map(int, q.shape[:2])
    if batch_size <= 0 or query_length <= 0 or batch_size * query_length >= 2**31:
        raise ValueError("BSND query capacity must be positive and fit int32")
    if output_idx_offset is not None and tuple(output_idx_offset.shape) != (batch_size, query_length, 1):
        raise ValueError("BSND output_idx_offset must have shape (B,S1,1)")
    return batch_size, query_length


def validate_bsnd_key(k, descale_k, batch_size):
    if k.ndim != 4 or k.shape[0] != batch_size or tuple(k.shape[2:]) != (qlicommon.N2, qlicommon.PACKED_D):
        raise ValueError("BSND K must have shape (B,S2,1,64)")
    if tuple(descale_k.shape) != (*k.shape[:-1], 2, 2):
        raise ValueError("BSND descale_k must have shape (B,S2,1,2,2)")
    if not k.is_contiguous() or not descale_k.is_contiguous():
        raise ValueError("BSND K and descale_k must be contiguous")
    key_length = int(k.shape[1])
    if key_length <= 0 or batch_size * key_length >= 2**31:
        raise ValueError("BSND key capacity must be positive and fit int32")
    return key_length


def _validate_pa_stride(tensor, name, expected_inner_strides, row_bytes, alignment):
    """仅允许物理页之间有间隙，K 页首允许按半行对齐。"""
    strides = tuple(int(step) for step in tensor.stride())
    if strides[1:] != expected_inner_strides:
        raise ValueError(f"{name} only supports non-contiguous storage on axis 0 in PA_BBND layout")
    stride0 = strides[0]
    if stride0 < int(tensor.shape[1]) * row_bytes:
        raise ValueError(f"{name} axis-0 stride must preserve non-overlapping PA pages")
    if stride0 % alignment:
        raise ValueError(f"{name} axis-0 stride must be {alignment}B aligned")
    if int(tensor.shape[0]) <= 0:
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
                        mask_mode, cmp_ratio, batch):
    """校验序列边界、输出偏移和可选的 PA 页表。"""
    t = int(query.shape[0])
    if t <= 0:
        raise ValueError("Q must contain at least one T1 row")
    has_cu_seqlens_q = cu_seqlens_q is not None
    if has_cu_seqlens_q:
        batch = int(cu_seqlens_q.numel()) - 1
    if batch <= 0:
        raise ValueError("Cu_seqlens_q must have shape (B+1,)")

    if has_cu_seqlens_q:
        validate_sequence_tensor("cu_seqlens_q", cu_seqlens_q, (batch + 1,), query.device)
    validate_sequence_tensor("output_idx_offset", output_idx_offset, (t, 1), query.device)
    validate_sequence_tensor("seqused_q", seqused_q, (batch,), query.device)
    validate_sequence_tensor("seqused_k", seqused_k, (batch,), query.device)
    if int(mask_mode) == qlicommon.CAUSAL_MASK and int(cmp_ratio) != 1:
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
        if block_table.shape[1] == 0:
            raise ValueError("K storage must expose at least one PA page")

    return t, batch, has_cu_seqlens_q


def validate_qli_candidate(candidate_topk_blocks, candidate_block_size):
    """Candidate 关闭与开启时分别校验配套属性。"""
    if candidate_topk_blocks == -1:
        if candidate_block_size != -1:
            raise ValueError("Candidate_block_size must be -1 when candidate is disabled")
    elif candidate_topk_blocks <= 0 or candidate_block_size != qlicommon.CANDIDATE_BLOCK_SIZE:
        raise ValueError("Candidate requires positive topk_blocks and block_size=8")


def validate_qli_compute_attributes(topk, mask_mode, cmp_ratio, key_scale_dtype):
    """校验选择容量、掩码模式、压缩比例与 K 缩放因子的存储类型。"""
    if int(topk) < 1 or int(topk) > 8192:
        raise ValueError(f"topk must be in [1, 8192], got {topk}")
    if int(mask_mode) not in (0, qlicommon.CAUSAL_MASK):
        raise ValueError("Mask_mode must be 0 or 3")
    if int(cmp_ratio) < 1 or int(cmp_ratio) > 128:
        raise ValueError("Cmp_ratio must be in [1,128]")
    if key_scale_dtype != torch.uint8:
        raise TypeError("Descale_k must use uint8 E8M0 storage")


def validate_key_storage(key, key_dequant_scale, block_table, tnd_layout):
    if tnd_layout:
        if block_table is not None:
            raise ValueError("Block_table must be None for TND K")
    else:
        pa_block_size = int(key.shape[1])
        if (
            pa_block_size <= 0
            or pa_block_size > qlicommon.MAX_PA_BLOCK_SIZE
            or pa_block_size % qlicommon.PA_BLOCK_ALIGNMENT != 0):
            raise ValueError("PA block_size must be a multiple of 16 in (0, 1024]")
        _validate_pa_stride(key, "k", (qlicommon.PACKED_D, qlicommon.PACKED_D, 1),
                            qlicommon.KEY_STORAGE_ROW_ELEMENTS, 32)
        _validate_pa_stride(key_dequant_scale, "descale_k", (4, 4, 2, 1), qlicommon.KEY_SCALE_STORAGE_ROW_ELEMENTS, 4)


def validate_public_tensor_contract(query, key, key_dequant_scale, quant_mode, layout_q, layout_k, max_seqlen_q,
                                    metadata):
    """校验布局转换后的输入，返回 K 是否按 TND 存储。"""
    if query.ndim != 3:
        raise ValueError("QLI requires N1=1..32 and logical D=128")
    if not -1 <= int(max_seqlen_q) < 2**31:
        raise ValueError("Max_seqlen_q must be in [-1, 2147483647]")
    if metadata is None:
        raise ValueError("Metadata is required; call quant_lightning_indexer_metadata before this operator")
    if int(quant_mode) != 5:
        raise ValueError("Quant_lightning_indexer supports MXFP4 quant_mode=5")
    if layout_q != "TND":
        raise ValueError("Expected a normalized TND query layout")
    if layout_k not in ("PA_BBND", "TND"):
        raise ValueError("Expected TND or PA_BBND key storage")
    if key.device.type != "npu":
        raise ValueError("Quant_lightning_indexer requires NPU q/k tensors")
    if key.dtype != torch.uint8:
        raise TypeError("Public q/k storage must be uint8 packed MXFP4")
    tnd_layout = layout_k == "TND"
    expected_rank = 3 if tnd_layout else 4
    if key.ndim != expected_rank:
        raise ValueError(f"{layout_k} key must have rank {expected_rank}, got shape {tuple(key.shape)}")
    if key.shape[-2] != qlicommon.N2 or key.shape[-1] != qlicommon.PACKED_D:
        raise ValueError(
            f"Parameter key requires one head and {qlicommon.PACKED_D} packed MXFP4 bytes per token, "
            f"got shape {tuple(key.shape)}")
    expected_k_scale = tuple(key.shape[:-1]) + (2, 2)
    if tuple(key_dequant_scale.shape) != expected_k_scale:
        raise ValueError(
            f"{layout_k} key_dequant_scale must have shape {expected_k_scale}, got {tuple(key_dequant_scale.shape)}")
    if tnd_layout:
        if key.shape[0] <= 0:
            raise ValueError("TND K must contain at least one token")
        if key.stride() != (qlicommon.PACKED_D, qlicommon.PACKED_D, 1) or key_dequant_scale.stride() != (
            4,
            4,
            2,
            1):
            raise ValueError("TND K and descale_k require packed token strides")
    if key.device != query.device or key_dequant_scale.device != query.device:
        raise ValueError("Q, k and descale_k must share an NPU device")
    return tnd_layout


def validate_metadata(metadata, device):
    invalid_type = metadata.dtype != torch.int32 or metadata.ndim != 1
    invalid_layout = (
        metadata.numel() != qlicommon.METADATA_ELEMENTS or not metadata.is_contiguous())
    if invalid_type or invalid_layout:
        raise ValueError("Metadata must be contiguous int32 [1024] in ASC LI/LD boundary format")
    if metadata.device != device:
        raise ValueError("Metadata must be on the same device as q")


def validate_query_heads(q, w, descale_q):
    if q.ndim not in (3, 4) or q.shape[-1] != qlicommon.PACKED_D:
        raise ValueError(
            f"Parameter query must have rank 3 or 4 and last dimension {qlicommon.PACKED_D}, "
            f"got shape {tuple(q.shape)}")
    if not 1 <= q.shape[-2] <= N1:
        raise ValueError(
            f"The query head count must be in [1, {N1}], got {q.shape[-2]}")
    expected_weights = tuple(q.shape[:-1])
    if tuple(w.shape) != expected_weights:
        raise ValueError(
            f"Parameter weights must have shape {expected_weights}, got {tuple(w.shape)}")
    expected_scale = (*q.shape[:-1], 2, 2)
    if tuple(descale_q.shape) != expected_scale:
        raise ValueError(
            f"Parameter query_dequant_scale must have shape {expected_scale}, got {tuple(descale_q.shape)}")
    if q.device.type != "npu" or w.device != q.device or descale_q.device != q.device:
        raise ValueError("Q, w and descale_q must share an NPU device")
    if w.dtype != torch.float32:
        raise TypeError(f"Parameter weights must be float32, got {w.dtype}")
    if q.dtype != torch.uint8 or descale_q.dtype not in (
        torch.uint8,
        torch.float8_e8m0fnu):
        raise TypeError(
            "Parameters query and query_dequant_scale require packed MXFP4 and E8M0 storage")
    if not all(tensor.is_contiguous() for tensor in (q, w, descale_q)):
        raise ValueError("Q, w and descale_q must be contiguous")
    return int(q.shape[-2])
