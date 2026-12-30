# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# fmt: off

"""QSLI 计算和 metadata 接口的输入张量与属性校验。"""

from __future__ import annotations

import torch

from .quant_sparse_lightning_indexer_common import (
    A6_METADATA_ELEMENTS,
    CANDIDATE_BLOCK_SIZE,
    CANDIDATE_CAPACITY,
    INT32_CAPACITY,
    KEY_BLOCK_BYTES,
    LOGICAL_D,
    MAX_CMP_RATIO,
    MAX_PA_BLOCK_SIZE,
    MAX_TOPK,
    MXFP4_QUANT_MODE,
    N1,
    N2,
    PACKED_BLOCK_BYTES,
    PACKED_D,
    PA_BLOCK_ALIGNMENT,
    SCALE_BLOCK_BYTES,
)


def _validate_topk(topk):
    if not 1 <= topk <= MAX_TOPK:
        raise ValueError(f"topk must be in [1, {MAX_TOPK}], got {topk}")


def _validate_mask_and_ratio(mask_mode, cmp_ratio):
    if mask_mode not in (0, 3):
        raise ValueError(f"mask_mode must be 0 or 3, got {mask_mode}")
    if not 1 <= cmp_ratio <= MAX_CMP_RATIO:
        raise ValueError(f"cmp_ratio must be in [1, {MAX_CMP_RATIO}], got {cmp_ratio}")


def _validate_cu_seqlens(layout_q, layout_k, cu_q, cu_k):
    if layout_q == "TND" and cu_q is None:
        raise ValueError("When layout_q is TND, cu_seqlens_q must be provided.")
    if layout_k == "TND" and cu_k is None:
        raise ValueError("When layout_k is TND, cu_seqlens_k must be provided.")


def _validate_bsnd_capacity(batch, length):
    if batch <= 0 or length <= 0 or batch * length >= INT32_CAPACITY:
        raise ValueError("BSND query capacity must be positive and fit int32")


def _validate_schedule_metadata(metadata, device):
    elements = A6_METADATA_ELEMENTS
    if metadata.dtype != torch.int32 or metadata.shape != (elements,) or not metadata.is_contiguous():
        raise ValueError(f"Metadata must be contiguous int32 [{elements}] in LI/LD boundary format")
    if metadata.device != device:
        raise ValueError("Metadata must be on the same device as q")


# 计算入口在 BSND 展平前检查原始张量，展平后复用 TND 和 PA 的校验。
def _validate_required_tensors(q, k, w, descale_q):
    if q is None:
        raise TypeError("q must be a Tensor, got None")
    if k is None:
        raise TypeError("k must be a Tensor, got None")
    if w is None:
        raise TypeError("w (weights) must be a Tensor, got None")
    if descale_q is None:
        raise TypeError("descale_q (Q scale) must be a Tensor, got None")


def _normalize_descale_k(descale_k):
    """融合存储允许 None 或空 uint8 张量，统一用 None 表示。"""
    if descale_k is None or descale_k.numel():
        return descale_k
    if descale_k.dtype != torch.uint8:
        raise TypeError("Empty descale_k must be uint8")
    return None


def _validate_query_heads(q, w, descale_q):
    if q.ndim not in (3, 4) or q.shape[-1] != PACKED_D:
        raise ValueError(
            f"Parameter query must have rank 3 or 4 and last dimension {PACKED_D}, got shape {tuple(q.shape)}"
        )
    if not 1 <= q.shape[-2] <= N1:
        raise ValueError(f"The query head count must be in [1, {N1}], got {q.shape[-2]}")
    expected_weights = tuple(q.shape[:-1])
    if tuple(w.shape) != expected_weights:
        raise ValueError(f"Parameter weights must have shape {expected_weights}, got {tuple(w.shape)}")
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
        torch.float8_e8m0fnu,
    ):
        raise TypeError(
            "Parameters query and query_dequant_scale require packed MXFP4 and E8M0 storage"
        )
    if not all(tensor.is_contiguous() for tensor in (q, w, descale_q)):
        raise ValueError("Q, w and descale_q must be contiguous")


def _require_candidate_length(lengths):
    if lengths is None:
        raise TypeError("candidate_block_length must be a Tensor, got None")


def _validate_compute_inputs(inputs, seq, options, metadata):
    layout_q, layout_k = options.layout_q, options.layout_k
    if layout_k not in ("PA_BBND", "TND", "BSND"):
        raise ValueError("layout_k must be PA_BBND, TND or BSND")
    if layout_q not in ("TND", "BSND") or layout_k not in (layout_q, "PA_BBND"):
        raise ValueError("Use matching Q and K layouts or a PA_BBND key")
    if inputs.candidate_block_indices is None:
        raise TypeError("candidate_block_indices must be a Tensor, got None")
    _require_candidate_length(inputs.candidate_block_length)
    _validate_cu_seqlens(layout_q, layout_k, seq.cu_seqlens_q, seq.cu_seqlens_k)
    if layout_k == "PA_BBND":
        if seq.block_table is None:
            raise ValueError("block_table must be provided for PA_BBND")
        if seq.seqused_k is None:
            raise ValueError("seqused_k must be provided for PA_BBND")
        if seq.cu_seqlens_k is not None:
            raise ValueError("PA_BBND must not supply cu_seqlens_k")
    if metadata is None:
        raise ValueError(
            "Metadata is required; call quant_sparse_lightning_indexer_metadata before this operator")
    _validate_query_heads(inputs.q, inputs.w, inputs.descale_q)
    if layout_q == "BSND":
        _validate_bsnd_inputs(inputs, seq, layout_k)


def _validate_bsnd_inputs(inputs, seq, layout_k):
    if inputs.q.ndim != 4:
        raise ValueError(f"BSND Q must have shape (B,S1,Nq,64), got {tuple(inputs.q.shape)}")
    if seq.cu_seqlens_q is not None or seq.cu_seqlens_k is not None:
        raise ValueError("BSND inputs must not supply cu_seqlens_q/k")
    batch, length = map(int, inputs.q.shape[:2])
    _validate_bsnd_capacity(batch, length)
    prefix = (batch, length, N2)
    for name, tensor, shape in (
        ("candidate_block_indices", inputs.candidate_block_indices, (*prefix, CANDIDATE_CAPACITY)),
        ("candidate_block_length", inputs.candidate_block_length, prefix),
    ):
        if tuple(tensor.shape) != shape or not tensor.is_contiguous():
            raise ValueError(f"BSND {name} must be contiguous with shape {shape}, got {tuple(tensor.shape)}")
    if seq.output_idx_offset is not None and tuple(seq.output_idx_offset.shape) != prefix:
        raise ValueError("BSND output_idx_offset must have shape (B,S1,1)")
    if layout_k == "BSND":
        _validate_bsnd_key(inputs.k, inputs.descale_k, batch)


def _validate_bsnd_key(k, scale, batch):
    width = PACKED_BLOCK_BYTES if scale is None else PACKED_D
    if k.ndim != 4 or int(k.shape[0]) != batch or tuple(k.shape[2:]) != (N2, width):
        raise ValueError(f"BSND K must have shape (B,S,1,{width}), got {tuple(k.shape)}")
    if not k.is_contiguous():
        raise ValueError("BSND K must be contiguous")
    if scale is not None:
        expected = (*k.shape[:-1], 2, 2)
        if tuple(scale.shape) != expected or not scale.is_contiguous():
            raise ValueError(
                f"BSND key_dequant_scale must be contiguous with shape {expected}, got {tuple(scale.shape)}")
    key_length = int(k.shape[1]) * (CANDIDATE_BLOCK_SIZE if scale is None else 1)
    if key_length <= 0 or batch * key_length >= INT32_CAPACITY:
        raise ValueError("BSND key capacity must be positive and fit int32")


def _validate_candidate_inputs(candidate_block_indices, candidate_block_length, query_rows):
    expected_indices = (query_rows, N2, CANDIDATE_CAPACITY)
    if tuple(candidate_block_indices.shape) != expected_indices:
        raise ValueError(
            f"Parameter candidate_block_indices must have shape {expected_indices}, "
            f"got {tuple(candidate_block_indices.shape)}")
    if candidate_block_indices.dtype != torch.int32 or candidate_block_indices.device.type != "npu":
        raise TypeError("Candidate_block_indices must be an NPU int32 tensor")
    expected_length_shape = (query_rows, N2)
    if tuple(candidate_block_length.shape) != expected_length_shape:
        raise ValueError(
            f"Parameter candidate_block_length must have shape {expected_length_shape} with one row per query token, "
            f"got {tuple(candidate_block_length.shape)}"
        )
    if (
        candidate_block_length.dtype != torch.int32
        or candidate_block_length.device.type != "npu"
        or not candidate_block_length.is_contiguous()
    ):
        raise ValueError("Candidate_block_length must be contiguous NPU int32 (T1,1)")


def _validate_on_device(tensor, name, device):
    if tensor.device != device or not tensor.is_contiguous():
        raise ValueError(
            f"Parameter {name} must be contiguous on the input NPU device {device}, "
            f"got device {tensor.device}, contiguous={tensor.is_contiguous()}")


def _validate_normalized_inputs(inputs, seq, options):
    q = inputs.q
    indices, lengths = inputs.candidate_block_indices, inputs.candidate_block_length
    if q.ndim != 3:
        raise ValueError(f"TND query must have shape (T1,Nq,{PACKED_D}), got {tuple(q.shape)}")
    if int(options.quant_mode) != MXFP4_QUANT_MODE:
        raise ValueError(f"QSLI supports MXFP4 quant_mode={MXFP4_QUANT_MODE}")
    if int(options.candidate_block_size) != CANDIDATE_BLOCK_SIZE:
        raise ValueError(f"Candidate_block_size must be {CANDIDATE_BLOCK_SIZE}")
    _validate_topk(int(options.topk))
    _validate_mask_and_ratio(int(options.mask_mode), int(options.cmp_ratio))
    if not -1 <= int(options.max_seqlen_q) < INT32_CAPACITY:
        raise ValueError(f"Max_seqlen_q must be in [-1, {INT32_CAPACITY - 1}]")
    rows = int(q.shape[0])
    _validate_candidate_inputs(indices, lengths, rows)
    for name, tensor in (("candidate_block_indices", indices), ("candidate_block_length", lengths),
                         ("block_table", seq.block_table), ("output_idx_offset", seq.output_idx_offset)):
        if tensor is not None:
            _validate_on_device(tensor, name, q.device)
    offset = seq.output_idx_offset
    if offset is not None and (offset.dtype != torch.int32 or tuple(offset.shape) != (rows, N2)):
        raise ValueError("output_idx_offset must be int32 with shape (T1,1)")


def _validate_key_storage(inputs):
    k, scale = inputs.k, inputs.descale_k
    if k.device != inputs.q.device or k.dtype != torch.uint8:
        raise TypeError("K must use uint8 storage on the query device")
    if k.ndim != 3 or k.shape[0] <= 0 or inputs.q.shape[0] <= 0:
        raise ValueError(
            f"K must have rank 3 with positive K and query capacities, "
            f"got key shape {tuple(k.shape)} and query shape {tuple(inputs.q.shape)}")
    if scale is not None:
        if scale.device != k.device or scale.dtype not in (torch.uint8, torch.float8_e8m0fnu):
            raise TypeError("descale_k must use E8M0 or uint8 on the query device")


def _validate_pa_dim0_stride(tensor: torch.Tensor, name: str) -> None:
    """校验 PA 内部轴连续，允许第 0 轴 stride 包含 padding。"""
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


def _validate_pa_key(k, scale):
    width = PACKED_BLOCK_BYTES if scale is None else KEY_BLOCK_BYTES
    if k.shape[2] != width:
        detail = ""
        if scale is None:
            detail = f" Each group packs {KEY_BLOCK_BYTES} key bytes and {SCALE_BLOCK_BYTES} scale bytes."
        raise ValueError(
            f"PA_BBND key must have shape (block_num, block_size/8, {width}), got {tuple(k.shape)}.{detail}")
    page_size = int(k.shape[1]) * CANDIDATE_BLOCK_SIZE
    if not 0 < page_size <= MAX_PA_BLOCK_SIZE or page_size % PA_BLOCK_ALIGNMENT:
        raise ValueError(f"PA block_size must be a multiple of {PA_BLOCK_ALIGNMENT} in (0, {MAX_PA_BLOCK_SIZE}]")
    _validate_pa_dim0_stride(k, "k")
    if scale is not None:
        expected = (*k.shape[:2], SCALE_BLOCK_BYTES)
        if tuple(scale.shape) != expected:
            raise ValueError(f"PA key_dequant_scale must have shape {expected}, got {tuple(scale.shape)}")
        _validate_pa_dim0_stride(scale, "descale_k")
    return page_size


def _validate_pa_sequences(device, seq, options, fixed_batch, page_size):
    """分页输入从 Q 推导批次，由页表宽度和页大小得到每条序列的逻辑 K 容量。"""
    batch = _query_batch(seq.cu_seqlens_q, device, fixed_batch)
    if seq.seqused_q is not None:
        _validate_sequence(seq.seqused_q, "seqused_q", device, batch)
    table = seq.block_table
    invalid_shape = table.ndim != 2 or int(table.shape[0]) != batch or int(table.shape[1]) <= 0
    if invalid_shape or table.dtype != torch.int32:
        raise ValueError(
            f"Parameter block_table must be a nonempty int32 tensor with shape ({batch}, max_blocks), "
            f"got shape {tuple(table.shape)} and dtype {table.dtype}")
    _validate_sequence(seq.seqused_k, "seqused_k", device, batch)
    _validate_residual(seq.cmp_residual_k, device, batch, options.mask_mode, options.cmp_ratio)
    return batch, int(table.shape[1]) * page_size


def _validate_tnd_key(k, scale, block_table):
    if block_table is not None:
        raise ValueError("block_table must be None for continuous K")
    width = PACKED_BLOCK_BYTES if scale is None else PACKED_D
    if tuple(k.shape[1:]) != (N2, width):
        raise ValueError(f"TND key must have shape (T2,1,{width}) with T1/T2>0, got {tuple(k.shape)}")
    if not k.is_contiguous():
        raise ValueError("TND K must be contiguous")
    if scale is not None:
        expected = (k.shape[0], N2, 2, 2)
        if tuple(scale.shape) != expected:
            raise ValueError(f"TND key_dequant_scale must have shape {expected}, got {tuple(scale.shape)}")
        if not scale.is_contiguous():
            raise ValueError("TND descale_k must be contiguous")


def _validate_sequence(tensor, name, device, count=None):
    if tensor is None:
        raise ValueError(
            f"Parameter {name} must be a one-dimensional int32 tensor, got None"
        )
    if tensor.dtype != torch.int32 or tensor.ndim != 1:
        raise ValueError(
            f"Parameter {name} must be a one-dimensional int32 tensor, "
            f"got shape {tuple(tensor.shape)} and dtype {tensor.dtype}"
        )
    _validate_on_device(tensor, name, device)
    if count is not None and tensor.numel() != count:
        raise ValueError(
            f"Parameter {name} must have {count} entries, got {tensor.numel()}"
        )


def _query_batch(cu_q, device, fixed_batch):
    if fixed_batch is not None:
        return fixed_batch
    _validate_sequence(cu_q, "cu_seqlens_q", device)
    if cu_q.numel() < 2:
        raise ValueError("Cu_seqlens_q must contain at least two boundaries")
    return cu_q.numel() - 1


def _validate_tnd_sequences(device, cu_q, cu_k, used_q, used_k, fixed_batch):
    batch = _query_batch(cu_q, device, fixed_batch)
    if fixed_batch is None:
        _validate_sequence(cu_k, "cu_seqlens_k", device, batch + 1)
    for name, tensor in (("seqused_q", used_q), ("seqused_k", used_k)):
        if tensor is not None:
            _validate_sequence(tensor, name, device, batch)
    return batch


def _validate_residual(residual, device, batch, mask_mode, cmp_ratio):
    if int(mask_mode) == 3 and int(cmp_ratio) != 1:
        _validate_sequence(residual, "cmp_residual_k", device, batch)
    elif residual is not None:
        raise ValueError("Parameter cmp_residual_k must be None unless mask_mode=3 and cmp_ratio!=1")


def _validate_key(inputs, seq, options, fixed_batch):
    """返回实际批次和 K 容量。连续融合 K 的形状以候选块为单位。"""
    k, scale = inputs.k, inputs.descale_k
    _validate_key_storage(inputs)
    if options.layout_k == "PA_BBND":
        page_size = _validate_pa_key(k, scale)
        return _validate_pa_sequences(inputs.q.device, seq, options, fixed_batch, page_size)
    _validate_tnd_key(k, scale, seq.block_table)
    batch = _validate_tnd_sequences(inputs.q.device, seq.cu_seqlens_q, seq.cu_seqlens_k,
                                    seq.seqused_q, seq.seqused_k, fixed_batch)
    _validate_residual(seq.cmp_residual_k, inputs.q.device, batch, options.mask_mode, options.cmp_ratio)
    capacity = int(k.shape[0]) // (fixed_batch or 1)
    if scale is None:
        capacity *= CANDIDATE_BLOCK_SIZE
    return batch, capacity


# metadata 可从 Torch 或 DSL 独立调用，不依赖计算入口先做校验。
def _validate_metadata_inputs(seq, options):
    if options.layout_k == "PA_BBND":
        if seq.seqused_k is None:
            raise ValueError("PA_BBND metadata requires seqused_k")
        if seq.cu_seqlens_k is not None:
            raise ValueError("PA_BBND must not supply cu_seqlens_k")
        if options.mask_mode == 3 and options.cmp_ratio != 1 and seq.cmp_residual_k is None:
            raise ValueError("Cmp_residual_k is required for causal compressed K")
    _validate_cu_seqlens(options.layout_q, options.layout_k, seq.cu_seqlens_q, seq.cu_seqlens_k)
    if not 1 <= int(options.num_heads_q) <= N1 or (options.num_heads_k, options.head_dim) != (N2, LOGICAL_D):
        raise ValueError(f"QSLI metadata requires N1=1..{N1}, N2={N2} and logical D={LOGICAL_D}")
    _require_candidate_length(seq.candidate_block_length)
    if options.layout_q == "BSND":
        _validate_bsnd_metadata(seq, options)


def _validate_bsnd_metadata(seq, options):
    if options.layout_k not in ("PA_BBND", "BSND"):
        raise ValueError("BSND Q requires PA_BBND or BSND K")
    if seq.cu_seqlens_q is not None or seq.cu_seqlens_k is not None:
        raise ValueError("BSND metadata must not supply cu_seqlens_q/k")
    lengths = seq.candidate_block_length
    if lengths.ndim != 3 or lengths.shape[2] != N2:
        raise ValueError("BSND candidate_block_length must have shape (B,S1,1)")
    batch, length = map(int, lengths.shape[:2])
    _validate_bsnd_capacity(batch, length)
    if options.batch_size is not None and int(options.batch_size) != batch:
        raise ValueError("Batch_size disagrees with BSND candidate lengths")
    if options.layout_k == "BSND":
        if int(options.max_seqlen_k) <= 0 or batch * int(options.max_seqlen_k) >= INT32_CAPACITY:
            raise ValueError("BSND metadata requires positive physical max_seqlen_k fitting int32")


def _validate_tnd_metadata(seq, options, fixed_batch):
    if options.batch_size is not None:
        raise ValueError("TND metadata infers batch from cu arrays; batch_size must be None")
    if int(options.quant_mode) != MXFP4_QUANT_MODE or options.candidate_block_size != CANDIDATE_BLOCK_SIZE:
        raise ValueError(f"TND QSLI requires Nq=1..{N1}, Nk={N2}, D={LOGICAL_D}, "
                         f"MXFP4 quant_mode={MXFP4_QUANT_MODE}, block size={CANDIDATE_BLOCK_SIZE}")
    if options.layout_q != "TND" or int(options.max_seqlen_q) < -1 or int(options.max_seqlen_k) < -1:
        raise ValueError("Invalid TND layout or maximum sequence length")
    lengths = seq.candidate_block_length
    invalid_shape = lengths.ndim != 2 or lengths.shape[1] != N2 or lengths.shape[0] <= 0
    invalid_storage = lengths.dtype != torch.int32 or lengths.device.type != "npu"
    if invalid_shape or invalid_storage or not lengths.is_contiguous():
        raise ValueError("Candidate_block_length must be contiguous NPU int32 (T1,1), T1>0")
    batch = _validate_tnd_sequences(lengths.device, seq.cu_seqlens_q, seq.cu_seqlens_k,
                                    seq.seqused_q, seq.seqused_k, fixed_batch)
    _validate_mask_and_ratio(int(options.mask_mode), int(options.cmp_ratio))
    _validate_topk(int(options.topk))
    _validate_residual(seq.cmp_residual_k, lengths.device, batch, options.mask_mode, options.cmp_ratio)
    return batch


def _validate_pa_metadata_sequences(seq, batch_size):
    sequences = (("cu_seqlens_q", seq.cu_seqlens_q), ("seqused_q", seq.seqused_q),
                 ("seqused_k", seq.seqused_k), ("cmp_residual_k", seq.cmp_residual_k))
    tensors = [(name, tensor) for name, tensor in sequences if tensor is not None]
    # PA 必传 seqused_k，TND 输入还会提供 cu_seqlens_q。
    device = tensors[0][1].device
    if device.type != "npu":
        raise ValueError(f"Parameter {tensors[0][0]} must be on NPU, got {device}")
    for name, tensor in tensors:
        invalid_dtype_or_rank = tensor.dtype != torch.int32 or tensor.ndim != 1
        if invalid_dtype_or_rank or tensor.device != device or not tensor.is_contiguous():
            raise ValueError(
                f"Parameter {name} must be a contiguous 1-D int32 tensor on {device}, "
                f"got shape {tuple(tensor.shape)}, dtype {tensor.dtype}, "
                f"device {tensor.device}, contiguous={tensor.is_contiguous()}")
    batch = seq.cu_seqlens_q.numel() - 1 if seq.cu_seqlens_q is not None else batch_size
    if batch <= 0 or (batch_size is not None and batch_size != batch):
        raise ValueError("Batch_size disagrees with sequence input shapes")
    for name, tensor in sequences[1:]:
        if tensor is not None and tensor.numel() != batch:
            raise ValueError(f"Parameter {name} must have {batch} entries, got {tensor.numel()}")
    return device, batch


def _validate_pa_metadata(seq, options, fixed_batch):
    if int(options.quant_mode) != MXFP4_QUANT_MODE or options.candidate_block_size != CANDIDATE_BLOCK_SIZE:
        raise ValueError(f"QSLI requires MXFP4 quant_mode={MXFP4_QUANT_MODE}, "
                         f"candidate block size={CANDIDATE_BLOCK_SIZE}")
    if options.layout_q != "TND" or options.layout_k != "PA_BBND":
        raise ValueError("Metadata supports TND queries and PA_BBND keys")
    _validate_mask_and_ratio(options.mask_mode, options.cmp_ratio)
    _validate_topk(options.topk)
    device, batch = _validate_pa_metadata_sequences(seq, fixed_batch or options.batch_size)
    max_q, max_k = int(options.max_seqlen_q), int(options.max_seqlen_k)
    if max_q == 0 or max_q < -1 or max_k < -1:
        raise ValueError("Invalid maximum sequence length")
    lengths = seq.candidate_block_length
    invalid_storage = lengths.dtype != torch.int32 or lengths.ndim not in (1, 2)
    if invalid_storage or lengths.numel() == 0 or not lengths.is_contiguous():
        raise ValueError("Candidate_block_length must be contiguous int32 [T] or [T,1], T>0")
    if lengths.ndim == 2 and lengths.shape[1] != N2:
        raise ValueError("Candidate_block_length must have one KV head")
    if lengths.device != device:
        raise ValueError("Candidate lengths and sequence lengths must share a device")
    if seq.cmp_residual_k is not None and (options.mask_mode != 3 or options.cmp_ratio == 1):
        raise ValueError("Parameter cmp_residual_k must be None unless mask_mode=3 and cmp_ratio!=1")
    return batch
