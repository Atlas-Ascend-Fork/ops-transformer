# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# fmt: off

"""Fused QSLI MXFP4 with metadata-selected LD/no-LD scheduling.

Packed K and E8M0 scales pass through a private GM ring before Cube computes
QK. FIXP sends a full tile to the paired AIV. Its score keys stay in UB.
LD partials are merged in the same kernel after the cross-core barrier.
No-LD records write directly to public outputs.
"""

from __future__ import annotations

__all__ = ["quant_sparse_lightning_indexer"]

import os
from typing import NamedTuple, Optional
import torch
import cannbotdsl as cbd

from .impl.quant_sparse_lightning_indexer_common import (
    A6_MAX_CUBE_WORKERS,
    A6_METADATA_ELEMENTS,
    CANDIDATE_BLOCK_SIZE,
    CANDIDATE_CAPACITY,
    MAX_PA_BLOCK_SIZE,
    MAX_PARTIALS_PER_WORKER,
    METADATA_FIELDS,
    N2,
    PACKED_BLOCK_BYTES,
    PACKED_D,
    PA_BLOCK_ALIGNMENT,
    STAGING_DEPTH,
    TILE_N,
    uses_a6_qsli_layout,)

from .impl.quant_sparse_lightning_indexer_checks import (
    PaGeometry,
    PaOptions,
    PaSequences,
    validate_candidate_inputs,
    validate_compute_attributes,
    validate_pa_dim0_stride,
    validate_pa_sequences,
    validate_query_auxiliary,
    validate_query_heads,
    validate_tnd_geometry,)

from .impl.quant_sparse_lightning_indexer_kernel import compile_pa_kernel, compile_tnd_kernel


class _ComputeInputs(NamedTuple):
    q: object
    k: object
    w: object
    descale_q: object
    candidate_block_indices: object
    candidate_block_length: object
    cu_seqlens_q: object


class _ComputeSequences(NamedTuple):
    cu_seqlens_k: object
    seqused_q: object
    seqused_k: object
    cmp_residual_k: object
    block_table: object
    output_idx_offset: object
    metadata: object
    descale_k: object


class _ComputeOptions(NamedTuple):
    topk: object
    candidate_block_size: object
    quant_mode: object
    max_seqlen_q: object
    mask_mode: object
    cmp_ratio: object
    layout_q: object
    layout_k: object
    return_value: object


def _batch_consistency_enabled():
    """Use the framework's batch-consistency level without changing global settings."""
    try:
        import torch_npu

        return int(torch_npu.npu._get_deterministic_level()) == 3
    except (AttributeError, ImportError):
        return False


def _prepare_schedule(metadata, q):
    if not uses_a6_qsli_layout():
        raise RuntimeError("QSLI CV1:1 requires an A6 target")
    elements = A6_METADATA_ELEMENTS
    if metadata.dtype != torch.int32 or metadata.shape != (elements,) or not metadata.is_contiguous():
        raise ValueError(f"Metadata must be contiguous int32 [{elements}] in LI/LD boundary format")
    if metadata.device != q.device:
        raise ValueError("Metadata must be on the same device as q")
    stream = torch.npu.current_stream(q.device.index)
    platform = cbd.get_platform_info(stream=stream)
    worker_count = int(platform.cube_core_num)
    worker_limit = A6_MAX_CUBE_WORKERS
    if not 1 <= worker_count <= worker_limit:
        raise RuntimeError(
            f"Unsupported Cube core count {worker_count}; LI metadata supports 1..{worker_limit}")
    if int(platform.vector_core_num) != worker_count:
        raise RuntimeError("A6 QSLI requires one Vector core per Cube core")
    return metadata.view(-1, METADATA_FIELDS), worker_count


def _allocate_workspace(worker_count, topk, q, w):
    staging_workers = A6_MAX_CUBE_WORKERS
    sparse_indices = torch.empty(
        (worker_count * MAX_PARTIALS_PER_WORKER, N2, int(topk)), dtype=torch.int32, device=q.device)
    sparse_values = torch.empty(
        (worker_count * MAX_PARTIALS_PER_WORKER, N2, int(topk)), dtype=torch.bfloat16, device=w.device)
    staging_key = torch.empty(
        (staging_workers * STAGING_DEPTH * TILE_N, PACKED_D), dtype=q.dtype, device=q.device)
    staging_scale = torch.empty(
        (staging_workers * STAGING_DEPTH * TILE_N, 4), dtype=q.dtype, device=q.device)
    return sparse_indices, sparse_values, staging_key, staging_scale


def quant_sparse_lightning_indexer(q: torch.Tensor, k: torch.Tensor, w: torch.Tensor, descale_q: torch.Tensor,
                                   candidate_block_indices: torch.Tensor, candidate_block_length: torch.Tensor,
                                   cu_seqlens_q: Optional[torch.Tensor] = None,
                                   cu_seqlens_k: Optional[torch.Tensor] = None,
                                   seqused_q: Optional[torch.Tensor] = None,
                                   seqused_k: Optional[torch.Tensor] = None,
                                   cmp_residual_k: Optional[torch.Tensor] = None,
                                   block_table: Optional[torch.Tensor] = None,
                                   output_idx_offset: Optional[torch.Tensor] = None,
                                   metadata: Optional[torch.Tensor] = None, *,
                                   descale_k: Optional[torch.Tensor] = None, topk: int, candidate_block_size: int,
                                   quant_mode: int, max_seqlen_q: int = -1, mask_mode: int = 0, cmp_ratio: int = 1,
                                   layout_q: str = "TND", layout_k: str = "TND",
                                   return_value: bool = False) -> tuple[torch.Tensor, ...]:
    """Run fused QSLI without a Host-built scheduling metadata table.

    ``candidate_block_length[t, 0]`` is the exact number of valid leading
    entries in ``candidate_block_indices[t, 0]`` and must be in ``[0, 2048]``.
    Every entry in that prefix is a logical eight-token block id valid for the
    row's batch; the suffix is ignored.  These value constraints are consumed
    as the device-side contract so Host does not copy candidates or lengths
    back to CPU.  ``metadata`` must supply reusable device-produced S2 shard records.
    """
    if q is None:
        raise TypeError("q must be a Tensor, got None")
    if k is None:
        raise TypeError("k must be a Tensor, got None")
    if w is None:
        raise TypeError("w (weights) must be a Tensor, got None")
    if descale_q is None:
        raise TypeError("descale_q (Q scale) must be a Tensor, got None")
    if layout_k != "PA_BBND" and descale_k is None:
        raise TypeError("descale_k (K scale) must be a Tensor, got None")
    if candidate_block_indices is None:
        raise TypeError("candidate_block_indices must be a Tensor, got None")
    if candidate_block_length is None:
        raise TypeError("candidate_block_length must be a Tensor, got None")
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

    if metadata is None:
        raise ValueError(
            "Metadata is required; call quant_sparse_lightning_indexer_metadata before this operator")
    query_heads = validate_query_heads(q, w, descale_q)
    fixed_batch = None
    output_prefix = tuple(q.shape[:-2])
    if layout_q == "BSND":
        if q.ndim != 4 or tuple(q.shape[2:]) != (query_heads, PACKED_D):
            raise ValueError("BSND Q must have shape (B,S1,Nq,64)")
        if layout_k not in ("PA_BBND", "BSND"):
            raise ValueError("BSND Q requires PA_BBND or BSND K")
        if cu_seqlens_q is not None or cu_seqlens_k is not None:
            raise ValueError("BSND inputs must not supply cu_seqlens_q/k")
        batch_size, query_length = map(int, q.shape[:2])
        if batch_size <= 0 or query_length <= 0 or batch_size * query_length >= 2**31:
            raise ValueError("BSND query capacity must be positive and fit int32")
        for name, tensor, shape in (
            ("q", q, (batch_size, query_length, query_heads, PACKED_D)),
            ("w", w, (batch_size, query_length, query_heads)),
            ("descale_q", descale_q, (batch_size, query_length, query_heads, 2, 2)),
            (
                "candidate_block_indices",
                candidate_block_indices,
                (batch_size, query_length, 1, CANDIDATE_CAPACITY),),
            ("candidate_block_length", candidate_block_length, (batch_size, query_length, 1)),):
            if tensor is None or tuple(tensor.shape) != shape or not tensor.is_contiguous():
                raise ValueError(f"BSND {name} must be contiguous with shape {shape}")
        q = q.view(-1, query_heads, PACKED_D)
        w = w.view(-1, query_heads)
        descale_q = descale_q.view(-1, query_heads, 2, 2)
        candidate_block_indices = candidate_block_indices.view(-1, 1, CANDIDATE_CAPACITY)
        candidate_block_length = candidate_block_length.view(-1, 1)
        fixed_batch = batch_size
        if output_idx_offset is not None:
            if tuple(output_idx_offset.shape) != (batch_size, query_length, 1):
                raise ValueError("BSND output_idx_offset must have shape (B,S1,1)")
            output_idx_offset = output_idx_offset.view(-1, 1)
        if int(max_seqlen_q) == -1:
            max_seqlen_q = query_length
        if layout_k == "BSND":
            if k.ndim != 4 or int(k.shape[0]) != batch_size or tuple(k.shape[2:]) != (1, PACKED_D):
                raise ValueError("BSND K must have shape (B,S2,1,64)")
            if descale_k is None or tuple(descale_k.shape) != (*k.shape[:-1], 2, 2):
                raise ValueError("BSND descale_k must have shape (B,S2,1,2,2)")
            if not k.is_contiguous() or not descale_k.is_contiguous():
                raise ValueError("BSND K and descale_k must be contiguous")
            key_length = int(k.shape[1])
            if key_length <= 0 or batch_size * key_length >= 2**31:
                raise ValueError("BSND key capacity must be positive and fit int32")
            k = k.view(-1, 1, PACKED_D)
            descale_k = descale_k.view(-1, 1, 2, 2)
            layout_k = "TND"
        layout_q = "TND"
    run = _run_tnd if layout_k == "TND" else _run_pa
    result = run(
        _ComputeInputs(q=q, k=k, w=w, descale_q=descale_q, candidate_block_indices=candidate_block_indices,
                       candidate_block_length=candidate_block_length, cu_seqlens_q=cu_seqlens_q),
        _ComputeSequences(cu_seqlens_k=cu_seqlens_k, seqused_q=seqused_q, seqused_k=seqused_k,
                          cmp_residual_k=cmp_residual_k, block_table=block_table,
                          output_idx_offset=output_idx_offset, metadata=metadata, descale_k=descale_k),
        _ComputeOptions(topk=topk, candidate_block_size=candidate_block_size, quant_mode=quant_mode,
                        max_seqlen_q=max_seqlen_q, mask_mode=mask_mode, cmp_ratio=cmp_ratio, layout_q=layout_q,
                        layout_k=layout_k, return_value=return_value),
        query_heads, fixed_batch)
    if len(output_prefix) == 1:
        return result
    return tuple(
        value.view(*output_prefix, 1, int(topk)) if value.numel() else value for value in result)


def _run_pa(inputs, sequences, options, query_heads, fixed_batch):
    """按分页 K 的地址和步长启动 QSLI。"""
    (q, k, w, descale_q, candidate_block_indices, candidate_block_length, cu_seqlens_q) = inputs
    (
        cu_seqlens_k,
        seqused_q,
        seqused_k,
        cmp_residual_k,
        block_table,
        output_idx_offset,
        metadata,
        descale_k,) = sequences
    (
        topk,
        candidate_block_size,
        quant_mode,
        max_seqlen_q,
        mask_mode,
        cmp_ratio,
        layout_q,
        layout_k,
        return_value,) = options
    if int(quant_mode) != 5:
        raise ValueError("QSLI supports MXFP4 quant_mode=5")
    if layout_q != "TND" or layout_k != "PA_BBND":
        raise ValueError("Current QSLI layouts must be TND and PA_BBND")
    if descale_k is not None:
        raise ValueError("Descale_k is only supported with TND K; PA_BBND stores scales in packed k")
    if q.device.type != "npu" or k.device.type != "npu":
        raise ValueError("Quant_sparse_lightning_indexer requires NPU q/k tensors")
    if q.dtype != torch.uint8 or k.dtype != torch.uint8:
        raise TypeError("Q/k storage must be uint8 packed MXFP4")
    if q.ndim != 3 or tuple(q.shape[1:]) != (query_heads, PACKED_D):
        raise ValueError("Q must have shape (T1,Nq,64)")
    if k.ndim != 3 or int(k.shape[2]) != PACKED_BLOCK_BYTES:
        raise ValueError(
            "K must have shape (block_num,block_size/8,544), each block K[512] followed by scale[32]")
    pa_block_size = int(k.shape[1]) * CANDIDATE_BLOCK_SIZE
    if (
        pa_block_size <= 0
        or pa_block_size > MAX_PA_BLOCK_SIZE
        or pa_block_size % PA_BLOCK_ALIGNMENT != 0):
        raise ValueError("PA block_size must be a multiple of 16 in (0, 1024]")
    query_rows = int(q.shape[0])
    physical_k_blocks = int(k.shape[0])
    if query_rows <= 0 or physical_k_blocks <= 0:
        raise ValueError("T1 and the physical K block count must be positive")
    validate_pa_dim0_stride(k, "k")

    validate_query_auxiliary(w, descale_q, query_rows, query_heads)

    validate_compute_attributes(candidate_block_size, topk, mask_mode, cmp_ratio, max_seqlen_q)

    validate_candidate_inputs(candidate_block_indices, candidate_block_length, query_rows)
    for name, tensor in (
        ("q", q),
        ("k", k),
        ("w", w),
        ("descale_q", descale_q),
        ("candidate_block_indices", candidate_block_indices),
        ("candidate_block_length", candidate_block_length),
        ("cu_seqlens_q", cu_seqlens_q),
        ("seqused_q", seqused_q),
        ("seqused_k", seqused_k),
        ("cmp_residual_k", cmp_residual_k),
        ("block_table", block_table),
        ("output_idx_offset", output_idx_offset),):
        if tensor is not None:
            if tensor.device != q.device:
                raise ValueError(f"{name} must share q's device")
            if name != "k" and not tensor.is_contiguous():
                raise ValueError(f"{name} must be contiguous")
    candidate_length_2d = candidate_block_length.reshape(query_rows, N2)

    batch, logical_k_capacity = validate_pa_sequences(
        PaSequences(cu_seqlens_q=cu_seqlens_q, seqused_q=seqused_q, seqused_k=seqused_k,
                    cmp_residual_k=cmp_residual_k, block_table=block_table, output_idx_offset=output_idx_offset),
        PaGeometry(query_rows=query_rows, pa_block_size=pa_block_size),
        PaOptions(mask_mode=mask_mode, cmp_ratio=cmp_ratio), fixed_batch)

    # Static capacity supplies the rolled loop bound; dynamic lengths and
    # candidate prefixes are consumed in the kernel and never copied to CPU.
    # Compile the candidate-capacity workspace once.  ``logical_k_capacity``
    # remains a runtime scalar used by masking and position mapping, so S2 and
    # PA/block-table shapes no longer create shape-specialized binaries.
    # Streaming-merge workspace capacity; actual shard boundaries come from metadata.
    metadata, worker_count = _prepare_schedule(metadata, q)
    sparse_indices, sparse_values, staging_key, staging_scale = _allocate_workspace(
        worker_count, topk, q, w)

    # Optional inputs use an existing int32 tensor as an ABI placeholder.
    # Zero-length dynamic axes guard every dummy access at runtime.
    int32_dummy = candidate_length_2d
    cu_npu = cu_seqlens_q if cu_seqlens_q is not None else int32_dummy.reshape(-1)[:0]
    seqused_q_npu = seqused_q if seqused_q is not None else int32_dummy.reshape(-1)[:0]
    block_table_npu = block_table if block_table is not None else int32_dummy[:0]
    seqused_k_npu = seqused_k if seqused_k is not None else int32_dummy.reshape(-1)[:0]
    residual_npu = cmp_residual_k if cmp_residual_k is not None else int32_dummy.reshape(-1)[:0]
    offset_npu = output_idx_offset if output_idx_offset is not None else int32_dummy[:0]

    final_sparse_indices = torch.empty((query_rows, N2, int(topk)), dtype=torch.int32, device=q.device)
    final_sparse_values = torch.empty((query_rows, N2, int(topk)), dtype=torch.bfloat16, device=q.device)
    blocks_per_page = int(k.shape[1])
    page_reciprocal = ((1 << 32) + blocks_per_page - 1) // blocks_per_page
    profile_values = final_sparse_values if return_value else final_sparse_values[:0]
    key_storage_bytes = (int(k.shape[0]) - 1) * int(k.stride(0)) + int(k.shape[1]) * PACKED_BLOCK_BYTES
    program = compile_cached("PA_BBND", _topk_capacity(int(topk)), CANDIDATE_CAPACITY)
    program(q, k,
            torch.as_strided(k, (key_storage_bytes,), (1,)),
            w, descale_q.view(torch.float8_e8m0fnu), candidate_block_indices, candidate_length_2d, cu_npu,
            seqused_q_npu, block_table_npu, seqused_k_npu, residual_npu, int(cmp_ratio), int(mask_mode),
            page_reciprocal, offset_npu, staging_key, staging_key.view(torch.int8), staging_scale,
            staging_scale.reshape(-1, 2, 2).view(torch.float8_e8m0fnu), sparse_indices.data_ptr(),
            sparse_values.data_ptr(), worker_count, query_rows, batch, logical_k_capacity, metadata,
            final_sparse_indices, final_sparse_values, int(return_value),
            0 if output_idx_offset is None else output_idx_offset.data_ptr(), int(_batch_consistency_enabled()),
            profile_values)
    return (final_sparse_indices, profile_values if return_value else profile_values.reshape(-1))


def _run_tnd(inputs, sequences, options, query_heads, fixed_batch) -> tuple[torch.Tensor, ...]:
    """按连续 K 序列启动 QSLI。"""
    (q, k, w, descale_q, candidate_block_indices, candidate_block_length, cu_seqlens_q) = inputs
    (
        cu_seqlens_k,
        seqused_q,
        seqused_k,
        cmp_residual_k,
        block_table,
        output_idx_offset,
        metadata,
        descale_k,) = sequences
    (
        topk,
        candidate_block_size,
        quant_mode,
        max_seqlen_q,
        mask_mode,
        cmp_ratio,
        layout_q,
        layout_k,
        return_value,) = options
    if int(quant_mode) != 5:
        raise ValueError("QSLI supports MXFP4 quant_mode=5")
    if layout_q != "TND" or layout_k != "TND":
        raise ValueError("TND path requires TND Q and K")
    if block_table is not None:
        raise ValueError("Block_table must be None for TND K")
    if q.device.type != "npu" or k.device.type != "npu":
        raise ValueError("Quant_sparse_lightning_indexer requires NPU q/k tensors")
    if q.dtype != torch.uint8 or k.dtype != torch.uint8:
        raise TypeError("Q/k storage must be uint8 packed MXFP4")
    if q.ndim != 3 or tuple(q.shape[1:]) != (query_heads, PACKED_D):
        raise ValueError("Q must have shape (T1,Nq,64)")
    query_rows = int(q.shape[0])
    invalid_input = query_rows <= 0 or k.ndim != 3 or tuple(k.shape[1:]) != (1, PACKED_D)
    if invalid_input or k.shape[0] <= 0:
        raise ValueError("TND k must have shape (T2,1,64), T1/T2>0")
    if descale_k is None or tuple(descale_k.shape) != (k.shape[0], 1, 2, 2):
        raise ValueError("Descale_k is required with shape (T2,1,2,2)")
    if descale_k.dtype not in (torch.uint8, torch.float8_e8m0fnu):
        raise TypeError("Descale_k must contain E8M0 or uint8 bits")
    if not k.is_contiguous() or not descale_k.is_contiguous():
        raise ValueError("TND K and descale_k must be contiguous")
    logical_k_capacity = int(k.shape[0]) // (fixed_batch or 1)
    for name, tensor in (
        ("q", q),
        ("w", w),
        ("descale_q", descale_q),
        ("candidate_block_indices", candidate_block_indices),):
        if tensor is None or not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
    for name, tensor in (
        ("k", k),
        ("w", w),
        ("descale_q", descale_q),
        ("descale_k", descale_k),
        ("candidate_block_indices", candidate_block_indices),
        ("candidate_block_length", candidate_block_length),):
        if tensor.device != q.device:
            raise ValueError(f"{name} must share q's device")

    validate_query_auxiliary(w, descale_q, query_rows, query_heads)

    validate_compute_attributes(candidate_block_size, topk, mask_mode, cmp_ratio, max_seqlen_q)

    validate_candidate_inputs(candidate_block_indices, candidate_block_length, query_rows)
    candidate_length_2d = candidate_block_length.reshape(query_rows, N2)

    batch = validate_tnd_geometry(candidate_block_length, cu_seqlens_q, cu_seqlens_k, seqused_q, seqused_k,
                                  cmp_residual_k, topk=topk, mask_mode=mask_mode, cmp_ratio=cmp_ratio,
                                  fixed_batch=fixed_batch)
    if output_idx_offset is not None:
        invalid_input = (
            tuple(output_idx_offset.shape) != (query_rows, N2)
            or output_idx_offset.dtype != torch.int32
            or output_idx_offset.device != q.device)
        if invalid_input or not output_idx_offset.is_contiguous():
            raise ValueError("Output_idx_offset must be contiguous int32 (T1,1) on q's device")

    # Static capacity supplies the rolled loop bound; dynamic lengths and
    # candidate prefixes are consumed in the kernel and never copied to CPU.
    # Compile the candidate-capacity workspace once.  ``logical_k_capacity``
    # is overridden by the per-batch effective used_k in TND.

    metadata, worker_count = _prepare_schedule(metadata, q)
    sparse_indices, sparse_values, staging_key, staging_scale = _allocate_workspace(
        worker_count, topk, q, w)

    # Optional inputs use an existing int32 tensor as an ABI placeholder.
    # Zero-length dynamic axes guard every dummy access at runtime.
    int32_dummy = candidate_length_2d
    cu_npu = cu_seqlens_q if cu_seqlens_q is not None else int32_dummy.reshape(-1)[:0]
    seqused_q_npu = seqused_q if seqused_q is not None else int32_dummy.reshape(-1)[:0]
    seqused_k_npu = seqused_k if seqused_k is not None else int32_dummy.reshape(-1)[:0]
    residual_npu = cmp_residual_k if cmp_residual_k is not None else int32_dummy.reshape(-1)[:0]
    offset_npu = output_idx_offset if output_idx_offset is not None else int32_dummy[:0]

    # LI initializes every row, including empty rows. LD writes merged rows.
    final_sparse_indices = torch.empty((query_rows, N2, int(topk)), dtype=torch.int32, device=q.device)
    final_sparse_values = torch.empty((query_rows, N2, int(topk)), dtype=torch.bfloat16, device=q.device)
    profile_values = final_sparse_values if return_value else final_sparse_values[:0]
    cu_k_npu = cu_seqlens_k if cu_seqlens_k is not None else cu_npu
    program = compile_cached("TND", _topk_capacity(int(topk)), CANDIDATE_CAPACITY)
    program(q, k.view(int(k.shape[0]), PACKED_D), descale_k.view(int(descale_k.shape[0]), 4).view(torch.uint8), w,
            descale_q.view(torch.float8_e8m0fnu), candidate_block_indices, candidate_length_2d, cu_npu, seqused_q_npu,
            cu_k_npu, seqused_k_npu, residual_npu, int(cmp_ratio), int(mask_mode), offset_npu, staging_key,
            staging_key.view(torch.int8), staging_scale, staging_scale.reshape(-1, 2, 2).view(torch.float8_e8m0fnu),
            sparse_indices.data_ptr(), sparse_values.data_ptr(), worker_count, query_rows, batch, logical_k_capacity,
            metadata, final_sparse_indices, final_sparse_values, int(return_value),
            0 if output_idx_offset is None else output_idx_offset.data_ptr(), k, descale_k.view(torch.uint8),
            profile_values)
    return (final_sparse_indices, profile_values if return_value else profile_values.reshape(-1))


def _topk_capacity(topk):
    if topk <= 512:
        return 512
    if topk <= 2048:
        return 2048
    return 8192


def _iter_native_aot_configs():
    """Enumerate export profiles with dynamic tensor axes."""
    import json

    defaults = {
        "tokens": 16384,
        "topk": 512,
        "candidate_capacity": 2048,
        "mask_mode": 3,
        "cmp_ratio": 1,
        "has_cu": True,
        "has_seqused_q": True,
        "has_seqused_k": True,
        "has_block_table": True,
        "has_output_offset": True,
        "pa_block_size": 128,
        "splits": 8,
        "layout_k": "PA_BBND",
    }
    profiles = [
        dict(topk=capacity, layout_k=layout)
        for capacity in (512, 2048, 8192)
        for layout in ("PA_BBND", "TND")]
    profile_path = os.environ.get("CANNBOTDSL_DS41_PROFILES")
    if profile_path:
        with open(profile_path, encoding="utf-8") as stream:
            profiles = json.load(stream).get("qsli", profiles)
    exported = set()
    for profile in profiles:
        unknown = set(profile) - set(defaults)
        if unknown:
            raise ValueError(f"Unknown export profile fields: {sorted(unknown)}")
        config = dict(defaults, **profile)
        layout_k = config["layout_k"]
        if layout_k not in ("PA_BBND", "TND"):
            raise ValueError("Layout_k export profile must be PA_BBND or TND")
        identity = (layout_k, _topk_capacity(config["topk"]), config["candidate_capacity"])
        if identity not in exported:
            exported.add(identity)
            yield identity


@cbd.aot.compile_cache
def compile_cached(layout_k, topk_capacity, candidate_capacity):
    """Share one program per layout and buffer capacity across runtime and AOT."""
    if not uses_a6_qsli_layout():
        raise RuntimeError("QSLI CV1:1 requires an A6 target")
    build = compile_tnd_kernel if layout_k == "TND" else compile_pa_kernel
    return build(topk_capacity, candidate_capacity)


@cbd.aot.export("qsli")
def export_qsli():
    """Collect every configured PA/TND capacity and release export-session handles."""
    compile_cached.cache_clear()
    try:
        for variant in _iter_native_aot_configs():
            compile_cached(*variant).close()
    finally:
        compile_cached.cache_clear()
