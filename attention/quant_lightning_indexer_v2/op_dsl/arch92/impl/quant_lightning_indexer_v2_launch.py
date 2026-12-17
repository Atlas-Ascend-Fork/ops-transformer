# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# fmt: off
"""QLIV2 host launch, tensor specifications and executable cache."""

from __future__ import annotations

import threading

import cannbotdsl as cbd
from cannbotdsl.tensor import make_pointer

from .quant_lightning_indexer_v2_common import (CANDIDATE_BLOCK_SIZE, MAX_PA_BLOCK_SIZE, METADATA_ROWS, N1, N2,
                                                OWNER_PACK_ROWS, PACKED_D, QUERY_TILE_ROWS, TILE_N, _RunnerConfig,
                                                _workspace_offsets)
from .quant_lightning_indexer_v2_kernel import _make_device_kernel
from .quant_lightning_indexer_v2_metadata_common import (ASCEND960_MAX_WORKERS, METADATA_ELEMENTS, METADATA_FIELDS)


_COMPILED_KERNEL: dict[tuple[object, ...], object] = {}
_COMPILED_KERNEL_LOCK = threading.Lock()


@cbd.jit
def _key_views(profile_key, profile_key_scale, tnd_key_rows, tnd_scale_rows, tnd_layout: cbd.Constexpr):
    """Expose TND rows directly and preserve the physical page strides for PA."""
    if cbd.const_expr(tnd_layout):
        key_data = tnd_key_rows
        key_scale_data = tnd_scale_rows.view(dtype=cbd.dtypes.float8_e8m0)
    else:
        page_size = profile_key.shape[1]
        key_bytes = (profile_key.shape[0] - 1) * profile_key.stride[0] + page_size * PACKED_D
        scale_bytes = (profile_key_scale.shape[0] - 1) * profile_key_scale.stride[0] + page_size * 4
        key_data = profile_key.view(key_bytes)
        key_scale_data = profile_key_scale.view(scale_bytes)
    return key_data, key_scale_data


def _make_host_launch(device_kernel, config: _RunnerConfig):
    """Build the host-side tensor views and bind the launch to the worker count."""
    candidate_enabled = bool(config.candidate_enabled)
    candidate_topk = int(config.candidate_topk)
    split_count = config.split_count
    tnd_layout = config.tnd_layout
    work_rows = OWNER_PACK_ROWS

    # The constexpr specialization participates in the compile cache key, not the runtime tensor ABI.
    @cbd.host
    def _run_qli(query_data: cbd.Tensor, weights: cbd.Tensor, query_scale_bytes: cbd.Tensor, cu_seqlens_q: cbd.Tensor,
                 seqused_q: cbd.Tensor, seqused_k: cbd.Tensor, cmp_residual_k: cbd.Tensor, cmp_ratio, mask_mode,
                 batch_count, tokens, block_table: cbd.Tensor, workspace: cbd.Tensor, workspace_address,
                 candidate_length_buffer: cbd.Tensor,
                 metadata_flat: cbd.Tensor, final_sparse_indices_data: cbd.Tensor, value_buffer: cbd.Tensor,
                 candidate_indices_output: cbd.Tensor, return_values, output_offset_address, profile_key: cbd.Tensor,
                 key_scale_bytes: cbd.Tensor, tnd_key_rows: cbd.Tensor, tnd_scale_rows: cbd.Tensor,
                 specialization: cbd.Constexpr[str]):
        worker_count = workspace.shape[0]
        topk = final_sparse_indices_data.shape[2]
        total_q = query_data.shape[0]
        # 原始张量保留 profiling 形状，计算别名显式沿用物理页跨度。
        key_stride0 = profile_key.stride[0]
        key_dequant_scale_stride0 = key_scale_bytes.stride[0]
        query_scale_data = query_scale_bytes.view(dtype=cbd.dtypes.float8_e8m0)
        profile_key_scale = key_scale_bytes.view(dtype=cbd.dtypes.float8_e8m0)
        key_data, key_scale_data = _key_views(profile_key, profile_key_scale, tnd_key_rows, tnd_scale_rows, tnd_layout)

        # 一个 workspace 同时持有 CV 临时张量和 LD 原始地址区域。
        rows = worker_count * work_rows
        padded_tokens = (tokens + TILE_N - 1) // TILE_N * TILE_N
        candidate_columns = (
            padded_tokens // CANDIDATE_BLOCK_SIZE if candidate_enabled else 1
        )
        offsets = _workspace_offsets(rows, padded_tokens, candidate_columns, total_q, candidate_topk, topk)
        # AscendC host lowering in 0.8.4 supports pointer + layout here.
        key_out = cbd.make_tensor(make_pointer(cbd.dtypes.uint16, workspace_address, cbd.MemLoc.GM),
                                  cbd.make_layout((rows, padded_tokens), stride=(padded_tokens, 1)))
        candidate_key_out = cbd.make_tensor(
            make_pointer(cbd.dtypes.uint16, workspace_address + offsets.candidate_key, cbd.MemLoc.GM),
            cbd.make_layout((rows, candidate_columns), stride=(candidate_columns, 1)),
        )
        final_candidate_bits_data = cbd.make_tensor(
            make_pointer(cbd.dtypes.uint16, workspace_address + offsets.candidate_bits, cbd.MemLoc.GM),
            cbd.make_layout((total_q, candidate_topk), stride=(candidate_topk, 1)),
        )
        if cbd.const_expr(candidate_enabled):
            candidate_length = candidate_length_buffer.view(candidate_length_buffer.shape[0])
            final_candidate_indices_data = candidate_indices_output
        else:
            candidate_length = cbd.make_tensor(
                make_pointer(cbd.dtypes.int32, workspace_address + offsets.disabled_length, cbd.MemLoc.GM),
                cbd.make_layout((total_q * split_count,), stride=(1,)),
            )
            # 候选关闭时仍保持设备入参形状；专用区域随工作区释放。
            final_candidate_indices_data = cbd.make_tensor(
                make_pointer(cbd.dtypes.int32, workspace_address + offsets.candidate_output, cbd.MemLoc.GM),
                cbd.make_layout((total_q, N2, 1), stride=(N2, 1, 1)),
            )
        final_sparse_values_data = value_buffer
        sparse_indices_address = workspace_address + offsets.partial_indices
        sparse_value_bits_address = workspace_address + offsets.partial_values
        candidate_indices_address = workspace_address + offsets.partial_candidates
        candidate_value_bits_address = (
            workspace_address + offsets.partial_candidate_bits
        )
        profile_sparse_values = final_sparse_values_data.view(total_q * return_values, N2, topk)
        profile_candidate_length = candidate_length.view(total_q, N2)
        metadata = metadata_flat.view(METADATA_ROWS, METADATA_FIELDS)
        device_kernel[worker_count](query_data, key_data, weights, query_scale_data, key_scale_data, key_stride0,
                                    key_dequant_scale_stride0, cu_seqlens_q, seqused_q, seqused_k, cmp_residual_k,
                                    cmp_ratio, mask_mode, block_table, key_out, candidate_key_out,
                                    sparse_indices_address, sparse_value_bits_address, candidate_indices_address,
                                    candidate_value_bits_address, candidate_length, worker_count, total_q, batch_count,
                                    tokens, metadata, final_sparse_indices_data, final_sparse_values_data,
                                    final_candidate_indices_data, final_candidate_bits_data, return_values,
                                    output_offset_address, profile_key, profile_key_scale, profile_sparse_values,
                                    profile_candidate_length)

    return _run_qli


def _compile_qli(config: _RunnerConfig):
    """Compile the dynamic tensor contract shared by runtime and Native AOT."""
    query_head_count = cbd.Dim("NQ", min=1, max=N1)
    if int(config.n1) != N1 or int(config.query_tile_rows) != QUERY_TILE_ROWS:
        raise ValueError("Owner kernel requires capacity for 32 query heads and six query rows per tile")
    topk_capacity = int(config.topk)
    candidate_enabled = bool(config.candidate_enabled)
    candidate_topk = int(config.candidate_topk)
    dynamic_topk = candidate_enabled and candidate_topk == 2048
    tnd_layout = config.tnd_layout
    device_kernel = _make_device_kernel(config, dynamic_topk)
    launch = _make_host_launch(device_kernel, config)

    query_rows_dim = cbd.Dim("T1")
    topk_dim = (
        cbd.Dim("TOPK", min=1, max=topk_capacity)
        if dynamic_topk
        else topk_capacity
    )
    block_table_width_dim = cbd.Dim("MAX_BLOCKS")
    partial_rows = cbd.Dim("PARTIAL_ROWS")
    fake = cbd.TensorSpec
    cu_spec = fake((cbd.Dim("CU_LENGTH", min=0),), cbd.dtypes.int32)
    seqused_q_spec = fake((cbd.Dim("SEQUSED_Q_LENGTH", min=0),), cbd.dtypes.int32)
    seqused_k_spec = fake((cbd.Dim("SEQUSED_K_LENGTH", min=0),), cbd.dtypes.int32)
    residual_spec = fake((cbd.Dim("RESIDUAL_LENGTH", min=0),), cbd.dtypes.int32)
    block_table_rows = cbd.Dim("BLOCK_TABLE_ROWS", min=0)
    block_table_spec = fake(
        (block_table_rows,)
        if tnd_layout
        else (block_table_rows, block_table_width_dim),
        cbd.dtypes.int32,
    )
    # Public views retain the original tensor shapes for profiling.
    key_profile_rows = cbd.Dim("PROFILE_KEY_ROWS")
    page_dim = cbd.Dim("PAGE_SIZE", min=16, max=MAX_PA_BLOCK_SIZE)
    key_profile_stride = cbd.Dim("PROFILE_KEY_STRIDE")
    scale_profile_stride = cbd.Dim("PROFILE_SCALE_STRIDE")
    key_profile_shape = (
        (key_profile_rows, N2, PACKED_D)
        if tnd_layout
        else (key_profile_rows, page_dim, N2, PACKED_D)
    )
    key_profile_strides = (
        (key_profile_stride, PACKED_D, 1)
        if tnd_layout
        else (key_profile_stride, PACKED_D, PACKED_D, 1)
    )
    scale_profile_shape = (
        (key_profile_rows, N2, 2, 2)
        if tnd_layout
        else (key_profile_rows, page_dim, N2, 2, 2)
    )
    scale_profile_strides = (
        (scale_profile_stride, 4, 2, 1)
        if tnd_layout
        else (scale_profile_stride, 4, 4, 2, 1)
    )
    compiled = cbd.compile(
        launch,
        fake((query_rows_dim, query_head_count, PACKED_D), cbd.dtypes.uint8),
        fake((query_rows_dim, query_head_count), cbd.dtypes.float32),
        fake((query_rows_dim, query_head_count, 2, 2), cbd.dtypes.uint8),
        cu_spec,
        seqused_q_spec,
        seqused_k_spec,
        residual_spec,
        cbd.dtypes.int32,
        cbd.dtypes.int32,
        cbd.dtypes.int64,
        cbd.dtypes.int64,
        block_table_spec,
        fake(
            (
                cbd.Dim("WORKER_COUNT", min=1, max=ASCEND960_MAX_WORKERS),
                cbd.Dim("WORKSPACE_PER_CORE"),
            ),
            cbd.dtypes.uint16,
        ),
        cbd.dtypes.int64,
        fake((partial_rows, N2), cbd.dtypes.int32) if candidate_enabled else None,
        fake((METADATA_ELEMENTS,), cbd.dtypes.int32),
        fake((query_rows_dim, N2, topk_dim), cbd.dtypes.int32),
        fake((query_rows_dim, N2, topk_dim), cbd.dtypes.bfloat16),
        fake((query_rows_dim, N2, candidate_topk), cbd.dtypes.int32)
        if candidate_enabled
        else None,
        cbd.dtypes.int64,
        cbd.dtypes.int64,
        fake(key_profile_shape, cbd.dtypes.uint8, stride=key_profile_strides),
        fake(scale_profile_shape, cbd.dtypes.uint8, stride=scale_profile_strides),
        fake((key_profile_rows, PACKED_D), cbd.dtypes.uint8, stride=(key_profile_stride, 1))
        if tnd_layout
        else None,
        fake((key_profile_rows, 2, 2), cbd.dtypes.uint8, stride=(scale_profile_stride, 2, 1))
        if tnd_layout
        else None,
        repr(tuple(config)),
    )
    return compiled


def _get_compiled_kernel(config: _RunnerConfig):
    """Cache the dynamic QLI executable, independently of B/T/S2."""
    # DSL native policy is process-wide; never compile a missing runtime binary.
    cache_key = config
    with _COMPILED_KERNEL_LOCK:
        compiled = _COMPILED_KERNEL.get(cache_key)
        if compiled is None:
            compiled = _compile_qli(config)
            _COMPILED_KERNEL[cache_key] = compiled
        return compiled


def clear_caches():
    """Close cached dynamic executables before and after native export."""
    with _COMPILED_KERNEL_LOCK:
        for compiled in _COMPILED_KERNEL.values():
            compiled.close()
        _COMPILED_KERNEL.clear()
