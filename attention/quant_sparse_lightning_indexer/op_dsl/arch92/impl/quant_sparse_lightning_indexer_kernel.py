# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# fmt: off

"""PA/TND 共用的 LI 调度、跨核 LD 交接和布局编译入口。"""

from __future__ import annotations

from typing import NamedTuple
import cannbotdsl as cbd

from .quant_sparse_lightning_indexer_common import (
    CANDIDATE_BLOCKS_PER_TILE,
    CANDIDATE_BLOCK_SIZE,
    A6_LI_RECORD_START,
    A6_MAX_CUBE_WORKERS,
    A6_METADATA_AIC_INDEX,
    A6_METADATA_AIV_INDEX,
    A6_METADATA_ELEMENTS,
    LOGICAL_D,
    MAX_PA_BLOCK_SIZE,
    MAX_PARTIALS_PER_WORKER,
    METADATA_FIELDS,
    N1,
    N2,
    PACKED_BLOCK_BYTES,
    PACKED_D,
    STAGING_DEPTH,
    TILE_N,
    TOPK_TRUNK_LEN,
    validate_a6_ub_budget,)

from .quant_sparse_lightning_indexer_vector0 import (
    QsliTndGather,
    QsliVector0,
    GatherTask,
    TndGatherSource,
    TndGatherStaging,
    PaGatherSource,
    PaGatherStaging,)

from .quant_sparse_lightning_indexer_cube import QsliCube

from .quant_sparse_lightning_indexer_vector1 import QsliPositionMapper, QsliVector1

from .quant_sparse_lightning_indexer_topk import (
    LdTopKSelector,
    QsliLocalTopKSelector,
    QsliLocalTopKWorkspace,
    QsliOutputWriter,
    LdMergeBuffers,
    LdMergeOptions,
    LdMergeRows,)


class _QsliFusedKernelCallInputs(NamedTuple):
    query: object
    key: object
    key_storage: object
    weights: object
    query_scale: object
    candidate_block_indices: object
    candidate_block_length: object


class _QsliFusedKernelCallSequences(NamedTuple):
    cu_seqlens_q: object
    seqused_q: object
    block_table: object
    seqused_k: object
    cmp_residual_k: object
    output_idx_offset: object


class _QsliFusedKernelCallWorkspace(NamedTuple):
    staging_key: object
    staging_key_fp4: object
    staging_scale: object
    staging_scale_e8m0: object


class _QsliFusedKernelCallOutputs(NamedTuple):
    sparse_indices: object
    sparse_value_bits: object


class _QsliFusedKernelCallSchedule(NamedTuple):
    query_rows: object
    batch_count: object
    logical_k_capacity: object
    metadata: object
    ld_enabled: object
    return_values: object
    final_indices: object
    final_bits: object
    batch_consistency: object


class _QsliTndFusedKernelCallInputs(NamedTuple):
    query: object
    key: object
    key_scale: object
    weights: object
    query_scale: object
    candidate_block_indices: object
    candidate_block_length: object


class _QsliTndFusedKernelCallSequences(NamedTuple):
    cu_seqlens_q: object
    seqused_q: object
    cu_seqlens_k: object
    fixed_k: object
    seqused_k: object
    cmp_residual_k: object
    output_idx_offset: object


class _QsliTndFusedKernelCallSchedule(NamedTuple):
    query_rows: object
    batch_count: object
    logical_k_capacity: object
    metadata: object
    ld_enabled: object
    return_values: object
    final_indices: object
    final_bits: object


class _QsliSchedule:
    """PA 和 TND 共用 LI 分片、流水消费、跨行预取和局部写回顺序。"""

    def _init_schedule(self, n1, topk, mask_mode, cmp_ratio, has_cu, has_seqused_q, has_seqused_k):
        self.n1 = n1
        self.tile_m = N1
        self.topk_count = topk
        self.mask_mode = mask_mode
        self.cmp_ratio = cmp_ratio
        self.has_cu = has_cu
        self.has_seqused_q = has_seqused_q
        self.has_seqused_k = has_seqused_k
        # FIXPIPE writes each QK slot only after its paired AIV releases it.
        self.qk_handoff = cbd.Buffer(
            cbd.MemLoc.UB, cbd.dtypes.bfloat16, cbd.make_layout((self.tile_m * 2, TILE_N)))

    def _init_topk(self, n1, topk, topk_capacity, candidate_capacity):
        self.vector1 = QsliVector1(n1)
        self.topk_workspace = QsliLocalTopKWorkspace(TOPK_TRUNK_LEN, topk_capacity)
        self.topk = QsliLocalTopKSelector(topk, topk_capacity, self.topk_workspace)
        self.output_writer = QsliOutputWriter(
            self.topk_count, self.topk.output_idx_stage, self.topk.output_value_bits_stage)
        self.position_mapper = QsliPositionMapper(
            self.topk_count, candidate_capacity, self.topk.output_idx_stage)

    @cbd.jit
    def _write_local_topk(self, tile_begin, tile_end, sparse_indices, sparse_value_bits, ld_enabled, return_values,
                          output_idx_offset, query_row, row_ld):
        valid_count = self.position_mapper.read_count()
        if valid_count > cbd.dtypes.int32(0):
            self.topk.select_local_positions(self.vector1.key_ub, (tile_end - tile_begin) * TILE_N, valid_count,
                                             sparse_value_bits[0:1, 0 : self.topk_count],
                                             cbd.dtypes.int64((1 if ld_enabled else return_values)))
            output_offset = cbd.dtypes.int32(0)
            if output_idx_offset.shape[0] > 0 and not row_ld:
                output_offset = cbd.dtypes.int32(output_idx_offset[query_row, 0])
            self.position_mapper.write_logical_indices(self.topk.output_idx_stage,
                                                       sparse_indices[0:1, 0 : self.topk_count], valid_count,
                                                       output_offset, cbd.dtypes.uint32(tile_begin * TILE_N))

    @cbd.jit
    def _li_tiles(self, metadata, li_record, batch_idx, first_b, last_b, m_idx, first_m, candidate_length):
        tile_begin = cbd.dtypes.int64(0)
        full_tiles = (cbd.dtypes.int64(candidate_length) + TILE_N // CANDIDATE_BLOCK_SIZE - 1) // (
            TILE_N // CANDIDATE_BLOCK_SIZE)
        tile_end = full_tiles
        if batch_idx == first_b and m_idx == first_m:
            tile_begin = cbd.dtypes.int64(metadata[li_record, 3])
        if batch_idx == last_b and m_idx == cbd.dtypes.int64(metadata[li_record, 5]):
            tile_end = min(tile_end, cbd.dtypes.int64(metadata[li_record, 6]))
        return tile_begin, tile_end, full_tiles

    @cbd.jit
    def _visible_tokens(self, actual, residual, used_q, m_idx):
        valid_s2 = actual
        if self.mask_mode == 3:
            valid_s2 = min(
                actual,
                max(
                    cbd.dtypes.int32(0),
                    (actual * self.cmp_ratio + residual - used_q + cbd.dtypes.int32(m_idx) + 1)
                    // self.cmp_ratio,),)
        if m_idx >= cbd.dtypes.int64(used_q):
            valid_s2 = cbd.dtypes.int32(0)
        return valid_s2

    @cbd.jit
    def _score_ready_tile(self, workspace, worker_idx, candidate_tile, tile_begin):
        self.vector0.wait_staging_ready(candidate_tile)
        staging_row = (
            worker_idx * STAGING_DEPTH + cbd.dtypes.int64(candidate_tile) % STAGING_DEPTH) * TILE_N
        self.cube.compute_qk(
            cbd.tile_slice(workspace.staging_key_fp4[staging_row:, 0:], (TILE_N, LOGICAL_D), (0, 0)),
            cbd.tile_slice(
                workspace.staging_scale_e8m0[staging_row:, 0:, 0:], (TILE_N, 2, 2), (0, 0, 0)),
            self.qk_handoff,
            candidate_tile % 2,)
        self.vector0.signal_staging_consumed(candidate_tile)
        cbd.vec_sync_intra_wait(cbd.PIPE.V, 14 + candidate_tile % 2)
        self.vector1.score_tile(cbd.tile_slice(self.qk_handoff, (self.tile_m, TILE_N), (candidate_tile % 2, 0)),
                                candidate_tile, candidate_tile - tile_begin, self.vector0.pair_swaps)
        cbd.vec_sync_intra_arrive(cbd.PIPE.V, 4 + candidate_tile % 2)

    @cbd.jit
    def __call__(self, inputs, sequences, workspace, outputs, schedule):
        query, weights, query_scale = inputs.query, inputs.weights, inputs.query_scale
        candidate_block_indices = inputs.candidate_block_indices
        candidate_block_length = inputs.candidate_block_length
        cu_seqlens_q, seqused_q = sequences.cu_seqlens_q, sequences.seqused_q
        seqused_k, cmp_residual_k = sequences.seqused_k, sequences.cmp_residual_k
        output_idx_offset = sequences.output_idx_offset
        sparse_indices, sparse_value_bits = outputs
        query_rows, batch_count = schedule.query_rows, schedule.batch_count
        metadata, return_values = schedule.metadata, schedule.return_values
        final_indices, final_bits = schedule.final_indices, schedule.final_bits
        if cbd.const_expr(self.paged):
            self.vector0.batch_consistency = schedule.batch_consistency
            self.vector0.key_storage = inputs.key_storage
        partial_indices, partial_bits = sparse_indices, sparse_value_bits
        worker_idx = cbd.dtypes.int64(cbd.get_block_idx())

        li_record = worker_idx + A6_LI_RECORD_START
        workspace_cursor = cbd.dtypes.int64(metadata[li_record, 7])
        if metadata[li_record, 0] != 0:
            first_b = cbd.dtypes.int64(metadata[li_record, 1])
            last_b = cbd.dtypes.int64(metadata[li_record, 4])
            for batch_idx in cbd.range(first_b, min(last_b + 1, batch_count), unroll=1):
                query_begin = cbd.dtypes.int64(0)
                query_end = cbd.dtypes.int64(0)
                if self.has_cu:
                    query_begin = cbd.dtypes.int64(cu_seqlens_q[batch_idx])
                    query_end = cbd.dtypes.int64(cu_seqlens_q[batch_idx + 1])
                else:
                    fixed_q = query_rows // batch_count
                    query_begin = batch_idx * fixed_q
                    query_end = query_begin + fixed_q
                used_q = cbd.dtypes.int32(query_end - query_begin)
                if self.has_seqused_q:
                    used_q = seqused_q[batch_idx]
                actual = cbd.dtypes.int32(schedule.logical_k_capacity)
                if cbd.const_expr(not self.paged):
                    if self.has_cu:
                        cu_k = sequences.cu_seqlens_k
                        actual = cbd.dtypes.int32(cu_k[batch_idx + 1] - cu_k[batch_idx])
                if self.has_seqused_k:
                    actual = seqused_k[batch_idx]
                residual = cbd.dtypes.int32(0)
                if self.mask_mode == 3 and self.cmp_ratio != 1:
                    residual = cmp_residual_k[batch_idx]
                first_m = cbd.dtypes.int64(0)
                last_m = query_end - query_begin
                if batch_idx == first_b:
                    first_m = cbd.dtypes.int64(metadata[li_record, 2])
                if batch_idx == last_b:
                    last_m = cbd.dtypes.int64(metadata[li_record, 5]) + cbd.dtypes.int64(
                        (1 if metadata[li_record, 6] > 0 else 0))
                if cbd.const_expr(self.paged):
                    self.vector0.preload_table(sequences.block_table, batch_idx, self.has_block_table)
                else:
                    self.vector0.reset_pair_swaps()
                prefetched_tiles = cbd.dtypes.int64(0)
                for m_idx in cbd.range(first_m, last_m, unroll=1):
                    query_row = query_begin + m_idx
                    candidate_length = cbd.dtypes.int32(candidate_block_length[query_row, 0])
                    tile_begin, tile_end, full_tiles = self._li_tiles(
                        metadata, li_record, batch_idx, first_b, last_b, m_idx, first_m, candidate_length)
                    valid_s2 = self._visible_tokens(actual, residual, used_q, m_idx)
                    row_ld = valid_s2 > 0 and (tile_begin > 0 or tile_end < full_tiles)

                    sparse_indices = final_indices[query_row : query_row + 1, 0 : self.topk_count]
                    sparse_value_bits = final_bits[query_row : query_row + 1, 0 : self.topk_count]
                    if row_ld:
                        sparse_indices = partial_indices[
                            workspace_cursor : workspace_cursor + 1, 0 : self.topk_count]
                        sparse_value_bits = partial_bits[
                            workspace_cursor : workspace_cursor + 1, 0 : self.topk_count]
                    output_row = cbd.dtypes.int64(0)
                    self.output_writer.initialize(sparse_indices, sparse_value_bits, output_row)
                    if row_ld:
                        workspace_cursor += 1
                    # Metadata boundaries directly index complete compute tiles.
                    candidate_begin = tile_begin * (TILE_N // CANDIDATE_BLOCK_SIZE)
                    candidate_end = tile_end * (TILE_N // CANDIDATE_BLOCK_SIZE)
                    if candidate_length > 0 and tile_end > tile_begin and valid_s2 > 0:
                        # Cube 和 AIV 使用相同的候选边界。
                        self.position_mapper.count_visible(candidate_block_indices, query_row, candidate_length,
                                                           valid_s2, cbd.dtypes.int32(candidate_begin),
                                                           cbd.dtypes.int32(candidate_end),
                                                           self.vector1.valid_counts)
                        start = query_row * self.n1
                        stop = start + self.n1
                        self.cube.load_query(query[start:stop, None], query_scale[start:stop, None])
                        self.vector1.load_weights(weights, query_row)
                        if prefetched_tiles == 0:
                            if cbd.const_expr(self.paged):
                                self._prepare_pa_row(inputs, sequences, query_row, candidate_length,
                                                     candidate_begin, candidate_end)
                            self.vector0.begin_buffers()
                        for qk_slot in cbd.range_constexpr(2):
                            cbd.vec_sync_intra_arrive(cbd.PIPE.V, 4 + qk_slot)
                        for tick in cbd.range(tile_begin, tile_end + 1, unroll=1):
                            if tick < tile_end and tick >= tile_begin + prefetched_tiles:
                                if tick >= tile_begin + STAGING_DEPTH:
                                    self.vector0.wait_staging_reusable(tick)
                                self._gather_tile(inputs, sequences, workspace, query_row, candidate_length,
                                                  batch_idx, tick, worker_idx)
                            if tick > tile_begin:
                                self._score_ready_tile(workspace, worker_idx, tick - 1, tile_begin)

                        for final_tick in cbd.range(
                            max(tile_begin, tile_end - STAGING_DEPTH), tile_end, unroll=1):
                            self.vector0.wait_staging_reusable(final_tick)
                        self.vector0.drain_buffers()
                        for qk_slot in cbd.range_constexpr(2):
                            cbd.cube_sync_intra_wait(cbd.PIPE.FIXPIPE, 4 + qk_slot)
                        prefetched_tiles = cbd.dtypes.int64(0)
                        next_m = m_idx + 1
                        if next_m < last_m and next_m < cbd.dtypes.int64(used_q):
                            next_row = query_row + 1
                            next_length = cbd.dtypes.int32(candidate_block_length[next_row, 0])
                            next_end = (
                                cbd.dtypes.int64(next_length) + CANDIDATE_BLOCKS_PER_TILE - 1
                            ) // CANDIDATE_BLOCKS_PER_TILE
                            if batch_idx == last_b and next_m == cbd.dtypes.int64(
                                metadata[li_record, 5]):
                                next_end = min(next_end, cbd.dtypes.int64(metadata[li_record, 6]))
                            next_visible = self._visible_tokens(actual, residual, used_q, next_m)
                            if next_length > 0 and next_end > 0 and next_visible > 0:
                                if cbd.const_expr(self.paged):
                                    self._prepare_pa_row(inputs, sequences, next_row, next_length,
                                                         cbd.dtypes.int64(0), next_end * CANDIDATE_BLOCKS_PER_TILE)
                                self.vector0.begin_buffers()
                                prefetched_tiles = min(cbd.dtypes.int64(STAGING_DEPTH), next_end)
                                for future_tile in cbd.range(prefetched_tiles, unroll=1):
                                    self._gather_tile(inputs, sequences, workspace, next_row, next_length,
                                                      batch_idx, future_tile, worker_idx)
                        self._write_local_topk(tile_begin, tile_end, sparse_indices, sparse_value_bits,
                                               schedule.ld_enabled, return_values, output_idx_offset, query_row,
                                               row_ld)


class QsliFusedKernel(_QsliSchedule):
    paged = True

    def __init__(self, topk, topk_capacity, candidate_capacity, mask_mode, cmp_ratio, has_cu, has_seqused_q,
                 has_seqused_k, has_block_table, blocks_per_page, page_reciprocal, n1):
        self._init_schedule(n1, topk, mask_mode, cmp_ratio, has_cu, has_seqused_q, has_seqused_k)
        self.has_block_table = has_block_table
        self.cube = QsliCube()
        self.vector0 = QsliVector0(blocks_per_page, page_reciprocal)
        self._init_topk(n1, topk, topk_capacity, candidate_capacity)

    @cbd.jit
    def _prepare_pa_row(self, inputs, sequences, query_row, candidate_length, candidate_begin, candidate_end):
        self.vector0.prepare_addresses(inputs.candidate_block_indices, query_row, candidate_length,
                                       cbd.dtypes.int64(inputs.key.stride[0]), candidate_begin, candidate_end,
                                       cbd.dtypes.int64(inputs.key.shape[0]) * cbd.dtypes.int64(inputs.key.stride[0]),
                                       sequences.block_table.shape[1], self.has_block_table)

    @cbd.jit
    def _gather_tile(self, inputs, sequences, workspace, row, length, batch, tile, worker):
        self.vector0.gather(
            PaGatherSource(key=inputs.key, candidate_block_indices=inputs.candidate_block_indices,
                           candidate_block_length=length, block_table=sequences.block_table),
            GatherTask(task_query_row=row, batch_idx=batch, candidate_tile=tile),
            PaGatherStaging(staging_key=workspace.staging_key, staging_scale=workspace.staging_scale,
                            task_idx=worker, has_block_table=self.has_block_table),)


class QsliTndFusedKernel(_QsliSchedule):
    paged = False

    def __init__(self, topk, topk_capacity, candidate_capacity, mask_mode, cmp_ratio, has_cu, has_seqused_q,
                 has_seqused_k, n1):
        self._init_schedule(n1, topk, mask_mode, cmp_ratio, has_cu, has_seqused_q, has_seqused_k)
        self.cube = QsliCube()
        self.vector0 = QsliTndGather()
        self._init_topk(n1, topk, topk_capacity, candidate_capacity)

    @cbd.jit
    def _gather_tile(self, inputs, sequences, workspace, row, length, batch, tile, worker):
        self.vector0.gather(
            TndGatherSource(key=inputs.key, key_scale=inputs.key_scale,
                            candidate_block_indices=inputs.candidate_block_indices, candidate_block_length=length,
                            cu_seqlens_k=sequences.cu_seqlens_k, fixed_k=sequences.fixed_k),
            GatherTask(task_query_row=row, batch_idx=batch, candidate_tile=tile),
            TndGatherStaging(
                staging_key=workspace.staging_key, staging_scale=workspace.staging_scale, task_idx=worker),)


@cbd.kernel(
    profile=cbd.ProfileSpec(
        name="QuantSparseLightningIndexer",
        op_type="QuantSparseLightningIndexer",
        inputs=(
            "query_data",
            "key",
            "weights",
            "query_scale_data",
            "candidate_block_indices",
            "candidate_block_length",
            "cu_seqlens_q",
            "seqused_q",
            "block_table",
            "seqused_k",
            "cmp_residual_k",
            "output_idx_offset",),
        outputs=("final_sparse_indices_data", "profile_sparse_values"),))
def qsli_pa_kernel(query_data: cbd.Tensor, key, key_storage: cbd.Tensor, weights: cbd.Tensor,
                   query_scale_data: cbd.Tensor, candidate_block_indices, candidate_block_length: cbd.Tensor,
                   cu_seqlens_q: cbd.Tensor, seqused_q: cbd.Tensor, block_table: cbd.Tensor, seqused_k: cbd.Tensor,
                   cmp_residual_k: cbd.Tensor, cmp_ratio, mask_mode, page_reciprocal, output_idx_offset: cbd.Tensor,
                   staging_key, staging_key_fp4, staging_scale, staging_scale_e8m0, sparse_indices_address,
                   sparse_value_address, worker_count, query_rows, batch_count, logical_k_capacity,
                   metadata: cbd.Tensor, final_sparse_indices_data: cbd.Tensor,
                   final_sparse_values_data: cbd.Tensor, return_values, output_offset_address, batch_consistency,
                   profile_sparse_values: cbd.Tensor, topk_capacity: cbd.Constexpr[int],
                   candidate_capacity: cbd.Constexpr[int]):
    """Gather candidate blocks through the page table, then select TopK within each LI/LD partition."""
    ld_start = A6_LI_RECORD_START + cbd.dtypes.int64(metadata[0, A6_METADATA_AIC_INDEX])
    aiv_workers = cbd.dtypes.int64(metadata[0, A6_METADATA_AIV_INDEX])
    ld_enabled = metadata[ld_start, 0] != 0
    topk = final_sparse_indices_data.shape[2]
    final_sparse_indices = final_sparse_indices_data.view(query_rows, topk)
    final_sparse_bits = final_sparse_values_data.view(query_rows, topk).view(dtype=cbd.dtypes.uint16)
    query = query_data.flatten(0, 1)
    query_scale = cbd.from_tensor(
        query_scale_data, layout=cbd.make_layout((query_rows * query_data.shape[1], 4), stride=(4, 1)))
    index_pointer = cbd.tensor.make_pointer(
        cbd.dtypes.int32, cbd.dtypes.int64(sparse_indices_address), cbd.MemLoc.GM)
    value_pointer = cbd.tensor.make_pointer(
        cbd.dtypes.uint16, cbd.dtypes.int64(sparse_value_address), cbd.MemLoc.GM)
    sparse_indices = cbd.make_tensor(
        index_pointer, cbd.make_layout((worker_count * MAX_PARTIALS_PER_WORKER, topk), stride=(topk, 1)))
    sparse_value_bits = cbd.make_tensor(
        value_pointer, cbd.make_layout((worker_count * MAX_PARTIALS_PER_WORKER, topk), stride=(topk, 1)))
    QsliFusedKernel(topk, topk_capacity, candidate_capacity, mask_mode, cmp_ratio, cu_seqlens_q.shape[0] > 0,
                    seqused_q.shape[0] > 0, seqused_k.shape[0] > 0, block_table.shape[0] > 0, key.shape[1],
                    page_reciprocal, query_data.shape[1])(
        _QsliFusedKernelCallInputs(query=query, key=key, key_storage=key_storage, weights=weights,
                                   query_scale=query_scale, candidate_block_indices=candidate_block_indices,
                                   candidate_block_length=candidate_block_length),
        _QsliFusedKernelCallSequences(cu_seqlens_q=cu_seqlens_q, seqused_q=seqused_q, block_table=block_table,
                                      seqused_k=seqused_k, cmp_residual_k=cmp_residual_k,
                                      output_idx_offset=output_idx_offset),
        _QsliFusedKernelCallWorkspace(staging_key=staging_key, staging_key_fp4=staging_key_fp4,
                                      staging_scale=staging_scale, staging_scale_e8m0=staging_scale_e8m0),
        _QsliFusedKernelCallOutputs(sparse_indices=sparse_indices, sparse_value_bits=sparse_value_bits),
        _QsliFusedKernelCallSchedule(query_rows=query_rows, batch_count=batch_count,
                                     logical_k_capacity=logical_k_capacity, metadata=metadata,
                                     ld_enabled=ld_enabled, return_values=return_values,
                                     final_indices=final_sparse_indices, final_bits=final_sparse_bits,
                                     batch_consistency=batch_consistency),)
    if ld_enabled:
        # LD reads partials from other Cube/Vector pairs before reusing LI buffers.
        cbd.global_sync_all()
        cbd.onchip_rewind(reset_sync_id=True)
        LdTopKSelector(topk, topk_capacity).process_ld_topk(
            LdMergeBuffers(partial_indices=sparse_indices, partial_bits=sparse_value_bits,
                           indices=final_sparse_indices, bits=final_sparse_bits, metadata=metadata),
            LdMergeRows(rows=query_rows, workers=aiv_workers, ld_start=ld_start, cu_seqlens_q=cu_seqlens_q,
                        query_tile_rows=1, batch_count=batch_count),
            LdMergeOptions(
                has_cu=cu_seqlens_q.shape[0] > 0, output_offset_address=output_offset_address),)


@cbd.host
def launch_pa(query_data: cbd.Tensor, key, key_storage: cbd.Tensor, weights: cbd.Tensor,
              query_scale_data: cbd.Tensor, candidate_block_indices, candidate_block_length: cbd.Tensor,
              cu_seqlens_q: cbd.Tensor, seqused_q: cbd.Tensor, block_table: cbd.Tensor, seqused_k: cbd.Tensor,
              cmp_residual_k: cbd.Tensor, cmp_ratio, mask_mode, page_reciprocal, output_idx_offset: cbd.Tensor,
              staging_key, staging_key_fp4, staging_scale, staging_scale_e8m0, sparse_indices_address,
              sparse_value_address, worker_count, query_rows, batch_count, logical_k_capacity, metadata: cbd.Tensor,
              final_sparse_indices_data: cbd.Tensor, final_sparse_values_data: cbd.Tensor, return_values,
              output_offset_address, batch_consistency, profile_sparse_values: cbd.Tensor,
              topk_capacity: cbd.Constexpr[int], candidate_capacity: cbd.Constexpr[int]):
    """Launch one paired Cube/Vector worker per scheduled PA partition."""
    qsli_pa_kernel[worker_count](query_data, key, key_storage, weights, query_scale_data, candidate_block_indices,
                                 candidate_block_length, cu_seqlens_q, seqused_q, block_table, seqused_k,
                                 cmp_residual_k, cmp_ratio, mask_mode, page_reciprocal, output_idx_offset,
                                 staging_key, staging_key_fp4, staging_scale, staging_scale_e8m0,
                                 sparse_indices_address, sparse_value_address, worker_count, query_rows,
                                 batch_count, logical_k_capacity, metadata, final_sparse_indices_data,
                                 final_sparse_values_data, return_values, output_offset_address, batch_consistency,
                                 profile_sparse_values, topk_capacity, candidate_capacity)


def compile_pa_kernel(topk_capacity, candidate_capacity):
    """Compile the dynamic TensorSpec contract using the standard DSL entry."""
    validate_a6_ub_budget(topk_capacity, candidate_capacity, paged=True)
    max_workers = A6_MAX_CUBE_WORKERS
    metadata_rows = A6_METADATA_ELEMENTS // METADATA_FIELDS

    query_rows_dim = cbd.Dim("T1")
    n1 = cbd.Dim("NQ", min=1, max=N1)
    topk_dim = cbd.Dim("TOPK", min=1, max=topk_capacity)
    physical_blocks_dim = cbd.Dim("PA")
    worker_dim = cbd.Dim("WORKERS", min=1, max=max_workers)
    # FP4 暂存按最大核数预留；输入形状、实际 launch 核数和 TopK 工作区仍为动态参数。
    staging_workers = max_workers
    block_table_width_dim = cbd.Dim("MAX_BLOCKS")
    key_stride_dim = cbd.Dim("K_S0")
    fake = cbd.TensorSpec
    cu_spec = fake((cbd.Dim("CU_LENGTH", min=0),), cbd.dtypes.int32)
    seqused_q_spec = fake((cbd.Dim("SEQUSED_Q_LENGTH", min=0),), cbd.dtypes.int32)
    block_table_spec = fake(
        (cbd.Dim("BLOCK_TABLE_ROWS", min=0), block_table_width_dim), cbd.dtypes.int32)
    seqused_k_spec = fake((cbd.Dim("SEQUSED_K_LENGTH", min=0),), cbd.dtypes.int32)
    residual_spec = fake((cbd.Dim("RESIDUAL_LENGTH", min=0),), cbd.dtypes.int32)
    offset_spec = fake((cbd.Dim("OFFSET_ROWS", min=0), N2), cbd.dtypes.int32)
    compiled = cbd.compile(
        launch_pa,
        fake((query_rows_dim, n1, PACKED_D), cbd.dtypes.uint8),
        fake(
            (
                physical_blocks_dim,
                cbd.Dim("BLOCKS_PER_PAGE", min=2, max=MAX_PA_BLOCK_SIZE // CANDIDATE_BLOCK_SIZE),
                PACKED_BLOCK_BYTES,),
            cbd.dtypes.uint8,
            stride=(key_stride_dim, PACKED_BLOCK_BYTES, 1),),
        fake((cbd.Dim("K_STORAGE_BYTES"),), cbd.dtypes.uint8),
        fake((query_rows_dim, n1), cbd.dtypes.float32),
        fake((query_rows_dim, n1, 2, 2), cbd.dtypes.float8_e8m0),
        fake((query_rows_dim, N2, candidate_capacity), cbd.dtypes.int32),
        fake((query_rows_dim, N2), cbd.dtypes.int32),
        cu_spec,
        seqused_q_spec,
        block_table_spec,
        seqused_k_spec,
        residual_spec,
        cbd.dtypes.int32,
        cbd.dtypes.int32,
        cbd.dtypes.uint32,
        offset_spec,
        fake((staging_workers * STAGING_DEPTH * TILE_N, PACKED_D), cbd.dtypes.uint8),
        fake((staging_workers * STAGING_DEPTH * TILE_N, LOGICAL_D), cbd.dtypes.fp4x2_e2m1),
        fake((staging_workers * STAGING_DEPTH * TILE_N, 4), cbd.dtypes.uint8),
        fake((staging_workers * STAGING_DEPTH * TILE_N, 2, 2), cbd.dtypes.float8_e8m0),
        cbd.dtypes.int64,
        cbd.dtypes.int64,
        cbd.dtypes.int64,
        cbd.dtypes.int64,
        cbd.dtypes.int64,
        cbd.dtypes.int64,
        fake((metadata_rows, METADATA_FIELDS), cbd.dtypes.int32),
        fake((query_rows_dim, N2, topk_dim), cbd.dtypes.int32),
        fake((query_rows_dim, N2, topk_dim), cbd.dtypes.bfloat16),
        cbd.dtypes.int64,
        cbd.dtypes.int64,
        cbd.dtypes.int32,
        fake((cbd.Dim("PROFILE_VALUE_ROWS", min=0), N2, topk_dim), cbd.dtypes.bfloat16),
        topk_capacity,
        candidate_capacity,)
    return compiled


@cbd.kernel(
    profile=cbd.ProfileSpec(
        name="QuantSparseLightningIndexer",
        op_type="QuantSparseLightningIndexer",
        inputs=(
            "query_data",
            "profile_key",
            "profile_key_scale",
            "weights",
            "query_scale_data",
            "candidate_block_indices",
            "candidate_block_length",
            "cu_seqlens_q",
            "seqused_q",
            "cu_seqlens_k",
            "seqused_k",
            "cmp_residual_k",
            "output_idx_offset",),
        outputs=("final_sparse_indices_data", "profile_sparse_values"),))
def qsli_tnd_kernel(query_data: cbd.Tensor, key, key_scale, weights: cbd.Tensor, query_scale_data: cbd.Tensor,
                    candidate_block_indices, candidate_block_length: cbd.Tensor, cu_seqlens_q: cbd.Tensor,
                    seqused_q: cbd.Tensor, cu_seqlens_k: cbd.Tensor, seqused_k: cbd.Tensor,
                    cmp_residual_k: cbd.Tensor, cmp_ratio, mask_mode, output_idx_offset: cbd.Tensor, staging_key,
                    staging_key_fp4, staging_scale, staging_scale_e8m0, sparse_indices_address,
                    sparse_value_address, worker_count, query_rows, batch_count, logical_k_capacity,
                    metadata: cbd.Tensor, final_sparse_indices_data: cbd.Tensor,
                    final_sparse_values_data: cbd.Tensor, return_values, output_offset_address,
                    profile_key: cbd.Tensor, profile_key_scale: cbd.Tensor, profile_sparse_values: cbd.Tensor,
                    topk_capacity: cbd.Constexpr[int], candidate_capacity: cbd.Constexpr[int]):
    """Gather contiguous candidate blocks using sequence boundaries before the LI/LD TopK merge."""
    ld_start = A6_LI_RECORD_START + cbd.dtypes.int64(metadata[0, A6_METADATA_AIC_INDEX])
    aiv_workers = cbd.dtypes.int64(metadata[0, A6_METADATA_AIV_INDEX])
    ld_enabled = metadata[ld_start, 0] != 0
    topk = final_sparse_indices_data.shape[2]
    final_sparse_indices = final_sparse_indices_data.view(query_rows, topk)
    final_sparse_bits = final_sparse_values_data.view(query_rows, topk).view(dtype=cbd.dtypes.uint16)
    query = query_data.flatten(0, 1)
    query_scale = cbd.from_tensor(
        query_scale_data, layout=cbd.make_layout((query_rows * query_data.shape[1], 4), stride=(4, 1)))
    index_pointer = cbd.tensor.make_pointer(
        cbd.dtypes.int32, cbd.dtypes.int64(sparse_indices_address), cbd.MemLoc.GM)
    value_pointer = cbd.tensor.make_pointer(
        cbd.dtypes.uint16, cbd.dtypes.int64(sparse_value_address), cbd.MemLoc.GM)
    sparse_indices = cbd.make_tensor(
        index_pointer, cbd.make_layout((worker_count * MAX_PARTIALS_PER_WORKER, topk), stride=(topk, 1)))
    sparse_value_bits = cbd.make_tensor(
        value_pointer, cbd.make_layout((worker_count * MAX_PARTIALS_PER_WORKER, topk), stride=(topk, 1)))
    QsliTndFusedKernel(topk, topk_capacity, candidate_capacity, mask_mode, cmp_ratio, cu_seqlens_q.shape[0] > 0,
                       seqused_q.shape[0] > 0, seqused_k.shape[0] > 0, query_data.shape[1])(
        _QsliTndFusedKernelCallInputs(query=query, key=key, key_scale=key_scale, weights=weights,
                                      query_scale=query_scale, candidate_block_indices=candidate_block_indices,
                                      candidate_block_length=candidate_block_length),
        _QsliTndFusedKernelCallSequences(cu_seqlens_q=cu_seqlens_q, seqused_q=seqused_q, cu_seqlens_k=cu_seqlens_k,
                                         fixed_k=logical_k_capacity, seqused_k=seqused_k,
                                         cmp_residual_k=cmp_residual_k,
                                         output_idx_offset=output_idx_offset),
        _QsliFusedKernelCallWorkspace(staging_key=staging_key, staging_key_fp4=staging_key_fp4,
                                      staging_scale=staging_scale, staging_scale_e8m0=staging_scale_e8m0),
        _QsliFusedKernelCallOutputs(sparse_indices=sparse_indices, sparse_value_bits=sparse_value_bits),
        _QsliTndFusedKernelCallSchedule(query_rows=query_rows, batch_count=batch_count,
                                        logical_k_capacity=logical_k_capacity, metadata=metadata,
                                        ld_enabled=ld_enabled, return_values=return_values,
                                        final_indices=final_sparse_indices, final_bits=final_sparse_bits),)
    if ld_enabled:
        # LD reads partials from other Cube/Vector pairs before reusing LI buffers.
        cbd.global_sync_all()
        cbd.onchip_rewind(reset_sync_id=True)
        LdTopKSelector(topk, topk_capacity).process_ld_topk(
            LdMergeBuffers(partial_indices=sparse_indices, partial_bits=sparse_value_bits,
                           indices=final_sparse_indices, bits=final_sparse_bits, metadata=metadata),
            LdMergeRows(rows=query_rows, workers=aiv_workers, ld_start=ld_start, cu_seqlens_q=cu_seqlens_q,
                        query_tile_rows=1, batch_count=batch_count),
            LdMergeOptions(
                has_cu=cu_seqlens_q.shape[0] > 0, output_offset_address=output_offset_address),)


@cbd.host
def launch_tnd(query_data: cbd.Tensor, key, key_scale, weights: cbd.Tensor, query_scale_data: cbd.Tensor,
               candidate_block_indices, candidate_block_length: cbd.Tensor, cu_seqlens_q: cbd.Tensor,
               seqused_q: cbd.Tensor, cu_seqlens_k: cbd.Tensor, seqused_k: cbd.Tensor, cmp_residual_k: cbd.Tensor,
               cmp_ratio, mask_mode, output_idx_offset: cbd.Tensor, staging_key, staging_key_fp4, staging_scale,
               staging_scale_e8m0, sparse_indices_address, sparse_value_address, worker_count, query_rows,
               batch_count, logical_k_capacity, metadata: cbd.Tensor, final_sparse_indices_data: cbd.Tensor,
               final_sparse_values_data: cbd.Tensor, return_values, output_offset_address, profile_key: cbd.Tensor,
               profile_key_scale: cbd.Tensor, profile_sparse_values: cbd.Tensor, topk_capacity: cbd.Constexpr[int],
               candidate_capacity: cbd.Constexpr[int]):
    """Launch contiguous-key workers with the metadata partition count."""
    qsli_tnd_kernel[worker_count](query_data, key, key_scale, weights, query_scale_data, candidate_block_indices,
                                  candidate_block_length, cu_seqlens_q, seqused_q, cu_seqlens_k, seqused_k,
                                  cmp_residual_k, cmp_ratio, mask_mode, output_idx_offset, staging_key,
                                  staging_key_fp4, staging_scale, staging_scale_e8m0, sparse_indices_address,
                                  sparse_value_address, worker_count, query_rows, batch_count, logical_k_capacity,
                                  metadata, final_sparse_indices_data, final_sparse_values_data, return_values,
                                  output_offset_address, profile_key, profile_key_scale, profile_sparse_values,
                                  topk_capacity, candidate_capacity)


def compile_tnd_kernel(topk_capacity, candidate_capacity):
    """Compile the dynamic TensorSpec contract using the standard DSL entry."""
    validate_a6_ub_budget(topk_capacity, candidate_capacity, paged=False)
    max_workers = A6_MAX_CUBE_WORKERS
    metadata_rows = A6_METADATA_ELEMENTS // METADATA_FIELDS

    query_rows_dim = cbd.Dim("T1")
    n1 = cbd.Dim("NQ", min=1, max=N1)
    topk_dim = cbd.Dim("TOPK", min=1, max=topk_capacity)
    key_rows_dim = cbd.Dim("T2")
    boundary_dim = cbd.Dim("B_PLUS_1", min=0)
    worker_dim = cbd.Dim("WORKERS", min=1, max=max_workers)
    # FP4 暂存按最大核数预留；输入形状、实际 launch 核数和 TopK 工作区仍为动态参数。
    staging_workers = max_workers
    key_stride_dim = cbd.Dim("K_S0")
    scale_stride_dim = cbd.Dim("KS_S0")
    fake = cbd.TensorSpec
    cu_spec = fake((boundary_dim,), cbd.dtypes.int32)
    seqused_q_spec = fake((cbd.Dim("SEQUSED_Q_LENGTH", min=0),), cbd.dtypes.int32)
    cu_seqlens_k_spec = fake((boundary_dim,), cbd.dtypes.int32)
    seqused_k_spec = fake((cbd.Dim("SEQUSED_K_LENGTH", min=0),), cbd.dtypes.int32)
    residual_spec = fake((cbd.Dim("RESIDUAL_LENGTH", min=0),), cbd.dtypes.int32)
    offset_spec = fake((cbd.Dim("OFFSET_ROWS", min=0), N2), cbd.dtypes.int32)
    compiled = cbd.compile(launch_tnd, fake((query_rows_dim, n1, PACKED_D), cbd.dtypes.uint8),
                           fake((key_rows_dim, PACKED_D), cbd.dtypes.uint8, stride=(key_stride_dim, 1)),
                           fake((key_rows_dim, 4), cbd.dtypes.uint8, stride=(scale_stride_dim, 1)),
                           fake((query_rows_dim, n1), cbd.dtypes.float32),
                           fake((query_rows_dim, n1, 2, 2), cbd.dtypes.float8_e8m0),
                           fake((query_rows_dim, N2, candidate_capacity), cbd.dtypes.int32),
                           fake((query_rows_dim, N2), cbd.dtypes.int32), cu_spec, seqused_q_spec, cu_seqlens_k_spec,
                           seqused_k_spec, residual_spec, cbd.dtypes.int32, cbd.dtypes.int32, offset_spec,
                           fake((staging_workers * STAGING_DEPTH * TILE_N, PACKED_D), cbd.dtypes.uint8),
                           fake((staging_workers * STAGING_DEPTH * TILE_N, LOGICAL_D), cbd.dtypes.fp4x2_e2m1),
                           fake((staging_workers * STAGING_DEPTH * TILE_N, 4), cbd.dtypes.uint8),
                           fake((staging_workers * STAGING_DEPTH * TILE_N, 2, 2), cbd.dtypes.float8_e8m0),
                           cbd.dtypes.int64, cbd.dtypes.int64, cbd.dtypes.int64, cbd.dtypes.int64, cbd.dtypes.int64,
                           cbd.dtypes.int64, fake((metadata_rows, METADATA_FIELDS), cbd.dtypes.int32),
                           fake((query_rows_dim, N2, topk_dim), cbd.dtypes.int32),
                           fake((query_rows_dim, N2, topk_dim), cbd.dtypes.bfloat16), cbd.dtypes.int64,
                           cbd.dtypes.int64,
                           fake((key_rows_dim, 1, PACKED_D), cbd.dtypes.uint8, stride=(key_stride_dim, PACKED_D, 1)),
                           fake((key_rows_dim, 1, 2, 2), cbd.dtypes.uint8, stride=(scale_stride_dim, 4, 2, 1)),
                           fake((cbd.Dim("PROFILE_VALUE_ROWS", min=0), N2, topk_dim), cbd.dtypes.bfloat16),
                           topk_capacity, candidate_capacity)
    return compiled
