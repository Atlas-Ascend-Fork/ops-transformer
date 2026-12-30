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
    A6_METADATA_AIC_INDEX,
    A6_METADATA_AIV_INDEX,
    A6_METADATA_ELEMENTS,
    LOGICAL_D,
    MAX_PA_BLOCK_SIZE,
    MAX_PARTIALS_PER_WORKER,
    METADATA_FIELDS,
    N1,
    N2,
    KEY_BLOCK_BYTES,
    SCALE_BLOCK_BYTES,
    PACKED_BLOCK_BYTES,
    PACKED_D,
    QK_BUFFER_COUNT,
    INDEX_BYTES,
    PARTIAL_INDEX_OFFSET,
    SCALE_BYTES_PER_TOKEN,
    STAGING_DEPTH,
    STAGING_ROWS,
    STAGING_SCALE_OFFSET,
    TILE_N,
    TOPK_TRUNK_LEN,)

from .quant_sparse_lightning_indexer_vector0 import (
    QsliVector0,
    GatherTask,)

from .quant_sparse_lightning_indexer_cube import QsliCube

from .quant_sparse_lightning_indexer_vector1 import QsliPositionMapper, QsliVector1

from .quant_sparse_lightning_indexer_topk import (
    LdTopKSelector,
    QsliLocalTopKSelector,
    QsliLocalTopKWorkspace,
    QsliOutputWriter,
    LdMergeBuffers,
    LdMergeRows,)


class _Inputs(NamedTuple):
    query: object
    key: object
    key_scale: object  # Combine 传空张量，Dispatch 传独立的 K scale。
    weights: object
    query_scale: object
    candidate_block_indices: object
    candidate_block_length: object


class _Sequences(NamedTuple):
    cu_seqlens_q: object
    seqused_q: object
    key_index: object  # PA 页表或连续 K 的序列前缀。
    seqused_k: object
    cmp_residual_k: object
    output_idx_offset: object


class _Workspace(NamedTuple):
    staging_key: object
    staging_key_fp4: object
    staging_scale: object
    staging_scale_e8m0: object


class _Outputs(NamedTuple):
    sparse_indices: object
    sparse_value_bits: object


class _QSLIMetadata(NamedTuple):
    """本核 LI 任务的起止位置和跨核归并工作区的起始偏移。"""

    enabled: object
    start_batch: object
    start_query: object
    start_tile: object
    end_batch: object
    end_query: object
    end_tile: object
    workspace_offset: object


class _Schedule(NamedTuple):
    query_rows: object
    batch_count: object
    logical_k_capacity: object
    metadata: object
    ld_enabled: object
    return_values: object
    final_indices: object
    final_bits: object
    gather_aligned: object
    gather_l2_ctl: object


class QsliFusedKernel:
    """负责分核区间、预取、QK 流水和局部输出。布局与存储模式在编译时固定。"""

    def __init__(self, paged, combine, topk, topk_capacity, candidate_capacity, mask_mode, cmp_ratio,
                 sequences, page_reciprocal, n1):
        self.paged = paged
        self.combine = combine
        self.cube = QsliCube()
        self.vector0 = QsliVector0(paged, combine, page_reciprocal)
        self.n1 = n1
        self.tile_m = N1
        self.topk_count = topk
        self.mask_mode = mask_mode
        self.cmp_ratio = cmp_ratio
        self.has_cu = sequences.cu_seqlens_q.shape[0] > 0
        self.has_seqused_q = sequences.seqused_q.shape[0] > 0
        self.has_seqused_k = sequences.seqused_k.shape[0] > 0
        # FIXPIPE 与 Vector1 每次各推进一次游标，由 DSL 根据同一槽的写读依赖生成跨核同步。
        self.qk_handoff = cbd.RingBuffer(
            cbd.MemLoc.UB, cbd.dtypes.bfloat16, cbd.make_layout((self.tile_m, TILE_N)), depth=QK_BUFFER_COUNT)

        self.vector1 = QsliVector1(n1)
        self.topk_workspace = QsliLocalTopKWorkspace(TOPK_TRUNK_LEN, topk_capacity)
        self.topk = QsliLocalTopKSelector(topk, topk_capacity, self.topk_workspace)
        self.output_writer = QsliOutputWriter(
            self.topk_count, self.topk.output_idx_stage, self.topk.output_value_bits_stage)
        self.position_mapper = QsliPositionMapper(
            self.topk_count, candidate_capacity, self.topk.output_idx_stage)

    @cbd.jit
    def _process_topk(self, tile_begin, tile_end, sparse_indices, sparse_value_bits, ld_enabled, return_values,
                      output_idx_offset, query_row, row_ld):
        """选取本核可见的 token 并还原逻辑索引。跨核行留到 LD 最后一轮再加输出偏移。"""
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
    def _parse_li_metadata(self, metadata, worker_idx):
        """每核读取一条 LI 分核记录，起止位置均按 Batch、Query、Tile 排列。"""
        record = A6_LI_RECORD_START + worker_idx
        return _QSLIMetadata(
            enabled=metadata[record, 0] != 0,
            start_batch=cbd.dtypes.int64(metadata[record, 1]),
            start_query=cbd.dtypes.int64(metadata[record, 2]),
            start_tile=cbd.dtypes.int64(metadata[record, 3]),
            end_batch=cbd.dtypes.int64(metadata[record, 4]),
            end_query=cbd.dtypes.int64(metadata[record, 5]),
            end_tile=cbd.dtypes.int64(metadata[record, 6]),
            workspace_offset=cbd.dtypes.int64(metadata[record, 7]))

    @cbd.jit
    def _get_metadata_tile_range(self, li_metadata: _QSLIMetadata, batch_idx, m_idx, candidate_length):
        """返回本核在该行的候选 Tile 区间 [begin, end) 和整行 Tile 数，首尾行可同时截断。"""
        tile_begin = cbd.dtypes.int64(0)
        full_tiles = (
            cbd.dtypes.int64(candidate_length) + CANDIDATE_BLOCKS_PER_TILE - 1
        ) // CANDIDATE_BLOCKS_PER_TILE
        tile_end = full_tiles
        if batch_idx == li_metadata.start_batch and m_idx == li_metadata.start_query:
            tile_begin = li_metadata.start_tile
        if batch_idx == li_metadata.end_batch and m_idx == li_metadata.end_query:
            tile_end = min(tile_end, li_metadata.end_tile)
        return tile_begin, tile_end, full_tiles

    @cbd.jit
    def _visible_tokens(self, actual, residual, used_q, m_idx):
        """按压缩比和因果边界求可见 K 长度。超出有效 Q 长度的行不可见。"""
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
        """等待 GM 中的 K 和 scale 就绪，计算 QK 后按分片内的相对位置写入排序键。"""
        self.vector0.wait_staging_ready(candidate_tile)
        staging_row = (
            worker_idx * STAGING_DEPTH + cbd.dtypes.int64(candidate_tile) % STAGING_DEPTH) * TILE_N
        self.cube.compute_qk(
            cbd.tile_slice(workspace.staging_key_fp4[staging_row:, 0:], (TILE_N, LOGICAL_D), (0, 0)),
            cbd.tile_slice(
                workspace.staging_scale_e8m0[staging_row:, 0:, 0:], (TILE_N, 2, 2), (0, 0, 0)),
            self.qk_handoff.next_write())
        self.vector0.signal_staging_consumed(candidate_tile)
        self.vector1.score_tile(self.qk_handoff.next_read(), candidate_tile, candidate_tile - tile_begin)

    @cbd.jit
    def process_scheduled_tasks(self, inputs: _Inputs, sequences: _Sequences, workspace: _Workspace,
                                outputs: _Outputs, schedule: _Schedule):
        """按 LI 记录遍历本核负责的行。预取下一行时保留当前行的候选表，直到 TopK 完成索引还原。"""
        query, weights, query_scale = inputs.query, inputs.weights, inputs.query_scale
        candidate_block_indices = inputs.candidate_block_indices
        candidate_block_length = inputs.candidate_block_length
        cu_seqlens_q, seqused_q = sequences.cu_seqlens_q, sequences.seqused_q
        seqused_k, cmp_residual_k = sequences.seqused_k, sequences.cmp_residual_k
        output_idx_offset = sequences.output_idx_offset
        sparse_indices, sparse_value_bits = outputs
        query_rows, batch_count = schedule.query_rows, schedule.batch_count
        return_values = schedule.return_values
        final_indices, final_bits = schedule.final_indices, schedule.final_bits
        self.vector0.bind(inputs, sequences, schedule)
        partial_indices, partial_bits = sparse_indices, sparse_value_bits
        worker_idx = cbd.dtypes.int64(cbd.get_block_idx())

        li_metadata = self._parse_li_metadata(schedule.metadata, worker_idx)
        if li_metadata.enabled:
            workspace_cursor = li_metadata.workspace_offset
            first_b, last_b = li_metadata.start_batch, li_metadata.end_batch
            # 连续 Combine 每条序列独立补齐。只在本核第一条序列前计算一次块前缀。
            packed_base = cbd.dtypes.int64(0)
            if cbd.const_expr(not self.paged and self.combine):
                if self.has_cu:
                    for b in cbd.range(first_b, unroll=1):
                        tokens = cbd.dtypes.int64(sequences.key_index[b + 1]) - cbd.dtypes.int64(sequences.key_index[b])
                        packed_base += (tokens + CANDIDATE_BLOCK_SIZE - 1) // CANDIDATE_BLOCK_SIZE
                else:
                    packed_base = first_b * (schedule.logical_k_capacity // CANDIDATE_BLOCK_SIZE)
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
                base = cbd.dtypes.int64(0)
                length = cbd.dtypes.int64(schedule.logical_k_capacity)
                if cbd.const_expr(not self.paged):
                    if self.has_cu:
                        base = cbd.dtypes.int64(sequences.key_index[batch_idx])
                        length = cbd.dtypes.int64(sequences.key_index[batch_idx + 1]) - base
                    else:
                        base = batch_idx * length
                    if cbd.const_expr(self.combine):
                        base = packed_base
                        packed_base += (length + CANDIDATE_BLOCK_SIZE - 1) // CANDIDATE_BLOCK_SIZE
                    self.vector0.bind_tnd(inputs, base, length)
                actual = cbd.dtypes.int32(length)
                if self.has_seqused_k:
                    actual = seqused_k[batch_idx]
                residual = cbd.dtypes.int32(0)
                if self.mask_mode == 3 and self.cmp_ratio != 1:
                    residual = cmp_residual_k[batch_idx]
                first_m = cbd.dtypes.int64(0)
                last_m = query_end - query_begin
                if batch_idx == first_b:
                    first_m = li_metadata.start_query
                if batch_idx == last_b:
                    # end_tile 为 0 时分核范围止于 end_query 行首，该行由下一核处理。
                    last_m = li_metadata.end_query + cbd.dtypes.int64((1 if li_metadata.end_tile > 0 else 0))
                # Empty batches must not issue back-to-back MTE2 writes into the
                # same table slot. The first active tile consumes the table after
                # the candidate load's MTE2 -> V wait, before the next overwrite.
                table_loaded = cbd.dtypes.int32(0)
                prefetched_tiles = cbd.dtypes.int64(0)
                for m_idx in cbd.range(first_m, last_m, unroll=1):
                    query_row = query_begin + m_idx
                    candidate_length = cbd.dtypes.int32(candidate_block_length[query_row, 0])
                    tile_begin, tile_end, full_tiles = self._get_metadata_tile_range(
                        li_metadata, batch_idx, m_idx, candidate_length)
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
                    candidate_begin = tile_begin * CANDIDATE_BLOCKS_PER_TILE
                    candidate_end = tile_end * CANDIDATE_BLOCKS_PER_TILE
                    if candidate_length > 0 and tile_end > tile_begin and valid_s2 > 0:
                        if cbd.const_expr(self.paged):
                            if table_loaded == 0:
                                self.vector0.preload_table(sequences.key_index, batch_idx)
                                table_loaded = cbd.dtypes.int32(1)
                        self.position_mapper.count_visible(candidate_block_indices, query_row, candidate_length,
                                                           valid_s2, cbd.dtypes.int32(candidate_begin),
                                                           cbd.dtypes.int32(candidate_end),
                                                           self.vector1.valid_counts)
                        start = query_row * self.n1
                        stop = start + self.n1
                        self.cube.load_query(query[start:stop, None], query_scale[start:stop, None])
                        self.vector1.load_weights(weights, query_row)
                        if prefetched_tiles == 0:
                            self.vector0.prepare_addresses(candidate_block_indices, query_row, candidate_length,
                                                           candidate_begin, candidate_end)
                        for tick in cbd.range(tile_begin, tile_end + 1, unroll=1):
                            if tick < tile_end and tick >= tile_begin + prefetched_tiles:
                                if tick >= tile_begin + STAGING_DEPTH:
                                    self.vector0.wait_staging_reusable(tick)
                                self.vector0.gather(
                                    inputs, sequences, workspace,
                                    GatherTask(query_row, candidate_length, batch_idx, tick, worker_idx, length))
                            if tick > tile_begin:
                                self._score_ready_tile(workspace, worker_idx, tick - 1, tile_begin)

                        for final_tick in cbd.range(
                            max(tile_begin, tile_end - STAGING_DEPTH), tile_end, unroll=1):
                            self.vector0.wait_staging_reusable(final_tick)
                        prefetched_tiles = cbd.dtypes.int64(0)
                        next_m = m_idx + 1
                        if next_m < last_m and next_m < cbd.dtypes.int64(used_q):
                            next_row = query_row + 1
                            next_length = cbd.dtypes.int32(candidate_block_length[next_row, 0])
                            # 同一 Batch 内的下一行不会是本核首行，预取从 Tile 0 开始。
                            _, next_end, _ = self._get_metadata_tile_range(
                                li_metadata, batch_idx, next_m, next_length)
                            next_visible = self._visible_tokens(actual, residual, used_q, next_m)
                            if next_length > 0 and next_end > 0 and next_visible > 0:
                                self.vector0.prepare_addresses(candidate_block_indices, next_row, next_length,
                                                               cbd.dtypes.int64(0),
                                                               next_end * CANDIDATE_BLOCKS_PER_TILE)
                                prefetched_tiles = min(cbd.dtypes.int64(STAGING_DEPTH), next_end)
                                for future_tile in cbd.range(prefetched_tiles, unroll=1):
                                    self.vector0.gather(
                                        inputs, sequences, workspace,
                                        GatherTask(next_row, next_length, batch_idx, future_tile,
                                                   worker_idx, length))
                        self._process_topk(tile_begin, tile_end, sparse_indices, sparse_value_bits,
                                           schedule.ld_enabled, return_values, output_idx_offset, query_row, row_ld)


@cbd.jit
def _bind_workspace(buffer, topk):
    """同一段 GM 在 Vector0 按字节写入，在 Cube 按 FP4 和 E8M0 读取。LD 使用其后的独立区域。"""
    key = cbd.from_tensor(buffer, layout=cbd.make_layout((STAGING_ROWS, PACKED_D)))
    scale = cbd.from_tensor(buffer, offset=STAGING_SCALE_OFFSET,
                            layout=cbd.make_layout((STAGING_ROWS, SCALE_BYTES_PER_TOKEN)))
    key_fp4 = cbd.from_tensor(key, dtype=cbd.dtypes.fp4x2_e2m1, layout=cbd.make_layout((STAGING_ROWS, LOGICAL_D)))
    scale_e8m0 = cbd.from_tensor(scale, dtype=cbd.dtypes.float8_e8m0, layout=cbd.make_layout((STAGING_ROWS, 2, 2)))
    rows = cbd.dtypes.int64(cbd.get_block_num()) * MAX_PARTIALS_PER_WORKER
    partial_layout = cbd.make_layout((rows, topk), stride=(topk, 1))
    indices = cbd.from_tensor(buffer, dtype=cbd.dtypes.int32, offset=PARTIAL_INDEX_OFFSET, layout=partial_layout)
    value_offset = PARTIAL_INDEX_OFFSET + rows * topk * INDEX_BYTES
    bits = cbd.from_tensor(buffer, dtype=cbd.dtypes.uint16, offset=value_offset, layout=partial_layout)
    return _Workspace(key, key_fp4, scale, scale_e8m0), _Outputs(indices, bits)


@cbd.kernel(
    profile=cbd.ProfileSpec(
        name="QuantSparseLightningIndexer",
        op_type="QuantSparseLightningIndexer",
        inputs=("query_data", "key", "key_scale", "weights", "query_scale_data", "candidate_block_indices",
                "candidate_block_length", "cu_seqlens_q", "seqused_q", "key_index", "seqused_k",
                "cmp_residual_k", "output_idx_offset"),
        outputs=("final_sparse_indices_data", "profile_sparse_values"),))
def quant_sparse_lightning_indexer_kernel(
    query_data: cbd.Tensor, key: cbd.Tensor, key_scale: cbd.Tensor, weights: cbd.Tensor,
    query_scale_data: cbd.Tensor, candidate_block_indices: cbd.Tensor, candidate_block_length: cbd.Tensor,
    cu_seqlens_q: cbd.Tensor, seqused_q: cbd.Tensor, key_index: cbd.Tensor, seqused_k: cbd.Tensor,
    cmp_residual_k: cbd.Tensor, cmp_ratio, mask_mode, page_reciprocal, output_idx_offset: cbd.Tensor,
    workspace_buffer: cbd.Tensor, batch_count, logical_k_capacity, metadata: cbd.Tensor,
    final_sparse_indices_data: cbd.Tensor, final_sparse_values_data: cbd.Tensor,
    return_values, gather_aligned, gather_l2_ctl, profile_sparse_values: cbd.Tensor,
    topk_capacity: cbd.Constexpr[int], candidate_capacity: cbd.Constexpr[int],
    paged: cbd.Constexpr[int], combine: cbd.Constexpr[int],
):
    """按编译期布局绑定 K 视图，执行 LI 计算并按需归并跨核 TopK。"""
    query_rows = query_data.shape[0]
    query_scale = cbd.from_tensor(
        query_scale_data, layout=cbd.make_layout((query_rows * query_data.shape[1], 4), stride=(4, 1)))
    if cbd.const_expr(not paged):
        # 保留入口处的原始形状用于 profiling，仅在连续布局内部合并尾轴。
        key = cbd.from_tensor(key, layout=cbd.make_layout((key.shape[0], key.shape[2]), stride=(key.stride[0], 1)))
        if cbd.const_expr(not combine):
            key_scale = cbd.from_tensor(
                key_scale, layout=cbd.make_layout((key_scale.shape[0], 4), stride=(key_scale.stride[0], 1)))
    inputs = _Inputs(query_data.flatten(0, 1), key, key_scale, weights, query_scale,
                     candidate_block_indices, candidate_block_length)
    sequences = _Sequences(cu_seqlens_q, seqused_q, key_index, seqused_k, cmp_residual_k, output_idx_offset)

    ld_start = A6_LI_RECORD_START + cbd.dtypes.int64(metadata[0, A6_METADATA_AIC_INDEX])
    aiv_workers = cbd.dtypes.int64(metadata[0, A6_METADATA_AIV_INDEX])
    ld_enabled = metadata[ld_start, 0] != 0
    topk = final_sparse_indices_data.shape[2]
    final_sparse_indices = final_sparse_indices_data.view(query_rows, topk)
    final_sparse_bits = final_sparse_values_data.view(query_rows, topk).view(dtype=cbd.dtypes.uint16)
    workspace, partial = _bind_workspace(workspace_buffer, topk)
    schedule = _Schedule(query_rows, batch_count, logical_k_capacity, metadata, ld_enabled,
                         return_values, final_sparse_indices, final_sparse_bits, gather_aligned, gather_l2_ctl)
    QsliFusedKernel(paged, combine, topk, topk_capacity, candidate_capacity, mask_mode, cmp_ratio,
                    sequences, page_reciprocal, query_data.shape[1]).process_scheduled_tasks(
        inputs, sequences, workspace, partial, schedule)
    if ld_enabled:
        # LD 需要读取其他核的局部结果，全核同步后才能复用 LI 的片上缓冲。
        cbd.global_sync_all()
        cbd.onchip_rewind(reset_sync_id=True)
        LdTopKSelector(topk, topk_capacity).process_ld_topk(
            LdMergeBuffers(partial_indices=partial.sparse_indices, partial_bits=partial.sparse_value_bits,
                           indices=final_sparse_indices, bits=final_sparse_bits, metadata=metadata),
            LdMergeRows(rows=query_rows, workers=aiv_workers, ld_start=ld_start, cu_seqlens_q=cu_seqlens_q,
                        batch_count=batch_count, output_idx_offset=output_idx_offset))


@cbd.host
def _run_qsli(query_data: cbd.Tensor, key: cbd.Tensor, key_scale: cbd.Tensor, weights: cbd.Tensor,
              query_scale_data: cbd.Tensor, candidate_block_indices: cbd.Tensor, candidate_block_length: cbd.Tensor,
              cu_seqlens_q: cbd.Tensor, seqused_q: cbd.Tensor, key_index: cbd.Tensor, seqused_k: cbd.Tensor,
              cmp_residual_k: cbd.Tensor, cmp_ratio, mask_mode, page_reciprocal, output_idx_offset: cbd.Tensor,
              workspace_buffer: cbd.Tensor, worker_count, batch_count, logical_k_capacity,
              metadata: cbd.Tensor, final_sparse_indices_data: cbd.Tensor, final_sparse_values_data: cbd.Tensor,
              return_values, gather_aligned, gather_l2_ctl,
              topk_capacity: cbd.Constexpr[int], candidate_capacity: cbd.Constexpr[int],
              paged: cbd.Constexpr[int], combine: cbd.Constexpr[int]):
    """每个分核区间启动一对 Cube 和 Vector 核。"""
    # LD 归并始终需要分数缓冲。profiling 只展示对外返回的行数。
    profile_sparse_values = final_sparse_values_data.view(
        query_data.shape[0] * return_values, N2, final_sparse_indices_data.shape[2])
    quant_sparse_lightning_indexer_kernel[worker_count](
        query_data, key, key_scale, weights, query_scale_data, candidate_block_indices, candidate_block_length,
        cu_seqlens_q, seqused_q, key_index, seqused_k, cmp_residual_k, cmp_ratio, mask_mode, page_reciprocal,
        output_idx_offset, workspace_buffer, batch_count, logical_k_capacity, metadata, final_sparse_indices_data,
        final_sparse_values_data, return_values, gather_aligned, gather_l2_ctl, profile_sparse_values,
        topk_capacity, candidate_capacity, paged, combine)


def _compile_kernel(topk_capacity, candidate_capacity, *, paged, combine):
    """绑定布局、存储和容量。序列、页数、步长和 L2 策略均为运行时参数。"""
    fake = cbd.TensorSpec
    rows = cbd.Dim("T1")
    heads = cbd.Dim("NQ", min=1, max=N1)
    topk = cbd.Dim("TOPK", min=1, max=topk_capacity)
    cu = cbd.Dim("CU_LENGTH", min=0)
    stride = cbd.Dim("K_S0")
    if paged:
        pages = cbd.Dim("PA")
        blocks = cbd.Dim("BLOCKS_PER_PAGE", min=2, max=MAX_PA_BLOCK_SIZE // CANDIDATE_BLOCK_SIZE)
        width = PACKED_BLOCK_BYTES if combine else KEY_BLOCK_BYTES
        key = fake((pages, blocks, width), cbd.dtypes.uint8, stride=(stride, width, 1))
        key_index = fake((cbd.Dim("BLOCK_TABLE_ROWS", min=0), cbd.Dim("MAX_BLOCKS")), cbd.dtypes.int32)
    else:
        count = cbd.Dim("T2")
        width = PACKED_BLOCK_BYTES if combine else PACKED_D
        key = fake((count, N2, width), cbd.dtypes.uint8, stride=(stride, width, 1))
        key_index = fake((cu,), cbd.dtypes.int32)
    if combine:
        key_scale = fake((0, N2, 2, 2), cbd.dtypes.uint8)
    elif paged:
        key_scale = fake((pages, blocks, SCALE_BLOCK_BYTES), cbd.dtypes.uint8,
                         stride=(cbd.Dim("KS_S0"), SCALE_BLOCK_BYTES, 1))
    else:
        key_scale = fake((count, N2, 2, 2), cbd.dtypes.uint8, stride=(cbd.Dim("KS_S0"), 4, 2, 1))
    return cbd.compile(
        _run_qsli,
        fake((rows, heads, PACKED_D), cbd.dtypes.uint8), key, key_scale,
        fake((rows, heads), cbd.dtypes.float32),
        fake((rows, heads, 2, 2), cbd.dtypes.float8_e8m0),
        fake((rows, N2, candidate_capacity), cbd.dtypes.int32),
        fake((rows, N2), cbd.dtypes.int32), fake((cu,), cbd.dtypes.int32),
        fake((cbd.Dim("SEQUSED_Q_LENGTH", min=0),), cbd.dtypes.int32), key_index,
        fake((cbd.Dim("SEQUSED_K_LENGTH", min=0),), cbd.dtypes.int32),
        fake((cbd.Dim("RESIDUAL_LENGTH", min=0),), cbd.dtypes.int32),
        cbd.dtypes.int32, cbd.dtypes.int32, cbd.dtypes.uint32,
        fake((cbd.Dim("OFFSET_ROWS", min=0), N2), cbd.dtypes.int32),
        fake((cbd.Dim("WORKSPACE_BYTES"),), cbd.dtypes.uint8),
        cbd.dtypes.int64, cbd.dtypes.int64, cbd.dtypes.int64,
        fake((A6_METADATA_ELEMENTS // METADATA_FIELDS, METADATA_FIELDS), cbd.dtypes.int32),
        fake((rows, N2, topk), cbd.dtypes.int32), fake((rows, N2, topk), cbd.dtypes.bfloat16),
        cbd.dtypes.int64, cbd.dtypes.int32, cbd.dtypes.int32,
        topk_capacity, candidate_capacity, int(paged), int(combine))
