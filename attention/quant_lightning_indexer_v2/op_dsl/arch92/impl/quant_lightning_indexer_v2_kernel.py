# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# fmt: off
"""QLIV2 metadata scheduling and fused device kernel."""

from __future__ import annotations

import cannbotdsl as cbd
from cannbotdsl.ops.sync import vec_sync_notify, vec_sync_wait
from cannbotdsl.tensor import make_pointer

from .quant_lightning_indexer_v2_common import (CANDIDATE_BLOCK_SIZE, DMA_TOPK_SELECT_TOPK, METADATA_ROWS,
                                                OWNER_PACK_ROWS, PACKED_D, QUERY_TILE_ROWS, TILE_N, WHOLE_CANDIDATE_TRUNK,
                                                WHOLE_TOKEN_TRUNK, _EmptyGroupSchedule, _FinalOutputs,
                                                _KernelMergeOutputs, _KernelSchedule, _MergeBuffers, _MergeOptions,
                                                _MergeRows, _QliInputs, _QliSequences, _RunnerConfig, _TaskOutputs,
                                                _TaskSchedule, _packed_query_rows)
from .quant_lightning_indexer_v2_dma_topk import DmaTopKSelector
from .quant_lightning_indexer_v2_merge import (CandidateLdMergeStage, LdMergeStage, _whole_score_layout,
                                               _whole_score_limit)
from .quant_lightning_indexer_v2_metadata_common import METADATA_FIELDS
from .quant_lightning_indexer_v2_owner import OwnerPipeline
from .quant_lightning_indexer_v2_topk import QliRadixTopKSelector, QliRadixTopKWorkspace, make_topk_plan


DMA_TOPK_MIN_TOKENS = 32768


# Split workers write disjoint K intervals of the same row into the existing score arena.
LD_FROM_WHOLE_ROW = 2
LD_FROM_BLOCK_SCORES = 3


class QliFusedKernel:
    """Schedule metadata spans, run the Owner pipeline and select each row’s TopK."""

    def __init__(self, config, topk_plan, mask_mode, cmp_ratio, has_cu_seqlens_q, has_seqused_q, has_seqused_k,
                 has_block_table, pa_block_size, n1, k_capacity, metadata, output_offset_address, return_values,
                 ld_enabled, rank=None):
        self.tnd_layout = config.tnd_layout
        self.output_offset_address = output_offset_address
        self.metadata = metadata
        self.return_values = return_values
        self.ld_enabled = ld_enabled
        self.topk_count = config.topk if rank is None else rank
        self.topk_capacity = config.topk
        self.candidate_enabled = config.candidate_enabled
        self.candidate_topk_count = config.candidate_topk
        self.mask_mode = mask_mode
        self.cmp_ratio = cmp_ratio
        self.has_cu_seqlens_q = has_cu_seqlens_q
        self.has_seqused_q = has_seqused_q
        self.has_seqused_k = has_seqused_k
        self.has_block_table = has_block_table
        self.work_rows = OWNER_PACK_ROWS

        # Bind only the selectors supported by this specialization. The valid S2 and LD split vary per row.
        workspace = QliRadixTopKWorkspace(topk_plan.trunk_len, topk_plan.capacity, pipelined=topk_plan.pipelined,
                                          live_histogram=topk_plan.histogram)
        self.topk = QliRadixTopKSelector(config.topk, workspace, rank=rank)
        if self.candidate_enabled:
            self.candidate_topk = QliRadixTopKSelector(config.candidate_topk, workspace)
        self.topkselect_enabled = topk_plan.dma_enabled
        if self.topkselect_enabled:
            self.dma_topkselect = DmaTopKSelector(self.topk, prefetch=True)

        # The A6 single-AIV specialization only builds the M64/N512 pipeline.
        self.pipeline = OwnerPipeline(config, pa_block_size, has_block_table, mask_mode, cmp_ratio, n1, k_capacity)

    @cbd.jit
    def _use_dma_topk(self, whole_row, valid_s2):
        return (
            cbd.const_expr(self.topkselect_enabled)
            and self.topk_count == DMA_TOPK_SELECT_TOPK
            and whole_row
            and valid_s2 >= DMA_TOPK_MIN_TOKENS
        )

    @cbd.jit
    def _process_nonempty_span(self, inputs: _QliInputs, outputs: _TaskOutputs, schedule: _TaskSchedule,
                               has_previous_span):
        # 完整任务只按公开返回值需求保留分数；LD 分片仍保留归并值。
        (
            batch_idx,
            public_row_base,
            query_offset,
            task_span_count,
            task_active_count,
            used_q,
            actual_s2,
            cmp_residual,
            workspace_task_idx,
            tokens,
            tile_begin,
            tile_end,
            row_ld,
        ) = schedule
        task_need_values = cbd.dtypes.int64(1 if row_ld != 0 else self.return_values)
        tokens = (tile_end - tile_begin) * TILE_N
        candidate_tokens = tokens // CANDIDATE_BLOCK_SIZE
        if has_previous_span != 0:
            # Drain both pipelines before reusing the aliased QK and scoring buffers.
            cbd.cube_sync_all()
            cbd.cube_sync_intra_arrive(cbd.PIPE.FIXPIPE, 14)
            cbd.vec_sync_intra_wait(cbd.PIPE.MTE3, 14)
            cbd.vec_sync_all()
            cbd.vec_sync_intra_arrive(cbd.PIPE.MTE3, 14)
            cbd.cube_sync_intra_wait(cbd.PIPE.FIXPIPE, 14)
        self.pipeline.process_tiles(inputs, outputs, schedule, tokens)
        # Vector writes scores to GM via MTE3. TopK reads aliased views through MTE2 and reuses UB on V.
        vec_sync_notify(cbd.PIPE.MTE3, cbd.PIPE.MTE2, 0)
        vec_sync_wait(cbd.PIPE.MTE3, cbd.PIPE.MTE2, 0)
        vec_sync_notify(cbd.PIPE.MTE3, cbd.PIPE.V, 0)
        vec_sync_wait(cbd.PIPE.MTE3, cbd.PIPE.V, 0)
        topk_rows = task_span_count
        for row_index in cbd.range(topk_rows, unroll=1):
            local_row = cbd.dtypes.int32(row_index)
            owner_tail_sync = (
                local_row == task_active_count
                and row_index != 0
                and self.return_values
            )
            # LD partial results and padded tail rows can reuse the previous row’s output staging buffers.
            if self.ld_enabled or owner_tail_sync:
                cbd.vec_sync_all()
            public_row = cbd.dtypes.int64(local_row)
            workspace_row = workspace_task_idx * self.work_rows + local_row
            valid_s2 = actual_s2
            if self.mask_mode == 3:
                query_in_batch = query_offset + local_row
                valid_s2 = (
                    actual_s2 * self.cmp_ratio
                    + cmp_residual
                    - used_q
                    + query_in_batch
                    + 1
                ) // self.cmp_ratio
                if valid_s2 < 0:
                    valid_s2 = 0
                if valid_s2 > actual_s2:
                    valid_s2 = actual_s2
            if local_row >= task_active_count:
                valid_s2 = 0
            full_row_visible = valid_s2
            valid_s2 = valid_s2 - cbd.dtypes.int32(tile_begin * TILE_N)
            if valid_s2 < 0:
                valid_s2 = cbd.dtypes.int32(0)
            if valid_s2 > cbd.dtypes.int32(tokens):
                valid_s2 = cbd.dtypes.int32(tokens)
            if local_row < task_span_count:
                output_offset = cbd.dtypes.int32(0)
                if self.output_offset_address != 0 and row_ld == 0:
                    offsets = cbd.make_tensor(
                        make_pointer(cbd.dtypes.int32, cbd.dtypes.int64(self.output_offset_address), cbd.MemLoc.GM),
                        cbd.make_layout((inputs.weights.shape[0], 1), stride=(1, 1)),
                    )
                    output_offset = offsets[
                        cbd.dtypes.int64(public_row_base) + public_row, 0
                    ]
                if row_ld != LD_FROM_WHOLE_ROW:
                    self._process_topk(outputs, schedule, public_row, workspace_row, row_index, valid_s2, output_offset,
                                       task_need_values)
                if cbd.const_expr(self.candidate_enabled):
                    self._process_candidate_topk(outputs, schedule, public_row, workspace_row, valid_s2,
                                                 full_row_visible, candidate_tokens)

    @cbd.jit
    def _process_topk(self, outputs, schedule, public_row, workspace_row, row_index, valid_s2, output_offset,
                      task_need_values):
        if cbd.const_expr(self.topk.dynamic_rank):
            row_indices = outputs.sparse_indices[
                public_row : public_row + 1, 0 : self.topk_count
            ]
            row_bits = outputs.sparse_value_bits[
                public_row : public_row + 1, 0 : self.topk_count
            ]
        else:
            row_indices = cbd.tile_slice(outputs.sparse_indices, (1, self.topk_capacity), (public_row, 0))
            row_bits = cbd.tile_slice(outputs.sparse_value_bits, (1, self.topk_capacity), (public_row, 0))
        index_base = cbd.dtypes.int32(schedule.tile_begin * TILE_N) + output_offset
        if self._use_dma_topk(schedule.row_ld == 0, valid_s2):
            causal_topk_boundary = self.mask_mode == 3 and valid_s2 == DMA_TOPK_MIN_TOKENS
            if row_index == 0 or causal_topk_boundary:
                cbd.vec_sync_all()
            if cbd.is_aiv():
                self.dma_topkselect.select_topk_from_gm(outputs.key_out, workspace_row, cbd.dtypes.int64(valid_s2),
                                                        row_indices, row_bits, index_base, task_need_values)
            if cbd.const_expr(self.candidate_enabled):
                cbd.vec_sync_all()
        else:
            self.topk.select_row(outputs.key_out[workspace_row:, 0:], cbd.dtypes.int64(valid_s2), valid_s2, row_indices,
                                 row_bits, index_base, task_need_values)

    @cbd.jit
    def _process_candidate_topk(self, outputs, schedule, public_row, workspace_row, valid_s2, full_row_visible,
                                candidate_tokens):
        all_blocks_fit = (
            schedule.actual_s2 <= self.candidate_topk_count * CANDIDATE_BLOCK_SIZE
        )
        # The first K shard can emit the complete public block list directly.
        select_candidates = (
            not all_blocks_fit and schedule.row_ld != LD_FROM_BLOCK_SCORES
        ) or (all_blocks_fit and schedule.tile_begin == 0)
        if select_candidates:
            visible_for_candidate = valid_s2
            candidate_ld = schedule.row_ld != 0
            if all_blocks_fit:
                visible_for_candidate = full_row_visible
                candidate_ld = False
            valid_candidate_count = (
                visible_for_candidate + CANDIDATE_BLOCK_SIZE - 1
            ) // CANDIDATE_BLOCK_SIZE
            self.candidate_topk.select_candidate_row(
                outputs.candidate_key_out[workspace_row:, 0:],
                candidate_tokens,
                valid_candidate_count,
                cbd.tile_slice(outputs.candidate_indices, (1, self.candidate_topk_count), (public_row, 0)),
                cbd.tile_slice(outputs.candidate_value_bits, (1, self.candidate_topk_count), (public_row, 0)),
                cbd.dtypes.int32(schedule.tile_begin * TILE_N // CANDIDATE_BLOCK_SIZE),
                cbd.dtypes.int64(candidate_ld),
            )

    @cbd.jit
    def process_task(self, inputs: _QliInputs, outputs: _TaskOutputs, schedule: _TaskSchedule, task_valid_s2,
                     has_previous_span):
        if (
            task_valid_s2 > cbd.dtypes.int32(schedule.tile_begin * TILE_N)
            and schedule.tile_end > schedule.tile_begin
        ):
            # Metadata may pack eight public rows. Split them without changing the
            # metadata stride or the merge workspace ABI.
            for row_start in cbd.range(0, schedule.task_span_count, QUERY_TILE_ROWS, unroll=1):
                start = cbd.dtypes.int32(row_start)
                count = min(QUERY_TILE_ROWS, schedule.task_span_count - start)
                active = min(count, max(cbd.dtypes.int32(0), schedule.task_active_count - start))
                self._process_nonempty_span(
                    inputs,
                    _TaskOutputs(
                        key_out=outputs.key_out[start:, 0:],
                        candidate_key_out=outputs.candidate_key_out[start:, 0:],
                        sparse_indices=outputs.sparse_indices[start:, 0:],
                        sparse_value_bits=outputs.sparse_value_bits[start:, 0:],
                        candidate_indices=outputs.candidate_indices[start:, 0:],
                        candidate_value_bits=outputs.candidate_value_bits[
                            start:, 0:
                        ],
                        candidate_length=outputs.candidate_length,
                    ),
                    _TaskSchedule(batch_idx=schedule.batch_idx, public_row_base=schedule.public_row_base + start,
                                  query_offset=schedule.query_offset + start, task_span_count=count,
                                  task_active_count=active, used_q=schedule.used_q, actual_s2=schedule.actual_s2,
                                  cmp_residual=schedule.cmp_residual, workspace_task_idx=schedule.workspace_task_idx,
                                  tokens=schedule.tokens, tile_begin=schedule.tile_begin, tile_end=schedule.tile_end,
                                  row_ld=schedule.row_ld),
                    has_previous_span,
                )
                has_previous_span = cbd.dtypes.int32(1)
        else:
            self.process_empty_task(outputs.sparse_indices, outputs.sparse_value_bits, outputs.candidate_indices,
                                    outputs.candidate_value_bits, outputs.candidate_length, schedule.public_row_base,
                                    schedule.task_span_count, schedule.row_ld)
        return has_previous_span

    @cbd.jit
    def process_empty_task(self, sparse_indices, sparse_value_bits, candidate_indices, candidate_value_bits,
                           candidate_length, public_row_base, task_span_count, initialize_candidate_values):
        for row_index in cbd.range_constexpr(self.work_rows):
            local_row = cbd.dtypes.int32(row_index)
            public_row = cbd.dtypes.int64(local_row)
            if local_row < task_span_count:
                self.topk.write_empty(sparse_indices[public_row : public_row + 1, 0 : self.topk_count],
                                      sparse_value_bits[public_row : public_row + 1, 0 : self.topk_count])
                if cbd.const_expr(self.candidate_enabled):
                    candidate_row = cbd.tile_slice(candidate_indices, (1, self.candidate_topk_count), (public_row, 0))
                    if initialize_candidate_values:
                        self.candidate_topk.write_empty(
                            candidate_row,
                            cbd.tile_slice(candidate_value_bits, (1, self.candidate_topk_count), (public_row, 0)),
                        )
                    else:
                        self.candidate_topk.write_empty_indices(candidate_row)
        if cbd.const_expr(self.candidate_enabled):
            self.pipeline.clear_candidate_lengths(candidate_length, public_row_base, task_span_count)

    @cbd.jit
    def _batch_geometry(self, sequences, block_table, batch_idx, fixed_q, tokens):
        cu_seqlens_q, seqused_q, seqused_k, cmp_residual_k = sequences
        begin = cbd.dtypes.int64(batch_idx) * fixed_q
        end = begin + fixed_q
        if self.has_cu_seqlens_q:
            begin = cbd.dtypes.int64(cu_seqlens_q[batch_idx])
            end = cbd.dtypes.int64(cu_seqlens_q[batch_idx + 1])
        used_q = cbd.dtypes.int32(end - begin)
        if self.has_seqused_q:
            used_q = seqused_q[batch_idx]
        actual_s2 = cbd.dtypes.int32(tokens)
        if self.has_seqused_k:
            actual_s2 = seqused_k[batch_idx]
        elif cbd.const_expr(self.tnd_layout) and self.has_block_table:
            actual_s2 = block_table[batch_idx + 1] - block_table[batch_idx]
        remainder = cbd.dtypes.int32(0)
        if self.mask_mode == 3 and self.cmp_ratio != 1:
            remainder = cmp_residual_k[batch_idx]
        return (begin, end, used_q, actual_s2, remainder)

    @cbd.jit
    def _scheduled_rows(self, used_q, marker):
        width = cbd.dtypes.int32(QUERY_TILE_ROWS)
        if marker < 0:
            width = _packed_query_rows(used_q, -cbd.dtypes.int32(marker))
        elif marker > 0:
            width = cbd.dtypes.int32(marker)
        return width

    @cbd.jit
    def _empty_query_groups(self, used_q, actual_s2, remainder, active_groups, width):
        empty_groups = cbd.dtypes.int64(0)
        if actual_s2 == 0:
            empty_groups = active_groups
        elif self.mask_mode == 3:
            empty_rows = max(
                cbd.dtypes.int64(0),
                cbd.dtypes.int64(used_q)
                - cbd.dtypes.int64(actual_s2) * self.cmp_ratio
                - remainder
                + self.cmp_ratio
                - 1,
            )
            empty_groups = min(active_groups, empty_rows // width)
        return empty_groups

    @cbd.jit
    def _initialize_empty_groups(self, sequences: _QliSequences, schedule: _EmptyGroupSchedule,
                                 final_outputs: _FinalOutputs, block_table, candidate_length):
        total_q, batch_count, tokens = schedule
        indices, bits, candidates, candidate_bits = final_outputs
        worker = cbd.dtypes.int64(cbd.get_block_idx())
        worker_count = cbd.dtypes.int64(cbd.get_block_num())
        batch_workers = min(cbd.dtypes.int64(batch_count), worker_count)
        batch_lane = worker % batch_workers
        row_worker = worker // batch_workers
        row_workers = (worker_count - 1 - batch_lane) // batch_workers + 1
        row_offset = row_worker * QUERY_TILE_ROWS
        row_step = row_workers * QUERY_TILE_ROWS
        marker = self.metadata[METADATA_ROWS - 1, METADATA_FIELDS - 1]
        fixed_q = total_q // batch_count
        batch_idx = batch_lane
        while batch_idx < batch_count:
            begin, end, used_q, actual_s2, remainder = self._batch_geometry(
                sequences, block_table, batch_idx, fixed_q, tokens)
            width = self._scheduled_rows(used_q, marker)
            active_groups = (cbd.dtypes.int64(used_q) + width - 1) // width
            empty_groups = self._empty_query_groups(used_q, actual_s2, remainder, active_groups, width)
            # These two spans exclude the mixed group handled by the compute path.
            offset = row_offset
            while offset < min(empty_groups * width, end - begin):
                self.process_empty_task(
                    indices[begin + offset :, 0:],
                    bits[begin + offset :, 0:],
                    candidates[begin + offset :, 0:],
                    candidate_bits[begin + offset :, 0:],
                    candidate_length,
                    begin + offset,
                    cbd.dtypes.int32(min(QUERY_TILE_ROWS, min(empty_groups * width, end - begin) - offset)),
                    False,
                )
                offset += row_step
            offset = active_groups * width + row_offset
            while offset < end - begin:
                self.process_empty_task(indices[begin + offset :, 0:], bits[begin + offset :, 0:],
                                        candidates[begin + offset :, 0:], candidate_bits[begin + offset :, 0:],
                                        candidate_length, begin + offset,
                                        cbd.dtypes.int32(min(QUERY_TILE_ROWS, end - begin - offset)), False)
                offset += row_step
            batch_idx += batch_workers

    @cbd.jit
    def __call__(self, inputs: _QliInputs, outputs: _TaskOutputs, sequences: _QliSequences, schedule: _KernelSchedule,
                 merge_outputs: _KernelMergeOutputs):
        total_q, batch_count, tokens, metadata = schedule
        final_indices, final_bits, final_candidates, final_candidate_bits = merge_outputs
        marker, scan_empty_groups, paired_ends = self._metadata_flags(metadata)
        self._process_li_records(inputs, outputs, sequences, schedule, merge_outputs, marker, scan_empty_groups,
                                 paired_ends)
        if scan_empty_groups:
            self._initialize_empty_groups(
                sequences,
                _EmptyGroupSchedule(total_q=total_q, batch_count=batch_count, tokens=tokens),
                _FinalOutputs(final_indices=final_indices, final_bits=final_bits, final_candidates=final_candidates,
                              final_candidate_bits=final_candidate_bits),
                inputs.block_table,
                outputs.candidate_length,
            )

    @cbd.jit
    def _metadata_flags(self, metadata):
        marker = metadata[METADATA_ROWS - 1, METADATA_FIELDS - 1]
        # A zero in the reserved word also supports metadata from earlier producers.
        scan_empty_groups = metadata[METADATA_ROWS - 2, METADATA_FIELDS - 1] == 0
        paired_ends = metadata[METADATA_ROWS - 3, METADATA_FIELDS - 1] == 1
        return marker, scan_empty_groups, paired_ends

    @cbd.jit
    def _li_interval(self, metadata, worker):
        return (cbd.dtypes.int64(metadata[worker, 1]), cbd.dtypes.int64(metadata[worker, 4]),
                metadata[worker, 2], metadata[worker, 3], metadata[worker, 5], metadata[worker, 6])

    @cbd.jit
    def _process_li_records(self, inputs, outputs, sequences, schedule, merge_outputs, marker, scan_empty_groups,
                            paired_ends):
        (
            query,
            key,
            weights,
            query_scale,
            key_scale,
            key_stride0,
            key_dequant_scale_stride0,
            block_table,
        ) = inputs
        (
            key_out,
            candidate_key_out,
            sparse_indices,
            sparse_value_bits,
            candidate_indices,
            candidate_value_bits,
            candidate_length,
        ) = outputs
        total_q, batch_count, tokens, metadata = schedule
        final_indices, final_bits, final_candidates, final_candidate_bits = (
            merge_outputs
        )
        has_previous_span = cbd.dtypes.int32(0)
        worker = cbd.dtypes.int64(cbd.get_block_idx())
        shared_scores = _whole_score_layout(
            total_q,
            key_out.shape[0],
            self.work_rows,
            tokens,
            self.ld_enabled,
            self.return_values,
            self.output_offset_address,
            self.topk_capacity <= 2048
            and self.candidate_topk_count <= 2048,
            CANDIDATE_BLOCK_SIZE if self.candidate_enabled else 1,
            self.tnd_layout,
        )
        fixed_q = total_q // batch_count
        workspace_cursor = cbd.dtypes.int64(metadata[worker, 7])
        if metadata[worker, 0] != 0:
            first_b, last_b, start_query, start_tile, end_query, end_tile = self._li_interval(metadata, worker)
            # A zero-length prefix at the end belongs to the next worker.
            stop_batch = min(last_b + cbd.dtypes.int64(end_query != 0 or end_tile != 0), batch_count)
            for batch_idx in cbd.range(first_b, stop_batch, unroll=1):
                (
                    query_begin,
                    query_end,
                    used_q,
                    actual_s2,
                    remainder,
                ) = self._batch_geometry(sequences, block_table, batch_idx, fixed_q, tokens)
                public_tile_rows = self._scheduled_rows(used_q, marker)
                active_groups = (
                    cbd.dtypes.int64(used_q) + public_tile_rows - 1
                ) // public_tile_rows
                empty_groups = cbd.dtypes.int64(0)
                if scan_empty_groups:
                    empty_groups = self._empty_query_groups(used_q, actual_s2, remainder, active_groups,
                                                            public_tile_rows)
                first_m = cbd.dtypes.int64(0)
                last_m = active_groups
                last_boundary = cbd.dtypes.int64(end_query)
                if batch_idx == first_b:
                    first_m = cbd.dtypes.int64(start_query)
                    if marker < 0:
                        first_m = first_m // public_tile_rows
                if batch_idx == last_b:
                    if marker < 0:
                        last_boundary = last_boundary // public_tile_rows
                    last_m = min(active_groups, last_boundary + cbd.dtypes.int64((1 if end_tile > 0 else 0)))
                for ordinal in cbd.range(max(first_m, empty_groups), last_m, unroll=1):
                    m_idx = ordinal
                    if paired_ends:
                        # Adjacent tasks cover opposite ends of the causal sequence.
                        m_idx = ordinal // 2
                        if ordinal % 2 != 0:
                            m_idx = active_groups - 1 - m_idx
                    query_offset = cbd.dtypes.int32(m_idx * public_tile_rows)
                    public_row = cbd.dtypes.int32(query_begin + cbd.dtypes.int64(query_offset))
                    span = cbd.dtypes.int32(min(public_tile_rows, query_end - cbd.dtypes.int64(public_row)))
                    active = min(span, max(cbd.dtypes.int32(0), used_q - query_offset))
                    visible = actual_s2
                    if self.mask_mode == 3:
                        visible = min(
                            actual_s2,
                            max(
                                cbd.dtypes.int32(0),
                                (
                                    actual_s2 * self.cmp_ratio
                                    + remainder
                                    - used_q
                                    + query_offset
                                    + active
                                )
                                // self.cmp_ratio,
                            ),
                        )
                    if active == 0:
                        visible = cbd.dtypes.int32(0)
                    tile_begin = cbd.dtypes.int64(0)
                    tile_end = (cbd.dtypes.int64(visible) + TILE_N - 1) // TILE_N
                    if batch_idx == first_b and ordinal == first_m:
                        tile_begin = cbd.dtypes.int64(start_tile)
                    if batch_idx == last_b and ordinal == last_boundary:
                        tile_end = min(tile_end, cbd.dtypes.int64(end_tile))
                    row_ld = (
                        tile_begin > 0
                        or tile_end < (cbd.dtypes.int64(visible) + TILE_N - 1) // TILE_N
                    )
                    row_indices = final_indices[
                        public_row : public_row + self.work_rows, 0 : self.topk_count
                    ]
                    row_bits = final_bits[
                        public_row : public_row + self.work_rows, 0 : self.topk_count
                    ]
                    row_candidates = cbd.tile_slice(final_candidates[public_row:, 0:],
                                                    (self.work_rows, self.candidate_topk_count), (0, 0))
                    row_candidate_bits = cbd.tile_slice(final_candidate_bits[public_row:, 0:],
                                                        (self.work_rows, self.candidate_topk_count), (0, 0))
                    if row_ld:
                        workspace_row = workspace_cursor * self.work_rows
                        if cbd.const_expr(self.topk.dynamic_rank):
                            row_indices = sparse_indices[
                                workspace_row : workspace_row + self.work_rows,
                                0 : self.topk_count,
                            ]
                            row_bits = sparse_value_bits[
                                workspace_row : workspace_row + self.work_rows,
                                0 : self.topk_count,
                            ]
                        else:
                            row_indices = cbd.tile_slice(sparse_indices[workspace_row:, 0:],
                                                         (self.work_rows, self.topk_capacity), (0, 0))
                            row_bits = cbd.tile_slice(sparse_value_bits[workspace_row:, 0:],
                                                      (self.work_rows, self.topk_capacity), (0, 0))
                        if (
                            cbd.const_expr(self.candidate_enabled)
                            and actual_s2
                            > self.candidate_topk_count * CANDIDATE_BLOCK_SIZE
                        ):
                            row_candidates = cbd.tile_slice(
                                candidate_indices[
                                    workspace_cursor * self.work_rows :, 0:
                                ],
                                (self.work_rows, self.candidate_topk_count),
                                (0, 0),
                            )
                            row_candidate_bits = cbd.tile_slice(
                                candidate_value_bits[
                                    workspace_cursor * self.work_rows :, 0:
                                ],
                                (self.work_rows, self.candidate_topk_count),
                                (0, 0),
                            )
                    task_keys = key_out
                    task_blocks = candidate_key_out
                    score_worker = worker
                    merge_mode = cbd.dtypes.int32(row_ld)
                    if shared_scores:
                        score_worker = cbd.dtypes.int64(0)
                        if cbd.const_expr(self.candidate_enabled):
                            task_blocks = candidate_key_out[
                                2 * public_row :,
                                tile_begin * TILE_N // CANDIDATE_BLOCK_SIZE :,
                            ]
                        if cbd.const_expr(self.candidate_enabled) and marker >= 0:
                            task_keys = key_out[worker * self.work_rows :, 0:]
                        else:
                            task_keys = key_out[2 * public_row :, tile_begin * TILE_N :]
                        if row_ld:
                            if cbd.const_expr(self.candidate_enabled):
                                if actual_s2 <= _whole_score_limit(CANDIDATE_BLOCK_SIZE):
                                    merge_mode = cbd.dtypes.int32(LD_FROM_BLOCK_SCORES)
                                if (
                                    marker < 0
                                    and actual_s2 <= WHOLE_TOKEN_TRUNK
                                    and actual_s2
                                    <= self.candidate_topk_count * CANDIDATE_BLOCK_SIZE
                                ):
                                    # Every candidate fits. Only token scores need a final selection.
                                    merge_mode = cbd.dtypes.int32(LD_FROM_WHOLE_ROW)
                            elif actual_s2 <= WHOLE_TOKEN_TRUNK:
                                merge_mode = cbd.dtypes.int32(LD_FROM_WHOLE_ROW)
                    has_previous_span = self.process_task(
                        inputs,
                        _TaskOutputs(key_out=task_keys, candidate_key_out=task_blocks, sparse_indices=row_indices,
                                     sparse_value_bits=row_bits, candidate_indices=row_candidates,
                                     candidate_value_bits=row_candidate_bits, candidate_length=candidate_length),
                        _TaskSchedule(batch_idx=batch_idx, public_row_base=public_row, query_offset=query_offset,
                                      task_span_count=span, task_active_count=active, used_q=used_q,
                                      actual_s2=actual_s2, cmp_residual=remainder, workspace_task_idx=score_worker,
                                      tokens=tokens, tile_begin=tile_begin, tile_end=tile_end, row_ld=merge_mode),
                        visible,
                        has_previous_span,
                    )
                    # FD tasks cover active rows only. The first partial owner
                    # initializes inactive public rows directly in the final output.
                    if row_ld and tile_begin == 0:
                        for local in cbd.range_constexpr(self.work_rows):
                            r = cbd.dtypes.int32(local)
                            if r >= active and r < span:
                                self.topk.write_empty(
                                    final_indices[
                                        cbd.dtypes.int64(public_row)
                                        + cbd.dtypes.int64(r) : cbd.dtypes.int64(public_row)
                                        + cbd.dtypes.int64(r)
                                        + 1,
                                        0 : self.topk_count,
                                    ],
                                    final_bits[
                                        cbd.dtypes.int64(public_row)
                                        + cbd.dtypes.int64(r) : cbd.dtypes.int64(public_row)
                                        + cbd.dtypes.int64(r)
                                        + 1,
                                        0 : self.topk_count,
                                    ],
                                )
                                if cbd.const_expr(self.candidate_enabled):
                                    self.candidate_topk.write_empty(
                                        cbd.tile_slice(
                                            final_candidates,
                                            (1, self.candidate_topk_count),
                                            (
                                                cbd.dtypes.int64(public_row)
                                                + cbd.dtypes.int64(r),
                                                0,
                                            ),
                                        ),
                                        cbd.tile_slice(
                                            final_candidate_bits,
                                            (1, self.candidate_topk_count),
                                            (
                                                cbd.dtypes.int64(public_row)
                                                + cbd.dtypes.int64(r),
                                                0,
                                            ),
                                        ),
                                    )
                    if row_ld:
                        workspace_cursor += 1


def _make_device_kernel(config: _RunnerConfig, dynamic_topk):
    """Bind a single A6 kernel to the requested TopK and key storage layout."""
    topk_capacity = int(config.topk)
    candidate_enabled = bool(config.candidate_enabled)
    candidate_topk = int(config.candidate_topk)
    topk_plan = make_topk_plan(config, dynamic_topk)
    split_count = config.split_count
    tnd_layout = config.tnd_layout
    work_rows = OWNER_PACK_ROWS

    # The three profile-only tensors below supply the public shapes to ProfileSpec.
    @cbd.kernel(
        profile=cbd.ProfileSpec(
            name="QuantLightningIndexer",
            op_type="QuantLightningIndexer",
            inputs=(
                "query_data",
                "profile_key",
                "weights",
                "query_scale_data",
                "profile_key_scale",
                "cu_seqlens_q",
                "seqused_q",
                "seqused_k",
                "cmp_residual_k",
                "block_table",
            ),
            outputs=("final_sparse_indices_data", "profile_sparse_values")
            + (
                ("final_candidate_indices_data", "profile_candidate_length")
                if candidate_enabled
                else ()
            ),
        )
    )
    def quant_lightning_indexer_v2_kernel(query_data: cbd.Tensor, key_data: cbd.Tensor, weights: cbd.Tensor,
                                          query_scale_data: cbd.Tensor, key_scale_data: cbd.Tensor, key_stride0,
                                          key_dequant_scale_stride0, cu_seqlens_q: cbd.Tensor, seqused_q: cbd.Tensor,
                                          seqused_k: cbd.Tensor, cmp_residual_k: cbd.Tensor, cmp_ratio, mask_mode,
                                          block_table: cbd.Tensor, key_out: cbd.Tensor, candidate_key_out: cbd.Tensor,
                                          sparse_indices_address, sparse_value_bits_address, candidate_indices_address,
                                          candidate_value_bits_address, candidate_length: cbd.Tensor, worker_count,
                                          total_q, batch_count, tokens, metadata: cbd.Tensor,
                                          final_sparse_indices_data: cbd.Tensor, final_sparse_values_data: cbd.Tensor,
                                          final_candidate_indices_data: cbd.Tensor,
                                          final_candidate_bits_data: cbd.Tensor, return_values, output_offset_address,
                                          profile_key: cbd.Tensor, profile_key_scale: cbd.Tensor,
                                          profile_sparse_values: cbd.Tensor, profile_candidate_length: cbd.Tensor):
        ld_start = cbd.get_block_num()
        ld_enabled = metadata[ld_start, 0] != 0
        topk = (
            cbd.dtypes.int32(final_sparse_indices_data.shape[2])
            if dynamic_topk
            else topk_capacity
        )
        final_sparse_indices = final_sparse_indices_data.view(total_q, topk)
        sparse_indices = cbd.make_tensor(
            make_pointer(cbd.dtypes.int32, cbd.dtypes.int64(sparse_indices_address), cbd.MemLoc.GM),
            cbd.make_layout((worker_count * 2 * work_rows, topk), stride=(topk, 1)),
        )
        sparse_value_bits = cbd.make_tensor(
            make_pointer(cbd.dtypes.uint16, cbd.dtypes.int64(sparse_value_bits_address), cbd.MemLoc.GM),
            cbd.make_layout((worker_count * 2 * work_rows, topk), stride=(topk, 1)),
        )
        final_sparse_bits = final_sparse_values_data.view(total_q, topk).view(dtype=cbd.dtypes.uint16)
        final_candidate_indices = final_candidate_indices_data.view(total_q, candidate_topk)
        final_candidate_bits = final_candidate_bits_data
        candidate_indices = cbd.make_tensor(
            make_pointer(cbd.dtypes.int32, cbd.dtypes.int64(candidate_indices_address), cbd.MemLoc.GM),
            cbd.make_layout((worker_count * 2 * work_rows, candidate_topk), stride=(candidate_topk, 1)),
        )
        candidate_value_bits = cbd.make_tensor(
            make_pointer(cbd.dtypes.uint16, cbd.dtypes.int64(candidate_value_bits_address), cbd.MemLoc.GM),
            cbd.make_layout((worker_count * 2 * work_rows, candidate_topk), stride=(candidate_topk, 1)),
        )
        query = cbd.from_tensor(
            query_data, layout=cbd.make_layout((total_q * query_data.shape[1], PACKED_D), stride=(PACKED_D, 1)))
        query_scale = cbd.from_tensor(
            query_scale_data, layout=cbd.make_layout((total_q * query_data.shape[1], 4), stride=(4, 1)))
        key = key_data
        key_scale = key_scale_data
        sequences = _QliSequences(cu_seqlens_q, seqused_q, seqused_k, cmp_residual_k)
        QliFusedKernel(config, topk_plan, mask_mode, cmp_ratio, cu_seqlens_q.shape[0] > 0, seqused_q.shape[0] > 0,
                       seqused_k.shape[0] > 0, block_table.shape[0] > 0, TILE_N if tnd_layout else profile_key.shape[1],
                       query_data.shape[1], tokens, metadata, output_offset_address, return_values, ld_enabled,
                       rank=topk if dynamic_topk else None)(
            _QliInputs(query=query, key=key, weights=weights, query_scale=query_scale, key_scale=key_scale,
                       key_stride0=key_stride0, key_dequant_scale_stride0=key_dequant_scale_stride0,
                       block_table=block_table),
            _TaskOutputs(key_out=key_out, candidate_key_out=candidate_key_out, sparse_indices=sparse_indices,
                         sparse_value_bits=sparse_value_bits, candidate_indices=candidate_indices,
                         candidate_value_bits=candidate_value_bits, candidate_length=candidate_length),
            sequences,
            _KernelSchedule(total_q=total_q, batch_count=batch_count, tokens=tokens, metadata=metadata),
            _KernelMergeOutputs(final_indices=final_sparse_indices, final_bits=final_sparse_bits,
                                final_candidates=final_candidate_indices, final_candidate_bits=final_candidate_bits),
        )
        if ld_enabled:
            cbd.global_sync_all()
            # 显式 UB 视图复用已排空的阶段空间，不重置 RingBuffer 编译期资源。
            fd_row = cbd.dtypes.int64(ld_start + cbd.get_block_idx())
            merge_rows = _MergeRows(rows=total_q, fixed_q=total_q // batch_count, cu_seqlens_q=cu_seqlens_q,
                                    workspace_stride=work_rows, has_cu=cu_seqlens_q.shape[0] > 0, fd_row=fd_row)
            fd_tokens = cbd.dtypes.int64(tokens)
            if metadata[fd_row, 0] != 0:
                fd_batch = metadata[fd_row, 1]
                if seqused_k.shape[0] > 0:
                    fd_tokens = cbd.dtypes.int64(seqused_k[fd_batch])
                elif cbd.const_expr(tnd_layout) and block_table.shape[0] > 0:
                    fd_tokens = cbd.dtypes.int64(block_table[fd_batch + 1] - block_table[fd_batch])
            whole_scores = _whole_score_layout(total_q, key_out.shape[0], work_rows, tokens, ld_enabled, return_values,
                                               output_offset_address, topk_capacity <= 2048 and candidate_topk <= 2048,
                                               CANDIDATE_BLOCK_SIZE if candidate_enabled else 1, tnd_layout)
            blocks_fit = fd_tokens <= candidate_topk * CANDIDATE_BLOCK_SIZE
            native_rows = metadata[METADATA_ROWS - 1, METADATA_FIELDS - 1] < 0
            select_whole_row = (
                whole_scores
                and fd_tokens <= WHOLE_TOKEN_TRUNK
                and (not candidate_enabled or (native_rows and blocks_fit))
            )
            if select_whole_row:
                QliRadixTopKSelector(topk_capacity, None, WHOLE_TOKEN_TRUNK,
                                     rank=topk if dynamic_topk else None).process_whole_row(
                    key_out, final_sparse_indices, metadata, merge_rows, sequences, fd_tokens, mask_mode, cmp_ratio, 1)
            else:
                token_buffers = _MergeBuffers(partial_indices=sparse_indices, partial_bits=sparse_value_bits,
                                              indices=final_sparse_indices, bits=final_sparse_bits, metadata=metadata)
                token_options = _MergeOptions(output_offset_address=output_offset_address, need_values=return_values)
                if cbd.const_expr(candidate_enabled):
                    CandidateLdMergeStage(topk_capacity, split_count, rank=topk if dynamic_topk else None)(
                        token_buffers, merge_rows, token_options)
                else:
                    LdMergeStage(topk, split_count)(token_buffers, merge_rows, token_options)

            if cbd.const_expr(candidate_enabled):
                cbd.vec_sync_all()
                if (
                    metadata[fd_row, 0] != 0
                    and fd_tokens > candidate_topk * CANDIDATE_BLOCK_SIZE
                ):
                    if (
                        whole_scores
                        and fd_tokens <= WHOLE_CANDIDATE_TRUNK * CANDIDATE_BLOCK_SIZE
                    ):
                        QliRadixTopKSelector(candidate_topk, None, WHOLE_CANDIDATE_TRUNK).process_whole_row(
                            candidate_key_out, final_candidate_indices, metadata, merge_rows, sequences, fd_tokens,
                            mask_mode, cmp_ratio, CANDIDATE_BLOCK_SIZE)
                    else:
                        CandidateLdMergeStage(candidate_topk, split_count)(
                            _MergeBuffers(partial_indices=candidate_indices, partial_bits=candidate_value_bits,
                                          indices=final_candidate_indices, bits=final_candidate_bits,
                                          metadata=metadata),
                            merge_rows,
                            _MergeOptions(output_offset_address=0, need_values=0),
                        )

    return quant_lightning_indexer_v2_kernel
