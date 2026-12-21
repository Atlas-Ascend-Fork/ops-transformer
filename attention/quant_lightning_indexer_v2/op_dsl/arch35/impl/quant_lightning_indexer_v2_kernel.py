# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# fmt: off
"""QLIv2 任务调度、Cube/Vector 同步及编译入口。"""

from __future__ import annotations

import threading
from typing import NamedTuple

import cannbotdsl as cbd
import cannbotdsl.reg as reg

from . import quant_lightning_indexer_v2_common as qlicommon
from . import quant_lightning_indexer_v2_cube as qlicube
from . import quant_lightning_indexer_v2_topk as qlitopk
from . import quant_lightning_indexer_v2_vector1 as qlivector1


@cbd.jit
def _packed_query_rows(length, cap):
    groups = max(1, (length + cap - 1) // cap)
    return 2 * max(1, (length + 2 * groups - 1) // (2 * groups))


class _QliInputs(NamedTuple):
    query: object
    key: object
    weights: object
    query_scale: object
    key_scale: object
    key_stride0: object
    key_dequant_scale_stride0: object
    block_table: object
    key_capacity: object


class _TaskOutputs(NamedTuple):
    key_out: object
    candidate_key_out: object
    sparse_indices: object
    sparse_value_bits: object
    candidate_indices: object
    candidate_value_bits: object
    candidate_length: object


class _TaskSchedule(NamedTuple):
    batch_idx: object
    public_row_base: object
    query_offset: object
    task_span_count: object
    task_active_count: object
    used_q: object
    actual_s2: object
    cmp_residual: object
    workspace_task_idx: object
    tokens: object
    tile_begin: object
    tile_end: object
    merge_mode: object


class _FinalOutputs(NamedTuple):
    final_indices: object
    final_bits: object
    final_candidates: object
    final_candidate_bits: object


class _EmptyGroupSchedule(NamedTuple):
    marker: object
    total_q: object
    batch_count: object
    tokens: object


class _KernelSchedule(NamedTuple):
    total_q: object
    batch_count: object
    tokens: object
    metadata: object


class _QliScoreComputer:
    """M64/N512，将每个查询块的 Cube 结果交给一个 AIV，由 Vector1 成对打分。"""

    def __init__(self, key_copy_rows, pa_block_size, n1, tnd_layout, mask_mode, cmp_ratio, candidate_enabled,
                 candidate_topk, active_heads):
        self.cube = qlicube.QliCube(key_copy_rows, pa_block_size, n1, tnd_layout, candidate_enabled, active_heads)
        ub = qlicommon.UbWorkspace()
        slot0 = ub.buffer((64, qlicommon.SCORE_TILE_COLUMNS), cbd.dtypes.bfloat16)
        slot1 = ub.buffer((64, qlicommon.SCORE_TILE_COLUMNS), cbd.dtypes.bfloat16)
        slot2 = ub.buffer((64, qlicommon.SCORE_TILE_COLUMNS), cbd.dtypes.bfloat16)
        self.vector1 = qlivector1.QliVector1(ub, n1, mask_mode, cmp_ratio, candidate_enabled,
                                             candidate_topk, active_heads)
        self.score_end = ub.end
        self.qk_slots = (slot0, slot1, slot2, slot1)

    @cbd.jit
    def process_tiles(self, inputs: _QliInputs, outputs: _TaskOutputs, schedule: _TaskSchedule):
        self.cube.load_micro_query(inputs.query, inputs.query_scale, schedule.public_row_base, schedule.task_span_count)
        self.vector1.load_weights(inputs.weights, schedule.public_row_base, schedule.task_span_count)
        # TND 的 K 起点整组不变，PA 按批次查页表。
        key_base = schedule.batch_idx
        if cbd.const_expr(self.cube.tnd_layout):
            key_base = schedule.batch_idx * inputs.key_capacity
            if inputs.block_table.shape[0] > 0:
                key_base = cbd.dtypes.int64(inputs.block_table[schedule.batch_idx])
        rows = self.cube.rows_per_tile
        groups = (schedule.task_span_count + rows - 1) // rows
        # 用一段计算覆盖 K 的搬运。每块计算组数越多，所需的预取距离越短。
        # K 块在 metadata 中占两个单位，当前块还要保留一个 L1 槽。
        prefetch_span = 2 * (1 + (qlicommon.KEY_L1_DEPTH - 2) // max(groups, 1))
        preload_end = min(schedule.tile_end, schedule.tile_begin + prefetch_span)
        for preload in cbd.range(schedule.tile_begin, preload_end, 2, unroll=1):
            self.cube.prefetch_key(inputs.key, inputs.key_scale, inputs.block_table, key_base,
                                   schedule.actual_s2, inputs.key_stride0, inputs.key_dequant_scale_stride0,
                                   preload)
        # 奇数组跨 K 块轮换起始 AIV，两边按相同次序交接。
        flip = cbd.dtypes.int32(groups % 2)
        first_aiv = cbd.dtypes.int32(0)
        subblock = cbd.dtypes.int32(cbd.get_subblock_id())
        for token_tile in cbd.range(schedule.tile_begin, schedule.tile_end, 2, unroll=1):
            key_read = self.cube.load_key_l0b()
            next_tile = token_tile + prefetch_span
            if next_tile < schedule.tile_end:
                self.cube.prefetch_key(inputs.key, inputs.key_scale, inputs.block_table, key_base,
                                       schedule.actual_s2, inputs.key_stride0, inputs.key_dequant_scale_stride0,
                                       next_tile)
            for group in cbd.range_constexpr(qlicommon.MAX_QUERY_ROWS_PER_TASK // self.cube.rows_per_tile):
                if schedule.task_span_count > rows * group:
                    target_aiv = first_aiv ^ cbd.dtypes.int32(group % 2)
                    qk_slot = self.qk_slots[group]
                    self.cube.compute_tile_qk(group, key_read, target_aiv, qk_slot, schedule.task_span_count)
                    if subblock == target_aiv:
                        for local in cbd.range_constexpr(self.cube.rows_per_tile // 2):
                            if cbd.const_expr(local == 0):
                                self.vector1.process_vector1(qk_slot, rows * group, token_tile, outputs, schedule, 0)
                            elif schedule.task_span_count > rows * group + 2 * local:
                                self.vector1.process_vector1(qk_slot, rows * group + 2 * local, token_tile, outputs,
                                                           schedule, 2 * local)
            first_aiv = first_aiv ^ flip


class QliFusedKernel:
    """调度每个 metadata 任务的 CV 流水、TopK 和跨核归并。"""

    def __init__(self, topk, candidate_enabled, candidate_topk, mask_mode, cmp_ratio, has_cu_seqlens_q, has_seqused_q,
                 has_seqused_k, has_block_table, key_copy_rows, pa_block_size, n1, ld_enabled, output_offset_address,
                 return_values, active_heads, tnd_layout=False, rank=None):
        self.tnd_layout = bool(tnd_layout)
        self.output_offset_address = output_offset_address
        self.ld_enabled = ld_enabled
        self.return_values = return_values
        self.n1 = int(n1)
        self.query_rows = qlicommon.QUERY_TILE_ROWS
        self.topk_count = topk if rank is None else rank
        self.topk_capacity = topk
        self.candidate_enabled = bool(candidate_enabled)
        self.candidate_topk_count = int(candidate_topk)
        self.mask_mode = mask_mode
        self.cmp_ratio = cmp_ratio
        self.has_cu_seqlens_q = has_cu_seqlens_q
        self.has_seqused_q = has_seqused_q
        self.has_seqused_k = has_seqused_k
        self.has_block_table = has_block_table
        is_static_k512_no_candidate = not candidate_enabled and topk == qlicommon.TOPK_SELECT_K and rank is None
        enable_topk_select = self.n1 == 32 and (
            (topk == qlicommon.TOPK_SELECT_K and (is_static_k512_no_candidate or candidate_enabled))
            or topk == qlicommon.TOPK_SELECT_LARGE_K)
        self.score_computer = _QliScoreComputer(
            key_copy_rows, pa_block_size, n1, self.tnd_layout, mask_mode, cmp_ratio,
            self.candidate_enabled, self.candidate_topk_count, active_heads)
        # 分数经 GM 交接，复用地址时保留流水同步计数器。
        workspace = qlitopk.build_cv_topk_workspace(topk, self.candidate_topk_count, self.candidate_enabled,
                                             is_static_k512_no_candidate)
        # 共享槽在打分数据之后。分数工作区和 Vector1 私有区只在各自阶段使用。
        workspace.score_end = self.score_computer.score_end
        workspace.weight_slots = 2 * self.score_computer.vector1.weight_rows * self.n1
        # 编译期只实例化一个 Token TopK 模板，Candidate 独立选位并复用工作区。
        if enable_topk_select:
            self.topk = qlitopk.QliTopKSelect(topk, workspace, self.candidate_enabled, rank=rank)
        else:
            self.topk = qlitopk.QliRadixTopK(topk, workspace, rank=rank)
        if self.candidate_enabled:
            self.candidate_topk = qlitopk.QliRadixTopK(self.candidate_topk_count, workspace)
            self.candidate_length_ub = workspace.ub.ring((1,), cbd.dtypes.int32)
        self.score_computer.vector1.weight_ub = self.topk.output_value_bits_stage
        self.skip_ld_row_sync = enable_topk_select and is_static_k512_no_candidate
        self.work_rows = qlicommon.MAX_QUERY_ROWS_PER_TASK

    @cbd.jit
    def process_task(self, inputs: _QliInputs, outputs: _TaskOutputs, schedule: _TaskSchedule, visible,
                     has_previous_task):
        if has_previous_task:
            # 下一组 FIXPIPE 写入前，两个 AIV 都须完成上一组 TopK 对 UB 的访问。
            vec_done = cbd.BlockSync("block_vec_to_cube", flag_id=14)
            # 同一 AIV 先完成选位，再由 MTE3 在最后一次搬出后通知 FIXPIPE。
            cbd.ops.sync.vec_sync_notify(cbd.PIPE.V, cbd.PIPE.MTE3, event_id=0)
            cbd.ops.sync.vec_sync_wait(cbd.PIPE.V, cbd.PIPE.MTE3, event_id=0)
            vec_done.arrive(cbd.PIPE.MTE3)
            vec_done.wait(cbd.PIPE.FIXPIPE)
            # 下一组权重搬入与上一组 TopK 输出可能重叠。
            cbd.ops.sync.vec_sync_notify(cbd.PIPE.MTE3, cbd.PIPE.MTE2, event_id=0)
            cbd.ops.sync.vec_sync_wait(cbd.PIPE.MTE3, cbd.PIPE.MTE2, event_id=0)
        # 整组 Token 和候选块都入选且只输出索引时，可直接生成可见前缀。
        prefix_limit = self.topk_count
        if cbd.const_expr(self.candidate_enabled):
            prefix_limit = min(self.topk_count, self.candidate_topk_count * qlicommon.CANDIDATE_BLOCK_SIZE)
        if self.return_values or schedule.merge_mode or visible > prefix_limit:
            self.score_computer.process_tiles(inputs, outputs, schedule)
            scores_ready = cbd.BlockSync("block_vec_to_vec", flag_id=10)
            scores_ready.arrive(cbd.PIPE.MTE3)
            # 两个 AIV 的 GM 交接由 flag 10 负责，本核还需保护直接写索引的路径。
            qlicommon.wait_output_read()
            qlicommon.wait_vector_read()
            scores_ready.wait(cbd.PIPE.MTE2)
        # 整行交给 LD 选位时，候选长度仍由首分片写出。
        if (schedule.merge_mode != qlicommon.LD_FROM_WHOLE_ROW
                or (cbd.const_expr(self.candidate_enabled) and schedule.tile_begin == 0)):
            self._process_topk(inputs.weights, outputs, schedule)
        scores_read = cbd.BlockSync("block_vec_to_vec", flag_id=11)
        scores_read.arrive(cbd.PIPE.MTE2)
        scores_read.wait(cbd.PIPE.MTE3)

    @cbd.jit
    def _process_topk(self, weights, outputs, schedule):
        """按行从 GM 选择 Token，再按需输出 Candidate。"""
        key_out, sparse_indices, sparse_value_bits = (
            outputs.key_out,
            outputs.sparse_indices,
            outputs.sparse_value_bits)
        public_row_base = schedule.public_row_base
        task_span_count, task_active_count = schedule.task_span_count, schedule.task_active_count
        actual_s2 = schedule.actual_s2
        workspace_task_idx = schedule.workspace_task_idx
        tokens, tile_begin, merge_mode = schedule.tokens, schedule.tile_begin, schedule.merge_mode
        task_need_values = cbd.dtypes.int64(1 if merge_mode != 0 else self.return_values)
        block_size = qlicommon.CANDIDATE_BLOCK_SIZE
        all_blocks_fit = actual_s2 <= self.candidate_topk_count * block_size
        # 仅分配本组有效的物理行，奇数行由首个 AIV 多处理一行。
        topk_rows = cbd.dtypes.int32((task_span_count + 1) // 2)
        sync_rows = self.ld_enabled
        if cbd.const_expr(self.skip_ld_row_sync):
            if merge_mode == 1:
                sync_rows = False
        for row_in_subblock in cbd.range(topk_rows, unroll=1):
            local_row = cbd.dtypes.int32(cbd.get_subblock_id() * topk_rows + row_in_subblock)
            tail_row_sync = (
                local_row == task_active_count
                and row_in_subblock != 0
                and self.return_values)
            if sync_rows or tail_row_sync:
                qlicommon.wait_vector_read()
            public_row = cbd.dtypes.int64(local_row)
            workspace_row = workspace_task_idx * self.work_rows + local_row
            full_row_visible = qlicommon.visible_tokens(schedule, local_row, self.mask_mode, self.cmp_ratio)
            start = cbd.dtypes.int32(tile_begin * qlicommon.TILE_N)
            valid_s2 = min(cbd.dtypes.int32(tokens), max(cbd.dtypes.int32(0), full_row_visible - start))
            if local_row < task_span_count:
                if cbd.const_expr(self.candidate_enabled):
                    # 长度和全选前缀使用独立输出槽，首分片可直接写出。
                    if tile_begin == 0:
                        blocks = (full_row_visible + block_size - 1) // block_size
                        length = min(blocks, cbd.dtypes.int32(self.candidate_topk_count))
                        self._store_candidate_length(outputs.candidate_length, public_row_base + local_row, length)
                        if all_blocks_fit:
                            indices = cbd.tile_slice(outputs.candidate_indices, (1, self.candidate_topk_count),
                                                     (public_row, 0))
                            self.candidate_topk.store_index_prefix(indices, length, cbd.dtypes.int32(0))
                output_offset = cbd.dtypes.int32(0)
                if self.output_offset_address != 0 and merge_mode == 0:
                    offsets = cbd.make_tensor(
                        cbd.tensor.make_pointer(cbd.dtypes.int32, cbd.dtypes.int64(self.output_offset_address),
                                                cbd.MemLoc.GM),
                        cbd.make_layout((weights.shape[0], 1), stride=(1, 1)))
                    output_offset = offsets[cbd.dtypes.int64(public_row_base) + public_row, 0]
                # 整行 LD 留下排序键，最终阶段统一选 token。
                if merge_mode != qlicommon.LD_FROM_WHOLE_ROW:
                    if cbd.const_expr(self.topk.dynamic_rank):
                        row_indices = sparse_indices[public_row : public_row + 1, 0 : self.topk_count]
                        row_bits = sparse_value_bits[public_row : public_row + 1, 0 : self.topk_count]
                    else:
                        row_indices = cbd.tile_slice(sparse_indices, (1, self.topk_capacity), (public_row, 0))
                        row_bits = cbd.tile_slice(sparse_value_bits, (1, self.topk_capacity), (public_row, 0))
                    index_base = start + output_offset
                    self.topk.process_topk(key_out, workspace_row, valid_s2, row_indices, row_bits, index_base,
                                           task_need_values, merge_mode)
                if cbd.const_expr(self.candidate_enabled):
                    if not all_blocks_fit and merge_mode < qlicommon.LD_FROM_WHOLE_ROW:
                        self._process_candidate_topk(outputs, schedule, workspace_row, public_row, valid_s2)

    @cbd.jit
    def _process_candidate_topk(self, outputs, schedule, workspace_row, public_row, valid_s2):
        """候选块超过容量，分片选位后按需留出 LD 归并分数。"""
        block_size = qlicommon.CANDIDATE_BLOCK_SIZE
        valid_blocks = (valid_s2 + block_size - 1) // block_size
        self.candidate_topk.select_topk_from_keys(
            outputs.candidate_key_out[workspace_row:, 0:], valid_blocks,
            cbd.tile_slice(outputs.candidate_indices, (1, self.candidate_topk_count), (public_row, 0)),
            cbd.tile_slice(outputs.candidate_value_bits, (1, self.candidate_topk_count), (public_row, 0)),
            cbd.dtypes.int32(schedule.tile_begin * qlicommon.TILE_N // block_size),
            cbd.dtypes.int64(schedule.merge_mode != 0))

    @cbd.jit
    def _store_candidate_length(self, output, row, length):
        slot = self.candidate_length_ub.next_write()
        with cbd.vf(mode="simd"):
            mask = reg.update_mask(1, elem_bits=32)[0]
            reg.vstore(slot, 0, reg.vdups(length, cbd.dtypes.int32, mask=mask), mask)
        cbd.mem_copy(cbd.tile_slice(output, (1,), (row,)), self.candidate_length_ub.next_read())

    @cbd.jit
    def process_empty_task(self, sparse_indices, sparse_value_bits, candidate_indices, candidate_value_bits,
                           candidate_length, public_row_base, task_span_count, initialize_candidate_values):
        for row_in_subblock in cbd.range_constexpr(self.work_rows // 2):
            local_row = cbd.dtypes.int32(cbd.get_subblock_id() * (self.work_rows // 2) + row_in_subblock)
            public_row = cbd.dtypes.int64(local_row)
            if local_row < task_span_count:
                self.topk.store_empty_row(sparse_indices[public_row : public_row + 1, 0 : self.topk_count],
                                          sparse_value_bits[public_row : public_row + 1, 0 : self.topk_count])
                if cbd.const_expr(self.candidate_enabled):
                    candidate_row = cbd.tile_slice(candidate_indices, (1, self.candidate_topk_count), (public_row, 0))
                    if initialize_candidate_values:
                        self.candidate_topk.store_empty_row(candidate_row,
                                                            cbd.tile_slice(candidate_value_bits,
                                                                           (1, self.candidate_topk_count),
                                                                           (public_row, 0)))
                    else:
                        self.candidate_topk.store_empty_indices(candidate_row)
                    self._store_candidate_length(candidate_length, public_row_base + local_row, cbd.dtypes.int32(0))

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
        if self.mask_mode == qlicommon.CAUSAL_MASK and self.cmp_ratio != 1:
            remainder = cmp_residual_k[batch_idx]
        return (begin, end, used_q, actual_s2, remainder)

    @cbd.jit
    def _scheduled_rows(self, used_q, marker):
        width = cbd.dtypes.int32(self.query_rows)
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
        elif self.mask_mode == qlicommon.CAUSAL_MASK:
            empty_rows = max(
                cbd.dtypes.int64(0),
                cbd.dtypes.int64(used_q)
                - cbd.dtypes.int64(actual_s2) * self.cmp_ratio
                - remainder
                + self.cmp_ratio
                - 1)
            empty_groups = min(active_groups, empty_rows // width)
        return empty_groups

    @cbd.jit
    def _initialize_empty_groups(self, sequences: qlicommon.QliSequences, schedule: _EmptyGroupSchedule,
                                 final_outputs: _FinalOutputs, block_table, candidate_length):
        marker, total_q, batch_count, tokens = schedule
        indices, bits, candidates, candidate_bits = final_outputs
        worker = cbd.dtypes.int64(cbd.get_block_idx())
        worker_count = cbd.dtypes.int64(cbd.get_block_num())
        batch_workers = min(cbd.dtypes.int64(batch_count), worker_count)
        batch_lane = worker % batch_workers
        row_worker = worker // batch_workers
        row_workers = (worker_count - 1 - batch_lane) // batch_workers + 1
        row_offset = row_worker * self.query_rows
        row_step = row_workers * self.query_rows
        fixed_q = total_q // batch_count
        batch_idx = batch_lane
        while batch_idx < batch_count:
            begin, end, used_q, actual_s2, remainder = self._batch_geometry(sequences, block_table, batch_idx, fixed_q,
                                                                            tokens)
            width = self._scheduled_rows(used_q, marker)
            active_groups = (cbd.dtypes.int64(used_q) + width - 1) // width
            empty_groups = self._empty_query_groups(used_q, actual_s2, remainder, active_groups, width)
            # These two spans exclude the mixed group handled by the compute path.
            offset = row_offset
            while offset < min(empty_groups * width, end - begin):
                self.process_empty_task(indices[begin + offset :, 0:], bits[begin + offset :, 0:],
                                        candidates[begin + offset :, 0:], candidate_bits[begin + offset :, 0:],
                                        candidate_length, begin + offset,
                                        cbd.dtypes.int32(min(self.query_rows, min(empty_groups * width,
                                                                                  end - begin) - offset)),
                                        False)
                offset += row_step
            offset = active_groups * width + row_offset
            while offset < end - begin:
                self.process_empty_task(indices[begin + offset :, 0:], bits[begin + offset :, 0:],
                                        candidates[begin + offset :, 0:], candidate_bits[begin + offset :, 0:],
                                        candidate_length, begin + offset,
                                        cbd.dtypes.int32(min(self.query_rows, end - begin - offset)), False)
                offset += row_step
            batch_idx += batch_workers

    @cbd.jit
    def process_scheduled_tasks(self, inputs: _QliInputs, outputs: _TaskOutputs, sequences: qlicommon.QliSequences,
                                schedule: _KernelSchedule, merge_outputs: _FinalOutputs):
        block_table = inputs.block_table
        (
            key_out,
            candidate_key_out,
            sparse_indices,
            sparse_value_bits,
            candidate_indices,
            candidate_value_bits,
            candidate_length) = outputs
        total_q, batch_count, tokens, metadata = schedule
        final_indices, final_bits, final_candidates, final_candidate_bits = merge_outputs
        marker = metadata[qlicommon.METADATA_ROWS - 1, qlicommon.QUERY_WIDTH_FIELD]
        # A zero in the reserved word also supports metadata from earlier producers.
        scan_empty_groups = metadata[qlicommon.METADATA_ROWS - 1, qlicommon.SKIP_EMPTY_GROUPS_FIELD] == 0
        has_previous_task = cbd.dtypes.int32(0)
        worker = cbd.dtypes.int64(cbd.get_block_idx())
        shared_scores = qlitopk.whole_score_layout(
            total_q,
            key_out.shape[0],
            self.work_rows,
            tokens,
            metadata,
            self.return_values,
            self.output_offset_address,
            qlitopk.supports_whole_scores(self.topk_capacity, self.candidate_topk_count),
            qlicommon.CANDIDATE_BLOCK_SIZE if self.candidate_enabled else 1,
            self.tnd_layout)
        paired_ends = metadata[qlicommon.METADATA_ROWS - 1, qlicommon.PAIRED_ENDS_FIELD] == 1
        fixed_q = total_q // batch_count
        workspace_cursor = cbd.dtypes.int64(metadata[worker, 7])
        if metadata[worker, 0] != 0:
            first_b = cbd.dtypes.int64(metadata[worker, 1])
            last_b = cbd.dtypes.int64(metadata[worker, 4])
            start_query = metadata[worker, 2]
            start_tile = metadata[worker, 3]
            end_query = metadata[worker, 5]
            end_tile = metadata[worker, 6]
            # A zero-length prefix at the end belongs to the next worker.
            stop_batch = min(last_b + cbd.dtypes.int64(end_query != 0 or end_tile != 0), batch_count)
            for batch_idx in cbd.range(first_b, stop_batch, unroll=1):
                (
                    query_begin,
                    query_end,
                    used_q,
                    actual_s2,
                    remainder) = self._batch_geometry(sequences, block_table, batch_idx, fixed_q, tokens)
                public_tile_rows = self._scheduled_rows(used_q, marker)
                active_groups = (
                    cbd.dtypes.int64(used_q) + public_tile_rows - 1) // public_tile_rows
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
                    if self.mask_mode == qlicommon.CAUSAL_MASK:
                        remaining_rows = used_q - query_offset - active
                        visible = qlicommon.causal_tokens(actual_s2, remaining_rows, self.cmp_ratio, remainder)
                    if active == 0:
                        visible = cbd.dtypes.int32(0)
                    tile_begin = cbd.dtypes.int64(0)
                    tile_end = (cbd.dtypes.int64(visible) + qlicommon.TILE_N - 1) // qlicommon.TILE_N
                    if batch_idx == first_b and ordinal == first_m:
                        tile_begin = cbd.dtypes.int64(start_tile)
                    if batch_idx == last_b and ordinal == last_boundary:
                        tile_end = min(tile_end, cbd.dtypes.int64(end_tile))
                    is_split = (
                        tile_begin > 0
                        or tile_end < (cbd.dtypes.int64(visible) + qlicommon.TILE_N - 1) // qlicommon.TILE_N)
                    row_indices = final_indices[public_row : public_row + self.work_rows, 0 : self.topk_count]
                    row_bits = final_bits[public_row : public_row + self.work_rows, 0 : self.topk_count]
                    row_candidates = cbd.tile_slice(final_candidates[public_row:, 0:],
                                                    (self.work_rows, self.candidate_topk_count), (0, 0))
                    row_candidate_bits = cbd.tile_slice(final_candidate_bits[public_row:, 0:],
                                                        (self.work_rows, self.candidate_topk_count), (0, 0))
                    if is_split:
                        workspace_row = workspace_cursor * self.work_rows
                        if cbd.const_expr(self.topk.dynamic_rank):
                            row_end = workspace_row + self.work_rows
                            row_indices = sparse_indices[workspace_row : row_end, 0 : self.topk_count]
                            row_bits = sparse_value_bits[workspace_row : row_end, 0 : self.topk_count]
                        else:
                            row_indices = cbd.tile_slice(sparse_indices[workspace_row:, 0:],
                                                         (self.work_rows, self.topk_capacity), (0, 0))
                            row_bits = cbd.tile_slice(sparse_value_bits[workspace_row:, 0:],
                                                      (self.work_rows, self.topk_capacity), (0, 0))
                        if cbd.const_expr(self.candidate_enabled):
                            if actual_s2 > self.candidate_topk_count * qlicommon.CANDIDATE_BLOCK_SIZE:
                                shape = (self.work_rows, self.candidate_topk_count)
                                row_candidates = cbd.tile_slice(candidate_indices[workspace_row:, 0:], shape, (0, 0))
                                row_candidate_bits = cbd.tile_slice(candidate_value_bits[workspace_row:, 0:], shape,
                                                                   (0, 0))
                    task_keys = key_out
                    task_blocks = candidate_key_out
                    score_worker = worker
                    merge_mode = cbd.dtypes.int32(is_split)
                    if shared_scores:
                        score_worker = cbd.dtypes.int64(0)
                        if cbd.const_expr(self.candidate_enabled):
                            block_row = 2 * public_row
                            block_col = tile_begin * qlicommon.TILE_N // qlicommon.CANDIDATE_BLOCK_SIZE
                            task_blocks = candidate_key_out[block_row:, block_col:]
                        if cbd.const_expr(self.candidate_enabled) and marker >= 0:
                            task_keys = key_out[worker * self.work_rows :, 0:]
                        else:
                            task_keys = key_out[2 * public_row :, tile_begin * qlicommon.TILE_N :]
                        if is_split:
                            if cbd.const_expr(self.candidate_enabled):
                                if actual_s2 <= qlitopk.whole_score_limit(qlicommon.CANDIDATE_BLOCK_SIZE):
                                    merge_mode = cbd.dtypes.int32(qlicommon.LD_FROM_BLOCK_SCORES)
                                if (
                                    marker < 0
                                    and actual_s2 <= qlicommon.WHOLE_TOKEN_TRUNK):
                                    # 整行 token 与块排序键共用后续的跨核选位阶段。
                                    merge_mode = cbd.dtypes.int32(qlicommon.LD_FROM_WHOLE_ROW)
                            elif actual_s2 <= qlicommon.WHOLE_TOKEN_TRUNK:
                                merge_mode = cbd.dtypes.int32(qlicommon.LD_FROM_WHOLE_ROW)
                    task_outputs = _TaskOutputs(key_out=task_keys, candidate_key_out=task_blocks,
                                                sparse_indices=row_indices, sparse_value_bits=row_bits,
                                                candidate_indices=row_candidates,
                                                candidate_value_bits=row_candidate_bits,
                                                candidate_length=candidate_length)
                    task_schedule = _TaskSchedule(batch_idx=batch_idx, public_row_base=public_row,
                                                  query_offset=query_offset, task_span_count=span,
                                                  task_active_count=active, used_q=used_q, actual_s2=actual_s2,
                                                  cmp_residual=remainder, workspace_task_idx=score_worker,
                                                  tokens=(tile_end - tile_begin) * qlicommon.TILE_N,
                                                  tile_begin=tile_begin, tile_end=tile_end, merge_mode=merge_mode)
                    if (
                        visible > cbd.dtypes.int32(task_schedule.tile_begin * qlicommon.TILE_N)
                        and task_schedule.tile_end > task_schedule.tile_begin):
                        self.process_task(inputs, task_outputs, task_schedule, visible, has_previous_task)
                    else:
                        self.process_empty_task(task_outputs.sparse_indices, task_outputs.sparse_value_bits,
                                                task_outputs.candidate_indices, task_outputs.candidate_value_bits,
                                                task_outputs.candidate_length, task_schedule.public_row_base,
                                                task_schedule.task_span_count, task_schedule.merge_mode)
                    has_previous_task = cbd.dtypes.int32(1)
                    # FD tasks cover active rows only. The first partial owner
                    # initializes inactive public rows directly in the final output.
                    if is_split and tile_begin == 0:
                        for local in cbd.range_constexpr(self.work_rows // 2):
                            r = cbd.dtypes.int32(cbd.get_subblock_id() * (self.work_rows // 2) + local)
                            if r >= active and r < span:
                                row = cbd.dtypes.int64(public_row) + cbd.dtypes.int64(r)
                                self.topk.store_empty_row(final_indices[row : row + 1, 0 : self.topk_count],
                                                          final_bits[row : row + 1, 0 : self.topk_count])
                                if cbd.const_expr(self.candidate_enabled):
                                    shape = (1, self.candidate_topk_count)
                                    self.candidate_topk.store_empty_row(
                                        cbd.tile_slice(final_candidates, shape, (row, 0)),
                                        cbd.tile_slice(final_candidate_bits, shape, (row, 0)))
                    if is_split:
                        workspace_cursor += 1

        if scan_empty_groups:
            self._initialize_empty_groups(
                sequences,
                _EmptyGroupSchedule(marker=marker, total_q=total_q, batch_count=batch_count, tokens=tokens),
                merge_outputs,
                block_table,
                candidate_length)


_COMPILED_KERNEL: dict[tuple[object, ...], object] = {}


_COMPILED_KERNEL_LOCK = threading.Lock()


@cbd.jit
def _key_views(profile_key, profile_key_scale, tnd_key_rows, tnd_scale_rows, tnd_layout: cbd.Constexpr):
    """为 kernel 构造 K 和 scale 的行视图，PA 布局保留物理页跨度。"""
    if cbd.const_expr(tnd_layout):
        key_data = tnd_key_rows
        key_scale_data = tnd_scale_rows.view(dtype=cbd.dtypes.float8_e8m0)
    else:
        page_size = profile_key.shape[1]
        key_bytes = (profile_key.shape[0] - 1) * profile_key.stride[0] + page_size * qlicommon.PACKED_D
        key_data = profile_key.view(key_bytes)
        scale_rows = (profile_key_scale.shape[0] - 1) * (profile_key_scale.stride[0] // 4) + page_size
        key_scale_data = profile_key_scale.view(scale_rows, 2, 2)
    return key_data, key_scale_data


def _make_device_kernel(config, work_rows, dynamic_topk):
    """绑定静态 tile 和 profiling 参数，生成当前配置的设备入口。"""
    (topk_capacity, candidate_enabled, candidate_topk, key_copy_rows, split_count, query_head_count,
     tnd_layout) = config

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
                "block_table"),
            outputs=("final_sparse_indices_data", "profile_sparse_values")
            + (
                ("final_candidate_indices_data", "profile_candidate_length")
                if candidate_enabled
                else ())))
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
        """执行 metadata 调度的 CV 任务并按需归并 LD 分片。"""
        ld_enabled = metadata[qlicommon.LD_RECORD_START, 0] != 0
        topk = (
            cbd.dtypes.int32(final_sparse_indices_data.shape[2])
            if dynamic_topk
            else topk_capacity)
        final_sparse_indices = final_sparse_indices_data.view(total_q, topk)
        sparse_indices = cbd.make_tensor(cbd.tensor.make_pointer(cbd.dtypes.int32,
                                                                 cbd.dtypes.int64(sparse_indices_address),
                                                                 cbd.MemLoc.GM),
                                         cbd.make_layout((worker_count * 2 * work_rows, topk), stride=(topk, 1)))
        sparse_value_bits = cbd.make_tensor(cbd.tensor.make_pointer(cbd.dtypes.uint16,
                                                                    cbd.dtypes.int64(sparse_value_bits_address),
                                                                    cbd.MemLoc.GM),
                                            cbd.make_layout((worker_count * 2 * work_rows, topk), stride=(topk, 1)))
        final_sparse_bits = final_sparse_values_data.view(total_q, topk).view(dtype=cbd.dtypes.uint16)
        final_candidate_indices = final_candidate_indices_data.view(total_q, candidate_topk)
        final_candidate_bits = final_candidate_bits_data
        candidate_indices = cbd.make_tensor(cbd.tensor.make_pointer(cbd.dtypes.int32,
                                                                    cbd.dtypes.int64(candidate_indices_address),
                                                                    cbd.MemLoc.GM),
                                            cbd.make_layout((worker_count * 2 * work_rows, candidate_topk),
                                                            stride=(candidate_topk, 1)))
        candidate_value_bits = cbd.make_tensor(cbd.tensor.make_pointer(cbd.dtypes.uint16,
                                                                       cbd.dtypes.int64(candidate_value_bits_address),
                                                                       cbd.MemLoc.GM),
                                               cbd.make_layout((worker_count * 2 * work_rows, candidate_topk),
                                                               stride=(candidate_topk, 1)))
        query_rows = total_q * query_data.shape[1]
        query = cbd.from_tensor(query_data, layout=cbd.make_layout(
            (query_rows, qlicommon.PACKED_D), stride=(qlicommon.PACKED_D, 1)))
        query_scale = cbd.from_tensor(query_scale_data, layout=cbd.make_layout((query_rows, 4), stride=(4, 1)))
        sequences = qlicommon.QliSequences(cu_seqlens_q, seqused_q, seqused_k, cmp_residual_k)
        QliFusedKernel(topk_capacity, candidate_enabled, candidate_topk, mask_mode, cmp_ratio,
                       cu_seqlens_q.shape[0] > 0, seqused_q.shape[0] > 0, seqused_k.shape[0] > 0,
                       block_table.shape[0] > 0, key_copy_rows,
                       qlicommon.TILE_N if tnd_layout else profile_key.shape[1], query_head_count,
                       ld_enabled, output_offset_address, return_values,
                       cbd.dtypes.int32(query_data.shape[1]) if dynamic_topk else query_head_count, tnd_layout,
                       rank=topk if dynamic_topk else None).process_scheduled_tasks(
            _QliInputs(query=query, key=key_data, weights=weights, query_scale=query_scale, key_scale=key_scale_data,
                       key_stride0=key_stride0, key_dequant_scale_stride0=key_dequant_scale_stride0,
                       block_table=block_table, key_capacity=tokens),
            _TaskOutputs(key_out=key_out, candidate_key_out=candidate_key_out, sparse_indices=sparse_indices,
                         sparse_value_bits=sparse_value_bits, candidate_indices=candidate_indices,
                         candidate_value_bits=candidate_value_bits, candidate_length=candidate_length),
            sequences,
            _KernelSchedule(total_q=total_q, batch_count=batch_count, tokens=tokens, metadata=metadata),
            _FinalOutputs(final_indices=final_sparse_indices, final_bits=final_sparse_bits,
                                final_candidates=final_candidate_indices, final_candidate_bits=final_candidate_bits))
        if ld_enabled:
            cbd.global_sync_all()
            # 跨核同步后，LD 可复用打分和选位阶段的片上空间。
            merge_rows = qlicommon.MergeRows(rows=total_q, fixed_q=total_q // batch_count,
                                             cu_seqlens_q=cu_seqlens_q, workspace_stride=work_rows,
                                             has_cu=cu_seqlens_q.shape[0] > 0)
            fd_row = qlicommon.LD_RECORD_START + cbd.get_block_idx() * 2 + cbd.get_subblock_id()
            fd_tokens = cbd.dtypes.int64(tokens)
            if metadata[fd_row, 0] != 0:
                fd_batch = metadata[fd_row, 1]
                if seqused_k.shape[0] > 0:
                    fd_tokens = cbd.dtypes.int64(seqused_k[fd_batch])
                elif cbd.const_expr(tnd_layout) and block_table.shape[0] > 0:
                    fd_tokens = cbd.dtypes.int64(block_table[fd_batch + 1] - block_table[fd_batch])
            whole_scores = qlitopk.whole_score_layout(total_q, key_out.shape[0], work_rows, tokens, metadata,
                                                      return_values, output_offset_address,
                                                      qlitopk.supports_whole_scores(topk_capacity, candidate_topk),
                                                      qlicommon.CANDIDATE_BLOCK_SIZE if candidate_enabled else 1,
                                                      tnd_layout)
            ld = qlitopk.QliLd(topk_capacity, candidate_enabled, candidate_topk, split_count,
                                rank=topk if dynamic_topk else None)
            token_buffers = qlicommon.MergeBuffers(sparse_indices, sparse_value_bits, final_sparse_indices,
                                                    final_sparse_bits, metadata)
            token_options = qlicommon.MergeOptions(output_offset_address, return_values)
            ld.process_tokens(key_out, token_buffers, merge_rows, sequences, token_options, fd_tokens, whole_scores,
                              mask_mode, cmp_ratio)
            if cbd.const_expr(candidate_enabled):
                # 两次归并共用地址。先保护旧输出，再允许 Candidate 搬入。
                qlicommon.wait_output_read()
                qlicommon.wait_vector_read()
                candidate_buffers = qlicommon.MergeBuffers(candidate_indices, candidate_value_bits,
                                                            final_candidate_indices, final_candidate_bits, metadata)
                ld.process_candidates(candidate_key_out, candidate_buffers, merge_rows, sequences, fd_tokens,
                                      whole_scores, mask_mode, cmp_ratio)

    return quant_lightning_indexer_v2_kernel


def _make_host_launch(device_kernel, candidate_enabled, candidate_topk, split_count, tnd_layout, work_rows):
    """绑定布局和 workspace 配置，生成与设备入口匹配的 host 启动函数。"""
    @cbd.host
    def _run_qli(query_data: cbd.Tensor, weights: cbd.Tensor, query_scale_bytes: cbd.Tensor, cu_seqlens_q: cbd.Tensor,
                 seqused_q: cbd.Tensor, seqused_k: cbd.Tensor, cmp_residual_k: cbd.Tensor, cmp_ratio, mask_mode,
                 block_table: cbd.Tensor, batch_count, tokens, workspace: cbd.Tensor, workspace_address,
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
        key_dequant_scale_stride0 = key_scale_bytes.stride[0] // qlicommon.KEY_SCALE_STORAGE_ROW_ELEMENTS
        query_scale_data = query_scale_bytes.view(dtype=cbd.dtypes.float8_e8m0)
        profile_key_scale = key_scale_bytes.view(dtype=cbd.dtypes.float8_e8m0)
        key_data, key_scale_data = _key_views(profile_key, profile_key_scale, tnd_key_rows, tnd_scale_rows, tnd_layout)

        # 一个 workspace 同时持有 CV 临时张量和 LD 原始地址区域。
        rows = worker_count * work_rows
        padded_tokens = (tokens + qlicommon.TILE_N - 1) // qlicommon.TILE_N * qlicommon.TILE_N
        candidate_columns = (
            padded_tokens // qlicommon.CANDIDATE_BLOCK_SIZE if candidate_enabled else 1)
        offsets = qlicommon.workspace_offsets_jit(rows, padded_tokens, candidate_columns, total_q, candidate_topk, topk)
        # AscendC host lowering in 0.8.4 supports pointer + layout here.
        key_out = cbd.make_tensor(cbd.tensor.make_pointer(cbd.dtypes.uint16, workspace_address, cbd.MemLoc.GM),
                                  cbd.make_layout((rows, padded_tokens), stride=(padded_tokens, 1)))
        candidate_key_out = cbd.make_tensor(cbd.tensor.make_pointer(cbd.dtypes.uint16,
                                                                    workspace_address + offsets.candidate_key,
                                                                    cbd.MemLoc.GM),
                                            cbd.make_layout((rows, candidate_columns), stride=(candidate_columns, 1)))
        final_candidate_bits_data = cbd.make_tensor(cbd.tensor.make_pointer(cbd.dtypes.uint16,
                                                                            workspace_address + offsets.candidate_bits,
                                                                            cbd.MemLoc.GM),
                                                    cbd.make_layout((total_q, candidate_topk),
                                                                    stride=(candidate_topk, 1)))
        if cbd.const_expr(candidate_enabled):
            candidate_length = candidate_length_buffer.view(candidate_length_buffer.shape[0])
            final_candidate_indices_data = candidate_indices_output
        else:
            candidate_length = cbd.make_tensor(cbd.tensor.make_pointer(cbd.dtypes.int32,
                                                                       workspace_address + offsets.disabled_length,
                                                                       cbd.MemLoc.GM),
                                               cbd.make_layout((total_q * split_count,), stride=(1,)))
            # 候选关闭时仍保持设备入参形状；专用区域随工作区释放。
            candidate_address = workspace_address + offsets.candidate_output
            final_candidate_indices_data = cbd.make_tensor(
                cbd.tensor.make_pointer(cbd.dtypes.int32, candidate_address, cbd.MemLoc.GM),
                cbd.make_layout((total_q, qlicommon.N2, 1), stride=(qlicommon.N2, 1, 1)))
        final_sparse_values_data = value_buffer
        sparse_indices_address = workspace_address + offsets.partial_indices
        sparse_value_bits_address = workspace_address + offsets.partial_values
        candidate_indices_address = workspace_address + offsets.partial_candidates
        candidate_value_bits_address = (
            workspace_address + offsets.partial_candidate_bits)
        profile_sparse_values = final_sparse_values_data.view(total_q * return_values, qlicommon.N2, topk)
        profile_candidate_length = candidate_length.view(total_q, qlicommon.N2)
        metadata = metadata_flat.view(qlicommon.METADATA_ROWS, qlicommon.METADATA_FIELDS)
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


def compile_qli(config: qlicommon.RunnerConfig):
    """Compile the dynamic TensorSpec contract using the standard DSL entry."""
    topk_capacity = int(config.topk)
    candidate_enabled = bool(config.candidate_enabled)
    candidate_topk = int(config.candidate_topk)
    query_head_count = int(config.n1)
    tnd_layout = config.tnd_layout
    work_rows = qlicommon.MAX_QUERY_ROWS_PER_TASK
    dynamic_topk = candidate_enabled and candidate_topk == qlicommon.NATIVE_CANDIDATE_TOPK
    kernel_config = config._replace(topk=topk_capacity, n1=query_head_count, candidate_enabled=candidate_enabled,
                                    candidate_topk=candidate_topk)
    device_kernel = _make_device_kernel(kernel_config, work_rows, dynamic_topk)
    launch = _make_host_launch(device_kernel, candidate_enabled, candidate_topk, config.split_count, tnd_layout,
                               work_rows)
    query_rows_dim = cbd.Dim("T1")
    if dynamic_topk:
        query_head_count = cbd.Dim("NQ", min=1, max=qlicommon.MAX_QUERY_HEADS)
    topk_dim = (
        cbd.Dim("TOPK", min=1, max=topk_capacity)
        if dynamic_topk
        else topk_capacity)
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
        cbd.dtypes.int32)
    # Public views retain the original tensor shapes for profiling.
    key_profile_rows = cbd.Dim("PROFILE_KEY_ROWS")
    page_dim = cbd.Dim("PAGE_SIZE", min=16, max=qlicommon.MAX_PA_BLOCK_SIZE)
    key_profile_stride = cbd.Dim("PROFILE_KEY_STRIDE")
    scale_profile_stride = cbd.Dim("PROFILE_SCALE_STRIDE")
    key_profile_shape = (
        (key_profile_rows, qlicommon.N2, qlicommon.PACKED_D)
        if tnd_layout
        else (key_profile_rows, page_dim, qlicommon.N2, qlicommon.PACKED_D))
    key_profile_strides = (
        (key_profile_stride, qlicommon.PACKED_D, 1)
        if tnd_layout
        else (key_profile_stride, qlicommon.PACKED_D, qlicommon.PACKED_D, 1))
    scale_profile_shape = (
        (key_profile_rows, qlicommon.N2, 2, 2)
        if tnd_layout
        else (key_profile_rows, page_dim, qlicommon.N2, 2, 2))
    scale_profile_strides = (
        (scale_profile_stride, 4, 2, 1)
        if tnd_layout
        else (scale_profile_stride, 4, 4, 2, 1))
    compiled = cbd.compile(
        launch,
        fake((query_rows_dim, query_head_count, qlicommon.PACKED_D), cbd.dtypes.uint8),
        fake((query_rows_dim, query_head_count), cbd.dtypes.float32),
        fake((query_rows_dim, query_head_count, 2, 2), cbd.dtypes.uint8),
        cu_spec,
        seqused_q_spec,
        seqused_k_spec,
        residual_spec,
        cbd.dtypes.int32,
        cbd.dtypes.int32,
        block_table_spec,
        cbd.dtypes.int64,
        cbd.dtypes.int64,
        fake(
            (
                cbd.Dim("WORKER_COUNT", min=1, max=qlicommon.MAX_CUBE_WORKERS),
                cbd.Dim("WORKSPACE_PER_CORE")),
            cbd.dtypes.uint16),
        cbd.dtypes.int64,
        fake((partial_rows, qlicommon.N2), cbd.dtypes.int32) if candidate_enabled else None,
        fake((qlicommon.METADATA_ELEMENTS,), cbd.dtypes.int32),
        fake((query_rows_dim, qlicommon.N2, topk_dim), cbd.dtypes.int32),
        fake((query_rows_dim, qlicommon.N2, topk_dim), cbd.dtypes.bfloat16),
        fake((query_rows_dim, qlicommon.N2, candidate_topk), cbd.dtypes.int32)
        if candidate_enabled
        else None,
        cbd.dtypes.int64,
        cbd.dtypes.int64,
        fake(key_profile_shape, cbd.dtypes.uint8, stride=key_profile_strides),
        fake(scale_profile_shape, cbd.dtypes.uint8, stride=scale_profile_strides),
        fake((key_profile_rows, qlicommon.PACKED_D), cbd.dtypes.uint8, stride=(key_profile_stride, 1))
        if tnd_layout
        else None,
        fake((key_profile_rows, 2, 2), cbd.dtypes.uint8, stride=(scale_profile_stride, 2, 1))
        if tnd_layout
        else None,
        repr(tuple(config)))
    return compiled


def get_compiled_kernel(config: qlicommon.RunnerConfig):
    """Cache the dynamic QLI executable, independently of B/T/S2."""
    # DSL native policy is process-wide; never compile a missing runtime binary.
    with _COMPILED_KERNEL_LOCK:
        compiled = _COMPILED_KERNEL.get(config)
        if compiled is None:
            compiled = compile_qli(config)
            _COMPILED_KERNEL[config] = compiled
        return compiled


def clear_caches():
    """Close cached dynamic executables before and after native export."""
    with _COMPILED_KERNEL_LOCK:
        for compiled in _COMPILED_KERNEL.values():
            compiled.close()
        _COMPILED_KERNEL.clear()
