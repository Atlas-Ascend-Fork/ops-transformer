# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# fmt: off
"""QLIv2 加权评分、排序键和 Candidate 块评分。"""

from __future__ import annotations

import cannbotdsl as cbd
import cannbotdsl.reg as reg

from . import quant_lightning_indexer_v2_common as qlicommon


class QliVector1:
    def __init__(self, ub, n1, mask_mode, cmp_ratio, candidate_enabled, candidate_topk_count, active_heads):
        self.mask_mode = mask_mode
        self.cmp_ratio = cmp_ratio
        self.candidate_enabled = candidate_enabled
        self.candidate_topk_count = candidate_topk_count
        self.n1 = active_heads
        self.head_capacity = int(n1)
        # 权重按连续的 64 个 FP32 转换，末次加载也在槽内。仅消费实际行，N1=32 时每次两行。
        self.weight_chunks = qlicommon.ceil_div(qlicommon.MAX_QUERY_ROWS_PER_TASK * n1, 64)
        self.weight_rows = qlicommon.ceil_div(self.weight_chunks * 64, n1)
        self.packed_weight = ub.buffer((self.weight_chunks, 64), cbd.dtypes.bfloat16)
        self.key_ub = ub.ring((2, qlicommon.SCORE_TILE_COLUMNS), cbd.dtypes.uint16, depth=2)

        if self.candidate_enabled:
            self.candidate_keys_ub = ub.ring((128,), cbd.dtypes.uint16, depth=1)

    @cbd.jit
    def load_weights(self, weights, public_row_base, task_span_count):
        layout = cbd.make_layout((self.weight_rows, self.n1))
        dst = cbd.from_tensor(self.weight_ub.next_write(), dtype=cbd.dtypes.float32, layout=layout)
        cbd.mem_copy(dst[:task_span_count, None],
                     weights[public_row_base : public_row_base + task_span_count, None])
        weight_read = cbd.from_tensor(self.weight_ub.next_read(), dtype=cbd.dtypes.float32, layout=layout)
        with cbd.vf(mode="simd"):
            mask32 = reg.update_mask(64, elem_bits=32)[0]
            mask16 = reg.update_mask(64, elem_bits=16)[0]
            for chunk in cbd.range_constexpr(self.weight_chunks):
                weight_reg = reg.vload(weight_read, chunk * 64)
                weight = reg.vcast(weight_reg, cbd.dtypes.bfloat16, mask=mask32, reg_layout=reg.RegLayout.ZERO)
                packed = reg.vpack(reg.vreinterpret_lanes(weight, cbd.dtypes.uint32), cbd.dtypes.uint16, part="lower")
                reg.vstore(self.packed_weight, chunk * 64, reg.vreinterpret(packed, cbd.dtypes.bfloat16), mask16)
            reg.vmem_bar("vst_vld")

    @cbd.jit
    def _pairwise_max(self, left, right, mask):
        even, odd = reg.vdeinterleave(left, right)
        return reg.vmax(even, odd, mask=mask)

    @cbd.jit
    def _candidate_block_maxima(self, keys, row_offset, block_mask):
        """将 512 个排序键按相邻 8 个归约为 64 个候选块最大值。"""
        full_mask = reg.update_mask(128, elem_bits=16)[0]
        first = self._pairwise_max(reg.vload(keys, row_offset), reg.vload(keys, row_offset + 128), full_mask)
        second = self._pairwise_max(reg.vload(keys, row_offset + 256), reg.vload(keys, row_offset + 384), full_mask)
        quads = self._pairwise_max(first, second, full_mask)
        return self._pairwise_max(quads, quads, block_mask)

    @cbd.jit
    def _weighted_pair_vf(self, qk, base, stride, weight, lo, hi, mask):
        first = reg.vload(qk, base)
        lo = reg.vmula(lo, first, weight, mask=mask)
        hi = reg.vmula(hi, reg.vload(qk, base + stride), weight, mask=mask)
        return lo, hi

    @cbd.jit
    def _score_head_groups_vf(self, qk, mask, first_weight_row, paired: cbd.Constexpr, tile_row: cbd.Constexpr,
                              heads):
        """对一个 QK tile 沿 head 做 BF16 加权累加。

        rowR_accS 对应 tile 内第 R 个 query 行的第 S 个 K 向量段，下标从 0 开始。
        相邻向量段的步长由 Cube 布局决定，返回值按 Query 行分组。
        """
        zero = reg.vdups(0.0, cbd.dtypes.bfloat16, mask=mask)
        row0_acc0, row0_acc1, row0_acc2, row0_acc3 = zero, zero, zero, zero
        row1_acc0, row1_acc1, row1_acc2, row1_acc3 = zero, zero, zero, zero
        columns, stride = qlicommon.SCORE_TILE_COLUMNS, 128
        for head in cbd.range(heads, unroll=4):
            w0 = reg.vload_broadcast(self.packed_weight, first_weight_row * heads + head)
            base = (tile_row * heads + head) * columns
            row0_acc0, row0_acc1 = self._weighted_pair_vf(qk, base, stride, w0, row0_acc0, row0_acc1, mask)
            row0_acc2, row0_acc3 = self._weighted_pair_vf(qk, base + 256, stride, w0, row0_acc2, row0_acc3, mask)
            if cbd.const_expr(paired):
                w1 = reg.vload_broadcast(self.packed_weight, (first_weight_row + 1) * heads + head)
                base1 = ((tile_row + 1) * heads + head) * columns
                row1_acc0, row1_acc1 = self._weighted_pair_vf(qk, base1, stride, w1, row1_acc0, row1_acc1, mask)
                row1_acc2, row1_acc3 = self._weighted_pair_vf(qk, base1 + 256, stride, w1, row1_acc2, row1_acc3, mask)
        return (
            (row0_acc0, row0_acc1, row0_acc2, row0_acc3),
            (row1_acc0, row1_acc1, row1_acc2, row1_acc3))

    @cbd.jit
    def _store_score_row_vf(self, keys, scores, offset: cbd.Constexpr, mask):
        # 每行四组 128 个分数，先统一正负零，再编码为有序 uint16 键。
        for part in cbd.range_constexpr(4):
            score = reg.vadds(scores[part], 0.0, mask=mask)
            reg.vstore(keys, offset + part * 128, qlicommon.encode_bf16_sort_key(score, mask), mask)

    # 处理单 Vector 接收的 M64/N512 结果，完成两行加权评分。
    @cbd.jit
    def score(self, qk_handoff, query_start, paired: cbd.Constexpr, tile_row: cbd.Constexpr):
        key_write = self.key_ub.next_write()
        # 满槽时让编译器按静态头数展开，未满时仅累加有效头。
        if self.n1 == self.head_capacity:
            self._score_rows(qk_handoff, key_write, query_start, paired, tile_row, self.head_capacity)
        else:
            self._score_rows(qk_handoff, key_write, query_start, paired, tile_row, self.n1)

    @cbd.jit
    def _score_rows(self, qk_handoff, key_write, query_start, paired: cbd.Constexpr, tile_row: cbd.Constexpr, heads):
        with cbd.vf(mode="simd"):
            mask16 = reg.update_mask(128, elem_bits=16)[0]
            row0, row1 = self._score_head_groups_vf(qk_handoff, mask16, query_start, paired, tile_row, heads)
            self._store_score_row_vf(key_write, row0, 0, mask16)
            if cbd.const_expr(paired):
                self._store_score_row_vf(key_write, row1, qlicommon.SCORE_TILE_COLUMNS, mask16)
            reg.vmem_bar("vst_vld")

    @cbd.jit
    def process_vector1(self, qk_slot, query_start, token_tile, outputs, schedule, tile_row: cbd.Constexpr):
        rows_to_store = min(2, schedule.task_span_count - query_start)
        if rows_to_store == 2:
            self.score(qk_slot, query_start, True, tile_row)
        else:
            self.score(qk_slot, query_start, False, tile_row)
        row_base = schedule.workspace_task_idx * qlicommon.MAX_QUERY_ROWS_PER_TASK + query_start
        col = (token_tile - schedule.tile_begin) * qlicommon.TILE_N
        keys = self.key_ub.next_read()
        col_end = min(col + qlicommon.SCORE_TILE_COLUMNS, schedule.tokens)
        cbd.mem_copy(outputs.key_out[row_base : row_base + rows_to_store, col : col_end],
                     keys[None, : min(qlicommon.SCORE_TILE_COLUMNS, schedule.tokens - col)])
        if cbd.const_expr(self.candidate_enabled):
            if schedule.actual_s2 > self.candidate_topk_count * qlicommon.CANDIDATE_BLOCK_SIZE:
                self._store_candidate_scores(keys, row_base, col, rows_to_store, query_start, token_tile,
                                             outputs, schedule)

    @cbd.jit
    def _store_candidate_scores(self, keys, row_base, col, rows_to_store, query_start, token_tile, outputs, schedule):
        first_visible = qlicommon.visible_tokens(schedule, query_start, self.mask_mode, self.cmp_ratio)
        # 两行都含 64 个完整可见块时，合并为一次向量计算和一次跨行搬运。
        store_pair_scores = (
            rows_to_store == 2
            and query_start + 2 <= schedule.task_active_count
            and col + qlicommon.SCORE_TILE_COLUMNS <= schedule.tokens
            and token_tile * qlicommon.TILE_N + qlicommon.SCORE_TILE_COLUMNS <= first_visible)
        if store_pair_scores:
            dst = self.candidate_keys_ub.next_write()
            with cbd.vf(mode="simd"):
                mask = reg.update_mask(64, elem_bits=16)[0]
                for i in cbd.range_constexpr(2):
                    maximum = self._candidate_block_maxima(keys, i * qlicommon.SCORE_TILE_COLUMNS, mask)
                    reg.vstore(dst, i * 64, maximum, mask)
            offset = col // qlicommon.CANDIDATE_BLOCK_SIZE
            cbd.mem_copy(outputs.candidate_key_out[row_base : row_base + 2, offset : offset + 64],
                         cbd.from_tensor(self.candidate_keys_ub.next_read(), layout=cbd.make_layout((2, 64))))
        else:
            for local in cbd.range(rows_to_store, unroll=1):
                row = query_start + local
                visible = qlicommon.visible_tokens(schedule, row, self.mask_mode, self.cmp_ratio)
                # 只读可见块。完整块之后的首个位置若入选，恰是需要置为正无穷的尾块。
                block_size = qlicommon.CANDIDATE_BLOCK_SIZE
                start_block = cbd.dtypes.int32(token_tile * qlicommon.TILE_N // block_size)
                partial = min(cbd.dtypes.int32(64), max(cbd.dtypes.int32(0), visible // block_size - start_block))
                dst = self.candidate_keys_ub.next_write()
                with cbd.vf(mode="simd"):
                    mask = reg.update_mask(64, elem_bits=16)[0]
                    lanes = reg.varange(0, cbd.dtypes.uint16)
                    maximum = self._candidate_block_maxima(keys, local * qlicommon.SCORE_TILE_COLUMNS, mask)
                    maximum = reg.vselect(reg.vdups(65408, cbd.dtypes.uint16, mask=mask), maximum,
                                          cond_mask=reg.veqs(lanes, partial, mask=mask))
                    reg.vstore(dst, 0, maximum, mask)
                offset = col // qlicommon.CANDIDATE_BLOCK_SIZE
                store_count = min(64, (schedule.tokens - col) // qlicommon.CANDIDATE_BLOCK_SIZE)
                cbd.mem_copy(
                    cbd.from_tensor(outputs.candidate_key_out[row_base + local :, offset:],
                                    layout=cbd.make_layout((store_count,), stride=(1,))),
                    self.candidate_keys_ub.next_read()[:store_count])
