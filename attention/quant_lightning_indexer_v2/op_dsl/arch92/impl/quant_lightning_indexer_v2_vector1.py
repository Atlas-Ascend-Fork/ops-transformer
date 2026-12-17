# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# fmt: off
"""Owner weighted scores, Candidate block maxima and output transfers."""

from __future__ import annotations

import cannbotdsl as cbd

from .quant_lightning_indexer_v2_common import (CANDIDATE_BLOCK_SIZE, N1, OWNER_PACK_ROWS, OWNER_PAIR_COUNT,
                                                OWNER_SCORE_COLUMNS, OWNER_SLOTS_END, TILE_N, _UbPool,
                                                _encode_bf16_sort_key, _ub_buffer, _ub_ring_buffer)


@cbd.jit
def _pairwise_max(left, right, mask):
    even, odd = cbd.reg.vdeinterleave(left, right)
    return cbd.reg.vmax(even, odd, mask=mask)


@cbd.jit
def _candidate_block_maxima(keys, row_offset, block_mask):
    """Reduce each group of eight adjacent scores across a 512-token tile."""
    full_mask = cbd.reg.update_mask(128, elem_bits=16)[0]
    first = _pairwise_max(cbd.reg.vload(keys, row_offset), cbd.reg.vload(keys, row_offset + 128), full_mask)
    second = _pairwise_max(cbd.reg.vload(keys, row_offset + 256), cbd.reg.vload(keys, row_offset + 384), full_mask)
    quads = _pairwise_max(first, second, full_mask)
    return _pairwise_max(quads, quads, block_mask)


class Owner64Vector:
    def __init__(self, n1, mask_mode, cmp_ratio, candidate_enabled, candidate_topk):
        self.mask_mode = mask_mode
        self.cmp_ratio = cmp_ratio
        self.candidate_enabled = candidate_enabled
        self.candidate_topk_count = candidate_topk
        self.n1 = cbd.dtypes.int32(n1)
        self.vec_rows = OWNER_PACK_ROWS
        self.ub_pool = _UbPool(start=OWNER_SLOTS_END)
        self.weight_ub = _ub_ring_buffer(self.ub_pool, (self.vec_rows, N1), cbd.dtypes.float32, depth=1)
        self.packed_weight = _ub_buffer(self.ub_pool, (self.vec_rows, 128), cbd.dtypes.bfloat16)
        self.key_ub = _ub_ring_buffer(self.ub_pool, (2, 512), cbd.dtypes.uint16, depth=2)
        if self.candidate_enabled:
            self.candidate_ub = _ub_ring_buffer(self.ub_pool, (128,), cbd.dtypes.uint16, depth=1)
            self.length_ub = _ub_ring_buffer(self.ub_pool, (1,), cbd.dtypes.int32, depth=1)

    @cbd.jit
    def load_weights(self, weights, public_row_base, task_span_count):
        cbd.mem_copy(self.weight_ub.next_write()[:task_span_count, :self.n1],
                     weights[public_row_base : public_row_base + task_span_count, None])
        weight_read = self.weight_ub.next_read()
        with cbd.vf(mode="simd"):
            mask32 = cbd.reg.update_mask(self.n1, elem_bits=32)[0]
            mask16 = cbd.reg.update_mask(self.n1, elem_bits=16)[0]
            for row in cbd.range_constexpr(self.vec_rows):
                weight = cbd.reg.vcast(cbd.reg.vload(weight_read, row * N1), cbd.dtypes.bfloat16, mask=mask32,
                                       reg_layout=cbd.reg.RegLayout.ZERO)
                packed = cbd.reg.vpack(cbd.reg.vreinterpret_lanes(weight, cbd.dtypes.uint32), cbd.dtypes.uint16,
                                       part="lower")
                cbd.reg.vstore(self.packed_weight, row * N1, cbd.reg.vreinterpret(packed, cbd.dtypes.bfloat16),
                               mask16)
            cbd.reg.vmem_bar("vst_vld")

    # 处理单 Vector 接收的 M64/N512 结果，完成两行加权评分。
    @cbd.jit
    def _score(self, qk_handoff, query_start, paired: cbd.Constexpr):
        key_write = self.key_ub.next_write()
        with cbd.vf(mode="simd"):
            mask16 = cbd.reg.update_mask(128, elem_bits=16)[0]
            acc0_0 = cbd.reg.vdups(0.0, cbd.dtypes.bfloat16, mask=mask16)
            acc0_1 = cbd.reg.vdups(0.0, cbd.dtypes.bfloat16, mask=mask16)
            acc0_2 = cbd.reg.vdups(0.0, cbd.dtypes.bfloat16, mask=mask16)
            acc0_3 = cbd.reg.vdups(0.0, cbd.dtypes.bfloat16, mask=mask16)
            acc1_0 = cbd.reg.vdups(0.0, cbd.dtypes.bfloat16, mask=mask16)
            acc1_1 = cbd.reg.vdups(0.0, cbd.dtypes.bfloat16, mask=mask16)
            acc1_2 = cbd.reg.vdups(0.0, cbd.dtypes.bfloat16, mask=mask16)
            acc1_3 = cbd.reg.vdups(0.0, cbd.dtypes.bfloat16, mask=mask16)
            for group in cbd.range(self.n1, unroll=1):
                w0 = cbd.reg.vload_broadcast(
                    self.packed_weight, (query_start + 0) * N1 + group
                )
                x0_0 = cbd.reg.vload(qk_handoff, (0 * self.n1 + group) * 512 + 0)
                acc0_0 = cbd.reg.vmula(acc0_0, x0_0, w0, mask=mask16)
                x0_1 = cbd.reg.vload(qk_handoff, (0 * self.n1 + group) * 512 + 128)
                acc0_1 = cbd.reg.vmula(acc0_1, x0_1, w0, mask=mask16)
                x0_2 = cbd.reg.vload(qk_handoff, (0 * self.n1 + group) * 512 + 256)
                acc0_2 = cbd.reg.vmula(acc0_2, x0_2, w0, mask=mask16)
                x0_3 = cbd.reg.vload(qk_handoff, (0 * self.n1 + group) * 512 + 384)
                acc0_3 = cbd.reg.vmula(acc0_3, x0_3, w0, mask=mask16)
                if cbd.const_expr(paired):
                    w1 = cbd.reg.vload_broadcast(
                        self.packed_weight, (query_start + 1) * N1 + group
                    )
                    x1_0 = cbd.reg.vload(qk_handoff, (1 * self.n1 + group) * 512 + 0)
                    acc1_0 = cbd.reg.vmula(acc1_0, x1_0, w1, mask=mask16)
                    x1_1 = cbd.reg.vload(qk_handoff, (1 * self.n1 + group) * 512 + 128)
                    acc1_1 = cbd.reg.vmula(acc1_1, x1_1, w1, mask=mask16)
                    x1_2 = cbd.reg.vload(qk_handoff, (1 * self.n1 + group) * 512 + 256)
                    acc1_2 = cbd.reg.vmula(acc1_2, x1_2, w1, mask=mask16)
                    x1_3 = cbd.reg.vload(qk_handoff, (1 * self.n1 + group) * 512 + 384)
                    acc1_3 = cbd.reg.vmula(acc1_3, x1_3, w1, mask=mask16)
            acc0_0 = cbd.reg.vadds(acc0_0, 0.0, mask=mask16)
            sortable_bits = _encode_bf16_sort_key(acc0_0, mask16)
            key = sortable_bits
            cbd.reg.vstore(key_write, 0 * 512 + 0, key, mask16)
            acc0_1 = cbd.reg.vadds(acc0_1, 0.0, mask=mask16)
            sortable_bits = _encode_bf16_sort_key(acc0_1, mask16)
            key = sortable_bits
            cbd.reg.vstore(key_write, 0 * 512 + 128, key, mask16)
            acc0_2 = cbd.reg.vadds(acc0_2, 0.0, mask=mask16)
            sortable_bits = _encode_bf16_sort_key(acc0_2, mask16)
            key = sortable_bits
            cbd.reg.vstore(key_write, 0 * 512 + 256, key, mask16)
            acc0_3 = cbd.reg.vadds(acc0_3, 0.0, mask=mask16)
            sortable_bits = _encode_bf16_sort_key(acc0_3, mask16)
            key = sortable_bits
            cbd.reg.vstore(key_write, 0 * 512 + 384, key, mask16)
            if cbd.const_expr(paired):
                acc1_0 = cbd.reg.vadds(acc1_0, 0.0, mask=mask16)
                sortable_bits = _encode_bf16_sort_key(acc1_0, mask16)
                key = sortable_bits
                cbd.reg.vstore(key_write, 1 * 512 + 0, key, mask16)
                acc1_1 = cbd.reg.vadds(acc1_1, 0.0, mask=mask16)
                sortable_bits = _encode_bf16_sort_key(acc1_1, mask16)
                key = sortable_bits
                cbd.reg.vstore(key_write, 1 * 512 + 128, key, mask16)
                acc1_2 = cbd.reg.vadds(acc1_2, 0.0, mask=mask16)
                sortable_bits = _encode_bf16_sort_key(acc1_2, mask16)
                key = sortable_bits
                cbd.reg.vstore(key_write, 1 * 512 + 256, key, mask16)
                acc1_3 = cbd.reg.vadds(acc1_3, 0.0, mask=mask16)
                sortable_bits = _encode_bf16_sort_key(acc1_3, mask16)
                key = sortable_bits
                cbd.reg.vstore(key_write, 1 * 512 + 384, key, mask16)
            cbd.reg.vmem_bar("vst_vld")

    @cbd.jit
    def process_pair(self, qk_slot, query_start: cbd.Constexpr, token_tile, outputs, schedule, tokens):
        rows_to_store = min(2, schedule.task_span_count - query_start)
        if rows_to_store == 2:
            self._score(qk_slot, query_start, True)
        else:
            self._score(qk_slot, query_start, False)
        row_base = schedule.workspace_task_idx * OWNER_PACK_ROWS + query_start
        col = (token_tile - schedule.tile_begin) * TILE_N
        keys = self.key_ub.next_read()
        cbd.mem_copy(
            outputs.key_out[
                row_base : row_base + rows_to_store, col : min(col + 512, tokens)
            ],
            keys[None, : min(512, tokens - col)],
        )

        if cbd.const_expr(self.candidate_enabled):
            self._store_candidate_scores(keys, row_base, col, rows_to_store, query_start, token_tile, outputs, schedule,
                                         tokens)

    @cbd.jit
    def _store_candidate_scores(self, keys, row_base, col, rows_to_store, query_start: cbd.Constexpr, token_tile,
                                outputs, schedule, tokens):
        collect_scores = (
            schedule.actual_s2
            > self.candidate_topk_count * CANDIDATE_BLOCK_SIZE
        )
        # Full selection only needs its length, written by the first tile.
        first_visible = schedule.actual_s2
        if self.mask_mode == 3:
            first_visible = min(
                first_visible,
                (
                    schedule.actual_s2 * self.cmp_ratio
                    + schedule.cmp_residual
                    - schedule.used_q
                    + schedule.query_offset
                    + query_start
                    + 1
                )
                // self.cmp_ratio,
            )
        # Both rows in an interior tile have 64 full candidate blocks.
        # Emit their scores in one VF and one strided transfer.
        store_pair_scores = (
            collect_scores
            and token_tile > 0
            and rows_to_store == 2
            and query_start + 2 <= schedule.task_active_count
            and col + OWNER_SCORE_COLUMNS <= tokens
            and token_tile * TILE_N + OWNER_SCORE_COLUMNS <= first_visible
        )
        if store_pair_scores:
            dst = self.candidate_ub.next_write()
            with cbd.vf(mode="simd"):
                mask = cbd.reg.update_mask(64, elem_bits=16)[0]
                for i in cbd.range_constexpr(2):
                    maximum = _candidate_block_maxima(keys, i * OWNER_SCORE_COLUMNS, mask)
                    cbd.reg.vstore(dst, i * 64, maximum, mask)
            offset = col // CANDIDATE_BLOCK_SIZE
            cbd.mem_copy(
                outputs.candidate_key_out[
                    row_base : row_base + 2, offset : offset + 64
                ],
                cbd.from_tensor(self.candidate_ub.next_read(), layout=cbd.make_layout((2, 64))),
            )
        elif collect_scores or token_tile == 0:
            for local in cbd.range(rows_to_store, unroll=1):
                row = query_start + local
                visible = schedule.actual_s2
                if self.mask_mode == 3:
                    visible = min(
                        visible,
                        max(
                            cbd.dtypes.int32(0),
                            (
                                schedule.actual_s2 * self.cmp_ratio
                                + schedule.cmp_residual
                                - schedule.used_q
                                + schedule.query_offset
                                + row
                                + 1
                            )
                            // self.cmp_ratio,
                        ),
                    )
                if row >= schedule.task_active_count:
                    visible = cbd.dtypes.int32(0)
                blocks = (
                    visible + CANDIDATE_BLOCK_SIZE - 1
                ) // CANDIDATE_BLOCK_SIZE
                if collect_scores:
                    start_block = cbd.dtypes.int32(token_tile * TILE_N // CANDIDATE_BLOCK_SIZE)
                    count = max(cbd.dtypes.int32(0), min(cbd.dtypes.int32(64), blocks - start_block))
                    partial = cbd.dtypes.int32(-1)
                    if (
                        visible % CANDIDATE_BLOCK_SIZE
                        and start_block < blocks
                        and blocks <= start_block + 512 // CANDIDATE_BLOCK_SIZE
                    ):
                        # The lane compare is uint16; only the owning tile may promote its tail.
                        partial = cbd.dtypes.int32(blocks - 1 - start_block)
                    dst = self.candidate_ub.next_write()
                    with cbd.vf(mode="simd"):
                        mask = cbd.reg.update_mask(64, elem_bits=16)[0]
                        lanes = cbd.reg.varange(0, cbd.dtypes.uint16)
                        maximum = _candidate_block_maxima(keys, local * 512, mask)
                        maximum = cbd.reg.vselect(cbd.reg.vdups(65408, cbd.dtypes.uint16, mask=mask), maximum,
                                                  cond_mask=cbd.reg.veqs(lanes, partial, mask=mask))
                        maximum = cbd.reg.vselect(maximum, cbd.reg.vdups(0, cbd.dtypes.uint16, mask=mask),
                                                  cond_mask=cbd.reg.vlts(lanes, count, mask=mask))
                        cbd.reg.vstore(dst, 0, maximum, mask)
                    offset = col // CANDIDATE_BLOCK_SIZE
                    store_count = min(
                        64, (tokens - col) // CANDIDATE_BLOCK_SIZE
                    )
                    cbd.mem_copy(
                        cbd.from_tensor(
                            outputs.candidate_key_out[
                                row_base + local :, offset:
                            ],
                            layout=cbd.make_layout((store_count,), stride=(1,)),
                        ),
                        self.candidate_ub.next_read()[:store_count],
                    )
                if token_tile == 0:
                    length = min(cbd.dtypes.int32(self.candidate_topk_count), blocks)
                    length_ub = self.length_ub.next_write()
                    with cbd.vf(mode="simd"):
                        mask = cbd.reg.update_mask(1, elem_bits=32)[0]
                        cbd.reg.vstore(length_ub, 0, cbd.reg.vdups(length, cbd.dtypes.int32, mask=mask), mask)
                    cbd.mem_copy(cbd.tile_slice(outputs.candidate_length, (1,), (schedule.public_row_base + row,)),
                                 self.length_ub.next_read())

    @cbd.jit
    def store_empty_candidate_lengths(self, candidate_length_out, public_row_base, task_span_count):
        """Write zero Candidate length for the current query rows."""
        for row_index in cbd.range_constexpr(OWNER_PAIR_COUNT):
            local_row = cbd.dtypes.int32(row_index)
            if local_row < task_span_count:
                length_write = self.length_ub.next_write()
                with cbd.vf(mode="simd"):
                    length_mask = cbd.reg.update_mask(1, elem_bits=32)[0]
                    cbd.reg.vstore(length_write, 0, cbd.reg.vdups(0, cbd.dtypes.int32, mask=length_mask), length_mask)
                    cbd.reg.vmem_bar("vst_vld")

                cbd.mem_copy(
                    cbd.tile_slice(candidate_length_out, (1,),
                                   (cbd.dtypes.int64(public_row_base) + cbd.dtypes.int64(local_row),)),
                    self.length_ub.next_read(),
                )
