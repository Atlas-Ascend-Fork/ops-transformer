# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# fmt: off
"""Single-AIV M64/N512 Owner pipeline and Cube–Vector synchronization."""

from __future__ import annotations

import cannbotdsl as cbd

from .quant_lightning_indexer_v2_common import (OWNER_KEY_L1_DEPTH, OWNER_PAIR_COUNT, OWNER_PAIR_ROWS,
                                                OWNER_SCORE_COLUMNS, OWNER_SLOTS_END, TILE_N, _QliInputs, _TaskOutputs,
                                                _TaskSchedule, _UbPool, _ub_buffer)
from .quant_lightning_indexer_v2_cube import OwnerCube512
from .quant_lightning_indexer_v2_vector1 import Owner64Vector


OWNER_SLOT_EVENT_BASE = 8
# Metadata counts 256-token tiles. One Owner iteration consumes two of them.
KEY_TILE_STEP = OWNER_SCORE_COLUMNS // TILE_N
PREFETCH_DISTANCE = (OWNER_KEY_L1_DEPTH - 1) * KEY_TILE_STEP


class OwnerPipeline:
    """Each query pair has one BF16 result slot and one independent reuse event."""

    def __init__(self, config, pa_block_size, has_block_table, mask_mode, cmp_ratio, n1, k_capacity):
        # BLOCK_TABLE_ROWS is a dynamic tensor axis, even for a fixed TND/PA specialization.
        self.has_block_table = has_block_table
        self.cube = OwnerCube512(config.key_copy_rows, pa_block_size, n1, config.tnd_layout, k_capacity)
        self.vector = Owner64Vector(n1, mask_mode, cmp_ratio, config.candidate_enabled, config.candidate_topk)
        pool = _UbPool(capacity=OWNER_SLOTS_END)
        self.slots = tuple(
            _ub_buffer(pool, (OWNER_PAIR_ROWS, OWNER_SCORE_COLUMNS), cbd.dtypes.bfloat16)
            for _ in range(OWNER_PAIR_COUNT)
        )

    @cbd.jit
    def clear_candidate_lengths(self, candidate_length, public_row_base, task_span_count):
        cbd.vec_sync_all()
        for row_start in cbd.range(0, task_span_count, OWNER_PAIR_COUNT, unroll=1):
            start = cbd.dtypes.int32(row_start)
            self.vector.store_empty_candidate_lengths(candidate_length, public_row_base + start,
                                                      task_span_count - start)
        cbd.vec_sync_all()

    @cbd.jit
    def _prefetch_key(self, inputs, schedule, token_tile):
        self.cube.prefetch_key(inputs.key, inputs.key_scale, inputs.block_table, schedule.batch_idx, schedule.actual_s2,
                               inputs.key_stride0, inputs.key_dequant_scale_stride0, self.has_block_table, token_tile)

    @cbd.jit
    def process_tiles(self, inputs: _QliInputs, outputs: _TaskOutputs, schedule: _TaskSchedule, tokens):
        cbd.vec_sync_all()
        self.cube.load_micro_query(inputs.query, inputs.query_scale, schedule.public_row_base, schedule.task_span_count)
        self.vector.load_weights(inputs.weights, schedule.public_row_base, schedule.task_span_count)
        for preload in cbd.range(schedule.tile_begin, min(schedule.tile_end, schedule.tile_begin + PREFETCH_DISTANCE),
                                 KEY_TILE_STEP, unroll=1):
            self._prefetch_key(inputs, schedule, preload)

        # Prime and drain every slot, including the unused pairs of a short final span.
        for pair in cbd.range_constexpr(OWNER_PAIR_COUNT):
            cbd.vec_sync_intra_arrive(cbd.PIPE.V, OWNER_SLOT_EVENT_BASE + pair)
        for token_tile in cbd.range(schedule.tile_begin, schedule.tile_end, KEY_TILE_STEP, unroll=1):
            if token_tile + PREFETCH_DISTANCE < schedule.tile_end:
                self._prefetch_key(inputs, schedule, token_tile + PREFETCH_DISTANCE)
            key_read = self.cube.load_key_l0b()
            for pair in cbd.range_constexpr(OWNER_PAIR_COUNT):
                if schedule.task_span_count > 2 * pair:
                    # FIXPIPE and Vector share UB across cores. Return the slot only after its last V read.
                    slot = self.slots[pair]
                    cbd.cube_sync_intra_wait(cbd.PIPE.FIXPIPE, OWNER_SLOT_EVENT_BASE + pair)
                    self.cube.compute_pair_qk(pair, key_read, slot)
                    cbd.cube_sync_intra_arrive(cbd.PIPE.FIXPIPE, OWNER_SLOT_EVENT_BASE + pair)
                    cbd.vec_sync_intra_wait(cbd.PIPE.V, OWNER_SLOT_EVENT_BASE + pair)
                    self.vector.process_pair(slot, 2 * pair, token_tile, outputs, schedule, tokens)
                    cbd.vec_sync_intra_arrive(cbd.PIPE.V, OWNER_SLOT_EVENT_BASE + pair)
        for pair in cbd.range_constexpr(OWNER_PAIR_COUNT):
            cbd.cube_sync_intra_wait(cbd.PIPE.FIXPIPE, OWNER_SLOT_EVENT_BASE + pair)
