# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""BF16 MMAD with output-stationary FP32 accumulation."""

import cannbotdsl as dsl
from cannbotdsl import dtypes as d
from cannbotdsl.ring_buffer import RingBuffer


class CubePanels:
    def __init__(self, panel, prefetch):
        self.panel = panel
        self.prefetch = prefetch
        self.l1_k = 65536 // panel
        self.l0_k = 16384 // panel
        self.a_l1 = RingBuffer(
            dsl.MemLoc.L1, d.bfloat16, dsl.make_layout((panel, self.l1_k)), depth=2
        )
        self.b_l1 = RingBuffer(
            dsl.MemLoc.L1, d.bfloat16, dsl.make_layout((panel, self.l1_k)), depth=2
        )
        self.a_l0 = RingBuffer(
            dsl.MemLoc.L0A, d.bfloat16, dsl.make_layout((panel, self.l0_k)), depth=2
        )
        self.b_l0 = RingBuffer(
            dsl.MemLoc.L0B, d.bfloat16, dsl.make_layout((panel, self.l0_k)), depth=2
        )
        self.c_l0 = RingBuffer(
            dsl.MemLoc.L0C, d.float32, dsl.make_layout((panel, panel)), depth=1
        )


@dsl.jit
def _stage(
    cube,
    left,
    right,
    row,
    col,
    begin,
    rows,
    cols,
    width,
    transpose_left,
    transpose_right,
):
    panel, stage = cube.panel, cube.l1_k
    left_slot = cube.a_l1.next_write()
    right_slot = cube.b_l1.next_write()
    if dsl.const_expr(transpose_left):
        staged_left = dsl.from_tensor(
            left_slot, layout=dsl.make_layout((stage, panel))
        )[:width, :rows]
        dsl.mem_copy(staged_left, left[begin : begin + width, row : row + rows])
    else:
        dsl.mem_copy(
            left_slot[:rows, :width], left[row : row + rows, begin : begin + width]
        )
    if dsl.const_expr(transpose_right):
        dsl.mem_copy(
            right_slot[:cols, :width], right[col : col + cols, begin : begin + width]
        )
    else:
        staged_right = dsl.from_tensor(
            right_slot, layout=dsl.make_layout((stage, panel))
        )[:width, :cols]
        dsl.mem_copy(staged_right, right[begin : begin + width, col : col + cols])


@dsl.jit
def multiply_tile(
    cube,
    left,
    right,
    output,
    row,
    col,
    reduction_start,
    rows,
    cols,
    reduction,
    transpose_left=False,
    transpose_right=False,
):
    """Write an output panel after reducing all of its K, keeping the sum in L0C."""
    panel, l1_k, l0_k = cube.panel, cube.l1_k, cube.l0_k
    accumulator_raw = cube.c_l0.next_write()
    if dsl.const_expr(cube.prefetch):
        _stage(
            cube,
            left,
            right,
            row,
            col,
            reduction_start,
            rows,
            cols,
            min(l1_k, reduction),
            transpose_left,
            transpose_right,
        )
    for chunk in dsl.range(dsl.ceil_div(reduction, l1_k)):
        offset = chunk * l1_k
        width = min(l1_k, reduction - offset)
        if dsl.const_expr(cube.prefetch):
            following = offset + l1_k
            if following < reduction:
                _stage(
                    cube,
                    left,
                    right,
                    row,
                    col,
                    reduction_start + following,
                    rows,
                    cols,
                    min(l1_k, reduction - following),
                    transpose_left,
                    transpose_right,
                )
        else:
            _stage(
                cube,
                left,
                right,
                row,
                col,
                reduction_start + offset,
                rows,
                cols,
                width,
                transpose_left,
                transpose_right,
            )
        left_slot = cube.a_l1.next_read()
        right_slot = cube.b_l1.next_read()
        if dsl.const_expr(transpose_left):
            staged_left = dsl.from_tensor(
                left_slot, layout=dsl.make_layout((l1_k, panel))
            )[:width, :rows]
        else:
            staged_left = left_slot[:rows, :width]
        if dsl.const_expr(transpose_right):
            staged_right = right_slot[:cols, :width]
        else:
            staged_right = dsl.from_tensor(
                right_slot, layout=dsl.make_layout((l1_k, panel))
            )[:width, :cols]

        for strip in dsl.range(dsl.ceil_div(width, l0_k)):
            if dsl.const_expr(transpose_left):
                a = dsl.tile_slice(staged_left, (l0_k, panel), (strip, 0)).permute(1, 0)
            else:
                a = dsl.tile_slice(staged_left, (panel, l0_k), (0, strip))
            if dsl.const_expr(transpose_right):
                b = dsl.tile_slice(staged_right, (panel, l0_k), (0, strip))
            else:
                b = dsl.tile_slice(staged_right, (l0_k, panel), (strip, 0)).permute(
                    1, 0
                )
            a_l0 = dsl.from_tensor(
                cube.a_l0.next_write(), layout=dsl.make_layout(a.shape)
            )
            b_l0 = dsl.from_tensor(
                cube.b_l0.next_write(), layout=dsl.make_layout(b.shape)
            )
            dsl.mem_copy(a_l0, a)
            dsl.mem_copy(b_l0, b)
            final = offset + (strip + 1) * l0_k >= reduction
            accumulator = dsl.from_tensor(
                accumulator_raw,
                layout=dsl.make_layout((a_l0.shape[0], b_l0.shape[0])),
                dtype=d.float32,
                data_format="nz",
            )
            dsl.matmul(
                accumulator,
                a_l0,
                b_l0,
                init=(offset == 0 and strip == 0),
                unit_flag=3 if final else 2,
            )
    accumulator = dsl.from_tensor(
        accumulator_raw,
        layout=dsl.make_layout((rows, cols)),
        dtype=d.float32,
        data_format="nz",
    )
    dsl.mem_copy(
        output[row : row + rows, col : col + cols],
        accumulator,
        options=dsl.copy_options(unit_flag=3),
    )
