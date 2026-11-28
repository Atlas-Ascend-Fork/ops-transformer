# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""One mixed CANNBOT-DSL device launch for the grouped backward."""

from functools import lru_cache

import cannbotdsl as dsl
from cannbotdsl import dtypes as d

from .activation import SCALAR_PITCH, VectorPanels, activation_tile
from .cube import CubePanels, multiply_tile
from .schedule import DESCRIPTOR, L1, L1_DW, L1_DX, L2_DX, PACK_ROWS


@dsl.jit
def _read(tasks, core, task, field):
    return d.int64(dsl.scalar.load_bypass(tasks.ptr((core, task, field))))


@dsl.jit
def _matrix_phase(
    cube,
    tasks,
    counts,
    core,
    x,
    dy,
    w1,
    w2,
    raw,
    q,
    u,
    dd,
    dx,
    dw1,
    dw2,
    hidden,
    intermediate,
    early,
    recompute,
):
    count = d.int64(dsl.scalar.load_bypass(counts.ptr((core,))))
    for task in dsl.range(count):
        kind = _read(tasks, core, task, 0)
        expert = _read(tasks, core, task, 1)
        row = _read(tasks, core, task, 2)
        col = _read(tasks, core, task, 3)
        rows = _read(tasks, core, task, 4)
        cols = _read(tasks, core, task, 5)
        start = _read(tasks, core, task, 6)
        reduction = _read(tasks, core, task, 7)
        if dsl.const_expr(early):
            if dsl.const_expr(recompute):
                if kind == L1:
                    weight = w1[expert : expert + 1, None, None].view(
                        (hidden, 2 * intermediate)
                    )
                    multiply_tile(
                        cube, x, weight, raw, row, col, start, rows, cols, reduction
                    )
            if kind == L2_DX:
                weight = w2[expert : expert + 1, None, None].view(
                    (intermediate, hidden)
                )
                multiply_tile(
                    cube,
                    dy,
                    weight,
                    q,
                    row,
                    col,
                    start,
                    rows,
                    cols,
                    reduction,
                    transpose_right=True,
                )
        else:
            if kind == L1_DX:
                weight = w1[expert : expert + 1, None, None].view(
                    (hidden, 2 * intermediate)
                )
                multiply_tile(
                    cube,
                    dd,
                    weight,
                    dx,
                    row,
                    col,
                    start,
                    rows,
                    cols,
                    reduction,
                    transpose_right=True,
                )
            elif kind == L1_DW:
                output = dw1[expert : expert + 1, None, None].view(
                    (hidden, 2 * intermediate)
                )
                multiply_tile(
                    cube,
                    x,
                    dd,
                    output,
                    row,
                    col,
                    start,
                    rows,
                    cols,
                    reduction,
                    transpose_left=True,
                )
            else:
                output = dw2[expert : expert + 1, None, None].view(
                    (intermediate, hidden)
                )
                multiply_tile(
                    cube,
                    u,
                    dy,
                    output,
                    row,
                    col,
                    start,
                    rows,
                    cols,
                    reduction,
                    transpose_left=True,
                )


def _entry(hidden, intermediate, cores, recompute, clamp, panel, prefetch):
    @dsl.kernel
    def MegaMoEBackward(
        x,
        dy,
        alpha,
        w1,
        w2,
        tasks,
        counts,
        vector_tasks,
        vector_count,
        raw,
        q,
        u,
        dd,
        dx,
        dalpha,
        dw1,
        dw2,
    ):
        core = dsl.get_block_idx()
        cube = CubePanels(panel, prefetch)
        if dsl.is_aic():
            _matrix_phase(
                cube,
                tasks[0:1, None, None, None].view(tasks.shape[1:]),
                counts[0:1, None].view((cores,)),
                core,
                x,
                dy,
                w1,
                w2,
                raw,
                q,
                u,
                dd,
                dx,
                dw1,
                dw2,
                hidden,
                intermediate,
                True,
                recompute,
            )
        dsl.global_sync_all()
        if dsl.is_aiv():
            panels = VectorPanels()
            start = 2 * core + dsl.get_subblock_id()
            end = d.int64(dsl.scalar.load_bypass(vector_count.ptr((0,))))
            for tile in dsl.range(start, end, 2 * cores):
                valid = d.int64(dsl.scalar.load_bypass(vector_tasks.ptr((tile,))))
                activation_tile(
                    panels,
                    raw,
                    q,
                    alpha,
                    u,
                    dd,
                    dalpha,
                    tile * PACK_ROWS,
                    valid,
                    intermediate,
                    clamp,
                )
        dsl.global_sync_all()
        if dsl.is_aic():
            _matrix_phase(
                cube,
                tasks[1:2, None, None, None].view(tasks.shape[1:]),
                counts[1:2, None].view((cores,)),
                core,
                x,
                dy,
                w1,
                w2,
                raw,
                q,
                u,
                dd,
                dx,
                dw1,
                dw2,
                hidden,
                intermediate,
                False,
                recompute,
            )

    @dsl.host
    def execute(
        x,
        dy,
        alpha,
        w1,
        w2,
        tasks,
        counts,
        vector_tasks,
        vector_count,
        raw,
        q,
        u,
        dd,
        dx,
        dalpha,
        dw1,
        dw2,
    ):
        MegaMoEBackward[cores](
            x,
            dy,
            alpha,
            w1,
            w2,
            tasks,
            counts,
            vector_tasks,
            vector_count,
            raw,
            q,
            u,
            dd,
            dx,
            dalpha,
            dw1,
            dw2,
        )

    return execute


@lru_cache(maxsize=8)
def compile_program(
    hidden,
    intermediate,
    experts,
    cores,
    recompute,
    clamp,
    padded_rows,
    queue_capacity,
    panel=256,
    prefetch=True,
):
    scalar = dsl.TensorSpec
    x = scalar((padded_rows, hidden), d.bfloat16)
    alpha = scalar((padded_rows * SCALAR_PITCH,), d.float32)
    dalpha = scalar((padded_rows,), d.bfloat16)
    w1 = scalar((experts, hidden, 2 * intermediate), d.bfloat16)
    w2 = scalar((experts, intermediate, hidden), d.bfloat16)
    tasks = scalar((2, cores, queue_capacity, DESCRIPTOR), d.int32)
    counts = scalar((2, cores), d.int32)
    vector_tasks = scalar((padded_rows // PACK_ROWS,), d.int32)
    vector_count = scalar((1,), d.int32)
    raw = scalar((padded_rows, 2 * intermediate), d.bfloat16)
    u = scalar((padded_rows, intermediate), d.bfloat16)
    entry = _entry(hidden, intermediate, cores, recompute, clamp, panel, prefetch)
    program = dsl.compile(
        entry,
        x,
        x,
        alpha,
        w1,
        w2,
        tasks,
        counts,
        vector_tasks,
        vector_count,
        raw,
        u,
        u,
        raw,
        x,
        dalpha,
        w1,
        w2,
    )
    program.backward_entry = entry
    return program
