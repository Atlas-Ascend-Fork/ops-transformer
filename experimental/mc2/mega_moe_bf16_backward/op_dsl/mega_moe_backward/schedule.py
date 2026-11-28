# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Schedule independent output panels over the available cube cores."""

from heapq import heapify, heappop, heappush
from operator import index


PANEL = 128
PACK_ROWS = 16
DESCRIPTOR = 8
L1, L2_DX, L1_DX, L1_DW, L2_DW = range(5)


def ceil_div(value, divisor):
    return (value + divisor - 1) // divisor


def _make_panels(kind, expert, row0, m, n, k0, k, panel):
    for r in range(0, m, panel):
        for c in range(0, n, panel):
            # Alternate the column sweep so paired tiles reuse a nearby operand.
            col = c if r // panel % 2 == 0 else (ceil_div(n, panel) - 1) * panel - c
            yield (
                kind,
                expert,
                row0 + r,
                col,
                min(panel, m - r),
                min(panel, n - col),
                k0,
                k,
            )


def _cost(task):
    _, _, _, _, rows, cols, _, reduction = task
    work = ceil_div(rows, PACK_ROWS) * ceil_div(cols, PACK_ROWS) * reduction
    return work + (rows + cols) * ceil_div(reduction, PANEL)


def _distribute(tasks, cores, capacity):
    ranked = sorted(enumerate(tasks), key=lambda item: _cost(item[1]), reverse=True)
    available = [(0, core) for core in range(cores)]
    heapify(available)
    queues = [[] for _ in range(cores)]
    for order, task in ranked:
        cost, core = heappop(available)
        queues[core].append((order, task))
        if len(queues[core]) < capacity:
            heappush(available, (cost + _cost(task), core))
    counts = tuple(map(len, queues))
    padding = (0,) * DESCRIPTOR
    tables = [
        [task for _, task in sorted(queue)] + [padding] * (capacity - len(queue))
        for queue in queues
    ]
    return tables, counts


def make_schedule(
    counts, hidden, intermediate, cores, row_capacity, recompute, panel=PANEL
):
    counts = tuple(index(count) for count in counts)
    if not counts or min(counts) < 0 or sum(counts) > row_capacity:
        raise ValueError("invalid expert counts or row capacity")
    if min(hidden, intermediate, cores) < 1:
        raise ValueError("matrix dimensions and core count must be positive")
    if panel not in (128, 256):
        raise ValueError("cube panel must be 128 or 256")
    first, last, keep, valid_tiles, empty = [], [], [], [], []
    offset = 0
    for expert, count in enumerate(counts):
        if count == 0:
            empty.append(expert)
            continue
        padded = ceil_div(count, PACK_ROWS) * PACK_ROWS
        keep.extend(range(offset, offset + count))
        valid_tiles.extend(
            min(PACK_ROWS, count - row) for row in range(0, padded, PACK_ROWS)
        )
        if recompute:
            first.extend(
                _make_panels(
                    L1, expert, offset, padded, 2 * intermediate, 0, hidden, panel
                )
            )
        first.extend(
            _make_panels(L2_DX, expert, offset, padded, intermediate, 0, hidden, panel)
        )
        last.extend(
            _make_panels(
                L1_DX, expert, offset, padded, hidden, 0, 2 * intermediate, panel
            )
        )
        last.extend(
            _make_panels(
                L1_DW, expert, 0, hidden, 2 * intermediate, offset, padded, panel
            )
        )
        last.extend(
            _make_panels(L2_DW, expert, 0, intermediate, hidden, offset, padded, panel)
        )
        offset += padded

    experts = len(counts)
    # A capacity bound shared across routes makes compilation independent of the histogram.
    m_tiles = ceil_div(row_capacity, panel) + experts
    h_tiles = ceil_div(hidden, panel)
    i_tiles = ceil_div(intermediate, panel)
    paired_tiles = ceil_div(2 * intermediate, panel)
    capacity = max(
        1,
        ceil_div(
            max(
                m_tiles * (i_tiles + (paired_tiles if recompute else 0)),
                m_tiles * h_tiles + experts * h_tiles * (paired_tiles + i_tiles),
            ),
            cores,
        ),
    )
    initial, initial_counts = _distribute(first, cores, capacity)
    final, final_counts = _distribute(last, cores, capacity)
    padded_capacity = max(
        PACK_ROWS, ceil_div(row_capacity, PACK_ROWS) * PACK_ROWS + PACK_ROWS * experts
    )
    return (
        padded_capacity,
        capacity,
        (initial, final),
        (initial_counts, final_counts),
        keep,
        valid_tiles,
        empty,
    )
