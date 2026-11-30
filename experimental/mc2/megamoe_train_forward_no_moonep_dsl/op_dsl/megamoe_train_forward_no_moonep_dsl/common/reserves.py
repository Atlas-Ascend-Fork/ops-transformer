"""Save routed and shared A/B activations before their UB slots are reused."""

import cannbotdsl as dsl
from cannbotdsl import dtypes as d
from cannbotdsl.ops.sync import vec_sync_notify, vec_sync_wait

from .device import scalar_min


@dsl.jit
def write_ab_rows(storage, a, b, first, step, rows, destination, column):
    # Each FIX row holds 128 gate BF16 followed by 128 up BF16.
    layout = dsl.make_layout((rows, 128), stride=(step * 256, 1))
    raw = storage[first * 512 : (first + (rows - 1) * step + 1) * 512,]
    gate = raw.reinterpret(d.bfloat16, layout)
    up = raw.reinterpret(d.bfloat16, layout, offset=256)
    dsl.mem_copy(a[destination : destination + rows, column : column + 128], gate)
    dsl.mem_copy(b[destination : destination + rows, column : column + 128], up)


@dsl.jit
def prefix_at(prefix, worker, index):
    value = d.int64(0)
    if index >= 0:
        value = d.int64(dsl.scalar.load_bypass(prefix.ptr((worker, index))))
    return value


@dsl.jit
def balanced_route_rows(prefix, worker, expert, ranks, total):
    # Check once per slice. The balanced path uses an immediate DMA pitch
    # and avoids reading the prefix table inside the GMM1 tile loop.
    per_rank = total // ranks
    balanced = per_rank * ranks == total
    start = prefix_at(prefix, worker, expert * ranks - 1)
    for peer in dsl.range(ranks):
        end = prefix_at(prefix, worker, expert * ranks + peer)
        if end != start + (peer + 1) * per_rank:
            balanced = False
    result = d.int64(0)
    if balanced:
        result = per_rank
    return result


@dsl.jit
def phase_store(
    storage,
    a,
    b,
    prefix,
    worker,
    expert,
    ranks,
    limit,
    tile_begin,
    begin,
    end,
    ordinal,
    next_ordinal,
    phase_begin,
    step,
    column,
):
    previous = prefix_at(prefix, worker, expert * ranks - 1)
    lane = d.int64(0)
    for peer in dsl.range(ranks):
        source_end = scalar_min(prefix_at(prefix, worker, expert * ranks + peer), limit)
        if source_end - previous > ordinal:
            phase_row = phase_begin + lane
            first = ordinal
            if begin > phase_row:
                first += (begin - phase_row + step - 1) // step
            last = ordinal
            if end > phase_row:
                last += (end - phase_row + step - 1) // step
            last = scalar_min(last, next_ordinal)
            if first < last:
                src = phase_row + (first - ordinal) * step - tile_begin
                write_ab_rows(
                    storage, a, b, src, step, last - first, previous + first, column
                )
            lane += 1
        previous = source_end


@dsl.jit
def save_routed_ab(storage, reserve, tile_begin, rows, first, last):
    if rows > first:
        a, b, prefix, worker, expert, ranks, expert_begin, total, balanced, column = (
            reserve
        )
        begin = tile_begin + first
        end = tile_begin + scalar_min(last, rows)
        if balanced > 0:
            for peer in dsl.range(ranks):
                first_row = (peer - begin % ranks + ranks) % ranks + begin
                if first_row < end:
                    count = (end - first_row + ranks - 1) // ranks
                    dst = expert_begin + peer * balanced + first_row // ranks
                    write_ab_rows(
                        storage, a, b, first_row - tile_begin, ranks, count, dst, column
                    )
        else:
            limit = expert_begin + total
            ordinal = d.int64(0)
            phase = d.int64(0)
            while phase < end:
                step = d.int64(0)
                next_ordinal = total
                previous = expert_begin
                for peer in dsl.range(ranks):
                    source_end = scalar_min(
                        prefix_at(prefix, worker, expert * ranks + peer), limit
                    )
                    count = source_end - previous
                    if count > ordinal:
                        step += 1
                        next_ordinal = scalar_min(next_ordinal, count)
                    previous = source_end
                phase_end = phase + (next_ordinal - ordinal) * step
                if phase_end > begin:
                    phase_store(
                        storage,
                        a,
                        b,
                        prefix,
                        worker,
                        expert,
                        ranks,
                        limit,
                        tile_begin,
                        begin,
                        end,
                        ordinal,
                        next_ordinal,
                        phase,
                        step,
                        column,
                    )
                ordinal = next_ordinal
                phase = phase_end
        vec_sync_notify(dsl.PIPE.MTE3, dsl.PIPE.V, 1)


@dsl.jit
def wait_ab(rows, first):
    if rows > first:
        vec_sync_wait(dsl.PIPE.MTE3, dsl.PIPE.V, 1)
