"""Interleaved token Dispatch in source-rank and expert order."""

import cannbotdsl as dsl
from cannbotdsl import dtypes as d
from cannbotdsl.ops.sync import vec_sync_notify, vec_sync_wait
from cannbotdsl.tensor import make_pointer

from ..common.device import dispatch_worker_range, scalar_max, scalar_min
from ..common.geometry import CACHELINE_WORDS, META_WORDS
from ..schedule.lifecycle import wait_dispatch_reuse
from .dispatch_records import copy_dispatch_segment, publish_dispatch_ready


@dsl.jit
def source_count(pool, expert, peer, valid_end):
    index = expert * pool.layout.ranks + peer
    previous = d.int64(0)
    if index > 0:
        previous = d.int64(pool.prefix[index - 1])
    return scalar_min(valid_end, d.int64(pool.prefix[index])) - scalar_min(
        valid_end, previous
    )


@dsl.jit
def round_prefix(pool, expert, ordinal, valid_end):
    total = d.int64(0)
    for peer in dsl.range(pool.layout.ranks):
        total += scalar_min(source_count(pool, expert, peer, valid_end), ordinal)
    return total


@dsl.jit
def dispatch_strided_rows(
    pool,
    peer_bases,
    indices,
    expert,
    expert_begin,
    peer,
    ordinal_begin,
    ordinal_end,
    logical_begin,
    row_stride,
    padded_begin,
    ring_rows,
    active_slots,
    workspace_base,
    gm_offsets,
    worker,
    record_cursor,
):
    (
        token_offset,
        scale_offset,
        metadata_offset,
        directory_offset,
        completed_offset,
        cache_base,
        cache_capacity,
        workers,
    ) = gm_offsets
    ordinal = ordinal_begin
    while ordinal < ordinal_end:
        logical = logical_begin + (ordinal - ordinal_begin) * row_stride
        physical = logical
        count = scalar_min(ordinal_end - ordinal, pool.layout.route_items_per_batch)
        if dsl.const_expr(ring_rows > 0):
            physical = (padded_begin + logical - expert_begin) % ring_rows
            count = scalar_min(
                count, (ring_rows - physical + row_stride - 1) // row_stride
            )
        index_dtype = d.int16 if pool.layout.index_bytes == 2 else d.int32
        route_view = pool.routes_producer.reinterpret(
            index_dtype, dsl.make_layout((1, count), stride=(count, 1))
        )
        dsl.mem_copy(
            route_view,
            indices[expert * pool.layout.ranks + peer, ordinal : ordinal + count],
        )
        vec_sync_notify(dsl.PIPE.MTE2, dsl.PIPE.S, 4)
        vec_sync_wait(dsl.PIPE.MTE2, dsl.PIPE.S, 4)
        address = dsl.scalar.load_bypass(peer_bases.ptr((peer,)))
        scale_view = None
        width = pool.layout.token_bytes
        if dsl.const_expr(scale_offset is not None):
            width = pool.layout.hidden
            scale_width = pool.layout.hidden // 32
            scale_view = dsl.make_tensor(
                make_pointer(
                    d.uint8,
                    workspace_base + scale_offset + physical * scale_width,
                    dsl.MemLoc.GM,
                ),
                dsl.make_layout(
                    (count, scale_width), stride=(row_stride * scale_width, 1)
                ),
            )
        token_view = dsl.make_tensor(
            make_pointer(
                d.uint8, workspace_base + token_offset + physical * width, dsl.MemLoc.GM
            ),
            dsl.make_layout((count, width), stride=(row_stride * width, 1)),
        )
        metadata_view = dsl.make_tensor(
            make_pointer(
                d.int32,
                workspace_base + metadata_offset + logical * (META_WORDS * 4),
                dsl.MemLoc.GM,
            ),
            dsl.make_layout((count, META_WORDS), stride=(row_stride * META_WORDS, 1)),
        )
        directory = dsl.make_tensor(
            make_pointer(d.int32, workspace_base + directory_offset, dsl.MemLoc.GM),
            dsl.make_layout((pool.layout.ranks * pool.layout.tokens,)),
        )
        completed = dsl.make_tensor(
            make_pointer(d.int32, workspace_base + completed_offset, dsl.MemLoc.GM),
            dsl.make_layout((workers * CACHELINE_WORDS,)),
        )
        cache = (directory, completed, cache_base, worker, cache_capacity, address)
        record_cursor = copy_dispatch_segment(
            pool,
            peer,
            count,
            token_view,
            scale_view,
            metadata_view,
            active_slots,
            cache,
            record_cursor,
        )
        ordinal += count
    return record_cursor


@dsl.jit
def dispatch_owned_interleaved(
    pool,
    peer_bases,
    indices,
    ready,
    ready_stride,
    expert,
    expert_begin,
    begin,
    end,
    padded_begin,
    ring_rows,
    active_slots,
    workspace_base,
    gm_offsets,
    worker,
    valid_end,
    reuse_flags,
    n1,
    record_cursor,
):
    wait_dispatch_reuse(
        reuse_flags, ring_rows, n1, padded_begin + begin - expert_begin, end - begin
    )
    local_begin = begin - expert_begin
    local_end = end - expert_begin
    low = d.int64(0)
    high = local_begin + 1
    while low + 1 < high:
        middle = (low + high) // 2
        if round_prefix(pool, expert, middle, valid_end) <= local_begin:
            low = middle
        else:
            high = middle
    ordinal = low
    phase_start = round_prefix(pool, expert, ordinal, valid_end)
    dispatched = d.int64(0)
    total_rows = valid_end - expert_begin
    while phase_start < local_end:
        active = d.int64(0)
        next_ordinal = total_rows
        for peer in dsl.range(pool.layout.ranks):
            rows = source_count(pool, expert, peer, valid_end)
            if rows > ordinal:
                active += 1
                next_ordinal = scalar_min(next_ordinal, rows)
        phase_end = phase_start + (next_ordinal - ordinal) * active
        lo = scalar_max(local_begin, phase_start)
        hi = scalar_min(local_end, phase_end)
        for source_step in dsl.range(pool.layout.ranks):
            peer = (source_step + worker) % pool.layout.ranks
            rows = source_count(pool, expert, peer, valid_end)
            if rows > ordinal:
                before = d.int64(0)
                for earlier in dsl.range(peer):
                    if source_count(pool, expert, earlier, valid_end) > ordinal:
                        before += 1
                first = phase_start + before
                source_begin = ordinal
                source_end = ordinal
                if lo > first:
                    source_begin += (lo - first + active - 1) // active
                if hi > first:
                    source_end += (hi - first + active - 1) // active
                source_begin = scalar_min(source_begin, next_ordinal)
                source_end = scalar_min(source_end, next_ordinal)
                if source_begin < source_end:
                    logical = expert_begin + first + (source_begin - ordinal) * active
                    record_cursor = dispatch_strided_rows(
                        pool,
                        peer_bases,
                        indices,
                        expert,
                        expert_begin,
                        peer,
                        source_begin,
                        source_end,
                        logical,
                        active,
                        padded_begin,
                        ring_rows,
                        active_slots,
                        workspace_base,
                        gm_offsets,
                        worker,
                        record_cursor,
                    )
                    dispatched += source_end - source_begin
        ordinal = next_ordinal
        phase_start = phase_end
    publish_dispatch_ready(
        ready,
        expert,
        ready_stride,
        begin - expert_begin,
        begin - expert_begin + dispatched,
    )
    return record_cursor


@dsl.jit
def dispatch_token_range(
    pool,
    peer_bases,
    indices,
    ready,
    ready_stride,
    worker,
    workers,
    max_output,
    begin,
    end,
    ring_rows,
    active_slots,
    reuse_flags,
    n1,
    workspace_base,
    gm_offsets,
    record_cursor,
):
    begin_expert, begin_local, begin_global, begin_padded = begin
    end_expert, end_local, end_global, _ = end
    clipped_begin = scalar_min(begin_global, max_output)
    clipped_end = scalar_min(end_global, max_output)
    if clipped_begin < clipped_end:
        core_begin, owned = dispatch_worker_range(
            clipped_begin, clipped_end, worker, workers
        )
        core_end = core_begin + owned
        if owned > 0:
            last = end_expert
            if end_local != 0:
                last += 1
            last = scalar_min(last, pool.layout.experts)
            padded = begin_padded - begin_local
            expert = begin_expert
            scanning = True
            while expert < last and scanning:
                expert_begin = d.int32(0)
                if expert > 0:
                    expert_begin = pool.prefix[expert * pool.layout.ranks - 1]
                expert_end = pool.prefix[(expert + 1) * pool.layout.ranks - 1]
                if expert_begin >= core_end:
                    scanning = False
                else:
                    lo = scalar_max(core_begin, expert_begin)
                    hi = scalar_min(core_end, expert_end)
                    if lo < hi:
                        record_cursor = dispatch_owned_interleaved(
                            pool,
                            peer_bases,
                            indices,
                            ready,
                            ready_stride,
                            expert,
                            expert_begin,
                            lo,
                            hi,
                            padded,
                            ring_rows,
                            active_slots,
                            workspace_base,
                            gm_offsets,
                            worker,
                            d.int64(scalar_min(expert_end, max_output)),
                            reuse_flags,
                            n1,
                            record_cursor,
                        )
                    padded += (expert_end - expert_begin + 255) // 256 * 256
                    expert += 1
    return record_cursor
