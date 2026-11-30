"""Collect GMM2 tiles and send completed tokens to their source ranks."""

import cannbotdsl as dsl
from cannbotdsl import dtypes as d
from cannbotdsl.ops.sync import vec_sync_notify, vec_sync_wait

from ..common.device import (
    dispatch_worker_range,
    raw_at,
    scalar_max,
    scalar_min,
    tensor_at,
)
from ..common.geometry import CACHELINE_WORDS, TILE_M, TILE_N, UB_BYTES
from ..common.sync import acknowledge_epilogue, wait_equals, wait_gmm_output
from ..schedule.lifecycle import gmm2_group_view, publish_gmm2_read_credit
from .layout import COMBINE_UB_BASE, COMBINE_SLOTS


@dsl.jit
def issued_flags(ctx, base):
    region = ctx.layout.regions["workspace.native_c_issued"]
    return tensor_at(base, region, d.int32, (region.size // 4,))


@dsl.jit
def alln_flags(ctx, base):
    region = ctx.layout.regions["workspace.native_c_alln"]
    return tensor_at(base, region, d.int32, (region.size // 4,))


@dsl.jit
def publish_issued(ctx, base, worker, sequence):
    # The paired AIV still waits for FIFO Full after observing the issue hint.
    flags = issued_flags(ctx, base)
    dsl.scalar.cube_store_bypass(
        flags.ptr((worker * CACHELINE_WORDS,)), d.int32(sequence)
    )


@dsl.jit
def publish_gmm2_column_complete(ctx, base, padded):
    # Scalar must observe the MTE2-side FIFO Full wait before publishing completion.
    vec_sync_notify(dsl.PIPE.MTE2, dsl.PIPE.S, 6)
    vec_sync_wait(dsl.PIPE.MTE2, dsl.PIPE.S, 6)
    flags = alln_flags(ctx, base)
    group = padded // TILE_M
    dsl.scalar.vec_store_bypass(
        flags.ptr((group * CACHELINE_WORDS,)), d.int32(1), atomic_add=True
    )
    dsl.dci()


@dsl.jit
def dispatch_credits_available(ctx, base, begin, end, worker, max_output, counts):
    available = True
    clipped_begin = scalar_min(begin[2], max_output)
    clipped_end = scalar_min(end[2], max_output)
    if clipped_begin < clipped_end:
        core_begin, owned = dispatch_worker_range(
            clipped_begin, clipped_end, worker, ctx.cores
        )
        core_end = core_begin + owned
        expert = begin[0]
        logical = begin[2] - begin[1]
        padded = begin[3] - begin[1]
        exclusive = end[0]
        if end[1] != 0:
            exclusive += 1
        region = ctx.layout.regions["workspace.native_gmm1_rows"]
        flags = tensor_at(base, region, d.int32, (region.size // 4,))
        ring_groups = ctx.ring_rows // TILE_M
        gate_tiles = ctx.intermediate * 2 // TILE_N
        while expert < exclusive and logical < core_end:
            rows = d.int64(dsl.scalar.load_bypass(counts.ptr((worker, expert))))
            first = scalar_max(logical, core_begin)
            stop = scalar_min(logical + rows, core_end)
            if first < stop:
                for group in dsl.range(
                    (padded + first - logical) // TILE_M,
                    (padded + stop - logical - 1) // TILE_M + 1,
                ):
                    generation = group // ring_groups
                    if generation > 0:
                        slot = group % ring_groups
                        observed = dsl.scalar.load_bypass(
                            flags.ptr((slot * CACHELINE_WORDS,))
                        )
                        if observed != generation * gate_tiles:
                            available = False
            logical += rows
            padded += ((rows + TILE_M - 1) // TILE_M) * TILE_M
            expert += 1
    return available


@dsl.jit
def service_tokens(ctx, base, worker, counts, metadata, gmm2_base, peer_output, state):
    expert, local, logical, padded, row, slot, write_pending0, write_pending1 = state
    sent = d.int64(0)
    active = True
    flags = alln_flags(ctx, base)
    ub = dsl.make_buffer(dsl.UB.view((UB_BYTES,), dtype=d.uint8))
    while expert < ctx.experts and sent < COMBINE_SLOTS and active:
        total = d.int64(dsl.scalar.load_bypass(counts.ptr((worker, expert))))
        if local >= total:
            expert += 1
            local = d.int64(0)
            row = d.int64(worker)
        else:
            rows = total - local
            if rows > TILE_M:
                rows = d.int64(TILE_M)
            group = padded // TILE_M
            target = (ctx.hidden + TILE_N - 1) // TILE_N
            observed = dsl.scalar.load_bypass(flags.ptr((group * CACHELINE_WORDS,)))
            if observed != target:
                active = False
            else:
                if row < rows:
                    if slot == 0:
                        if write_pending0 != 0:
                            vec_sync_wait(dsl.PIPE.MTE3, dsl.PIPE.MTE2, 6)
                    else:
                        if write_pending1 != 0:
                            vec_sync_wait(dsl.PIPE.MTE3, dsl.PIPE.MTE2, 7)
                    output = gmm2_group_view(ctx, gmm2_base, padded)
                    token_buffer = ub.reinterpret(
                        d.bfloat16,
                        dsl.make_layout((1, ctx.hidden)),
                        offset=COMBINE_UB_BASE + slot * (2 * ctx.hidden),
                    )
                    dsl.mem_copy(token_buffer, output[row : row + 1, 0 : ctx.hidden])
                    rank = dsl.scalar.load_bypass(metadata.ptr((logical + row, 0)))
                    token = dsl.scalar.load_bypass(metadata.ptr((logical + row, 1)))
                    topk = dsl.scalar.load_bypass(metadata.ptr((logical + row, 2)))
                    peer_base = dsl.scalar.load_bypass(peer_output.ptr((rank,)))
                    address = (
                        peer_base + (d.int64(token) * ctx.topk + topk) * ctx.hidden * 2
                    )
                    target_row = raw_at(address, d.bfloat16, (1, ctx.hidden))
                    if slot == 0:
                        vec_sync_notify(dsl.PIPE.MTE2, dsl.PIPE.MTE3, 6)
                        vec_sync_wait(dsl.PIPE.MTE2, dsl.PIPE.MTE3, 6)
                    else:
                        vec_sync_notify(dsl.PIPE.MTE2, dsl.PIPE.MTE3, 7)
                        vec_sync_wait(dsl.PIPE.MTE2, dsl.PIPE.MTE3, 7)
                    # The last local GMM2 read completes before releasing its generation.
                    if row + ctx.cores >= rows:
                        vec_sync_notify(dsl.PIPE.MTE2, dsl.PIPE.S, 6)
                        vec_sync_wait(dsl.PIPE.MTE2, dsl.PIPE.S, 6)
                        publish_gmm2_read_credit(ctx, base, padded)
                    dsl.mem_copy(target_row, token_buffer)
                    if slot == 0:
                        vec_sync_notify(dsl.PIPE.MTE3, dsl.PIPE.MTE2, 6)
                        write_pending0 = d.int64(1)
                    else:
                        vec_sync_notify(dsl.PIPE.MTE3, dsl.PIPE.MTE2, 7)
                        write_pending1 = d.int64(1)
                    slot = 1 - slot
                    row += ctx.cores
                    sent += 1
                else:
                    # Empty owners also wait until all columns are ready before releasing credit.
                    publish_gmm2_read_credit(ctx, base, padded)
                if row >= rows:
                    local += rows
                    logical += rows
                    padded += TILE_M
                    row = d.int64(worker)
                    if local >= total:
                        expert += 1
                        local = d.int64(0)
                    active = False
    return (
        expert,
        local,
        logical,
        padded,
        row,
        slot,
        write_pending0,
        write_pending1,
    ), sent


@dsl.jit
def idle_if_no_send(sent):
    if sent == 0:
        started = dsl.get_system_cycle()
        while dsl.get_system_cycle() - started < 100:
            pass


@dsl.jit
def consume_routed_g2_output(
    ctx, base, worker, padded, counts, metadata, gmm2_base, peer_output, issued, cstate
):
    flags = issued_flags(ctx, base)
    expected = issued + 1
    observed = dsl.scalar.load_bypass(flags.ptr((worker * CACHELINE_WORDS,)))
    while observed < expected:
        cstate, sent = service_tokens(
            ctx, base, worker, counts, metadata, gmm2_base, peer_output, cstate
        )
        idle_if_no_send(sent)
        observed = dsl.scalar.load_bypass(flags.ptr((worker * CACHELINE_WORDS,)))
    wait_gmm_output(10)
    publish_gmm2_column_complete(ctx, base, padded)
    acknowledge_epilogue(10)
    cstate, _ = service_tokens(
        ctx, base, worker, counts, metadata, gmm2_base, peer_output, cstate
    )
    return expected, cstate


@dsl.jit
def drain_remote_writes(write_pending0, write_pending1):
    if write_pending0 != 0:
        vec_sync_wait(dsl.PIPE.MTE3, dsl.PIPE.MTE2, 6)
    if write_pending1 != 0:
        vec_sync_wait(dsl.PIPE.MTE3, dsl.PIPE.MTE2, 7)


@dsl.jit
def finish_paired_combine(
    ctx, base, worker, counts, metadata, gmm2_base, peer_output, state, epoch
):
    region = ctx.layout.regions["workspace.native_c_issued"]
    cursors = tensor_at(base, region, d.int64, (ctx.cores, 8))
    expert, local, logical, padded, row, slot, write_pending0, write_pending1 = state
    lane = dsl.get_subblock_id()
    tag = d.int64(d.uint32(epoch)) + 1
    if lane == 1:
        # The first eight bytes of this cacheline still belong to the AIC issue hint.
        drain_remote_writes(write_pending0, write_pending1)
        vec_sync_notify(dsl.PIPE.MTE2, dsl.PIPE.S, 6)
        vec_sync_wait(dsl.PIPE.MTE2, dsl.PIPE.S, 6)
        dsl.scalar.vec_store_bypass(cursors.ptr((worker, 1)), expert)
        dsl.scalar.vec_store_bypass(cursors.ptr((worker, 2)), local)
        dsl.scalar.vec_store_bypass(cursors.ptr((worker, 3)), logical)
        dsl.scalar.vec_store_bypass(cursors.ptr((worker, 4)), padded)
        dsl.scalar.vec_store_bypass(cursors.ptr((worker, 5)), row)
        dsl.dci()
        dsl.scalar.vec_store_bypass(cursors.ptr((worker, 7)), tag)
        dsl.dci()
    else:
        # This V0 has consumed its last routed activation. Retire its UB writes.
        vec_sync_notify(dsl.PIPE.MTE3, dsl.PIPE.S, 6)
        vec_sync_wait(dsl.PIPE.MTE3, dsl.PIPE.S, 6)
        flags = tensor_at(base, region, d.int64, (ctx.cores * 8,))
        wait_equals(flags, worker * 8 + 7, tag)
        expert = dsl.scalar.load_bypass(cursors.ptr((worker, 1)))
        local = dsl.scalar.load_bypass(cursors.ptr((worker, 2)))
        logical = dsl.scalar.load_bypass(cursors.ptr((worker, 3)))
        padded = dsl.scalar.load_bypass(cursors.ptr((worker, 4)))
        row = dsl.scalar.load_bypass(cursors.ptr((worker, 5)))

    slot = d.int64(0)
    write_pending0 = d.int64(0)
    write_pending1 = d.int64(0)
    while expert < ctx.experts:
        total = d.int64(dsl.scalar.load_bypass(counts.ptr((worker, expert))))
        if local >= total:
            expert += 1
            local = d.int64(0)
            row = d.int64(worker)
        else:
            if (padded // TILE_M + worker) % 2 == lane:
                end = padded + TILE_M
                state = (
                    expert,
                    local,
                    logical,
                    padded,
                    row,
                    slot,
                    write_pending0,
                    write_pending1,
                )
                while state[3] < end:
                    state, sent = service_tokens(
                        ctx,
                        base,
                        worker,
                        counts,
                        metadata,
                        gmm2_base,
                        peer_output,
                        state,
                    )
                    idle_if_no_send(sent)
                (
                    expert,
                    local,
                    logical,
                    padded,
                    row,
                    slot,
                    write_pending0,
                    write_pending1,
                ) = state
            else:
                # The other lane owns both the remaining rows and this worker's one vote.
                rows = total - local
                if rows > TILE_M:
                    rows = d.int64(TILE_M)
                local += rows
                logical += rows
                padded += TILE_M
                row = d.int64(worker)
    drain_remote_writes(write_pending0, write_pending1)
