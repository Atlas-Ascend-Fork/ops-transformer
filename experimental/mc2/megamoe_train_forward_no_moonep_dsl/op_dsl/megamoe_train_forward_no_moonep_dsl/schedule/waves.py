"""Routed wave scheduling and expert-slice traversal."""

import cannbotdsl as dsl
from cannbotdsl import dtypes as d
from cannbotdsl.ops.sync import vec_sync_block_arrive, vec_sync_notify, vec_sync_wait

from ..routing.combine import finish_paired_combine
from ..routing.counts import (
    compute_expert_count_tables,
    export_count_workspace,
    wait_for_count_table,
)
from ..common.sync import drain_gmm1_slots
from .dispatch import dispatch_scheduled_wave
from .lifecycle import gmm2_address
from .stages import run_routed_g1_slice, run_routed_g2_slice
from .tiles import advance_position, wait_count_workspace


@dsl.jit
def advance_skipped_gmm1(ctx, begin, end, counts, worker, start):
    position = begin
    exclusive = end[0]
    if end[1] != 0:
        exclusive += 1
    while position[0] < exclusive:
        expert, local, logical, padded = position
        total = d.int64(dsl.scalar.load_bypass(counts.ptr((worker, expert))))
        stop = total
        if expert == end[0]:
            stop = end[1]
        rows = stop - local
        if rows > 0:
            start = (
                start + ((rows + 255) // 256) * (ctx.intermediate * 2 // 256)
            ) % ctx.cores
        position = (
            expert + 1,
            d.int64(0),
            logical + rows,
            padded + ((rows + 255) // 256) * 256,
        )
    return start


@dsl.jit
def run_gmm1_wave(
    ctx,
    base,
    position,
    counts,
    worker,
    start,
    pending,
    dispatched,
    weights,
    metadata,
    dispatch_ready,
    activation,
    activation_ready,
    reserve,
    prefix,
    activation_clamp,
    dispatch_scales,
    activation_scales,
):
    used = d.int64(0)
    while position[0] < ctx.experts and used < ctx.groups:
        total = d.int64(dsl.scalar.load_bypass(counts.ptr((worker, position[0]))))
        end, used, rows = advance_position(position, total, ctx.groups, used)
        if rows > 0:
            start, pending = run_routed_g1_slice(
                ctx,
                base,
                position,
                rows,
                worker,
                start,
                pending,
                dispatched,
                weights,
                metadata,
                dispatch_ready,
                activation,
                activation_ready,
                reserve,
                prefix,
                total,
                activation_clamp,
                dispatch_scales,
                activation_scales,
            )
        position = end
    return position, start, pending


@dsl.jit
def run_gmm2_wave(
    ctx,
    base,
    position,
    end,
    worker,
    start,
    pending,
    issued,
    cstate,
    counts,
    metadata,
    activation,
    weights,
    activation_ready,
    gmm2_base,
    peer_output,
    activation_scales,
):
    exclusive = end[0]
    if end[1] != 0:
        exclusive += 1
    while position[0] < exclusive:
        expert, local, logical, padded = position
        total = d.int64(dsl.scalar.load_bypass(counts.ptr((worker, expert))))
        stop = total
        if expert == end[0]:
            stop = end[1]
        rows = stop - local
        if rows > 0:
            start, pending, issued, cstate = run_routed_g2_slice(
                ctx,
                base,
                position,
                rows,
                total,
                worker,
                start,
                pending,
                issued,
                cstate,
                counts,
                metadata,
                activation,
                weights,
                activation_ready,
                gmm2_base,
                peer_output,
                activation_scales,
            )
        position = (
            expert + 1,
            d.int64(0),
            logical + rows,
            padded + ((rows + 255) // 256) * 256,
        )
    return end, start, pending, issued, cstate


@dsl.jit
def run_routed_waves(
    ctx,
    packed,
    base,
    epoch,
    max_output,
    start,
    count_slots,
    peer_input,
    indices,
    peer_output,
    weights1,
    weights2,
    dispatched,
    dispatch_scales,
    metadata,
    dispatch_ready,
    activation,
    activation_scales,
    activation_ready,
    counts,
    prefix,
    counts_ready,
    reserve,
    activation_clamp,
):
    worker = dsl.get_block_idx()
    comm_role = False
    if dsl.is_aiv():
        if dsl.get_subblock_id() == 0:
            vec_sync_block_arrive(dsl.PIPE.V, 9, mode=0)
        else:
            comm_role = True
            wait_for_count_table(
                count_slots,
                ctx.dispatch.prefix,
                ctx.dispatch.expert_counts,
                ctx.experts * ctx.ranks,
                epoch % 128 + 128,
            )
            compute_expert_count_tables(
                ctx.dispatch.prefix,
                ctx.dispatch.expert_counts,
                ctx.experts,
                ctx.ranks,
                max_output,
            )
            vec_sync_block_arrive(dsl.PIPE.V, 9, mode=0)
            vec_sync_notify(dsl.PIPE.V, dsl.PIPE.S, 2)
            vec_sync_wait(dsl.PIPE.V, dsl.PIPE.S, 2)
            export_count_workspace(ctx.dispatch, prefix, counts, counts_ready, worker)
    wait_count_workspace(counts_ready, worker)

    gmm2_base = gmm2_address(ctx, base)
    origin = (d.int64(0), d.int64(0), d.int64(0), d.int64(0))
    begin, g1_pos, g2_pos, dispatch_pos = origin, origin, origin, origin
    prepared, lagging = False, False
    prepared_end, lagging_end = origin, origin
    pending1, pending2, issued = d.int64(0), d.int64(0), d.int64(0)
    cstate = (
        d.int64(0),
        d.int64(0),
        d.int64(0),
        d.int64(0),
        d.int64(worker),
        d.int64(0),
        d.int64(0),
        d.int64(0),
    )
    cursor = d.int32(0)
    first_wave = True
    while begin[0] < ctx.experts:
        wave_start = start
        end = begin
        if comm_role:
            if prepared:
                end = prepared_end
            else:
                dispatch_pos, cstate, cursor = dispatch_scheduled_wave(
                    ctx,
                    packed,
                    first_wave,
                    base,
                    dispatch_pos,
                    worker,
                    max_output,
                    counts,
                    prefix,
                    peer_input,
                    indices,
                    metadata,
                    dispatch_ready,
                    gmm2_base,
                    peer_output,
                    cstate,
                    cursor,
                )
                end = dispatch_pos
            if end[0] < ctx.experts:
                # The current and lookahead dispatch both use the first-wave slot budget.
                dispatch_pos, cstate, cursor = dispatch_scheduled_wave(
                    ctx,
                    packed,
                    first_wave,
                    base,
                    dispatch_pos,
                    worker,
                    max_output,
                    counts,
                    prefix,
                    peer_input,
                    indices,
                    metadata,
                    dispatch_ready,
                    gmm2_base,
                    peer_output,
                    cstate,
                    cursor,
                )
                prepared_end, prepared = dispatch_pos, True
            else:
                prepared = False
            start = advance_skipped_gmm1(ctx, begin, end, counts, worker, start)
        else:
            g1_pos, start, pending1 = run_gmm1_wave(
                ctx,
                base,
                g1_pos,
                counts,
                worker,
                start,
                pending1,
                dispatched,
                weights1,
                metadata,
                dispatch_ready,
                activation,
                activation_ready,
                reserve,
                prefix,
                activation_clamp,
                dispatch_scales,
                activation_scales,
            )
            end = g1_pos
        first_wave = False
        g1_end = start
        if lagging:
            g2_pos, start, pending2, issued, cstate = run_gmm2_wave(
                ctx,
                base,
                g2_pos,
                lagging_end,
                worker,
                start,
                pending2,
                issued,
                cstate,
                counts,
                metadata,
                activation,
                weights2,
                activation_ready,
                gmm2_base,
                peer_output,
                activation_scales,
            )
        lagging_end, lagging = end, True
        if end[0] < ctx.experts and start == wave_start and g1_end != wave_start:
            start = g1_end
        begin = end
    if lagging:
        g2_pos, start, pending2, issued, cstate = run_gmm2_wave(
            ctx,
            base,
            g2_pos,
            lagging_end,
            worker,
            start,
            pending2,
            issued,
            cstate,
            counts,
            metadata,
            activation,
            weights2,
            activation_ready,
            gmm2_base,
            peer_output,
            activation_scales,
        )
    if dsl.is_aiv():
        finish_paired_combine(
            ctx, base, worker, counts, metadata, gmm2_base, peer_output, cstate, epoch
        )
    if dsl.is_aic():
        drain_gmm1_slots(pending1)
    return start, pending2
