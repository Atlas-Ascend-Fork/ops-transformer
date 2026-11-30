"""Dispatch scheduling shared by the native W8 and W16 forward paths."""

import cannbotdsl as dsl
from cannbotdsl import dtypes as d

from ..common.device import scalar_min, tensor_at
from ..routing.combine import (
    dispatch_credits_available,
    idle_if_no_send,
    service_tokens,
)
from ..routing.counts import reload_dispatch_prefix
from ..routing.dispatch import dispatch_token_range
from .tiles import plan_dispatch_slice


@dsl.jit
def plan_wave(ctx, counts, worker, position):
    used = d.int64(0)
    while position[0] < ctx.experts and used < ctx.groups:
        _, position, used = plan_dispatch_slice(
            counts, worker, ctx.experts, ctx.groups, used, position
        )
    return position


@dsl.jit
def issue_dispatch_range(
    ctx,
    packed,
    base,
    begin,
    end,
    worker,
    max_output,
    prefix,
    peer_input,
    indices,
    ready,
    cursor,
    slots,
):
    exclusive = end[0]
    if end[1] != 0:
        exclusive += 1
    reload_dispatch_prefix(
        ctx.dispatch, prefix, worker, d.int32(begin[0]), d.int32(exclusive)
    )
    regions = ctx.layout.regions
    reuse = regions["workspace.native_gmm1_rows"]
    consumed = tensor_at(base, reuse, d.int32, (reuse.size // 4,))
    if dsl.const_expr(packed):
        token_offset = regions["workspace.dispatched"].offset
        scale_offset = regions["workspace.dispatch_scales"].offset
    else:
        token_offset = regions["workspace.hidden"].offset
        scale_offset = None
    offsets = (
        token_offset,
        scale_offset,
        regions["workspace.metadata"].offset,
        regions["workspace.dispatch_directory"].offset,
        regions["workspace.dispatch_completed"].offset,
        base + regions["workspace.dispatch_records"].offset,
        ctx.layout.records_per_worker,
        ctx.cores,
    )
    return dispatch_token_range(
        ctx.dispatch,
        peer_input,
        indices,
        ready,
        ctx.ready_stride,
        worker,
        ctx.cores,
        max_output,
        begin,
        end,
        ctx.ring_rows,
        slots,
        consumed,
        ctx.intermediate * 2 // 256,
        base,
        offsets,
        cursor,
    )


@dsl.jit
def dispatch_with_c_service(
    ctx,
    packed,
    base,
    begin,
    worker,
    max_output,
    counts,
    prefix,
    peer_input,
    indices,
    metadata,
    ready,
    gmm2_base,
    peer_output,
    cstate,
    cursor,
    slots,
):
    end = plan_wave(ctx, counts, worker, begin)
    if dsl.const_expr(ctx.ring_rows > 0):
        available = dispatch_credits_available(
            ctx, base, begin, end, worker, max_output, counts
        )
        while not available:
            cstate, sent = service_tokens(
                ctx, base, worker, counts, metadata, gmm2_base, peer_output, cstate
            )
            idle_if_no_send(sent)
            available = dispatch_credits_available(
                ctx, base, begin, end, worker, max_output, counts
            )
    if dsl.const_expr(packed):
        cursor = issue_dispatch_range(
            ctx,
            packed,
            base,
            begin,
            end,
            worker,
            max_output,
            prefix,
            peer_input,
            indices,
            ready,
            cursor,
            slots,
        )
    else:
        lo = scalar_min(begin[2], max_output)
        hi = scalar_min(end[2], max_output)
        if lo < hi:
            cursor = issue_dispatch_range(
                ctx,
                packed,
                base,
                begin,
                end,
                worker,
                max_output,
                prefix,
                peer_input,
                indices,
                ready,
                cursor,
                slots,
            )
    return end, cstate, cursor


@dsl.jit
def dispatch_scheduled_wave(
    ctx,
    packed,
    first_wave,
    base,
    begin,
    worker,
    max_output,
    counts,
    prefix,
    peer_input,
    indices,
    metadata,
    ready,
    gmm2_base,
    peer_output,
    cstate,
    cursor,
):
    # Dispatch DMA events have a compile-time slot count.
    end = begin
    if first_wave:
        end, cstate, cursor = dispatch_with_c_service(
            ctx,
            packed,
            base,
            begin,
            worker,
            max_output,
            counts,
            prefix,
            peer_input,
            indices,
            metadata,
            ready,
            gmm2_base,
            peer_output,
            cstate,
            cursor,
            ctx.dispatch.layout.buffer_count,
        )
    else:
        end, cstate, cursor = dispatch_with_c_service(
            ctx,
            packed,
            base,
            begin,
            worker,
            max_output,
            counts,
            prefix,
            peer_input,
            indices,
            metadata,
            ready,
            gmm2_base,
            peer_output,
            cstate,
            cursor,
            2,
        )
    return end, cstate, cursor
