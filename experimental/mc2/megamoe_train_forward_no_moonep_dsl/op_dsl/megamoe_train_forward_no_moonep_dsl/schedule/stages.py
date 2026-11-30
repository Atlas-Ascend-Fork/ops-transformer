"""Tile traversal and producer/consumer handoffs for fixed-owner forward."""

import cannbotdsl as dsl
from cannbotdsl import dtypes as d
from cannbotdsl.ops.cube import set_mmad_direction
from cannbotdsl.ops.sync import cube_sync_notify, cube_sync_wait

from ..common.geometry import CACHELINE_WORDS, META_WORDS
from ..common.reserves import balanced_route_rows
from ..common.sync import (
    drain_gmm1_slots,
    publish_gmm_output,
    reserve_epilogue_credit,
    retire_shared_output,
    gmm1_slot_event,
    wait_activation_ready,
)
from ..routing.combine import consume_routed_g2_output, publish_issued
from ..w16a16.activation import consume_bf16
from ..w16a16.stages import (
    consume_bf16_shared_tile,
    issue_bf16_gmm1_tile,
    issue_bf16_routed_gmm2_tile,
    issue_bf16_shared_gmm2_tile,
    whole_expert_bypass,
)
from ..w8a8.gmm import retire_shared_l1
from ..w8a8.routed import compute_routed_a8w8, issue_routed_g1, local_expert_weights
from ..w8a8.routed_activation import consume_slot
from ..w8a8.shared import (
    consume_shared_mx_tile,
    issue_shared_g2_tile,
    issue_shared_mx_gmm1,
    wait_shared_input_group,
)
from .lifecycle import (
    gmm2_group_view,
    publish_activation_consumed,
    wait_activation_reuse,
    wait_gmm1_reuse,
    wait_gmm2_reuse,
)
from .tiles import (
    first_tile_for_core,
    rotated_g2_tile,
    swizzle_tile,
    wait_dispatch_rows,
)


@dsl.jit
def _shared_g1_tiles(
    ctx,
    first,
    tiles,
    producer,
    consumer,
    x,
    weight,
    expert,
    activation,
    ready,
    reserve,
    activation_clamp,
    input_scale,
    weight_scale,
    activation_scale,
    group_flags,
    inside_aiv0=False,
):
    pending = d.int64(0)
    frontier0, frontier1, frontier2 = d.int32(0), d.int32(0), d.int32(0)
    for index in dsl.range(first, tiles, ctx.cores):
        m, n, rows = swizzle_tile(index, ctx.tokens, 2 * ctx.intermediate)
        if dsl.is_aic():
            if dsl.const_expr(group_flags is not None):
                frontier0, frontier1, frontier2 = wait_shared_input_group(
                    ctx, group_flags, m // 256, frontier0, frontier1, frontier2
                )
            if dsl.const_expr(input_scale is None):
                set_mmad_direction("n")
            slot = pending % 2
            if pending >= 2:
                gmm1_slot_event(slot, False, True, False)
            if dsl.const_expr(input_scale is None):
                issue_bf16_gmm1_tile(
                    ctx,
                    producer.next_write(),
                    x,
                    weight,
                    expert,
                    m,
                    n,
                    rows,
                    ctx.tokens <= 256,
                )
            else:
                issue_shared_mx_gmm1(
                    ctx,
                    producer.next_write(),
                    x,
                    input_scale,
                    weight,
                    weight_scale,
                    m,
                    n,
                    rows,
                )
            gmm1_slot_event(slot, True, True, True)
            pending += 1
        if dsl.is_aiv():
            consume = True
            if dsl.const_expr(not inside_aiv0):
                consume = dsl.get_subblock_id() == 0
            if consume:
                slot = pending % 2
                gmm1_slot_event(slot, True, False, False)
                if dsl.const_expr(input_scale is None):
                    consume_bf16_shared_tile(
                        consumer.next_read(),
                        activation,
                        ready,
                        m,
                        n,
                        rows,
                        reserve,
                        activation_clamp,
                    )
                else:
                    consume_shared_mx_tile(
                        consumer.next_read(),
                        activation,
                        activation_scale,
                        ready,
                        m,
                        n,
                        rows,
                        reserve,
                        activation_clamp,
                    )
                gmm1_slot_event(slot, False, False, True)
                pending += 1
    if dsl.is_aic():
        drain_gmm1_slots(pending)
        if dsl.const_expr(input_scale is not None):
            retire_shared_l1()


@dsl.jit
def run_shared_g1(
    ctx,
    start,
    x,
    weight,
    expert,
    activation,
    ready,
    reserve,
    activation_clamp,
    input_scale=None,
    weight_scale=None,
    activation_scale=None,
    group_flags=None,
):
    # W8 uses fresh cursors per shared expert. BF16 keeps the forward's gate rings.
    if dsl.const_expr(input_scale is not None):
        producer = dsl.make_ring_buffer(ctx.producer_slots)
        consumer = dsl.make_ring_buffer(ctx.consumer_slots)
    else:
        producer = ctx.gate_output
        consumer = ctx.gate_input
    worker = dsl.get_block_idx()
    tiles = ((ctx.tokens + 255) // 256) * (2 * ctx.intermediate // 256)
    first = first_tile_for_core(worker, start, ctx.cores)
    if dsl.const_expr(input_scale is not None):
        if dsl.is_aic():
            _shared_g1_tiles(
                ctx,
                first,
                tiles,
                producer,
                consumer,
                x,
                weight,
                expert,
                activation,
                ready,
                reserve,
                activation_clamp,
                input_scale,
                weight_scale,
                activation_scale,
                group_flags,
            )
        if dsl.is_aiv():
            if dsl.get_subblock_id() == 0:
                _shared_g1_tiles(
                    ctx,
                    first,
                    tiles,
                    producer,
                    consumer,
                    x,
                    weight,
                    expert,
                    activation,
                    ready,
                    reserve,
                    activation_clamp,
                    input_scale,
                    weight_scale,
                    activation_scale,
                    None,
                    True,
                )
    else:
        _shared_g1_tiles(
            ctx,
            first,
            tiles,
            producer,
            consumer,
            x,
            weight,
            expert,
            activation,
            ready,
            reserve,
            activation_clamp,
            None,
            None,
            None,
            None,
        )
    return (start + tiles) % ctx.cores


@dsl.jit
def run_routed_g1_slice(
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
    dispatch_scales=None,
    activation_scales=None,
):
    expert, local, logical, padded = position
    physical = logical
    if dsl.const_expr(ctx.ring_rows > 0):
        physical = padded % ctx.ring_rows
    bypass, whole_expert = False, False
    weight, scale = None, None
    if dsl.const_expr(dispatch_scales is None):
        bypass = whole_expert_bypass(local, rows, total)
    tiles = ((rows + 255) // 256) * (2 * ctx.intermediate // 256)
    first = first_tile_for_core(worker, start, ctx.cores)
    if dsl.const_expr(dispatch_scales is not None):
        whole_expert = local == 0 and rows == total
        weight, scale = local_expert_weights(
            weights, expert, 2 * ctx.intermediate, ctx.hidden
        )
    balanced = d.int64(0)
    if dsl.const_expr(reserve is not None):
        if dsl.is_aiv():
            if dsl.get_subblock_id() == 0:
                balanced = balanced_route_rows(prefix, worker, expert, ctx.ranks, total)
    last_group = d.int64(-1)
    for index in dsl.range(first, tiles, ctx.cores):
        m, n, active = swizzle_tile(index, rows, 2 * ctx.intermediate, ctx.groups)
        group = (local + m) // 256
        flag = expert * ctx.ready_stride + group * CACHELINE_WORDS
        if dsl.is_aic():
            if group != last_group:
                wait_dispatch_rows(dispatch_ready, flag, active)
                last_group = group
            # BF16 enters the FIX slot after the row generation is ready. W8 waits for its ACK first.
            if dsl.const_expr(dispatch_scales is None):
                wait_gmm1_reuse(ctx, base, padded + m, n)
                set_mmad_direction("n")
            slot = pending % 2
            if pending >= 2:
                gmm1_slot_event(slot, False, True, False)
            if dsl.const_expr(dispatch_scales is None):
                issue_bf16_gmm1_tile(
                    ctx,
                    ctx.gate_output.next_write(),
                    dispatched,
                    weights,
                    expert,
                    physical + m,
                    n,
                    active,
                    bypass,
                )
            else:
                wait_gmm1_reuse(ctx, base, padded + m, n)
                destination = ctx.gmm.v0_producer.next_write()
                if whole_expert and rows <= 256:
                    issue_routed_g1(
                        ctx,
                        destination,
                        dispatched,
                        dispatch_scales,
                        weight,
                        scale,
                        physical + m,
                        active,
                        ctx.hidden,
                        2 * ctx.intermediate,
                        n // 2,
                        4,
                    )
                else:
                    issue_routed_g1(
                        ctx,
                        destination,
                        dispatched,
                        dispatch_scales,
                        weight,
                        scale,
                        physical + m,
                        active,
                        ctx.hidden,
                        2 * ctx.intermediate,
                        n // 2,
                        0,
                    )
            gmm1_slot_event(slot, True, True, True)
            pending += 1
        if dsl.is_aiv():
            if dsl.get_subblock_id() == 0:
                slot = pending % 2
                gmm1_slot_event(slot, True, False, False)
                wait_activation_reuse(ctx, base, padded + m)
                tile_reserve = None
                if dsl.const_expr(reserve is not None):
                    tile_reserve = (
                        reserve[0],
                        reserve[1],
                        prefix,
                        worker,
                        expert,
                        ctx.ranks,
                        logical - local,
                        total,
                        balanced,
                        n // 2,
                    )
                if dsl.const_expr(dispatch_scales is None):
                    consume_bf16(
                        ctx.gate_input.next_read(),
                        metadata[logical + m : logical + m + active, :META_WORDS],
                        activation[
                            physical + m : physical + m + active, n // 2 : n // 2 + 128
                        ],
                        activation_ready,
                        flag,
                        active,
                        activation_clamp,
                        tile_reserve,
                        local + m,
                    )
                else:
                    consume_slot(
                        ctx.gmm.v0_consumer.next_read(),
                        metadata[logical + m : logical + m + active, 0:META_WORDS],
                        activation[
                            physical + m : physical + m + active, n // 2 : n // 2 + 128
                        ],
                        activation_scales[
                            physical + m : physical + m + active, n // 64 : n // 64 + 4
                        ],
                        activation_ready,
                        flag,
                        active,
                        activation_clamp,
                        tile_reserve,
                        local + m,
                    )
                gmm1_slot_event(slot, False, False, True)
                publish_activation_consumed(ctx, base, padded + m, n)
                pending += 1
    return (start + tiles) % ctx.cores, pending


@dsl.jit
def run_routed_g2_slice(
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
    activation_scales=None,
):
    expert, local, logical, padded = position
    physical = logical
    if dsl.const_expr(ctx.ring_rows > 0):
        physical = padded % ctx.ring_rows
    bypass, whole_expert = False, False
    weight, scale = None, None
    if dsl.const_expr(activation_scales is None):
        bypass = whole_expert_bypass(local, rows, total)
    m_tiles = (rows + 255) // 256
    tiles = m_tiles * ((ctx.hidden + 255) // 256)
    first = first_tile_for_core(worker, start, ctx.cores)
    ready_step = 256
    if dsl.const_expr(activation_scales is not None):
        whole_expert = local == 0 and rows == total
        weight, scale = local_expert_weights(
            weights, expert, ctx.hidden, ctx.intermediate
        )
        ready_step = 128
    last_group = d.int64(-1)
    for index in dsl.range(first, tiles, ctx.cores):
        if dsl.const_expr(activation_scales is None):
            m, n, active = rotated_g2_tile(index, rows, m_tiles, ctx.cores)
        else:
            m, n, active = index * 0, index * 0, rows * 0
            if rows == ctx.groups * 256:
                m, n, active = rotated_g2_tile(index, rows, ctx.groups, ctx.cores)
            else:
                m, n, active = rotated_g2_tile(
                    index, rows, (rows + 255) // 256, ctx.cores
                )
        group = (local + m) // 256
        if dsl.is_aic():
            output = gmm2_group_view(ctx, gmm2_base, padded + m)
            if group != last_group:
                wait_gmm2_reuse(ctx, base, padded + m)
                wait_activation_ready(
                    activation_ready,
                    active,
                    ctx.intermediate,
                    ready_step,
                    expert * ctx.ready_stride + group * CACHELINE_WORDS,
                )
                last_group = group
            pending = reserve_epilogue_credit(pending, 10, 1)
            if dsl.const_expr(activation_scales is None):
                issue_bf16_routed_gmm2_tile(
                    ctx,
                    activation,
                    weights,
                    output,
                    expert,
                    physical + m,
                    n,
                    active,
                    total,
                    bypass,
                )
            else:
                compute_routed_a8w8(
                    ctx.gmm,
                    activation,
                    activation_scales,
                    weight,
                    scale,
                    output,
                    physical + m,
                    0,
                    n,
                    active,
                    ctx.intermediate,
                    ctx.hidden,
                    n,
                    False,
                    256,
                    whole_expert and rows <= 256,
                )
            publish_gmm_output(10, 1)
            issued += 1
            publish_issued(ctx, base, worker, issued)
        if dsl.is_aiv():
            if dsl.get_subblock_id() == 1:
                issued, cstate = consume_routed_g2_output(
                    ctx,
                    base,
                    worker,
                    padded + m,
                    counts,
                    metadata,
                    gmm2_base,
                    peer_output,
                    issued,
                    cstate,
                )
    return (start + tiles) % ctx.cores, pending, issued, cstate


@dsl.jit
def run_shared_g2(
    ctx,
    start,
    activation,
    weight,
    expert,
    ready,
    output,
    done,
    progress,
    epoch,
    activation_scale=None,
    weight_scale=None,
):
    tiles = ((ctx.tokens + 255) // 256) * ((ctx.hidden + 255) // 256)
    if dsl.is_aic():
        worker = dsl.get_block_idx()
        first = first_tile_for_core(worker, start, ctx.cores)
        phase = d.uint64(d.uint32(epoch)) * 4294967296 + d.uint64(start) * 16777216
        if dsl.const_expr(progress is not None):
            dsl.scalar.cube_store_bypass(
                progress.ptr((worker * 8 + 1,)), d.int64(phase)
            )
        previous_group = d.int64(-1)
        pending_row = d.int64(-1)
        for index in dsl.range(first, tiles + ctx.cores, ctx.cores):
            current_row = d.int64(-1)
            if index < tiles:
                m, n, rows = swizzle_tile(
                    index, ctx.tokens, ctx.hidden, ctx.gmm2_group_rows
                )
                group = m // 256
                retained_a = ()
                if dsl.const_expr(activation_scale is not None):
                    if dsl.const_expr(ctx.gmm2.retained_a_offset > 0):
                        retained_a = (group == previous_group,)
                if group != previous_group:
                    wait_activation_ready(
                        ready, rows, ctx.intermediate, 256, group * CACHELINE_WORDS
                    )
                    previous_group = group
                if dsl.const_expr(activation_scale is None):
                    issue_bf16_shared_gmm2_tile(
                        ctx, activation, weight, output, expert, m, n, rows
                    )
                else:
                    issue_shared_g2_tile(
                        ctx,
                        m,
                        n,
                        rows,
                        activation,
                        activation_scale,
                        weight,
                        weight_scale,
                        output,
                        retained_a,
                    )
                current_row = m
            if pending_row >= 0:
                if dsl.const_expr(progress is not None):
                    cube_sync_wait(dsl.PIPE.FIXPIPE, dsl.PIPE.S, 0)
                    retired = d.uint64((index - first) // ctx.cores)
                    dsl.scalar.cube_store_bypass(
                        progress.ptr((worker * 8 + 1,)), d.int64(phase + retired)
                    )
                else:
                    retire_shared_output(done, pending_row)
            if index < tiles:
                cube_sync_notify(dsl.PIPE.FIXPIPE, dsl.PIPE.S, 0)
            pending_row = current_row
    return (start + tiles) % ctx.cores
