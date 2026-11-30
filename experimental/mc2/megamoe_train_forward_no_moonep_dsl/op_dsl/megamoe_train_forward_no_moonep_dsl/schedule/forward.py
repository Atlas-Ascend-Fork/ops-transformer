"""The shared MIX launch body for fixed expert ownership."""

import cannbotdsl as dsl
from cannbotdsl import dtypes as d
from cannbotdsl.tensor import make_pointer

from ..common.device import (
    join_aiv,
    rank_exchange,
    tensor_address,
    tensor_at,
    wait_epoch,
)
from ..common.geometry import META_WORDS, align
from ..common.sync import (
    aiv0_event,
    disable_overflow_mode,
    drain_epilogue_credits,
    restore_overflow_mode,
)
from ..routing.input import publish_peer_routes
from ..routing.local_unpermute import run_local_unpermute
from ..routing.unpermute import unpermute_training
from ..w16a16.input import prepare_bf16_input
from ..w8a8.input import prepare_local_input
from ..w8a8.routed import local_expert_weights
from .lifecycle import retire_routed_storage
from .stages import run_shared_g1, run_shared_g2
from .waves import run_routed_waves


@dsl.jit
def begin_epoch(base, region, worker, cores):
    role = worker * 3
    if dsl.is_aiv():
        role += 1 + dsl.get_subblock_id()
    sequences = tensor_at(base, region, d.int32, (cores * 3 * 16,))
    slot = sequences.ptr((role * 16,))
    epoch = d.int64(d.int32(d.uint32(dsl.scalar.load_bypass(slot)) + d.uint32(1)))
    if dsl.is_aic():
        dsl.scalar.cube_store_bypass(slot, d.int32(epoch))
    if dsl.is_aiv():
        dsl.scalar.vec_store_bypass(slot, d.int32(epoch))
    return epoch


@dsl.jit
def wait_input_epoch(ready, worker, epoch):
    if dsl.is_aic():
        # FIX owns UB. Scalar must also observe this invocation's reset.
        aiv0_event(dsl.PIPE.FIXPIPE, 15, True, False)
        wait_epoch(ready, worker * 16, epoch)


@dsl.jit
def finish_output(
    schedule,
    g2_group_rows,
    worker,
    peers,
    window,
    rank,
    epoch,
    shared_z,
    shared_done,
    progress,
    y,
    pending2,
    saved,
):
    layout = schedule.layout
    c = layout.config
    t, h, k = c.tokens, c.hidden, c.topk
    if dsl.is_aiv():
        if dsl.get_subblock_id() == 1 and worker == 0:
            rank_exchange(layout, peers, window, rank, 0, epoch)
        join_aiv()
        combined = tensor_at(
            window, layout.regions["comm.combined"], d.bfloat16, (t * k, h)
        )
        if dsl.const_expr(schedule.local_unpermute):
            run_local_unpermute(
                c,
                g2_group_rows,
                epoch,
                progress,
                combined,
                shared_z[0, 0:t, 0:h].view((t, h)),
                y,
            )
        else:
            unpermute_training(
                c,
                combined,
                shared_z,
                shared_done,
                y,
                h,
                False,
                use_shared_teams=schedule.shared_unpermute_teams,
            )
        join_aiv()
        if dsl.get_subblock_id() == 1 and worker == 0:
            rank_exchange(layout, peers, window, rank, 1, epoch)
        join_aiv()
    if dsl.is_aic():
        drain_epilogue_credits(pending2, 10, 1)
    restore_overflow_mode(saved)


@dsl.jit
def fixed_owner_body(schedule, ctx, shared, inputs, weights, outputs):
    layout = schedule.layout
    c, p = layout.config, layout.regions
    h, i, r = c.hidden, c.intermediate, c.ranks
    t, e, s = c.tokens, c.local_experts, c.shared_experts
    stride = schedule.shared_stride
    x, ids, alpha, peers, rank, workspace = inputs
    w1, w2, sw1, sw2 = weights
    y, reserve_a, reserve_b, shared_reserve_a, shared_reserve_b = outputs

    base = tensor_address(workspace)
    window = dsl.scalar.load_bypass(peers.ptr((rank,)))
    worker = dsl.get_block_idx()
    epoch = begin_epoch(base, p["state.role_sequences"], worker, c.cores)
    saved = disable_overflow_mode()
    ready = tensor_at(base, p["state.input_ready"], d.int32, (c.cores * 16,))
    sync = tensor_at(base, p["state.subgroup_sync"], d.int32, (c.cores * 5 * 16,))
    table = tensor_at(base, p["state.peer_tables"], d.int64, (4 * r,))
    group_flags = None
    if dsl.const_expr(schedule.group_ready):
        group_flags = sync
    if dsl.const_expr(schedule.packed):
        records = tensor_at(
            window, p["comm.records"], d.uint8, (t, layout.record_bytes)
        )
        prepare_local_input(
            layout,
            base,
            worker,
            table,
            peers,
            x,
            alpha,
            ids,
            records,
            rank,
            sync,
            ready,
            epoch,
            schedule.group_ready,
            schedule.dual_aiv_input,
            schedule.input_groups,
            schedule.input_teams,
        )
    else:
        prepare_bf16_input(
            ctx,
            base,
            window,
            worker,
            table,
            peers,
            x,
            ids,
            alpha,
            rank,
            epoch,
            sync,
            ready,
        )
    wait_input_epoch(ready, worker, epoch)

    progress, shared_act, shared_scales = None, None, None
    shared_ready, shared_z, shared_done = None, None, None
    if dsl.const_expr(schedule.local_unpermute):
        progress = tensor_at(base, p["state.input_ready"], d.int64, (c.cores * 8,))
    start = d.int64(0)
    if dsl.const_expr(s > 0):
        if dsl.const_expr(schedule.packed):
            record_address = window + p["comm.records"].offset
            a = dsl.make_tensor(
                make_pointer(d.uint8, record_address, dsl.MemLoc.GM),
                dsl.make_layout((t, h), stride=(layout.record_bytes, 1)),
            )
            sa = dsl.make_tensor(
                make_pointer(
                    d.uint8, record_address + layout.dispatch.token_bytes, dsl.MemLoc.GM
                ),
                dsl.make_layout((t, h // 32), stride=(layout.record_bytes, 1)),
            )
            shared_act = tensor_at(
                base, p["workspace.shared_quant"], d.uint8, (s, t, i)
            )
            shared_scales = tensor_at(
                base, p["workspace.shared_scales"], d.uint8, (s, t, i // 32)
            )
        else:
            a, sa = x, None
            shared_act = tensor_at(
                base, p["workspace.shared_activation"], d.bfloat16, (s, t, i)
            )
        shared_ready = tensor_at(
            base, p["workspace.shared_activation_ready"], d.int32, (s, stride)
        )
        shared_z = tensor_at(base, p["workspace.shared_output"], d.bfloat16, (s, t, h))
        shared_done = tensor_at(
            base, p["workspace.shared_output_ready"], d.int32, (s, stride)
        )
        for expert in dsl.range(s):
            reserve = None
            if dsl.const_expr(shared_reserve_a is not None):
                reserve = (
                    shared_reserve_a[expert, 0:t, 0:i].view((t, i)),
                    shared_reserve_b[expert, 0:t, 0:i].view((t, i)),
                )
            act = shared_act[expert, 0:t, 0:i].view((t, i))
            flag = shared_ready[expert, 0:stride].view((stride,))
            if dsl.const_expr(schedule.packed):
                weight, scale = local_expert_weights(sw1, expert, 2 * i, h)
                act_scale = shared_scales[expert, 0:t, 0 : i // 32].view((t, i // 32))
            else:
                weight, scale, act_scale = sw1, None, None
            start = run_shared_g1(
                shared,
                start,
                a,
                weight,
                expert,
                act,
                flag,
                reserve,
                schedule.activation_clamp,
                sa,
                scale,
                act_scale,
                group_flags,
            )

    peer_input, peer_output = table[:r,], table[3 * r : 4 * r,]
    if dsl.const_expr(schedule.packed):
        publish_peer_routes(
            layout,
            worker,
            ids,
            rank,
            epoch,
            ready,
            sync,
            table[r : 2 * r,],
            table[2 * r : 3 * r,],
            schedule.group_ready,
            schedule.input_groups,
            schedule.input_teams,
            schedule.owned,
            schedule.extra,
        )

    count_slots = tensor_at(window, p["comm.count_slots"], d.int32, (e * r, 128))
    indices = tensor_at(
        window,
        p["comm.indices"],
        d.int16 if c.index_bytes == 2 else d.int32,
        (e * r, layout.dispatch.route_slot_bytes // c.index_bytes),
    )
    rows = layout.stage_rows
    if dsl.const_expr(schedule.packed):
        dispatched = tensor_at(base, p["workspace.dispatched"], d.uint8, (rows, h))
        dispatch_scales = tensor_at(
            base, p["workspace.dispatch_scales"], d.uint8, (rows, h // 32)
        )
    else:
        dispatched = tensor_at(base, p["workspace.hidden"], d.bfloat16, (rows, h))
        dispatch_scales = None
    metadata = tensor_at(
        base,
        p["workspace.metadata"],
        d.int32,
        (align(c.receive_capacity_rows, 256), META_WORDS),
    )
    ready_words = e * schedule.ready_stride
    dispatch_ready = tensor_at(
        base, p["workspace.dispatch_ready"], d.int32, (ready_words,)
    )
    if dsl.const_expr(schedule.packed):
        activation_ready = tensor_at(
            base, p["workspace.activation_ready"], d.int32, (ready_words,)
        )
        activation = tensor_at(base, p["workspace.quant"], d.uint8, (rows, i))
        activation_scales = tensor_at(
            base, p["workspace.quant_scales"], d.uint8, (rows, i // 32)
        )
    else:
        activation = tensor_at(base, p["workspace.activation"], d.bfloat16, (rows, i))
        activation_scales = None
        activation_ready = tensor_at(
            base, p["workspace.activation_ready"], d.int32, (ready_words,)
        )
    counts = tensor_at(base, p["workspace.counts"], d.int32, (c.cores, align(e, 16)))
    prefix = tensor_at(
        base, p["workspace.prefix_backup"], d.int32, (c.cores, align(e * r, 16))
    )
    counts_ready = tensor_at(
        base, p["workspace.counts_ready"], d.int32, (c.cores * 16,)
    )
    routed_reserve = None
    if dsl.const_expr(reserve_a is not None):
        routed_reserve = (reserve_a, reserve_b)
    start, pending2 = run_routed_waves(
        ctx,
        schedule.packed,
        base,
        epoch,
        c.receive_capacity_rows,
        start,
        count_slots,
        peer_input,
        indices,
        peer_output,
        w1,
        w2,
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
        routed_reserve,
        schedule.activation_clamp,
    )

    if dsl.is_aiv():
        dsl.vec_sync_block_wait(dsl.PIPE.MTE3, 9, mode=0)
        join_aiv()
    if dsl.const_expr(schedule.packed):
        if dsl.is_aic():
            retire_routed_storage()
    if dsl.const_expr(s > 0):
        for expert in dsl.range(s):
            act = shared_act[expert, 0:t, 0:i].view((t, i))
            flag = shared_ready[expert, 0:stride].view((stride,))
            z = shared_z[expert, 0:t, 0:h].view((t, h))
            done = shared_done[expert, 0:stride].view((stride,))
            if dsl.const_expr(schedule.packed):
                weight, scale = local_expert_weights(sw2, expert, h, i)
                act_scale = shared_scales[expert, 0:t, 0 : i // 32].view((t, i // 32))
            else:
                weight, scale, act_scale = sw2, None, None
            start = run_shared_g2(
                shared,
                start,
                act,
                weight,
                expert,
                flag,
                z,
                done,
                progress,
                epoch,
                act_scale,
                scale,
            )
    finish_output(
        schedule,
        shared.gmm2_group_rows,
        worker,
        peers,
        window,
        rank,
        epoch,
        shared_z,
        shared_done,
        progress,
        y,
        pending2,
        saved,
    )
