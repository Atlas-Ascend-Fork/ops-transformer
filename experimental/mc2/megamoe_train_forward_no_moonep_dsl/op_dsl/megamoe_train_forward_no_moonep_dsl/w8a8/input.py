"""Prepare quantized W8A8 input rows and coordinate grouped producers."""

import cannbotdsl as dsl
from cannbotdsl import dtypes as d
from cannbotdsl.ops.sync import vec_sync_notify, vec_sync_wait

from ..common.device import join_aiv, subgroup_barrier
from ..routing.input import mark_cache_owners, publish_input_ready, reset_input_state
from ..schedule.input_groups import finish_input_group, group_partition
from .quantization import make_input_quant_slots, quantize_input


@dsl.jit
def prepare_input_rows(layout, x, alpha, ids, records, rank, begin, end, slots=None):
    quantize_input(layout, x, alpha, records, begin, end, slots)
    vec_sync_notify(dsl.PIPE.MTE3, dsl.PIPE.V, 6)
    vec_sync_wait(dsl.PIPE.MTE3, dsl.PIPE.V, 6)
    mark_cache_owners(layout, ids, records, rank, begin, end)


@dsl.jit
def prepare_local_input(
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
    input_ready,
    epoch,
    group_ready,
    dual_aiv_input,
    groups,
    teams,
):
    c = layout.config
    t = c.tokens
    if dsl.is_aiv():
        if dsl.const_expr(group_ready):
            subblock = dsl.get_subblock_id()
            if subblock == 0:
                reset_input_state(layout, base, worker, table, peers)
            dsl.scalar.vec_store_bypass(
                sync.ptr((((2 + subblock) * c.cores + worker) * 16,)), d.int32(0)
            )
            if worker < teams:
                dsl.scalar.vec_store_bypass(
                    sync.ptr(((subblock * c.cores + worker) * 16,)), d.int32(0)
                )
            # Counters are cleared by different workers from the ACTQ
            # writers. This also invalidates all prior group frontiers.
            vec_sync_notify(dsl.PIPE.V, dsl.PIPE.S, 6)
            vec_sync_wait(dsl.PIPE.V, dsl.PIPE.S, 6)
            dsl.dci()
            join_aiv()
            team = worker % teams
            first, limit = team, d.int64(teams)
            if subblock == 1:
                first += teams
                limit = d.int64(groups)
            input_slots = make_input_quant_slots(layout)
            for group in dsl.range(first, limit, teams):
                begin, end = group_partition(group, worker, c.cores, t, teams)
                prepare_input_rows(
                    layout, x, alpha, ids, records, rank, begin, end, input_slots
                )
                finish_input_group(sync, c.cores, subblock, worker, group, teams)
        elif dsl.const_expr(dual_aiv_input):
            if dsl.get_subblock_id() == 0:
                reset_input_state(layout, base, worker, table, peers)
            begin, end = worker * t // c.cores, (worker + 1) * t // c.cores
            split = begin + (end - begin) // 2
            if dsl.get_subblock_id() == 0:
                end = split
            else:
                begin = split
            prepare_input_rows(layout, x, alpha, ids, records, rank, begin, end)
            # Retire the SIMT stores before the scalar reaches the rank-local join.
            vec_sync_notify(dsl.PIPE.V, dsl.PIPE.S, 6)
            vec_sync_wait(dsl.PIPE.V, dsl.PIPE.S, 6)
            dsl.dci()
            join_aiv()
        if dsl.get_subblock_id() == 0:
            if dsl.const_expr(not group_ready and not dual_aiv_input):
                reset_input_state(layout, base, worker, table, peers)
                begin, end = worker * t // c.cores, (worker + 1) * t // c.cores
                prepare_input_rows(layout, x, alpha, ids, records, rank, begin, end)
                subgroup_barrier(sync, c.cores, 4, epoch)
            publish_input_ready(input_ready, worker, epoch)
