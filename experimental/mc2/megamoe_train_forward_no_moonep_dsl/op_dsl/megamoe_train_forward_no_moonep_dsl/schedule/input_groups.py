"""Shared GMM1 input progress. Each swizzle lane has independent producer teams."""

import cannbotdsl as dsl
from cannbotdsl import dtypes as d
from cannbotdsl.ops.sync import vec_sync_notify, vec_sync_wait

from ..common.geometry import SWIZZLE_GROUP_ROWS, TILE_M


@dsl.jit
def group_partition(group, worker, cores, tokens, teams=SWIZZLE_GROUP_ROWS):
    team = worker % teams
    member = worker // teams
    members = (cores - team + teams - 1) // teams
    base = group * TILE_M
    count = tokens - base
    if count > TILE_M:
        count = TILE_M
    return base + member * count // members, base + (member + 1) * count // members


@dsl.jit
def wait_progress(flags, line, needed):
    observed = dsl.scalar.load_bypass(flags.ptr((line * 16,)))
    while observed < needed:
        start = dsl.get_system_cycle()
        while dsl.get_system_cycle() - start < 100:
            pass
        observed = dsl.scalar.load_bypass(flags.ptr((line * 16,)))
    return observed


@dsl.jit
def finish_input_group(flags, cores, subblock, worker, group, teams=SWIZZLE_GROUP_ROWS):
    # Banks 0/1 hold the two sets of team frontiers. Banks 2/3 hold
    # monotonic per-member progress. Slower leaders never miss an arrival.
    vec_sync_notify(dsl.PIPE.V, dsl.PIPE.S, 6)
    vec_sync_wait(dsl.PIPE.V, dsl.PIPE.S, 6)
    dsl.dci()
    arrivals = (2 + subblock) * cores
    line = arrivals + worker
    if worker < teams:
        for peer in dsl.range(worker + teams, cores, teams):
            wait_progress(flags, arrivals + peer, group + 1)
        line = subblock * cores + worker
    dsl.scalar.vec_store_bypass(flags.ptr((line * 16,)), d.int32(group + 1))
    dsl.dci()


@dsl.jit
def wait_input_for_routes(flags, cores, groups, teams=SWIZZLE_GROUP_ROWS):
    for team in dsl.range_constexpr(teams):
        wait_progress(flags, team, team + 1)
        last = groups - 1 - (groups - 1 - team) % teams
        if dsl.const_expr(last >= teams):
            wait_progress(flags, cores + team, last + 1)
