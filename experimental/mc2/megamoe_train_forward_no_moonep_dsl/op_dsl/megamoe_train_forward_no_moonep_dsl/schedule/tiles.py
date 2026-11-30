"""Assign and order tiles across cores and wait for Dispatch readiness."""

import cannbotdsl as dsl
from cannbotdsl import dtypes

from ..common.geometry import SWIZZLE_GROUP_ROWS


@dsl.jit
def first_tile_for_core(block, start_block, cores):
    shifted = block
    if block < start_block:
        shifted += cores
    return shifted - start_block


@dsl.jit
def swizzle_tile(index, rows, columns, group_rows=SWIZZLE_GROUP_ROWS):
    m_tiles = (rows + 255) // 256
    n_tiles = (columns + 255) // 256
    span = group_rows * n_tiles
    group = index // span
    inside = index % span
    valid = m_tiles - group * group_rows
    if valid > group_rows:
        valid = group_rows
    if valid == 0:
        valid = 1
    m = (group * group_rows + inside % valid) * 256
    n_index = inside // valid
    if group % 2 != 0:
        n_index = n_tiles - n_index - 1
    active = rows - m
    if active > 256:
        active = 256
    return m, n_index * 256, active


@dsl.jit
def advance_position(position, expert_rows, target_groups, used_groups):
    expert, local, logical, padded = position
    count = expert_rows - local
    capacity = (target_groups - used_groups) * 256
    if count > capacity:
        count = capacity
    consumed_groups = (count + 255) // 256
    used_groups += consumed_groups
    local += count
    logical += count
    padded += consumed_groups * 256
    if local >= expert_rows:
        expert += 1
        local = dtypes.int64(0)
    return (expert, local, logical, padded), used_groups, count


@dsl.jit
def plan_dispatch_slice(counts, worker, experts, target_groups, used_groups, position):
    expert, local, logical, padded = position
    searching = True
    expert_rows = dtypes.int64(0)
    while expert < experts and used_groups < target_groups and searching:
        expert_rows = dtypes.int64(dsl.scalar.load_bypass(counts.ptr((worker, expert))))
        if expert_rows == 0 or local >= expert_rows:
            expert += 1
            local = dtypes.int64(0)
        else:
            searching = False
    begin = (expert, local, logical, padded)
    end = begin
    if expert < experts and used_groups < target_groups:
        end, used_groups, count = advance_position(
            begin, expert_rows, target_groups, used_groups
        )
    return begin, end, used_groups


@dsl.jit
def wait_count_workspace(ready, worker):
    observed = dsl.scalar.load_bypass(ready.ptr((worker * 16,)))
    while observed == 0:
        start = dsl.get_system_cycle()
        while dsl.get_system_cycle() - start < 200:
            pass
        observed = dsl.scalar.load_bypass(ready.ptr((worker * 16,)))


@dsl.jit
def wait_dispatch_rows(ready, index, expected):
    observed = dsl.scalar.load_bypass(ready.ptr((index,)))
    while observed != expected:
        start = dsl.get_system_cycle()
        while dsl.get_system_cycle() - start < 200:
            pass
        observed = dsl.scalar.load_bypass(ready.ptr((index,)))


@dsl.jit
def rotated_g2_tile(index, rows, m_tiles, cores):
    # For one N column the shift is constant. Rotation is a permutation
    # of its actual M tiles, even when m_tiles does not divide cores.
    n_tile = index // m_tiles
    shift = n_tile * m_tiles // cores
    m = (index % m_tiles + shift) % m_tiles * 256
    active = rows - m
    if active > 256:
        active = 256
    return m, n_tile * 256, active
