"""Reduce routed and shared BF16 outputs in source token order.

Derived from the CANN Open Software licensed MegaMoE implementation.
"""

import cannbotdsl as dsl
from cannbotdsl import dtypes, reg

from ..common.geometry import CACHELINE_WORDS, TILE_M
from .layout import UnpermuteLayout


# Unpermute

# Adapted from Huawei Technologies' mega_moe_unpermute.h, 2026.
# Licensed under CANN Open Software License Agreement Version 2.0; see LICENSE.


@dsl.jit
def accumulate_bf16_slot(accum_ub, input_ub, elements, init_accum):
    with dsl.vf(mode="simd"):
        mask = reg.full_mask(32)
        input_mask, _ = reg.update_mask(128, elem_bits=16)
        for vector in dsl.range(elements // 64):
            offset = vector * 64
            packed = reg.vload_unpack(input_ub, offset, unpack_mode="b16_to_b32")
            value = reg.vcast(
                packed, dtypes.float32, mask=input_mask, reg_layout=dsl.RegLayout.ZERO
            )
            if dsl.const_expr(not init_accum):
                previous = reg.vload(accum_ub, offset)
                value = reg.vadd(previous, value, mask=mask)
            reg.vstore(accum_ub, offset, value, mask)


@dsl.jit
def finish_unpermute_row(accum, output, hidden, saturate=True):
    with dsl.vf(mode="simd"):
        mask = reg.full_mask(32)
        # Native final Cast(..., CAST_RINT) uses SatMode::SAT; the
        # SwiGLU intermediate cast has a separate non-saturating contract.
        for vector in dsl.range(hidden // 64):
            value = reg.vload(accum, vector * 64)
            rounded = reg.vcast(
                value,
                dtypes.bfloat16,
                mask=mask,
                rounding="rn",
                saturate=saturate,
                reg_layout=dsl.RegLayout.ZERO,
            )
            reg.vstore_pack(output, vector * 64, rounded, mask, pack_mode="b32_to_b16")


@dsl.jit
def wait_shared_output(shared_ready, token, hidden):
    offset = (token // 256) * CACHELINE_WORDS
    expected = (hidden + 255) // 256
    observed = dsl.scalar.load_bypass(shared_ready.ptr((offset,)))
    while observed != expected:
        start = dsl.get_system_cycle()
        while dsl.get_system_cycle() - start < 200:
            pass
        observed = dsl.scalar.load_bypass(shared_ready.ptr((offset,)))


class UnpermuteResources:
    def __init__(self, hidden, core_tokens, topk=6):
        self.layout = UnpermuteLayout(hidden, core_tokens, topk=topk)
        ub = dsl.UB.view((256 * 1024,), dtype=dtypes.uint8)
        self.output = dsl.make_buffer(ub[: hidden * 2,].view(dtype=dtypes.bfloat16))
        self.inputs = tuple(
            ub[(i + 1) * hidden * 2 : (i + 2) * hidden * 2,].view(dtype=dtypes.bfloat16)
            for i in range(self.layout.input_count)
        )
        self.accum = dsl.make_buffer(
            ub[self.layout.accum_offset : self.layout.accum_end,].view(
                dtype=dtypes.float32
            )
        )


@dsl.jit
def unpermute_partition(
    pool,
    combined,
    shared,
    shared_ready,
    output,
    start,
    length,
    topk,
    shared_experts,
    logical_hidden,
    saturate=True,
    team_rows=0,
    group_gap=0,
):
    hidden = pool.layout.hidden
    shared_group = dtypes.int64(-1)
    for batch in dsl.range(0, length, pool.layout.batch_tokens):
        active = length - batch
        if active > pool.layout.batch_tokens:
            active = pool.layout.batch_tokens
        inputs = dsl.make_ring_buffer(pool.inputs)
        for local in dsl.range(active):
            token = start + batch + local
            if dsl.const_expr(team_rows > 0):
                token += ((batch + local) // team_rows) * group_gap
            for expert in dsl.range(topk):
                slot = inputs.next_write()
                row = token * topk + expert
                dsl.mem_copy(slot.view((1, hidden)), combined[row : row + 1, 0:hidden])
                if expert == 0:
                    accumulate_bf16_slot(pool.accum, slot, hidden, True)
                else:
                    accumulate_bf16_slot(pool.accum, slot, hidden, False)
            group = token // 256
            if group != shared_group:
                for shared_index in dsl.range_constexpr(shared_experts):
                    wait_shared_output(
                        shared_ready[shared_index, 0 : shared_ready.shape[1]].view(
                            (shared_ready.shape[1],)
                        ),
                        token,
                        hidden,
                    )
                shared_group = group
            for shared_index in dsl.range_constexpr(shared_experts):
                slot = inputs.next_write()
                dsl.mem_copy(
                    slot.view((1, hidden)),
                    shared[shared_index, token : token + 1, 0:hidden].view((1, hidden)),
                )
                accumulate_bf16_slot(pool.accum, slot, hidden, False)
            finish_unpermute_row(pool.accum, pool.output, hidden, saturate)
            dsl.mem_copy(
                output[token : token + 1, 0:logical_hidden],
                pool.output[:logical_hidden,].view((1, logical_hidden)),
            )


@dsl.jit
def unpermute_training(
    c,
    combined,
    shared,
    shared_ready,
    output,
    logical_hidden,
    saturate=True,
    use_shared_teams=False,
):
    chunk = (c.tokens + c.cores * 2 - 1) // (c.cores * 2)
    active_jobs = (c.tokens + chunk - 1) // chunk
    tail = c.tokens - (active_jobs - 1) * chunk
    full_jobs = active_jobs if tail == chunk else active_jobs - 1
    full = UnpermuteResources(c.hidden, chunk, topk=c.topk)
    physical = dsl.get_block_idx() * 2 + dsl.get_subblock_id()
    if dsl.const_expr(use_shared_teams):
        team_width = 2 if c.cores % 2 else 4
        teams = 2 * c.cores // team_width
        team_rows = TILE_M // team_width
        team = physical // team_width
        lane_row = (physical % team_width) * team_rows
        full_groups = c.tokens // TILE_M
        tail_rows = c.tokens % TILE_M
        extra_groups = full_groups % teams
        length = dtypes.int64((full_groups // teams) * team_rows)
        if dsl.const_expr(extra_groups > 0):
            if team < extra_groups:
                length += team_rows
        if dsl.const_expr(tail_rows > 0):
            if team == extra_groups and lane_row < tail_rows:
                remaining = tail_rows - lane_row
                if remaining > team_rows:
                    remaining = team_rows
                length += remaining
        if length > 0:
            # Distribute adjacent GMM2 completions across teams.
            unpermute_partition(
                full,
                combined,
                shared,
                shared_ready,
                output,
                team * TILE_M + lane_row,
                length,
                c.topk,
                c.shared_experts,
                logical_hidden,
                saturate,
                team_rows,
                teams * TILE_M - team_rows,
            )
        return
    short = full
    if dsl.const_expr(tail != chunk):
        short = UnpermuteResources(c.hidden, tail, topk=c.topk)
    if physical < full_jobs:
        unpermute_partition(
            full,
            combined,
            shared,
            shared_ready,
            output,
            physical * chunk,
            chunk,
            c.topk,
            c.shared_experts,
            logical_hidden,
            saturate,
        )
    else:
        if physical < active_jobs:
            unpermute_partition(
                short,
                combined,
                shared,
                shared_ready,
                output,
                physical * chunk,
                tail,
                c.topk,
                c.shared_experts,
                logical_hidden,
                saturate,
            )
