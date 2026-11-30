"""Build, publish and reload expert count and prefix tables.

Derived from the CANN Open Software licensed MegaMoE implementation.
"""

import cannbotdsl as dsl
from cannbotdsl import dtypes, reg
from cannbotdsl.ops.sync import vec_sync_notify, vec_sync_wait

from ..common.geometry import CACHELINE_WORDS


# Expert count

# Adapted from Huawei Technologies' mega_moe_expert_count.h and
# mega_moe_utils.h, 2026. CANN Open Software License Agreement Version 2.0;
# see LICENSE.


@dsl.jit
def check_count_round_tags(counts, pending, elements, expected_epoch):
    with dsl.vf(mode="simd"):
        full = reg.full_mask(32)
        first, _ = reg.update_mask(1, elem_bits=32)
        failures = reg.vdups(0, dtypes.uint32)
        one = reg.vdups(1, dtypes.uint32)
        for offset in dsl.range(0, elements, 64):
            active, _ = reg.update_mask(elements - offset, elem_bits=32)
            values = reg.vreinterpret(reg.vload(counts, offset), dtypes.uint32)
            epoch = reg.vshr(values, 24, mask=active)
            mismatch = reg.vnes(epoch, expected_epoch, mask=active)
            failures = reg.vselect(one, failures, cond_mask=mismatch)
        result = reg.vreduce_max(failures, mask=full)
        reg.vstore(pending, 0, reg.vreinterpret(result, dtypes.int32), first)


@dsl.jit
def compute_expert_count_tables(counts, expert_counts, experts, world_size, max_output):
    """Keep unclipped inclusive prefixes; clamp only the per-expert counts."""
    elements = experts * world_size
    with dsl.vf(mode="simd"):
        full = reg.full_mask(32)
        first, _ = reg.update_mask(1, elem_bits=32)
        lanes = reg.varange(0, dtypes.int32)
        carry = reg.vdups(0, dtypes.int32)
        payload_mask = reg.vdups(0x00FFFFFF, dtypes.int32)
        for offset in dsl.range_constexpr(0, elements, 64):
            valid = min(64, elements - offset)
            active, _ = reg.update_mask(valid, elem_bits=32)
            prefix = reg.vbitwise_and(
                reg.vload(counts, offset), payload_mask, mask=active
            )
            for power in dsl.range_constexpr(6):
                shift = 2**power
                if dsl.const_expr(shift < valid):
                    indices = reg.vmaxs(
                        reg.vadds(lanes, -shift, mask=full), 0, mask=full
                    )
                    shifted = reg.vgather_reg(
                        prefix, reg.vreinterpret(indices, dtypes.uint32)
                    )
                    shifted_mask = reg.vges(lanes, shift, mask=active)
                    # Public raw vadd has no MERGING option. Select preserves
                    # inactive lanes, matching the native masked merging Add.
                    added = reg.vadd(prefix, shifted, mask=full)
                    prefix = reg.vselect(added, prefix, cond_mask=shifted_mask)
            prefix = reg.vadd(prefix, carry, mask=active)
            reg.vstore(counts, offset, prefix, active)
            last = reg.vdups(valid - 1, dtypes.uint32)
            carry = reg.vgather_reg(prefix, last)
        reg.vmem_bar("vst_vld")
        previous_end = reg.vdups(0, dtypes.int32)
        limit = reg.vdups(max_output, dtypes.int32)
        for offset in dsl.range_constexpr(0, experts, 64):
            valid = min(64, experts - offset)
            active, _ = reg.update_mask(valid, elem_bits=32)
            indices = reg.vadds(lanes, offset, mask=full)
            indices = reg.vmuls(indices, world_size, mask=full)
            indices = reg.vadds(indices, world_size - 1, mask=full)
            end = reg.vgather(
                counts, reg.vreinterpret(indices, dtypes.uint32), mask=active
            )
            previous_indices = reg.vmaxs(reg.vadds(lanes, -1, mask=full), 0, mask=full)
            previous = reg.vgather_reg(
                end, reg.vreinterpret(previous_indices, dtypes.uint32)
            )
            previous = reg.vselect(previous_end, previous, cond_mask=first)
            end_overflow = reg.vges(end, max_output, mask=active)
            previous_overflow = reg.vges(previous, max_output, mask=active)
            bounded_end = reg.vselect(limit, end, cond_mask=end_overflow)
            bounded_previous = reg.vselect(limit, previous, cond_mask=previous_overflow)
            count = reg.vsub(bounded_end, bounded_previous, mask=active)
            reg.vstore(expert_counts, offset, count, active)
            previous_end = reg.vgather_reg(end, reg.vdups(valid - 1, dtypes.uint32))


@dsl.jit
def load_count_snapshot(count_gm, counts, pending, elements, expected_epoch):
    # Compact copy: read only the first word of each 512-byte GM slot.
    dsl.mem_copy(counts.view((elements, 1)), count_gm[0:elements, 0:1])
    vec_sync_notify(dsl.PIPE.MTE2, dsl.PIPE.V, 2)
    vec_sync_wait(dsl.PIPE.MTE2, dsl.PIPE.V, 2)
    check_count_round_tags(counts, pending, elements, expected_epoch)
    vec_sync_notify(dsl.PIPE.V, dsl.PIPE.S, 2)
    vec_sync_wait(dsl.PIPE.V, dsl.PIPE.S, 2)


@dsl.jit
def wait_for_count_table(count_gm, counts, pending, elements, expected_epoch):
    vec_sync_notify(dsl.PIPE.V, dsl.PIPE.MTE2, 2)
    vec_sync_wait(dsl.PIPE.V, dsl.PIPE.MTE2, 2)
    polling = True
    while polling:
        load_count_snapshot(count_gm, counts, pending, elements, expected_epoch)
        polling = pending[0] != 0
        if polling:
            start = dsl.get_system_cycle()
            while dsl.get_system_cycle() - start < 500:
                pass


@dsl.jit
def export_count_workspace(pool, prefix_backup, expert_counts, counts_ready, worker):
    vec_sync_notify(dsl.PIPE.V, dsl.PIPE.MTE3, 2)
    vec_sync_wait(dsl.PIPE.V, dsl.PIPE.MTE3, 2)
    experts = pool.layout.experts
    dsl.mem_copy(
        expert_counts[worker, 0:experts],
        pool.expert_counts[:experts,].view((1, experts)),
    )
    dsl.mem_copy(
        prefix_backup[worker, 0 : experts * pool.layout.ranks],
        pool.prefix.view((1, experts * pool.layout.ranks)),
    )
    vec_sync_notify(dsl.PIPE.MTE3, dsl.PIPE.S, 2)
    vec_sync_wait(dsl.PIPE.MTE3, dsl.PIPE.S, 2)
    dsl.scalar.vec_store_bypass(counts_ready.ptr((worker * CACHELINE_WORDS,)), 1)


@dsl.jit
def reload_dispatch_prefix(pool, prefix_backup, worker, first_expert, last_expert):
    if first_expert < pool.layout.experts and first_expert <= last_expert:
        last = last_expert
        if last >= pool.layout.experts:
            last = pool.layout.experts - 1
        required_begin = dtypes.int32(0)
        if first_expert > 0:
            required_begin = first_expert * pool.layout.ranks - 1
        aligned_begin = required_begin // 8 * 8
        required_end = (last + 1) * pool.layout.ranks
        count = required_end - aligned_begin
        # Offset the pointer before creating the runtime view; unlike a
        # dynamic strided_slice this retains a concrete UB allocation.
        destination = pool.prefix[aligned_begin:,].reinterpret(
            dtypes.int32, dsl.make_layout((1, count), stride=(count, 1))
        )
        dsl.mem_copy(destination, prefix_backup[worker, aligned_begin:required_end])
        vec_sync_notify(dsl.PIPE.MTE2, dsl.PIPE.S, 2)
        vec_sync_wait(dsl.PIPE.MTE2, dsl.PIPE.S, 2)
