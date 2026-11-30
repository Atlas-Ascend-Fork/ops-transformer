"""Prepare count and index records and publish route shards to peer windows.

Derived from the CANN Open Software licensed MegaMoE implementation.
"""

import cannbotdsl as dsl
from cannbotdsl import dtypes, dtypes as d, reg
from cannbotdsl.ops import simt
from cannbotdsl.ops.sync import vec_sync_notify, vec_sync_wait
from cannbotdsl.tensor import make_pointer

from ..common.device import tensor_at, wait_epoch
from ..common.sync import aiv0_event
from ..schedule.input_groups import wait_input_for_routes


# Count reset

# Adapted from Huawei Technologies' ExportAndResetExpertCounts and
# ResetWorkspaceRegionWithStride, 2026. CANN Open Software License
# Agreement Version 2.0; see LICENSE.


@dsl.jit
def fill_reset_zeros(storage, elements):
    with dsl.vf(mode="simd"):
        zero = reg.vdups(0, dtypes.int32)
        for offset in dsl.range(0, elements, 64):
            active, _ = reg.update_mask(elements - offset, elem_bits=32)
            reg.vstore(storage, offset, zero, active)


# Send mask

# Adapted from Huawei Technologies' mega_moe_send_mask.h, 2026.
# CANN Open Software License Agreement Version 2.0; see LICENSE.


class SendMaskResources:
    def __init__(self, layout):
        self.layout = layout
        self.index_dtype = (
            dtypes.int16 if layout.dispatch.index_bytes == 2 else dtypes.int32
        )
        ub = dsl.UB.view((262144,), dtype=dtypes.uint8)
        self.ids_producer = dsl.make_buffer(
            ub[: layout.index_offset,].view(dtype=dtypes.int32)
        )
        self.ids = dsl.make_buffer(ub[: layout.index_offset,].view(dtype=dtypes.int32))
        self.indices = dsl.make_buffer(
            ub[layout.index_offset : layout.reset_offset,].view(dtype=self.index_dtype)
        )
        selected_bytes = layout.route_slot_bytes - layout.batch_items // 8
        self.selected = tuple(
            dsl.make_buffer(ub[p : p + selected_bytes,].view(dtype=self.index_dtype))
            for p in layout.selected_offsets
        )
        self.selected_consumer = tuple(
            dsl.make_buffer(ub[p : p + selected_bytes,].view(dtype=self.index_dtype))
            for p in layout.selected_offsets
        )
        self.counts = dsl.make_buffer(
            ub[layout.count_offset : layout.total_bytes,].view(dtype=dtypes.int32)
        )
        self.counts_consumer = dsl.make_buffer(
            ub[layout.count_offset : layout.total_bytes,].view(dtype=dtypes.int32)
        )
        self.scratch = dsl.make_buffer(
            ub[: layout.count_offset,].view(dtype=dtypes.int32)
        )
        self.scratch_consumer = dsl.make_buffer(
            ub[: layout.count_offset,].view(dtype=dtypes.int32)
        )


@dsl.jit
def generate_route_indices(indices, start, valid, width):
    with dsl.vf(mode="simd"):
        lanes = reg.varange(0, dtypes.int16 if width == 2 else dtypes.int32)
        for offset in dsl.range(0, valid, 256 // width):
            mask, _ = reg.update_mask(valid - offset, elem_bits=width * 8)
            values = reg.vadds(lanes, start + offset, mask=mask)
            reg.vstore(indices, offset, values, mask)


@dsl.jit
def select_expert_indices(ids, indices, selected, expert, valid, width):
    with dsl.vf(mode="simd"):
        cursor = reg.vstore_unalign_begin(selected)
        for offset in dsl.range(0, valid, 256 // width):
            active, remaining = reg.update_mask(valid - offset, elem_bits=32)
            mask = reg.veqs(reg.vload(ids, offset), expert, mask=active)
            if dsl.const_expr(width == 2):
                upper_active, _ = reg.update_mask(remaining, elem_bits=32)
                upper = reg.veqs(reg.vload(ids, offset + 64), expert, mask=upper_active)
                # Both underlying predicates hold b32 comparisons. Native
                # deintlv_b16 packs their low pairs into one b16 predicate.
                mask, _ = reg.vdeinterleave(
                    reg.Mask(mask, elem_bits=16), reg.Mask(upper, elem_bits=16)
                )
            packed = reg.vsqueeze_and_storeunalign_init(
                reg.vload(indices, offset), mask=mask
            )
            reg.vsqueeze_and_storeunalign(selected, 0, packed, cursor)
        reg.vsqueeze_and_storeunalign_finalize(selected, 0, cursor)


@dsl.jit
def encode_counts(source, destination, offset, count, tag):
    with dsl.vf(mode="simd"):
        lanes = reg.varange(0, dtypes.uint32)
        tag_reg = reg.vdups(tag, dtypes.uint32)
        for at in dsl.range(0, count, 64):
            active, _ = reg.update_mask(count - at, elem_bits=32)
            indices = reg.vadds(lanes, offset + at, mask=active)
            values = reg.vreinterpret(
                reg.vgather(source, indices, mask=active), dtypes.uint32
            )
            values = reg.vbitwise_or(values, tag_reg, mask=active)
            reg.vstore(destination, at, reg.vreinterpret(values, dtypes.int32), active)


@dsl.jit
def prepare_peer_tables(layout, table, peers):
    offsets = tuple(
        layout.regions["comm." + name].offset
        for name in ("records", "indices", "count_slots", "combined")
    )
    for peer in dsl.range(layout.config.ranks):
        address = dsl.scalar.load_bypass(peers.ptr((peer,)))
        for index in dsl.range_constexpr(4):
            dsl.scalar.vec_store_bypass(
                table.ptr((index * layout.config.ranks + peer,)),
                address + offsets[index],
            )


@dsl.jit
def publish_input_ready(ready, worker, epoch):
    dsl.scalar.vec_store_bypass(ready.ptr((worker * 16,)), dtypes.int32(epoch))
    dsl.dci()
    aiv0_event(dsl.PIPE.MTE3, 15, False, True)


@dsl.jit
def select_and_send(pool, slot, owned_index, expert, valid, source_rank, peer_indices):
    for candidate in dsl.range_constexpr(pool.layout.buffer_count):
        if slot == candidate:
            vec_sync_wait(dsl.PIPE.MTE3, dsl.PIPE.V, candidate)
            if valid > 0:
                select_expert_indices(
                    pool.ids,
                    pool.indices,
                    pool.selected[candidate],
                    expert,
                    valid,
                    pool.layout.dispatch.index_bytes,
                )
            vec_sync_notify(dsl.PIPE.V, dsl.PIPE.S, 2)
            vec_sync_wait(dsl.PIPE.V, dsl.PIPE.S, 2)
            hits = dtypes.int64(0)
            if valid > 0:
                hits = dtypes.int64(
                    dsl.get_squeeze_status() // pool.layout.dispatch.index_bytes
                )
            previous = dtypes.int64(pool.counts[owned_index])
            available = pool.layout.tokens - previous
            if available < 0:
                available = dtypes.int64(0)
            copied = hits
            if copied > available:
                copied = available
            pool.counts[owned_index] = dtypes.int32(previous + copied)
            vec_sync_notify(dsl.PIPE.S, dsl.PIPE.MTE3, 3)
            vec_sync_wait(dsl.PIPE.S, dsl.PIPE.MTE3, 3)
            if copied > 0:
                rank = expert // pool.layout.experts
                local = expert % pool.layout.experts
                base = dsl.scalar.load_bypass(peer_indices.ptr((rank,)))
                pitch = (
                    pool.layout.dispatch.route_slot_bytes
                    // pool.layout.dispatch.index_bytes
                )
                destination = dsl.make_tensor(
                    make_pointer(pool.index_dtype, base, dsl.MemLoc.GM),
                    dsl.make_layout((pool.layout.experts * pool.layout.ranks, pitch)),
                )
                dsl.mem_copy(
                    destination[
                        local * pool.layout.ranks + source_rank,
                        previous : previous + copied,
                    ],
                    pool.selected_consumer[candidate].reinterpret(
                        pool.index_dtype, dsl.make_layout((1, copied))
                    ),
                )
            vec_sync_notify(dsl.PIPE.MTE3, dsl.PIPE.V, candidate)


@dsl.jit
def send_route_indices(
    pool, expert_begin, owned_experts, source_rank, ids, peer_indices
):
    """Caller invokes only for nonempty ownership; full native batch grid."""
    fill_reset_zeros(pool.counts, owned_experts)
    vec_sync_notify(dsl.PIPE.V, dsl.PIPE.S, 2)
    vec_sync_wait(dsl.PIPE.V, dsl.PIPE.S, 2)
    for slot in dsl.range_constexpr(pool.layout.buffer_count):
        vec_sync_notify(dsl.PIPE.MTE3, dsl.PIPE.V, slot)
    for batch in dsl.range(pool.layout.batch_count):
        start = batch * pool.layout.batch_items
        valid = pool.layout.tokens * pool.layout.topk - start
        if valid > pool.layout.batch_items:
            valid = pool.layout.batch_items
        if valid > 0:
            vec_sync_notify(dsl.PIPE.V, dsl.PIPE.MTE2, 1)
            vec_sync_wait(dsl.PIPE.V, dsl.PIPE.MTE2, 1)
            dsl.mem_copy(pool.ids_producer[:valid,], ids[start : start + valid,])
            vec_sync_notify(dsl.PIPE.MTE2, dsl.PIPE.V, 1)
            vec_sync_wait(dsl.PIPE.MTE2, dsl.PIPE.V, 1)
            generate_route_indices(
                pool.indices, start, valid, pool.layout.dispatch.index_bytes
            )
        for owned in dsl.range(owned_experts):
            slot = (batch * owned_experts + owned) % pool.layout.buffer_count
            select_and_send(
                pool,
                slot,
                owned,
                expert_begin + owned,
                valid,
                source_rank,
                peer_indices,
            )
    for slot in dsl.range_constexpr(pool.layout.buffer_count):
        vec_sync_wait(dsl.PIPE.MTE3, dsl.PIPE.V, slot)


@dsl.jit
def publish_count_segment(
    pool,
    target,
    consumer,
    offset,
    count,
    tag,
    rank,
    local_begin,
    source_rank,
    peer_counts,
):
    encode_counts(pool.counts, target, offset, count, tag)
    vec_sync_notify(dsl.PIPE.V, dsl.PIPE.MTE3, 3)
    vec_sync_wait(dsl.PIPE.V, dsl.PIPE.MTE3, 3)
    address = dsl.scalar.load_bypass(peer_counts.ptr((rank,)))
    destination = dsl.make_tensor(
        make_pointer(dtypes.int32, address, dsl.MemLoc.GM),
        dsl.make_layout((pool.layout.experts, pool.layout.ranks * 128)),
    )
    dsl.mem_copy(
        destination[
            local_begin : local_begin + count, source_rank * 128 : source_rank * 128 + 1
        ],
        consumer.reinterpret(dtypes.int32, dsl.make_layout((count, 1), stride=(1, 1))),
    )


@dsl.jit
def send_route_counts_multiple(
    pool, expert_begin, owned_experts, source_rank, sequence, peer_counts
):
    """Input-ready waits precede this call; caller fences final MTE3 before UB reuse."""
    end = expert_begin + owned_experts
    first_rank = expert_begin // pool.layout.experts
    last_rank = (end - 1) // pool.layout.experts
    tag = dtypes.uint32((sequence % 128 + 128) * 16777216)
    scratch_offset = dtypes.int64(0)
    for rank in dsl.range(first_rank, last_rank + 1):
        begin = rank * pool.layout.experts
        limit = begin + pool.layout.experts
        if begin < expert_begin:
            begin = expert_begin
        if limit > end:
            limit = end
        offset, count = begin - expert_begin, limit - begin
        if offset % 8 == 0:
            target = pool.counts[offset:,]
            consumer = pool.counts_consumer[offset:,]
            publish_count_segment(
                pool,
                target,
                consumer,
                offset,
                count,
                tag,
                rank,
                begin - rank * pool.layout.experts,
                source_rank,
                peer_counts,
            )
        else:
            aligned = (count + 7) // 8 * 8
            if scratch_offset + aligned > pool.layout.count_offset // 4:
                vec_sync_notify(dsl.PIPE.MTE3, dsl.PIPE.V, 3)
                vec_sync_wait(dsl.PIPE.MTE3, dsl.PIPE.V, 3)
                scratch_offset = dtypes.int64(0)
            target = pool.scratch[scratch_offset:,]
            consumer = pool.scratch_consumer[scratch_offset:,]
            publish_count_segment(
                pool,
                target,
                consumer,
                offset,
                count,
                tag,
                rank,
                begin - rank * pool.layout.experts,
                source_rank,
                peer_counts,
            )
            scratch_offset += aligned


@dsl.jit
def send_route_counts(
    pool, expert_begin, owned_experts, source_rank, sequence, peer_counts
):
    """Specialize the native single-owned-expert case before MIX splitting.

    That case has one destination rank, source offset zero and count one;
    expressing those constants avoids a redundant dynamic alignment branch
    whose target event path DSL 0.8 cannot verify after MIX splitting.
    """
    if dsl.const_expr(owned_experts == 1):
        tag = dtypes.uint32((sequence % 128 + 128) * 16777216)
        publish_count_segment(
            pool,
            pool.counts,
            pool.counts_consumer,
            0,
            1,
            tag,
            expert_begin // pool.layout.experts,
            expert_begin % pool.layout.experts,
            source_rank,
            peer_counts,
        )
    else:
        send_route_counts_multiple(
            pool, expert_begin, owned_experts, source_rank, sequence, peer_counts
        )


@dsl.jit
def publish_routes(pool, ids, first, count, rank, epoch, peer_indices, peer_counts):
    send_route_indices(pool, first, count, rank, ids, peer_indices)
    send_route_counts(pool, first, count, rank, epoch, peer_counts)
    vec_sync_notify(dsl.PIPE.MTE3, dsl.PIPE.MTE2, 3)
    vec_sync_wait(dsl.PIPE.MTE3, dsl.PIPE.MTE2, 3)


@dsl.jit
def publish_route_shard(
    send, flat_ids, worker, count, offset, rank, epoch, peer_indices, peer_counts
):
    publish_routes(
        send,
        flat_ids,
        worker * count + offset,
        count,
        rank,
        epoch,
        peer_indices,
        peer_counts,
    )


@dsl.jit
def mark_cache_owners(layout, routes, records, rank, begin, end):
    c = layout.config
    with dsl.vf(mode="simt", thread=256):
        lane = simt.thread_idx()[0]
        for token in dsl.range(d.int32(begin) + lane, d.int32(end), 256):
            for k in dsl.range_constexpr(c.topk):
                expert = simt.l2cache_load(routes.ptr((d.int64(token), d.int64(k))))
                dest = expert // c.local_experts
                earlier, later = d.int32(0), d.int32(0)
                for j in dsl.range_constexpr(c.topk):
                    if dsl.const_expr(j != k):
                        other = simt.l2cache_load(
                            routes.ptr((d.int64(token), d.int64(j)))
                        )
                        if other // c.local_experts == dest:
                            if other < expert or (other == expert and j < k):
                                earlier = d.int32(1)
                            else:
                                later = d.int32(1)
                flag = d.uint8(0)
                if dest != rank and earlier == 0 and later != 0:
                    flag = d.uint8(1)
                offset = layout.record_weight_offset + 4 * c.topk + k
                simt.l2cache_store(records.ptr((d.int64(token), d.int64(offset))), flag)
        simt.threadfence()


@dsl.jit
def publish_peer_routes(
    layout,
    worker,
    ids,
    rank,
    epoch,
    input_ready,
    sync,
    peer_indices,
    peer_counts,
    group_ready,
    groups,
    teams,
    owned,
    extra,
):
    c = layout.config
    t, k = c.tokens, c.topk
    if dsl.is_aiv():
        if dsl.get_subblock_id() == 1:
            if dsl.const_expr(group_ready):
                wait_input_for_routes(sync, c.cores, groups, teams)
            else:
                wait_epoch(input_ready, worker * 16, epoch)
            flat_ids = ids.view((t * k,))
            if dsl.const_expr(extra > 0):
                if worker < extra:
                    send = SendMaskResources(layout.extra_send)
                    publish_route_shard(
                        send,
                        flat_ids,
                        worker,
                        owned + 1,
                        0,
                        rank,
                        epoch,
                        peer_indices,
                        peer_counts,
                    )
                elif dsl.const_expr(owned > 0):
                    send = SendMaskResources(layout.send)
                    publish_route_shard(
                        send,
                        flat_ids,
                        worker,
                        owned,
                        extra,
                        rank,
                        epoch,
                        peer_indices,
                        peer_counts,
                    )
            else:
                send = SendMaskResources(layout.send)
                publish_route_shard(
                    send,
                    flat_ids,
                    worker,
                    owned,
                    0,
                    rank,
                    epoch,
                    peer_indices,
                    peer_counts,
                )


@dsl.jit
def clear_training_flags(layout, base):
    c = layout.config
    worker = dsl.get_block_idx()
    worker_begin = d.int32(worker) * d.int32(256)
    # AIV0 workers clear disjoint words before route counts are published.
    names = (
        "activation_ready",
        "dispatch_ready",
        "counts_ready",
        "shared_activation_ready",
        "shared_output_ready",
        "native_gmm1_epoch",
        "native_gmm1_rows",
        "native_gmm2_rows",
        "native_c_issued",
        "native_c_alln",
    )
    for name_index in dsl.range_constexpr(10):
        name = names[name_index]
        region = layout.regions["workspace." + name]
        if dsl.const_expr(region.size > 0):
            target = tensor_at(base, region, d.int32, (region.size // 4,))
            with dsl.vf(mode="simt", thread=256):
                lane = simt.thread_idx()[0]
                for index in dsl.range(
                    worker_begin + lane, region.size // 4, c.cores * 256
                ):
                    simt.l2cache_store(target.ptr((d.int64(index),)), d.int32(0))
                simt.threadfence()


@dsl.jit
def reset_dispatch_directory(layout, base, worker):
    c = layout.config
    directory = tensor_at(
        base,
        layout.regions["workspace.dispatch_directory"],
        d.int32,
        (c.ranks * c.tokens,),
    )
    completed = tensor_at(
        base, layout.regions["workspace.dispatch_completed"], d.int32, (c.cores * 16,)
    )
    with dsl.vf(mode="simt", thread=256):
        lane = simt.thread_idx()[0]
        for key in dsl.range(
            d.int32(worker) * 256 + lane, c.ranks * c.tokens, c.cores * 256
        ):
            simt.l2cache_store(directory.ptr((d.int64(key),)), d.int32(0))
        if lane == 0:
            simt.l2cache_store(completed.ptr((d.int64(worker * 16),)), d.int32(0))
        simt.threadfence()


@dsl.jit
def reset_input_state(layout, base, worker, table, peers):
    clear_training_flags(layout, base)
    reset_dispatch_directory(layout, base, worker)
    if worker == 0:
        prepare_peer_tables(layout, table, peers)
