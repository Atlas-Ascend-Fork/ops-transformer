"""Dispatch record buffers, DMA copies and readiness flags.

Derived from the CANN Open Software licensed MegaMoE implementation.
"""

import cannbotdsl as dsl
from cannbotdsl import dtypes
from cannbotdsl.ops.sync import vec_sync_notify, vec_sync_wait
from cannbotdsl.tensor import make_pointer

from ..common.device import scalar_max, scalar_min
from ..common.geometry import CACHELINE_WORDS, META_WORDS


# Token dispatch

# Adapted from Huawei Technologies' mega_moe_token_dispatch.h, 2026.
# CANN Open Software License Agreement Version 2.0; see LICENSE.


class DispatchResources:
    def __init__(self, layout):
        self.layout = layout
        ub = dsl.UB.view((262144,), dtype=dtypes.uint8)
        index_dtype = dtypes.int16 if layout.index_bytes == 2 else dtypes.int32
        self.routes = dsl.make_buffer(
            ub[layout.route_batch_offset : layout.copy_base,].view(dtype=index_dtype)
        )
        self.routes_producer = dsl.make_buffer(
            ub[layout.route_batch_offset : layout.copy_base,].view(dtype=index_dtype)
        )
        self.prefix = dsl.make_buffer(
            ub[: layout.prefix_bytes,].view(dtype=dtypes.int32)
        )
        self.expert_counts = dsl.make_buffer(
            ub[layout.expert_count_offset : layout.metadata_base,].view(
                dtype=dtypes.int32
            )
        )
        # Explicit native events transfer ownership
        # between logical producer/consumer views of the SAME physical slots.
        # This avoids adding automatic copies of the native per-slot events.
        self.copy_producer = tuple(
            dsl.make_buffer(ub[p : p + layout.record_bytes,])
            for p in layout.copy_offsets
        )
        self.copy_consumer = tuple(
            dsl.make_buffer(ub[p : p + layout.record_bytes,])
            for p in layout.copy_offsets
        )
        self.metadata = tuple(
            dsl.make_buffer(ub[p : p + META_WORDS * 4,].view(dtype=dtypes.int32))
            for p in layout.metadata_offsets
        )
        self.metadata_consumer = tuple(
            dsl.make_buffer(ub[p : p + META_WORDS * 4,].view(dtype=dtypes.int32))
            for p in layout.metadata_offsets
        )


@dsl.jit
def publish_dispatch_ready(ready, expert, stride, begin, end):
    if begin < end:
        vec_sync_notify(dsl.PIPE.MTE3, dsl.PIPE.S, 5)
        vec_sync_wait(dsl.PIPE.MTE3, dsl.PIPE.S, 5)
        for tile in dsl.range(begin // 256, (end - 1) // 256 + 1):
            lo = scalar_max(begin, tile * 256)
            hi = scalar_min(end, (tile + 1) * 256)
            dsl.scalar.vec_store_bypass(
                ready.ptr((expert * stride + tile * CACHELINE_WORDS,)),
                dtypes.int32(hi - lo),
                atomic_add=True,
            )


@dsl.jit
def fetch_dispatch_record(
    pool, slot, topk_index, source_rank, active_slots, reuse, cache
):
    # Local event IDs are compile-time attributes in DSL 0.8. Select the
    # constant-ID arm; the physical slots and IDs persist across copies.
    topk_index = dtypes.int32(topk_index)
    source_rank = dtypes.int32(source_rank)
    for candidate in dsl.range_constexpr(active_slots):
        if slot == candidate:
            if dsl.const_expr(reuse):
                vec_sync_wait(dsl.PIPE.MTE3, dsl.PIPE.MTE2, candidate)
            token = topk_index // pool.layout.topk
            directory, completed, cache_base, worker, capacity, peer_address = cache
            key = source_rank * pool.layout.tokens + token
            handle = dsl.scalar.load_bypass(directory.ptr((key,)))
            address = peer_address + dtypes.int64(token) * pool.layout.record_bytes
            if handle > 0:
                record_index = handle - 1
                owner = record_index // capacity
                frontier = dsl.scalar.load_bypass(completed.ptr((owner * 16,)))
                if record_index % capacity < frontier:
                    address = (
                        cache_base
                        + dtypes.int64(record_index) * pool.layout.record_bytes
                    )
            source = dsl.make_tensor(
                make_pointer(dtypes.uint8, address, dsl.MemLoc.GM),
                dsl.make_layout((pool.layout.record_bytes,)),
            )
            dsl.mem_copy(pool.copy_producer[candidate], source)
            vec_sync_notify(dsl.PIPE.MTE2, dsl.PIPE.MTE3, candidate)
            if dsl.const_expr(reuse):
                vec_sync_wait(dsl.PIPE.MTE3, dsl.PIPE.S, candidate)
            pool.metadata[candidate][0] = source_rank
            pool.metadata[candidate][1] = token
            pool.metadata[candidate][2] = topk_index % pool.layout.topk
            vec_sync_notify(dsl.PIPE.MTE2, dsl.PIPE.S, candidate)


@dsl.jit
def store_dispatch_record(
    pool,
    slot,
    copy_index,
    token_out,
    scale_out,
    metadata_out,
    active_slots,
    source_rank,
    next_record,
    cache,
):
    for candidate in dsl.range_constexpr(active_slots):
        if slot == candidate:
            vec_sync_wait(dsl.PIPE.MTE2, dsl.PIPE.MTE3, candidate)
            record = pool.copy_consumer[candidate]
            vec_sync_wait(dsl.PIPE.MTE2, dsl.PIPE.S, candidate)
            weight_bits = record[
                pool.layout.weight_offset : pool.layout.record_bytes,
            ].view(dtype=dtypes.int32)
            topk = dtypes.int32(pool.routes[copy_index]) % pool.layout.topk
            pool.metadata[candidate][3] = weight_bits[topk]
            directory, completed, cache_base, worker, capacity, peer_address = cache
            writer = record[pool.layout.weight_offset + pool.layout.topk * 4 + topk]
            if writer != 0 and next_record < capacity:
                record_index = dtypes.int32(worker) * capacity + next_record
                address = (
                    cache_base + dtypes.int64(record_index) * pool.layout.record_bytes
                )
                destination = dsl.make_tensor(
                    make_pointer(dtypes.uint8, address, dsl.MemLoc.GM),
                    dsl.make_layout((pool.layout.record_bytes,)),
                )
                dsl.mem_copy(destination, record)
                token = dtypes.int32(pool.routes[copy_index]) // pool.layout.topk
                key = source_rank * pool.layout.tokens + token
                # Readers may use the record only after the segment's MTE3 completion covers it.
                dsl.scalar.vec_store_bypass(directory.ptr((key,)), record_index + 1)
                next_record += 1
            vec_sync_notify(dsl.PIPE.S, dsl.PIPE.MTE3, candidate)
            if dsl.const_expr(scale_out is None):
                # W16 uses the same record/credit protocol with raw BF16 bytes.
                width = pool.layout.token_bytes
                dsl.mem_copy(
                    token_out[copy_index : copy_index + 1, 0:width],
                    record[:width,].view((1, width)),
                )
            else:
                dsl.mem_copy(
                    token_out[copy_index : copy_index + 1, 0 : pool.layout.hidden],
                    record[: pool.layout.hidden,].view((1, pool.layout.hidden)),
                )
                scale_count = pool.layout.hidden // 32
                dsl.mem_copy(
                    scale_out[copy_index : copy_index + 1, 0:scale_count],
                    record[
                        pool.layout.token_bytes : pool.layout.token_bytes + scale_count,
                    ].view((1, scale_count)),
                )
            vec_sync_wait(dsl.PIPE.S, dsl.PIPE.MTE3, candidate)
            dsl.mem_copy(
                metadata_out[copy_index : copy_index + 1, 0:META_WORDS],
                pool.metadata_consumer[candidate].view((1, META_WORDS)),
            )
            vec_sync_notify(dsl.PIPE.MTE3, dsl.PIPE.MTE2, candidate)
            vec_sync_notify(dsl.PIPE.MTE3, dsl.PIPE.S, candidate)
    return next_record


@dsl.jit
def copy_dispatch_segment(
    pool,
    source_rank,
    count,
    token_out,
    scale_out,
    metadata_out,
    active_slots,
    cache,
    record_cursor,
):
    """Native CopyTokensAndMetaForDispatch; caller guarantees count > 0.

    Native segment boundaries drain the slots that were used. This differs
    from the persistent cross-problem GMM pools, which must not be drained
    merely because runtime M changes.
    """
    # Allocation is single-writer scalar state across every segment in this launch.
    # The GM frontier publishes completed data to readers.
    next_record = dtypes.int32(record_cursor)
    initial_frontier = dtypes.int32(next_record)
    fetch_dispatch_record(
        pool, 0, pool.routes[0], source_rank, active_slots, False, cache
    )
    first_use_end = count
    if first_use_end > active_slots:
        first_use_end = active_slots
    for issue in dsl.range(1, first_use_end):
        fetch_dispatch_record(
            pool, issue, pool.routes[issue], source_rank, active_slots, False, cache
        )
        next_record = store_dispatch_record(
            pool,
            issue - 1,
            issue - 1,
            token_out,
            scale_out,
            metadata_out,
            active_slots,
            source_rank,
            next_record,
            cache,
        )
    for issue in dsl.range(active_slots, count):
        fetch_dispatch_record(
            pool,
            issue % active_slots,
            pool.routes[issue],
            source_rank,
            active_slots,
            True,
            cache,
        )
        next_record = store_dispatch_record(
            pool,
            (issue - 1) % active_slots,
            issue - 1,
            token_out,
            scale_out,
            metadata_out,
            active_slots,
            source_rank,
            next_record,
            cache,
        )
    next_record = store_dispatch_record(
        pool,
        (count - 1) % active_slots,
        count - 1,
        token_out,
        scale_out,
        metadata_out,
        active_slots,
        source_rank,
        next_record,
        cache,
    )
    for slot in dsl.range_constexpr(active_slots):
        if slot < first_use_end:
            vec_sync_wait(dsl.PIPE.MTE3, dsl.PIPE.MTE2, slot)
            vec_sync_wait(dsl.PIPE.MTE3, dsl.PIPE.S, slot)
    if next_record > initial_frontier:
        dsl.scalar.vec_store_bypass(cache[1].ptr((cache[3] * 16,)), next_record)
    return next_record
