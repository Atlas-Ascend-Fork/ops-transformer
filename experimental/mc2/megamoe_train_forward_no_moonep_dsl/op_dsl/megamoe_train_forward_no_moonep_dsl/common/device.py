"""Device addressing, scalar bounds and epoch barriers."""

import cannbotdsl as dsl
from cannbotdsl import dtypes as d
from cannbotdsl._mlir.dialects import cannir
from cannbotdsl.ops.sync import dci, vec_sync_notify, vec_sync_wait
from cannbotdsl.tensor import _raw, make_pointer
from cannbotdsl.types._integer import Int64


# Dispatch ranges

# Adapted from Huawei Technologies' mega_moe_token_dispatch{,_dedup}.h,
# 2026. CANN Open Software License Agreement Version 2.0; see LICENSE.


@dsl.jit
def scalar_min(a, b):
    result = a
    if b < a:
        result = b
    return result


@dsl.jit
def scalar_max(a, b):
    result = a
    if b > a:
        result = b
    return result


@dsl.jit
def dispatch_worker_range(begin, end, worker, workers):
    total = end - begin
    logical_worker = (worker - begin % workers + workers) % workers
    per_worker = total // workers
    remainder = total % workers
    local_start = logical_worker * per_worker + scalar_min(logical_worker, remainder)
    core_begin = begin + local_start
    owned = per_worker
    if logical_worker < remainder:
        owned += 1
    return core_begin, owned


def tensor_address(tensor):
    return Int64(cannir.extract_address(cannir.extract_pointer(_raw(tensor))))


@dsl.jit
def join_aiv():
    dsl.vec_sync_all()
    dsl.vec_sync_all()
    dsl.vec_sync_block_arrive(dsl.PIPE.MTE3, 14, mode=0)
    dsl.vec_sync_block_wait(dsl.PIPE.S, 14, mode=0)


@dsl.jit
def tensor_at(base, region, dtype, shape):
    return dsl.make_tensor(
        make_pointer(dtype, base + region.offset, dsl.MemLoc.GM), dsl.make_layout(shape)
    )


@dsl.jit
def raw_at(address, dtype, shape):
    return dsl.make_tensor(
        make_pointer(dtype, address, dsl.MemLoc.GM), dsl.make_layout(shape)
    )


@dsl.jit
def wait_epoch(flags, index, epoch):
    value = dsl.scalar.load_bypass(flags.ptr((index,)))
    while value != epoch:
        start = dsl.get_system_cycle()
        while dsl.get_system_cycle() - start < 100:
            pass
        value = dsl.scalar.load_bypass(flags.ptr((index,)))


@dsl.jit
def subgroup_barrier(flags, blocks, phase, epoch):
    # All participants belong to the same AIV subgroup. Each phase has
    # distinct slots; a fast block cannot overwrite the preceding barrier.
    worker = dsl.get_block_idx()
    vec_sync_notify(dsl.PIPE.V, dsl.PIPE.S, 6)
    vec_sync_wait(dsl.PIPE.V, dsl.PIPE.S, 6)
    vec_sync_notify(dsl.PIPE.MTE3, dsl.PIPE.S, 6)
    vec_sync_wait(dsl.PIPE.MTE3, dsl.PIPE.S, 6)
    dci()
    dsl.scalar.vec_store_bypass(
        flags.ptr(((phase * blocks + worker) * 16,)), d.int32(epoch)
    )
    dci()
    for peer in dsl.range(blocks):
        wait_epoch(flags, (phase * blocks + peer) * 16, epoch)


@dsl.jit
def rank_exchange(layout, peers, window, rank, phase, epoch):
    c = layout.config
    offset = layout.regions["comm.rank_flags"].offset + phase * c.ranks * 64
    signal = dsl.make_buffer(
        dsl.UB.view((262144,), dtype=d.uint8)[:32,].view(dtype=d.int32)
    ).view((1, 1))
    signal[0, 0] = d.int32(epoch)
    vec_sync_notify(dsl.PIPE.S, dsl.PIPE.MTE3, 6)
    vec_sync_wait(dsl.PIPE.S, dsl.PIPE.MTE3, 6)
    for peer in dsl.range(c.ranks):
        address = dsl.scalar.load_bypass(peers.ptr((peer,)))
        slot = raw_at(address + offset + rank * 64, d.int32, (1, 1))
        dsl.mem_copy(slot, signal)
    vec_sync_notify(dsl.PIPE.MTE3, dsl.PIPE.S, 6)
    vec_sync_wait(dsl.PIPE.MTE3, dsl.PIPE.S, 6)
    done = raw_at(window + offset, d.int32, (c.ranks * 16,))
    for peer in dsl.range(c.ranks):
        wait_epoch(done, peer * 16, epoch)
