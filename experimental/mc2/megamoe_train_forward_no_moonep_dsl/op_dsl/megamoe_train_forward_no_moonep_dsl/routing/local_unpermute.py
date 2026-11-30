"""Mode 1 Unpermute in the tile order of the paired Shared GMM2 AIC."""

import cannbotdsl as dsl
from cannbotdsl import dtypes as d, reg

from ..common.config import LOCAL_UNPERMUTE_ROWS
from ..common.geometry import TILE_N, UB_BYTES
from ..schedule.tiles import first_tile_for_core, swizzle_tile


_TILE = TILE_N
_BATCH = LOCAL_UNPERMUTE_ROWS
_LANES = 64
_EPOCH_SHIFT = 4294967296
_PHASE_SHIFT = 16777216


@dsl.jit
def _wait_progress(slot, expected_epoch, ordinal):
    observed = d.uint64(dsl.scalar.load_bypass(slot))
    while observed // _EPOCH_SHIFT != expected_epoch or d.uint32(
        observed
    ) % _PHASE_SHIFT < d.uint32(ordinal):
        start = dsl.get_system_cycle()
        while dsl.get_system_cycle() - start < 200:
            pass
        observed = d.uint64(dsl.scalar.load_bypass(slot))
    return d.uint32(observed)


@dsl.jit
def _reduce_batch(routed, shared, result, valid, topk):
    with dsl.vf(mode="simd"):
        mask = reg.full_mask(32)
        input_mask, _ = reg.update_mask(128, elem_bits=16)
        for row in dsl.range(valid):
            for column in dsl.range(0, _TILE, _LANES):
                route_start = row * topk * _TILE + column
                packed = reg.vload_unpack(routed, route_start, unpack_mode="b16_to_b32")
                accum = reg.vcast(
                    packed, d.float32, mask=input_mask, reg_layout=dsl.RegLayout.ZERO
                )
                for route in dsl.range_constexpr(1, topk):
                    packed = reg.vload_unpack(
                        routed, route_start + route * _TILE, unpack_mode="b16_to_b32"
                    )
                    value = reg.vcast(
                        packed,
                        d.float32,
                        mask=input_mask,
                        reg_layout=dsl.RegLayout.ZERO,
                    )
                    accum = reg.vadd(accum, value, mask=mask)
                offset = row * _TILE + column
                packed = reg.vload_unpack(shared, offset, unpack_mode="b16_to_b32")
                value = reg.vcast(
                    packed, d.float32, mask=input_mask, reg_layout=dsl.RegLayout.ZERO
                )
                accum = reg.vadd(accum, value, mask=mask)
                rounded = reg.vcast(
                    accum,
                    d.bfloat16,
                    mask=mask,
                    rounding="rn",
                    saturate=False,
                    reg_layout=dsl.RegLayout.ZERO,
                )
                reg.vstore_pack(result, offset, rounded, mask, pack_mode="b32_to_b16")


@dsl.jit
def run_local_unpermute(c, group_rows, epoch, progress, combined, shared, output):
    worker = dsl.get_block_idx()
    lane = dsl.get_subblock_id()
    slot = progress.ptr((worker * 8 + 1,))
    expected_epoch = d.uint64(d.uint32(epoch))
    # The physical AIC publishes the phase before its first tile, even when idle.
    observed = _wait_progress(slot, expected_epoch, 0)
    start_block = d.int64(observed // _PHASE_SHIFT)
    retired = d.int64(observed % _PHASE_SHIFT)
    first = first_tile_for_core(worker, start_block, c.cores)
    tiles = ((c.tokens + _TILE - 1) // _TILE) * (c.hidden // _TILE)

    batch_bytes = _BATCH * _TILE * 2
    routed_bytes = c.topk * batch_bytes
    slot_bytes = routed_bytes + 2 * batch_bytes
    ub = dsl.UB.view((UB_BYTES,), dtype=d.uint8)
    routed_ring = dsl.make_ring_buffer(
        tuple(
            ub[i * slot_bytes : i * slot_bytes + routed_bytes,].view(dtype=d.bfloat16)
            for i in range(2)
        )
    )
    shared_ring = dsl.make_ring_buffer(
        tuple(
            ub[
                i * slot_bytes + routed_bytes : i * slot_bytes
                + routed_bytes
                + batch_bytes,
            ].view(dtype=d.bfloat16)
            for i in range(2)
        )
    )
    result_ring = dsl.make_ring_buffer(
        tuple(
            ub[(i + 1) * slot_bytes - batch_bytes : (i + 1) * slot_bytes,].view(
                dtype=d.bfloat16
            )
            for i in range(2)
        )
    )

    ordinal = d.int64(1)
    for index in dsl.range(first, tiles, c.cores):
        m, n, rows = swizzle_tile(index, c.tokens, c.hidden, group_rows)
        begin = m
        length = d.int64(0)
        if index + c.cores >= tiles:
            # Both consumers finish the last local tile, including a short M tail.
            half = (rows + 1) // 2
            begin = m + lane * half
            length = half
            if lane == 1:
                length = rows - half
        elif (ordinal - 1) % 2 == lane:
            length = rows
        if length > 0:
            if retired < ordinal:
                observed = _wait_progress(slot, expected_epoch, ordinal)
                retired = d.int64(observed % _PHASE_SHIFT)
            for batch in dsl.range(0, length, _BATCH):
                token = begin + batch
                valid = length - batch
                if valid > _BATCH:
                    valid = _BATCH

                routed = routed_ring.next_write()
                shared_tile = shared_ring.next_write()
                result = result_ring.next_write()
                row_layout = dsl.make_layout((valid, _TILE), stride=(_TILE, 1))
                route_layout = dsl.make_layout(
                    (valid * c.topk, _TILE), stride=(_TILE, 1)
                )
                dsl.mem_copy(
                    routed.reinterpret(d.bfloat16, route_layout),
                    combined[token * c.topk : (token + valid) * c.topk, n : n + _TILE],
                )
                dsl.mem_copy(
                    shared_tile.reinterpret(d.bfloat16, row_layout),
                    shared[token : token + valid, n : n + _TILE],
                )
                _reduce_batch(routed, shared_tile, result, valid, c.topk)
                dsl.mem_copy(
                    output[token : token + valid, n : n + _TILE],
                    result.reinterpret(d.bfloat16, row_layout),
                )
        ordinal += 1
