"""BF16 epilogue in the paired Cube/AIV0 FIX slots."""

import cannbotdsl as dsl
from cannbotdsl import dtypes as d
from cannbotdsl.ops.sync import vec_sync_notify, vec_sync_wait

from ..common.device import scalar_min
from ..common.geometry import META_WORDS, WEIGHT_INDEX
from ..common.reserves import save_routed_ab, wait_ab, write_ab_rows
from ..common.swiglu import swiglu_tile


WIDTH = 128
RAW_ROW_BYTES = 4 * WIDTH
SLOT_BYTES = 256 * RAW_ROW_BYTES


@dsl.jit
def store_activation(activation, data, first, rows):
    vec_sync_notify(dsl.PIPE.V, dsl.PIPE.MTE3, 0)
    vec_sync_wait(dsl.PIPE.V, dsl.PIPE.MTE3, 0)
    dsl.mem_copy(
        activation[first : first + rows, 0:WIDTH],
        data.reinterpret(d.bfloat16, dsl.make_layout((rows, WIDTH))),
    )


@dsl.jit
def consume_shared_half(storage, activation, first, rows, activation_clamp):
    raw = storage[first * RAW_ROW_BYTES :,].view(dtype=d.bfloat16)
    swiglu_tile(raw, raw, raw, rows, WIDTH, 0, activation_clamp)
    store_activation(activation, raw, first, rows)


@dsl.jit
def consume_shared(storage, activation, rows, reserve, activation_clamp):
    first = scalar_min(rows, 128)
    if dsl.const_expr(reserve is not None):
        a, b = reserve
        write_ab_rows(storage, a, b, 0, 1, first, 0, 0)
        vec_sync_notify(dsl.PIPE.MTE3, dsl.PIPE.V, 1)
        wait_ab(rows, 0)
        if rows > 128:
            # The next half's raw bytes are disjoint from the first half
            # SwiGLU input and compact BF16 output.
            write_ab_rows(storage, a, b, 128, 1, rows - 128, 128, 0)
            vec_sync_notify(dsl.PIPE.MTE3, dsl.PIPE.V, 1)
    consume_shared_half(storage, activation, 0, first, activation_clamp)
    if rows > 128:
        if dsl.const_expr(reserve is not None):
            wait_ab(rows, 128)
        consume_shared_half(storage, activation, 128, rows - 128, activation_clamp)


@dsl.jit
def consume_routed_chunk(
    storage, metadata, activation, rows, first, last, activation_clamp
):
    if rows > first:
        active = scalar_min(last - first, rows - first)
        raw = storage[first * RAW_ROW_BYTES : last * RAW_ROW_BYTES,].view(
            dtype=d.bfloat16
        )
        if dsl.const_expr(first == 0):
            for row in dsl.range(active):
                weight = dsl.scalar.load_bypass(metadata.ptr((row, WEIGHT_INDEX)))
                ab = raw[row * 2 * WIDTH : row * 2 * WIDTH + 2 * WIDTH,]
                compact = raw[row * WIDTH : row * WIDTH + WIDTH,]
                swiglu_tile(
                    ab, compact, compact, 1, WIDTH, 1, activation_clamp, True, weight
                )
        else:
            # At row 6 the metadata reuses the first compact output's UB
            # bytes. At row 128 it may reach the second chunk's start.
            # Row 38 reuses only prior alpha, so fence V, leaving MTE3
            # free to write back the second half of the A/B reserve.
            if dsl.const_expr(first == 38):
                vec_sync_notify(dsl.PIPE.V, dsl.PIPE.MTE2, 0)
                vec_sync_wait(dsl.PIPE.V, dsl.PIPE.MTE2, 0)
            else:
                vec_sync_notify(dsl.PIPE.MTE3, dsl.PIPE.MTE2, 0)
                vec_sync_wait(dsl.PIPE.MTE3, dsl.PIPE.MTE2, 0)
            weights = storage[: (last - first) * META_WORDS * 4,].view(dtype=d.float32)
            dest = weights.reinterpret(d.float32, dsl.make_layout((active, META_WORDS)))
            dsl.mem_copy(
                dest,
                metadata[first : first + active, 0:META_WORDS].view(dtype=d.float32),
            )
            vec_sync_notify(dsl.PIPE.MTE2, dsl.PIPE.V, 0)
            vec_sync_wait(dsl.PIPE.MTE2, dsl.PIPE.V, 0)
            swiglu_tile(raw, raw, weights, active, WIDTH, 1, activation_clamp)
        store_activation(activation, raw, first, active)


@dsl.jit
def consume_routed(
    storage, metadata, activation, rows, reserve, tile_begin, activation_clamp
):
    vec_sync_notify(dsl.PIPE.V, dsl.PIPE.S, 0)
    vec_sync_wait(dsl.PIPE.V, dsl.PIPE.S, 0)
    if dsl.const_expr(reserve is not None):
        save_routed_ab(storage, reserve, tile_begin, rows, 0, 128)
        wait_ab(rows, 0)
    consume_routed_chunk(storage, metadata, activation, rows, 0, 6, activation_clamp)
    consume_routed_chunk(storage, metadata, activation, rows, 6, 38, activation_clamp)
    if dsl.const_expr(reserve is not None):
        save_routed_ab(storage, reserve, tile_begin, rows, 128, 256)
    consume_routed_chunk(storage, metadata, activation, rows, 38, 128, activation_clamp)
    if dsl.const_expr(reserve is not None):
        wait_ab(rows, 128)
    consume_routed_chunk(
        storage, metadata, activation, rows, 128, 256, activation_clamp
    )


@dsl.jit
def consume_bf16(
    storage,
    metadata,
    activation,
    ready,
    flag,
    rows,
    activation_clamp,
    reserve=None,
    tile_begin=0,
):
    if dsl.const_expr(reserve is not None):
        # Carry the cross-core FIX Ready on V to the first MTE3 raw-slot reader.
        vec_sync_notify(dsl.PIPE.V, dsl.PIPE.MTE3, 1)
        vec_sync_wait(dsl.PIPE.V, dsl.PIPE.MTE3, 1)
    if dsl.const_expr(metadata is None):
        consume_shared(storage, activation, rows, reserve, activation_clamp)
    else:
        consume_routed(
            storage, metadata, activation, rows, reserve, tile_begin, activation_clamp
        )

    # The complete BF16 tile contributes one vote. Retire its output before
    # returning the shared FIX slot and admitting G2.
    vec_sync_notify(dsl.PIPE.MTE3, dsl.PIPE.V, 0)
    vec_sync_wait(dsl.PIPE.MTE3, dsl.PIPE.V, 0)
    vec_sync_notify(dsl.PIPE.MTE3, dsl.PIPE.S, 0)
    vec_sync_wait(dsl.PIPE.MTE3, dsl.PIPE.S, 0)
    dsl.scalar.vec_store_bypass(ready.ptr((flag,)), 1, atomic_add=True)
