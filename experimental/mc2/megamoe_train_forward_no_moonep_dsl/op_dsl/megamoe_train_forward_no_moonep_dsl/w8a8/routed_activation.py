"""Consume routed GMM1 output and produce MXFP8 activations."""

import cannbotdsl as dsl
from cannbotdsl import dtypes
from cannbotdsl.ops.sync import vec_sync_notify, vec_sync_wait

from ..common.geometry import META_WORDS, WEIGHT_INDEX
from ..common.reserves import save_routed_ab, wait_ab
from ..common.swiglu import swiglu_tile
from .quantization import quantize_bf16


@dsl.jit
def consume_chunk(
    storage,
    metadata,
    quant_gm,
    scale_gm,
    ready,
    ready_index,
    rows,
    first,
    last,
    bf_end,
    quant_end,
    scale_end,
    activation_clamp,
    reserve=None,
    tile_begin=0,
    next_first=0,
    next_last=0,
):
    if rows > first:
        active = rows - first
        if active > last - first:
            active = last - first
        raw = storage[first * 512 : last * 512,].view(dtype=dtypes.bfloat16)
        compact = storage[first * 512 : bf_end,].view(dtype=dtypes.bfloat16)
        quant = storage[bf_end:quant_end,]
        scales = storage[quant_end:scale_end,]
        if dsl.const_expr(first == 0):
            for index in dsl.range(active):
                bits = dsl.scalar.load_bypass(metadata.ptr((index, WEIGHT_INDEX)))
                swiglu_tile(
                    raw[index * 256 : index * 256 + 256,],
                    compact[index * 128 : index * 128 + 128,],
                    compact,
                    1,
                    128,
                    1,
                    activation_clamp,
                    True,
                    bits,
                )
        else:
            weights = storage[: (last - first) * 32,].view(dtype=dtypes.float32)
            local = weights.reinterpret(
                dtypes.float32,
                dsl.make_layout((active, META_WORDS), stride=(META_WORDS, 1)),
            )
            dsl.mem_copy(
                local,
                metadata[first : first + active, 0:META_WORDS].view(
                    dtype=dtypes.float32
                ),
            )
            vec_sync_notify(dsl.PIPE.MTE2, dsl.PIPE.V, 0)
            vec_sync_wait(dsl.PIPE.MTE2, dsl.PIPE.V, 0)
            swiglu_tile(raw, compact, weights, active, 128, 1, activation_clamp)
        quantize_bf16(compact, quant, scales, active * 128)
        vec_sync_notify(dsl.PIPE.V, dsl.PIPE.MTE3, 0)
        vec_sync_wait(dsl.PIPE.V, dsl.PIPE.MTE3, 0)
        dsl.mem_copy(
            quant_gm[first : first + active, 0:128],
            quant.reinterpret(
                dtypes.uint8, dsl.make_layout((active, 128), stride=(128, 1))
            ),
        )
        dsl.mem_copy(
            scale_gm[first : first + active, 0:4],
            scales.reinterpret(
                dtypes.uint8, dsl.make_layout((active, 4), stride=(4, 1))
            ),
        )
        vec_sync_notify(dsl.PIPE.MTE3, dsl.PIPE.S, 0)
        if dsl.const_expr(reserve is not None):
            # Place the downstream A/B copies after the current ready fence.
            # Slot scratch for this chunk cannot reach that later raw region.
            save_routed_ab(storage, reserve, tile_begin, rows, next_first, next_last)
        vec_sync_wait(dsl.PIPE.MTE3, dsl.PIPE.S, 0)
        if dsl.const_expr(last == 128 or last == 256):
            dsl.scalar.vec_store_bypass(ready.ptr((ready_index,)), 1, atomic_add=True)
        else:
            if rows <= last:
                dsl.scalar.vec_store_bypass(
                    ready.ptr((ready_index,)), 1, atomic_add=True
                )


@dsl.jit
def consume_slot(
    storage,
    metadata,
    quant,
    scales,
    ready,
    ready_index,
    rows,
    activation_clamp,
    reserve=None,
    tile_begin=0,
):
    vec_sync_notify(dsl.PIPE.V, dsl.PIPE.S, 0)
    vec_sync_wait(dsl.PIPE.V, dsl.PIPE.S, 0)
    if dsl.const_expr(reserve is not None):
        # Save the full first half before ACTQ reuses any of its raw rows.
        save_routed_ab(storage, reserve, tile_begin, rows, 0, 128)
        wait_ab(rows, 0)
    consume_chunk(
        storage,
        metadata,
        quant,
        scales,
        ready,
        ready_index,
        rows,
        0,
        6,
        1536,
        2304,
        2560,
        activation_clamp,
    )
    consume_chunk(
        storage,
        metadata,
        quant,
        scales,
        ready,
        ready_index,
        rows,
        6,
        38,
        11264,
        15360,
        15616,
        activation_clamp,
        reserve,
        tile_begin,
        128,
        256,
    )
    consume_chunk(
        storage,
        metadata,
        quant,
        scales,
        ready,
        ready_index,
        rows,
        38,
        128,
        42496,
        54016,
        54528,
        activation_clamp,
    )
    if dsl.const_expr(reserve is not None):
        wait_ab(rows, 128)
    consume_chunk(
        storage,
        metadata,
        quant,
        scales,
        ready,
        ready_index,
        rows,
        128,
        256,
        98304,
        114688,
        115328,
        activation_clamp,
    )
    vec_sync_notify(dsl.PIPE.MTE3, dsl.PIPE.V, 0)
    vec_sync_wait(dsl.PIPE.MTE3, dsl.PIPE.V, 0)
