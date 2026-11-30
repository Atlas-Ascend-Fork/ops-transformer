"""Coordinate GMM epochs and reuse of routed storage."""

import cannbotdsl as dsl
from cannbotdsl import dtypes as d
from cannbotdsl.ops.sync import cube_sync_notify, cube_sync_wait

from ..common.device import raw_at, tensor_at
from ..common.geometry import CACHELINE_WORDS, TILE_M, TILE_N
from ..common.sync import wait_equals


@dsl.jit
def retire_routed_storage():
    # Retire routed L0/L1 reads and the overlapping accumulator before shared GMM2.
    cube_sync_notify(dsl.PIPE.M, dsl.PIPE.MTE1, 7)
    cube_sync_wait(dsl.PIPE.M, dsl.PIPE.MTE1, 7)
    cube_sync_notify(dsl.PIPE.MTE1, dsl.PIPE.MTE2, 7)
    cube_sync_wait(dsl.PIPE.MTE1, dsl.PIPE.MTE2, 7)
    cube_sync_notify(dsl.PIPE.FIXPIPE, dsl.PIPE.M, 7)
    cube_sync_wait(dsl.PIPE.FIXPIPE, dsl.PIPE.M, 7)


@dsl.jit
def wait_dispatch_reuse(consumed, ring_rows, gate_tiles, padded_begin, rows):
    if dsl.const_expr(ring_rows > 0):
        ring_groups = ring_rows // TILE_M
        for group in dsl.range(
            padded_begin // TILE_M, (padded_begin + rows - 1) // TILE_M + 1
        ):
            generation = group // ring_groups
            if generation > 0:
                slot = group % ring_groups
                wait_equals(consumed, slot * CACHELINE_WORDS, generation * gate_tiles)


@dsl.jit
def wait_gmm1_reuse(ctx, base, padded, n):
    if dsl.const_expr(ctx.ring_rows > 0):
        ring_groups = ctx.ring_rows // TILE_M
        group = padded // TILE_M
        generation = group // ring_groups
        if generation > 0:
            gate_tiles = ctx.intermediate * 2 // TILE_N
            slot = group % ring_groups
            tile = slot * gate_tiles + n // TILE_N
            region = ctx.layout.regions["workspace.native_gmm1_epoch"]
            flags = tensor_at(base, region, d.int32, (region.size // 4,))
            wait_equals(flags, tile * CACHELINE_WORDS, generation)


@dsl.jit
def wait_activation_reuse(ctx, base, padded):
    if dsl.const_expr(ctx.ring_rows > 0):
        ring_groups = ctx.ring_rows // TILE_M
        group = padded // TILE_M
        generation = group // ring_groups
        if generation > 0:
            region = ctx.layout.regions["workspace.native_c_alln"]
            flags = tensor_at(base, region, d.int32, (region.size // 4,))
            previous_group = group - ring_groups
            wait_equals(
                flags,
                previous_group * CACHELINE_WORDS,
                (ctx.hidden + TILE_N - 1) // TILE_N,
            )


@dsl.jit
def publish_activation_consumed(ctx, base, padded, n):
    if dsl.const_expr(ctx.ring_rows > 0):
        ring_groups = ctx.ring_rows // TILE_M
        group = padded // TILE_M
        slot = group % ring_groups
        generation = group // ring_groups
        gate_tiles = ctx.intermediate * 2 // TILE_N
        tile = slot * gate_tiles + n // TILE_N
        epoch_region = ctx.layout.regions["workspace.native_gmm1_epoch"]
        epoch_flags = tensor_at(base, epoch_region, d.int32, (epoch_region.size // 4,))
        dsl.scalar.vec_store_bypass(
            epoch_flags.ptr((tile * CACHELINE_WORDS,)), d.int32(generation + 1)
        )
        rows_region = ctx.layout.regions["workspace.native_gmm1_rows"]
        rows_flags = tensor_at(base, rows_region, d.int32, (rows_region.size // 4,))
        dsl.scalar.vec_store_bypass(
            rows_flags.ptr((slot * CACHELINE_WORDS,)), d.int32(1), atomic_add=True
        )
        # DCI follows bypass writes and requires no dirty cached GM data.
        dsl.dci()


@dsl.jit
def gmm2_address(ctx, base):
    return base + ctx.layout.regions["workspace.gmm2"].offset


@dsl.jit
def gmm2_group_view(ctx, address, padded):
    physical = padded
    if dsl.const_expr(ctx.ring_rows > 0):
        physical %= ctx.ring_rows
    return raw_at(
        address + physical * (ctx.hidden * 2), d.bfloat16, (TILE_M, ctx.hidden)
    )


@dsl.jit
def wait_gmm2_reuse(ctx, base, padded):
    if dsl.const_expr(ctx.ring_rows > 0):
        if padded >= ctx.ring_rows:
            region = ctx.layout.regions["workspace.native_gmm2_rows"]
            flags = tensor_at(base, region, d.int32, (region.size // 4,))
            previous_group = (padded - ctx.ring_rows) // TILE_M
            wait_equals(flags, previous_group * CACHELINE_WORDS, ctx.cores)


@dsl.jit
def publish_gmm2_read_credit(ctx, base, padded):
    region = ctx.layout.regions["workspace.native_gmm2_rows"]
    flags = tensor_at(base, region, d.int32, (region.size // 4,))
    group = padded // TILE_M
    dsl.scalar.vec_store_bypass(
        flags.ptr((group * CACHELINE_WORDS,)), d.int32(1), atomic_add=True
    )
    dsl.dci()
