"""Shared GMM operand staging, tile computation and buffer retirement."""

import cannbotdsl as dsl
from cannbotdsl import dtypes
from cannbotdsl.ops.sync import cube_sync_notify, cube_sync_wait

from .mx_operands import (
    accumulate_mx_strip,
    bind_scale_a,
    bind_scale_b,
    copy_nd_weight,
    load_mx_operand,
)


# Adapted from Huawei Technologies' block_mmad_qgmm_mx.h, 2026.
# CANN Open Software License Agreement Version 2.0; see LICENSE.


@dsl.jit
def copy_shared_scales(
    sa_slot,
    sb_slot,
    sa,
    sb,
    rows,
    groups,
    valid_groups,
    first_group,
    full_n,
    n_offset,
    concat,
    cache_policy,
    load_sa=True,
):
    dest_a = bind_scale_a(sa_slot, rows, groups)
    dest_b = bind_scale_b(sb_slot, groups)
    # QGMM keeps FULL-window L1 pitch even for the final shorter scale copy.
    if load_sa:
        dsl.mem_copy(
            dsl.tile_slice(dest_a, (256, valid_groups), (0, 0)),
            sa[0:rows, first_group : first_group + valid_groups],
        )
    if dsl.const_expr(concat):
        half_n = full_n // 2
        window = sb.strided_slice((first_group, n_offset), (valid_groups, half_n + 128))
        dsl.mem_copy(
            dsl.tile_slice_multi(dest_b, (valid_groups, 128), repeats=2, step=(0, 128)),
            dsl.tile_slice_multi(
                window, (valid_groups, 128), repeats=2, step=(0, half_n)
            ),
            options=dsl.copy_options(l2_cache_ctl=cache_policy),
        )
    else:
        dsl.mem_copy(
            dsl.tile_slice(dest_b, (valid_groups, 256), (0, 0)),
            sb[first_group : first_group + valid_groups, n_offset : n_offset + 256],
            options=dsl.copy_options(l2_cache_ctl=cache_policy),
        )


@dsl.jit
def copy_shared_weight(
    slot, packed, k, tile_k, total_k, full_n, n_offset, concat, cache_policy
):
    # Native ZN bytes: [K/32, N, 32]. Transfer directly to the same L1
    # physical layout; concat uses the original single alternating burst DMA.
    if dsl.const_expr(concat):
        source = packed.view((total_k // 32 * 2, full_n // 2 * 32))
        dest = slot.reinterpret(
            dtypes.uint8, dsl.make_layout((tile_k // 16, 4096), stride=(4096, 1))
        )
        dsl.mem_copy(
            dest,
            source[
                k // 16 : k // 16 + tile_k // 16, n_offset * 32 : n_offset * 32 + 4096
            ],
            options=dsl.copy_options(l2_cache_ctl=cache_policy),
        )
    else:
        source = packed.view((total_k // 32, full_n * 32))
        dest = slot.reinterpret(
            dtypes.uint8, dsl.make_layout((tile_k // 32, 8192), stride=(8192, 1))
        )
        dsl.mem_copy(
            dest,
            source[
                k // 32 : k // 32 + tile_k // 32, n_offset * 32 : n_offset * 32 + 8192
            ],
            options=dsl.copy_options(l2_cache_ctl=cache_policy),
        )


@dsl.jit
def shared_k_tile(
    pool,
    a,
    packed,
    sa_slot,
    sb_slot,
    output,
    rows,
    total_k,
    full_n,
    n_offset,
    concat,
    k,
    tile_k,
    to_ub,
    cache_policy,
    retained_a=(),
):
    a_slot = pool.a.next_write()
    load_a = True
    if dsl.const_expr(len(retained_a) > 0):
        # Even K256 block counts return each prefix to the same bank on the next tile.
        offset = dtypes.int64(0)
        if k < 2 * tile_k:
            offset = dtypes.int64(pool.retained_a_offset)
        a_slot = a_slot[offset : offset + pool.layout.a_bytes,]
        load_a = k >= 2 * tile_k or not retained_a[0]
    a1 = a_slot.reinterpret(
        dtypes.float8_e4m3fn,
        dsl.make_layout((rows, tile_k), stride=(tile_k, 1)),
        data_format="nz",
    )
    if load_a:
        dsl.mem_copy(a1, a[0:rows, k : k + tile_k])
    b_slot = pool.b.next_write()
    if dsl.const_expr(packed.rank == 2):
        copy_nd_weight(
            b_slot, packed, k, tile_k, full_n, n_offset, concat, 256, cache_policy
        )
    else:
        copy_shared_weight(
            b_slot, packed, k, tile_k, total_k, full_n, n_offset, concat, cache_policy
        )
    b1 = b_slot.reinterpret(
        dtypes.float8_e4m3fn, dsl.make_layout((256, tile_k)), data_format="nz"
    ).permute(1, 0)
    sa1 = bind_scale_a(sa_slot, rows, pool.layout.scale_k // 32)
    sb1 = bind_scale_b(sb_slot, pool.layout.scale_k // 32)
    for inner in dsl.range(tile_k // 128):
        a0 = pool.a0.next_write().reinterpret(
            dtypes.float8_e4m3fn,
            dsl.make_layout((rows, 128), stride=(128, 1)),
            data_format="nz",
        )
        b0 = (
            pool.b0.next_write()
            .reinterpret(
                dtypes.float8_e4m3fn, dsl.make_layout((256, 128)), data_format="nz"
            )
            .permute(1, 0)
        )
        scale_index = (k % pool.layout.scale_k) // 128 + inner
        # Generic A8W8 loads A then B and computes ALL current M rows once.
        a_scale = dsl.tile_slice(sa1, (256, 4), (0, scale_index))
        load_mx_operand(a0, dsl.tile_slice(a1, (256, 128), (0, inner)), a_scale)
        load_mx_operand(
            b0,
            dsl.tile_slice(b1, (128, 256), (inner, 0)),
            dsl.tile_slice(sb1, (4, 256), (scale_index, 0)),
        )
        accumulator = pool.c.reinterpret(
            dtypes.float32,
            dsl.make_layout((rows, 256), stride=(256, 1)),
            data_format="nz",
        )
        last = k + inner * 128 + 128 == total_k
        accumulator = accumulate_mx_strip(
            accumulator, a0, b0, k + inner * 128 == 0, last
        )
        if last:
            converted = dsl.convert(accumulator, dtypes.bfloat16)
            if dsl.const_expr(to_ub):
                dsl.mem_copy(
                    output,
                    converted,
                    options=dsl.copy_options(unit_flag=3, dst_subblock=0),
                )
            else:
                dsl.mem_copy(output, converted, options=dsl.copy_options(unit_flag=3))


@dsl.jit
def compute_shared_gmm(
    pool,
    a,
    packed,
    sa,
    sb,
    output,
    rows,
    total_k,
    full_n,
    n_offset,
    concat,
    to_ub=False,
    cache_policy=-1,
    retained_a=(),
):
    a_gm = a.view(dtype=dtypes.float8_e4m3fn)
    sa_gm = sa.view(dtype=dtypes.float8_e8m0)
    sb_gm = sb.view(dtype=dtypes.float8_e8m0).permute(1, 0)
    # asc::te::cache_mode::disable = 4; policy 2 is not native bypass.
    if dsl.const_expr(cache_policy < 0):
        cache_policy = 4 if pool.layout.problem_m <= 256 else 0
    load_sa = True
    if dsl.const_expr(pool.retain_sa and len(retained_a) > 0):
        load_sa = not retained_a[0]
    current_sa = pool.sa.next_read()
    current_sb = pool.sb.next_read()
    for k in dsl.range(0, total_k, pool.layout.tile_k):
        sa_offset = 0
        if dsl.const_expr(pool.retain_sa):
            # Successive pairs reuse the two banks at disjoint offsets.
            sa_offset = k // (2 * pool.layout.scale_k) * pool.layout.sa_bytes
        if k % pool.layout.scale_k == 0:
            if k > 0:
                current_sa = pool.sa.next_read()
                current_sb = pool.sb.next_read()
            sa_slot, sb_slot = pool.sa.next_write(), pool.sb.next_write()
            if dsl.const_expr(pool.retain_sa):
                sa_slot = sa_slot[sa_offset : sa_offset + pool.layout.sa_bytes,]
            if dsl.const_expr(total_k < pool.layout.scale_k):
                copy_shared_scales(
                    sa_slot,
                    sb_slot,
                    sa_gm,
                    sb_gm,
                    rows,
                    pool.layout.scale_k // 32,
                    total_k // 32,
                    k // 32,
                    full_n,
                    n_offset,
                    concat,
                    cache_policy,
                )
            elif dsl.const_expr(total_k % pool.layout.scale_k == 0):
                copy_shared_scales(
                    sa_slot,
                    sb_slot,
                    sa_gm,
                    sb_gm,
                    rows,
                    pool.layout.scale_k // 32,
                    pool.layout.scale_k // 32,
                    k // 32,
                    full_n,
                    n_offset,
                    concat,
                    cache_policy,
                    load_sa,
                )
            else:
                if k < total_k // pool.layout.scale_k * pool.layout.scale_k:
                    copy_shared_scales(
                        sa_slot,
                        sb_slot,
                        sa_gm,
                        sb_gm,
                        rows,
                        pool.layout.scale_k // 32,
                        pool.layout.scale_k // 32,
                        k // 32,
                        full_n,
                        n_offset,
                        concat,
                        cache_policy,
                    )
                else:
                    copy_shared_scales(
                        sa_slot,
                        sb_slot,
                        sa_gm,
                        sb_gm,
                        rows,
                        pool.layout.scale_k // 32,
                        total_k % pool.layout.scale_k // 32,
                        k // 32,
                        full_n,
                        n_offset,
                        concat,
                        cache_policy,
                    )
        sa_for_tile = current_sa
        if dsl.const_expr(pool.retain_sa):
            sa_for_tile = current_sa[sa_offset : sa_offset + pool.layout.sa_bytes,]
        if dsl.const_expr(total_k % pool.layout.tile_k == 0):
            shared_k_tile(
                pool,
                a_gm,
                packed,
                sa_for_tile,
                current_sb,
                output,
                rows,
                total_k,
                full_n,
                n_offset,
                concat,
                k,
                pool.layout.tile_k,
                to_ub,
                cache_policy,
                retained_a,
            )
        else:
            if k < total_k // pool.layout.tile_k * pool.layout.tile_k:
                shared_k_tile(
                    pool,
                    a_gm,
                    packed,
                    sa_for_tile,
                    current_sb,
                    output,
                    rows,
                    total_k,
                    full_n,
                    n_offset,
                    concat,
                    k,
                    pool.layout.tile_k,
                    to_ub,
                    cache_policy,
                    retained_a,
                )
            else:
                shared_k_tile(
                    pool,
                    a_gm,
                    packed,
                    sa_for_tile,
                    current_sb,
                    output,
                    rows,
                    total_k,
                    full_n,
                    n_offset,
                    concat,
                    k,
                    total_k % pool.layout.tile_k,
                    to_ub,
                    cache_policy,
                    retained_a,
                )


# Adapted from Huawei Technologies' mega_moe_gmm2_combine.h, 2026.
# CANN Open Software License Agreement Version 2.0; see LICENSE.


@dsl.jit
def retire_shared_l1():
    # Native QGMM context ends here and waits on its MTE1->MTE2 free events.
    # Two geometry-specific DSL L1 pools alias physical addresses. Fence all
    # prior L1 reads once at this phase boundary before the new pool writes.
    # L0 identities are shared, so normal M/FIX dependency tracking continues.
    cube_sync_notify(dsl.PIPE.MTE1, dsl.PIPE.MTE2, 0)
    cube_sync_wait(dsl.PIPE.MTE1, dsl.PIPE.MTE2, 0)
