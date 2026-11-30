"""Shared and routed A8W8 matrix multiplication for full and partial row tiles."""

import cannbotdsl as dsl
from cannbotdsl import dtypes

from .mx_operands import (
    accumulate_mx_strip,
    bind_scale_a,
    copy_nd_weight,
    load_mx_operand,
)


@dsl.jit
def bind_b(slot, k, columns):
    return slot.reinterpret(
        dtypes.float8_e4m3fn, dsl.make_layout((columns, k)), data_format="nz"
    ).permute(1, 0)


@dsl.jit
def bind_real_a(slot, rows, k):
    return slot.reinterpret(
        dtypes.float8_e4m3fn,
        dsl.make_layout((rows, k), stride=(k, 1)),
        data_format="nz",
    )


@dsl.jit
def bind_real_sb(slot, groups, columns):
    return slot.reinterpret(
        dtypes.float8_e8m0,
        dsl.make_layout((groups, columns), stride=(columns, 1)),
        data_format="nz",
    )


@dsl.jit
def real_copy_scales(
    sa_slot,
    sb_slot,
    sa,
    sb,
    rows,
    groups,
    valid,
    first,
    full_n,
    n_offset,
    concat,
    columns,
    cache=0,
):
    dest_a = bind_scale_a(sa_slot, rows, groups)
    dest_b = bind_real_sb(sb_slot, groups, columns)
    dsl.mem_copy(dest_a[0:rows, 0:valid], sa[0:rows, first : first + valid])
    if dsl.const_expr(concat):
        half_n = full_n // 2
        window = sb.strided_slice((first, n_offset), (valid, half_n + 128))
        dsl.mem_copy(
            dsl.tile_slice_multi(dest_b, (valid, 128), repeats=2, step=(0, 128)),
            dsl.tile_slice_multi(window, (valid, 128), repeats=2, step=(0, half_n)),
            options=dsl.copy_options(l2_cache_ctl=cache),
        )
    else:
        dsl.mem_copy(
            dest_b[0:valid, 0:columns],
            sb[first : first + valid, n_offset : n_offset + columns],
            options=dsl.copy_options(l2_cache_ctl=cache),
        )


@dsl.jit
def real_shared_k(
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
    to_ub,
    columns,
    cache,
    k,
    real_k,
):
    a1 = bind_real_a(pool.a.next_write(), rows, real_k)
    dsl.mem_copy(a1, a[0:rows, k : k + real_k])
    b_slot = pool.b.next_write()
    if dsl.const_expr(packed.rank == 2):
        copy_nd_weight(
            b_slot, packed, k, real_k, full_n, n_offset, concat, columns, cache
        )
    elif dsl.const_expr(concat):
        source = packed.view((total_k // 16, full_n // 2 * 32))
        dest = b_slot.reinterpret(
            dtypes.uint8, dsl.make_layout((real_k // 16, 4096), stride=(4096, 1))
        )
        dsl.mem_copy(
            dest,
            source[k // 16 : (k + real_k) // 16, n_offset * 32 : n_offset * 32 + 4096],
            options=dsl.copy_options(l2_cache_ctl=cache),
        )
    else:
        source = packed.view((total_k // 32, full_n * 32))
        dest = b_slot.reinterpret(
            dtypes.uint8,
            dsl.make_layout((real_k // 32, columns * 32), stride=(columns * 32, 1)),
        )
        dsl.mem_copy(
            dest,
            source[
                k // 32 : (k + real_k) // 32,
                n_offset * 32 : n_offset * 32 + columns * 32,
            ],
            options=dsl.copy_options(l2_cache_ctl=cache),
        )
    b1 = bind_b(b_slot, real_k, columns)
    sa1 = bind_scale_a(sa_slot, rows, pool.layout.scale_k // 32)
    sb1 = bind_real_sb(sb_slot, pool.layout.scale_k // 32, columns)
    for inner in dsl.range_constexpr((real_k + 127) // 128):
        at = inner * 128
        l0k = min(128, real_k - at)
        a0 = bind_real_a(pool.a0.next_write(), rows, l0k)
        b0 = bind_b(pool.b0.next_write(), l0k, columns)
        scale_tile = ((k % pool.layout.scale_k) + at) // l0k
        load_mx_operand(
            a0,
            a1[0:rows, at : at + l0k],
            dsl.tile_slice(sa1, (256, l0k // 32), (0, scale_tile)),
        )
        load_mx_operand(
            b0,
            b1[at : at + l0k, 0:columns],
            dsl.tile_slice(sb1, (l0k // 32, columns), (scale_tile, 0)),
        )
        acc = pool.c.reinterpret(
            dtypes.float32,
            dsl.make_layout((rows, columns), stride=(columns, 1)),
            data_format="nz",
        )
        last = k + at + l0k == total_k
        acc = accumulate_mx_strip(acc, a0, b0, k + at == 0, last)
        if last:
            converted = dsl.convert(acc, dtypes.bfloat16)
            if dsl.const_expr(to_ub):
                dsl.mem_copy(
                    output,
                    converted,
                    options=dsl.copy_options(unit_flag=3, dst_subblock=0),
                )
            else:
                dsl.mem_copy(output, converted, options=dsl.copy_options(unit_flag=3))


@dsl.jit
def real_shared_gmm(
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
    columns=256,
):
    a = a.view(dtype=dtypes.float8_e4m3fn)
    sa = sa.view(dtype=dtypes.float8_e8m0)
    sb = sb.view(dtype=dtypes.float8_e8m0).permute(1, 0)
    cache = 4 if pool.layout.problem_m <= 256 else 0
    current_sa, current_sb = pool.sa.next_read(), pool.sb.next_read()
    for k in dsl.range(0, total_k, pool.layout.tile_k):
        if k % pool.layout.scale_k == 0:
            if k > 0:
                current_sa, current_sb = pool.sa.next_read(), pool.sb.next_read()
            sa_slot, sb_slot = pool.sa.next_write(), pool.sb.next_write()
            if dsl.const_expr(total_k % pool.layout.scale_k == 0):
                real_copy_scales(
                    sa_slot,
                    sb_slot,
                    sa,
                    sb,
                    rows,
                    pool.layout.scale_k // 32,
                    pool.layout.scale_k // 32,
                    k // 32,
                    full_n,
                    n_offset,
                    concat,
                    columns,
                    cache,
                )
            elif dsl.const_expr(total_k < pool.layout.scale_k):
                real_copy_scales(
                    sa_slot,
                    sb_slot,
                    sa,
                    sb,
                    rows,
                    pool.layout.scale_k // 32,
                    total_k // 32,
                    k // 32,
                    full_n,
                    n_offset,
                    concat,
                    columns,
                    cache,
                )
            else:
                if k < total_k // pool.layout.scale_k * pool.layout.scale_k:
                    real_copy_scales(
                        sa_slot,
                        sb_slot,
                        sa,
                        sb,
                        rows,
                        pool.layout.scale_k // 32,
                        pool.layout.scale_k // 32,
                        k // 32,
                        full_n,
                        n_offset,
                        concat,
                        columns,
                        cache,
                    )
                else:
                    real_copy_scales(
                        sa_slot,
                        sb_slot,
                        sa,
                        sb,
                        rows,
                        pool.layout.scale_k // 32,
                        total_k % pool.layout.scale_k // 32,
                        k // 32,
                        full_n,
                        n_offset,
                        concat,
                        columns,
                        cache,
                    )
        if dsl.const_expr(total_k < pool.layout.tile_k):
            real_shared_k(
                pool,
                a,
                packed,
                current_sa,
                current_sb,
                output,
                rows,
                total_k,
                full_n,
                n_offset,
                concat,
                to_ub,
                columns,
                cache,
                k,
                total_k,
            )
        elif dsl.const_expr(total_k % pool.layout.tile_k != 0):
            if k == total_k // pool.layout.tile_k * pool.layout.tile_k:
                real_shared_k(
                    pool,
                    a,
                    packed,
                    current_sa,
                    current_sb,
                    output,
                    rows,
                    total_k,
                    full_n,
                    n_offset,
                    concat,
                    to_ub,
                    columns,
                    cache,
                    k,
                    total_k % pool.layout.tile_k,
                )
            else:
                real_shared_k(
                    pool,
                    a,
                    packed,
                    current_sa,
                    current_sb,
                    output,
                    rows,
                    total_k,
                    full_n,
                    n_offset,
                    concat,
                    to_ub,
                    columns,
                    cache,
                    k,
                    pool.layout.tile_k,
                )
        else:
            real_shared_k(
                pool,
                a,
                packed,
                current_sa,
                current_sb,
                output,
                rows,
                total_k,
                full_n,
                n_offset,
                concat,
                to_ub,
                columns,
                cache,
                k,
                pool.layout.tile_k,
            )
