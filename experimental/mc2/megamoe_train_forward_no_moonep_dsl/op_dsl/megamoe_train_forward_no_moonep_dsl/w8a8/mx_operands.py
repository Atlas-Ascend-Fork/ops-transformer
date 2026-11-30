"""MX operand loading and matrix accumulation shared by the A8W8 expert kernels."""

import cannbotdsl as dsl
from cannbotdsl import dtypes


@dsl.jit
def copy_nd_weight(
    slot, weight, k, tile_k, full_n, n_offset, concat, columns, cache_policy
):
    source = weight.view(dtype=dtypes.float8_e4m3fn)
    dest = slot.reinterpret(
        dtypes.float8_e4m3fn, dsl.make_layout((columns, tile_k)), data_format="nz"
    )
    options = dsl.copy_options(l2_cache_ctl=cache_policy)
    if dsl.const_expr(concat):
        half_tile = columns // 2
        for half in dsl.range_constexpr(2):
            start = n_offset + half * (full_n // 2)
            dsl.mem_copy(
                dsl.tile_slice(dest, (half_tile, tile_k), (half, 0)),
                source[start : start + half_tile, k : k + tile_k],
                options=options,
            )
    else:
        dsl.mem_copy(
            dest, source[n_offset : n_offset + columns, k : k + tile_k], options=options
        )


@dsl.jit
def load_mx_operand(destination, source, scale):
    dsl.mem_copy(destination, source, options=dsl.copy_options(mx_scale=scale))


@dsl.jit
def accumulate_mx_strip(accumulator, a_l0, b_l0, first_k, final_k):
    unit_flag = 2
    if final_k:
        unit_flag = 3
    return dsl.matmul(
        accumulator, a_l0, b_l0, init=first_k, unit_flag=unit_flag, mx_mode=True
    )


@dsl.jit
def bind_scale_a(slot, rows, groups):
    return slot.reinterpret(
        dtypes.float8_e8m0,
        dsl.make_layout((groups, rows), stride=(rows, 1)),
        data_format="nz",
    ).permute(1, 0)


@dsl.jit
def bind_scale_b(slot, groups):
    return slot.reinterpret(
        dtypes.float8_e8m0,
        dsl.make_layout((groups, 256), stride=(256, 1)),
        data_format="nz",
    )
