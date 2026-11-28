# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""AIV SwiGLU recomputation, clamp and gradients for one 16-row tile."""

import cannbotdsl as dsl
from cannbotdsl import dtypes as d, reg
from cannbotdsl.ops.sync import vec_sync_notify, vec_sync_wait


ROWS = 16
LANES = 64
SCALAR_PITCH = 8


@dsl.jit
def _fence(src, dst):
    vec_sync_notify(src, dst, 5)
    vec_sync_wait(src, dst, 5)


@dsl.jit
def _load_bf16(panel, offset, mask16):
    loaded = reg.vload_unpack(panel, offset, unpack_mode="b16_to_b32")
    return reg.vcast(loaded, d.float32, mask=mask16, reg_layout=dsl.RegLayout.ZERO)


@dsl.jit
def _store_bf16(panel, offset, value, mask):
    rounded = reg.vcast(
        value,
        d.bfloat16,
        mask=mask,
        rounding="rn",
        saturate=False,
        reg_layout=dsl.RegLayout.ZERO,
    )
    reg.vstore_pack(panel, offset, rounded, mask, pack_mode="b32_to_b16")


class VectorPanels:
    def __init__(self):
        elems = ROWS * LANES
        ub = dsl.make_buffer(dsl.UB.view((262144,), dtype=d.uint8)[: 7 * elems * 2,])
        self.data = tuple(
            ub[i * elems * 2 : (i + 1) * elems * 2,].view(dtype=d.bfloat16)
            for i in range(6)
        )
        base = 12 * elems
        scalar_bytes = ROWS * SCALAR_PITCH * 4
        self.alpha = ub[base : base + scalar_bytes,].view(dtype=d.float32)
        self.dot = ub[base + scalar_bytes : base + 2 * scalar_bytes,].view(
            dtype=d.float32
        )
        self.dalpha = ub[
            base + 2 * scalar_bytes : base + 2 * scalar_bytes + ROWS * 2,
        ].view(dtype=d.bfloat16)


@dsl.jit
def activation_tile(
    panels, raw, q, alpha, u, dd, dalpha, row, valid, intermediate, clamp
):
    gate, up, signal, result_u, result_a, result_b = panels.data
    panel_layout = dsl.make_layout((ROWS, LANES))
    dsl.mem_copy(panels.alpha, alpha[row * SCALAR_PITCH : (row + ROWS) * SCALAR_PITCH,])
    _fence(dsl.PIPE.MTE2, dsl.PIPE.V)
    with dsl.vf(mode="simd"):
        full = reg.full_mask(32)
        zero = reg.vdups(0.0, d.float32)
        reg.vstore(panels.dot, 0, zero, full)
        reg.vstore(panels.dot, LANES, zero, full)

    for col in dsl.range(0, intermediate, LANES):
        dsl.mem_copy(
            dsl.from_tensor(gate, layout=panel_layout),
            raw[row : row + ROWS, col : col + LANES],
        )
        dsl.mem_copy(
            dsl.from_tensor(up, layout=panel_layout),
            raw[row : row + ROWS, intermediate + col : intermediate + col + LANES],
        )
        dsl.mem_copy(
            dsl.from_tensor(signal, layout=panel_layout),
            q[row : row + ROWS, col : col + LANES],
        )
        _fence(dsl.PIPE.MTE2, dsl.PIPE.V)
        with dsl.vf(mode="simd"):
            mask = reg.full_mask(32)
            mask16 = reg.full_mask(16)
            single, _ = reg.update_mask(1, elem_bits=32)
            zero = reg.vdups(0.0, d.float32)
            one = reg.vdups(1.0, d.float32)
            if dsl.const_expr(clamp is not None):
                high = reg.vdups(clamp, d.float32)
                low = reg.vdups(-clamp, d.float32)
            for lane_row in dsl.range(valid):
                pos = lane_row * LANES
                a = _load_bf16(gate, pos, mask16)
                b = _load_bf16(up, pos, mask16)
                grad = _load_bf16(signal, pos, mask16)
                scalar = lane_row * SCALAR_PITCH
                weight = reg.vload_broadcast(panels.alpha, scalar)
                if dsl.const_expr(clamp is not None):
                    g = reg.vselect(high, a, cond_mask=reg.vgt(a, high, mask=mask))
                    up_high = reg.vselect(
                        high, b, cond_mask=reg.vgt(b, high, mask=mask)
                    )
                    h = reg.vselect(low, up_high, cond_mask=reg.vlt(b, low, mask=mask))
                else:
                    g, h = a, b
                den = reg.vadds(
                    reg.vexp(reg.vmuls(g, -1.0, mask=mask), mask=mask), 1.0, mask=mask
                )
                sig = reg.vdiv(one, den, mask=mask)
                silu = reg.vmul(g, sig, mask=mask)
                value = reg.vmul(silu, h, mask=mask)
                _store_bf16(result_u, pos, reg.vmul(value, weight, mask=mask), mask)
                dv = reg.vmul(grad, weight, mask=mask)
                diff = reg.vmadd(reg.vsub(one, sig, mask=mask), silu, sig, mask=mask)
                da = reg.vmul(reg.vmul(dv, h, mask=mask), diff, mask=mask)
                db = reg.vmul(dv, silu, mask=mask)
                if dsl.const_expr(clamp is not None):
                    ma = reg.vselect(one, zero, cond_mask=reg.vle(a, high, mask=mask))
                    mb_high = reg.vselect(
                        one, zero, cond_mask=reg.vle(b, high, mask=mask)
                    )
                    mb_low = reg.vselect(
                        one, zero, cond_mask=reg.vge(b, low, mask=mask)
                    )
                    da = reg.vmul(da, ma, mask=mask)
                    db = reg.vmul(db, reg.vmul(mb_high, mb_low, mask=mask), mask=mask)
                    db = reg.vselect(b, db, cond_mask=reg.vne(b, b, mask=mask))
                _store_bf16(result_a, pos, da, mask)
                _store_bf16(result_b, pos, db, mask)
                dot = reg.vreduce_sum(reg.vmul(grad, value, mask=mask), mask=mask)
                old_dot = reg.vload_broadcast(panels.dot, scalar)
                reg.vstore(
                    panels.dot, scalar, reg.vadd(old_dot, dot, mask=single), single
                )

            for lane_row in dsl.range(valid, ROWS):
                pos = lane_row * LANES
                _store_bf16(result_u, pos, zero, mask)
                _store_bf16(result_a, pos, zero, mask)
                _store_bf16(result_b, pos, zero, mask)
        _fence(dsl.PIPE.V, dsl.PIPE.MTE3)
        dsl.mem_copy(
            u[row : row + ROWS, col : col + LANES],
            dsl.from_tensor(result_u, layout=panel_layout),
        )
        dsl.mem_copy(
            dd[row : row + ROWS, col : col + LANES],
            dsl.from_tensor(result_a, layout=panel_layout),
        )
        dsl.mem_copy(
            dd[row : row + ROWS, intermediate + col : intermediate + col + LANES],
            dsl.from_tensor(result_b, layout=panel_layout),
        )
        _fence(dsl.PIPE.MTE3, dsl.PIPE.MTE2)

    with dsl.vf(mode="simd"):
        row_mask, _ = reg.update_mask(ROWS, elem_bits=32)
        offsets = reg.vreinterpret(
            reg.vshl(reg.varange(0, d.int32), 3, mask=row_mask), d.uint32
        )
        _store_bf16(
            panels.dalpha, 0, reg.vgather(panels.dot, offsets, mask=row_mask), row_mask
        )
    _fence(dsl.PIPE.V, dsl.PIPE.MTE3)
    dsl.mem_copy(dalpha[row : row + ROWS,], panels.dalpha)
    _fence(dsl.PIPE.MTE3, dsl.PIPE.MTE2)
