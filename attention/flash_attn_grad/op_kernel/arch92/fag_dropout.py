# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""arch92 dropout: Philox keep-mask replay + vector application.

Mask generator follows A6 AscendC david/dropmask_david.h (GenIndexVec /
GenMaskByIndexVecDn) with the A6 ComputeDropOffset row order
(n2-major then g, s1-row fastest): forward masks are row-major over
(n1, q_len, ceil16(kv_len)). The vector VFs follow arch35 compute/dropout.py,
adapted to A6's 64-row x 128-column stripe and 64-lane FP32 registers.
"""

import pypto_pro.language as pl
from fag_common import (
    CUBE_BASEM,
    CUBE_BASEN,
    NZP_BLOCK_STRIDE,
    NZP_REPEAT_STRIDE,
    VECTOR_BASEM,
)


@pl.vector_function
def drop_index_vf(indices, rows: pl.DT_INT64, stride: pl.DT_UINT32):
    """Per-row counter index vector: eight 16-column Philox counters per row."""
    first_eight = vf.create_mask(pattern=pl.MaskPattern.VL8, dtype=pl.DT_UINT32)
    index = vf.arange(0, dtype=pl.DT_UINT32)
    for r in pl.range(0, rows):
        vf.store_align(indices, index, first_eight, 8, post_update=True)
        index = vf.adds(index, stride, first_eight)


@pl.vector_function
def drop_wide_index_vf(indices, high_indices, rows: pl.DT_INT64, stride: pl.DT_INT64):
    lanes = vf.create_mask(pattern=pl.MaskPattern.VL8, dtype=pl.DT_UINT32)
    no_carry = vf.create_mask(pattern=pl.MaskPattern.ALLF, dtype=pl.DT_UINT32)
    low = vf.arange(0, dtype=pl.DT_UINT32)
    high = vf.full(0, lanes, dtype=pl.DT_UINT32)
    step0 = vf.full(pl.astype(stride, pl.DT_UINT32), lanes, dtype=pl.DT_UINT32)
    step1 = vf.full(
        pl.astype(stride // 4294967296, pl.DT_UINT32), lanes, dtype=pl.DT_UINT32
    )
    for r in pl.range(0, rows):
        vf.store_align(indices + r * 8, low, lanes)
        vf.store_align(high_indices + r * 8, high, lanes)
        carry, low = vf.addc(low, step0, no_carry, lanes)
        discarded, high = vf.addc(high, step1, carry, lanes)


@pl.vector_function
def drop_philox_vf(
    bits,
    indices,
    high_indices,
    wide: pl.DT_INT64,
    rows: pl.DT_INT64,
    seed0: pl.DT_UINT32,
    seed1: pl.DT_UINT32,
    counter0: pl.DT_UINT32,
    counter1: pl.DT_UINT32,
    threshold: pl.DT_UINT8,
):
    """GenMaskVF: each group of 64 counters writes 4 * 32B packed predicate bits."""
    active = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT32)
    bytes_active = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT8)
    no_carry = vf.create_mask(pattern=pl.MaskPattern.ALLF, dtype=pl.DT_UINT32)
    zero = vf.full(0, active, dtype=pl.DT_UINT32)
    mul0 = vf.full(0xD2511F53, active, dtype=pl.DT_UINT32)
    mul1 = vf.full(0xCD9E8D57, active, dtype=pl.DT_UINT32)
    base0 = vf.full(counter0, active, dtype=pl.DT_UINT32)
    base1 = vf.full(counter1, active, dtype=pl.DT_UINT32)
    key0 = vf.full(seed0, active, dtype=pl.DT_UINT32)
    key1 = vf.full(seed1, active, dtype=pl.DT_UINT32)
    key0_1 = vf.adds(key0, 0x9E3779B9, active)
    key1_1 = vf.adds(key1, 0xBB67AE85, active)
    key0_2 = vf.adds(key0_1, 0x9E3779B9, active)
    key1_2 = vf.adds(key1_1, 0xBB67AE85, active)
    key0_3 = vf.adds(key0_2, 0x9E3779B9, active)
    key1_3 = vf.adds(key1_2, 0xBB67AE85, active)
    key0_4 = vf.adds(key0_3, 0x9E3779B9, active)
    key1_4 = vf.adds(key1_3, 0xBB67AE85, active)
    key0_5 = vf.adds(key0_4, 0x9E3779B9, active)
    key1_5 = vf.adds(key1_4, 0xBB67AE85, active)
    key0_6 = vf.adds(key0_5, 0x9E3779B9, active)
    key1_6 = vf.adds(key1_5, 0xBB67AE85, active)
    for batch in pl.range(0, (rows + 7) // 8):
        index = vf.load_align(indices, 64, post_update=True)
        carry0, c0 = vf.addc(base0, index, no_carry, active)
        high = zero
        if wide != 0:
            high = vf.load_align(high_indices, 64, post_update=True)
        carry1, c1 = vf.addc(base1, high, carry0, active)
        carry2, c2 = vf.addc(zero, zero, carry1, active)
        carry3, c3 = vf.addc(zero, zero, carry2, active)
        lo0, hi0 = vf.mull(c0, mul0, active)
        lo1, hi1 = vf.mull(c2, mul1, active)
        c0 = vf.xor(vf.xor(hi1, c1, active), key0, active)
        c2 = vf.xor(vf.xor(hi0, c3, active), key1, active)
        c1 = lo1
        c3 = lo0
        lo0, hi0 = vf.mull(c0, mul0, active)
        lo1, hi1 = vf.mull(c2, mul1, active)
        c0 = vf.xor(vf.xor(hi1, c1, active), key0_1, active)
        c2 = vf.xor(vf.xor(hi0, c3, active), key1_1, active)
        c1 = lo1
        c3 = lo0
        lo0, hi0 = vf.mull(c0, mul0, active)
        lo1, hi1 = vf.mull(c2, mul1, active)
        c0 = vf.xor(vf.xor(hi1, c1, active), key0_2, active)
        c2 = vf.xor(vf.xor(hi0, c3, active), key1_2, active)
        c1 = lo1
        c3 = lo0
        lo0, hi0 = vf.mull(c0, mul0, active)
        lo1, hi1 = vf.mull(c2, mul1, active)
        c0 = vf.xor(vf.xor(hi1, c1, active), key0_3, active)
        c2 = vf.xor(vf.xor(hi0, c3, active), key1_3, active)
        c1 = lo1
        c3 = lo0
        lo0, hi0 = vf.mull(c0, mul0, active)
        lo1, hi1 = vf.mull(c2, mul1, active)
        c0 = vf.xor(vf.xor(hi1, c1, active), key0_4, active)
        c2 = vf.xor(vf.xor(hi0, c3, active), key1_4, active)
        c1 = lo1
        c3 = lo0
        lo0, hi0 = vf.mull(c0, mul0, active)
        lo1, hi1 = vf.mull(c2, mul1, active)
        c0 = vf.xor(vf.xor(hi1, c1, active), key0_5, active)
        c2 = vf.xor(vf.xor(hi0, c3, active), key1_5, active)
        c1 = lo1
        c3 = lo0
        lo0, hi0 = vf.mull(c0, mul0, active)
        lo1, hi1 = vf.mull(c2, mul1, active)
        c0 = vf.xor(vf.xor(hi1, c1, active), key0_6, active)
        c2 = vf.xor(vf.xor(hi0, c3, active), key1_6, active)
        c1 = lo1
        c3 = lo0
        a0, a2 = vf.interleave(c0, c2)
        a1, a3 = vf.interleave(c1, c3)
        b0, b1 = vf.interleave(a0, a1)
        b2, b3 = vf.interleave(a2, a3)
        m0 = vf.le(vf.bit_cast(b0, dtype=pl.DT_UINT8), threshold, bytes_active)
        m1 = vf.le(vf.bit_cast(b1, dtype=pl.DT_UINT8), threshold, bytes_active)
        m2 = vf.le(vf.bit_cast(b2, dtype=pl.DT_UINT8), threshold, bytes_active)
        m3 = vf.le(vf.bit_cast(b3, dtype=pl.DT_UINT8), threshold, bytes_active)
        vf.store_align(bits, m0, 32, dist=pl.StoreDist.NORM, post_update=True)
        vf.store_align(bits, m1, 32, dist=pl.StoreDist.NORM, post_update=True)
        vf.store_align(bits, m2, 32, dist=pl.StoreDist.NORM, post_update=True)
        vf.store_align(bits, m3, 32, dist=pl.StoreDist.NORM, post_update=True)


def drop_gen_mask(bits, idx, high, wide, rows, counter, seed, threshold):
    drop_philox_vf(
        bits,
        idx,
        high,
        pl.astype(wide, pl.DT_INT64),
        pl.astype(rows, pl.DT_INT64),
        pl.astype(seed, pl.DT_UINT32),
        pl.astype(seed // 4294967296, pl.DT_UINT32),
        pl.astype(counter, pl.DT_UINT32),
        pl.astype(counter // 4294967296, pl.DT_UINT32),
        pl.astype(threshold, pl.DT_UINT8),
    )


def init_drop_cursor():
    return pl.struct(
        "FagDropBatchCursor",
        batch=pl.const(0, pl.DT_INT64),
        elements=pl.const(0, pl.DT_INT64),
    )


def drop_batch_prefix(constInfo, sched, cursor, batch, layout):
    """A6 ComputeDropOffset batch prefix: sum n1 * s1 * ceil16(s2)."""
    if (
        layout == 0
        and constInfo.sequsedQOptional == 0
        and constInfo.sequsedKvOptional == 0
    ):
        s2al = (constInfo.s2Size + 15) // 16 * 16
        return batch * constInfo.n1Size * constInfo.s1Size * s2al
    if batch < cursor.batch:
        cursor.batch = 0
        cursor.elements = 0
    while cursor.batch < batch:
        b = cursor.batch
        q_len = constInfo.s1Size
        k_len = constInfo.s2Size
        if layout == 1:
            q_len = pl.astype(pl.getval(sched.cuQ, b + 1), pl.DT_INT64) - pl.astype(
                pl.getval(sched.cuQ, b), pl.DT_INT64
            )
            k_len = pl.astype(pl.getval(sched.cuKv, b + 1), pl.DT_INT64) - pl.astype(
                pl.getval(sched.cuKv, b), pl.DT_INT64
            )
        if constInfo.sequsedQOptional == 1:
            q_len = pl.astype(pl.getval(sched.usedQ, b), pl.DT_INT64)
        if constInfo.sequsedKvOptional == 1:
            k_len = pl.astype(pl.getval(sched.usedKv, b), pl.DT_INT64)
        k_len = (k_len + 15) // 16 * 16
        cursor.elements = cursor.elements + constInfo.n1Size * q_len * k_len
        cursor.batch = b + 1
    return cursor.elements


def drop_prepare_tile(constInfo, sched, info, state, stripe, rows, layout):
    """A6 ComputeDropOffset + GenIndexVec/GenMaskByIndexVec replay.

    Row order is the A6 arch92 order: within each batch,
    (n2, g, s1 row, s2 column), i.e. row = (n2*g + g_idx)*s1 + q_row.
    """
    if rows > 0:
        prefix = drop_batch_prefix(constInfo, sched, state.cursor, info.boIdx, layout)
        row_stride = (info.batchS2Len + 15) // 16
        q_row = info.s1oIdx * CUBE_BASEM + stripe * VECTOR_BASEM
        row = (info.n2oIdx * constInfo.gSize + info.goIdx) * info.batchS1Len + q_row
        s2_aligned = row_stride * 16
        # A6: maskOffset = bOffset+n2Offset+gOffset+s1Offset+s2Offset+offset,
        # dropMaskOffset = CeilDiv(maskOffset, 16).
        elem = pl.astype(
            prefix + row * s2_aligned + info.s2oIdx * CUBE_BASEN, pl.DT_UINT64
        )
        counter = (elem + state.offset + 15) // 16
        wide = pl.astype((rows - 1) * row_stride + 7 > 4294967295, pl.DT_INT64)
        if wide != 0:
            drop_wide_index_vf(state.idx, state.high, rows, row_stride)
            drop_gen_mask(
                state.bits,
                state.idx,
                state.high,
                1,
                rows,
                counter,
                state.seed,
                state.thresh,
            )
        else:
            drop_index_vf(state.idx, rows, pl.astype(row_stride, pl.DT_UINT32))
            drop_gen_mask(
                state.bits,
                state.idx,
                state.high,
                0,
                rows,
                counter,
                state.seed,
                state.thresh,
            )


@pl.vector_function
def drop_in_place_vf(data, bits, rows: pl.DT_INT64, inv_keep: pl.DT_FP32):
    """dP dropout: keep lane unchanged (times 1/keep), dropped lane zeroed."""
    full = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    none = vf.create_mask(pattern=pl.MaskPattern.ALLF, dtype=pl.DT_UINT8)
    zero = vf.full(0.0, full, dtype=pl.DT_FP32)
    for r in pl.range(0, rows):
        packed = vf.load_align(bits + r * 4, dist=pl.LoadDist.US)
        first, second = vf.interleave(packed, none, dtype=pl.DT_UINT16)
        v0 = vf.load_align(data, r * 128)
        v1 = vf.load_align(data, r * 128 + 64)
        v0 = vf.select(v0, zero, first)
        v1 = vf.select(v1, zero, second)
        v0 = vf.muls(v0, inv_keep, full)
        v1 = vf.muls(v1, inv_keep, full)
        vf.store_align(data + r * 128, v0, full)
        vf.store_align(data + r * 128 + 64, v1, full)


@pl.vector_function
def drop_p_cast_vf(nzp, prob, bits, rows: pl.DT_INT64, inv_keep: pl.DT_FP32):
    """P dropout fused into the 16-bit NZ cast (128 columns per row)."""
    full = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    full16 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=input_dtype)
    none = vf.create_mask(pattern=pl.MaskPattern.ALLF, dtype=pl.DT_UINT8)
    zero = vf.full(0.0, full, dtype=pl.DT_FP32)
    for r in pl.range(0, rows):
        even, odd = vf.load_align(prob, r * 128, dist=pl.LoadDist.DINTLV_B32)
        packed = vf.load_align(bits + r * 4, dist=pl.LoadDist.US)
        first, second = vf.interleave(packed, none, dtype=pl.DT_UINT16)
        even_mask, odd_mask = vf.de_interleave(first, second, dtype=pl.DT_FP32)
        even = vf.select(even, zero, even_mask)
        odd = vf.select(odd, zero, odd_mask)
        even = vf.muls(even, inv_keep, full)
        odd = vf.muls(odd, inv_keep, full)
        result = vf.astype(even, full16, dtype=input_dtype, layout=pl.CastLayout.ZERO)
        result = vf.astype(
            odd,
            full16,
            dtype=input_dtype,
            layout=pl.CastLayout.ONE,
            mode=pl.MergeMode.MERGING,
            dst=result,
        )
        vf.store_align(
            nzp,
            result,
            full16,
            data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY,
            block_stride=NZP_BLOCK_STRIDE,
            repeat_stride=NZP_REPEAT_STRIDE,
            post_update=True,
        )
