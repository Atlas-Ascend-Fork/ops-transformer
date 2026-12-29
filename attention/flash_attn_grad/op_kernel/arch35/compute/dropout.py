# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""FAG dropout mask addressing, tile preparation, and vector operations for arch35 FP16/BF16.

The vector operations follow ASC dropmask.h and dropout.h.
"""

import pypto_pro.language as pl

from fag_common import NZP_BLOCK_STRIDE, NZP_REPEAT_STRIDE
from memory import fag_mem as mem


def make_drop_buffers():
    # Philox, dS, P and the sink's dP transformation use the packed mask
    # on PIPE_V. The reserved UB interval has no MTE or FIX consumer.
    bits = pl.make_tile_group(
        type=pl.TileType(
            shape=[1, 256], dtype=pl.DT_UINT32, target_memory=pl.MemorySpace.Vec
        ),
        addrs=[mem.UB_DROP_BITS],
        depth=1,
    )
    # Narrow-head layouts have dedicated V-only storage for both index words.
    # Wider heads reuse the Y window for the high word.
    high_indices = pl.make_tile_group(
        type=pl.TileType(
            shape=[64, 8], dtype=pl.DT_UINT32, target_memory=pl.MemorySpace.Vec
        ),
        addrs=[mem.UB_DROP_HIGH_ADDR[d_align]],
        mutex_ids=mem.drop_index_mutex(template, d_align),
        depth=1,
    )
    indices = pl.make_tile_group(
        type=pl.TileType(
            shape=[64, 8], dtype=pl.DT_UINT32, target_memory=pl.MemorySpace.Vec
        ),
        addrs=[mem.drop_index_addr(template, d_align, dv_align)],
        mutex_ids=mem.drop_index_mutex(template, d_align),
        depth=1,
    )
    return pl.make_tuple(
        bits=bits.current(),
        highIndices=high_indices.current(),
        indices=indices.current(),
    )


@pl.vector_function
def drop_index_vf(indices, rows: pl.DT_INT64, stride: pl.DT_UINT32):
    """GenIndexAlign for an S2 base of 128 (eight 16-byte Philox counters per row)."""
    first_eight = vf.create_mask(pattern=pl.MaskPattern.VL8, dtype=pl.DT_UINT32)
    index = vf.arange(0, dtype=pl.DT_UINT32)
    for r in pl.range(0, rows):
        vf.store_align(indices, index, first_eight, 8, post_update=True)
        index = vf.adds(index, stride, first_eight)


@pl.vector_function
def drop_wide_index_vf(indices, high_indices, rows: pl.DT_INT64, stride: pl.DT_INT64):
    # Forward can restart Philox at each row when uint32 vector indices overflow.
    # FAG consumes separated Query rows, so retain both words of those relative indices.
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
    """GenMaskVF. Each group of 64 counters writes 4 * 256 packed predicate bits."""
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
    # GenMaskByIndexVecDn hoists the same seven round keys for all counter groups.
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
        # Use the unrolled rounds from GenMaskByIndexVecDn, then interleave the
        # results as in GenMaskVF for the row-major gradient mask.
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


def generate_tile_mask(buf, high, wide, rows, counter, threshold):
    key = buf.seed
    drop_philox_vf(
        buf.bits,
        buf.indices,
        high,
        wide,
        rows,
        pl.astype(key, pl.DT_UINT32),
        pl.astype(key // 4294967296, pl.DT_UINT32),
        pl.astype(counter, pl.DT_UINT32),
        pl.astype(counter // 4294967296, pl.DT_UINT32),
        pl.astype(threshold, pl.DT_UINT8),
    )


def prepare_drop_mask(
    buf,
    args,
    batch_prefix_aligned,
    kv_head,
    group,
    q_len,
    kv_len,
    q_row,
    kv_col,
    rows,
    task_id,
):
    """Replay GenFlashAttnDropMask using the forward row order and uint64 base counter."""
    if rows > 0:
        row_stride = (kv_len + 15) // 16
        row_step = row_stride
        offset = buf.offset
        row = (kv_head * args.groups + group) * q_len + q_row
        if args.s1g == 1 and args.groups > 1:
            # GenFlashAttnDropMask reads adjacent group heads at each Query position.
            row = kv_head * args.groups * q_len + q_row * args.groups + group
            row_step = args.groups * row_stride
        tile = batch_prefix_aligned // 16 + row * row_stride + kv_col // 16
        # Forward rounds the uint64 offset before adding the tile's counter offset.
        counter = (
            offset // 16
            + pl.astype(offset % 16 != 0, pl.DT_UINT64)
            + pl.astype(tile, pl.DT_UINT64)
        )
        wide = pl.astype((rows - 1) * row_step + 7 > 4294967295, pl.DT_INT64)
        if wide != 0:
            drop_wide_index_vf(buf.indices, buf.highIndices, rows, row_step)
            generate_tile_mask(buf, buf.highIndices, 1, rows, counter, args.threshold)
        else:
            # Ragged batches can change both initialized row count and stride.
            if (
                (layout == 1 and args.uniformTnd == 0)
                or q_len % 128 != 0
                or kv_len % 128 != 0
                or task_id == 0
                or args.hasUsedQ == 1
                or args.hasUsedK == 1
            ):
                drop_index_vf(buf.indices, rows, pl.astype(row_step, pl.DT_UINT32))
            # The literal selects a VF with no high-word load or wide branch.
            generate_tile_mask(buf, buf.indices, 0, rows, counter, args.threshold)


@pl.vector_function
def drop_in_place_vf(data, bits, rows: pl.DT_INT64, inv_keep: pl.DT_FP32):
    """CalculateDropoutVF for 128 columns per row."""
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
def drop_ds_cast_vf64(
    nzp,
    dp,
    prob,
    grad,
    bits,
    rows: pl.DT_INT64,
    cols: pl.DT_INT64,
    inv_keep: pl.DT_FP32,
):
    """ASC BroadcastSubMulDropoutVF64 with FAG's full-width NZ destination."""
    full = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    full16 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=input_dtype)
    valid = vf.update_mask(cols, dtype=pl.DT_FP32)
    zero = vf.full(0.0, full, dtype=pl.DT_FP32)
    for r in pl.range(0, rows):
        row_grad = vf.load_align(grad, r, dist=pl.LoadDist.BRC_B32)
        packed = vf.load_align(bits + r * 4, dist=pl.LoadDist.US)
        keep = vf.unpack(packed, part=pl.PackPart.LOWER)
        dp_row = vf.load_align(dp, r * 128)
        dp_row = vf.select(dp_row, zero, keep)
        dp_row = vf.muls(dp_row, inv_keep, full)
        ds = vf.sub(dp_row, row_grad, valid)
        prob_row = vf.load_align(prob, r * 128)
        ds = vf.mul(ds, prob_row, valid)
        # copy_ub2l1 transfers all 128 columns, including the zero high half.
        even, odd = vf.de_interleave(ds, zero)
        even16 = vf.astype(even, full16, dtype=input_dtype, layout=pl.CastLayout.ZERO)
        odd16 = vf.astype(odd, full16, dtype=input_dtype, layout=pl.CastLayout.ONE)
        result = vf.or_(even16, odd16, full16)
        vf.store_align(
            nzp,
            result,
            full16,
            data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY,
            block_stride=NZP_BLOCK_STRIDE,
            repeat_stride=NZP_REPEAT_STRIDE,
            post_update=True,
        )


@pl.vector_function
def drop_ds_cast_vf(
    nzp,
    dp,
    prob,
    grad,
    bits,
    rows: pl.DT_INT64,
    cols: pl.DT_INT64,
    inv_keep: pl.DT_FP32,
):
    """BroadcastSubMulDropoutVF128 followed by FAG's 16-bit ND2NZ conversion."""
    full = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    full16 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=input_dtype)
    none = vf.create_mask(pattern=pl.MaskPattern.ALLF, dtype=pl.DT_UINT8)
    valid_even = vf.update_mask((cols + 1) // 2, dtype=pl.DT_FP32)
    valid_odd = vf.update_mask(cols // 2, dtype=pl.DT_FP32)
    zero = vf.full(0.0, full, dtype=pl.DT_FP32)
    for r in pl.range(0, rows):
        row_grad = vf.load_align(grad, r, dist=pl.LoadDist.BRC_B32)
        packed = vf.load_align(bits + r * 4, dist=pl.LoadDist.US)
        first, second = vf.interleave(packed, none, dtype=pl.DT_UINT16)
        # Match the lane order of the NZ cast on load, as in Vec4. Each
        # DINTLV load fetches a complete row into its even and odd registers.
        keep_even, keep_odd = vf.de_interleave(first, second, dtype=pl.DT_FP32)
        even, odd = vf.load_align(dp, r * 128, dist=pl.LoadDist.DINTLV_B32)
        prob_even, prob_odd = vf.load_align(prob, r * 128, dist=pl.LoadDist.DINTLV_B32)
        even = vf.select(even, zero, keep_even)
        odd = vf.select(odd, zero, keep_odd)
        even = vf.muls(even, inv_keep, full)
        odd = vf.muls(odd, inv_keep, full)
        even = vf.sub(even, row_grad, valid_even)
        odd = vf.sub(odd, row_grad, valid_odd)
        even = vf.mul(even, prob_even, valid_even)
        odd = vf.mul(odd, prob_odd, valid_odd)
        even16 = vf.astype(even, full16, dtype=input_dtype, layout=pl.CastLayout.ZERO)
        odd16 = vf.astype(odd, full16, dtype=input_dtype, layout=pl.CastLayout.ONE)
        result = vf.or_(even16, odd16, full16)
        vf.store_align(
            nzp,
            result,
            full16,
            data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY,
            block_stride=NZP_BLOCK_STRIDE,
            repeat_stride=NZP_REPEAT_STRIDE,
            post_update=True,
        )


@pl.vector_function
def drop_p_cast_vf(nzp, prob, bits, rows: pl.DT_INT64, inv_keep: pl.DT_FP32):
    """CastDropoutTransdataDeconflictVFB16 for the rows copied to L1."""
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
        even16 = vf.astype(even, full16, dtype=input_dtype, layout=pl.CastLayout.ZERO)
        odd16 = vf.astype(odd, full16, dtype=input_dtype, layout=pl.CastLayout.ONE)
        result = vf.or_(even16, odd16, full16)
        vf.store_align(
            nzp,
            result,
            full16,
            data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY,
            block_stride=NZP_BLOCK_STRIDE,
            repeat_stride=NZP_REPEAT_STRIDE,
            post_update=True,
        )


def dropout_inputs(seed_tensor, offset_tensor, cuq, cuk, used_q, used_k, t):
    # ASC SupportTrans2BS2N2GD: when both totals reach B * max length,
    # every batch has the same stride. Keep the original TND Philox row order.
    uniform = pl.const(0, pl.DT_INT64)
    if layout == 1 and deter == 1 and (deter_family == 13 or deter_family == 18):
        if (
            t.sequsedQOptional + t.sequsedKvOptional == 0
            and t.planT1 == t.b * t.s1
            and t.planT2 == t.b * t.s2
            and t.s1 % 128 == 0
            and t.s2 % 128 == 0
        ):
            uniform = pl.const(1, pl.DT_INT64)
    return pl.make_tuple(
        uniformTnd=uniform,
        cuq=pl.make_tensor(cuq, [t.b + 1], [1], dtype=pl.DT_INT32),
        cuk=pl.make_tensor(cuk, [t.b + 1], [1], dtype=pl.DT_INT32),
        usedQ=pl.make_tensor(used_q, [t.b], [1], dtype=pl.DT_INT32),
        usedK=pl.make_tensor(used_k, [t.b], [1], dtype=pl.DT_INT32),
        hasUsedQ=t.sequsedQOptional,
        hasUsedK=t.sequsedKvOptional,
        n1=t.n1,
        groups=t.gSize,
        s1g=t.coefN2,  # 1 for BSND/TND, 0 for BNSD.
        s1=t.s1,
        s2=t.s2,
        seedTensor=pl.make_tensor(seed_tensor, [1], [1], dtype=pl.DT_UINT64),
        offsetTensor=pl.make_tensor(offset_tensor, [1], [1], dtype=pl.DT_UINT64),
        hasSeed=t.seedTensorOptional,
        hasOffset=t.offsetTensorOptional,
        threshold=t.keepProbUint8,
        keep=t.keepProb,
    )


def dropout_vector_state(args):
    if has_drop:
        buf = make_drop_buffers()
        cursor = pl.struct(
            "DropoutBatchPrefix",
            batch=pl.const(0, pl.DT_INT64),
            elements=pl.const(0, pl.DT_INT64),
        )
        seed = pl.const(0, pl.DT_UINT64)
        offset = pl.const(0, pl.DT_UINT64)
        if args.hasSeed == 1:
            seed = pl.getval(args.seedTensor, 0)
        if args.hasOffset == 1:
            offset = pl.getval(args.offsetTensor, 0)
        state = pl.make_tuple(
            bits=buf.bits,
            indices=buf.indices,
            highIndices=buf.highIndices,
            cursor=cursor,
            invKeep=1.0 / args.keep,
            seed=seed,
            offset=offset,
        )
    else:
        state = pl.make_tuple(bits=args, invKeep=1.0)
    return state


def dropout_batch_prefix(args, cursor, batch):
    # b1SSOffset / b1SSOffsetAlign in SetRunInfo. Reset on backward swizzle jumps.
    if (
        (layout == 0 or args.uniformTnd == 1)
        and args.hasUsedQ == 0
        and args.hasUsedK == 0
    ):
        stride = (args.s2 + 15) // 16 * 16
        return batch * args.n1 * args.s1 * stride
    if batch < cursor.batch:
        cursor.batch = 0
        cursor.elements = 0
    while cursor.batch < batch:
        b = cursor.batch
        q_len = args.s1
        k_len = args.s2
        if layout == 1:
            q_len = pl.astype(pl.getval(args.cuq, b + 1), pl.DT_INT64) - pl.getval(
                args.cuq, b
            )
            k_len = pl.astype(pl.getval(args.cuk, b + 1), pl.DT_INT64) - pl.getval(
                args.cuk, b
            )
        if args.hasUsedQ == 1:
            q_len = pl.astype(pl.getval(args.usedQ, b), pl.DT_INT64)
        if args.hasUsedK == 1:
            k_len = pl.astype(pl.getval(args.usedK, b), pl.DT_INT64)
        k_len = (k_len + 15) // 16 * 16
        cursor.elements = cursor.elements + args.n1 * q_len * k_len
        cursor.batch = b + 1
    return cursor.elements


def dropout_prepare_internal(args, buf, info, sub, task_id):
    if has_drop:
        if info.halfS1RealSize > 0:
            prefix = dropout_batch_prefix(args, buf.cursor, info.boIdx)
            prepare_drop_mask(
                buf,
                args,
                prefix,
                info.n2oIdx,
                info.goIdx,
                info.batchS1Len,
                info.batchS2Len,
                info.s1oIdx * 128 + sub * info.firstHalfS1RealSize,
                info.s2oIdx * 128,
                info.halfS1RealSize,
                task_id,
            )
