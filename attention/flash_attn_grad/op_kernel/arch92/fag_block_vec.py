# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""arch92 V1, masked LSE softmax, dS/P cast, and compact-gradient pre/post."""

import pypto_pro.language as pl
from fag_common import NZP_ROWS, VECTOR_BASEM, VECTOR_BASEN, VF_LANES, VF_LANES_F16
from fag_mem import POST_ELEMS, PRE_CHUNK_ELEMS, FRONT_ROWS, PRE_STRIDE

# from attenmask import copy_in_atten_mask, muls_sel_simple_softmax_vf
from fag_vector_api import (
    broadcast_sub_mul_cast_vf,
    cast_p_vf,
    fill_zero_vf,
    fill_zero16_vf,
    muls_cast_vf,
    softmax_grad_front_row_full_1,
    softmax_grad_front_row_full_2,
    softmax_grad_front_row_full_6,
    dsink_partial_vf,
    dsink_reduce_add_vf,
    dsink_acc_add_vf,
    dsink_flush_seg_vf,
)
from attenmask import (
    copy_in_atten_mask,
    muls_sel_simple_softmax_vf,
    muls_sel_softmax_sub_mul_vf,
)


def copy_ub2l1(l1_tile, nzp_ub, row_offset, rows, cols):
    """Insert one 64-row NZ+1 stripe at row offsets 0/64/128/192.

    The single AIV owns all four stripes. Only valid task rows enter MM345.
    """
    # The copy view uses compact=0: Rows=65 preserves the VF column pitch
    # independently of the valid tail height. Copy complete 16-element blocks.
    pl.set_validshape(nzp_ub, [rows, (cols + 15) // 16 * 16])
    pl.insert(l1_tile, nzp_ub, [row_offset, 0])
    pl.set_validshape(nzp_ub, [NZP_ROWS, VECTOR_BASEN])


def process_vec1(
    constInfo,
    runInfo,
    subIdx,
    tensor_y,
    tensor_dy,
    y_ub,
    dy_ub,
    sfmg_ub,
    rowStride,
    sfmg_gm,
    sfmg_at,
    sfmg_order,
):
    """Full-Dv sfmg: one VF pass per row block, one store per row.

    Matches AscendC MySoftmaxGradFrontCast: y/dy are loaded once for the
    whole Dv row, the VF folds 128-column chunks in registers, and only the
    final ReduceSum result is written to GM.
    """
    rows = runInfo.halfS1RealSize
    if rows <= 0:
        return
    pre_stride = PRE_STRIDE[rowStride]
    pl.set_validshape(y_ub, [rows, constInfo.dvSize])
    pl.set_validshape(dy_ub, [rows, constInfo.dvSize])
    pl.load(
        y_ub,
        tensor_y,
        [runInfo.idx0Q, runInfo.loadBase, runInfo.idx2Q, 0],
        order=[1, 3],
    )
    pl.load(
        dy_ub,
        tensor_dy,
        [runInfo.idx0Q, runInfo.loadBase, runInfo.idx2Q, 0],
        order=[1, 3],
    )
    pl.set_validshape(sfmg_ub, [rows, 1])
    if dv_align <= 128:
        softmax_grad_front_row_full_1(
            sfmg_ub,
            y_ub,
            dy_ub,
            rows,
            runInfo.rowShift,
            pre_stride,
            constInfo.dvSize,
        )
    elif dv_align <= 256:
        softmax_grad_front_row_full_2(
            sfmg_ub,
            y_ub,
            dy_ub,
            rows,
            runInfo.rowShift,
            pre_stride,
            pl.min(constInfo.dvSize, 128),
            pl.max(constInfo.dvSize - 128, 0),
        )
    else:
        softmax_grad_front_row_full_6(
            sfmg_ub,
            y_ub,
            dy_ub,
            rows,
            runInfo.rowShift,
            pre_stride,
            constInfo.dvSize,
        )
    pl.store(sfmg_gm, sfmg_ub, sfmg_at, order=sfmg_order)


def prefetch_vec2(
    constInfo, runInfo, subIdx, gm, lse_ub, sfmg_ub, mask_ub, mask_pre_ub
):
    """Prefetch next stripe into its own dS/stats/P slot before waiting for MM12."""
    headQ = runInfo.n2oIdx * constInfo.gSize + runInfo.goIdx
    row = runInfo.queryOffset + subIdx * VECTOR_BASEM
    pl.set_validshape(lse_ub, [runInfo.halfS1RealSize, 1])
    if layout == 1 and constInfo.tndVariable == 1:
        # Variable TND lse/sfmg are [N1,T1] and queryOffset is the global token.
        rowT = runInfo.queryOffset + subIdx * VECTOR_BASEM
        pl.set_validshape(sfmg_ub, [runInfo.halfS1RealSize, 1])
        pl.load(lse_ub, gm.tensor_lse, [headQ, rowT], order=[1, 0])
        pl.load(sfmg_ub, gm.tensor_sfmg_tnd, [headQ, rowT, 0], order=[1, 2])
    else:
        pl.set_validshape(sfmg_ub, [runInfo.halfS1RealSize, 1])
        if layout == 1:
            # Equal-length TND keeps the Phase-1 lse token-major read.
            rowT = runInfo.boIdx * constInfo.s1Size + row
            pl.load(lse_ub, gm.tensor_lse, [headQ, rowT], order=[1, 0])
        else:
            pl.load(lse_ub, gm.tensor_lse, [runInfo.boIdx, headQ, row, 0], order=[2, 3])
        pl.load(sfmg_ub, gm.tensor_sfmg, [runInfo.boIdx, headQ, row, 0], order=[2, 3])
    if mask_mode != 0:
        copy_in_atten_mask(
            constInfo, runInfo, subIdx, gm.tensor_mask, mask_ub, mask_pre_ub
        )


# def process_vec2(constInfo, runInfo, subIdx, tensor_lse, mm2_ub, lse_ub, tensor_mask, mask_ub, mask_pre_ub):
#     muls_sel_simple_softmax_vf(mm2_ub, lse_ub, mask_ub, constInfo.scaleValue,
#                              runInfo.halfS1RealSize, 0, runInfo.s2RealSize)
def process_vec2(
    constInfo,
    runInfo,
    subIdx,
    tensor_lse,
    mm2_ub,
    lse_ub,
    tensor_mask,
    mask_ub,
    mask_pre_ub,
    mm1_ub,
    sfmg_ub,
):
    # srcN must stay the real s2: muls_sel zeroes [s2Real, 128), which is what
    # makes the padded matmul extents (s2RealSizeP8) numerically lossless.
    muls_sel_softmax_sub_mul_vf(
        mm2_ub,
        mm1_ub,
        lse_ub,
        sfmg_ub,
        mask_ub,
        constInfo.scaleValue,
        runInfo.halfS1RealSize,
        runInfo.s2RealSize,
    )


def process_front_tnd(
    constInfo, gm, buf, cu_q_tensor, cu_kv_tensor, cBlockIdx, coreNum, v1w
):
    """Token-major SFMG precompute for variable TND.

    The compact TND token space is flat [T, n1] (T = total tokens = t1Size):
    consecutive tokens are contiguous in GM even across batch boundaries, so
    chunk it directly into (head, FRONT_ROWS window) jobs with no per-batch
    walk or cu reads. Mirrors AscendC's flat Pre tiling (DoSoftmaxGrad):
    job count n1*ceil(T/fr) <= the per-batch sum (ceil is subadditive), and
    every chunk except the tail is a full fr-row VF. The computed row set and
    the [head, token] write layout are identical to the per-batch walk.
    """
    heads = constInfo.n1Size
    infos = make_run_infos()
    info = infos[0]
    fr = FRONT_ROWS[v1w]
    totalT = constInfo.t1Size
    nChunks = (totalT + fr - 1) // fr
    totalJobs = nChunks * heads
    jobStart = totalJobs * cBlockIdx // coreNum
    jobEnd = totalJobs * (cBlockIdx + 1) // coreNum
    for j in pl.range(jobStart, jobEnd):
        h = j // nChunks
        c = j - h * nChunks
        start = c * fr
        rows = pl.min(fr, totalT - start)
        info.idx0Q = 0
        info.idx2Q = h
        info.loadBase = start
        info.rowShift = 0
        info.s1RealSize = rows
        info.halfS1RealSize = rows
        info.s2RealSize = 0
        sfmg = buf.sfmg.next()
        pl.set_validshape(sfmg, [rows, 1])
        process_vec1(
            constInfo,
            info,
            0,
            gm.tensor_y,
            gm.tensor_dy,
            buf.y.next(),
            buf.dy.next(),
            sfmg,
            v1w,
            gm.tensor_sfmg_tnd,
            [h, start, 0],
            [1, 2],
        )


def process_front_arch92(constInfo, gm, buf, infos, firstRow, endRow, v1w):
    """Consume metadata's row interval in canonical [B,N,S1] order for SFMG.

    Variable TND computes V1 per task in the main vector loop, so the max-S
    pre-front mapping is skipped entirely for that path.
    """
    if layout == 1 and constInfo.tndVariable == 1:
        return
    heads = constInfo.n2Size * constInfo.gSize
    info = infos[0]
    fr = FRONT_ROWS[v1w]
    job = firstRow
    while job < endRow:
        head = (job // constInfo.s1Size) % heads
        batch = job // (constInfo.s1Size * heads)
        row = job % constInfo.s1Size
        info.idx0Q = batch * constInfo.coefB0Q + head * constInfo.coefN0
        info.idx2Q = head * constInfo.coefN2
        info.halfS1RealSize = pl.min(pl.min(fr, constInfo.s1Size - row), endRow - job)
        # Full-Dv front loads directly from the row base; no shifted window.
        info.loadBase = row
        info.rowShift = 0
        sfmg = buf.sfmg.next()
        pl.set_validshape(sfmg, [info.halfS1RealSize, 1])
        process_vec1(
            constInfo,
            info,
            0,
            gm.tensor_y,
            gm.tensor_dy,
            buf.y.next(),
            buf.dy.next(),
            sfmg,
            v1w,
            gm.tensor_sfmg,
            [batch, head, row, 0],
            [2, 3],
        )
        job = job + info.halfS1RealSize


def process_pre(tensor_ws, zt, elemStart, nElems):
    """把一段连续 GM 清零，按一维元素切。

    tensor_ws 是 [1, totalElems] 的扁平视图（B*S*N*D 紧凑）。本核负责
    [elemStart, elemStart+nElems)。UB 按 PRE_CHUNK_ELEMS 切 full tile；尾块用
    trip count 0/1 的第二个 pl.range。
    PyPTO tile 必须是二维，故写成 [1, N]，语义仍是一维元素。
    zt 已由调用方填零，本函数只 store。dtype 跟 zt / tensor_ws（fp32 ws
    或 16-bit out）。
    """
    chunk = PRE_CHUNK_ELEMS[d_align]
    nFull = nElems // chunk
    rem = nElems - nFull * chunk
    off = elemStart
    pl.set_validshape(zt, [1, chunk])
    for _ in pl.range(0, nFull):
        pl.store(tensor_ws, zt, [0, off])
        off = off + chunk
    nTail = (rem + chunk - 1) // chunk
    for _ in pl.range(0, nTail):
        pl.set_validshape(zt, [1, rem])
        pl.store(tensor_ws, zt, [0, off])


def process_pre_arch92(
    constInfo,
    tensor_dq,
    tensor_dk,
    tensor_dv,
    dQ,
    dV,
    zt,
    dqRowStart,
    dqRowEnd,
    dkvRowStart,
    dkvRowEnd,
):
    """Initialize the compact row intervals supplied by arch92 metadata."""
    dqNElems = (dqRowEnd - dqRowStart) * dQ
    dkvNElems = (dkvRowEnd - dkvRowStart) * dQ
    dvNElems = (dkvRowEnd - dkvRowStart) * dV
    preElems = pl.min(
        PRE_CHUNK_ELEMS[d_align], pl.max(dqNElems, pl.max(dkvNElems, dvNElems))
    )
    pl.set_validshape(zt, [1, PRE_CHUNK_ELEMS[d_align]])
    fill_zero_vf(zt, (preElems + VF_LANES - 1) // VF_LANES)
    # Single-writer dense dQ (s2Outer==1, mask0, no seqused) overwrites every
    # element, so its fp32 workspace needs no zero fill.
    if constInfo.directDq == 0:
        process_pre(tensor_dq, zt, dqRowStart * dQ, dqNElems)
    # Single-writer MHA dense (s1Outer==1) writes dK/dV with a Final overwrite,
    # so their fp32 workspace does not need an initial zero pass.
    if constInfo.directDkv == 0:
        process_pre(tensor_dk, zt, dkvRowStart * dQ, dkvNElems)
        process_pre(tensor_dv, zt, dkvRowStart * dV, dvNElems)


def _kvpad_bnsd_bulk(dst_ub2d, src, dst, b, n, s0, rows, d):
    """Copy one (b,n) BNSD stripe: source [s,d] contiguous -> dest [s,n,d].

    The destination row stride is n2*d, so use a 2-D tile [rows,d] and map the
    tile dims to (s,d) on both sides. This replaces the old one-copy-per-row
    scalar loop that dominated every BNSD case with S2 % 8 != 0.
    """
    chunk_rows = PRE_CHUNK_ELEMS[d_align] * 2 // d_align
    nChunks = (rows + chunk_rows - 1) // chunk_rows
    done = pl.astype(0, pl.DT_INT64)
    for _ in pl.range(0, nChunks):
        r = pl.min(chunk_rows, rows - done)
        pl.set_validshape(dst_ub2d, [r, d])
        pl.load(dst_ub2d, src, [b, n, s0 + done, 0], order=[2, 3])
        pl.store(dst, dst_ub2d, [b, s0 + done, n, 0], order=[1, 3])
        done = done + r


def _kvpad_flat_copy(dst_ub, src, dst, src_off, dst_off, n_elems, chunk):
    """Copy n_elems of 16-bit data between flat 1-D views in `chunk` tiles."""
    n_full = n_elems // chunk
    for i in pl.range(0, n_full):
        pl.set_validshape(dst_ub, [1, chunk])
        pl.load(dst_ub, src, [0, src_off + i * chunk])
        pl.store(dst, dst_ub, [0, dst_off + i * chunk])
    rem = n_elems - n_full * chunk
    if rem > 0:
        pl.set_validshape(dst_ub, [1, rem])
        pl.load(dst_ub, src, [0, src_off + n_full * chunk])
        pl.store(dst, dst_ub, [0, dst_off + n_full * chunk])


def _kvpad_zero_store(dst_ub, dst, dst_off, n_elems, chunk):
    """Store an already-zeroed UB tile to n_elems flat elements."""
    n_full = n_elems // chunk
    for i in pl.range(0, n_full):
        pl.set_validshape(dst_ub, [1, chunk])
        pl.store(dst, dst_ub, [0, dst_off + i * chunk])
    rem = n_elems - n_full * chunk
    if rem > 0:
        pl.set_validshape(dst_ub, [1, rem])
        pl.store(dst, dst_ub, [0, dst_off + n_full * chunk])


def process_kvpad_pre_arch92(
    constInfo, gm, copy_ub, copy_ub2d, dkvRowStart, dkvRowEnd, cBlockIdx, cu_kv_tensor
):
    """Copy user K/V into [B,S2pad,N2,D] when the S2 tail needs 8-alignment.

    NZ C0 is 8 elements for 16-bit, so a last S2 block whose real size
    (S2 % 128) is not a multiple of 8 would issue unaligned load/matmul
    extents. Padding each batch tail to ceil8(S2) makes every extent aligned.
    dS/P padding columns are already zeroed by muls_sel, so MM3's accumulation
    over [s2Real, s2RealP8) contributes nothing.
    """
    if constInfo.needKvPad == 0:
        return

    s2 = constInfo.s2Size
    s2pad = constInfo.s2pad
    n2 = constInfo.n2Size
    dQ = constInfo.dSize
    dV = constInfo.dvSize
    chunk = PRE_CHUNK_ELEMS[d_align] * 2
    rowsPerBatch = s2 * n2

    if layout == 1 and constInfo.tndVariable == 1:
        # Packed TND K/V is [T2, N2, D] token-major: a token's N2*D block is
        # contiguous in both the source and the padded [B,S2pad,N2,D] dest.
        # Multi-slot tiers (d_align != 256) copy a whole batch segment in one
        # bulk DMA, replacing one tiny copy per token with a few large MTE2
        # transfers. The single-slot K tier (d_align == 256) keeps the per-token
        # loop, which is the validated form there.
        tokens = constInfo.t2Size
        tokStart = tokens * cBlockIdx // constInfo.coreNum
        tokEnd = tokens * (cBlockIdx + 1) // constInfo.coreNum
        b = 0
        if d_align == 256:
            nTokens = tokEnd - tokStart
            kTok = n2 * dQ
            vTok = n2 * dV
            for i in pl.range(0, nTokens):
                token = tokStart + i
                while token >= pl.getval(cu_kv_tensor, b + 1):
                    b = b + 1
                s = token - pl.getval(cu_kv_tensor, b)
                srcRow = token * n2
                dstRow = (b * s2pad + s) * n2
                _kvpad_flat_copy(
                    copy_ub,
                    gm.tensor_k_flat,
                    gm.tensor_kpad_flat,
                    srcRow * dQ,
                    dstRow * dQ,
                    kTok,
                    chunk,
                )
                _kvpad_flat_copy(
                    copy_ub,
                    gm.tensor_v_flat,
                    gm.tensor_vpad_flat,
                    srcRow * dV,
                    dstRow * dV,
                    vTok,
                    chunk,
                )
        else:
            kRow = n2 * dQ
            vRow = n2 * dV
            cur = tokStart
            while cur < tokEnd:
                while cur >= pl.getval(cu_kv_tensor, b + 1):
                    b = b + 1
                segEnd = pl.min(
                    tokEnd, pl.astype(pl.getval(cu_kv_tensor, b + 1), pl.DT_INT64)
                )
                segTokens = segEnd - cur
                s = cur - pl.getval(cu_kv_tensor, b)
                srcRow = cur * n2
                dstRow = (b * s2pad + s) * n2
                _kvpad_flat_copy(
                    copy_ub,
                    gm.tensor_k_flat,
                    gm.tensor_kpad_flat,
                    srcRow * dQ,
                    dstRow * dQ,
                    segTokens * kRow,
                    chunk,
                )
                _kvpad_flat_copy(
                    copy_ub,
                    gm.tensor_v_flat,
                    gm.tensor_vpad_flat,
                    srcRow * dV,
                    dstRow * dV,
                    segTokens * vRow,
                    chunk,
                )
                cur = segEnd
        # Tail zero is sharded over all cores: core 0 alone walking all B
        # batches in a dependent scalar loop cost ~0.5us per batch.
        bLo = constInfo.bSize * cBlockIdx // constInfo.coreNum
        bHi = constInfo.bSize * (cBlockIdx + 1) // constInfo.coreNum
        fill_zero16_vf(copy_ub, (chunk + VF_LANES_F16 - 1) // VF_LANES_F16)
        for bb in pl.range(bLo, bHi):
            sq = pl.getval(cu_kv_tensor, bb + 1) - pl.getval(cu_kv_tensor, bb)
            padEnd = (sq + 7) // 8 * 8
            padRows = padEnd - sq
            if padRows > 0:
                _kvpad_zero_store(
                    copy_ub,
                    gm.tensor_kpad_flat,
                    (bb * s2pad + sq) * n2 * dQ,
                    padRows * n2 * dQ,
                    chunk,
                )
                _kvpad_zero_store(
                    copy_ub,
                    gm.tensor_vpad_flat,
                    (bb * s2pad + sq) * n2 * dV,
                    padRows * n2 * dV,
                    chunk,
                )
        return

    if constInfo.coefN2 == 1:
        # BSND flat order is b -> s -> n, matching the destination inside a batch.
        for b in pl.range(0, constInfo.bSize):
            lo = pl.max(dkvRowStart - b * rowsPerBatch, 0)
            hi = pl.min(dkvRowEnd - b * rowsPerBatch, rowsPerBatch)
            if hi > lo:
                src_q = (b * rowsPerBatch + lo) * dQ
                dst_q = (b * s2pad * n2 + lo) * dQ
                _kvpad_flat_copy(
                    copy_ub,
                    gm.tensor_k_flat,
                    gm.tensor_kpad_flat,
                    src_q,
                    dst_q,
                    (hi - lo) * dQ,
                    chunk,
                )
                src_v = (b * rowsPerBatch + lo) * dV
                dst_v = (b * s2pad * n2 + lo) * dV
                _kvpad_flat_copy(
                    copy_ub,
                    gm.tensor_v_flat,
                    gm.tensor_vpad_flat,
                    src_v,
                    dst_v,
                    (hi - lo) * dV,
                    chunk,
                )
    else:
        # BNSD source is [b, n, s, d]; per (b,n) the s rows are contiguous.
        # Copy the whole stripe with a 2-D tile into [b, s2pad, n, d] instead of
        # issuing one tiny copy per (token, head) row.
        for bb in pl.range(0, constInfo.bSize):
            for nn in pl.range(0, n2):
                base = (bb * n2 + nn) * s2
                lo = pl.max(dkvRowStart - base, 0)
                hi = pl.min(dkvRowEnd - base, s2)
                if hi > lo:
                    _kvpad_bnsd_bulk(
                        copy_ub2d,
                        gm.tensor_k_bnsd,
                        gm.tensor_kpad,
                        bb,
                        nn,
                        lo,
                        hi - lo,
                        dQ,
                    )
                    _kvpad_bnsd_bulk(
                        copy_ub2d,
                        gm.tensor_v_bnsd,
                        gm.tensor_vpad,
                        bb,
                        nn,
                        lo,
                        hi - lo,
                        dV,
                    )

    if cBlockIdx == 0:
        padRows = s2pad - s2
        if padRows > 0:
            fill_zero16_vf(copy_ub, (chunk + VF_LANES_F16 - 1) // VF_LANES_F16)
            nk = padRows * n2 * dQ
            nv = padRows * n2 * dV
            for b in pl.range(0, constInfo.bSize):
                _kvpad_zero_store(
                    copy_ub, gm.tensor_kpad_flat, (b * s2pad + s2) * n2 * dQ, nk, chunk
                )
                _kvpad_zero_store(
                    copy_ub, gm.tensor_vpad_flat, (b * s2pad + s2) * n2 * dV, nv, chunk
                )


def process_post(tensor_ws, tensor_out, f32_ub, f16_ub, scale, elemStart, nElems):
    """fp32 workspace -> muls(scale) -> cast 16-bit，按一维元素切。

    本核 [elemStart, elemStart+nElems)。full tile 的 VF 段数是编译期常量；
    尾块用 trip count 0/1 的第二个 pl.range。
    """
    chunk = POST_ELEMS[d_align]
    nFull = nElems // chunk
    rem = nElems - nFull * chunk
    nsegsFull = chunk // VECTOR_BASEN
    off = elemStart
    for _ in pl.range(0, nFull):
        ft = f32_ub.next()
        ht = f16_ub.next()
        pl.set_validshape(ft, [1, chunk])
        pl.set_validshape(ht, [1, chunk])
        pl.load(ft, tensor_ws, [0, off])
        muls_cast_vf(ht, ft, scale, nsegsFull)
        pl.store(tensor_out, ht, [0, off])
        off = off + chunk
    nTail = (rem + chunk - 1) // chunk
    nsegsTail = (rem + VECTOR_BASEN - 1) // VECTOR_BASEN
    for _ in pl.range(0, nTail):
        ft = f32_ub.next()
        ht = f16_ub.next()
        pl.set_validshape(ft, [1, rem])
        pl.set_validshape(ht, [1, rem])
        pl.load(ft, tensor_ws, [0, off])
        muls_cast_vf(ht, ft, scale, nsegsTail)
        pl.store(tensor_out, ht, [0, off])


def process_sink_partial(
    constInfo,
    runInfo,
    p_ub,
    ds_ub,
    sfmg_ub,
    lse_ub,
    sink_part_ub,
    sink_val,
    sink_acc_ub,
):
    """Accumulate this task's dsink contribution into the AIV private acc row.

    In-order vector ops on a single AIV keep the sum reproducible; the shared
    slots row is written once per launch by process_sink_flush (no UB AtomicAdd,
    whose completion order is not guaranteed on 960DT).
    """
    rows = runInfo.halfS1RealSize
    if rows <= 0:
        return
    s2Real = runInfo.s2RealSize
    if s2Real <= 0:
        return
    headQ = runInfo.n2oIdx * constInfo.gSize + runInfo.goIdx
    loopTimes = (s2Real + VF_LANES - 1) // VF_LANES - 1
    tailCols = s2Real - loopTimes * VF_LANES
    dsink_partial_vf(
        sink_part_ub, p_ub, ds_ub, sfmg_ub, lse_ub, sink_val, rows, loopTimes, tailCols
    )
    pl.set_validshape(sink_part_ub, [1, VECTOR_BASEN])
    dsink_acc_add_vf(sink_acc_ub, sink_part_ub, headQ)


def process_sink_acc_zero(constInfo, sink_acc_ub):
    """Zero this AIV's private dsink accumulator before the main loop."""
    pl.set_validshape(sink_acc_ub, [1, VECTOR_BASEN])
    fill_zero_vf(sink_acc_ub, (constInfo.n1Size + VF_LANES - 1) // VF_LANES)


def process_sink_flush(constInfo, tensor_slots, aiv_idx, sink_acc_ub, sink_seg_ub):
    """Fixed-order flush: private acc row -> slots row, 64-lane segments.

    Every (aiv, headQ) slot is written exactly once per launch, so no
    AtomicAdd remains anywhere in the dsink path.

    Each segment is first copied to a UB base-0 buffer: pl.store with a
    narrow validshape transfers from lane 0, so storing the wide acc
    directly misplaces its tail chunk (case_439 dsink rel=0.67).
    """
    n1Size = constInfo.n1Size
    nsegs = (n1Size + VF_LANES - 1) // VF_LANES
    for s in pl.range(0, nsegs):
        base = s * VF_LANES
        w = pl.min(VF_LANES, n1Size - base)
        dsink_flush_seg_vf(sink_seg_ub, sink_acc_ub, base)
        pl.set_validshape(sink_seg_ub, [1, w])
        pl.store(tensor_slots, sink_seg_ub, [0, aiv_idx * n1Size + base])


def process_sink_reduce(
    constInfo, tensor_slots, tensor_dsink, acc_ub, row_ub, aiv_count
):
    """AIV0 reduces the per-AIV dsink rows in fixed order.

    Every GM<->UB transfer stays within a single 64-lane segment with an
    explicit offset. A flat transfer wider than one VF lane group misplaces
    its tail chunk on 960DT: with n1Size=79 the heads>=64 read back the
    head 0..14 values (case_439 B104 N79 48x32 D15 dsink rel=0.67).
    """
    n1Size = constInfo.n1Size
    nSegs = (n1Size + VF_LANES - 1) // VF_LANES
    for s in pl.range(0, nSegs):
        base = s * VF_LANES
        w = pl.min(VF_LANES, n1Size - base)
        pl.set_validshape(acc_ub, [1, w])
        pl.load(acc_ub, tensor_slots, [0, base])
        for r in pl.range(1, aiv_count):
            pl.set_validshape(row_ub, [1, w])
            pl.load(row_ub, tensor_slots, [0, r * n1Size + base])
            dsink_reduce_add_vf(acc_ub, row_ub, 1)
        pl.set_validshape(acc_ub, [1, w])
        pl.store(tensor_dsink, acc_ub, [0, base])


def process_sink_zero(tensor_slots, constInfo, zt, aiv_idx):
    """Clear this AIV's dsink slot row before the main-loop atomicAdds."""
    fill_zero_vf(zt, (constInfo.n1Size + VF_LANES - 1) // VF_LANES)
    process_pre(tensor_slots, zt, aiv_idx * constInfo.n1Size, constInfo.n1Size)
