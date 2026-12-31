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
from fag_common import (
    DQ_STAGE_READY,
    DQ_STAGE_RELEASE,
    NZP_ROWS,
    VECTOR_BASEM,
    VECTOR_BASEN,
    VF_LANES,
    VF_LANES_F16,
)
from fag_mem import POST_ELEMS, PRE_CHUNK_ELEMS, FRONT_ROWS, PRE_STRIDE

# from attenmask import copy_in_atten_mask, muls_sel_simple_softmax_vf
from fag_vector_api import (
    broadcast_sub_mul_cast_vf,
    cast_p_vf,
    fill_zero_vf,
    muls_cast_vf,
    softmax_grad_front_row_full_1,
    softmax_grad_front_row_full_2,
    softmax_grad_front_row_full_3,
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
    muls_sel_softmax_sub_mul_scaled_vf,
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


def drain_dq_stage(constInfo, prev, stage, dq_output):
    """D192/Dv128（norm 档）AIV 排空 dQ 两跳槽（bisect-A1：仅 N128）。

    cube 侧每行块：wait RELEASE → fix(L0C→UB 槽) → set READY（首个 RELEASE
    由本核启动时预置配对）；本函数逐块 wait READY → UB→GM 原子写 →
    set RELEASE，1:1 FIFO。N64 两跳已在 bisect-A1 回退（507014）。
    """
    rowLoops = (prev.s1RealSize + 127) // 128
    for r in pl.range(0, rowLoops):
        rows = pl.min(prev.s1RealSize - r * 128, 128)
        pl.system.wait_cross_core(pipe=pl.PipeType.MTE3, event_id=DQ_STAGE_READY)
        pl.set_validshape(stage, [rows, 128])
        _emit_dq_store_vec(constInfo, prev, dq_output, stage, r, 0, 128)
        pl.system.set_cross_core(pipe=pl.PipeType.MTE3, event_id=DQ_STAGE_RELEASE)


def _emit_dq_store_vec(constInfo, prev, dq_output, src, row, dCol, width):
    if (
        template == 0
        and layout == 0
        and mask_mode == 0
        and swizzle in (0, 1)
        and d_align == 192
        and dv_align == 128
        and is_bn2_multiblk == 0
        and bn2_need_zero == 0
        and deter == 0
        and sink == 0
    ):
        # split dQ workspace chunk0: contiguous head-major [B,N1,S1,128]
        headQ = prev.n2oIdx * constInfo.gSize + prev.goIdx
        if constInfo.dqSingleWriter == 1:
            pl.store(
                dq_output,
                src,
                [prev.boIdx, headQ, prev.queryOffset + row * 128, 0],
                order=[2, 3],
                phase=pl.STPhase.Final,
                l2_cache_mode=pl.TStoreL2Hint.NormalPersistent,
            )
        elif constInfo.bn2DqFirstWrite == 1:
            if prev.dqFirst == 1:
                pl.store(
                    dq_output,
                    src,
                    [prev.boIdx, headQ, prev.queryOffset + row * 128, 0],
                    order=[2, 3],
                    phase=pl.STPhase.Final,
                    l2_cache_mode=pl.TStoreL2Hint.NormalPersistent,
                )
            else:
                pl.store(
                    dq_output,
                    src,
                    [prev.boIdx, headQ, prev.queryOffset + row * 128, 0],
                    order=[2, 3],
                    atomic=pl.AtomicType.AtomicAdd,
                    phase=pl.STPhase.Final,
                    l2_cache_mode=pl.TStoreL2Hint.NormalPersistent,
                )
        else:
            pl.store(
                dq_output,
                src,
                [prev.boIdx, headQ, prev.queryOffset + row * 128, 0],
                order=[2, 3],
                atomic=pl.AtomicType.AtomicAdd,
                phase=pl.STPhase.Final,
                l2_cache_mode=pl.TStoreL2Hint.NormalPersistent,
            )
        return
    if constInfo.dqSingleWriter == 1:
        pl.store(
            dq_output,
            src,
            [prev.idx0Q, prev.queryOffset + row * 128, prev.idx2Q, dCol],
            order=[1, 3],
            phase=pl.STPhase.Final,
        )
    elif constInfo.bn2DqFirstWrite == 1:
        if prev.dqFirst == 1:
            pl.store(
                dq_output,
                src,
                [prev.idx0Q, prev.queryOffset + row * 128, prev.idx2Q, dCol],
                order=[1, 3],
                phase=pl.STPhase.Final,
            )
        else:
            pl.store(
                dq_output,
                src,
                [prev.idx0Q, prev.queryOffset + row * 128, prev.idx2Q, dCol],
                order=[1, 3],
                atomic=pl.AtomicType.AtomicAdd,
                phase=pl.STPhase.Final,
            )
    else:
        pl.store(
            dq_output,
            src,
            [prev.idx0Q, prev.queryOffset + row * 128, prev.idx2Q, dCol],
            order=[1, 3],
            atomic=pl.AtomicType.AtomicAdd,
            phase=pl.STPhase.Final,
        )


def drain_dq_stage_row(constInfo, prev, stage, dq_output, rr):
    rows = pl.min(prev.s1RealSize - rr * 128, 128)
    pl.system.wait_cross_core(pipe=pl.PipeType.MTE3, event_id=DQ_STAGE_READY)
    pl.set_validshape(stage, [rows, 128])
    _emit_dq_store_vec(constInfo, prev, dq_output, stage, rr, 0, 128)
    pl.system.set_cross_core(pipe=pl.PipeType.MTE3, event_id=DQ_STAGE_RELEASE)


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
    elif constInfo.dvSize <= 384:
        softmax_grad_front_row_full_3(
            sfmg_ub,
            y_ub,
            dy_ub,
            rows,
            runInfo.rowShift,
            pre_stride,
            constInfo.dvSize,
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


def process_vec2_fast(
    constInfo, halfS1, s2Real, mm2_ub, lse_ub, mask_ub, mm1_ub, sfmg_ub
):
    muls_sel_softmax_sub_mul_vf(
        mm2_ub,
        mm1_ub,
        lse_ub,
        sfmg_ub,
        mask_ub,
        constInfo.scaleValue,
        halfS1,
        s2Real,
    )


def process_vec2_scaled(
    constInfo, halfS1, s2Real, mm2_ub, lse_ub, mask_ub, mm1_ub, sfmg_ub
):
    muls_sel_softmax_sub_mul_scaled_vf(
        mm2_ub,
        mm1_ub,
        lse_ub,
        sfmg_ub,
        mask_ub,
        constInfo.scaleValue,
        halfS1,
        s2Real,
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
    if (
        template == 0
        and layout == 0
        and mask_mode == 0
        and swizzle in (0, 1)
        and d_align == 192
        and dv_align == 128
        and is_bn2_multiblk == 0
        and bn2_need_zero == 0
        and deter == 0
        and sink == 0
    ):
        for _ in pl.range(0, nFull):
            pl.store(
                tensor_ws, zt, [0, off], l2_cache_mode=pl.TStoreL2Hint.NormalPersistent
            )
            off = off + chunk
        nTail = (rem + chunk - 1) // chunk
        for _ in pl.range(0, nTail):
            pl.set_validshape(zt, [1, rem])
            pl.store(
                tensor_ws, zt, [0, off], l2_cache_mode=pl.TStoreL2Hint.NormalPersistent
            )
    else:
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
    zeroDv,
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
    # BN2 multiblk 宽D档（bn2DkvFirstWrite）首plain覆写每个dk dv ws段
    # 同样无需预清零 dv_direct=1时 dv直写输出
    if constInfo.directDkv == 0 and constInfo.bn2DkvFirstWrite == 0:
        process_pre(tensor_dk, zt, dkvRowStart * dQ, dkvNElems)
        if zeroDv:
            process_pre(tensor_dv, zt, dkvRowStart * dV, dvNElems)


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
        pl.load(ft, tensor_ws, [0, off], l2_cache_mode=pl.TLoadL2Hint.NotAllocClean)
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
        pl.load(ft, tensor_ws, [0, off], l2_cache_mode=pl.TLoadL2Hint.NotAllocClean)
        muls_cast_vf(ht, ft, scale, nsegsTail)
        pl.store(tensor_out, ht, [0, off])


def process_post_task(
    ws4d,
    out4d,
    f32_ub,
    f16_ub,
    scale,
    rows,
    cols,
    idx0,
    rowOff,
    idx2,
    wsSel=0,
    wsIdx0=0,
    wsIdx2=0,
):
    """BN2流水post：本task的fp32 ws段->muls->cast->16-bit

    wsSel==1:ws4d is the per-core slot view addressed by
    [core, row, 0, col];out4d keeps the full output index.
    """
    if wsSel == 1:
        loadIdx = [wsIdx0, rowOff, wsIdx2]
    else:
        loadIdx = [idx0, rowOff, idx2]
    for rowBlk in pl.range(0, (rows + 63) // 64):
        r = pl.min(rows - rowBlk * 64, 64)
        for colBlk in pl.range(0, (cols + 127) // 128):
            w = pl.min(cols - colBlk * 128, 128)
            ft = f32_ub.next()
            ht = f16_ub.next()
            pl.set_validshape(ft, [r, w])
            pl.set_validshape(ht, [r, w])
            pl.load(
                ft,
                ws4d,
                [
                    loadIdx[0],
                    loadIdx[1] + rowBlk * 64,
                    loadIdx[2],
                    colBlk * 128,
                ],
                order=[1, 3],
            )
            muls_cast_vf(ht, ft, scale, r)
            pl.store(
                out4d,
                ht,
                [idx0, rowOff + rowBlk * 64, idx2, colBlk * 128],
                order=[1, 3],
            )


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
    rows,
    s2Real,
):
    """Accumulate this task's dsink contribution into the AIV private acc row.

    In-order vector ops on a single AIV keep the sum reproducible; the shared
    slots row is written once per launch by process_sink_flush (no UB AtomicAdd,
    whose completion order is not guaranteed on 960DT).
    """
    if rows <= 0:
        return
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
    constInfo, tensor_slots, tensor_dsink, acc_ub, row_ub, aiv_count, core_idx, core_num
):
    """Per-core column-segment reduce over the per-AIV dsink slot rows.

    Each core reduces its own [core_idx*seg, (core_idx+1)*seg] columns; the
    per-column add order over slots stays ascending, so results are identical
    to the old AIV0-serial reduce.
    """
    n1Size = constInfo.n1Size
    seg = (n1Size + core_num - 1) // core_num
    colLo = core_idx * seg
    colHi = pl.min(colLo + seg, n1Size)
    nSegs = (pl.max(colHi - colLo, 0) + VF_LANES - 1) // VF_LANES
    for s in pl.range(0, nSegs):
        base = colLo + s * VF_LANES
        w = pl.min(VF_LANES, colHi - base)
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


def process_post_dq_split(
    constInfo,
    c0_tensor,
    c1_tensor,
    out_tensor,
    f0_32,
    f1_32,
    h0_16,
    h1_16,
    scale,
    cBlockIdx,
    coreNum,
):
    """Split dQ workspace -> muls(scale) -> out (layout0 BSND/BNSD)."""
    bSize = constInfo.bSize
    heads = constInfo.n2Size * constInfo.gSize
    s1Size = constInfo.s1Size
    rowStep = 128
    chunksPerHead = (s1Size + rowStep - 1) // rowStep
    totalChunks = bSize * heads * chunksPerHead
    cStart = totalChunks * cBlockIdx // coreNum
    cEnd = totalChunks * (cBlockIdx + 1) // coreNum
    for ci in pl.range(cStart, cEnd):
        hIdx = ci // chunksPerHead
        sBlk = ci - hIdx * chunksPerHead
        b = hIdx // heads
        head = hIdx - b * heads
        s0 = sBlk * rowStep
        rows = pl.min(rowStep, s1Size - s0)
        idx0 = b * constInfo.coefB0Q + head * constInfo.coefN0
        idx2 = head * constInfo.coefN2
        ft0 = f0_32.next()
        ft1 = f1_32.next()
        ht0 = h0_16.next()
        ht1 = h1_16.next()
        pl.set_validshape(ft0, [rows, 128])
        pl.set_validshape(ft1, [rows, 64])
        pl.set_validshape(ht0, [rows, 128])
        pl.set_validshape(ht1, [rows, 64])
        pl.load(
            ft0,
            c0_tensor,
            [b, head, s0, 0],
            order=[2, 3],
            l2_cache_mode=pl.TLoadL2Hint.NotAllocClean,
        )
        pl.load(
            ft1,
            c1_tensor,
            [b, head, s0, 0],
            order=[2, 3],
            l2_cache_mode=pl.TLoadL2Hint.NotAllocClean,
        )
        muls_cast_vf(ht0, ft0, scale, rows)
        nseg1 = (rows * 64 + 127) // 128
        muls_cast_vf(ht1, ft1, scale, nseg1)
        pl.store(out_tensor, ht0, [idx0, s0, idx2, 0], order=[1, 3])
        pl.store(out_tensor, ht1, [idx0, s0, idx2, 128], order=[1, 3])
