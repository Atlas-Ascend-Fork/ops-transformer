# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""arch92: MM12 emits 64-row stripes; MM345 consumes the complete 256-row task.
D 轴分档:64/128/192/256 四档整头常驻 L1;768 档(256 < D <= 768)整头进不了
512KB L1,只驻留一个 ``D_WIN``=256 列的窗，五个 matmul 阶段都按窗从 GM 重装。
"""

import pypto_pro.language as pl
from fag_common import (
    D_FULL_LOAD_MAX,
    D_STEP,
    D_WIN,
    DQ_STAGE_READY,
    DQ_STAGE_RELEASE,
    L0C_DVRES_EQ_ENABLE,
    VECTOR_BASEM,
)


def iterate_mm12(constInfo, info, gm, buf, stripe, mm1, mm2, taskSlot, runAhead):
    """Native IterateMmQKAndDyV: one 64-row QK/DyV pair per call.

    runAhead 且 d_align<=128: Q/dO 走 run-ahead(显式 slot,见 prefetch_qdo),
    不转 Q 环;否则(确定性档 / d_align>128)保持原 just-in-time 转环行为。
    K 常驻:同列连续 task 的 K 已在 L1,免转环免重装(256/768 档保持原行为)。
    """
    useRA = runAhead and d_align <= 128
    if stripe == 0:
        if not useRA:
            buf.q_l1.next()
            buf.do_l1.next()
        if d_align > 192 or info.loadKV == 1:
            buf.k_l1.next()
            buf.k_l1_n.next()
        if not useRA:
            buf.q_lo.next()
            buf.q_hi.next()
            buf.do_lo.next()
            buf.do_hi.next()
    pair = next_shared_acc(buf)
    rows = pl.min(info.s1RealSize - stripe * VECTOR_BASEM, VECTOR_BASEM)
    iterate_mm_qk(
        constInfo, info, gm, buf, stripe, rows, pair.qk, mm2, taskSlot, runAhead
    )
    iterate_mm_dyv(
        constInfo, info, gm, buf, stripe, rows, pair.dxv, mm1, taskSlot, runAhead
    )


def load_kv_win_zn(dst, info, winOff, full):
    """768 档 MM12 的 B 侧:K/V 的一个 D 窗,ZN 视图 [D, S2]。
    装载用真实s2行数。
    """
    pl.load(
        dst,
        full,
        [info.idx0KV, info.keyOffset, info.idx2KV, winOff],
        order=[3, 1],
    )


def load_k_win_nz(dst, gm, info, winOff):
    """768 档 MM3 的 B 侧:K 的一个 D 窗,NZ 视图 [S2, D]。"""
    pl.load(
        dst,
        gm.tensor_k_nt,
        [info.idx0KV, info.keyOffset, info.idx2KV, winOff],
        order=[1, 3],
    )


def iterate_mm_qk(
    constInfo, info, gm, buf, stripe, rows, at, result, taskSlot, runAhead
):
    """MM2: Q @ K^T, followed by this stripe's L0C-to-UB transfer."""
    if d_align > D_FULL_LOAD_MAX:
        mm12_win(
            constInfo,
            info,
            buf,
            stripe,
            rows,
            at,
            result,
            buf.q_st.current(),
            buf.k_l1.current(),
            gm.tensor_q,
            gm.tensor_k,
            constInfo.dSize,
        )
        return
    if runAhead and d_align <= 128:
        # run-ahead:Q 已由 prefetch_qdo 预取进 L1 的 slot(taskSlot),只读不装。
        q = buf.q_l1[taskSlot]
        k = buf.k_l1.current()
        if stripe == 0:
            pl.set_validshape(k, [constInfo.dSize, info.s2RealSize])
            # K 常驻:K 已在 L1 时跳过 GM->L1 重装。
            if info.loadKV == 1:
                pl.load(
                    k,
                    gm.tensor_k,
                    [info.idx0KV, info.keyOffset, info.idx2KV, 0],
                    order=[3, 1],
                )
        if d_align <= 64:
            la = buf.left_narrow
            ra = buf.right_tall
        elif d_align == 192 and dv_align == 128:
            la = buf.left_mm12
            ra = buf.right
        else:
            la = buf.left
            ra = buf.right
        mm12_stripe(
            constInfo,
            q,
            k,
            la,
            ra,
            at,
            result,
            stripe,
            rows,
            info.s2RealSizeP8,
            constInfo.dSize,
        )
        return
    q = buf.q_l1.current()
    q_lo = buf.q_lo.current()
    q_hi = buf.q_hi.current()
    k = buf.k_l1.current()
    if stripe == 0:
        pl.set_validshape(k, [constInfo.dSize, info.s2RealSize])
        # K 常驻:K 已在 L1 时跳过 GM->L1 重装(256/768 档保持原行为)。
        if d_align > 192 or info.loadKV == 1:
            pl.load(
                k,
                gm.tensor_k,
                [info.idx0KV, info.keyOffset, info.idx2KV, 0],
                order=[3, 1],
            )
        # Q 分两段 128 行装入 lo/hi alias（NZ 高半 +4096B），matmul 仍读完整 256 行。
        rowsLo = pl.min(2 * VECTOR_BASEM, info.s1RealSize)
        pl.set_validshape(q_lo, [rowsLo, constInfo.dSize])
        pl.load(
            q_lo,
            gm.tensor_q,
            [info.idx0Q, info.queryOffset, info.idx2Q, 0],
            order=[1, 3],
        )
    elif stripe == 2:
        rowsHi = pl.min(2 * VECTOR_BASEM, info.s1RealSize - 2 * VECTOR_BASEM)
        if rowsHi > 0:
            pl.set_validshape(q_hi, [rowsHi, constInfo.dSize])
            pl.load(
                q_hi,
                gm.tensor_q,
                [info.idx0Q, info.queryOffset + 2 * VECTOR_BASEM, info.idx2Q, 0],
                order=[1, 3],
            )
    if d_align <= 64:
        la = buf.left_narrow
        ra = buf.right_tall
    elif d_align == 192 and dv_align == 128:
        la = buf.left_mm12
        ra = buf.right
    else:
        la = buf.left
        ra = buf.right
    mm12_stripe(
        constInfo,
        q,
        k,
        la,
        ra,
        at,
        result,
        stripe,
        rows,
        info.s2RealSizeP8,
        constInfo.dSize,
    )


def iterate_mm_dyv(
    constInfo, info, gm, buf, stripe, rows, at, result, taskSlot, runAhead
):
    """MM1: dO @ V^T, followed by this stripe's L0C-to-UB transfer."""
    if d_align > D_FULL_LOAD_MAX:
        mm12_win(
            constInfo,
            info,
            buf,
            stripe,
            rows,
            at,
            result,
            buf.do_st.current(),
            buf.v_l1.current(),
            gm.tensor_dy,
            gm.tensor_v,
            constInfo.dvSize,
        )
        return
    if runAhead and d_align <= 128:
        # run-ahead:dO 已由 prefetch_qdo 预取进 L1 的 slot(taskSlot),只读不装。
        dy = buf.do_l1[taskSlot]
        v = buf.v_l1.current()
        if stripe == 0:
            # MM2 precedes MM1; the full-load path reloads V once per task,
            # except when the previous task owns the same KV block (dkvAcc==1):
            # the V slot still holds identical data (cachedVOffset-style skip).
            if info.dkvAcc != 1:
                pl.set_validshape(v, [constInfo.dvSize, info.s2RealSize])
                pl.load(
                    v,
                    gm.tensor_v,
                    [info.idx0KV, info.keyOffset, info.idx2KV, 0],
                    order=[3, 1],
                )
        if d_align <= 64:
            la = buf.left_narrow
            ra = buf.right_tall
        elif d_align == 192 and dv_align == 128:
            la = buf.left_mm12
            ra = buf.right
        else:
            la = buf.left
            ra = buf.right
        mm12_stripe(
            constInfo,
            dy,
            v,
            la,
            ra,
            at,
            result,
            stripe,
            rows,
            info.s2RealSizeP8,
            constInfo.dvSize,
        )
        return
    dy = buf.do_l1.current()
    dy_lo = buf.do_lo.current()
    dy_hi = buf.do_hi.current()
    v = buf.v_l1.current()
    if stripe == 0:
        # MM2 precedes MM1; the full-load path reloads V once per task, except
        # when the previous task owns the same KV block (dkvAcc==1): the V
        # slot still holds identical data (cachedVOffset-style skip).
        if info.dkvAcc != 1:
            pl.set_validshape(v, [constInfo.dvSize, info.s2RealSize])
            pl.load(
                v,
                gm.tensor_v,
                [info.idx0KV, info.keyOffset, info.idx2KV, 0],
                order=[3, 1],
            )
        # dY 同样分 band0/band2 两段 128 行装入。
        rowsLo = pl.min(2 * VECTOR_BASEM, info.s1RealSize)
        pl.set_validshape(dy_lo, [rowsLo, constInfo.dvSize])
        pl.load(
            dy_lo,
            gm.tensor_dy,
            [info.idx0Q, info.queryOffset, info.idx2Q, 0],
            order=[1, 3],
        )
    elif stripe == 2:
        rowsHi = pl.min(2 * VECTOR_BASEM, info.s1RealSize - 2 * VECTOR_BASEM)
        if rowsHi > 0:
            pl.set_validshape(dy_hi, [rowsHi, constInfo.dvSize])
            pl.load(
                dy_hi,
                gm.tensor_dy,
                [info.idx0Q, info.queryOffset + 2 * VECTOR_BASEM, info.idx2Q, 0],
                order=[1, 3],
            )
    if d_align <= 64:
        la = buf.left_narrow
        ra = buf.right_tall
    elif d_align == 192 and dv_align == 128:
        la = buf.left_mm12
        ra = buf.right
    else:
        la = buf.left
        ra = buf.right
    mm12_stripe(
        constInfo,
        dy,
        v,
        la,
        ra,
        at,
        result,
        stripe,
        rows,
        info.s2RealSizeP8,
        constInfo.dvSize,
    )


# def load_mm12_rows(dst, src, info, stripe, dim):
#     """Native CopyGmToL1: fill up to 128 rows in the whole-task NZ matrix.

#     Requires a6 L1 subviews that preserve the parent's NZ column pitch
#     (ceil16(s1RealSize) * 16 elements), including for a short last panel.
#     This extension is assumed available; public subview docs only cover UB.
#     Do not replace this with an independently packed 128-row tile or shrink
#     the parent's valid shape: MM12 and MM45 both address the full NZ matrix.
#     """
#     row = stripe * VECTOR_BASEM
#     rows = pl.min(info.s1RealSize - row, 2 * VECTOR_BASEM)
#     panel = dst[row:row + rows, 0:dim]
#     pl.load(panel, src, [info.idx0Q, info.queryOffset + row, info.idx2Q, 0], order=[1, 3])


def mm12_stripe(
    constInfo, srcL, srcR, left, right, at, result, stripe, rows, s2Real, dim
):
    """One QK (or DyV) 64-row stripe: L1 -> L0A/L0B moves + one MMAD.

    B-hoist: d<=128 且 dv<=128（QK/DyV 的 B 侧都只有一块）时,stripe0 已把
    K/V 装进 L0B,同 task 的后续 stripe 复用该槽免重装;rt=right.next() 仍每
    chunk 递进,保住与 MM345 共用的槽位平价。其余档保持逐 stripe 转装。
    """
    pl.set_validshape(at, [rows, s2Real])
    # Match the old arch92 K split: balanced chunks, aligned to 32B.
    kLoops = (dim + 127) // 128
    kStep = ((dim + kLoops - 1) // kLoops + 15) // 16 * 16
    # B-hoist: QK/DyV 的 B 侧(K/V)各只有一块时,stripe0 装入后同 task 的
    # 后续 stripe 复用 L0B 槽免重装(256/768 档或宽尾块保持原行为)。
    hoistB = (constInfo.dSize + 127) // 128 == 1 and (
        constInfo.dvSize + 127
    ) // 128 == 1
    for chunk in pl.range(0, kLoops):
        off = chunk * kStep
        width = pl.min(dim - off, kStep)
        lt = left.next()
        rt = right.next()
        pl.set_validshape(lt, [rows, width])
        pl.set_validshape(rt, [width, s2Real])
        pl.move(lt, srcL, [stripe * VECTOR_BASEM, off])
        if stripe == 0 or not hoistB:
            pl.move(rt, srcR, [off, 0])
        mm12_mmad(at, lt, rt, chunk, kLoops)
    pl.move(
        result,
        at,
        acc_to_vec_mode=pl.AccToVecMode.SingleModeVec0,
        phase=pl.STPhase.Final,
    )


def prefetch_qdo(constInfo, info, gm, buf, slot):
    """d128 档 run-ahead:下一 task 的 Q/dO 预取进 L1 的显式 slot。

    每槽 Q/dO 各 256 行(物理宽 128):lo alias 装 0..128 行,hi alias 装
    128..256 行(NZ 高半 +4096B)。调用点在 MM345(prev) 之后、本迭代结束
    前:slot 此刻正被 MM5(prev) 读取,MTE1 顺序保证本预取的写在其后。
    """
    q_lo = buf.q_lo[slot]
    q_hi = buf.q_hi[slot]
    do_lo = buf.do_lo[slot]
    do_hi = buf.do_hi[slot]
    rowsLo = pl.min(2 * VECTOR_BASEM, info.s1RealSize)
    pl.set_validshape(q_lo, [rowsLo, constInfo.dSize])
    pl.set_validshape(do_lo, [rowsLo, constInfo.dvSize])
    pl.load(
        q_lo,
        gm.tensor_q,
        [info.idx0Q, info.queryOffset, info.idx2Q, 0],
        order=[1, 3],
    )
    pl.load(
        do_lo,
        gm.tensor_dy,
        [info.idx0Q, info.queryOffset, info.idx2Q, 0],
        order=[1, 3],
    )
    rowsHi = pl.min(2 * VECTOR_BASEM, info.s1RealSize - 2 * VECTOR_BASEM)
    if rowsHi > 0:
        pl.set_validshape(q_hi, [rowsHi, constInfo.dSize])
        pl.set_validshape(do_hi, [rowsHi, constInfo.dvSize])
        pl.load(
            q_hi,
            gm.tensor_q,
            [info.idx0Q, info.queryOffset + 2 * VECTOR_BASEM, info.idx2Q, 0],
            order=[1, 3],
        )
        pl.load(
            do_hi,
            gm.tensor_dy,
            [info.idx0Q, info.queryOffset + 2 * VECTOR_BASEM, info.idx2Q, 0],
            order=[1, 3],
        )


def mm12_win(
    constInfo, info, buf, stripe, rows, at, result, srcA, srcB, aGm, bFull, dim
):
    """768 档 MM12:D 按 D_WIN 窗重装 L1,窗内 D_STEP 块累加到同一个 L0C。
    ``srcA`` stripe别名(声明128行、仅本stripe行有效,见 fag_buffers.make_q_stripe_l1),
    所以 A 侧的 move 从窗内列偏移 ``localOff`` 取，行偏移恒为 0。
    装载extent用真实s2行数;MM/L0B的N侧维持s2RealSizeP8,
    尾列陈旧值只进被丢弃的S尾列(muls_sel清零)
    """
    s2Real = info.s2RealSizeP8
    rowOff = info.queryOffset + stripe * VECTOR_BASEM
    pl.set_validshape(at, [rows, s2Real])
    kLoops = (dim + D_STEP - 1) // D_STEP
    for chunk in pl.range(0, kLoops):
        colOff = chunk * D_STEP
        width = pl.min(dim - colOff, D_STEP)
        localOff = (chunk % 2) * D_STEP
        if chunk % 2 == 0:
            winOff = (chunk // 2) * D_WIN
            winW = pl.min(dim - winOff, D_WIN)
            pl.set_validshape(srcA, [rows, winW])
            pl.load(
                srcA,
                aGm,
                [info.idx0Q, rowOff, info.idx2Q, winOff],
                order=[1, 3],
            )
            pl.set_validshape(srcB, [winW, info.s2RealSize])
            load_kv_win_zn(srcB, info, winOff, bFull)
        lt = buf.left.next()
        rt = buf.right.next()
        pl.set_validshape(lt, [rows, width])
        pl.set_validshape(rt, [width, s2Real])
        pl.move(lt, srcA, [0, localOff])
        pl.move(rt, srcB, [localOff, 0])
        mm12_mmad(at, lt, rt, chunk, kLoops)
    pl.move(
        result,
        at,
        acc_to_vec_mode=pl.AccToVecMode.SingleModeVec0,
        phase=pl.STPhase.Final,
    )


def mm12_mmad(at, lt, rt, chunk, kLoops):
    """MM12 的一块 K:首块开新累加，末块收 Final,其余 Partial 续累。"""
    if chunk == kLoops - 1:
        if chunk == 0:
            pl.matmul(at, lt, rt, phase=pl.AccPhase.Final)
        else:
            pl.matmul_acc(at, at, lt, rt, phase=pl.AccPhase.Final)
    else:
        if chunk == 0:
            pl.matmul(at, lt, rt, phase=pl.AccPhase.Partial)
        else:
            pl.matmul_acc(at, at, lt, rt, phase=pl.AccPhase.Partial)


def iterate_mm_dsk(constInfo, info, gm, buf, previous, dq_output, wsSel=0, wsIdx0=0):
    """MM3: two 128-row microtiles, then atomic FP32 workspace writes."""
    kt = buf.k_l1_n.current()
    if previous != 0:
        kt = buf.k_l1_n.previous()
    ds = buf.ds_l1.current()
    if d_align > D_FULL_LOAD_MAX:
        for win in pl.range(0, (constInfo.dSize + D_WIN - 1) // D_WIN):
            winOff = win * D_WIN
            winW = pl.min(constInfo.dSize - winOff, D_WIN)
            pl.set_validshape(kt, [info.s2RealSize, winW])
            load_k_win_nz(kt, gm, info, winOff)
            mm_dsk_body(
                constInfo, info, gm, buf, kt, ds, winW, winOff, dq_output, wsSel, wsIdx0
            )
        return
    pl.set_validshape(kt, [info.s2RealSize, constInfo.dSize])
    # Old K reuse ends at D=192. At D=256 the single K slot was just (re)loaded
    # by the current task's MM12(stripe 0); when that block equals this task's
    # KV block (kReuse==1) the slot already holds the right K, skip the reload.
    if d_align > 192 and info.kReuse != 1:
        pl.load(
            kt,
            gm.tensor_k_nt,
            [info.idx0KV, info.keyOffset, info.idx2KV, 0],
            order=[1, 3],
        )
    mm_dsk_body(
        constInfo, info, gm, buf, kt, ds, constInfo.dSize, 0, dq_output, wsSel, wsIdx0
    )


def mm_dsk_body(
    constInfo, info, gm, buf, kt, ds, dim, colBase, dq_output, wsSel=0, wsIdx0=0
):
    """MM3 的一段 D 列：读 kt 的第 0..dim 列,atomicAdd 到 GM 的 colBase 起。
    IterateMmDsK balances N within its L1 block, rather than taking a fixed
    128-column prefix (D=192 is 96+96).
    D192/Dv128 常驻档改走 acc 段的 N128/N64 两视图（切分对齐物理视图）。
    """
    if d_align == 192 and dv_align == 128:
        at0 = buf.acc.current()
        at1 = buf.acc_n64.current()
        # 尾块宽度按 dim 运行期钳制：本档唯一调用点 dim=dSize∈(128,192]，
        # dSize<192 时固定 64 宽会写穿 dq 工作区行宽（溢入下一 (b,s1,n1) 行）。
        nTail = pl.max(pl.min(64, dim - 128), 0)
        for row in pl.range(0, (info.s1RealSize + 127) // 128):
            rows = pl.min(info.s1RealSize - row * 128, 128)
            pl.set_validshape(at1, [rows, nTail])
            lt = buf.left_wide.next()
            pl.set_validshape(lt, [rows, info.s2RealSize])
            pl.move(lt, ds, [row * 128, 0])
            # chunk 0: N=128
            rt = buf.right.next()
            pl.set_validshape(rt, [info.s2RealSize, 128])
            pl.set_validshape(at0, [rows, 128])
            pl.move(rt, kt, [0, 0])
            pl.matmul(at0, lt, rt, phase=pl.AccPhase.Final)
            if deter == 0:
                # Phase 2d 两跳（norm 档）：fix(L0C→UB 槽) 快速释放 acc 槽给
                # 下一 task 的 MMAD；AIV 用空闲 MTE3 排空槽→GM 原子写
                # （DQ_STAGE_READY/RELEASE 交接，见 run_vector_arch92 的
                # 预置/逐行排空）。deter 档无排空方，保持 acc→GM 直写。
                stage_ub = buf.dq_stage.current()
                pl.system.wait_cross_core(
                    pipe=pl.PipeType.FIX, event_id=DQ_STAGE_RELEASE
                )
                pl.move(
                    stage_ub,
                    at0,
                    acc_to_vec_mode=pl.AccToVecMode.SingleModeVec0,
                    phase=pl.STPhase.Final,
                )
                pl.system.set_cross_core(pipe=pl.PipeType.FIX, event_id=DQ_STAGE_READY)
            else:
                _store_dq_chunk(
                    constInfo, info, gm, dq_output, at0, row, colBase, wsSel, wsIdx0
                )
            # chunk 1: N<=64（nTail==0 整块跳过）。bisect-A1：回退两跳，
            # 保持 acc→GM 直写（两跳仅 N128；N64 版在 512x512 门挂 507014）。
            if nTail > 0:
                rt = buf.right.next()
                pl.set_validshape(rt, [info.s2RealSize, nTail])
                pl.set_validshape(at1, [rows, nTail])
                pl.move(rt, kt, [0, 128])
                pl.matmul(at1, lt, rt, phase=pl.AccPhase.Final)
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
                    headQ = info.n2oIdx * constInfo.gSize + info.goIdx
                    if constInfo.dqSingleWriter == 1:
                        pl.store(
                            gm.tensor_dq_ws_c1,
                            at1,
                            [info.boIdx, headQ, info.queryOffset + row * 128, 0],
                            order=[2, 3],
                            phase=pl.STPhase.Final,
                            l2_cache_mode=pl.TStoreL2Hint.NormalLastVictim,
                        )
                    elif constInfo.bn2DqFirstWrite == 1:
                        if info.dqFirst == 1:
                            pl.store(
                                gm.tensor_dq_ws_c1,
                                at1,
                                [info.boIdx, headQ, info.queryOffset + row * 128, 0],
                                order=[2, 3],
                                phase=pl.STPhase.Final,
                                l2_cache_mode=pl.TStoreL2Hint.NormalLastVictim,
                            )
                        else:
                            pl.store(
                                gm.tensor_dq_ws_c1,
                                at1,
                                [info.boIdx, headQ, info.queryOffset + row * 128, 0],
                                order=[2, 3],
                                atomic=pl.AtomicType.AtomicAdd,
                                phase=pl.STPhase.Final,
                                l2_cache_mode=pl.TStoreL2Hint.NormalLastVictim,
                            )
                    else:
                        pl.store(
                            gm.tensor_dq_ws_c1,
                            at1,
                            [info.boIdx, headQ, info.queryOffset + row * 128, 0],
                            order=[2, 3],
                            atomic=pl.AtomicType.AtomicAdd,
                            phase=pl.STPhase.Final,
                        )
                else:
                    _store_dq_chunk(
                        constInfo,
                        info,
                        gm,
                        dq_output,
                        at1,
                        row,
                        colBase + 128,
                        wsSel,
                        wsIdx0,
                    )
        return
    nLoops = (dim + 127) // 128
    nStep = ((dim + nLoops - 1) // nLoops + 15) // 16 * 16
    for row in pl.range(0, (info.s1RealSize + 127) // 128):
        rows = pl.min(info.s1RealSize - row * 128, 128)
        for chunk in pl.range(0, nLoops):
            off = chunk * nStep
            width = pl.min(dim - off, nStep)
            lt = buf.left.next()
            # 64 档 K 的 NZ 视图只有 64 宽,B 侧走同址窄别名。
            # B-hoist: d<=128(nLoops==1)时 K^T 与行块无关,row0 next() 装一次,
            # row1 current() 复用同槽免重装;d>128 保持逐块轮转原行为。
            fresh = nLoops > 1 or row == 0
            if d_align <= 64:
                if fresh:
                    rt = buf.right_short.next()
                else:
                    rt = buf.right_short.current()
            else:
                if fresh:
                    rt = buf.right.next()
                else:
                    rt = buf.right.current()
            shared = next_shared_acc(buf)
            at = shared.acc
            pl.set_validshape(lt, [rows, info.s2RealSize])
            pl.set_validshape(rt, [info.s2RealSize, width])
            pl.set_validshape(at, [rows, width])
            pl.move(lt, ds, [row * 128, 0])
            if fresh:
                pl.move(rt, kt, [0, off])
            pl.matmul(at, lt, rt, phase=pl.AccPhase.Final)
            _store_dq_chunk(
                constInfo, info, gm, dq_output, at, row, colBase + off, wsSel, wsIdx0
            )


def _store_dq_chunk(constInfo, info, gm, dq_output, at, row, dCol, wsSel=0, wsIdx0=0):
    """MM3 一段 N 列的出口：单写者直写，否则 atomicAdd 进 dq 工作区。"""
    if wsSel == 1:
        idx = [wsIdx0, info.queryOffset + row * 128, 0, dCol]
    else:
        idx = [info.idx0Q, info.queryOffset + row * 128, info.idx2Q, dCol]
    if constInfo.dqSingleWriter == 1:
        # s2Outer==1: this task owns the dQ slice exclusively.
        pl.store(
            dq_output,
            at,
            idx,
            order=[1, 3],
            phase=pl.STPhase.Final,
        )
    elif constInfo.bn2DqFirstWrite == 1:
        # BN2 multi dense: first S2Outer overwrites, later ones add.
        if info.dqFirst == 1:
            pl.store(
                dq_output,
                at,
                idx,
                order=[1, 3],
                phase=pl.STPhase.Final,
            )
        else:
            pl.store(
                dq_output,
                at,
                idx,
                order=[1, 3],
                atomic=pl.AtomicType.AtomicAdd,
                phase=pl.STPhase.Final,
            )
    else:
        pl.store(
            dq_output,
            at,
            idx,
            order=[1, 3],
            atomic=pl.AtomicType.AtomicAdd,
            phase=pl.STPhase.Final,
        )


def next_shared_acc(buf):
    # Advance all alias cursors together, including MM3/MM4/MM5 allocations.
    return pl.make_tuple(
        acc=buf.acc.next(), qk=buf.acc_qk.next(), dxv=buf.acc_dxv.next()
    )


def mm4_resident_d192dv128(constInfo, info, gm, buf, srcL, srcR, wsSel=0, wsIdx0=0):
    """D192/Dv128 常驻 dK：N 128+64 两视图跨任务续积，flushDkv 时整段 FIX。

    对齐 david isDkvL0CResidentForD192Dv128 / arch35 _mm_n128_64：
    - 累加器固定在 dK 专属 96K 段的两个紧凑视图（+0 的 N128、+64K 的 N64），
      不再每任务 L0C<->GM 往返；
    - init 由 dkvAcc==0 决定、flush 由 flushDkv 决定（判据来自 kv_block_same，
      GQA+mask 下不提前 flush）；
    - K 微块循环里 lt 每 row 装一次、两 chunk 共享，rt 每 (row,chunk) 装；
    - flush：两段紧凑视图分别 FIX（N128@col0 + N64@col128，形状全部
      与现有 store 一致；flush 每 KV 块仅一次）。
    """
    rowLoops = (info.s1RealSize + 127) // 128
    mReal = info.s2RealSize
    at0 = buf.dk_acc.current()
    at1 = buf.dk_n64.current()
    # 尾块宽度运行期按 dSize 钳制（arch35 _mm_n128_64 口径）：d_align=192 覆盖
    # 128 < dSize <= 192，dSize<192 时尾列不足 64，固定宽会 MMAD 读越界列且
    # flush 写穿 dk 工作区行宽（溢入下一 (b,s2,n2) 行）。
    nTail = pl.max(pl.min(64, constInfo.dSize - 128), 0)
    for row in pl.range(0, rowLoops):
        rows = pl.min(info.s1RealSize - row * 128, 128)
        lt = buf.left_wide.next()
        pl.set_validshape(lt, [mReal, rows])
        pl.move(lt, srcL, [0, row * 128])
        # chunk 0: N=128（D192 档恒有 128 列）
        rt = buf.right.next()
        pl.set_validshape(rt, [rows, 128])
        pl.set_validshape(at0, [mReal, 128])
        pl.move(rt, srcR, [row * 128, 0])
        if row == 0 and info.dkvAcc == 0:
            if row == rowLoops - 1 and info.flushDkv != 0:
                pl.matmul(at0, lt, rt, phase=pl.AccPhase.Final)
            else:
                pl.matmul(at0, lt, rt, phase=pl.AccPhase.Partial)
        else:
            if row == rowLoops - 1 and info.flushDkv != 0:
                pl.matmul_acc(at0, at0, lt, rt, phase=pl.AccPhase.Final)
            else:
                pl.matmul_acc(at0, at0, lt, rt, phase=pl.AccPhase.Partial)
        # chunk 1: N<=64（dSize<192 时按实际尾宽收缩，nTail==0 则整块跳过）
        if nTail > 0:
            rt = buf.right.next()
            pl.set_validshape(rt, [rows, nTail])
            pl.set_validshape(at1, [mReal, nTail])
            pl.move(rt, srcR, [row * 128, 128])
            if row == 0 and info.dkvAcc == 0:
                if row == rowLoops - 1 and info.flushDkv != 0:
                    pl.matmul(at1, lt, rt, phase=pl.AccPhase.Final)
                else:
                    pl.matmul(at1, lt, rt, phase=pl.AccPhase.Partial)
            else:
                if row == rowLoops - 1 and info.flushDkv != 0:
                    pl.matmul_acc(at1, at1, lt, rt, phase=pl.AccPhase.Final)
                else:
                    pl.matmul_acc(at1, at1, lt, rt, phase=pl.AccPhase.Partial)
    if info.flushDkv != 0:
        # 出口恒按两段紧凑视图 FIX（≤128 列/≤64KB，与现有 store 形状一致，
        # 不引入 192 宽全宽 FIX 的先例；flush 每 KV 块仅一次，代价可忽略）。
        # 尾 M 时 MMAD 每段按 ceil16(M) 紧致排布，两段各自读出。
        plainStore = info.directDkv == 1 or constInfo.bn2DkvFirstWrite == 1
        if wsSel == 1:
            idx0 = [wsIdx0, info.keyOffset, 0, 0]
            idx1 = [wsIdx0, info.keyOffset, 0, 128]
        else:
            idx0 = [info.idx0KV, info.keyOffset, info.idx2KV, 0]
            idx1 = [info.idx0KV, info.keyOffset, info.idx2KV, 128]
        pl.set_validshape(at0, [mReal, 128])
        if plainStore:
            pl.store(
                gm.tensor_dk_ws,
                at0,
                idx0,
                order=[1, 3],
                phase=pl.STPhase.Final,
            )
        elif (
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
            pl.store(
                gm.tensor_dk_ws,
                at0,
                idx0,
                order=[1, 3],
                atomic=pl.AtomicType.AtomicAdd,
                phase=pl.STPhase.Final,
                l2_cache_mode=pl.TStoreL2Hint.NormalPersistent,
            )
        else:
            pl.store(
                gm.tensor_dk_ws,
                at0,
                idx0,
                order=[1, 3],
                atomic=pl.AtomicType.AtomicAdd,
                phase=pl.STPhase.Final,
            )
        if nTail > 0:
            pl.set_validshape(at1, [mReal, nTail])
            if plainStore:
                pl.store(
                    gm.tensor_dk_ws,
                    at1,
                    idx1,
                    order=[1, 3],
                    phase=pl.STPhase.Final,
                )
            elif (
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
                pl.store(
                    gm.tensor_dk_ws,
                    at1,
                    idx1,
                    order=[1, 3],
                    atomic=pl.AtomicType.AtomicAdd,
                    phase=pl.STPhase.Final,
                    l2_cache_mode=pl.TStoreL2Hint.NormalPersistent,
                )
            else:
                pl.store(
                    gm.tensor_dk_ws,
                    at1,
                    idx1,
                    order=[1, 3],
                    atomic=pl.AtomicType.AtomicAdd,
                    phase=pl.STPhase.Final,
                )


def mm4_dv_resident(
    constInfo, info, gm, buf, srcL, srcR, dv_output, direct=0, wsSel=0, wsIdx0=0
):
    """(192,192)/(256,256) 仅 dV 常驻档：dV 专属段跨任务续积，flushDkv 时 FIX。
    dv_output/direct由iterate_mm_pdy透传
    对齐 david isDvL0CResidentForD192ToD256（l0cSharedBufNum=2）与 arch35 的
    iterate_mm_pdy_gs_dv256 / _resident_n_pair：
    - dV 累加器固定在专属段的 N128/Ntail 两个紧凑视图（+0/+64K），不再每任务
      L0C<->GM 往返；dK/dQ/MM12 的瞬态 FIX 继续走 2×64K 共享环；
    - init 由 dkvAcc==0 决定、flush 由 flushDkv 决定（kv_block_same 判据，
      GQA+mask 下不提前 flush）；
    - 本档结构上恒有 dvSize>128（dv_align==d_align>128），chunk0 固定 N128；
      尾块物理宽 D192=64/D256=128，运行期按 dvSize 钳制（nTail==0 整块跳过，
      固定宽会写穿 dv 工作区行宽）。
    """
    rowLoops = (info.s1RealSize + 127) // 128
    mReal = info.s2RealSize
    at0 = buf.dv_acc.current()
    at1 = buf.dv_tail.current()
    tailW = 64 if d_align == 192 else 128
    nTail = pl.max(pl.min(tailW, constInfo.dvSize - 128), 0)
    for row in pl.range(0, rowLoops):
        rows = pl.min(info.s1RealSize - row * 128, 128)
        lt = buf.left.next()
        pl.set_validshape(lt, [mReal, rows])
        pl.move(lt, srcL, [0, row * 128])
        # chunk 0: N=128
        rt = buf.right.next()
        pl.set_validshape(rt, [rows, 128])
        pl.set_validshape(at0, [mReal, 128])
        pl.move(rt, srcR, [row * 128, 0])
        if row == 0 and info.dkvAcc == 0:
            if row == rowLoops - 1 and info.flushDkv != 0:
                pl.matmul(at0, lt, rt, phase=pl.AccPhase.Final)
            else:
                pl.matmul(at0, lt, rt, phase=pl.AccPhase.Partial)
        else:
            if row == rowLoops - 1 and info.flushDkv != 0:
                pl.matmul_acc(at0, at0, lt, rt, phase=pl.AccPhase.Final)
            else:
                pl.matmul_acc(at0, at0, lt, rt, phase=pl.AccPhase.Partial)
        # chunk 1: N<=tailW（dvSize 不足尾宽时按实际收缩，nTail==0 跳过）
        if nTail > 0:
            rt = buf.right.next()
            pl.set_validshape(rt, [rows, nTail])
            pl.set_validshape(at1, [mReal, nTail])
            pl.move(rt, srcR, [row * 128, 128])
            if row == 0 and info.dkvAcc == 0:
                if row == rowLoops - 1 and info.flushDkv != 0:
                    pl.matmul(at1, lt, rt, phase=pl.AccPhase.Final)
                else:
                    pl.matmul(at1, lt, rt, phase=pl.AccPhase.Partial)
            else:
                if row == rowLoops - 1 and info.flushDkv != 0:
                    pl.matmul_acc(at1, at1, lt, rt, phase=pl.AccPhase.Final)
                else:
                    pl.matmul_acc(at1, at1, lt, rt, phase=pl.AccPhase.Partial)
    if info.flushDkv != 0:
        # 满块 M==128（fractal pitch 恒 128，N128+Ntail 物理连续）走整宽单次
        # FIX（david isDvOnlyResident 档 l0BaseN=HEAD_DIM_ALIGN 全宽 dV 口径）；
        # 尾 M（M<128）MMAD 按 ceil16(M) 紧致排布而尾视图基址固定 +64K，整宽
        # 读的列映射会错位，回退两段紧凑视图分别 FIX（与旧路径字节等价）。
        # flush 每 KV 块仅一次。
        plainStore = (
            info.directDkv == 1 or direct == 1 or constInfo.bn2DkvFirstWrite == 1
        )
        if wsSel == 1:
            idx0 = [wsIdx0, info.keyOffset, 0, 0]
            idx1 = [wsIdx0, info.keyOffset, 0, 128]
        else:
            idx0 = [info.idx0KV, info.keyOffset, info.idx2KV, 0]
            idx1 = [info.idx0KV, info.keyOffset, info.idx2KV, 128]
        if mReal == 128:
            atf = buf.dv_full.current()
            pl.set_validshape(atf, [mReal, 128 + nTail])
            if plainStore:
                pl.store(
                    dv_output,
                    atf,
                    idx0,
                    order=[1, 3],
                    phase=pl.STPhase.Final,
                )
            else:
                pl.store(
                    dv_output,
                    atf,
                    idx0,
                    order=[1, 3],
                    atomic=pl.AtomicType.AtomicAdd,
                    phase=pl.STPhase.Final,
                )
        else:
            pl.set_validshape(at0, [mReal, 128])
            if plainStore:
                pl.store(
                    dv_output,
                    at0,
                    idx0,
                    order=[1, 3],
                    phase=pl.STPhase.Final,
                )
            else:
                pl.store(
                    dv_output,
                    at0,
                    idx0,
                    order=[1, 3],
                    atomic=pl.AtomicType.AtomicAdd,
                    phase=pl.STPhase.Final,
                )
            if nTail > 0:
                pl.set_validshape(at1, [mReal, nTail])
                if plainStore:
                    pl.store(
                        dv_output,
                        at1,
                        idx1,
                        order=[1, 3],
                        phase=pl.STPhase.Final,
                    )
                else:
                    pl.store(
                        dv_output,
                        at1,
                        idx1,
                        order=[1, 3],
                        atomic=pl.AtomicType.AtomicAdd,
                        phase=pl.STPhase.Final,
                    )


def prefetch_prev_q(constInfo, info, gm, buf, previous, runAhead):
    """MM4(prev) 的 Q 整段重装提前发射（d>128 单槽档，纯发射点前移）。

    单槽 Q 在 MM12(cur) 条带装载时已被覆写，MM4(prev) 原地整段重装会卡
    首个 mad；提前到 MM3(prev) 之前发射，96K GM->L1 重叠进 MM3 的 MAC
    窗口。槽内容时序不变（Q(N) bands -> Q(N-1) full -> Q(N+1) bands），
    数值恒等。d192/dv128 档的 Q 双槽图（fag_mem._build_l1_d192dv128，
    norm+deter 同图）MM4(prev) 直接读 previous 槽免重装——deter 的原地
    重装本就冗余（Q(prev) 仍在槽里）。768 档（mm345_win 自管装载）不在
    此列。(192,192) 曾试 Q 双槽（K 缩单槽腾预算）——K 单槽破坏 d<=192
    档「MM3(prev) 读旧 K」协议致 dQ 错，已回退；详见会话记录。
    """
    if d_align > 128 and d_align <= D_FULL_LOAD_MAX:
        if not (d_align == 192 and dv_align == 128):
            q = buf.q_l1.current()
            if previous != 0:
                q = buf.q_l1.previous()
            pl.set_validshape(q, [info.s1RealSize, constInfo.dSize])
            pl.load(
                q,
                gm.tensor_q,
                [info.idx0Q, info.queryOffset, info.idx2Q, 0],
                order=[1, 3],
            )


def prefetch_prev_do(constInfo, info, gm, buf, previous):
    """MM5(prev) 的 dO 整段重装提前发射（d>128 档，纯发射点前移）。

    单槽 dO 同理：MM12(cur) 条带装载覆写后，MM5(prev) 原地整段重装卡
    mad；提前到 MM3(prev) 与 MM4(prev) 之间发射——排在 ds 的 UB->L1 拷贝
    之后（不推迟 MM3 首个 mad），64K GM->L1 重叠进 MM4 的 MAC 窗口。
    槽内容时序不变（dO(N) bands -> dO(N-1) full -> dO(N+1) bands），
    数值恒等。768 档（mm345_win 自管装载）不在此列。
    """
    if d_align > 128 and d_align <= D_FULL_LOAD_MAX:
        dy = buf.do_l1.current()
        if previous != 0:
            dy = buf.do_l1.previous()
        pl.set_validshape(dy, [info.s1RealSize, constInfo.dvSize])
        pl.load(
            dy,
            gm.tensor_dy,
            [info.idx0Q, info.queryOffset, info.idx2Q, 0],
            order=[1, 3],
        )


def iterate_mm_dsq(
    constInfo, info, gm, buf, previous, dk_output, slot=0, runAhead=0, wsSel=0, wsIdx0=0
):
    if runAhead and d_align <= 128:
        # run-ahead:本 task 的 Q 已在 L1 的显式 slot(预取时装好),只读不装。
        q = buf.q_l1[slot]
    else:
        q = buf.q_l1.current()
        if previous != 0:
            q = buf.q_l1.previous()
    if d_align > D_FULL_LOAD_MAX:
        mm345_win(
            constInfo,
            info,
            buf.ds_t_l1.current(),
            q,
            buf,
            buf.dk_acc,
            dk_output,
            gm.tensor_q,
            info.idx0Q,
            info.queryOffset,
            info.idx2Q,
            constInfo.dSize,
            wsSel,
            wsIdx0,
        )
        return
    if d_align > 128:
        # Q 的整段重装已由调用方 prefetch_prev_q 提前到 MM3(prev) 之前发射
        # （单槽档 MM12(cur) 已覆写该槽）；d192 dv128/dv192 档 Q 双槽图连
        # 重装也免（MM4(prev) 直读 previous 槽）。这里只保 validshape。
        pl.set_validshape(q, [info.s1RealSize, constInfo.dSize])
    if d_align == 192 and dv_align == 128:
        # 常驻档：dK 用专属 96K 段跨任务续积，不走共享池。
        mm4_resident_d192dv128(
            constInfo, info, gm, buf, buf.ds_t_l1.current(), q, wsSel, wsIdx0
        )
        return
    mm345_transpose(
        constInfo,
        info,
        buf.ds_t_l1.current(),
        q,
        buf,
        buf.dk_acc,
        dk_output,
        constInfo.dSize,
        0,
        wsSel,
        wsIdx0,
    )


def iterate_mm_pdy(
    constInfo,
    info,
    gm,
    buf,
    previous,
    dv_output,
    slot=0,
    runAhead=0,
    direct=0,
    wsSel=0,
    wsIdx0=0,
):
    if runAhead and d_align <= 128:
        # run-ahead:本 task 的 dO 已在 L1 的显式 slot(预取时装好),只读不装。
        dy = buf.do_l1[slot]
    else:
        dy = buf.do_l1.current()
        if previous != 0:
            dy = buf.do_l1.previous()
    if d_align > D_FULL_LOAD_MAX:
        mm345_win(
            constInfo,
            info,
            buf.p_t_l1.current(),
            dy,
            buf,
            buf.dv_acc,
            dv_output,
            gm.tensor_dy,
            info.idx0Q,
            info.queryOffset,
            info.idx2Q,
            constInfo.dvSize,
            wsSel,
            wsIdx0,
        )
        return
    if d_align > 128:
        # dO 的整段重装已由调用方 prefetch_prev_do 提前到 MM3/MM4(prev) 之间
        # 发射（单槽在 MM12(cur) 条带装载后即被覆写）。这里只保 validshape。
        pl.set_validshape(dy, [info.s1RealSize, constInfo.dvSize])
    if L0C_DVRES_EQ_ENABLE and d_align == dv_align and d_align > 128 and d_align <= 256:
        # 仅 dV 驻留档（对齐 david isDvL0CResidentForD192ToD256）：dV 走专属段
        # 跨任务续积；dK/dQ/MM12 继续走共享环（mm345_transpose 的门控已把本档
        # 路由到 2 槽环 + 任务粒度强制 init/flush）。总开关见 fag_common。
        mm4_dv_resident(
            constInfo,
            info,
            gm,
            buf,
            buf.p_t_l1.current(),
            dy,
            dv_output,
            direct,
            wsSel,
            wsIdx0,
        )
        return
    mm345_transpose(
        constInfo,
        info,
        buf.p_t_l1.current(),
        dy,
        buf,
        buf.dv_acc,
        dv_output,
        constInfo.dvSize,
        0,
        wsSel,
        wsIdx0,
    )


def mm345_win(
    constInfo,
    info,
    srcL,
    srcR,
    buf,
    resident,
    output,
    srcGm,
    idx0,
    rowOff,
    idx2,
    dim,
    wsSel=0,
    wsIdx0=0,
):
    """768 档 MM4/MM5:右操作数按 D_WIN 窗重装，窗内交给 mm345_transpose。"""
    for win in pl.range(0, (dim + D_WIN - 1) // D_WIN):
        winOff = win * D_WIN
        winW = pl.min(dim - winOff, D_WIN)
        pl.set_validshape(srcR, [info.s1RealSize, winW])
        pl.load(
            srcR,
            srcGm,
            [idx0, rowOff, idx2, winOff],
            order=[1, 3],
        )
        mm345_transpose(
            constInfo,
            info,
            srcL,
            srcR,
            buf,
            resident,
            output,
            winW,
            winOff,
            wsSel,
            wsIdx0,
        )


def mm345_transpose(
    constInfo,
    info,
    srcL,
    srcR,
    buf,
    resident,
    output,
    dim,
    colBase=0,
    wsSel=0,
    wsIdx0=0,
):
    """MM4/MM5: reduce the full task's S1 in 128-element K microtiles.
    ``dim`` 是本次可见的列数（整头或一个 D_WIN 窗），``colBase`` 是它在 GM
    D 轴上的起点；整头常驻档恒为 (dSize, 0)。
    """
    # IterateMmDsQ / IterateMmPDy use the same balanced N split as MM3.
    # D192/Dv128 常驻档（对齐 david isDkvL0CResidentForD192Dv128）：dV 走
    # 驻留路径（Dv=128 单 chunk），dK 不进本函数（见 mm4_resident_d192dv128）。
    # (192,192)/(256,256) 仅 dV 驻留档（对齐 isDvL0CResidentForD192ToD256）：
    # dV 不进本函数（见 mm4_dv_resident）；dK/dQ 走 2×64K 共享环，宽 D 按任务
    # 粒度强制 init/flush（dK/dV 不驻留）。
    nLoops = (dim + 127) // 128
    nStep = ((dim + nLoops - 1) // nLoops + 15) // 16 * 16
    rowLoops = (info.s1RealSize + 127) // 128
    for chunk in pl.range(0, nLoops):
        off = chunk * nStep
        width = pl.min(dim - off, nStep)
        if d_align <= 128 or (d_align == 192 and dv_align == 128):
            at = resident.current()
        else:
            shared = next_shared_acc(buf)
            at = shared.acc
        pl.set_validshape(at, [info.s2RealSize, width])
        for row in pl.range(0, rowLoops):
            rows = pl.min(info.s1RealSize - row * 128, 128)
            lt = buf.left_wide.next()
            # 64 档 Q/dO 的 NZ 视图只有 64 宽,B 侧走同址窄别名。
            if d_align <= 64:
                rt = buf.right_short.next()
            else:
                rt = buf.right.next()
            pl.set_validshape(lt, [info.s2RealSize, rows])
            pl.set_validshape(rt, [rows, width])
            pl.move(lt, srcL, [0, row * 128])
            pl.move(rt, srcR, [row * 128, off])
            # 末行且本任务会 store 时 Final；否则 Partial（跨 task 继续累加）。
            # 非 128 常驻档的宽 D 仍按任务粒度强制 init/flush（dK/dV 不驻留）。
            if row == 0 and (
                (d_align > 128 and not (d_align == 192 and dv_align == 128))
                or info.dkvAcc == 0
            ):
                if row == rowLoops - 1 and (
                    (d_align > 128 and not (d_align == 192 and dv_align == 128))
                    or info.flushDkv != 0
                ):
                    pl.matmul(at, lt, rt, phase=pl.AccPhase.Final)
                else:
                    pl.matmul(at, lt, rt, phase=pl.AccPhase.Partial)
            else:
                if row == rowLoops - 1 and (
                    (d_align > 128 and not (d_align == 192 and dv_align == 128))
                    or info.flushDkv != 0
                ):
                    pl.matmul_acc(at, at, lt, rt, phase=pl.AccPhase.Final)
                else:
                    pl.matmul_acc(at, at, lt, rt, phase=pl.AccPhase.Partial)
        if (
            d_align > 128 and not (d_align == 192 and dv_align == 128)
        ) or info.flushDkv != 0:
            wideForce = d_align > 128 and not (d_align == 192 and dv_align == 128)
            if wsSel == 1:
                idx = [wsIdx0, info.keyOffset, 0, colBase + off]
            else:
                idx = [info.idx0KV, info.keyOffset, info.idx2KV, colBase + off]
            if wideForce:
                plainStore = info.directDkv == 1 or (
                    constInfo.bn2DkvFirstWrite == 1 and info.dkvFirst == 1
                )
            else:
                plainStore = info.directDkv == 1 or constInfo.bn2DkvFirstWrite == 1
            if plainStore:
                # Single-writer dense MHA: overwrite the (unzeroed) fp32 slice.
                pl.store(
                    output,
                    at,
                    idx,
                    order=[1, 3],
                    phase=pl.STPhase.Final,
                )
            elif (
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
                pl.store(
                    output,
                    at,
                    [info.idx0KV, info.keyOffset, info.idx2KV, colBase + off],
                    order=[1, 3],
                    atomic=pl.AtomicType.AtomicAdd,
                    phase=pl.STPhase.Final,
                    l2_cache_mode=pl.TStoreL2Hint.NormalPersistent,
                )
            else:
                pl.store(
                    output,
                    at,
                    idx,
                    order=[1, 3],
                    atomic=pl.AtomicType.AtomicAdd,
                    phase=pl.STPhase.Final,
                )
