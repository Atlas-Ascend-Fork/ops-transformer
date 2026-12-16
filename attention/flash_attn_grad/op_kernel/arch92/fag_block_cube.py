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
from fag_common import D_FULL_LOAD_MAX, D_STEP, D_WIN, VECTOR_BASEM


def iterate_mm12(constInfo, info, gm, buf, stripe, mm1, mm2):
    """Native IterateMmQKAndDyV: one 64-row QK/DyV pair per call."""
    if stripe == 0:
        buf.q_l1.next()
        buf.do_l1.next()
        buf.k_l1.next()
        buf.k_l1_n.next()
        buf.q_lo.next()
        buf.q_hi.next()
        buf.do_lo.next()
        buf.do_hi.next()
    pair = next_shared_acc(buf)
    rows = pl.min(info.s1RealSize - stripe * VECTOR_BASEM, VECTOR_BASEM)
    iterate_mm_qk(constInfo, info, gm, buf, stripe, rows, pair.qk, mm2)
    iterate_mm_dyv(constInfo, info, gm, buf, stripe, rows, pair.dxv, mm1)


def load_kv_win_zn(dst, info, constInfo, winOff, full, pad):
    """768 档 MM12 的 B 侧:K/V 的一个 D 窗,ZN 视图 [D, S2]。
    S2 尾块非 8 对齐时改读 host 的 pad 副本;pad 副本的 b/n2 是独立轴，
    所以用解码后的 boIdx/n2oIdx 而不是 BNSD 下会折叠的 idx0KV/idx2KV。
    """
    if constInfo.needKvPad == 1:
        pl.load(
            dst,
            pad,
            [info.boIdx, info.keyOffsetLocal, info.n2oIdx, winOff],
            order=[3, 1],
        )
    else:
        pl.load(
            dst, full, [info.idx0KV, info.keyOffset, info.idx2KV, winOff], order=[3, 1]
        )


def load_k_win_nz(dst, gm, info, constInfo, winOff):
    """768 档 MM3 的 B 侧:K 的一个 D 窗,NZ 视图 [S2, D]。"""
    if constInfo.needKvPad == 1:
        pl.load(
            dst,
            gm.tensor_kpad,
            [info.boIdx, info.keyOffsetLocal, info.n2oIdx, winOff],
            order=[1, 3],
        )
    else:
        pl.load(
            dst,
            gm.tensor_k_nt,
            [info.idx0KV, info.keyOffset, info.idx2KV, winOff],
            order=[1, 3],
        )


def iterate_mm_qk(constInfo, info, gm, buf, stripe, rows, at, result):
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
            gm.tensor_kpad,
            constInfo.dSize,
        )
        return
    q = buf.q_l1.current()
    q_lo = buf.q_lo.current()
    q_hi = buf.q_hi.current()
    k = buf.k_l1.current()
    if stripe == 0:
        pl.set_validshape(k, [constInfo.dSize, info.s2RealSizeP8])
        if constInfo.needKvPad == 1:
            # Padded copy: b/n2 are separate axes here, so use the decoded indices
            # rather than idx0KV/idx2KV (which collapse b/n2 for BNSD).
            pl.load(
                k,
                gm.tensor_kpad,
                [info.boIdx, info.keyOffsetLocal, info.n2oIdx, 0],
                order=[3, 1],
            )
        else:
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
    mm12_stripe(
        q,
        k,
        buf.left,
        buf.right,
        at,
        result,
        stripe,
        rows,
        info.s2RealSizeP8,
        constInfo.dSize,
    )


def iterate_mm_dyv(constInfo, info, gm, buf, stripe, rows, at, result):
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
            gm.tensor_vpad,
            constInfo.dvSize,
        )
        return
    dy = buf.do_l1.current()
    dy_lo = buf.do_lo.current()
    dy_hi = buf.do_hi.current()
    v = buf.v_l1.current()
    if stripe == 0:
        # MM2 precedes MM1, whose full-load path reloads V once per task.
        pl.set_validshape(v, [constInfo.dvSize, info.s2RealSizeP8])
        if constInfo.needKvPad == 1:
            pl.load(
                v,
                gm.tensor_vpad,
                [info.boIdx, info.keyOffsetLocal, info.n2oIdx, 0],
                order=[3, 1],
            )
        else:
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
    mm12_stripe(
        dy,
        v,
        buf.left,
        buf.right,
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


def mm12_stripe(srcL, srcR, left, right, at, result, stripe, rows, s2Real, dim):
    pl.set_validshape(at, [rows, s2Real])
    # Match the old arch92 K split: balanced chunks, aligned to 32B.
    kLoops = (dim + 127) // 128
    kStep = ((dim + kLoops - 1) // kLoops + 15) // 16 * 16
    for chunk in pl.range(0, kLoops):
        off = chunk * kStep
        width = pl.min(dim - off, kStep)
        lt = left.next()
        rt = right.next()
        pl.set_validshape(lt, [rows, width])
        pl.set_validshape(rt, [width, s2Real])
        pl.move(lt, srcL, [stripe * VECTOR_BASEM, off])
        pl.move(rt, srcR, [off, 0])
        mm12_mmad(at, lt, rt, chunk, kLoops)
    pl.move(
        result,
        at,
        acc_to_vec_mode=pl.AccToVecMode.SingleModeVec0,
        phase=pl.STPhase.Final,
    )


def mm12_win(
    constInfo, info, buf, stripe, rows, at, result, srcA, srcB, aGm, bFull, bPad, dim
):
    """768 档 MM12:D 按 D_WIN 窗重装 L1,窗内 D_STEP 块累加到同一个 L0C。
    ``srcA`` stripe别名(声明128行、仅本stripe行有效,见 fag_buffers.make_q_stripe_l1),
    所以 A 侧的 move 从窗内列偏移 ``localOff`` 取，行偏移恒为 0。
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
            pl.load(srcA, aGm, [info.idx0Q, rowOff, info.idx2Q, winOff], order=[1, 3])
            pl.set_validshape(srcB, [winW, s2Real])
            load_kv_win_zn(srcB, info, constInfo, winOff, bFull, bPad)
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


def iterate_mm_dsk(constInfo, info, gm, buf, previous=0):
    """MM3: two 128-row microtiles, then atomic FP32 workspace writes."""
    kt = buf.k_l1_n.current()
    if previous != 0:
        kt = buf.k_l1_n.previous()
    ds = buf.ds_l1.current()
    if d_align > D_FULL_LOAD_MAX:
        for win in pl.range(0, (constInfo.dSize + D_WIN - 1) // D_WIN):
            winOff = win * D_WIN
            winW = pl.min(constInfo.dSize - winOff, D_WIN)
            pl.set_validshape(kt, [info.s2RealSizeP8, winW])
            load_k_win_nz(kt, gm, info, constInfo, winOff)
            mm_dsk_body(constInfo, info, gm, buf, kt, ds, winW, winOff)
        return
    pl.set_validshape(kt, [info.s2RealSizeP8, constInfo.dSize])
    # Old K reuse ends at D=192. The full-load D=256 path reloads for MM3.
    if d_align > 192:
        if constInfo.needKvPad == 1:
            pl.load(
                kt,
                gm.tensor_kpad,
                [info.boIdx, info.keyOffsetLocal, info.n2oIdx, 0],
                order=[1, 3],
            )
        else:
            pl.load(
                kt,
                gm.tensor_k_nt,
                [info.idx0KV, info.keyOffset, info.idx2KV, 0],
                order=[1, 3],
            )
    mm_dsk_body(constInfo, info, gm, buf, kt, ds, constInfo.dSize, 0)


def mm_dsk_body(constInfo, info, gm, buf, kt, ds, dim, colBase):
    """MM3 的一段 D 列：读 kt 的第 0..dim 列,atomicAdd 到 GM 的 colBase 起。
    IterateMmDsK balances N within its L1 block, rather than taking a fixed
    128-column prefix (D=192 is 96+96).
    """
    nLoops = (dim + 127) // 128
    nStep = ((dim + nLoops - 1) // nLoops + 15) // 16 * 16
    for row in pl.range(0, (info.s1RealSize + 127) // 128):
        rows = pl.min(info.s1RealSize - row * 128, 128)
        for chunk in pl.range(0, nLoops):
            off = chunk * nStep
            width = pl.min(dim - off, nStep)
            lt = buf.left.next()
            rt = buf.right.next()
            shared = next_shared_acc(buf)
            at = shared.acc
            pl.set_validshape(lt, [rows, info.s2RealSizeP8])
            pl.set_validshape(rt, [info.s2RealSizeP8, width])
            pl.set_validshape(at, [rows, width])
            pl.move(lt, ds, [row * 128, 0])
            pl.move(rt, kt, [0, off])
            pl.matmul(at, lt, rt, phase=pl.AccPhase.Final)
            if constInfo.dqSingleWriter == 1:
                # s2Outer==1: this task owns the dQ slice exclusively.
                pl.store(
                    gm.tensor_dq_ws,
                    at,
                    [
                        info.idx0Q,
                        info.queryOffset + row * 128,
                        info.idx2Q,
                        colBase + off,
                    ],
                    order=[1, 3],
                    phase=pl.STPhase.Final,
                )
            else:
                pl.store(
                    gm.tensor_dq_ws,
                    at,
                    [
                        info.idx0Q,
                        info.queryOffset + row * 128,
                        info.idx2Q,
                        colBase + off,
                    ],
                    order=[1, 3],
                    atomic=pl.AtomicType.AtomicAdd,
                    phase=pl.STPhase.Final,
                )


def next_shared_acc(buf):
    # Advance all alias cursors together, including MM3/MM4/MM5 allocations.
    return pl.make_tuple(
        acc=buf.acc.next(), qk=buf.acc_qk.next(), dxv=buf.acc_dxv.next()
    )


def iterate_mm_dsq(constInfo, info, gm, buf, previous=0):
    q = buf.q_l1.current()
    if previous != 0:
        q = buf.q_l1.previous()
    if d_align > D_FULL_LOAD_MAX:
        mm345_win(
            info,
            buf.ds_t_l1.current(),
            q,
            buf,
            buf.dk_acc,
            gm.tensor_dk_ws,
            gm.tensor_q,
            info.idx0Q,
            info.queryOffset,
            info.idx2Q,
            constInfo.dSize,
        )
        return
    if d_align > 128:
        pl.set_validshape(q, [info.s1RealSize, constInfo.dSize])
        pl.load(
            q, gm.tensor_q, [info.idx0Q, info.queryOffset, info.idx2Q, 0], order=[1, 3]
        )
    mm345_transpose(
        info,
        buf.ds_t_l1.current(),
        q,
        buf,
        buf.dk_acc,
        gm.tensor_dk_ws,
        constInfo.dSize,
    )


def iterate_mm_pdy(constInfo, info, gm, buf, previous=0):
    dy = buf.do_l1.current()
    if previous != 0:
        dy = buf.do_l1.previous()
    if d_align > D_FULL_LOAD_MAX:
        mm345_win(
            info,
            buf.p_t_l1.current(),
            dy,
            buf,
            buf.dv_acc,
            gm.tensor_dv_ws,
            gm.tensor_dy,
            info.idx0Q,
            info.queryOffset,
            info.idx2Q,
            constInfo.dvSize,
        )
        return
    if d_align > 128:
        pl.set_validshape(dy, [info.s1RealSize, constInfo.dvSize])
        pl.load(
            dy,
            gm.tensor_dy,
            [info.idx0Q, info.queryOffset, info.idx2Q, 0],
            order=[1, 3],
        )
    mm345_transpose(
        info,
        buf.p_t_l1.current(),
        dy,
        buf,
        buf.dv_acc,
        gm.tensor_dv_ws,
        constInfo.dvSize,
    )


def mm345_win(info, srcL, srcR, buf, resident, output, srcGm, idx0, rowOff, idx2, dim):
    """768 档 MM4/MM5:右操作数按 D_WIN 窗重装，窗内交给 mm345_transpose。"""
    for win in pl.range(0, (dim + D_WIN - 1) // D_WIN):
        winOff = win * D_WIN
        winW = pl.min(dim - winOff, D_WIN)
        pl.set_validshape(srcR, [info.s1RealSize, winW])
        pl.load(srcR, srcGm, [idx0, rowOff, idx2, winOff], order=[1, 3])
        mm345_transpose(info, srcL, srcR, buf, resident, output, winW, winOff)


def mm345_transpose(info, srcL, srcR, buf, resident, output, dim, colBase=0):
    """MM4/MM5: reduce the full task's S1 in 128-element K microtiles.
    ``dim`` 是本次可见的列数（整头或一个 D_WIN 窗），``colBase`` 是它在 GM
    D 轴上的起点；整头常驻档恒为 (dSize, 0)。
    """
    # IterateMmDsQ / IterateMmPDy use the same balanced N split as MM3.
    nLoops = (dim + 127) // 128
    nStep = ((dim + nLoops - 1) // nLoops + 15) // 16 * 16
    rowLoops = (info.s1RealSize + 127) // 128
    for chunk in pl.range(0, nLoops):
        off = chunk * nStep
        width = pl.min(dim - off, nStep)
        if d_align <= 128:
            at = resident.current()
        else:
            shared = next_shared_acc(buf)
            at = shared.acc
        pl.set_validshape(at, [info.s2RealSize, width])
        for row in pl.range(0, rowLoops):
            rows = pl.min(info.s1RealSize - row * 128, 128)
            lt = buf.left.next()
            rt = buf.right.next()
            pl.set_validshape(lt, [info.s2RealSize, rows])
            pl.set_validshape(rt, [rows, width])
            pl.move(lt, srcL, [0, row * 128])
            pl.move(rt, srcR, [row * 128, off])
            # 末行且本任务会 store 时 Final；否则 Partial（跨 task 继续累加）。
            if row == 0 and (d_align > 128 or info.dkvAcc == 0):
                if row == rowLoops - 1 and (d_align > 128 or info.flushDkv != 0):
                    pl.matmul(at, lt, rt, phase=pl.AccPhase.Final)
                else:
                    pl.matmul(at, lt, rt, phase=pl.AccPhase.Partial)
            else:
                if row == rowLoops - 1 and (d_align > 128 or info.flushDkv != 0):
                    pl.matmul_acc(at, at, lt, rt, phase=pl.AccPhase.Final)
                else:
                    pl.matmul_acc(at, at, lt, rt, phase=pl.AccPhase.Partial)
        if d_align > 128 or info.flushDkv != 0:
            if info.directDkv == 1:
                # Single-writer dense MHA: overwrite the (unzeroed) fp32 slice.
                pl.store(
                    output,
                    at,
                    [info.idx0KV, info.keyOffset, info.idx2KV, colBase + off],
                    order=[1, 3],
                    phase=pl.STPhase.Final,
                )
            else:
                pl.store(
                    output,
                    at,
                    [info.idx0KV, info.keyOffset, info.idx2KV, colBase + off],
                    order=[1, 3],
                    atomic=pl.AtomicType.AtomicAdd,
                    phase=pl.STPhase.Final,
                )
