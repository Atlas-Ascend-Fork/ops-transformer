# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""非确定性主循环。

preload3 / preload2 GS1S2 normal，以及隔离后的 BN2。循环里不再判断 ``deter``。
``taskId`` / ``denseCursor`` / drain 仍是循环本地标量。
"""

from pipeline.fag_bindings import bind_codegen_helpers as _bind_codegen_helpers
import os

import pypto_pro.language as pl

from compute import fag_block_cube
from compute import dropout
from compute import fag_block_vec
from memory import fag_buffers
import fag_common
from schedule import fag_schedule

# Compile-time diagnostics. Keep disabled for precision/performance packages;
# a diagnostic build must include this environment value in its cache identity.
FAG_CORE_BALANCE_DEBUG = os.environ.get("FAG_CORE_BALANCE_DEBUG", "0") == "1"
FAG_CORE_INDEX_DEBUG = os.environ.get("FAG_CORE_INDEX_DEBUG", "0") == "1"

# codegen 内联时读的是本模块 globals() 里的裸名，不是 from-import 清单。
# module.func() 会被当成 IR op，所以这里把 helper / 常量绑成裸名。
# 其它 list 不灌进来，避免和必须具名的 ping-pong flag 抢提升。
_PINGPONG_LISTS = frozenset(
    {
        "SYNC_C1_TO_V2_FLAG",
        "SYNC_C2_TO_V2_FLAG",
        "SYNC_V2_TO_C1_FLAG",
        "SYNC_V2_TO_C2_FLAG",
        "SYNC_C1_TO_V2_FLAG_bn2s2",
        "SYNC_C2_TO_V2_FLAG_bn2s2",
        "SYNC_V2_TO_C1_FLAG_bn2s2",
        "SYNC_V2_TO_C2_FLAG_bn2s2",
        "SYNC_C4_TO_V6_PP_FLAG_bn2s2",
        "SYNC_DKV_RELEASE_PP_FLAG_bn2s2",
        "WIDE_DK_READY_bn2s2",
        "WIDE_DV_READY_bn2s2",
        "WIDE_KV_READ_DONE_bn2s2",
    }
)


def _bind_helpers():
    _bind_codegen_helpers(
        globals(),
        (fag_block_cube, fag_block_vec, dropout, fag_buffers, fag_common, fag_schedule),
        _PINGPONG_LISTS,
    )


_bind_helpers()


def _run_preload3_cube_normal(
    constInfo,
    sched,
    gm,
    buf,
    runInfos,
):
    """GS 非 swizzle 及普通 D192/Dv128 SW1 dense/causal：预取 N+1，计算 N / N-1。

    D192 仅有三个 Q/dO 槽，分别容纳 N+1/N/N-1；上一轮的后半段已消费
    N-2，才允许预取 N+1 复用它的槽。C1/C2 前不增加等待 Vector 的后半段。
    普通 D192/Dv128 SW1 dense/causal 的 Vector 同样延后一任务；其它路径保留原计数。
    该路径由 dS ready 的 MTE1 依赖保护 UB 槽复用，不另发 V2 反向 FIX token。
    """
    if swizzle != 0 and not (
        template == Tmpl.BN2GS1S2
        and d_align == 192
        and dv_align == 128
        and swizzle == 1
        and deter == 0
        and layout == 0
        and (mask_mode == 0 or mask_mode == 3)
        and sink == 0
    ):
        _run_preload3_cube_swizzle(constInfo, sched, gm, buf, runInfos)
        return
    cBlockIdx = sched.cBlockIdx
    coreNum = sched.coreNum
    blockStart = sched.blockStart
    blockEnd = sched.blockEnd
    numBlocks = sched.numBlocks
    cuQ = sched.cuQ
    cuKv = sched.cuKv
    usedQ = sched.usedQ
    usedKv = sched.usedKv
    batchCursor = init_tnd_batch_cursor()
    tensor_q = gm.tensor_q
    tensor_k = gm.tensor_k
    tensor_k_nt = gm.tensor_k_nt
    tensor_dy = gm.tensor_dy
    tensor_v = gm.tensor_v
    tensor_dq_ws = gm.tensor_dq_ws
    tensor_dk_ws = gm.tensor_dk_ws
    tensor_dv_ws = gm.tensor_dv_ws
    mm1_res = buf.mm1_res
    mm2_res = buf.mm2_res
    q_l1 = buf.q_l1
    k_l1 = buf.k_l1
    k_l1_n = buf.k_l1_n
    v_l1 = buf.v_l1
    do_l1 = buf.do_l1
    q_l1_dk = buf.q_l1_dk
    do_l1_dv = buf.do_l1_dv
    left = buf.left
    right = buf.right
    acc = buf.acc
    acc_n64 = acc
    if (
        template == Tmpl.BN2GS1S2
        and d_align == 192
        and dv_align == 128
        and (
            swizzle == 0
            or (
                swizzle == 1
                and deter == 0
                and layout == 0
                and (mask_mode == 0 or mask_mode == 3)
                and sink == 0
            )
        )
    ):
        acc_n64 = make_l0c_acc_n64()
    dk_acc0 = buf.dk_acc0
    dv_acc0 = buf.dv_acc0
    dk_acc1 = buf.dk_acc1
    dv_acc1 = buf.dv_acc1
    ds_l1 = buf.ds_l1
    ds_t_l1 = buf.ds_t_l1
    p_t_l1 = buf.p_t_l1
    # 与预取 writer 及 C4/C5 lag reader 同址同 mutex，游标独立。
    # writer 领先当前 C1/C2 一个有效任务，不能用其 current() 读取当前任务。
    q_for_mm = make_q_l1()
    do_for_mm = make_do_l1()
    # Non-target inline calls may forward a numeric sentinel, but not a
    # None-valued local. Only the selected path constructs or uses the state.
    slotState = 0
    if (
        template == Tmpl.BN2GS1S2
        and d_align == 192
        and dv_align == 128
        and swizzle == 1
        and deter == 0
        and layout == 0
        and (mask_mode == 0 or mask_mode == 3)
        and sink == 0
    ):
        slotState = make_cube_manual_slot_state()
    taskId = 0
    nFetched = 0
    denseCursor = blockStart
    # ASC ProcessPreloadTwoTimes waits on Vector(N-1) before each score FIX.
    scoreDelay = 1 if use_gs_tnd_band_d128() else 2
    # Both paths load Q/dO at the first score and flush dV immediately after C5.
    earlyDv = use_gs_tnd_band_d128() or use_gs_d192_fixed_swizzle()
    if FAG_CORE_BALANCE_DEBUG:
        debugTasks = pl.const(0, pl.DT_INT64)
        debugLateTasks = pl.const(0, pl.DT_INT64)
        debugSumMN = pl.const(0, pl.DT_INT64)
        debugSumM = pl.const(0, pl.DT_INT64)
        debugSumN = pl.const(0, pl.DT_INT64)
        debugKvLoads = pl.const(0, pl.DT_INT64)
        debugFlushes = pl.const(0, pl.DT_INT64)
        debugFirst = pl.const(-1, pl.DT_INT64)
        debugLast = pl.const(-1, pl.DT_INT64)
        debugStart = pl.get_cycle()
        if FAG_CORE_INDEX_DEBUG:
            debugIndices = pl.struct(
                "FagCoreIndexBatch",
                values=[-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
            )
    gIdx = next_work_gidx(
        constInfo,
        cBlockIdx,
        coreNum,
        blockStart,
        blockEnd,
        0,
        denseCursor,
        numBlocks,
        cuQ,
        cuKv,
        usedQ,
        usedKv,
        batchCursor,
    )
    # The aligned path loads task0's Q/dO inside C2/C1 respectively, just
    # before the current K/V. Other paths keep the paired startup preload.
    if gIdx >= 0:
        firstInfo = runInfos[0]
        set_run_info(
            constInfo,
            firstInfo,
            0,
            gIdx,
            0,
            0,
            cuQ,
            cuKv,
            usedQ,
            usedKv,
            batchCursor,
        )
        apply_l0c_s2(constInfo, runInfos, firstInfo, 0, PRELOAD_TIMES)
        if (
            template == Tmpl.BN2GS1S2
            and d_align == 192
            and dv_align == 128
            and swizzle == 1
            and deter == 0
            and layout == 0
            and (mask_mode == 0 or mask_mode == 3)
            and sink == 0
        ):
            q_first = q_l1[0]
        else:
            q_first = q_l1.next()
        do_first = do_l1.next()
        if not earlyDv:
            prefetch_qdo_l1(
                constInfo, firstInfo, tensor_q, tensor_dy, q_first, do_first
            )
        nFetched = 1
        denseCursor = gIdx + 1
    else:
        denseCursor = blockEnd

    while True:
        # 唯一 lookahead 调度游标：每个有效任务仅 fetch/decode/load 一次。
        # 无任务后 cursor 固定 blockEnd，drain 不重扫 mask/变长序列的空尾。
        nextGIdx = next_work_gidx(
            constInfo,
            cBlockIdx,
            coreNum,
            blockStart,
            blockEnd,
            taskId + 1,
            denseCursor,
            numBlocks,
            cuQ,
            cuKv,
            usedQ,
            usedKv,
            batchCursor,
        )
        nextInfo = runInfos[(taskId + 1) % PRELOAD_TIMES]
        if nextGIdx >= 0:
            set_run_info(
                constInfo,
                nextInfo,
                taskId + 1,
                nextGIdx,
                0,
                taskId + 1,
                cuQ,
                cuKv,
                usedQ,
                usedKv,
                batchCursor,
            )
            apply_l0c_s2(constInfo, runInfos, nextInfo, taskId + 1, PRELOAD_TIMES)
            if (
                template == Tmpl.BN2GS1S2
                and d_align == 192
                and dv_align == 128
                and swizzle == 1
                and deter == 0
                and layout == 0
                and (mask_mode == 0 or mask_mode == 3)
                and sink == 0
            ):
                q_next = q_l1[(taskId + 1) % PRELOAD_TIMES]
            else:
                q_next = q_l1.next()
            do_next = do_l1.next()
            if not earlyDv:
                prefetch_qdo_l1(
                    constInfo, nextInfo, tensor_q, tensor_dy, q_next, do_next
                )
            nFetched = nFetched + 1
            denseCursor = nextGIdx + 1
        else:
            denseCursor = blockEnd

        if gIdx >= 0:
            curInfo = runInfos[taskId % PRELOAD_TIMES]
            if FAG_CORE_BALANCE_DEBUG and (
                template == Tmpl.BN2GS1S2
                and d_align == 192
                and dv_align == 128
                and swizzle == 1
                and deter == 0
                and layout == 0
                and (mask_mode == 0 or mask_mode == 3)
                and sink == 0
            ):
                # Compare semantic coordinates, not each implementation's
                # encoded work index. S2 is the fastest canonical axis.
                debugIndex = (
                    (
                        (curInfo.boIdx * constInfo.n2Size + curInfo.n2oIdx)
                        * constInfo.gSize
                        + curInfo.goIdx
                    )
                    * constInfo.s1Outer
                    + curInfo.s1oIdx
                ) * constInfo.s2Outer + curInfo.s2oIdx
                if debugTasks == 0:
                    debugFirst = debugIndex
                debugLast = debugIndex
                if FAG_CORE_INDEX_DEBUG:
                    debugIndices.values[debugTasks % 16] = debugIndex
                    if debugTasks % 16 == 15:
                        pl.printf(
                            "FAGIDX side=PTO core=%d first=%d count=%d idx=%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d\n",
                            cBlockIdx,
                            debugTasks - 15,
                            16,
                            debugIndices.values[0],
                            debugIndices.values[1],
                            debugIndices.values[2],
                            debugIndices.values[3],
                            debugIndices.values[4],
                            debugIndices.values[5],
                            debugIndices.values[6],
                            debugIndices.values[7],
                            debugIndices.values[8],
                            debugIndices.values[9],
                            debugIndices.values[10],
                            debugIndices.values[11],
                            debugIndices.values[12],
                            debugIndices.values[13],
                            debugIndices.values[14],
                            debugIndices.values[15],
                        )
                debugTasks = debugTasks + 1
                debugSumMN = debugSumMN + curInfo.s1RealSize * curInfo.s2RealSize
                debugSumM = debugSumM + curInfo.s1RealSize
                debugSumN = debugSumN + curInfo.s2RealSize
                debugKvLoads = debugKvLoads + curInfo.loadKV
            currentKSlot = 0
            if (
                template == Tmpl.BN2GS1S2
                and d_align == 192
                and dv_align == 128
                and swizzle == 1
                and deter == 0
                and layout == 0
                and (mask_mode == 0 or mask_mode == 3)
                and sink == 0
            ):
                q_cur = q_for_mm[taskId % PRELOAD_TIMES]
                # Save even when loadKV==0: the late consumer must use this
                # task's owner slot, not the writer's potentially newer slot.
                if curInfo.loadKV == 1:
                    slotState.k_writer_slot = (slotState.k_writer_slot + 1) % 2
                currentKSlot = slotState.k_writer_slot
                slotState.k_slots[taskId % PRELOAD_TIMES] = currentKSlot
            else:
                q_cur = q_for_mm.next()
            do_cur = do_for_mm.next()
            mm2_cur = mm2_res.next()
            mm1_cur = mm1_res.next()
            loadCurrentQDo = 0
            if earlyDv:
                loadCurrentQDo = taskId == 0
            if not (
                template == Tmpl.BN2GS1S2
                and d_align == 192
                and dv_align == 128
                and swizzle == 1
                and deter == 0
                and layout == 0
                and (mask_mode == 0 or mask_mode == 3)
                and sink == 0
            ):
                if taskId >= scoreDelay:
                    pl.system.wait_cross_core(
                        pipe=pl.PipeType.FIX,
                        event_id=SYNC_V2_TO_C2_FLAG[taskId % 2],
                    )
            iterate_mm_qk(
                constInfo,
                curInfo,
                tensor_q,
                tensor_k,
                q_cur,
                k_l1,
                left,
                right,
                acc,
                mm2_cur,
                curInfo.loadKV,
                loadCurrentQDo,
                nextGIdx >= 0,
                nextInfo,
                q_l1[(taskId + 1) % PRELOAD_TIMES]
                if (
                    template == Tmpl.BN2GS1S2
                    and d_align == 192
                    and dv_align == 128
                    and swizzle == 1
                    and deter == 0
                    and layout == 0
                    and (mask_mode == 0 or mask_mode == 3)
                    and sink == 0
                )
                else q_l1.current(),
                slotState,
                taskId % PRELOAD_TIMES,
                currentKSlot,
            )
            pl.system.set_cross_core(
                pipe=pl.PipeType.FIX,
                event_id=SYNC_C2_TO_V2_FLAG[taskId % 2],
            )
            if not (
                template == Tmpl.BN2GS1S2
                and d_align == 192
                and dv_align == 128
                and swizzle == 1
                and deter == 0
                and layout == 0
                and (mask_mode == 0 or mask_mode == 3)
                and sink == 0
            ):
                if taskId >= scoreDelay:
                    pl.system.wait_cross_core(
                        pipe=pl.PipeType.FIX,
                        event_id=SYNC_V2_TO_C1_FLAG[taskId % 2],
                    )
            iterate_mm_dyv(
                constInfo,
                curInfo,
                tensor_dy,
                tensor_v,
                do_cur,
                v_l1,
                left,
                right,
                acc,
                mm1_cur,
                curInfo.loadKV,
                loadCurrentQDo,
                nextGIdx >= 0,
                nextInfo,
                do_l1.current(),
                slotState,
                taskId % PRELOAD_TIMES,
            )
            pl.system.set_cross_core(
                pipe=pl.PipeType.FIX,
                event_id=SYNC_C1_TO_V2_FLAG[taskId % 2],
            )
        # 后半段滞后一任务；先 P->C5，再等 dS->C3/C4。
        # 与原两任务延后相比，D192 释放槽的时刻允许下一轮提前载入 Q/dO。
        if taskId > 0:
            fixInfo = runInfos[(taskId + PRELOAD_TIMES - 1) % PRELOAD_TIMES]
            fixTaskId = taskId - 1
            if FAG_CORE_BALANCE_DEBUG and (
                template == Tmpl.BN2GS1S2
                and d_align == 192
                and dv_align == 128
                and swizzle == 1
                and deter == 0
                and layout == 0
                and (mask_mode == 0 or mask_mode == 3)
                and sink == 0
            ):
                debugLateTasks = debugLateTasks + 1
            lateKSlot = 0
            if (
                template == Tmpl.BN2GS1S2
                and d_align == 192
                and dv_align == 128
                and swizzle == 1
                and deter == 0
                and layout == 0
                and (mask_mode == 0 or mask_mode == 3)
                and sink == 0
            ):
                q_fix = q_l1_dk[fixTaskId % PRELOAD_TIMES]
                lateKSlot = slotState.k_slots[fixTaskId % PRELOAD_TIMES]
            else:
                q_fix = q_l1_dk.next()
            do_fix = do_l1_dv.next()
            if earlyDv:
                # Resolve Final before either resident C5/C4 MMAD. A later
                # needFlush override cannot complete a Partial unitflag.
                if fixTaskId >= nFetched - 1:
                    fixInfo.flushDkv = 1
            dsReadyFlag = SYNC_V3_TO_C3_FLAG
            pReadyFlag = SYNC_V4_TO_C5_FLAG
            dsFreeFlag = SYNC_C4_TO_V3_FLAG
            pFreeFlag = SYNC_C5_TO_V4_FLAG
            if d_align <= 128 and swizzle == 0:
                # Consume the actual late task N-1, whose parity differs from N.
                # Each view owns a cursor and advances once per valid task.
                ds_l1.next()
                ds_t_l1.next()
                p_t_l1.next()
                dsReadyFlag = SYNC_V3_TO_C3_FLAG + (fixTaskId % 2) * (
                    SYNC_V3_TO_C3_DB1_FLAG - SYNC_V3_TO_C3_FLAG
                )
                pReadyFlag = SYNC_V4_TO_C5_FLAG + (fixTaskId % 2) * (
                    SYNC_V4_TO_C5_DB1_FLAG - SYNC_V4_TO_C5_FLAG
                )
                dsFreeFlag = SYNC_C4_TO_V3_FLAG + (fixTaskId % 2) * (
                    SYNC_C4_TO_V3_DB1_FLAG - SYNC_C4_TO_V3_FLAG
                )
                pFreeFlag = SYNC_C5_TO_V4_FLAG + (fixTaskId % 2) * (
                    SYNC_C5_TO_V4_DB1_FLAG - SYNC_C5_TO_V4_FLAG
                )
            pl.system.wait_cross_core(pipe=pl.PipeType.MTE1, event_id=pReadyFlag)
            iterate_mm_pdy(
                constInfo,
                fixInfo,
                p_t_l1.current(),
                do_fix,
                left,
                right,
                dv_acc0,
                dv_acc1,
                fixInfo.dkvAcc,
                None,
                None,
                slotState,
            )
            if earlyDv:
                # AscendC issues dV FIX inside C5, before releasing P and
                # waiting for dS. The terminal-task Final was set above.
                if fixInfo.flushDkv == 1:
                    flush_dv(constInfo, fixInfo, tensor_dv_ws, dv_acc0, dv_acc1)
                    if FAG_CORE_BALANCE_DEBUG:
                        debugFlushes = debugFlushes + 1
            pl.system.set_cross_core(pipe=pl.PipeType.MTE1, event_id=pFreeFlag)
            # dV uses P/dO only; dS becomes a dependency at dQ.
            pl.system.wait_cross_core(pipe=pl.PipeType.MTE1, event_id=dsReadyFlag)
            iterate_mm_dsk(
                constInfo,
                fixInfo,
                tensor_k_nt,
                tensor_dq_ws,
                fixInfo.loadKV,
                ds_l1.current(),
                k_l1_n,
                left,
                right,
                acc,
                mm1_res.current(),
                cBlockIdx,
                acc_n64,
                slotState,
                lateKSlot,
            )
            if d_align <= 128 or (
                template == Tmpl.BN2GS1S2
                and d_align == 192
                and dv_align == 128
                and (
                    swizzle == 0
                    or (
                        swizzle == 1
                        and deter == 0
                        and layout == 0
                        and (mask_mode == 0 or mask_mode == 3)
                        and sink == 0
                    )
                )
            ):
                # 64/128 and D192/Dv128 retain dK across the actual KV-owner
                # segment, then flush it together with dV to FP32 workspace.
                iterate_mm_dsq(
                    constInfo,
                    fixInfo,
                    ds_t_l1.current(),
                    q_fix,
                    left,
                    right,
                    dk_acc0,
                    dk_acc1,
                    fixInfo.dkvAcc,
                    None,
                    None,
                    slotState,
                    fixTaskId % PRELOAD_TIMES,
                )
            else:
                # Other wide-D paths use acc as non-resident dK scratch.
                iterate_mm_dsq(
                    constInfo,
                    fixInfo,
                    ds_t_l1.current(),
                    q_fix,
                    left,
                    right,
                    acc,
                    acc,
                    fixInfo.dkvAcc,
                    tensor_dk_ws,
                    tensor_q,
                )
            needFlush = fixInfo.flushDkv
            if fixTaskId >= nFetched - 1:
                needFlush = 1
            if needFlush == 1:
                if earlyDv:
                    # dV was already issued immediately after C5.
                    flush_dk(constInfo, fixInfo, tensor_dk_ws, dk_acc0, dk_acc1)
                elif d_align <= 128 or (
                    template == Tmpl.BN2GS1S2
                    and d_align == 192
                    and dv_align == 128
                    and (
                        swizzle == 0
                        or (
                            swizzle == 1
                            and deter == 0
                            and layout == 0
                            and (mask_mode == 0 or mask_mode == 3)
                            and sink == 0
                        )
                    )
                ):
                    # Both resident outputs complete the same owner segment.
                    flush_dkv(
                        constInfo,
                        fixInfo,
                        tensor_dk_ws,
                        tensor_dv_ws,
                        dk_acc0,
                        dk_acc1,
                        dv_acc0,
                        dv_acc1,
                    )
                else:
                    # Other wide-D paths already store dK per task.
                    flush_dv(constInfo, fixInfo, tensor_dv_ws, dv_acc0, dv_acc1)
            pl.system.set_cross_core(pipe=pl.PipeType.MTE1, event_id=dsFreeFlag)
        # 第一个 gIdx<0 的轮次只消费最后一个后半段；空核无需任何 wait。
        if gIdx < 0:
            break
        gIdx = nextGIdx
        taskId = taskId + 1

    if FAG_CORE_BALANCE_DEBUG and (
        template == Tmpl.BN2GS1S2
        and d_align == 192
        and dv_align == 128
        and swizzle == 1
        and deter == 0
        and layout == 0
        and (mask_mode == 0 or mask_mode == 3)
        and sink == 0
    ):
        if FAG_CORE_INDEX_DEBUG:
            debugRemainder = debugTasks % 16
            if debugRemainder > 0:
                pl.printf(
                    "FAGIDX side=PTO core=%d first=%d count=%d idx=%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d\n",
                    cBlockIdx,
                    debugTasks - debugRemainder,
                    debugRemainder,
                    debugIndices.values[0],
                    debugIndices.values[1],
                    debugIndices.values[2],
                    debugIndices.values[3],
                    debugIndices.values[4],
                    debugIndices.values[5],
                    debugIndices.values[6],
                    debugIndices.values[7],
                    debugIndices.values[8],
                    debugIndices.values[9],
                    debugIndices.values[10],
                    debugIndices.values[11],
                    debugIndices.values[12],
                    debugIndices.values[13],
                    debugIndices.values[14],
                    debugIndices.values[15],
                )
        # Drain this AIC only; do not make fast cores wait at a cross-core
        # barrier before reading the timestamp. Printed timings are diagnostic.
        pl.system.bar_all()
        debugElapsed = pl.get_cycle() - debugStart
        pl.printf(
            "FAGCORE side=PTO core=%d tasks=%d late=%d sum_mn=%d sum_m=%d sum_n=%d kv_load=%d flush=%d first=%d last=%d begin=%d end=%d ticks=%d\n",
            cBlockIdx,
            debugTasks,
            debugLateTasks,
            debugSumMN,
            debugSumM,
            debugSumN,
            debugKvLoads,
            debugFlushes,
            debugFirst,
            debugLast,
            blockStart,
            blockEnd,
            debugElapsed,
        )


def _run_preload3_cube_swizzle(
    constInfo,
    sched,
    gm,
    buf,
    runInfos,
):
    cBlockIdx = sched.cBlockIdx
    coreNum = sched.coreNum
    blockStart = sched.blockStart
    blockEnd = sched.blockEnd
    numBlocks = sched.numBlocks
    cuQ = sched.cuQ
    cuKv = sched.cuKv
    usedQ = sched.usedQ
    usedKv = sched.usedKv
    batchCursor = init_tnd_batch_cursor()
    tensor_q = gm.tensor_q
    tensor_k = gm.tensor_k
    tensor_k_nt = gm.tensor_k_nt
    tensor_dy = gm.tensor_dy
    tensor_v = gm.tensor_v
    tensor_dq_ws = gm.tensor_dq_ws
    tensor_dk_ws = gm.tensor_dk_ws
    tensor_dv_ws = gm.tensor_dv_ws
    mm1_res = buf.mm1_res
    mm2_res = buf.mm2_res
    q_l1 = buf.q_l1
    k_l1 = buf.k_l1
    k_l1_n = buf.k_l1_n
    v_l1 = buf.v_l1
    do_l1 = buf.do_l1
    q_l1_dk = buf.q_l1_dk
    do_l1_dv = buf.do_l1_dv
    left = buf.left
    right = buf.right
    acc = buf.acc
    acc_n64 = acc
    if (
        template == Tmpl.BN2GS1S2
        and d_align == 192
        and dv_align == 128
        and swizzle == 1
        and deter == 0
        and not (layout == 0 and mask_mode == 3 and sink == 0)
    ):
        # The fixed-layout causal specialization stays in cube_normal.
        # Other normal swizzle keys retain this two-round pipeline and its
        # automatic L0A/L1 synchronization, with a resident dK/dV allocation.
        acc_n64 = make_l0c_acc_n64()
    dk_acc0 = buf.dk_acc0
    dv_acc0 = buf.dv_acc0
    dk_acc1 = buf.dk_acc1
    dv_acc1 = buf.dv_acc1
    ds_l1 = buf.ds_l1
    ds_t_l1 = buf.ds_t_l1
    p_t_l1 = buf.p_t_l1
    earlyScores = use_swizzle_d128_stages()
    ring = 4 if earlyScores else PRELOAD_TIMES
    slotState = 0
    if earlyScores:
        slotState = make_swizzle_d128_slot_state()
        lateQ = make_qdo_d128_swizzle_no_sync(False)
        lateDo = make_qdo_d128_swizzle_no_sync(True)
    preloadDenseQDo = use_swizzle_d128_qdo_preload() or (
        template == Tmpl.BN2GS1S2
        and d_align == 192
        and dv_align == 128
        and swizzle == 1
        and deter == 0
        and layout == 0
        and mask_mode == 0
        and sink == 0
    )
    if earlyScores:
        # Single-slot swizzle: MTE1 waits for both AIV writers. Return P
        # after C5 and dS after C4. Keep the Vector writers and L0 locks.
        ds_l1 = make_ds_l1_no_sync()
        ds_t_l1 = make_ds_t_l1_no_sync()
        p_t_l1 = make_p_t_l1_no_sync()
    if preloadDenseQDo:
        # Writers stay one valid task ahead of C1/C2. The independent late
        # readers still consume task N-2 before its Q/dO slot is overwritten.
        q_for_mm = make_q_l1()
        do_for_mm = make_do_l1()
    taskId = 0
    localIdx = 0
    denseCursor = blockStart
    isLastLoop = 0
    drainDone = 0
    nFetched = 0
    if preloadDenseQDo:
        # Fetch stays outside runtime conditionals: next_work_gidx contains
        # early returns which must not be nested under a loop-carried guard.
        gIdx = next_work_gidx(
            constInfo,
            cBlockIdx,
            coreNum,
            blockStart,
            blockEnd,
            0,
            denseCursor,
            numBlocks,
            cuQ,
            cuKv,
            usedQ,
            usedKv,
            batchCursor,
        )
        if gIdx >= 0:
            firstInfo = runInfos[0]
            set_run_info(
                constInfo,
                firstInfo,
                0,
                gIdx,
                0,
                0,
                cuQ,
                cuKv,
                usedQ,
                usedKv,
                batchCursor,
            )
            apply_l0c_s2(constInfo, runInfos, firstInfo, 0, ring)
            # Reserve slot0 now; C2/C1 load Q0/dO0 immediately before
            # their current K/V, then issue the next task's Q/dO prefetch.
            q_l1.next()
            do_l1.next()
            nFetched = 1
            if swizzle == 0 or constInfo.normalSwizzleEnabled == 0:
                denseCursor = gIdx + 1
        else:
            denseCursor = blockEnd
    while True:
        if preloadDenseQDo:
            if gIdx < 0:
                isLastLoop = 1
        else:
            # 取块调用放在运行期条件外：swizzle 分支内部含运行期 if/return，嵌在
            # ``if isLastLoop == 0`` 内会触发 loop-carried phi 断裂（de5ddd541
            # 重构后 GS1S2+swizzle 上板卡死，见 0902 教训）；条件内只保留简单
            # 变量拷贝——与重构前 fetch_work_gidx 模式同构的最小防护形态。
            fetchedGIdx = next_work_gidx(
                constInfo,
                cBlockIdx,
                coreNum,
                blockStart,
                blockEnd,
                localIdx,
                denseCursor,
                numBlocks,
                cuQ,
                cuKv,
                usedQ,
                usedKv,
                batchCursor,
            )
            gIdx = pl.const(-1, pl.DT_INT64)
            if isLastLoop == 0:
                gIdx = fetchedGIdx
                if gIdx < 0:
                    isLastLoop = 1
                    # Keep the unconditional fetch, but do not rescan sparse tails
                    # in the two remaining preload3 drain iterations.
                    if swizzle == 0 or constInfo.normalSwizzleEnabled == 0:
                        denseCursor = blockEnd
                else:
                    if swizzle == 0 or constInfo.normalSwizzleEnabled == 0:
                        denseCursor = gIdx + 1
        doFix = 0
        mm2_cur = mm2_res.next()
        mm1_cur = mm1_res.next()
        if preloadDenseQDo:
            q_cur = q_for_mm.current()
            do_cur = do_for_mm.current()
            if gIdx >= 0:
                q_cur = q_for_mm.next()
                do_cur = do_for_mm.next()
        else:
            q_cur = q_l1.next()
            do_cur = do_l1.next()
            if gIdx >= 0:
                curInfo = runInfos[taskId % ring]
                set_run_info(
                    constInfo,
                    curInfo,
                    taskId,
                    gIdx,
                    0,
                    localIdx,
                    cuQ,
                    cuKv,
                    usedQ,
                    usedKv,
                    batchCursor,
                )
                nFetched = nFetched + 1
                apply_l0c_s2(constInfo, runInfos, curInfo, taskId, ring)
        fixInfo = runInfos[0]
        q_fix = q_l1.current()
        do_fix = do_l1.current()
        mm1_cur = mm1_res.current()
        if taskId > 1:
            doFix = 1
            fixInfo = runInfos[(taskId + ring - 2) % ring]
            if not earlyScores:
                q_fix = q_l1_dk.next()
                do_fix = do_l1_dv.next()
        if not earlyScores:
            if doFix == 1:
                dsReadyFlag = SYNC_V3_TO_C3_FLAG
                pReadyFlag = SYNC_V4_TO_C5_FLAG
                dsFreeFlag = SYNC_C4_TO_V3_FLAG
                pFreeFlag = SYNC_C5_TO_V4_FLAG
                if d_align <= 128 and swizzle == 0:
                    # This stage consumes taskId-2; its parity equals taskId's.
                    # Each view owns a cursor and advances once per valid task.
                    ds_l1.next()
                    ds_t_l1.next()
                    p_t_l1.next()
                    dsReadyFlag = SYNC_V3_TO_C3_FLAG + (taskId % 2) * (
                        SYNC_V3_TO_C3_DB1_FLAG - SYNC_V3_TO_C3_FLAG
                    )
                    pReadyFlag = SYNC_V4_TO_C5_FLAG + (taskId % 2) * (
                        SYNC_V4_TO_C5_DB1_FLAG - SYNC_V4_TO_C5_FLAG
                    )
                    dsFreeFlag = SYNC_C4_TO_V3_FLAG + (taskId % 2) * (
                        SYNC_C4_TO_V3_DB1_FLAG - SYNC_C4_TO_V3_FLAG
                    )
                    pFreeFlag = SYNC_C5_TO_V4_FLAG + (taskId % 2) * (
                        SYNC_C5_TO_V4_DB1_FLAG - SYNC_C5_TO_V4_FLAG
                    )
                pl.system.wait_cross_core(pipe=pl.PipeType.MTE1, event_id=pReadyFlag)
                iterate_mm_pdy(
                    constInfo,
                    fixInfo,
                    p_t_l1.current(),
                    do_fix,
                    left,
                    right,
                    dv_acc0,
                    dv_acc1,
                    fixInfo.dkvAcc,
                )
                pl.system.set_cross_core(pipe=pl.PipeType.MTE1, event_id=pFreeFlag)
                # dV uses P/dO only; dS becomes a dependency at dQ.
                pl.system.wait_cross_core(pipe=pl.PipeType.MTE1, event_id=dsReadyFlag)
                iterate_mm_dsk(
                    constInfo,
                    fixInfo,
                    tensor_k_nt,
                    tensor_dq_ws,
                    fixInfo.loadKV,
                    ds_l1.current(),
                    k_l1_n,
                    left,
                    right,
                    acc,
                    mm1_cur,
                    cBlockIdx,
                    acc_n64,
                )
                if d_align <= 128 or (
                    template == Tmpl.BN2GS1S2
                    and d_align == 192
                    and dv_align == 128
                    and (
                        swizzle == 0
                        or (
                            swizzle == 1
                            and deter == 0
                            and not (layout == 0 and mask_mode == 3 and sink == 0)
                        )
                    )
                ):
                    # 窄档（64/128）：dK 常驻 L0C（单 D 分块一个槽），跨 s1 累加，
                    # 到 flush 时由 flush_dkv 一并写回 fp32 workspace
                    iterate_mm_dsq(
                        constInfo,
                        fixInfo,
                        ds_t_l1.current(),
                        q_fix,
                        left,
                        right,
                        dk_acc0,
                        dk_acc1,
                        fixInfo.dkvAcc,
                    )
                else:
                    # 192 档 dK 不驻留、复用 acc 的两个槽作 mm4 scratch
                    iterate_mm_dsq(
                        constInfo,
                        fixInfo,
                        ds_t_l1.current(),
                        q_fix,
                        left,
                        right,
                        acc,
                        acc,
                        fixInfo.dkvAcc,
                        tensor_dk_ws,
                        tensor_q,
                    )
                needFlush = fixInfo.flushDkv
                if taskId - 2 >= nFetched - 1:
                    needFlush = 1
                if needFlush == 1:
                    if d_align <= 128 or (
                        template == Tmpl.BN2GS1S2
                        and d_align == 192
                        and dv_align == 128
                        and (
                            swizzle == 0
                            or (
                                swizzle == 1
                                and deter == 0
                                and not (layout == 0 and mask_mode == 3 and sink == 0)
                            )
                        )
                    ):
                        # 窄档：dK/dV 都常驻 L0C，这里一起累加回 ws
                        flush_dkv(
                            constInfo,
                            fixInfo,
                            tensor_dk_ws,
                            tensor_dv_ws,
                            dk_acc0,
                            dk_acc1,
                            dv_acc0,
                            dv_acc1,
                            gm.tensor_dv_direct,
                        )
                    else:
                        # 192 档：dK 已每块 atomic 进 ws、不驻留 L0C，这里只有 dV 还常驻，单独累加回 ws。
                        flush_dv(constInfo, fixInfo, tensor_dv_ws, dv_acc0, dv_acc1)
                pl.system.set_cross_core(pipe=pl.PipeType.MTE1, event_id=dsFreeFlag)
        loadCurrentQDo = 1
        copyNextQDo = 0
        nextInfo = runInfos[0]
        if preloadDenseQDo:
            # With three descriptors N-2 has already retired. With four,
            # N+1 writes a separate descriptor and the fourth Q/dO slot.
            fetchedNextGIdx = next_work_gidx(
                constInfo,
                cBlockIdx,
                coreNum,
                blockStart,
                blockEnd,
                localIdx + 1,
                denseCursor,
                numBlocks,
                cuQ,
                cuKv,
                usedQ,
                usedKv,
                batchCursor,
            )
            nextGIdx = pl.const(-1, pl.DT_INT64)
            if isLastLoop == 0:
                nextGIdx = fetchedNextGIdx
            nextInfo = runInfos[(taskId + 1) % ring]
            if nextGIdx >= 0:
                set_run_info(
                    constInfo,
                    nextInfo,
                    taskId + 1,
                    nextGIdx,
                    0,
                    localIdx + 1,
                    cuQ,
                    cuKv,
                    usedQ,
                    usedKv,
                    batchCursor,
                )
                apply_l0c_s2(constInfo, runInfos, nextInfo, taskId + 1, ring)
                q_l1.next()
                do_l1.next()
                nFetched = nFetched + 1
                if swizzle == 0 or constInfo.normalSwizzleEnabled == 0:
                    denseCursor = nextGIdx + 1
            else:
                denseCursor = blockEnd
            loadCurrentQDo = taskId == 0
            copyNextQDo = nextGIdx >= 0
        # ASC waits for Vector(N-1) on FIX. In the original two-slot
        # schedule the matching Vector task is N-2.
        scoreDelay = 1 if earlyScores else 2
        if gIdx >= 0:
            curInfo = runInfos[taskId % ring]
            scoreSlot = 0
            kSlot = 0
            if earlyScores:
                # Only the current KV change advances K. Q/dO prefetch is independent.
                scoreSlot = taskId % ring
                if curInfo.loadKV == 1:
                    slotState.k_writer_slot = (slotState.k_writer_slot + 1) % 3
                kSlot = slotState.k_writer_slot
                slotState.k_slots[scoreSlot] = kSlot
            if taskId >= scoreDelay:
                pl.system.wait_cross_core(
                    pipe=pl.PipeType.FIX,
                    event_id=SYNC_V2_TO_C2_FLAG[taskId % 2],
                )
            iterate_mm_qk(
                constInfo,
                curInfo,
                tensor_q,
                tensor_k,
                q_cur,
                k_l1,
                left,
                right,
                acc,
                mm2_cur,
                curInfo.loadKV,
                loadCurrentQDo,
                copyNextQDo,
                nextInfo,
                q_l1.current(),
                slotState,
                scoreSlot,
                kSlot,
            )
            pl.system.set_cross_core(
                pipe=pl.PipeType.FIX,
                event_id=SYNC_C2_TO_V2_FLAG[taskId % 2],
            )
            if taskId >= scoreDelay:
                pl.system.wait_cross_core(
                    pipe=pl.PipeType.FIX,
                    event_id=SYNC_V2_TO_C1_FLAG[taskId % 2],
                )
            iterate_mm_dyv(
                constInfo,
                curInfo,
                tensor_dy,
                tensor_v,
                do_cur,
                v_l1,
                left,
                right,
                acc,
                mm1_cur,
                curInfo.loadKV,
                loadCurrentQDo,
                copyNextQDo,
                nextInfo,
                do_l1.current(),
                slotState,
                scoreSlot,
                kSlot,
            )
            pl.system.set_cross_core(
                pipe=pl.PipeType.FIX,
                event_id=SYNC_C1_TO_V2_FLAG[taskId % 2],
            )
        if earlyScores:
            if doFix == 1:
                # ASC ProcessPreloadTwoTimes: retire N-2 after both scores.
                # The valid successor has already set flushDkv. Last tasks
                # default to a final flush even on the second drain.
                pl.system.wait_cross_core(
                    pipe=pl.PipeType.MTE1, event_id=SYNC_V4_TO_C5_FLAG
                )
                lateSlot = (taskId + ring - 2) % ring
                lateKSlot = slotState.k_slots[lateSlot]
                doTile = lateDo[lateSlot]
                doId = slotState.do_ids[lateSlot]
                pl.system.mutex_lock(pipe=pl.PipeType.MTE1, mutex_id=doId)
                iterate_mm_pdy(
                    constInfo,
                    fixInfo,
                    p_t_l1.current(),
                    doTile,
                    left,
                    right,
                    dv_acc0,
                    dv_acc1,
                    fixInfo.dkvAcc,
                )
                pl.system.mutex_unlock(pipe=pl.PipeType.MTE1, mutex_id=doId)
                if fixInfo.flushDkv == 1:
                    if constInfo.wholeDkvOwner:
                        pl.store(
                            tensor_dv_ws,
                            dv_acc0.current(),
                            [fixInfo.idx0KV, fixInfo.keyOffset, fixInfo.idx2KV, 0],
                            order=[1, 3],
                            atomic=pl.AtomicType.AtomicNone,
                            phase=pl.STPhase.Final,
                        )
                    else:
                        flush_dv(constInfo, fixInfo, tensor_dv_ws, dv_acc0, dv_acc1)
                pl.system.set_cross_core(
                    pipe=pl.PipeType.MTE1, event_id=SYNC_C5_TO_V4_FLAG
                )
                pl.system.wait_cross_core(
                    pipe=pl.PipeType.MTE1, event_id=SYNC_V3_TO_C3_FLAG
                )
                iterate_mm_dsk(
                    constInfo,
                    fixInfo,
                    tensor_k_nt,
                    tensor_dq_ws,
                    fixInfo.loadKV,
                    ds_l1.current(),
                    k_l1_n,
                    left,
                    right,
                    acc,
                    mm1_cur,
                    cBlockIdx,
                    acc_n64,
                    slotState,
                    lateKSlot,
                )
                qTile = lateQ[lateSlot]
                qId = slotState.q_ids[lateSlot]
                pl.system.mutex_lock(pipe=pl.PipeType.MTE1, mutex_id=qId)
                iterate_mm_dsq(
                    constInfo,
                    fixInfo,
                    ds_t_l1.current(),
                    qTile,
                    left,
                    right,
                    dk_acc0,
                    dk_acc1,
                    fixInfo.dkvAcc,
                )
                pl.system.mutex_unlock(pipe=pl.PipeType.MTE1, mutex_id=qId)
                if fixInfo.flushDkv == 1:
                    if constInfo.wholeDkvOwner:
                        pl.store(
                            tensor_dk_ws,
                            dk_acc0.current(),
                            [fixInfo.idx0KV, fixInfo.keyOffset, fixInfo.idx2KV, 0],
                            order=[1, 3],
                            atomic=pl.AtomicType.AtomicNone,
                            phase=pl.STPhase.Final,
                        )
                    else:
                        flush_dk(constInfo, fixInfo, tensor_dk_ws, dk_acc0, dk_acc1)
                pl.system.set_cross_core(
                    pipe=pl.PipeType.MTE1, event_id=SYNC_C4_TO_V3_FLAG
                )
        if isLastLoop == 1:
            drainDone = drainDone + 1
            if drainDone >= 2:
                break
        if gIdx >= 0:
            taskId = taskId + 1
            localIdx = localIdx + 1
        else:
            if isLastLoop == 1:
                taskId = taskId + 1
                localIdx = localIdx + 1
        if preloadDenseQDo:
            gIdx = nextGIdx


def _run_preload3_vector_normal(
    constInfo,
    sched,
    gm,
    buf,
    runInfos,
    sink,
):
    cBlockIdx = sched.cBlockIdx
    coreNum = sched.coreNum
    blockStart = sched.blockStart
    blockEnd = sched.blockEnd
    numBlocks = sched.numBlocks
    cuQ = sched.cuQ
    cuKv = sched.cuKv
    usedQ = sched.usedQ
    usedKv = sched.usedKv
    batchCursor = init_tnd_batch_cursor()
    subIdx = sched.subIdx
    v1w = sched.v1w
    tensor_y = gm.tensor_y
    tensor_dy = gm.tensor_dy
    tensor_lse = gm.tensor_lse
    tensor_mask = gm.tensor_mask
    tensor_sfmg_ws = gm.tensor_sfmg_ws
    mm1_res = buf.mm1_res
    mm2_res = buf.mm2_res
    y_ub = buf.y_ub
    dy_ub = buf.dy_ub
    ds_out_ub = buf.ds_out_ub
    p_out_ub = buf.p_out_ub
    sfmg_ub = buf.sfmg_ub
    lse_ub = buf.lse_ub
    mask_ub = buf.mask_ub
    mask_pre_ub = buf.mask_pre_ub
    tensor_sinks = gm.tensor_sinks
    tensor_dsink_ws = gm.tensor_dsink_ws
    sink_part_ub = buf.sink_part_ub
    aivIdx = pl.get_block_idx()
    ds_l1 = buf.ds_l1
    p_l1 = buf.p_l1
    taskId = 0
    localIdx = 0
    denseCursor = blockStart
    isLastLoop = 0
    drainDone = 0
    nFetched = 0
    # Copy the current LSE and precomputed SFMG, then consume the
    # preceding task. Keep the two physical P/dS slots on non-swizzle GS.
    earlyScores = use_swizzle_d128_stages() or use_gs_tnd_band_d128()
    vectorDelay = 2
    if earlyScores or (
        template == Tmpl.BN2GS1S2
        and d_align == 192
        and dv_align == 128
        and swizzle == 1
        and deter == 0
        and layout == 0
        and (mask_mode == 0 or mask_mode == 3)
        and sink == 0
    ):
        vectorDelay = 1
        sfmg_prefetch = make_sfmg_prefetch_ub(v1w)
    while True:
        if vectorDelay == 2:
            mm2_res.next()
            mm1_res.next()
        # Inline V1 stays at its original point. With preSfmg enabled, the
        # selected one-round pipeline prepares SFMG with the current task's
        # LSE below; V2/V3 consume the previous input slot.
        if taskId >= vectorDelay:
            prevInfo = runInfos[(taskId + PRELOAD_TIMES - vectorDelay) % PRELOAD_TIMES]
            if vectorDelay == 1:
                if constInfo.enablePreSfmg == 0:
                    process_vec1(
                        constInfo,
                        prevInfo,
                        subIdx,
                        tensor_y,
                        tensor_dy,
                        tensor_sfmg_ws,
                        y_ub,
                        dy_ub,
                        sfmg_ub.current(),
                        v1w,
                    )
            else:
                process_vec1(
                    constInfo,
                    prevInfo,
                    subIdx,
                    tensor_y,
                    tensor_dy,
                    tensor_sfmg_ws,
                    y_ub,
                    dy_ub,
                    sfmg_ub.current(),
                    v1w,
                )
        # 取块调用条件外化（与 cube 侧同因）：复杂调用嵌运行期条件触发
        # loop-carried phi 断裂；条件内仅简单变量拷贝。
        fetchedGIdx = next_work_gidx(
            constInfo,
            cBlockIdx,
            coreNum,
            blockStart,
            blockEnd,
            localIdx,
            denseCursor,
            numBlocks,
            cuQ,
            cuKv,
            usedQ,
            usedKv,
            batchCursor,
        )
        gIdx = pl.const(-1, pl.DT_INT64)
        if isLastLoop == 0:
            gIdx = fetchedGIdx
            if gIdx < 0:
                isLastLoop = 1
                if swizzle == 0 or constInfo.normalSwizzleEnabled == 0:
                    denseCursor = blockEnd
            else:
                if swizzle == 0 or constInfo.normalSwizzleEnabled == 0:
                    denseCursor = gIdx + 1
        skipPipe = 0
        if skipPipe == 0:
            if gIdx >= 0:
                curInfo = runInfos[taskId % PRELOAD_TIMES]
                set_run_info(
                    constInfo,
                    curInfo,
                    taskId,
                    gIdx,
                    subIdx,
                    localIdx,
                    cuQ,
                    cuKv,
                    usedQ,
                    usedKv,
                    batchCursor,
                )
                nFetched = nFetched + 1
                apply_l0c_s2(constInfo, runInfos, curInfo, taskId, PRELOAD_TIMES)
                if vectorDelay == 2:
                    lse_ub.next()
                else:
                    prefetch_vec_lse(constInfo, curInfo, tensor_lse, lse_ub.next())
                    if constInfo.enablePreSfmg == 1:
                        process_vec1(
                            constInfo,
                            curInfo,
                            subIdx,
                            tensor_y,
                            tensor_dy,
                            tensor_sfmg_ws,
                            y_ub,
                            dy_ub,
                            sfmg_prefetch.next(),
                            v1w,
                        )
            vecInfo = runInfos[0]
            lse_t = lse_ub.current()
            needSyncDkMM = 0
            setV2C = 1
            if vectorDelay == 1 and not earlyScores:
                setV2C = 0
            doVec = 0
            vecEventTaskId = taskId
            if taskId >= vectorDelay:
                doVec = 1
                vecInfo = runInfos[
                    (taskId + PRELOAD_TIMES - vectorDelay) % PRELOAD_TIMES
                ]
                if vectorDelay == 1:
                    vecEventTaskId = taskId - 1
                if d_align <= 128 and swizzle == 0:
                    # Slots 0/1 have no previous consumer on their first use.
                    if taskId >= vectorDelay + 2:
                        needSyncDkMM = 1
                else:
                    if taskId > vectorDelay:
                        needSyncDkMM = 1
                if isLastLoop == 1:
                    setV2C = 0
            if doVec == 1:
                dsReadyFlag = SYNC_V3_TO_C3_FLAG
                pReadyFlag = SYNC_V4_TO_C5_FLAG
                dsFreeFlag = SYNC_C4_TO_V3_FLAG
                pFreeFlag = SYNC_C5_TO_V4_FLAG
                if d_align <= 128 and swizzle == 0:
                    ds_l1.next()
                    p_l1.next()
                    dsReadyFlag = SYNC_V3_TO_C3_FLAG + (vecEventTaskId % 2) * (
                        SYNC_V3_TO_C3_DB1_FLAG - SYNC_V3_TO_C3_FLAG
                    )
                    pReadyFlag = SYNC_V4_TO_C5_FLAG + (vecEventTaskId % 2) * (
                        SYNC_V4_TO_C5_DB1_FLAG - SYNC_V4_TO_C5_FLAG
                    )
                    dsFreeFlag = SYNC_C4_TO_V3_FLAG + (vecEventTaskId % 2) * (
                        SYNC_C4_TO_V3_DB1_FLAG - SYNC_C4_TO_V3_FLAG
                    )
                    pFreeFlag = SYNC_C5_TO_V4_FLAG + (vecEventTaskId % 2) * (
                        SYNC_C5_TO_V4_DB1_FLAG - SYNC_C5_TO_V4_FLAG
                    )
                if vectorDelay == 1:
                    mm2_t = mm2_res.next()
                    mm1_t = mm1_res.next()
                    # A valid current task has just advanced the input writers.
                    # The single drain has no new input and consumes the last
                    # current slot instead of the preceding task's slot.
                    lse_t = lse_ub.current()
                    if gIdx >= 0:
                        lse_t = lse_ub.previous()
                else:
                    mm2_t = mm2_res.current()
                    mm1_t = mm1_res.current()
                    lse_t = lse_ub.previous()
                pl.system.wait_cross_core(
                    pipe=pl.PipeType.V,
                    event_id=SYNC_C2_TO_V2_FLAG[vecEventTaskId % 2],
                )
                if mask_mode != 0:
                    process_vec2(
                        constInfo,
                        vecInfo,
                        subIdx,
                        tensor_lse,
                        mm2_t,
                        lse_t,
                        tensor_mask,
                        mask_ub.current(),
                        mask_pre_ub.current(),
                        vectorDelay == 1,
                    )
                else:
                    process_vec2(
                        constInfo,
                        vecInfo,
                        subIdx,
                        tensor_lse,
                        mm2_t,
                        lse_t,
                        tensor_lse,
                        mask_ub.current(),
                        mask_pre_ub.current(),
                        vectorDelay == 1,
                    )
                pl.system.wait_cross_core(
                    pipe=pl.PipeType.V,
                    event_id=SYNC_C1_TO_V2_FLAG[vecEventTaskId % 2],
                )
                if needSyncDkMM == 1:
                    pl.system.wait_cross_core(pipe=pl.PipeType.MTE3, event_id=pFreeFlag)
                process_vec4(
                    constInfo,
                    vecInfo,
                    subIdx,
                    p_l1.current(),
                    mm2_t,
                    p_out_ub.current(),
                )
                pl.system.set_cross_core(pipe=pl.PipeType.MTE3, event_id=pReadyFlag)
                if needSyncDkMM == 1:
                    pl.system.wait_cross_core(
                        pipe=pl.PipeType.MTE3, event_id=dsFreeFlag
                    )
                sfmg_t = sfmg_ub.current()
                if vectorDelay == 1:
                    if constInfo.enablePreSfmg == 1:
                        sfmg_t = sfmg_prefetch.current()
                        if gIdx >= 0:
                            sfmg_t = sfmg_prefetch.previous()
                process_vec3(
                    constInfo,
                    vecInfo,
                    subIdx,
                    ds_l1.current(),
                    mm1_t,
                    mm2_t,
                    sfmg_t,
                    ds_out_ub.current(),
                )
                # GS1S2 C3/C4 read L1 and write GM/L0C, not mm1/mm2 UB.
                # dsink is computed here before the set_cross_core, consistent with BN2.
                if sink == 1:
                    headQ = vecInfo.n2oIdx * constInfo.gSize + vecInfo.goIdx
                    sink_val = pl.getval(tensor_sinks, headQ)
                    process_sink_partial(
                        constInfo,
                        vecInfo,
                        tensor_dsink_ws,
                        aivIdx,
                        mm2_t,
                        mm1_t,
                        lse_t,
                        sink_part_ub.current(),
                        sink_val,
                    )
                if not use_swizzle_d128_stages():
                    pl.system.set_cross_core(
                        pipe=pl.PipeType.MTE3, event_id=dsReadyFlag
                    )
                if setV2C == 1:
                    pl.system.set_cross_core(
                        pipe=pl.PipeType.V,
                        event_id=SYNC_V2_TO_C1_FLAG[taskId % 2],
                    )
                    pl.system.set_cross_core(
                        pipe=pl.PipeType.V,
                        event_id=SYNC_V2_TO_C2_FLAG[taskId % 2],
                    )
                if use_swizzle_d128_stages():
                    # ASC ProcessPreloadTwoTimes publishes the two score
                    # releases on V before publishing dS ready on MTE3.
                    pl.system.set_cross_core(
                        pipe=pl.PipeType.MTE3, event_id=dsReadyFlag
                    )
        if isLastLoop == 1:
            drainDone = drainDone + 1
            if drainDone >= vectorDelay:
                if nFetched > 0:
                    dsFreeFlag = SYNC_C4_TO_V3_FLAG
                    pFreeFlag = SYNC_C5_TO_V4_FLAG
                    if d_align <= 128 and swizzle == 0:
                        dsFreeFlag = SYNC_C4_TO_V3_FLAG + ((nFetched - 1) % 2) * (
                            SYNC_C4_TO_V3_DB1_FLAG - SYNC_C4_TO_V3_FLAG
                        )
                        pFreeFlag = SYNC_C5_TO_V4_FLAG + ((nFetched - 1) % 2) * (
                            SYNC_C5_TO_V4_DB1_FLAG - SYNC_C5_TO_V4_FLAG
                        )
                    pl.system.wait_cross_core(pipe=pl.PipeType.MTE3, event_id=pFreeFlag)
                    pl.system.wait_cross_core(
                        pipe=pl.PipeType.MTE3, event_id=dsFreeFlag
                    )
                if d_align <= 128 and swizzle == 0:
                    if nFetched > 1:
                        # Both slots retain a final consumer token; consume
                        # the penultimate task's slot before leaving the loop.
                        dsFreeFlag = SYNC_C4_TO_V3_FLAG + ((nFetched - 2) % 2) * (
                            SYNC_C4_TO_V3_DB1_FLAG - SYNC_C4_TO_V3_FLAG
                        )
                        pFreeFlag = SYNC_C5_TO_V4_FLAG + ((nFetched - 2) % 2) * (
                            SYNC_C5_TO_V4_DB1_FLAG - SYNC_C5_TO_V4_FLAG
                        )
                        pl.system.wait_cross_core(
                            pipe=pl.PipeType.MTE3, event_id=pFreeFlag
                        )
                        pl.system.wait_cross_core(
                            pipe=pl.PipeType.MTE3, event_id=dsFreeFlag
                        )
                break
        if gIdx >= 0:
            taskId = taskId + 1
            localIdx = localIdx + 1
        else:
            if isLastLoop == 1:
                taskId = taskId + 1
                localIdx = localIdx + 1


def prime_tnd_cursor_bn2(ci, sched, cursor):
    # Single-tile BN2 has G=1. Its v3 batch[6] is the same rectangular
    # tndPrefixSum used by ASC SetOptionalInfo, including empty batches.
    # This seeds only the task cursor. Dropout uses a separate aligned area.
    if layout == 1 and is_bn2_multiblk == 0 and bn2_need_zero == 1 and sink == 0:
        geometry = pl.make_tuple(
            normalMetadataWords=ci.metadataWordCount,
            bSize=ci.bSize,
            n1Size=ci.n1Size,
            gSize=ci.gSize,
        )
        prime_tnd_cursor_bn2s2(geometry, sched, cursor)


def fetch_bn2_cube_task(ci, sched, info, task, cursor, batch_cursor):
    gidx, cursor = fetch_work_gidx(
        ci,
        sched.meta,
        sched.fagOff,
        sched.cBlockIdx,
        sched.coreNum,
        sched.blockStart,
        sched.blockEnd,
        task,
        cursor,
        sched.numBlocks,
        0,
        sched.cuQ,
        sched.cuKv,
        sched.usedQ,
        sched.usedKv,
        batch_cursor,
    )
    if gidx >= 0:
        set_run_info(
            ci,
            info,
            task,
            gidx,
            0,
            task,
            sched.cuQ,
            sched.cuKv,
            sched.usedQ,
            sched.usedKv,
            batch_cursor,
        )
    return gidx, cursor


def _run_preload2_cube_bn2(
    constInfo,
    sched,
    gm,
    buf,
    runInfos,
):
    meta = sched.meta
    fagOff = sched.fagOff
    cBlockIdx = sched.cBlockIdx
    coreNum = sched.coreNum
    blockStart = sched.blockStart
    blockEnd = sched.blockEnd
    numBlocks = sched.numBlocks
    cuQ = sched.cuQ
    cuKv = sched.cuKv
    usedQ = sched.usedQ
    usedKv = sched.usedKv
    batchCursor = init_tnd_batch_cursor()
    prime_tnd_cursor_bn2(constInfo, sched, batchCursor)
    tensor_q = gm.tensor_q
    tensor_k = gm.tensor_k
    tensor_k_nt = gm.tensor_k_nt
    tensor_dy = gm.tensor_dy
    tensor_v = gm.tensor_v
    tensor_dq_ws = gm.tensor_dq_ws
    tensor_dv_out = gm.tensor_dv_out
    if d_align > 128:
        # BN2 wide：dK 256/768、dV 768 走 4D fp32 workspace（192 的 dK/dV、
        # 256 的 dV 驻留 L0C）。
        tensor_dk_ws = gm.tensor_dk_ws
        tensor_dv_ws = gm.tensor_dv_ws
    mm1_res = buf.mm1_res
    mm2_res = buf.mm2_res
    q_l1 = buf.q_l1
    k_l1 = buf.k_l1
    k_l1_n = buf.k_l1_n
    v_l1 = buf.v_l1
    do_l1 = buf.do_l1
    left = buf.left
    right = buf.right
    acc = buf.acc
    # dK/dV 每个 D 分块各一个槽：c0 是第 0 块、c1 是第 1 块（D_NCHUNKS==1 的
    # 档位只有 c0，c1 别名到 c0、不被引用）。
    dk_c0 = buf.dk_c0
    dk_c1 = buf.dk_c1
    dv_c0 = buf.dv_c0
    dv_c1 = buf.dv_c1
    if d_align == 192:
        l0c_load_ub = make_l0c_load_ub()
    ds_l1 = buf.ds_l1
    ds_t_l1 = buf.ds_t_l1
    p_t_l1 = buf.p_t_l1
    taskId = 0
    localIdx = 0
    denseCursor = blockStart
    isLastLoop = 0
    drainDone = 0
    ring = 2
    if narrow_bn2():
        ring = 3
        pending, denseCursor = fetch_bn2_cube_task(
            constInfo, sched, runInfos[0], 0, denseCursor, batchCursor
        )
    roundId = pl.const(0, pl.DT_INT64)
    while True:
        gIdx = pl.const(-1, pl.DT_INT64)
        if narrow_bn2():
            fetchedGIdx = pending
            fetchedDenseCursor = denseCursor
        else:
            fetchedGIdx, fetchedDenseCursor = fetch_work_gidx(
                constInfo,
                meta,
                fagOff,
                cBlockIdx,
                coreNum,
                blockStart,
                blockEnd,
                localIdx,
                denseCursor,
                numBlocks,
                roundId,
                cuQ,
                cuKv,
                usedQ,
                usedKv,
                batchCursor,
            )
        if isLastLoop == 0:
            gIdx = fetchedGIdx
            denseCursor = fetchedDenseCursor
            if gIdx < 0:
                isLastLoop = 1
        doFix = 0
        mm2_cur = mm2_res.next()
        mm1_cur = mm1_res.next()
        if narrow_bn2():
            q_cur = q_l1[taskId % 4]
            do_cur = do_l1[taskId % 4]
        else:
            q_cur = q_l1.next()
            do_cur = do_l1.next()
        curInfo = runInfos[0]
        if gIdx >= 0:
            curInfo = runInfos[taskId % ring]
            nextInfo = curInfo
            q_next = q_cur
            do_next = do_cur
            loadQDo = 1
            copyNext = 0
            if narrow_bn2():
                # Three RunInfos and four L1 slots keep N-1, N and N+1 distinct.
                nextInfo = runInfos[(taskId + 1) % ring]
                pending, denseCursor = fetch_bn2_cube_task(
                    constInfo, sched, nextInfo, taskId + 1, denseCursor, batchCursor
                )
                copyNext = pending >= 0
                loadQDo = taskId == 0
                q_next = q_l1[(taskId + 1) % 4]
                do_next = do_l1[(taskId + 1) % 4]
            else:
                set_run_info(
                    constInfo,
                    curInfo,
                    taskId,
                    gIdx,
                    0,
                    localIdx,
                    cuQ,
                    cuKv,
                    usedQ,
                    usedKv,
                    batchCursor,
                )
            apply_l0c_s2(constInfo, runInfos, curInfo, taskId, ring)
            if taskId > 1:
                pl.system.wait_cross_core(
                    pipe=pl.PipeType.FIX, event_id=SYNC_DETER_FIX_FLAG
                )
            iterate_mm_qk(
                constInfo,
                curInfo,
                tensor_q,
                tensor_k,
                q_cur,
                k_l1,
                left,
                right,
                acc,
                mm2_cur,
                curInfo.loadKV,
                loadQDo,
                copyNext,
                nextInfo,
                q_next,
            )
            pl.system.set_cross_core(
                pipe=pl.PipeType.FIX, event_id=SYNC_C2_TO_V2_FLAG[taskId % 2]
            )
            iterate_mm_dyv(
                constInfo,
                curInfo,
                tensor_dy,
                tensor_v,
                do_cur,
                v_l1,
                left,
                right,
                acc,
                mm1_cur,
                curInfo.loadKV,
                loadQDo,
                copyNext,
                nextInfo,
                do_next,
            )
            pl.system.set_cross_core(
                pipe=pl.PipeType.FIX, event_id=SYNC_C1_TO_V2_FLAG[taskId % 2]
            )
        fixInfo = runInfos[0]
        q_fix = q_cur
        do_fix = do_cur
        if taskId > 0:
            doFix = 1
            fixInfo = runInfos[(taskId + ring - 1) % ring]
            if narrow_bn2():
                q_fix = q_l1[(taskId + 3) % 4]
                do_fix = do_l1[(taskId + 3) % 4]
            else:
                q_fix = q_l1.previous()
                do_fix = do_l1.previous()
        if doFix == 1:
            mm1_prev = mm1_res.previous()
            mm2_prev = mm2_res.previous()
            pl.system.wait_cross_core(
                pipe=pl.PipeType.MTE1, event_id=SYNC_V3_TO_C3_FLAG
            )
            pl.system.wait_cross_core(
                pipe=pl.PipeType.MTE1, event_id=SYNC_V4_TO_C5_FLAG
            )
            iterate_mm_dsk(
                constInfo,
                fixInfo,
                tensor_k_nt,
                tensor_dq_ws,
                fixInfo.loadKV,
                ds_l1.current(),
                k_l1_n,
                left,
                right,
                acc,
                mm1_prev,
                cBlockIdx,
            )
            if d_align <= 128 and is_bn2_multiblk == 1:
                if fixInfo.dqLast == 1:
                    pl.system.set_cross_core(
                        pipe=pl.PipeType.FIX, event_id=SYNC_C3_TO_V5_FLAG
                    )
                iterate_mm_dsq(
                    constInfo,
                    fixInfo,
                    ds_t_l1.current(),
                    q_fix,
                    left,
                    right,
                    dk_c0,
                    dk_c0,
                    fixInfo.dkvAcc,
                )
                if fixInfo.flushDkv == 1:
                    pl.set_validshape(mm2_prev, [VECTOR_BASEM, VECTOR_BASEN])
                    pl.move(
                        mm2_prev,
                        dk_c0.current(),
                        acc_to_vec_mode=pl.AccToVecMode.DualModeSplitM,
                    )
                    pl.system.set_cross_core(
                        pipe=pl.PipeType.FIX, event_id=SYNC_C4_TO_V6_FLAG
                    )
                iterate_mm_pdy(
                    constInfo,
                    fixInfo,
                    p_t_l1.current(),
                    do_fix,
                    left,
                    right,
                    dv_c0,
                    dv_c0,
                    fixInfo.dkvAcc,
                )
                if fixInfo.flushDkv == 1:
                    pl.store(
                        tensor_dv_out,
                        dv_c0.current(),
                        [
                            fixInfo.idx0KV,
                            fixInfo.keyOffset,
                            fixInfo.idx2KV,
                            0,
                        ],
                        order=[1, 3],
                        atomic=pl.AtomicType.AtomicNone,
                    )
            elif d_align <= 128:
                pl.system.set_cross_core(
                    pipe=pl.PipeType.FIX, event_id=SYNC_C3_TO_V5_FLAG
                )
                iterate_mm_dsq(
                    constInfo,
                    fixInfo,
                    ds_t_l1.current(),
                    q_fix,
                    left,
                    right,
                    dk_c0,
                    dk_c0,
                    0,
                )
                pl.set_validshape(mm2_prev, [VECTOR_BASEM, VECTOR_BASEN])
                if bn2_single_tnd_drop() or use_bn2_causal_single_final():
                    pl.move(
                        mm2_prev,
                        dk_c0.current(),
                        acc_to_vec_mode=pl.AccToVecMode.DualModeSplitM,
                        phase=pl.STPhase.Final,
                    )
                else:
                    pl.move(
                        mm2_prev,
                        dk_c0.current(),
                        acc_to_vec_mode=pl.AccToVecMode.DualModeSplitM,
                    )
                pl.system.set_cross_core(
                    pipe=pl.PipeType.FIX, event_id=SYNC_C4_TO_V6_FLAG
                )
                iterate_mm_pdy(
                    constInfo,
                    fixInfo,
                    p_t_l1.current(),
                    do_fix,
                    left,
                    right,
                    dv_c0,
                    dv_c0,
                    0,
                )
                if bn2_single_tnd_drop() or use_bn2_causal_single_final():
                    pl.store(
                        tensor_dv_out,
                        dv_c0.current(),
                        [fixInfo.idx0KV, fixInfo.keyOffset, fixInfo.idx2KV, 0],
                        order=[1, 3],
                        atomic=pl.AtomicType.AtomicNone,
                        phase=pl.STPhase.Final,
                    )
                else:
                    pl.store(
                        tensor_dv_out,
                        dv_c0.current(),
                        [fixInfo.idx0KV, fixInfo.keyOffset, fixInfo.idx2KV, 0],
                        order=[1, 3],
                        atomic=pl.AtomicType.AtomicNone,
                    )
            else:
                # BN2 wide：
                # （1）D192 单块 dQ 直送 UB；其他宽档 dQ 经 workspace
                # （2）dK 256/768档 走workspace，192档走L0C
                # （3）dV 768档 走workspace，192/256 常驻 L0C
                if fixInfo.dqLast == 1:
                    pl.system.set_cross_core(
                        pipe=pl.PipeType.FIX, event_id=SYNC_C3_TO_V5_FLAG
                    )
                if d_align == 192:
                    iterate_mm_dsq(
                        constInfo,
                        fixInfo,
                        ds_t_l1.current(),
                        q_fix,
                        left,
                        right,
                        dk_c0,
                        dk_c1,
                        fixInfo.dkvAcc,
                    )
                    iterate_mm_pdy(
                        constInfo,
                        fixInfo,
                        p_t_l1.current(),
                        do_fix,
                        left,
                        right,
                        dv_c0,
                        dv_c1,
                        fixInfo.dkvAcc,
                    )
                    if fixInfo.flushDkv == 1:
                        flush_dv_l0c_to_out(
                            constInfo, fixInfo, tensor_dv_out, dv_c0, dv_c1
                        )
                        flush_dk_l0c_to_ub(
                            constInfo,
                            fixInfo,
                            dk_c0,
                            dk_c1,
                            mm2_prev,
                            l0c_load_ub.current(),
                        )
                        pl.system.set_cross_core(
                            pipe=pl.PipeType.FIX, event_id=SYNC_C4_TO_V6_FLAG
                        )
                elif d_align == 256:
                    iterate_mm_dsq(
                        constInfo,
                        fixInfo,
                        ds_t_l1.current(),
                        q_fix,
                        left,
                        right,
                        dk_c0,
                        dk_c0,
                        fixInfo.dkvAcc,
                        tensor_dk_ws,
                        tensor_q,
                    )
                    iterate_mm_pdy(
                        constInfo,
                        fixInfo,
                        p_t_l1.current(),
                        do_fix,
                        left,
                        right,
                        dv_c0,
                        dv_c1,
                        fixInfo.dkvAcc,
                    )
                    if fixInfo.flushDkv == 1:
                        flush_dv_l0c_to_out(
                            constInfo, fixInfo, tensor_dv_out, dv_c0, dv_c1
                        )
                        pl.system.set_cross_core(
                            pipe=pl.PipeType.FIX, event_id=SYNC_C4_TO_V6_FLAG
                        )
                else:
                    iterate_mm_dsq(
                        constInfo,
                        fixInfo,
                        ds_t_l1.current(),
                        q_fix,
                        left,
                        right,
                        dk_c0,
                        dk_c0,
                        fixInfo.dkvAcc,
                        tensor_dk_ws,
                        tensor_q,
                    )
                    iterate_mm_pdy(
                        constInfo,
                        fixInfo,
                        p_t_l1.current(),
                        do_fix,
                        left,
                        right,
                        dv_c0,
                        dv_c0,
                        fixInfo.dkvAcc,
                        tensor_dv_ws,
                        tensor_dy,
                    )
                    if fixInfo.flushDkv == 1:
                        # dK 与 dV 在同一个 flush 边界就绪，vector 收到本事件后
                        # 同时 cast 两者。
                        pl.system.set_cross_core(
                            pipe=pl.PipeType.FIX, event_id=SYNC_C4_TO_V6_FLAG
                        )
            pl.system.set_cross_core(pipe=pl.PipeType.MTE1, event_id=SYNC_C5_TO_V4_FLAG)
            pl.system.set_cross_core(pipe=pl.PipeType.MTE1, event_id=SYNC_C4_TO_V3_FLAG)
        if isLastLoop == 1:
            drainDone = drainDone + 1
            if drainDone >= 1:
                break
        if gIdx >= 0:
            taskId = taskId + 1
            localIdx = localIdx + 1
        else:
            if isLastLoop == 1:
                taskId = taskId + 1
                localIdx = localIdx + 1


def retire_gs_dk(
    constInfo, info, gm, buf, q_tile, is_last, slotState=0, qSlot=0, longDense=False
):
    # ASC InitCubeBuffer reserves dK and dV together for narrow heads and D192/Dv128.
    if has_drop and (d_align <= 128 or (d_align == 192 and dv_align == 128)):
        iterate_mm_dsq(
            constInfo,
            info,
            buf.ds_t_l1.current(),
            q_tile,
            buf.left,
            buf.right,
            buf.dk_acc0,
            buf.dk_acc1,
            info.dkvAcc,
            gm.tensor_dk_ws,
            gm.tensor_q,
            slotState,
            qSlot,
            longDense,
        )
        if info.flushDkv == 1 or is_last == 1:
            flush_dk(constInfo, info, gm.tensor_dk_ws, buf.dk_acc0, buf.dk_acc1)
    else:
        iterate_mm_dsq(
            constInfo,
            info,
            buf.ds_t_l1.current(),
            q_tile,
            buf.left,
            buf.right,
            buf.acc,
            buf.acc,
            0,
            gm.tensor_dk_ws,
            gm.tensor_q,
            slotState,
            qSlot,
            longDense,
        )


def retire_small_gs_dv(constInfo, info, gm, buf, do_tile, is_last, slotState=0):
    # Ordinary D192 uses ASC IsDqkvSplitNEnabled without the D256 length gate.
    if (
        deter == 0
        or d_align <= 128
        or dv_align <= 128
        # ASC IsDqkvSplitNEnabled has no sequence length gate for D192/Dv192.
        # Reuse the two resident dV panels until the KV owner changes.
        or use_deter_tnd_d192_scores()
        or (
            template == Tmpl.BN2GS1S2
            and d_align == 192
            and dv_align == 192
            and layout == 1
            and swizzle == 0
            and deter == 1
            and deter_family == 14
            and mask_mode == 0
            and has_drop == 1
            and sink == 0
            and nz_out == 0
            and input_dtype == pl.DT_FP16
        )
        or (constInfo.s1Size > 64 and constInfo.s2Size > 64)
    ):
        iterate_mm_pdy(
            constInfo,
            info,
            buf.p_t_l1.current(),
            do_tile,
            buf.left,
            buf.right,
            buf.dv_acc0,
            buf.dv_acc1,
            info.dkvAcc,
            gm.tensor_dv_ws,
            gm.tensor_dy,
            slotState,
        )
        if info.flushDkv == 1 or is_last == 1:
            flush_dv(constInfo, info, gm.tensor_dv_ws, buf.dv_acc0, buf.dv_acc1)
    else:
        iterate_mm_n(
            constInfo,
            info,
            buf.p_t_l1.current(),
            do_tile,
            buf.left,
            buf.right,
            buf.acc,
            gm.tensor_dv_ws,
            gm.tensor_dy,
            constInfo.dvSize,
            [info.idx0Q, info.queryOffset, info.idx2Q],
            [info.idx0KV, info.keyOffset, info.idx2KV],
            info.s2RealSize,
        )


def retire_gs_dv(constInfo, fixInfo, gm, buf, do_fix, isLastLoop, slotState=0, qSlot=0):
    pl.system.wait_cross_core(pipe=pl.PipeType.MTE1, event_id=SYNC_V4_TO_C5_FLAG)
    # D256 dV storage and owner flags are valid for both scheduling orders.
    if has_drop and d_align <= 192:
        retire_small_gs_dv(constInfo, fixInfo, gm, buf, do_fix, isLastLoop)
    elif d_align == 256:
        iterate_mm_pdy_gs_dv256(
            constInfo,
            fixInfo,
            buf.p_t_l1.current(),
            do_fix,
            buf.left,
            buf.right,
            buf.acc,
            buf.dv_acc0,
            buf.dv_acc1,
            gm.tensor_dv_ws,
            gm.tensor_dy,
            slotState,
            qSlot,
        )
        if constInfo.s1Size > 64 and constInfo.s2Size > 64:
            # A core may end in the middle of a KV column. The last
            # preload2 drain must flush even if its next global task
            # would target the same column on another core.
            if fixInfo.flushDkv == 1 or isLastLoop == 1:
                if use_gs_d256_dense_swizzle() and input_dtype == pl.DT_BF16:
                    if constInfo.directDvOwner:
                        # No scale for dV. FIX casts once after the complete S1 sweep.
                        # Both 128-row panels are contiguous and share the dV mutex.
                        dv_full = pl.reinterpret(
                            buf.dv_acc0.current(), shape=[128, 256]
                        )
                        pl.set_validshape(dv_full, [128, 256])
                        pl.store(
                            gm.tensor_dv_direct,
                            dv_full,
                            [fixInfo.idx0KV, fixInfo.keyOffset, fixInfo.idx2KV, 0],
                            order=[1, 3],
                            atomic=pl.AtomicType.AtomicNone,
                        )
                    else:
                        flush_dv(
                            constInfo,
                            fixInfo,
                            gm.tensor_dv_ws,
                            buf.dv_acc0,
                            buf.dv_acc1,
                        )
                else:
                    flush_dv(
                        constInfo, fixInfo, gm.tensor_dv_ws, buf.dv_acc0, buf.dv_acc1
                    )
    else:
        iterate_mm_pdy(
            constInfo,
            fixInfo,
            buf.p_t_l1.current(),
            do_fix,
            buf.left,
            buf.right,
            buf.acc,
            buf.acc,
            0,
            gm.tensor_dv_ws,
            gm.tensor_dy,
        )
    pl.system.set_cross_core(pipe=pl.PipeType.MTE1, event_id=SYNC_C5_TO_V4_FLAG)


def _run_preload2_cube_gs_normal(
    constInfo,
    sched,
    gm,
    buf,
    runInfos,
    longDense=False,
):
    meta = sched.meta
    fagOff = sched.fagOff
    cBlockIdx = sched.cBlockIdx
    coreNum = sched.coreNum
    blockStart = sched.blockStart
    blockEnd = sched.blockEnd
    numBlocks = sched.numBlocks
    cuQ = sched.cuQ
    cuKv = sched.cuKv
    usedQ = sched.usedQ
    usedKv = sched.usedKv
    batchCursor = init_tnd_batch_cursor()
    tensor_q = gm.tensor_q
    tensor_k = gm.tensor_k
    tensor_k_nt = gm.tensor_k_nt
    tensor_dy = gm.tensor_dy
    tensor_v = gm.tensor_v
    tensor_dq_ws = gm.tensor_dq_ws
    tensor_dk_ws = gm.tensor_dk_ws
    mm1_res = buf.mm1_res
    mm2_res = buf.mm2_res
    q_l1 = buf.q_l1
    k_l1 = buf.k_l1
    k_l1_n = buf.k_l1_n
    v_l1 = buf.v_l1
    do_l1 = buf.do_l1
    left = buf.left
    right = buf.right
    acc = buf.acc
    ds_l1 = buf.ds_l1
    ds_t_l1 = buf.ds_t_l1
    slotState = 0
    if use_gs_d256_locks():
        slotState = make_cube_manual_slot_state()
    taskId = 0
    localIdx = 0
    denseCursor = blockStart
    isLastLoop = 0
    drainDone = 0
    roundId = pl.const(0, pl.DT_INT64)
    while True:
        gIdx = pl.const(-1, pl.DT_INT64)
        fetchedGIdx, fetchedDenseCursor = fetch_work_gidx(
            constInfo,
            meta,
            fagOff,
            cBlockIdx,
            coreNum,
            blockStart,
            blockEnd,
            localIdx,
            denseCursor,
            numBlocks,
            roundId,
            cuQ,
            cuKv,
            usedQ,
            usedKv,
            batchCursor,
        )
        if isLastLoop == 0:
            gIdx = fetchedGIdx
            denseCursor = fetchedDenseCursor
            if gIdx < 0:
                isLastLoop = 1
        doFix = 0
        mm2_cur = mm2_res.next()
        mm1_cur = mm1_res.next()
        q_cur = q_l1.next()
        do_cur = do_l1.next()
        curInfo = runInfos[0]
        if gIdx >= 0:
            curInfo = runInfos[taskId % 2]
            set_run_info(
                constInfo,
                curInfo,
                taskId,
                gIdx,
                0,
                localIdx,
                cuQ,
                cuKv,
                usedQ,
                usedKv,
                batchCursor,
            )
            apply_l0c_s2(constInfo, runInfos, curInfo, taskId, 2)
            qSlot = 0
            kSlot = 0
            if use_gs_d256_locks():
                # Only a new KV owner advances the K cursor. C3 can still
                # consume the preceding owner's K after this C2 has run.
                qSlot = taskId % 2
                if curInfo.loadKV == 1:
                    slotState.k_writer_slot = (slotState.k_writer_slot + 1) % 2
                kSlot = slotState.k_writer_slot
                slotState.k_slots[qSlot] = kSlot
            iterate_mm_qk(
                constInfo,
                curInfo,
                tensor_q,
                tensor_k,
                q_cur,
                k_l1,
                left,
                right,
                acc,
                mm2_cur,
                curInfo.loadKV,
                1,
                0,
                0,
                0,
                slotState,
                qSlot,
                kSlot,
                longDense,
            )
            pl.system.set_cross_core(
                pipe=pl.PipeType.FIX, event_id=SYNC_C2_TO_V2_FLAG[taskId % 2]
            )
            iterate_mm_dyv(
                constInfo,
                curInfo,
                tensor_dy,
                tensor_v,
                do_cur,
                v_l1,
                left,
                right,
                acc,
                mm1_cur,
                curInfo.loadKV,
                1,
                0,
                0,
                0,
                slotState,
                qSlot,
                kSlot,
                longDense,
            )
            pl.system.set_cross_core(
                pipe=pl.PipeType.FIX, event_id=SYNC_C1_TO_V2_FLAG[taskId % 2]
            )
        fixInfo = runInfos[0]
        q_fix = q_cur
        do_fix = do_cur
        if taskId > 0:
            doFix = 1
            fixInfo = runInfos[(taskId + 1) % 2]
            q_fix = q_l1.previous()
            do_fix = do_l1.previous()
        if doFix == 1:
            lateQSlot = 0
            lateKSlot = 0
            if use_gs_d256_locks():
                lateQSlot = (taskId + 1) % 2
                lateKSlot = slotState.k_slots[lateQSlot]
            if has_drop == 0:
                retire_gs_dv(
                    constInfo,
                    fixInfo,
                    gm,
                    buf,
                    do_fix,
                    isLastLoop,
                    slotState,
                    lateQSlot,
                )
            # dV uses P/dO only. Wait for dS immediately before its first consumer.
            pl.system.wait_cross_core(
                pipe=pl.PipeType.MTE1, event_id=SYNC_V3_TO_C3_FLAG
            )
            iterate_mm_dsk(
                constInfo,
                fixInfo,
                tensor_k_nt,
                tensor_dq_ws,
                fixInfo.loadKV,
                ds_l1.current(),
                k_l1_n,
                left,
                right,
                acc,
                mm1_cur,
                cBlockIdx,
                buf.acc_n64,
                slotState,
                lateKSlot,
                longDense,
            )
            retire_gs_dk(
                constInfo,
                fixInfo,
                gm,
                buf,
                q_fix,
                isLastLoop,
                slotState,
                lateQSlot,
                longDense,
            )
            pl.system.set_cross_core(pipe=pl.PipeType.MTE1, event_id=SYNC_C4_TO_V3_FLAG)
            if has_drop:
                retire_gs_dv(constInfo, fixInfo, gm, buf, do_fix, isLastLoop)
        if isLastLoop == 1:
            drainDone = drainDone + 1
            if drainDone >= 1:
                break
        if gIdx >= 0:
            taskId = taskId + 1
            localIdx = localIdx + 1
        else:
            if isLastLoop == 1:
                taskId = taskId + 1
                localIdx = localIdx + 1


def store_bn2_gradient_pair(
    out,
    head,
    head_cast,
    tail,
    tail_cast,
    idx0,
    row,
    idx2,
    rows,
    scale,
    dim,
    physical_width=VECTOR_BASEN,
):
    muls_cast_ub_out(
        out,
        head,
        head_cast,
        idx0,
        row,
        idx2,
        rows,
        scale,
        chunk_valid_d(dim, 0),
        0,
        physical_width,
    )
    tail_cols = chunk_valid_d(dim, 1)
    if tail_cols > 0:
        muls_cast_ub_out(
            out,
            tail,
            tail_cast,
            idx0,
            row,
            idx2,
            rows,
            scale,
            tail_cols,
            D_CHUNK_OFF1[d_align],
        )


def _run_preload2_vector_bn2(
    constInfo,
    sched,
    gm,
    buf,
    runInfos,
    sink,
):
    meta = sched.meta
    fagOff = sched.fagOff
    cBlockIdx = sched.cBlockIdx
    coreNum = sched.coreNum
    blockStart = sched.blockStart
    blockEnd = sched.blockEnd
    numBlocks = sched.numBlocks
    cuQ = sched.cuQ
    cuKv = sched.cuKv
    usedQ = sched.usedQ
    usedKv = sched.usedKv
    batchCursor = init_tnd_batch_cursor()
    prime_tnd_cursor_bn2(constInfo, sched, batchCursor)
    subIdx = sched.subIdx
    dv_align = sched.dv_align
    # ASC CopyMaxSum also prefetches the wide single-block dropout case.
    wideDropLse = (
        template == Tmpl.BN2
        and layout == 1
        and is_bn2_multiblk == 0
        and bn2_need_zero == 0
        and d_align == 256
        and dv_align == 256
        and has_drop == 1
        and mask_mode == 0
        and sink == 0
        and deter == 0
        and swizzle == 0
        and input_dtype == pl.DT_BF16
    )
    prefetchLse = bn2_no_dropout() or bn2_single_tnd_drop() or wideDropLse
    # Empty halves skip V1/LSE/V2 only. Keep both CV handshakes and dK.
    skipEmptyHalf = bn2_single_tnd_drop() or (
        bn2_no_dropout()
        and layout == 1
        and is_bn2_multiblk == 0
        and bn2_need_zero == 1
        and d_align == 64
        and dv_align == 64
        and mask_mode == 3
        and sink == 0
        and swizzle == 0
        and input_dtype == pl.DT_BF16
    )
    tensor_y = gm.tensor_y
    tensor_dy = gm.tensor_dy
    tensor_lse = gm.tensor_lse
    tensor_mask = gm.tensor_mask
    tensor_dq_out = gm.tensor_dq_out
    tensor_dk_out = gm.tensor_dk_out
    tensor_dq_ws = gm.tensor_dq_ws
    # multiblk+dv_align>=128 时 process_vec1 读前移缓存（见其前移分支）；
    # single/64 档此参数为 lse 占位、读分支不触发、永不被解引用。
    tensor_sfmg_ws = gm.tensor_sfmg_ws
    if d_align > 128:
        # BN2 wide：V1~V4 走 GS1S2 的 D 档编排，v5/v6 从 4D workspace 内联
        # cast（192 的 dK 读 cube 搬进 UB 的结果；192/256 的 dV 不经过 vector）。
        v1w = sched.v1w
        tensor_dv_out = gm.tensor_dv_out
        tensor_dk_ws = gm.tensor_dk_ws
        tensor_dv_ws = gm.tensor_dv_ws
        ws_load_ub = buf.ws_load_ub
    mm1_res = buf.mm1_res
    mm2_res = buf.mm2_res
    y_ub = buf.y_ub
    dy_ub = buf.dy_ub
    nzp_ub = buf.nzp_ub
    if narrow_bn2() and has_drop == 0:
        p_ub = make_nzp_ub(d_align, True)
    sfmg_ub = buf.sfmg_ub
    lse_ub = buf.lse_ub
    mask_ub = buf.mask_ub
    mask_pre_ub = buf.mask_pre_ub
    tensor_sinks = gm.tensor_sinks
    tensor_dsink_ws = gm.tensor_dsink_ws
    sink_part_ub = buf.sink_part_ub
    aivIdx = pl.get_block_idx()
    ws_cast_ub = buf.ws_cast_ub
    l0c_cast_ub = buf.l0c_cast_ub
    if d_align == 192:
        l0c_load_ub = make_l0c_load_ub()
    ds_l1 = buf.ds_l1
    p_l1 = buf.p_l1
    taskId = 0
    localIdx = 0
    denseCursor = blockStart
    isLastLoop = 0
    drainDone = 0
    nFetched = 0
    roundId = pl.const(0, pl.DT_INT64)
    while True:
        mm2_res.next()
        mm1_res.next()
        lse_ub.next()
        # Start V1 for task N-1 before scalar scheduling for task N.
        # V1 only reads row geometry; select vecInfo again after scheduling
        # so V2-V6 see any updated L0C flush boundary on the previous task.
        if taskId > 0:
            prevInfo = runInfos[(taskId + 1) % 2]
            if d_align > 128:
                process_vec1(
                    constInfo,
                    prevInfo,
                    subIdx,
                    tensor_y,
                    tensor_dy,
                    # wide+multiblk 读前移缓存（前移分支与 preload2 写入方
                    # 同口径）；wide+single 走内联分支，此参数不被解引用。
                    tensor_sfmg_ws,
                    y_ub,
                    dy_ub,
                    sfmg_ub.current(),
                    v1w,
                )
            else:
                # BN2 的 host 门（Bn2FamilyFeasible）保证 d==dv，且 dv_align<=128
                # 落在 process_vec1 的同一分支，直接复用。
                # narrow 的 multiblk+dv_align=128 读前移缓存；single/64 档走
                # 内联分支，tensor_sfmg_ws 为 lse 占位、永不被解引用。
                if not skipEmptyHalf or prevInfo.halfS1RealSize > 0:
                    process_vec1(
                        constInfo,
                        prevInfo,
                        subIdx,
                        tensor_y,
                        tensor_dy,
                        tensor_sfmg_ws,
                        y_ub,
                        dy_ub,
                        sfmg_ub.current(),
                        dv_align,
                    )
        gIdx = pl.const(-1, pl.DT_INT64)
        fetchedGIdx, fetchedDenseCursor = fetch_work_gidx(
            constInfo,
            meta,
            fagOff,
            cBlockIdx,
            coreNum,
            blockStart,
            blockEnd,
            localIdx,
            denseCursor,
            numBlocks,
            roundId,
            cuQ,
            cuKv,
            usedQ,
            usedKv,
            batchCursor,
        )
        if isLastLoop == 0:
            gIdx = fetchedGIdx
            denseCursor = fetchedDenseCursor
            if gIdx < 0:
                isLastLoop = 1
        if gIdx >= 0:
            curInfo = runInfos[taskId % 2]
            set_run_info(
                constInfo,
                curInfo,
                taskId,
                gIdx,
                subIdx,
                localIdx,
                cuQ,
                cuKv,
                usedQ,
                usedKv,
                batchCursor,
            )
            # ASC CopyMaxSum issues this task's rows into the current ping-pong slot.
            if prefetchLse:
                if not skipEmptyHalf or curInfo.halfS1RealSize > 0:
                    prefetch_vec_lse(constInfo, curInfo, tensor_lse, lse_ub.current())
            nFetched = nFetched + 1
            apply_l0c_s2(constInfo, runInfos, curInfo, taskId, 2)
        vecInfo = runInfos[0]
        mm1_t = mm1_res.current()
        mm2_t = mm2_res.current()
        lse_t = lse_ub.current()
        c2ev = 0
        needSyncDkMM = 0
        doVec = 0
        if taskId > 0:
            doVec = 1
            vecInfo = runInfos[(taskId + 1) % 2]
            mm1_t = mm1_res.previous()
            mm2_t = mm2_res.previous()
            lse_t = lse_ub.previous()
            c2ev = (taskId + 1) % 2
            needSyncDkMM = 0
            if taskId > 1:
                needSyncDkMM = 1
        if doVec == 1:
            pl.system.wait_cross_core(
                pipe=pl.PipeType.V, event_id=SYNC_C2_TO_V2_FLAG[c2ev]
            )
            # Empty vector halves still participate in every CV handshake.
            if not skipEmptyHalf or vecInfo.halfS1RealSize > 0:
                if mask_mode != 0:
                    process_vec2(
                        constInfo,
                        vecInfo,
                        subIdx,
                        tensor_lse,
                        mm2_t,
                        lse_t,
                        tensor_mask,
                        mask_ub.current(),
                        mask_pre_ub.current(),
                        prefetchLse,
                    )
                else:
                    process_vec2(
                        constInfo,
                        vecInfo,
                        subIdx,
                        tensor_lse,
                        mm2_t,
                        lse_t,
                        tensor_lse,
                        mask_ub.current(),
                        mask_pre_ub.current(),
                        prefetchLse,
                    )
            dropout_prepare_internal(gm.drop, gm.dropState, vecInfo, subIdx, taskId - 1)
            pl.system.wait_cross_core(
                pipe=pl.PipeType.V, event_id=SYNC_C1_TO_V2_FLAG[c2ev]
            )
            if needSyncDkMM == 1:
                pl.system.wait_cross_core(
                    pipe=pl.PipeType.MTE3, event_id=SYNC_C4_TO_V3_FLAG
                )
            if sink == 1 and has_drop == 0:
                headQ = vecInfo.n2oIdx * constInfo.gSize + vecInfo.goIdx
                sink_val = pl.getval(tensor_sinks, headQ)
                process_sink_partial(
                    constInfo,
                    vecInfo,
                    tensor_dsink_ws,
                    aivIdx,
                    mm2_t,
                    mm1_t,
                    lse_t,
                    sink_part_ub.current(),
                    sink_val,
                )
            process_vec3(
                constInfo,
                vecInfo,
                subIdx,
                ds_l1.current(),
                mm1_t,
                mm2_t,
                sfmg_ub.current(),
                nzp_ub.current(),
                gm.dropState.bits,
                gm.dropState.invKeep,
            )
            if sink == 1 and has_drop == 1:
                headQ = vecInfo.n2oIdx * constInfo.gSize + vecInfo.goIdx
                sink_val = pl.getval(tensor_sinks, headQ)
                process_sink_partial(
                    constInfo,
                    vecInfo,
                    tensor_dsink_ws,
                    aivIdx,
                    mm2_t,
                    mm1_t,
                    lse_t,
                    sink_part_ub.current(),
                    sink_val,
                )
            pl.system.set_cross_core(pipe=pl.PipeType.MTE3, event_id=SYNC_V3_TO_C3_FLAG)
            if narrow_bn2() and has_drop == 0:
                if vecInfo.halfS1RealSize > 0:
                    cast_p_vf(p_ub.current(), mm2_t, vecInfo.halfS1RealSize)
            if needSyncDkMM == 1:
                pl.system.wait_cross_core(
                    pipe=pl.PipeType.MTE3, event_id=SYNC_C5_TO_V4_FLAG
                )
            if narrow_bn2() and has_drop == 0:
                if vecInfo.halfS1RealSize > 0:
                    copy_ub2l1(
                        p_l1.current(),
                        p_ub.current(),
                        subIdx * vecInfo.firstHalfS1RealSize,
                        vecInfo.halfS1RealSize,
                    )
            else:
                process_vec4(
                    constInfo,
                    vecInfo,
                    subIdx,
                    p_l1.current(),
                    mm2_t,
                    nzp_ub.current(),
                    gm.dropState.bits,
                    gm.dropState.invKeep,
                )
            pl.system.set_cross_core(pipe=pl.PipeType.MTE3, event_id=SYNC_V4_TO_C5_FLAG)
            if d_align <= 128 and is_bn2_multiblk == 1:
                if vecInfo.dqLast == 1:
                    pl.system.wait_cross_core(
                        pipe=pl.PipeType.MTE2, event_id=SYNC_C3_TO_V5_FLAG
                    )
                    process_dq_multiblk(
                        tensor_dq_out,
                        tensor_dq_ws,
                        mm1_t,
                        l0c_cast_ub.current(),
                        constInfo,
                        vecInfo,
                        subIdx,
                        cBlockIdx,
                    )
                if vecInfo.flushDkv == 1:
                    pl.system.wait_cross_core(
                        pipe=pl.PipeType.V, event_id=SYNC_C4_TO_V6_FLAG
                    )
                    first = vecInfo.firstHalfS2RealSize
                    if subIdx == 0:
                        rows = first
                    else:
                        rows = pl.max(vecInfo.s2RealSize - first, 0)
                    muls_cast_ub_out(
                        tensor_dk_out,
                        mm2_t,
                        l0c_cast_ub.current(),
                        vecInfo.idx0KV,
                        vecInfo.keyOffset + first * subIdx,
                        vecInfo.idx2KV,
                        rows,
                        constInfo.scaleValue,
                        constInfo.dSize,
                    )
                pl.system.set_cross_core(
                    pipe=pl.PipeType.V, event_id=SYNC_DETER_FIX_FLAG
                )
            elif d_align <= 128:
                pl.system.wait_cross_core(
                    pipe=pl.PipeType.V, event_id=SYNC_C3_TO_V5_FLAG
                )
                muls_cast_ub_out(
                    tensor_dq_out,
                    mm1_t,
                    l0c_cast_ub.current(),
                    vecInfo.idx0Q,
                    vecInfo.queryOffset + subIdx * vecInfo.firstHalfS1RealSize,
                    vecInfo.idx2Q,
                    vecInfo.halfS1RealSize,
                    constInfo.scaleValue,
                    constInfo.dSize,
                )
                pl.system.wait_cross_core(
                    pipe=pl.PipeType.V, event_id=SYNC_C4_TO_V6_FLAG
                )
                first = vecInfo.firstHalfS2RealSize
                if subIdx == 0:
                    rows = first
                else:
                    rows = pl.max(vecInfo.s2RealSize - first, 0)
                muls_cast_ub_out(
                    tensor_dk_out,
                    mm2_t,
                    l0c_cast_ub.current(),
                    vecInfo.idx0KV,
                    vecInfo.keyOffset + first * subIdx,
                    vecInfo.idx2KV,
                    rows,
                    constInfo.scaleValue,
                    constInfo.dSize,
                )
                pl.system.set_cross_core(
                    pipe=pl.PipeType.V, event_id=SYNC_DETER_FIX_FLAG
                )
            else:
                # BN2 wide：
                # （1）D192 单块直接消费 dQ 两个 UB 分块；其他宽档 dQ 经 workspace
                # （2）dK 192 从 L0C 搬进；dV 192/256 由 cube 直出，vector 不参与。
                if d_align == 192 and is_bn2_multiblk == 0 and has_drop == 0:
                    pl.system.wait_cross_core(
                        pipe=pl.PipeType.V, event_id=SYNC_C3_TO_V5_FLAG
                    )
                    store_bn2_gradient_pair(
                        tensor_dq_out,
                        ws_load_ub.current(),
                        ws_cast_ub.current(),
                        mm1_t,
                        l0c_cast_ub.current(),
                        vecInfo.idx0Q,
                        vecInfo.queryOffset + subIdx * vecInfo.firstHalfS1RealSize,
                        vecInfo.idx2Q,
                        vecInfo.halfS1RealSize,
                        constInfo.scaleValue,
                        constInfo.dSize,
                        D_CHUNK_MAXW[d_align],
                    )
                elif vecInfo.dqLast == 1:
                    pl.system.wait_cross_core(
                        pipe=pl.PipeType.MTE2, event_id=SYNC_C3_TO_V5_FLAG
                    )
                    muls_cast_ws_out(
                        tensor_dq_out,
                        tensor_dq_ws,
                        ws_load_ub.current(),
                        ws_cast_ub.current(),
                        vecInfo.idx0Q,
                        vecInfo.queryOffset + subIdx * vecInfo.firstHalfS1RealSize,
                        vecInfo.idx2Q,
                        vecInfo.halfS1RealSize,
                        constInfo.scaleValue,
                        constInfo.dSize,
                    )
                if vecInfo.flushDkv == 1:
                    if d_align == 192:
                        # P2（BN2 192）：读的是 cube 刚搬进 UB 的 dK（不是 GM ws）
                        # → 等 V；chunk0 复用 mm2 的上一槽，chunk1 用 l0c_load_ub 槽。
                        # dV 已由 cube fixpipe 直出，vector 不再参与。
                        pl.system.wait_cross_core(
                            pipe=pl.PipeType.V, event_id=SYNC_C4_TO_V6_FLAG
                        )
                        first = vecInfo.firstHalfS2RealSize
                        if subIdx == 0:
                            rows = first
                        else:
                            rows = pl.max(vecInfo.s2RealSize - first, 0)
                        store_bn2_gradient_pair(
                            tensor_dk_out,
                            mm2_t,
                            l0c_cast_ub.current(),
                            l0c_load_ub.current(),
                            l0c_cast_ub.current(),
                            vecInfo.idx0KV,
                            vecInfo.keyOffset + first * subIdx,
                            vecInfo.idx2KV,
                            rows,
                            constInfo.scaleValue,
                            constInfo.dSize,
                        )
                    elif d_align == 256:
                        # 方案 A：dV 已由 cube 在 flush 时 fixpipe 直出，不再经过
                        # workspace；vector 只负责 dK 的 Muls(scale)+Cast，从
                        # fp32 workspace 读回。
                        pl.system.wait_cross_core(
                            pipe=pl.PipeType.MTE2, event_id=SYNC_C4_TO_V6_FLAG
                        )
                        kvHalf = VECTOR_BASEM
                        if (
                            template == Tmpl.BN2
                            and d_align == 256
                            and dv_align == 256
                            and is_bn2_multiblk == 0
                            and deter == 0
                            and mask_mode == 0
                            and sink == 0
                            and swizzle == 0
                            and nz_out == 0
                        ):
                            kvHalf = vecInfo.firstHalfS2RealSize
                        muls_cast_ws_out(
                            tensor_dk_out,
                            tensor_dk_ws,
                            ws_load_ub.current(),
                            ws_cast_ub.current(),
                            vecInfo.idx0KV,
                            vecInfo.keyOffset + subIdx * kvHalf,
                            vecInfo.idx2KV,
                            pl.max(
                                pl.min(
                                    vecInfo.s2RealSize - subIdx * kvHalf,
                                    kvHalf,
                                ),
                                0,
                            ),
                            constInfo.scaleValue,
                            constInfo.dSize,
                        )
                    else:
                        # 768：首读是 workspace 的 MTE2 load，等待必须阻塞 MTE2；
                        # dK/dV 都在同一个 flush 边界就绪，一起 cast。
                        pl.system.wait_cross_core(
                            pipe=pl.PipeType.MTE2, event_id=SYNC_C4_TO_V6_FLAG
                        )
                        muls_cast_ws_out(
                            tensor_dk_out,
                            tensor_dk_ws,
                            ws_load_ub.current(),
                            ws_cast_ub.current(),
                            vecInfo.idx0KV,
                            vecInfo.keyOffset + subIdx * VECTOR_BASEM,
                            vecInfo.idx2KV,
                            pl.max(
                                pl.min(
                                    vecInfo.s2RealSize - subIdx * VECTOR_BASEM,
                                    VECTOR_BASEM,
                                ),
                                0,
                            ),
                            constInfo.scaleValue,
                            constInfo.dSize,
                        )
                        muls_cast_ws_out(
                            tensor_dv_out,
                            tensor_dv_ws,
                            ws_load_ub.current(),
                            ws_cast_ub.current(),
                            vecInfo.idx0KV,
                            vecInfo.keyOffset + subIdx * VECTOR_BASEM,
                            vecInfo.idx2KV,
                            pl.max(
                                pl.min(
                                    vecInfo.s2RealSize - subIdx * VECTOR_BASEM,
                                    VECTOR_BASEM,
                                ),
                                0,
                            ),
                            1.0,
                            constInfo.dvSize,
                        )
                pl.system.set_cross_core(
                    pipe=pl.PipeType.V, event_id=SYNC_DETER_FIX_FLAG
                )
        if isLastLoop == 1:
            drainDone = drainDone + 1
            if drainDone >= 1:
                if nFetched > 0:
                    pl.system.wait_cross_core(
                        pipe=pl.PipeType.MTE3, event_id=SYNC_C5_TO_V4_FLAG
                    )
                    pl.system.wait_cross_core(
                        pipe=pl.PipeType.MTE3, event_id=SYNC_C4_TO_V3_FLAG
                    )
                break
        if gIdx >= 0:
            taskId = taskId + 1
            localIdx = localIdx + 1
        else:
            if isLastLoop == 1:
                taskId = taskId + 1
                localIdx = localIdx + 1


def retire_gs_probability(
    constInfo, vecInfo, subIdx, needSyncDkMM, p_l1, mm2_t, p_out_ub, state
):
    if needSyncDkMM == 1:
        pl.system.wait_cross_core(pipe=pl.PipeType.MTE3, event_id=SYNC_C5_TO_V4_FLAG)
    process_vec4(
        constInfo,
        vecInfo,
        subIdx,
        p_l1.current(),
        mm2_t,
        p_out_ub.current(),
        state.bits,
        state.invKeep,
    )
    pl.system.set_cross_core(pipe=pl.PipeType.MTE3, event_id=SYNC_V4_TO_C5_FLAG)


def _run_preload2_vector_gs_normal(
    constInfo,
    sched,
    gm,
    buf,
    runInfos,
    sink,
):
    meta = sched.meta
    fagOff = sched.fagOff
    cBlockIdx = sched.cBlockIdx
    coreNum = sched.coreNum
    blockStart = sched.blockStart
    blockEnd = sched.blockEnd
    numBlocks = sched.numBlocks
    cuQ = sched.cuQ
    cuKv = sched.cuKv
    usedQ = sched.usedQ
    usedKv = sched.usedKv
    batchCursor = init_tnd_batch_cursor()
    subIdx = sched.subIdx
    v1w = sched.v1w
    tensor_y = gm.tensor_y
    tensor_dy = gm.tensor_dy
    tensor_lse = gm.tensor_lse
    tensor_mask = gm.tensor_mask
    tensor_sfmg_ws = gm.tensor_sfmg_ws
    mm1_res = buf.mm1_res
    mm2_res = buf.mm2_res
    y_ub = buf.y_ub
    dy_ub = buf.dy_ub
    ds_out_ub = buf.ds_out_ub
    p_out_ub = buf.p_out_ub
    sfmg_ub = buf.sfmg_ub
    lse_ub = buf.lse_ub
    mask_ub = buf.mask_ub
    mask_pre_ub = buf.mask_pre_ub
    tensor_sinks = gm.tensor_sinks
    tensor_dsink_ws = gm.tensor_dsink_ws
    sink_part_ub = buf.sink_part_ub
    aivIdx = pl.get_block_idx()
    ds_l1 = buf.ds_l1
    p_l1 = buf.p_l1
    taskId = 0
    localIdx = 0
    denseCursor = blockStart
    isLastLoop = 0
    drainDone = 0
    nFetched = 0
    prefetch_stats = (
        template == Tmpl.BN2GS1S2
        and d_align == 256
        and dv_align == 256
        and swizzle == 1
        and layout == 0
        # Causal mask slots alias Y/dY, not the independent LSE or sink slots.
        and (mask_mode == 0 or (mask_mode == 3 and input_dtype == pl.DT_BF16))
        and deter == 0
        and sink == 0
        and has_drop == 0
        and nz_out == 0
    )
    if prefetch_stats:
        # The unused sink slot is the second SFMG input, as in preload3.
        sfmg_inputs = make_sfmg_prefetch_ub(v1w)
    roundId = pl.const(0, pl.DT_INT64)
    while True:
        gIdx = pl.const(-1, pl.DT_INT64)
        fetchedGIdx, fetchedDenseCursor = fetch_work_gidx(
            constInfo,
            meta,
            fagOff,
            cBlockIdx,
            coreNum,
            blockStart,
            blockEnd,
            localIdx,
            denseCursor,
            numBlocks,
            roundId,
            cuQ,
            cuKv,
            usedQ,
            usedKv,
            batchCursor,
        )
        if isLastLoop == 0:
            gIdx = fetchedGIdx
            denseCursor = fetchedDenseCursor
            if gIdx < 0:
                isLastLoop = 1
        mm2_res.next()
        mm1_res.next()
        if gIdx >= 0:
            curInfo = runInfos[taskId % 2]
            set_run_info(
                constInfo,
                curInfo,
                taskId,
                gIdx,
                subIdx,
                localIdx,
                cuQ,
                cuKv,
                usedQ,
                usedKv,
                batchCursor,
            )
            nFetched = nFetched + 1
            apply_l0c_s2(constInfo, runInfos, curInfo, taskId, 2)
            lse_ub.next()
            if prefetch_stats:
                # ASC CopyMaxSum issues both reads for N before consuming N-1.
                prefetch_vec_lse(constInfo, curInfo, tensor_lse, lse_ub.current())
                if constInfo.enablePreSfmg == 1:
                    load_precomputed_sfmg(
                        constInfo, curInfo, tensor_sfmg_ws, sfmg_inputs.next()
                    )
        vecInfo = runInfos[0]
        mm1_t = mm1_res.current()
        mm2_t = mm2_res.current()
        lse_t = lse_ub.current()
        c2ev = 0
        needSyncDkMM = 0
        doVec = 0
        if taskId > 0:
            doVec = 1
            vecInfo = runInfos[(taskId + 1) % 2]
            mm1_t = mm1_res.previous()
            mm2_t = mm2_res.previous()
            lse_t = lse_ub.previous()
            c2ev = (taskId + 1) % 2
            needSyncDkMM = 0
            if taskId > 1:
                needSyncDkMM = 1
        if doVec == 1:
            sfmg_t = sfmg_ub.current()
            # The drain advances mm1/mm2 only. Both inputs still own the last task.
            if prefetch_stats and gIdx < 0:
                lse_t = lse_ub.current()
            if prefetch_stats and constInfo.enablePreSfmg == 1:
                sfmg_t = sfmg_inputs.current()
                if gIdx >= 0:
                    sfmg_t = sfmg_inputs.previous()
            else:
                process_vec1(
                    constInfo,
                    vecInfo,
                    subIdx,
                    tensor_y,
                    tensor_dy,
                    tensor_sfmg_ws,
                    y_ub,
                    dy_ub,
                    sfmg_t,
                    v1w,
                )
            pl.system.wait_cross_core(
                pipe=pl.PipeType.V, event_id=SYNC_C2_TO_V2_FLAG[c2ev]
            )
            if (
                prefetch_stats
                and mask_mode == 0
                and input_dtype == pl.DT_BF16
                and constInfo.directDvOwner
                and constInfo.s1Outer >= 8 * coreNum
                and constInfo.s1Outer < 16 * coreNum
            ):
                # Owner proof implies full BSND MHA rows with no mask, shift,
                # dropout or sink. Both score blocks and dP must be ready.
                pl.system.wait_cross_core(
                    pipe=pl.PipeType.V, event_id=SYNC_C1_TO_V2_FLAG[c2ev]
                )
                dense_probability_ds_vf(
                    p_out_ub.current(),
                    ds_out_ub.current(),
                    mm2_t,
                    mm1_t,
                    lse_t,
                    sfmg_t,
                    constInfo.scaleValue,
                    vecInfo.halfS1RealSize,
                )
                # Keep the independent L1 reuse barriers for C5 and C3/C4.
                rowOff = subIdx * vecInfo.firstHalfS1RealSize
                if needSyncDkMM == 1:
                    pl.system.wait_cross_core(
                        pipe=pl.PipeType.MTE3, event_id=SYNC_C5_TO_V4_FLAG
                    )
                copy_ub2l1(
                    p_l1.current(), p_out_ub.current(), rowOff, vecInfo.halfS1RealSize
                )
                pl.system.set_cross_core(
                    pipe=pl.PipeType.MTE3, event_id=SYNC_V4_TO_C5_FLAG
                )
                if needSyncDkMM == 1:
                    pl.system.wait_cross_core(
                        pipe=pl.PipeType.MTE3, event_id=SYNC_C4_TO_V3_FLAG
                    )
                copy_ub2l1(
                    ds_l1.current(), ds_out_ub.current(), rowOff, vecInfo.halfS1RealSize
                )
                pl.system.set_cross_core(
                    pipe=pl.PipeType.MTE3, event_id=SYNC_V3_TO_C3_FLAG
                )
            else:
                if mask_mode != 0:
                    process_vec2(
                        constInfo,
                        vecInfo,
                        subIdx,
                        tensor_lse,
                        mm2_t,
                        lse_t,
                        tensor_mask,
                        mask_ub.current(),
                        mask_pre_ub.current(),
                        prefetch_stats,
                    )
                else:
                    process_vec2(
                        constInfo,
                        vecInfo,
                        subIdx,
                        tensor_lse,
                        mm2_t,
                        lse_t,
                        tensor_lse,
                        mask_ub.current(),
                        mask_pre_ub.current(),
                        prefetch_stats,
                    )
                dropout_prepare_internal(
                    gm.drop, gm.dropState, vecInfo, subIdx, taskId - 1
                )
                pl.system.wait_cross_core(
                    pipe=pl.PipeType.V, event_id=SYNC_C1_TO_V2_FLAG[c2ev]
                )
                if has_drop == 0:
                    retire_gs_probability(
                        constInfo,
                        vecInfo,
                        subIdx,
                        needSyncDkMM,
                        p_l1,
                        mm2_t,
                        p_out_ub,
                        gm.dropState,
                    )
                if needSyncDkMM == 1:
                    pl.system.wait_cross_core(
                        pipe=pl.PipeType.MTE3, event_id=SYNC_C4_TO_V3_FLAG
                    )
                process_vec3(
                    constInfo,
                    vecInfo,
                    subIdx,
                    ds_l1.current(),
                    mm1_t,
                    mm2_t,
                    sfmg_t,
                    ds_out_ub.current(),
                    gm.dropState.bits,
                    gm.dropState.invKeep,
                )
                # GS1S2 C3/C4 read L1 and write GM/L0C, not mm1/mm2 UB.
                # dsink is computed here before the set_cross_core, consistent with BN2.
                if sink == 1:
                    headQ = vecInfo.n2oIdx * constInfo.gSize + vecInfo.goIdx
                    sink_val = pl.getval(tensor_sinks, headQ)
                    process_sink_partial(
                        constInfo,
                        vecInfo,
                        tensor_dsink_ws,
                        aivIdx,
                        mm2_t,
                        mm1_t,
                        lse_t,
                        sink_part_ub.current(),
                        sink_val,
                    )
                pl.system.set_cross_core(
                    pipe=pl.PipeType.MTE3, event_id=SYNC_V3_TO_C3_FLAG
                )
                if has_drop:
                    retire_gs_probability(
                        constInfo,
                        vecInfo,
                        subIdx,
                        needSyncDkMM,
                        p_l1,
                        mm2_t,
                        p_out_ub,
                        gm.dropState,
                    )
        if isLastLoop == 1:
            drainDone = drainDone + 1
            if drainDone >= 1:
                if nFetched > 0:
                    pl.system.wait_cross_core(
                        pipe=pl.PipeType.MTE3, event_id=SYNC_C5_TO_V4_FLAG
                    )
                    pl.system.wait_cross_core(
                        pipe=pl.PipeType.MTE3, event_id=SYNC_C4_TO_V3_FLAG
                    )
                break
        if gIdx >= 0:
            taskId = taskId + 1
            localIdx = localIdx + 1
        else:
            if isLastLoop == 1:
                taskId = taskId + 1
                localIdx = localIdx + 1


# BN2S2 entry/pipeline: separate resource and synchronization semantics.


def load_s2_score_side_bn2s2(info, q, k, qt, kt, dim, left_mutex):
    # D256 reuses the current pair without prefetching a successor.
    load_task_q_operand_bn2s2(info, q, qt, dim)
    pl.system.mutex_lock(pipe=pl.PipeType.MTE1, mutex_id=left_mutex)
    if info.loadKV == 1:
        pl.set_validshape(kt, [dim, info.s2RealSize])
        pl.load(kt, k, [info.idx0KV, info.keyOffset, info.idx2KV, 0], order=[3, 1])


def normal_score_pair_bn2s2(
    constInfo,
    curInfo,
    gm,
    q_cur,
    do_cur,
    k_l1,
    v_l1,
    left,
    right,
    acc,
    mm1_cur,
    mm2_cur,
    taskId,
    qdo_preloaded=False,
    split=False,
    next_index=-1,
    next_info=0,
    qw=0,
    dyw=0,
    split_current=False,
    readers=0,
):
    """Shared actual-M score/preload chain; C1=dYV and C2=QK.

    D192/Dv128 callers must pair the phased scores with plan L0C resources
    and normal_full_dq_bn2s2. K writer/reader rings advance separately.
    """
    if split_current:
        # ASC BN2S2 current-task scores. Hold each L1 input through both strips.
        if curInfo.loadKV == 1:
            k_l1.next()
        slot = taskId % 2
        k_slot = k_l1.cursor.cursor % 2
        load_s2_score_side_bn2s2(
            curInfo,
            gm.tensor_q,
            gm.tensor_k,
            q_cur,
            k_l1.current(),
            constInfo.dSize,
            readers.ids.q[slot],
        )
        sink_score_d256_bn2s2(
            curInfo,
            constInfo.dSize,
            readers.q[slot],
            readers.k[k_slot],
            left,
            right,
            acc,
            mm2_cur,
            readers.ids.q[slot],
            readers.ids.k[k_slot],
        )
        pl.system.set_cross_core(
            pipe=pl.PipeType.FIX, event_id=SYNC_C2_TO_V2_FLAG_bn2s2[taskId % 2]
        )
        load_s2_score_side_bn2s2(
            curInfo,
            gm.tensor_dy,
            gm.tensor_v,
            do_cur,
            v_l1.current(),
            constInfo.dvSize,
            readers.ids.dy[slot],
        )
        sink_score_d256_bn2s2(
            curInfo,
            constInfo.dvSize,
            readers.dy[slot],
            readers.v[0],
            left,
            right,
            acc,
            mm1_cur,
            readers.ids.dy[slot],
            readers.ids.v,
        )
        pl.system.set_cross_core(
            pipe=pl.PipeType.FIX, event_id=SYNC_C1_TO_V2_FLAG_bn2s2[taskId % 2]
        )
        return
    if d_align < 512:
        if curInfo.loadKV == 1:
            k_l1.next()
        if qdo_preloaded:
            # The reader view shares storage and mutexes, but has its own valid shape.
            pl.set_validshape(q_cur, [curInfo.s1RealSize, constInfo.dSize])
            pl.set_validshape(do_cur, [curInfo.s1RealSize, constInfo.dvSize])
        else:
            prefetch_qdo_l1(
                constInfo, curInfo, gm.tensor_q, gm.tensor_dy, q_cur, do_cur
            )
        if split:
            prefetch_score_side_bn2s2(
                curInfo,
                taskId,
                gm.tensor_q,
                gm.tensor_k,
                qw,
                k_l1.current(),
                constInfo.dSize,
                next_index,
                next_info,
            )
        else:
            prefetch_normal_kv_bn2s2(
                constInfo,
                curInfo,
                gm.tensor_k,
                gm.tensor_v,
                k_l1.current(),
                v_l1.current(),
            )
    iterate_normal_score_qk_bn2s2(
        constInfo,
        curInfo,
        gm.tensor_q,
        gm.tensor_k,
        q_cur,
        k_l1,
        left,
        right,
        acc,
        mm2_cur,
        curInfo.loadKV,
    )
    pl.system.set_cross_core(
        pipe=pl.PipeType.FIX, event_id=SYNC_C2_TO_V2_FLAG_bn2s2[taskId % 2]
    )
    if split:
        prefetch_score_side_bn2s2(
            curInfo,
            taskId,
            gm.tensor_dy,
            gm.tensor_v,
            dyw,
            v_l1.current(),
            constInfo.dvSize,
            next_index,
            next_info,
        )
    iterate_normal_score_dyv_bn2s2(
        constInfo,
        curInfo,
        gm.tensor_dy,
        gm.tensor_v,
        do_cur,
        v_l1,
        left,
        right,
        acc,
        mm1_cur,
        curInfo.loadKV,
    )
    pl.system.set_cross_core(
        pipe=pl.PipeType.FIX, event_id=SYNC_C1_TO_V2_FLAG_bn2s2[taskId % 2]
    )


def next_normal_score_bn2s2(ci, sched, sw, cursor, batch_cursor):
    if sw.active == 1:
        index = next_normal_swizzle_bn2s2(
            sched.meta, ci, sw, sched.cBlockIdx, sched.cuQ, sched.cuKv, batch_cursor
        )
        next_cursor = sw.loop
    else:
        index, next_cursor = bn2s2_next_bn2s2(
            ci,
            cursor,
            sched.blockEnd,
            sched.cuQ,
            sched.cuKv,
            sched.usedQ,
            sched.usedKv,
            batch_cursor,
        )
    return index, next_cursor


def prime_dense_fallback_cursor(ci, sched, cursor):
    if (
        d_align == 128
        and dv_align == 128
        and mask_mode == 0
        and sink == 0
        and has_drop == 0
    ):
        if (
            ci.bSize >= 16
            and ci.sequsedQOptional + ci.sequsedKvOptional == 0
            and not sched.whole_kv_columns
            and ci.normalSwizzleEnabled == 0
            and ci.fixedGsHasPadding == 0
        ):
            prime_tnd_cursor_bn2s2(ci, sched, cursor)


def next_fallback_score_bn2s2(ci, sched, cursor, batch_cursor, task):
    if d_align == 128 and dv_align == 128 and mask_mode == 0 and sink == 0:
        if sched.whole_kv_columns:
            q_blocks = ci.s1Outer
            owner = (task // q_blocks) * sched.coreNum + sched.cBlockIdx
            owners_per_batch = ci.n2Size * ci.s2Outer
            index = pl.const(-1, pl.DT_INT64)
            if owner < ci.bSize * owners_per_batch:
                batch = owner // owners_per_batch
                local = owner % owners_per_batch
                head = local % ci.n2Size
                kv = local // ci.n2Size
                index = (
                    (batch * ci.n2Size + head) * ci.s2Outer + kv
                ) * q_blocks + task % q_blocks
            return index, cursor
    return fetch_work_gidx_bn2s2(
        ci,
        sched.meta,
        sched.fagOff,
        sched.cBlockIdx,
        sched.coreNum,
        sched.blockStart,
        sched.blockEnd,
        task,
        cursor,
        sched.numBlocks,
        0,
        sched.cuQ,
        sched.cuKv,
        sched.usedQ,
        sched.usedKv,
        batch_cursor,
    )


def set_score_task_bn2s2(
    ci, sched, infos, info, task, index, batch_cursor, sub=0, ring=2
):
    set_normal_bn2s2_run_info_bn2s2(
        ci,
        info,
        task,
        index,
        sub,
        task,
        sched.cuQ,
        sched.cuKv,
        sched.usedQ,
        sched.usedKv,
        batch_cursor,
    )
    apply_l0c_s2_bn2s2(ci, infos, info, task, ring)


def prefetch_normal_task_bn2s2(
    ci, sched, gm, infos, task, index, batch_cursor, qw, dyw, split=False
):
    if index >= 0:
        info = infos[task % 3]
        set_score_task_bn2s2(ci, sched, infos, info, task, index, batch_cursor, 0, 3)
        if not split:
            prefetch_qdo_l1(ci, info, gm.tensor_q, gm.tensor_dy, qw.next(), dyw.next())


def use_d192_columns_bn2s2():
    return (
        template == Tmpl.BN2S2
        and layout == 1
        and deter == 0
        and sink == 0
        and has_drop == 0
        and d_align == 192
    )


def use_d192_v128_slots_key_bn2s2():
    return (
        use_d192_columns_bn2s2()
        and dv_align == 128
        and (mask_mode == 0 or mask_mode == 3 or (mask_mode == 4 and swizzle == 1))
    )


def use_d192_scratch_key_bn2s2():
    return (
        use_d192_columns_bn2s2()
        and dv_align == 192
        and mask_mode == 3
        and swizzle == 1
        and input_dtype == pl.DT_BF16
    )


def configure_d192_scratch_bn2s2(ci, meta, cuq, cuk, fallback):
    # The FP32 dK workspace doubles as exclusive per-core scratch only when
    # every physical output row has a complete causal KV-column owner.
    if (
        use_d192_scratch_key_bn2s2()
        and fallback == 0
        and ci.completeKvOwner == 1
        and ci.dSize == 192
        and ci.dvSize == 192
        and ci.gSize == 1
        and ci.sequsedQOptional == 0
        and ci.sequsedKvOptional == 0
        and ci.t2Size * ci.n2Size >= ci.coreNum * 128
    ):
        sw = make_normal_swizzle_bn2s2(meta, ci)
        if sw.active == 1 and sw.kind == 1:
            covered = pl.const(1, pl.DT_INT64)
            for batch in pl.range(0, ci.bSize):
                q_rows = pl.getval(cuq, batch + 1) - pl.getval(cuq, batch)
                k_rows = pl.getval(cuk, batch + 1) - pl.getval(cuk, batch)
                if q_rows <= 0 or q_rows != k_rows:
                    covered = 0
            ci.wideKvSlots = covered


def d192_column_slot_bn2s2(base, core, width):
    return pl.make_tensor(
        pl.addptr(base, core * 128 * d_align),
        [1, 128, 1, width],
        [128 * width, width, width, 1],
        dtype=pl.DT_FP32,
    )


def use_sink_linear_prefix_bn2s2(ci):
    return (
        template == Tmpl.BN2S2
        and layout == 1
        and swizzle == 1
        and input_dtype == pl.DT_BF16
        and sink == 1
        and has_drop == 0
        and deter == 0
        and nz_out == 0
        and d_align == dv_align
        and ((d_align == 64 and mask_mode == 0) or (d_align == 256 and mask_mode == 3))
        and ci.gSize == 1
        and ci.sequsedQOptional + ci.sequsedKvOptional == 0
    )


def prime_tnd_cursor_bn2s2(ci, sched, cursor):
    # ASC SetOptionalInfo starts each linear stream at tndStartBIdx and
    # tndPrefixSum * n2G. Band masks can reuse the rectangular v3 prefix
    # for G=1. Keep the zero cursor for incompatible metadata.
    if (
        sched.blockStart > 0
        and sched.blockStart < sched.blockEnd
        and sched.fagOff >= 16
        and sched.fagOff + 416 <= ci.normalMetadataWords
    ):
        meta = sched.meta
        batch = pl.astype(
            pl.getval(
                meta,
                sched.fagOff + META_FAG_TND_START_BIDX_bn2s2 + sched.cBlockIdx,
            ),
            pl.DT_INT64,
        )
        tail = pl.astype(pl.getval(meta, 12), pl.DT_INT64)
        words = pl.astype(pl.getval(meta, 13), pl.DT_INT64)
        if (
            batch > 0
            and batch < ci.bSize
            and tail >= sched.fagOff + 416
            and tail % 16 == 0
            and words == 122 + 32 * ci.bSize + 396 + 290
            and tail + words <= ci.normalMetadataWords
            and pl.getval(meta, 14) == 3
            and pl.getval(meta, 15) == TND_TAIL_MAGIC_bn2s2
        ):
            # Serialize writes the mask in scalar[10] and the tile
            # prefix in batch[b][6]. Offsets count int32 words.
            if (
                pl.getval(meta, tail) == TND_TAIL_MAGIC_bn2s2
                and pl.getval(meta, tail + 1) == 3
                and pl.getval(meta, tail + 2) == words
                and pl.getval(meta, tail + 5) == ci.bSize
                and pl.getval(meta, tail + 8) == 0
                and pl.getval(meta, tail + 36) == mask_mode
                and (mask_mode == 0 or ci.gSize == 1)
            ):
                tiles = normal_meta_i64_bn2s2(meta, tail + 122 + 32 * batch + 12)
                if tiles >= 0 and tiles <= sched.blockStart:
                    begin = tiles * ci.n1Size
                    if begin <= sched.blockStart:
                        cursor.begin = begin
                        cursor.batch = batch


def use_d32_column_bn2s2(ci):
    # Exclude wide templates before the first runtime comparison. Their
    # second K panel cannot be traced against a D32 operand's 64-wide view.
    return (
        template == Tmpl.BN2S2
        and swizzle == 1
        and input_dtype == pl.DT_BF16
        and mask_mode == 0
        and d_align == 64
        and dv_align == 64
        and (
            is_plain_tnd_bn2s2()
            or (
                sink == 1
                and layout == 1
                and deter == 0
                and has_drop == 0
                and nz_out == 0
                and ci.gSize == 1
                and ci.sequsedQOptional + ci.sequsedKvOptional == 0
            )
        )
        and ci.dSize == 32
        and ci.dvSize == 32
    )


def use_full_width_bn2s2(ci):
    return (
        d_align == 512
        and dv_align == 512
        and layout == 1
        and deter == 0
        and (mask_mode == 3 or (has_drop == 0 and mask_mode == 0))
        and sink == 0
        and ci.wideKvSlots == 1
        and ci.dSize > 256
        and ci.dSize <= 384
        and ci.dvSize > 256
        and ci.dvSize <= 384
    )


def use_normal_sink_bn2s2():
    return (
        template == Tmpl.BN2S2
        and layout == 1
        and deter == 0
        and swizzle == 1
        and has_drop == 0
        and sink == 1
        and (mask_mode == 0 or mask_mode == 3)
        and d_align == dv_align
        and (d_align == 128 or d_align == 256)
    )


def is_plain_tnd_bn2s2():
    return has_drop == 0 and layout == 1 and deter == 0 and sink == 0


def is_plain_tnd_d256_bn2s2():
    return is_plain_tnd_bn2s2() and d_align == 256 and dv_align == 256


def use_banked_d256_key_bn2s2():
    return is_plain_tnd_d256_bn2s2() and mask_mode == 0 and swizzle == 1


def use_direct_d256_dv_bn2s2(ci):
    return (
        use_banked_d256_key_bn2s2()
        and template == Tmpl.BN2S2
        and input_dtype == pl.DT_FP16
        and ci.dSize == 256
        and ci.dvSize == 256
        and ci.wideKvSlots == 1
        and ci.wideKvDoubleBuffer == 1
        and ci.gSize == 1
        and ci.sequsedQOptional + ci.sequsedKvOptional == 0
    )


def _run_preload2_cube_bn2s2(constInfo, sched, gm, buf, runInfos):
    if use_d32_column_bn2s2(constInfo):
        run_normal_cube_body_bn2s2(
            constInfo, sched, gm, buf, runInfos, False, False, True
        )
    elif use_d192_scratch_key_bn2s2() and constInfo.wideKvSlots == 1:
        run_normal_cube_body_bn2s2(constInfo, sched, gm, buf, runInfos, False, True)
    elif use_full_width_bn2s2(constInfo):
        run_normal_cube_body_bn2s2(constInfo, sched, gm, buf, runInfos, True)
    else:
        run_normal_cube_body_bn2s2(constInfo, sched, gm, buf, runInfos, False)


def use_sink_stride96_bn2s2(ci):
    return (
        use_normal_sink_bn2s2()
        and d_align == 128
        and mask_mode == 3
        and input_dtype == pl.DT_BF16
        and nz_out == 0
        and ci.dSize > 80
        and ci.dSize <= 96
        and ci.dvSize == ci.dSize
    )


def publish_sink_column_bn2s2(ci, mm, acc, event):
    # ASC uses AlignTo16(D) as the FIX destination stride at column end.
    if use_sink_stride96_bn2s2(ci):
        packed = pl.reinterpret(mm, shape=[64, 96])
        pl.set_validshape(packed, [64, 96])
        pl.move(
            packed,
            acc,
            acc_to_vec_mode=pl.AccToVecMode.DualModeSplitM,
            phase=pl.STPhase.Final,
        )
        pl.system.set_cross_core(pipe=pl.PipeType.FIX, event_id=event)
    else:
        publish_ub_gradient_bn2s2(mm, acc, event)


def run_normal_cube_body_bn2s2(
    constInfo,
    sched,
    gm,
    buf,
    runInfos,
    full_width,
    scratch_path=False,
    d32_column=False,
):
    cBlockIdx = sched.cBlockIdx
    coreNum = sched.coreNum
    blockStart = sched.blockStart
    tensor_q = gm.tensor_q
    tensor_k = gm.tensor_k
    tensor_k_nt = gm.tensor_k_nt
    tensor_dy = gm.tensor_dy
    tensor_v = gm.tensor_v
    tensor_dq_ws = gm.tensor_dq_ws
    tensor_dv_out = gm.tensor_dv_out
    # 192/256 档的 dk/dv ws 段（仅 TND 二进制消费；dense/直出档由派发段的
    # 哑元占位，未走分支不 trace）。
    tensor_dk_ws = gm.tensor_dk_ws
    tensor_dv_ws = gm.tensor_dv_ws
    mm1_res = buf.mm1_res
    mm2_res = buf.mm2_res
    q_l1 = buf.q_l1
    k_l1 = buf.k_l1
    k_l1_n = buf.k_l1_n
    if d_align < 512:
        k_l1 = make_plan_k_l1_bn2s2()
        k_l1_n = make_plan_k_normal_l1_bn2s2()
    v_l1 = buf.v_l1
    do_l1 = buf.do_l1
    left = buf.left
    right = buf.right
    score_left = left
    gradient_right = right
    if d32_column:
        q_l1 = make_d32_operand_l1_bn2s2(False)
        do_l1 = make_d32_operand_l1_bn2s2(True)
        score_left = pl.reinterpret(left, shape=[128, 64], layout=pl.NZ)
        gradient_right = pl.reinterpret(right, shape=[128, 64], layout=pl.ZN)
    acc = buf.acc
    dk_acc = buf.dk_acc
    dv_acc = buf.dv_acc
    left_read = left
    if d_align == 64 and dv_align == 64:
        acc = make_plan_acc_bn2s2()
        dk_acc = make_plan_dk0_bn2s2()
        dv_acc = make_plan_dv0_bn2s2()
    resident_slots = use_d192_v128_slots_key_bn2s2()
    # Ordinary D32 already owns two score slots. Publish dK before C5 and
    # dV after C5, then wait for both AIVs before either slot is reused.
    sink_s2 = use_normal_sink_bn2s2() or (d32_column and sink == 1)
    split_inputs = (is_plain_tnd_bn2s2() or sink_s2) and d_align <= 192
    if scratch_path or (d_align == 192 and dv_align == 128):
        # Dv192 uses [0,128) KiB for scores, dQ and dK, [128,224) for dV.
        acc = make_plan_acc_bn2s2()
        dv_acc = make_plan_dv0_bn2s2()
        if not scratch_path:
            dk_acc = make_plan_dk0_bn2s2()
        dk_target = tensor_dk_ws
        dv_target = tensor_dv_out
        if scratch_path or resident_slots:
            dk_target = d192_column_slot_bn2s2(gm.dk_slot_base, cBlockIdx, d_align)
        if resident_slots:
            dv_target = d192_column_slot_bn2s2(gm.dv_slot_base, cBlockIdx, dv_align)
        left_read = make_wide_l0a_reader_bn2s2()
    if d_align >= 256:
        left_read = make_wide_l0a_reader_bn2s2()
    if full_width:
        scratch = make_normal_384_operand_bn2s2(False, False)
        scratch_read = make_normal_384_operand_bn2s2(False, True)
        v_write = make_normal_384_operand_bn2s2(True, False)
        v_read = make_normal_384_operand_bn2s2(True, True)
        k_write = make_normal_384_k_bn2s2(True, False)
        k_score = make_normal_384_k_bn2s2(True, True)
        k_grad = make_normal_384_k_bn2s2(False, True)
        grad_acc = make_normal_384_grad_acc_bn2s2()
        score_k_slot = pl.astype(1, pl.DT_INT64)
        grad_k_slot = pl.astype(1, pl.DT_INT64)
    # 192 档真两块；64/128 档 chunk1 同址别名 chunk0，未用即剪。
    dk_acc1 = buf.dk_acc1
    dv_acc1 = buf.dv_acc1
    ds_l1 = buf.ds_l1
    ds_t_l1 = buf.ds_t_l1
    p_t_l1 = buf.p_t_l1
    hold_sink = (
        sink_s2
        and d_align == 256
        and nz_out == 0
        and (input_dtype == pl.DT_FP16 or mask_mode == 3)
    )
    readers = 0
    if hold_sink:
        readers = make_sink_d256_readers_bn2s2()
        k_l1_n = make_sink_d256_kv_bn2s2(False, False)
        ds_l1 = make_sink_d256_cv_bn2s2(False, False)
        ds_t_l1 = make_sink_d256_cv_bn2s2(False, True)
        p_t_l1 = make_sink_d256_cv_bn2s2(True, True)
    taskId = 0
    cursor = blockStart
    needSync = 0
    slotInUse = 0
    if d_align == 256:
        resident_dv = make_normal_full_dv_bn2s2()
        direct_dv = use_direct_d256_dv_bn2s2(constInfo)
    banked_columns = full_width or use_banked_d256_key_bn2s2()
    if banked_columns:
        columnBank = pl.astype(0, pl.DT_INT64)
        closedColumns = pl.astype(0, pl.DT_INT64)
    # TND 复用：非确定变长解码需要 per-core batch cursor（dense 二进制不消费）。
    batchCursor = init_tnd_batch_cursor()
    normalSwizzle = make_normal_swizzle_bn2s2(sched.meta, constInfo)
    if (
        (resident_slots and mask_mode != 4)
        or use_sink_linear_prefix_bn2s2(constInfo)
        or use_compact_dense_columns_bn2s2(constInfo)
    ) and normalSwizzle.active == 0:
        prime_tnd_cursor_bn2s2(constInfo, sched, batchCursor)
    currentIndex = pl.const(-1, pl.DT_INT64)
    if d_align <= 192:
        # Q/dY has at least three L1 slots: one for the next score, one for
        # the current score and one for the preceding task's gradients.
        if d32_column:
            q_writer = make_d32_operand_l1_bn2s2(False)
            dy_writer = make_d32_operand_l1_bn2s2(True)
        else:
            q_writer = make_q_l1(True)
            dy_writer = make_do_l1(True)
        currentIndex, cursor = next_normal_score_bn2s2(
            constInfo, sched, normalSwizzle, cursor, batchCursor
        )
        prefetch_normal_task_bn2s2(
            constInfo,
            sched,
            gm,
            runInfos,
            0,
            currentIndex,
            batchCursor,
            q_writer,
            dy_writer,
            split_inputs,
        )
    while True:
        gIdx = pl.const(-1, pl.DT_INT64)
        if d_align <= 192:
            gIdx = currentIndex
            if gIdx >= 0:
                currentIndex, cursor = next_normal_score_bn2s2(
                    constInfo, sched, normalSwizzle, cursor, batchCursor
                )
                prefetch_normal_task_bn2s2(
                    constInfo,
                    sched,
                    gm,
                    runInfos,
                    taskId + 1,
                    currentIndex,
                    batchCursor,
                    q_writer,
                    dy_writer,
                    split_inputs,
                )
        else:
            gIdx, cursor = next_normal_score_bn2s2(
                constInfo, sched, normalSwizzle, cursor, batchCursor
            )
        mm2_cur = mm2_res.next()
        mm1_cur = mm1_res.next()
        q_cur = q_l1.next()
        do_cur = do_l1.next()
        # Drain also consumes the previous credit before a final single-task column.
        if needSync == 1:
            pl.system.wait_cross_core(
                pipe=pl.PipeType.FIX, event_id=SYNC_DETER_FIX_FLAG_bn2s2
            )
            needSync = 0
        if gIdx >= 0:
            if d_align <= 192:
                curInfo = runInfos[taskId % 3]
            else:
                curInfo = runInfos[taskId % 2]
                set_score_task_bn2s2(
                    constInfo, sched, runInfos, curInfo, taskId, gIdx, batchCursor, 0, 2
                )
            if full_width:
                if curInfo.loadKV == 1:
                    score_k_slot = 1 - score_k_slot
                normal_384_score_pair_bn2s2(
                    constInfo,
                    curInfo,
                    gm,
                    scratch,
                    scratch_read,
                    k_write,
                    k_score,
                    v_write,
                    v_read,
                    score_k_slot,
                    left,
                    right,
                    acc[0],
                    mm1_cur,
                    mm2_cur,
                    taskId,
                )
            else:
                normal_score_pair_bn2s2(
                    constInfo,
                    curInfo,
                    gm,
                    q_cur,
                    do_cur,
                    k_l1,
                    v_l1,
                    score_left,
                    right,
                    acc,
                    mm1_cur,
                    mm2_cur,
                    taskId,
                    d_align <= 192,
                    split_inputs,
                    currentIndex,
                    runInfos[(taskId + 1) % 3] if split_inputs else curInfo,
                    q_writer if split_inputs else q_l1,
                    dy_writer if split_inputs else do_l1,
                    hold_sink,
                    readers,
                )
        if taskId > 0:
            if d_align <= 192:
                fixInfo = runInfos[(taskId + 2) % 3]
            else:
                fixInfo = runInfos[(taskId + 1) % 2]
            q_fix = q_l1.previous()
            do_fix = do_l1.previous()
            mm1_prev = mm1_res.previous()
            mm2_prev = mm2_res.previous()
            # Match ordinary S2 Vector's dS then P publication before C3.
            if (
                sink_s2
                and nz_out == 0
                and (
                    d32_column
                    or (d_align == 128 and mask_mode == 3 and input_dtype == pl.DT_BF16)
                    or (
                        d_align == 256 and (input_dtype == pl.DT_FP16 or mask_mode == 3)
                    )
                )
            ):
                pl.system.wait_cross_core(
                    pipe=pl.PipeType.MTE1, event_id=SYNC_V3_TO_C3_FLAG_bn2s2
                )
                pl.system.wait_cross_core(
                    pipe=pl.PipeType.MTE1, event_id=SYNC_V4_TO_C5_FLAG_bn2s2
                )
            else:
                pl.system.wait_cross_core(
                    pipe=pl.PipeType.MTE1, event_id=SYNC_V4_TO_C5_FLAG_bn2s2
                )
                pl.system.wait_cross_core(
                    pipe=pl.PipeType.MTE1, event_id=SYNC_V3_TO_C3_FLAG_bn2s2
                )
            if d_align < 512:
                if fixInfo.loadKV == 1:
                    k_l1_n.next()
            k_mutex = 0
            q_mutex = 0
            dy_mutex = 0
            if hold_sink:
                # K advances by changed column. Q and dY advance by task, including drain.
                k_mutex = readers.ids.k[k_l1_n.cursor.cursor % 2]
                late_slot = (taskId + 1) % 2
                q_mutex = readers.ids.q[late_slot]
                dy_mutex = readers.ids.dy[late_slot]
                q_fix = readers.q[late_slot]
                do_fix = readers.dy[late_slot]
                pl.set_validshape(q_fix, [fixInfo.s1RealSize, constInfo.dSize])
                pl.set_validshape(do_fix, [fixInfo.s1RealSize, constInfo.dvSize])
            if full_width:
                if fixInfo.loadKV == 1:
                    grad_k_slot = 1 - grad_k_slot
                normal_384_dq_bn2s2(
                    constInfo,
                    fixInfo,
                    ds_l1.current(),
                    k_grad,
                    grad_k_slot,
                    tensor_dq_ws,
                    left,
                    left_read,
                    right,
                    grad_acc[0],
                )
            elif d_align == 192 and dv_align == 128:
                normal_full_dq_bn2s2(
                    constInfo,
                    fixInfo,
                    tensor_dq_ws,
                    ds_l1.current(),
                    k_l1_n,
                    left,
                    right,
                    acc,
                    left_read,
                )
            else:
                iterate_mm_dsk_bn2s2(
                    constInfo,
                    fixInfo,
                    tensor_k_nt,
                    tensor_dq_ws,
                    fixInfo.loadKV,
                    ds_l1.current(),
                    k_l1_n,
                    left,
                    right,
                    acc,
                    mm1_prev,
                    cBlockIdx,
                    d_align < 512,
                    left_read,
                    scratch_path,
                    hold_sink,
                    k_mutex,
                )
            # Narrow columns publish directly. Wider paths retain their
            # column owners through the final FIX and the matching AIV read.
            if d_align <= 128:
                iterate_mm_dsq_bn2s2(
                    constInfo,
                    fixInfo,
                    ds_t_l1.current(),
                    q_fix,
                    left,
                    gradient_right,
                    dk_acc,
                    dk_acc,
                    fixInfo.dkvAcc,
                )
                if sink_s2:
                    if fixInfo.flushDkv == 1:
                        publish_sink_column_bn2s2(
                            constInfo,
                            mm1_prev,
                            dk_acc.current(),
                            SYNC_C4_TO_V6_FLAG_bn2s2,
                        )
                    # C5 reads P and dO. Both dS consumers have finished.
                    pl.system.set_cross_core(
                        pipe=pl.PipeType.MTE1, event_id=SYNC_C4_TO_V3_FLAG_bn2s2
                    )
                iterate_mm_pdy_bn2s2(
                    constInfo,
                    fixInfo,
                    p_t_l1.current(),
                    do_fix,
                    left,
                    gradient_right,
                    dv_acc,
                    dv_acc,
                    fixInfo.dkvAcc,
                )
                if fixInfo.flushDkv == 1:
                    if not sink_s2:
                        publish_ub_gradient_bn2s2(
                            mm1_prev if d32_column else mm2_prev,
                            dk_acc.current(),
                            SYNC_C4_TO_V6_FLAG_bn2s2,
                        )
                    if d32_column or sink_s2:
                        publish_sink_column_bn2s2(
                            constInfo,
                            mm2_prev,
                            dv_acc.current(),
                            SYNC_C3_TO_V5_FLAG_bn2s2,
                        )
                    else:
                        pl.store(
                            tensor_dv_out,
                            dv_acc.current(),
                            [fixInfo.idx0KV, fixInfo.keyOffset, fixInfo.idx2KV, 0],
                            order=[1, 3],
                            atomic=pl.AtomicType.AtomicNone,
                            phase=pl.STPhase.Final,
                        )
                    needSync = 1
            elif scratch_path or (d_align == 192 and dv_align == 128):
                publish_kv = (
                    resident_slots
                    and constInfo.wideKvSlots == 1
                    and fixInfo.flushDkv == 1
                )
                if scratch_path:
                    d192_stream_dk_bn2s2(
                        constInfo,
                        fixInfo,
                        ds_t_l1.current(),
                        q_fix,
                        left,
                        right,
                        acc,
                        dk_target,
                        slotInUse,
                    )
                    if fixInfo.flushDkv == 1:
                        slotInUse = 1
                else:
                    normal_resident_full_held_bn2s2(
                        fixInfo,
                        ds_t_l1.current(),
                        q_fix,
                        left,
                        right,
                        dk_acc.current(),
                        tensor_dk_ws,
                        constInfo.dSize,
                        192,
                        left_read,
                        constInfo.completeKvOwner,
                        dk_target,
                        True,
                        False,
                        resident_slots,
                    )
                if publish_kv:
                    pl.system.set_cross_core(
                        pipe=pl.PipeType.FIX, event_id=SYNC_C4_TO_V6_FLAG_bn2s2
                    )
                if scratch_path or (
                    resident_slots and (mask_mode != 4 or constInfo.wideKvSlots == 1)
                ):
                    pl.system.set_cross_core(
                        pipe=pl.PipeType.MTE1, event_id=SYNC_C4_TO_V3_FLAG_bn2s2
                    )
                normal_resident_full_held_bn2s2(
                    fixInfo,
                    p_t_l1.current(),
                    do_fix,
                    left,
                    right,
                    dv_acc.current(),
                    tensor_dv_ws,
                    constInfo.dvSize,
                    dv_align,
                    left_read,
                    constInfo.completeKvOwner,
                    dv_target,
                    True,
                    False,
                    resident_slots,
                )
                if publish_kv:
                    pl.system.set_cross_core(
                        pipe=pl.PipeType.FIX, event_id=SYNC_C3_TO_V5_FLAG_bn2s2
                    )
            elif d_align == 192:
                iterate_mm_dsq_bn2s2(
                    constInfo,
                    fixInfo,
                    ds_t_l1.current(),
                    q_fix,
                    left,
                    right,
                    dk_acc,
                    dk_acc1,
                    fixInfo.dkvAcc,
                )
                iterate_mm_pdy_bn2s2(
                    constInfo,
                    fixInfo,
                    p_t_l1.current(),
                    do_fix,
                    left,
                    right,
                    dv_acc,
                    dv_acc1,
                    fixInfo.dkvAcc,
                )
                if fixInfo.flushDkv == 1:
                    flush_owned_dk_bn2s2(
                        constInfo,
                        fixInfo,
                        tensor_dk_ws,
                        dk_acc,
                        dk_acc1,
                        constInfo.completeKvOwner,
                        tensor_dk_ws,
                        True,
                    )
                    flush_owned_dv_bn2s2(
                        constInfo,
                        fixInfo,
                        tensor_dv_ws,
                        dv_acc,
                        dv_acc1,
                        constInfo.completeKvOwner,
                        tensor_dv_out,
                        True,
                    )
            elif full_width or (d_align >= 256 and constInfo.wideKvSlots == 1):
                offset = cBlockIdx * 128 * d_align
                if banked_columns:
                    # A column can span several tasks. Acquire its bank once,
                    # before the first non-atomic write, never during accumulation.
                    if (
                        fixInfo.dkvAcc == 0
                        and closedColumns >= 1 + constInfo.wideKvDoubleBuffer
                    ):
                        pl.system.wait_cross_core(
                            pipe=pl.PipeType.FIX,
                            event_id=WIDE_KV_READ_DONE_bn2s2[columnBank],
                        )
                    offset = offset + columnBank * coreNum * 128 * d_align
                else:
                    if slotInUse == 1:
                        pl.system.wait_cross_core(
                            pipe=pl.PipeType.FIX, event_id=SYNC_DETER_FIX_FLAG_bn2s2
                        )
                        slotInUse = 0
                strideK = (constInfo.dSize + 15) // 16 * 16
                strideV = (constInfo.dvSize + 15) // 16 * 16
                sk = pl.make_tensor(
                    pl.addptr(gm.dk_slot_base, offset),
                    [1, 128, 1, constInfo.dSize],
                    [128 * strideK, strideK, strideK, 1],
                    dtype=pl.DT_FP32,
                )
                sv = pl.make_tensor(
                    pl.addptr(gm.dv_slot_base, offset),
                    [1, 128, 1, constInfo.dvSize],
                    [128 * strideV, strideV, strideV, 1],
                    dtype=pl.DT_FP32,
                )
                qIdx = [fixInfo.idx0Q, fixInfo.queryOffset, fixInfo.idx2Q]
                if full_width:
                    normal_384_slot_gradient_bn2s2(
                        fixInfo,
                        ds_t_l1.current(),
                        tensor_q,
                        constInfo.dSize,
                        scratch[0],
                        scratch_read[0],
                        sk,
                        left,
                        left_read,
                        right,
                        grad_acc[0],
                    )
                    # dQ and dK have copied dS to L0A. Vec3 can refill its L1 slot during dV.
                    pl.system.set_cross_core(
                        pipe=pl.PipeType.MTE1, event_id=SYNC_C4_TO_V3_FLAG_bn2s2
                    )
                else:
                    iterate_normal_n_left_reuse_bn2s2(
                        ds_t_l1.current(),
                        q_fix,
                        left,
                        left_read,
                        right,
                        acc,
                        sk,
                        [0, 0, 0],
                        fixInfo.s2RealSize,
                        fixInfo.s1RealSize,
                        constInfo.dSize,
                        tensor_q,
                        qIdx,
                        fixInfo.dkvAcc == 0,
                        hold_sink,
                        q_mutex,
                    )
                if fixInfo.flushDkv == 1:
                    if banked_columns:
                        pl.system.set_cross_core(
                            pipe=pl.PipeType.FIX,
                            event_id=WIDE_DK_READY_bn2s2[columnBank],
                        )
                    else:
                        pl.system.set_cross_core(
                            pipe=pl.PipeType.FIX, event_id=SYNC_C4_TO_V6_FLAG_bn2s2
                        )
                if sink_s2:
                    pl.system.set_cross_core(
                        pipe=pl.PipeType.MTE1, event_id=SYNC_C4_TO_V3_FLAG_bn2s2
                    )
                if full_width:
                    normal_384_slot_gradient_bn2s2(
                        fixInfo,
                        p_t_l1.current(),
                        tensor_dy,
                        constInfo.dvSize,
                        scratch[0],
                        scratch_read[0],
                        sv,
                        left,
                        left_read,
                        right,
                        grad_acc[0],
                    )
                elif d_align == 256:
                    normal_resident_full_held_bn2s2(
                        fixInfo,
                        p_t_l1.current(),
                        do_fix,
                        left,
                        right,
                        resident_dv[0],
                        sv,
                        constInfo.dvSize,
                        256,
                        left_read,
                        direct_dv,
                        tensor_dv_out,
                        False,
                        True,
                        False,
                        hold_sink,
                        dy_mutex,
                    )
                else:
                    iterate_normal_n_left_reuse_bn2s2(
                        p_t_l1.current(),
                        do_fix,
                        left,
                        left_read,
                        right,
                        acc,
                        sv,
                        [0, 0, 0],
                        fixInfo.s2RealSize,
                        fixInfo.s1RealSize,
                        constInfo.dvSize,
                        tensor_dy,
                        qIdx,
                        fixInfo.dkvAcc == 0,
                    )
                if fixInfo.flushDkv == 1:
                    if banked_columns:
                        pl.system.set_cross_core(
                            pipe=pl.PipeType.FIX,
                            event_id=WIDE_DV_READY_bn2s2[columnBank],
                        )
                        columnBank = (1 - columnBank) * constInfo.wideKvDoubleBuffer
                        closedColumns = closedColumns + 1
                    else:
                        pl.system.set_cross_core(
                            pipe=pl.PipeType.FIX, event_id=SYNC_C3_TO_V5_FLAG_bn2s2
                        )
                        slotInUse = 1
            elif d_align == 256:
                # dK accumulates by task. dV remains in L0C until column flush.
                iterate_normal_n_left_reuse_bn2s2(
                    ds_t_l1.current(),
                    q_fix,
                    left,
                    left_read,
                    right,
                    acc,
                    tensor_dk_ws,
                    [fixInfo.idx0KV, fixInfo.keyOffset, fixInfo.idx2KV],
                    fixInfo.s2RealSize,
                    fixInfo.s1RealSize,
                    constInfo.dSize,
                    0,
                    0,
                    False,
                    hold_sink,
                    q_mutex,
                )
                if sink_s2:
                    pl.system.set_cross_core(
                        pipe=pl.PipeType.MTE1, event_id=SYNC_C4_TO_V3_FLAG_bn2s2
                    )
                normal_resident_full_held_bn2s2(
                    fixInfo,
                    p_t_l1.current(),
                    do_fix,
                    left,
                    right,
                    resident_dv[0],
                    tensor_dv_ws,
                    constInfo.dvSize,
                    256,
                    left_read,
                    0,
                    tensor_dv_ws,
                    False,
                    False,
                    False,
                    hold_sink,
                    dy_mutex,
                )
            else:
                # 512/768：C4/C5 双逐 task 原子进 ws，L0C 不驻留，列首列末无
                # 额外动作。
                iterate_mm_dsq_bn2s2(
                    constInfo,
                    fixInfo,
                    ds_t_l1.current(),
                    q_fix,
                    left,
                    right,
                    acc,
                    acc,
                    0,
                    tensor_dk_ws,
                    tensor_q,
                    left_read,
                )
                iterate_mm_pdy_bn2s2(
                    constInfo,
                    fixInfo,
                    p_t_l1.current(),
                    do_fix,
                    left,
                    right,
                    acc,
                    acc,
                    0,
                    tensor_dv_ws,
                    tensor_dy,
                    left_read,
                )
            pl.system.set_cross_core(
                pipe=pl.PipeType.MTE1, event_id=SYNC_C5_TO_V4_FLAG_bn2s2
            )
            if (
                not full_width
                and not scratch_path
                and not sink_s2
                and (
                    not resident_slots
                    or (mask_mode == 4 and constInfo.wideKvSlots == 0)
                )
            ):
                pl.system.set_cross_core(
                    pipe=pl.PipeType.MTE1, event_id=SYNC_C4_TO_V3_FLAG_bn2s2
                )
        if gIdx < 0:
            break
        taskId = taskId + 1
    if banked_columns:
        # Retire outstanding reads in issue order, including a final column
        # with a single useful half-row. Both AIVs send a credit for it.
        if constInfo.wideKvDoubleBuffer == 1 and closedColumns >= 2:
            pl.system.wait_cross_core(
                pipe=pl.PipeType.FIX, event_id=WIDE_KV_READ_DONE_bn2s2[columnBank]
            )
        if closedColumns > 0:
            lastBank = (1 - columnBank) * constInfo.wideKvDoubleBuffer
            pl.system.wait_cross_core(
                pipe=pl.PipeType.FIX, event_id=WIDE_KV_READ_DONE_bn2s2[lastBank]
            )
    elif (scratch_path or d_align >= 256) and slotInUse == 1:
        pl.system.wait_cross_core(
            pipe=pl.PipeType.FIX, event_id=SYNC_DETER_FIX_FLAG_bn2s2
        )
    if needSync == 1:
        pl.system.wait_cross_core(
            pipe=pl.PipeType.FIX, event_id=SYNC_DETER_FIX_FLAG_bn2s2
        )


def use_gs_early_p_bn2s2():
    return (
        layout == 1
        and deter == 0
        and has_drop == 0
        and sink == 0
        and d_align == dv_align
        and (d_align == 256 or (d_align == 128 and mask_mode == 0))
    )


def _run_preload2_cube_gs_normal_bn2s2(
    constInfo,
    sched,
    gm,
    buf,
    runInfos,
):
    cBlockIdx = sched.cBlockIdx
    blockStart = sched.blockStart
    blockEnd = sched.blockEnd
    if use_gs_early_p_bn2s2() and d_align == 128:
        if (
            not sched.whole_kv_columns
            and constInfo.normalSwizzleEnabled == 0
            and sched.numBlocks == 0
        ):
            return
    batchCursor = init_tnd_batch_cursor()
    prime_dense_fallback_cursor(constInfo, sched, batchCursor)
    tensor_q = gm.tensor_q
    tensor_k_nt = gm.tensor_k_nt
    tensor_dy = gm.tensor_dy
    tensor_dq_ws = gm.tensor_dq_ws
    tensor_dk_ws = gm.tensor_dk_ws
    tensor_dv_ws = gm.tensor_dv_ws
    mm1_res = buf.mm1_res
    mm2_res = buf.mm2_res
    q_l1 = buf.q_l1
    k_l1 = buf.k_l1
    k_l1_n = buf.k_l1_n
    if d_align < 512:
        # Same physical K slots and mutexes; delayed dQ advances its own view.
        k_l1 = make_plan_k_l1_bn2s2()
        k_l1_n = make_plan_k_normal_l1_bn2s2()
    v_l1 = buf.v_l1
    do_l1 = buf.do_l1
    left = buf.left
    right = buf.right
    acc = buf.acc
    left_read = left
    if d_align >= 256 or (d_align == 192 and dv_align == 128):
        left_read = make_wide_l0a_reader_bn2s2()
    early_p = use_gs_early_p_bn2s2()
    sink_gs = use_normal_sink_bn2s2() and mask_mode == 0
    sink_dv = (
        template == Tmpl.BN2S2
        and layout == 1
        and deter == 0
        and swizzle == 1
        and mask_mode == 0
        and sink == 1
        and has_drop == 0
        and input_dtype == pl.DT_BF16
        and d_align == 256
        and dv_align == 256
    )
    use_resident_dv = early_p and d_align == 256
    if use_resident_dv or sink_dv:
        resident_dv = make_normal_full_dv_bn2s2()
    if sink_dv:
        # ASC retains dV across adjacent tasks of the same local KV run.
        # GS can split a column across cores, so keep the atomic workspace
        # flush even when P is sent before dS.
        use_resident_dv = (
            constInfo.dSize == 256
            and constInfo.dvSize == 256
            and constInfo.s1Size > 64
            and constInfo.s2Size > 64
            and constInfo.gSize == 1
            and constInfo.normalSwizzleEnabled == 0
            and constInfo.sequsedQOptional + constInfo.sequsedKvOptional == 0
        )
    if early_p and d_align == 128:
        linear_mha = (
            constInfo.normalSwizzleEnabled == 0
            and constInfo.gSize == 1
            and constInfo.dSize == 128
            and constInfo.dvSize == 128
            and constInfo.sequsedQOptional + constInfo.sequsedKvOptional == 0
        )
    if d_align <= 192:
        """
           BN2S2 回退到 GS 时，d_align <= 192 的 buffer 包含 dK 和 dV 累加区。
        """
        dk_acc0 = buf.dk_acc
        dk_acc1 = buf.dk_acc1
        dv_acc0 = buf.dv_acc
        dv_acc1 = buf.dv_acc1
    if d_align == 192 and dv_align == 128:
        # Shared C1/C2/dQ phases and disjoint full-width dK/dV residents.
        acc = make_plan_acc_bn2s2()
        dk_acc0 = make_plan_dk0_bn2s2()
        dv_acc0 = make_plan_dv0_bn2s2()
    ds_l1 = buf.ds_l1
    ds_t_l1 = buf.ds_t_l1
    p_t_l1 = buf.p_t_l1
    taskId = 0
    denseCursor = blockStart
    split_inputs = (early_p or sink_gs) and d_align == 128
    currentIndex = pl.const(-1, pl.DT_INT64)
    if d_align <= 192:
        q_writer = make_q_l1(True)
        dy_writer = make_do_l1(True)
        currentIndex, denseCursor = next_fallback_score_bn2s2(
            constInfo, sched, denseCursor, batchCursor, 0
        )
        prefetch_normal_task_bn2s2(
            constInfo,
            sched,
            gm,
            runInfos,
            0,
            currentIndex,
            batchCursor,
            q_writer,
            dy_writer,
            split_inputs,
        )
    while True:
        gIdx = pl.const(-1, pl.DT_INT64)
        if d_align <= 192:
            gIdx = currentIndex
            if gIdx >= 0:
                currentIndex, denseCursor = next_fallback_score_bn2s2(
                    constInfo, sched, denseCursor, batchCursor, taskId + 1
                )
                prefetch_normal_task_bn2s2(
                    constInfo,
                    sched,
                    gm,
                    runInfos,
                    taskId + 1,
                    currentIndex,
                    batchCursor,
                    q_writer,
                    dy_writer,
                    split_inputs,
                )
        else:
            gIdx, denseCursor = next_fallback_score_bn2s2(
                constInfo, sched, denseCursor, batchCursor, taskId
            )
        mm2_cur = mm2_res.next()
        mm1_cur = mm1_res.next()
        q_cur = q_l1.next()
        do_cur = do_l1.next()
        curInfo = runInfos[0]
        if gIdx >= 0:
            if d_align <= 192:
                curInfo = runInfos[taskId % 3]
            else:
                curInfo = runInfos[taskId % 2]
                set_score_task_bn2s2(
                    constInfo, sched, runInfos, curInfo, taskId, gIdx, batchCursor, 0, 2
                )
            normal_score_pair_bn2s2(
                constInfo,
                curInfo,
                gm,
                q_cur,
                do_cur,
                k_l1,
                v_l1,
                left,
                right,
                acc,
                mm1_cur,
                mm2_cur,
                taskId,
                d_align <= 192,
                split_inputs,
                currentIndex,
                runInfos[(taskId + 1) % 3] if split_inputs else curInfo,
                q_writer if split_inputs else q_l1,
                dy_writer if split_inputs else do_l1,
            )
        if taskId > 0:
            if d_align <= 192:
                fixInfo = runInfos[(taskId + 2) % 3]
            else:
                fixInfo = runInfos[(taskId + 1) % 2]
            q_fix = q_l1.previous()
            do_fix = do_l1.previous()
            pl.system.wait_cross_core(
                pipe=pl.PipeType.MTE1, event_id=SYNC_V4_TO_C5_FLAG_bn2s2
            )
            if not early_p and not sink_gs:
                pl.system.wait_cross_core(
                    pipe=pl.PipeType.MTE1, event_id=SYNC_V3_TO_C3_FLAG_bn2s2
                )
            # Preserve GS order and metadata owners: dV -> dQ -> dK.
            # Each resident uses dkvAcc and flushDkv from apply_l0c_s2;
            # the new full-width D192/Dv128 helper performs its own final FIX.
            if d_align == 192 and dv_align == 128:
                normal_resident_full_held_bn2s2(
                    fixInfo,
                    p_t_l1.current(),
                    do_fix,
                    left,
                    right,
                    dv_acc0.current(),
                    tensor_dv_ws,
                    constInfo.dvSize,
                    128,
                    left_read,
                    0,
                    tensor_dv_ws,
                    False,
                )
            elif d_align <= 192:
                iterate_mm_pdy_bn2s2(
                    constInfo,
                    fixInfo,
                    p_t_l1.current(),
                    do_fix,
                    left,
                    right,
                    dv_acc0,
                    dv_acc1,
                    fixInfo.dkvAcc,
                )
            elif use_resident_dv:
                normal_resident_full_held_bn2s2(
                    fixInfo,
                    p_t_l1.current(),
                    do_fix,
                    left,
                    right,
                    resident_dv[0],
                    tensor_dv_ws,
                    constInfo.dvSize,
                    256,
                    left_read,
                    0,
                    tensor_dv_ws,
                    False,
                )
            elif d_align == 256:
                iterate_normal_n_left_reuse_bn2s2(
                    p_t_l1.current(),
                    do_fix,
                    left,
                    left_read,
                    right,
                    acc,
                    tensor_dv_ws,
                    [fixInfo.idx0KV, fixInfo.keyOffset, fixInfo.idx2KV],
                    fixInfo.s2RealSize,
                    fixInfo.s1RealSize,
                    constInfo.dvSize,
                )
            else:
                iterate_mm_pdy_bn2s2(
                    constInfo,
                    fixInfo,
                    p_t_l1.current(),
                    do_fix,
                    left,
                    right,
                    acc,
                    acc,
                    0,
                    tensor_dv_ws,
                    tensor_dy,
                    left_read,
                )
            pl.system.set_cross_core(
                pipe=pl.PipeType.MTE1, event_id=SYNC_C5_TO_V4_FLAG_bn2s2
            )
            if early_p or sink_gs:
                pl.system.wait_cross_core(
                    pipe=pl.PipeType.MTE1, event_id=SYNC_V3_TO_C3_FLAG_bn2s2
                )
            if d_align < 512:
                if fixInfo.loadKV == 1:
                    k_l1_n.next()
            if d_align == 192 and dv_align == 128:
                normal_full_dq_bn2s2(
                    constInfo,
                    fixInfo,
                    tensor_dq_ws,
                    ds_l1.current(),
                    k_l1_n,
                    left,
                    right,
                    acc,
                    left_read,
                )
            else:
                iterate_mm_dsk_bn2s2(
                    constInfo,
                    fixInfo,
                    tensor_k_nt,
                    tensor_dq_ws,
                    fixInfo.loadKV,
                    ds_l1.current(),
                    k_l1_n,
                    left,
                    right,
                    acc,
                    mm1_cur,
                    cBlockIdx,
                    d_align < 512,
                    left_read,
                )
            if d_align == 192 and dv_align == 128:
                normal_resident_full_held_bn2s2(
                    fixInfo,
                    ds_t_l1.current(),
                    q_fix,
                    left,
                    right,
                    dk_acc0.current(),
                    tensor_dk_ws,
                    constInfo.dSize,
                    192,
                    left_read,
                    0,
                    tensor_dk_ws,
                    False,
                )
            elif d_align <= 192:
                iterate_mm_dsq_bn2s2(
                    constInfo,
                    fixInfo,
                    ds_t_l1.current(),
                    q_fix,
                    left,
                    right,
                    dk_acc0,
                    dk_acc1,
                    fixInfo.dkvAcc,
                )
            elif d_align == 256:
                iterate_normal_n_left_reuse_bn2s2(
                    ds_t_l1.current(),
                    q_fix,
                    left,
                    left_read,
                    right,
                    acc,
                    tensor_dk_ws,
                    [fixInfo.idx0KV, fixInfo.keyOffset, fixInfo.idx2KV],
                    fixInfo.s2RealSize,
                    fixInfo.s1RealSize,
                    constInfo.dSize,
                )
            else:
                iterate_mm_dsq_bn2s2(
                    constInfo,
                    fixInfo,
                    ds_t_l1.current(),
                    q_fix,
                    left,
                    right,
                    acc,
                    acc,
                    0,
                    tensor_dk_ws,
                    tensor_q,
                    left_read,
                )
            # 驻留三件套的第三件：列末把 L0C 上累加完的 dK/dV 写回 ws 段，
            # post 三段（回退时 doKvPost=标记判定）统一 ws->out cast。
            if d_align <= 192 and not (d_align == 192 and dv_align == 128):
                if fixInfo.flushDkv == 1:
                    # Linear GS numbers Q fastest. Both ends must belong to
                    # this core before replacing atomic adds by a single store.
                    owned = sched.whole_kv_columns
                    if early_p and d_align == 128:
                        owned = owned or (
                            linear_mha
                            and fixInfo.gIdx - fixInfo.s1oIdx >= blockStart
                            and fixInfo.gIdx < blockEnd
                            and fixInfo.s1oIdx * CUBE_BASEM_bn2s2 + fixInfo.s1RealSize
                            == fixInfo.batchS1Len
                        )
                    if owned:
                        index = [fixInfo.idx0KV, fixInfo.keyOffset, fixInfo.idx2KV, 0]
                        pl.store(
                            tensor_dk_ws,
                            dk_acc0.current(),
                            index,
                            order=[1, 3],
                            atomic=pl.AtomicType.AtomicNone,
                            phase=pl.STPhase.Final,
                        )
                        pl.store(
                            tensor_dv_ws,
                            dv_acc0.current(),
                            index,
                            order=[1, 3],
                            atomic=pl.AtomicType.AtomicNone,
                            phase=pl.STPhase.Final,
                        )
                    else:
                        flush_dkv_bn2s2(
                            constInfo,
                            fixInfo,
                            tensor_dk_ws,
                            tensor_dv_ws,
                            dk_acc0,
                            dk_acc1,
                            dv_acc0,
                            dv_acc1,
                        )
            pl.system.set_cross_core(
                pipe=pl.PipeType.MTE1, event_id=SYNC_C4_TO_V3_FLAG_bn2s2
            )
        if gIdx < 0:
            break
        taskId = taskId + 1


def send_normal_p_bn2s2(constInfo, sched, gm, buf, vecInfo, mm2_t, needSyncDkMM):
    if needSyncDkMM == 1:
        pl.system.wait_cross_core(
            pipe=pl.PipeType.MTE3, event_id=SYNC_C5_TO_V4_FLAG_bn2s2
        )
    process_normal_vec4_bn2s2(
        constInfo,
        vecInfo,
        sched.subIdx,
        buf.p_l1.current(),
        mm2_t,
        buf.p_nzp_ub.current(),
        gm.dropState.bits,
        gm.dropState.invKeep,
    )


def _run_preload2_vector_bn2s2(constInfo, sched, gm, buf, runInfos, sink):
    normalSwizzle = make_normal_swizzle_bn2s2(sched.meta, constInfo)
    if use_d32_column_bn2s2(constInfo):
        run_normal_vector_body_bn2s2(
            constInfo, sched, gm, buf, runInfos, sink, normalSwizzle, False, True
        )
    elif use_full_width_bn2s2(constInfo):
        run_normal_vector_body_bn2s2(
            constInfo, sched, gm, buf, runInfos, sink, normalSwizzle, True
        )
    else:
        run_normal_vector_body_bn2s2(
            constInfo, sched, gm, buf, runInfos, sink, normalSwizzle, False
        )


def retire_d192_column_bn2s2(
    ci, base, offset, output, info, src, dst, sub, is_dv, rows, width, event
):
    pl.system.wait_cross_core(pipe=pl.PipeType.MTE2, event_id=event)
    plan_column_full_d_from_gm_bn2s2(
        base,
        offset,
        width,
        output,
        src,
        dst,
        info.keyOffset,
        info.idx2KV,
        info.s2RealSize,
        sub,
        width,
        ci.scaleValue,
        is_dv,
        rows,
        width,
        True,
    )


def run_normal_vector_body_bn2s2(
    constInfo,
    sched,
    gm,
    buf,
    runInfos,
    sink,
    normalSwizzle,
    full_width,
    d32_column=False,
):
    blockStart = sched.blockStart
    subIdx = sched.subIdx
    tensor_dk_out = gm.tensor_dk_out
    cast_ub = buf.cast_ub
    direct_dv = use_direct_d256_dv_bn2s2(constInfo)
    prefetch_sfmg = full_width or (has_drop == 0 and dv_align >= 128 and sink == 0)
    # D256 and causal D128 sink use inline SFMG. Finish the previous V1
    # before decoding the next task; v1_ready skips the later duplicate.
    early_sink_v1 = (
        use_normal_sink_bn2s2()
        and (d_align == 256 or (d_align == 128 and mask_mode == 3))
        and nz_out == 0
    )
    sfmg_inputs = buf.sfmg_ub
    if prefetch_sfmg:
        sfmg_inputs = make_sfmg_ub_bn2s2(256 if dv_align >= 512 else dv_align, True)
    banked_columns = full_width or use_banked_d256_key_bn2s2()
    if banked_columns:
        columnBank = pl.astype(0, pl.DT_INT64)
    resident_slots = use_d192_v128_slots_key_bn2s2()
    if resident_slots or use_d192_scratch_key_bn2s2():
        column_src = make_plan_column_f32_bn2s2(dv_align, True)
    elif d_align >= 256:
        column_src = make_wide_column_src_bn2s2(256)
    taskId = 0
    cursor = blockStart
    batchCursor = init_tnd_batch_cursor()
    if (
        (resident_slots and mask_mode != 4)
        or use_sink_linear_prefix_bn2s2(constInfo)
        or use_compact_dense_columns_bn2s2(constInfo)
    ) and normalSwizzle.active == 0:
        prime_tnd_cursor_bn2s2(constInfo, sched, batchCursor)
    while True:
        # ASC non-precomputed sink retires V1 before fetching the next LSE.
        if early_sink_v1 and taskId > 0:
            process_vec1_bn2s2(
                constInfo,
                runInfos[(taskId + 1) % 2],
                sched.subIdx,
                gm.tensor_y,
                gm.tensor_dy,
                buf.y_ub.current(),
                buf.dy_ub.current(),
                buf.sfmg_ub.current(),
                sched.v1w,
            )
        gIdx, cursor = next_normal_score_bn2s2(
            constInfo, sched, normalSwizzle, cursor, batchCursor
        )
        normal_vector_step_bn2s2(
            constInfo,
            sched,
            gm,
            buf,
            runInfos,
            batchCursor,
            taskId,
            gIdx,
            sink,
            sfmg_inputs,
            prefetch_sfmg,
            False,
            False,
            d32_column and sink == 1,
            early_sink_v1,
        )
        if taskId > 0:
            vecInfo = runInfos[(taskId + 1) % 2]
            if d32_column or (use_normal_sink_bn2s2() and d_align == 128):
                if vecInfo.flushDkv == 1:
                    retire_ub_outputs_bn2s2(
                        constInfo,
                        vecInfo,
                        subIdx,
                        gm,
                        buf.mm1_res.previous(),
                        buf.mm2_res.previous(),
                        cast_ub.current(),
                        use_sink_stride96_bn2s2(constInfo),
                    )
            elif d_align <= 128:
                if vecInfo.flushDkv == 1:
                    pl.system.wait_cross_core(
                        pipe=pl.PipeType.V, event_id=SYNC_C4_TO_V6_FLAG_bn2s2
                    )
                    process_muls_cast_dk_bn2_bn2s2(
                        tensor_dk_out,
                        buf.mm2_res.previous(),
                        cast_ub.current(),
                        constInfo,
                        vecInfo,
                        subIdx,
                    )
                    pl.system.set_cross_core(
                        pipe=pl.PipeType.V, event_id=SYNC_DETER_FIX_FLAG_bn2s2
                    )
            elif resident_slots or use_d192_scratch_key_bn2s2():
                if constInfo.wideKvSlots == 1 and vecInfo.flushDkv == 1:
                    offset = sched.cBlockIdx * 128 * d_align
                    retire_d192_column_bn2s2(
                        constInfo,
                        gm.dk_slot_base,
                        offset,
                        gm.tensor_dk_out,
                        vecInfo,
                        column_src.current(),
                        cast_ub.current(),
                        subIdx,
                        False,
                        42 if resident_slots else 32,
                        d_align,
                        SYNC_C4_TO_V6_FLAG_bn2s2,
                    )
                    if resident_slots:
                        retire_d192_column_bn2s2(
                            constInfo,
                            gm.dv_slot_base,
                            offset,
                            gm.tensor_dv_out,
                            vecInfo,
                            column_src.current(),
                            cast_ub.current(),
                            subIdx,
                            True,
                            64,
                            dv_align,
                            SYNC_C3_TO_V5_FLAG_bn2s2,
                        )
                    else:
                        pl.system.set_cross_core(
                            pipe=pl.PipeType.MTE2, event_id=SYNC_DETER_FIX_FLAG_bn2s2
                        )
            elif d_align >= 256 and constInfo.wideKvSlots == 1:
                if vecInfo.flushDkv == 1:
                    offset = sched.cBlockIdx * 128 * d_align
                    if banked_columns:
                        offset = offset + columnBank * sched.coreNum * 128 * d_align
                        pl.system.wait_cross_core(
                            pipe=pl.PipeType.MTE2,
                            event_id=WIDE_DK_READY_bn2s2[columnBank],
                        )
                    else:
                        pl.system.wait_cross_core(
                            pipe=pl.PipeType.MTE2, event_id=SYNC_C4_TO_V6_FLAG_bn2s2
                        )
                    normal_wide_slot_read_bn2s2(
                        gm.dk_slot_base,
                        offset,
                        (constInfo.dSize + 15) // 16 * 16,
                        gm.tensor_dk_out,
                        column_src.current(),
                        cast_ub.current(),
                        vecInfo.keyOffset,
                        vecInfo.idx2KV,
                        vecInfo.s2RealSize,
                        subIdx,
                        constInfo.dSize,
                        constInfo.scaleValue,
                        False,
                        normalSwizzle.active,
                        mask_mode == 3 and constInfo.wideKvDoubleBuffer == 1,
                    )
                    if banked_columns:
                        pl.system.wait_cross_core(
                            pipe=pl.PipeType.MTE2,
                            event_id=WIDE_DV_READY_bn2s2[columnBank],
                        )
                    else:
                        pl.system.wait_cross_core(
                            pipe=pl.PipeType.MTE2, event_id=SYNC_C3_TO_V5_FLAG_bn2s2
                        )
                    if not direct_dv:
                        normal_wide_slot_read_bn2s2(
                            gm.dv_slot_base,
                            offset,
                            (constInfo.dvSize + 15) // 16 * 16,
                            gm.tensor_dv_out,
                            column_src.current(),
                            cast_ub.current(),
                            vecInfo.keyOffset,
                            vecInfo.idx2KV,
                            vecInfo.s2RealSize,
                            subIdx,
                            constInfo.dvSize,
                            constInfo.scaleValue,
                            True,
                            normalSwizzle.active,
                            mask_mode == 3 and constInfo.wideKvDoubleBuffer == 1,
                        )
                    if banked_columns:
                        pl.system.set_cross_core(
                            pipe=pl.PipeType.MTE2,
                            event_id=WIDE_KV_READ_DONE_bn2s2[columnBank],
                        )
                        columnBank = (1 - columnBank) * constInfo.wideKvDoubleBuffer
                    else:
                        pl.system.set_cross_core(
                            pipe=pl.PipeType.MTE2, event_id=SYNC_DETER_FIX_FLAG_bn2s2
                        )
        if gIdx < 0:
            drain_normal_vector_bn2s2(taskId)
            break
        taskId = taskId + 1


def send_sink_partial_bn2s2(ci, gm, buf, info, mm1, mm2, lse):
    head = info.n2oIdx * ci.gSize + info.goIdx
    process_sink_partial_bn2s2(
        ci,
        info,
        gm.tensor_dsink_ws,
        pl.get_block_idx(),
        mm2,
        mm1,
        lse,
        buf.sink_part_ub.current(),
        pl.getval(gm.tensor_sinks, head),
    )


def normal_vector_step_bn2s2(
    constInfo,
    sched,
    gm,
    buf,
    runInfos,
    batchCursor,
    taskId,
    gIdx,
    sink,
    sfmg_inputs,
    prefetch_sfmg,
    early_p,
    sink_gs=False,
    sink_d32=False,
    v1_ready=False,
):
    # Both schedules fetch task N, then consume N-1. On drain only the
    # score buffers advance, so the last LSE stays in the current slot.
    buf.mm2_res.next()
    buf.mm1_res.next()
    if gIdx >= 0:
        curInfo = runInfos[taskId % 2]
        set_score_task_bn2s2(
            constInfo,
            sched,
            runInfos,
            curInfo,
            taskId,
            gIdx,
            batchCursor,
            sched.subIdx,
            2,
        )
        buf.lse_ub.next()
        # The same two-slot prefetch contract as the normal BN2S2 path.
        load_normal_lse_bn2s2(constInfo, curInfo, gm.tensor_lse, buf.lse_ub.current())
        if prefetch_sfmg and constInfo.enablePreSfmg == 1:
            load_precomputed_sfmg(
                constInfo, curInfo, gm.tensor_sfmg_ws, sfmg_inputs[taskId % 2]
            )
    if taskId > 0:
        lse_t = buf.lse_ub.previous()
        if gIdx < 0:
            # LSE does not advance on drain; the last task owns current().
            lse_t = buf.lse_ub.current()
        c2ev = (taskId + 1) % 2
        needSyncDkMM = 0
        if taskId > 1:
            needSyncDkMM = 1
        sfmg_t = buf.sfmg_ub.current()
        if prefetch_sfmg:
            sfmg_t = sfmg_inputs[c2ev]
        vecInfo = runInfos[c2ev]
        mm1_t = buf.mm1_res.previous()
        mm2_t = buf.mm2_res.previous()
        retired_task = taskId - 1
        if not v1_ready and (not prefetch_sfmg or constInfo.enablePreSfmg == 0):
            if dv_align >= 128 and sink == 0 and constInfo.enablePreSfmg == 1:
                load_precomputed_sfmg(constInfo, vecInfo, gm.tensor_sfmg_ws, sfmg_t)
            else:
                process_vec1_bn2s2(
                    constInfo,
                    vecInfo,
                    sched.subIdx,
                    gm.tensor_y,
                    gm.tensor_dy,
                    buf.y_ub.current(),
                    buf.dy_ub.current(),
                    sfmg_t,
                    sched.v1w,
                )
        pl.system.wait_cross_core(
            pipe=pl.PipeType.V, event_id=SYNC_C2_TO_V2_FLAG_bn2s2[c2ev]
        )
        process_normal_vec2_bn2s2(
            constInfo,
            vecInfo,
            sched.subIdx,
            gm.tensor_lse,
            mm2_t,
            lse_t,
            gm.tensor_mask if mask_mode != 0 else gm.tensor_lse,
            buf.mask_ub.current(),
            buf.mask_pre_ub.current(),
        )
        dropout_prepare_internal(
            gm.drop, gm.dropState, vecInfo, sched.subIdx, retired_task
        )
        if early_p:
            send_normal_p_bn2s2(constInfo, sched, gm, buf, vecInfo, mm2_t, needSyncDkMM)
            pl.system.set_cross_core(
                pipe=pl.PipeType.MTE3, event_id=SYNC_V4_TO_C5_FLAG_bn2s2
            )
        pl.system.wait_cross_core(
            pipe=pl.PipeType.V, event_id=SYNC_C1_TO_V2_FLAG_bn2s2[c2ev]
        )
        # With no dropout, ASC computes dsink directly from dP and P before
        # waiting for dS. In GS the dV consumer can then start before dQ.
        if use_normal_sink_bn2s2() or sink_d32:
            send_sink_partial_bn2s2(constInfo, gm, buf, vecInfo, mm1_t, mm2_t, lse_t)
            if sink_gs:
                send_normal_p_bn2s2(
                    constInfo, sched, gm, buf, vecInfo, mm2_t, needSyncDkMM
                )
                pl.system.set_cross_core(
                    pipe=pl.PipeType.MTE3, event_id=SYNC_V4_TO_C5_FLAG_bn2s2
                )
        if needSyncDkMM == 1:
            pl.system.wait_cross_core(
                pipe=pl.PipeType.MTE3, event_id=SYNC_C4_TO_V3_FLAG_bn2s2
            )
        process_normal_vec3_bn2s2(
            constInfo,
            vecInfo,
            sched.subIdx,
            buf.ds_l1.current(),
            mm1_t,
            mm2_t,
            sfmg_t,
            buf.nzp_ub.current(),
            gm.dropState.bits,
            gm.dropState.invKeep,
        )
        if sink == 1 and not use_normal_sink_bn2s2() and not sink_d32:
            send_sink_partial_bn2s2(constInfo, gm, buf, vecInfo, mm1_t, mm2_t, lse_t)
        if not early_p and not sink_gs:
            send_normal_p_bn2s2(constInfo, sched, gm, buf, vecInfo, mm2_t, needSyncDkMM)
        pl.system.set_cross_core(
            pipe=pl.PipeType.MTE3, event_id=SYNC_V3_TO_C3_FLAG_bn2s2
        )
        if not early_p and not sink_gs:
            pl.system.set_cross_core(
                pipe=pl.PipeType.MTE3, event_id=SYNC_V4_TO_C5_FLAG_bn2s2
            )


def drain_normal_vector_bn2s2(taskId):
    if taskId > 0:
        pl.system.wait_cross_core(
            pipe=pl.PipeType.MTE3, event_id=SYNC_C5_TO_V4_FLAG_bn2s2
        )
        pl.system.wait_cross_core(
            pipe=pl.PipeType.MTE3, event_id=SYNC_C4_TO_V3_FLAG_bn2s2
        )


def _run_preload2_vector_gs_normal_bn2s2(
    constInfo,
    sched,
    gm,
    buf,
    runInfos,
    sink,
):
    if use_gs_early_p_bn2s2() and d_align == 128:
        if (
            not sched.whole_kv_columns
            and constInfo.normalSwizzleEnabled == 0
            and sched.numBlocks == 0
        ):
            return
    batchCursor = init_tnd_batch_cursor()
    prime_dense_fallback_cursor(constInfo, sched, batchCursor)
    early_p = use_gs_early_p_bn2s2()
    sfmg_inputs = buf.sfmg_ub
    if early_p:
        sfmg_inputs = make_sfmg_ub_bn2s2(dv_align, True)
    taskId = 0
    denseCursor = sched.blockStart
    while True:
        gIdx, denseCursor = next_fallback_score_bn2s2(
            constInfo, sched, denseCursor, batchCursor, taskId
        )
        normal_vector_step_bn2s2(
            constInfo,
            sched,
            gm,
            buf,
            runInfos,
            batchCursor,
            taskId,
            gIdx,
            sink,
            sfmg_inputs,
            early_p,
            early_p,
            use_normal_sink_bn2s2() and mask_mode == 0,
        )
        if gIdx < 0:
            drain_normal_vector_bn2s2(taskId)
            break
        taskId = taskId + 1
