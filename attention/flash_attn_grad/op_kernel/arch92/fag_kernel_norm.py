# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""arch92 non-deterministic Process: striped MM12(current), then MM345(previous).

The result cursor counts stripes across task boundaries, never task IDs.
Empty workers execute the same final drain before the global post barrier.
"""

import inspect
import pypto_pro.language as pl
import fag_block_cube
import fag_block_vec
import fag_common
import fag_dropout
import fag_schedule


def _bind_helpers():
    for mod in (fag_block_cube, fag_block_vec, fag_common, fag_dropout, fag_schedule):
        for name, val in vars(mod).items():
            if name.startswith("_") or inspect.ismodule(val):
                continue
            globals()[name] = val


_bind_helpers()


def run_cube_arch92(constInfo, sched, gm, buf, runInfos, bn2_all_direct):
    pl.system.set_cross_core(pipe=pl.PipeType.MTE1, event_id=DS_RELEASE)
    pl.system.set_cross_core(pipe=pl.PipeType.MTE1, event_id=POUT_RELEASE)
    # 3 槽 runInfos:task T 的信息固定在槽 (T+1) % 3。迭代 t 时 cur=task t、
    # prev=task t-1、并把 task t+1 的 set_run_info 提到 MM12(t) 之前(3 槽前瞻),
    # 让它对 cu/seqused 的 GM 读延迟藏在本 task 的 MM12 之下(对齐 C++ 的
    # pre/cur/next 三槽,消除 cube 侧流水降档)。
    taskId = 0
    issued = 0
    cursor = sched.blockStart
    last_index = -1
    batchCursor = init_tnd_batch_cursor()
    swzN = init_nontnd_swizzle_cursor()
    swzT = init_tnd_swizzle_cursor()
    swzOld = init_tnd_swz_cursor(sched.cBlockIdx)
    useSwizzle = swizzle_enabled(constInfo, sched)
    # Legacy TND column swizzle is selected for L2-exceeding workloads, but
    # small sink cases are faster on the linear schedule (matches master).
    oldTndSwz = 0
    if layout == 1:
        oldTndSwz = pl.min(pl.max(sched.swzTotal, 0), 1)
        sinkOk = (
            1
            - sched.sink
            + sched.sink * pl.min(pl.max(sched.swzWorking - 1073741824, 0), 1)
        )
        oldTndSwz = oldTndSwz * sinkOk
    # 等长 TND（layout==1, bn2_need_zero==0）的 GM 布局与 BSND 四维视图重合，
    # BN2 single 可复用非 TND 的直写/流水路径（与 kernel 侧同口径）。
    bn2_layout_ok = layout == 0 or (layout == 1 and bn2_need_zero == 0)
    bn2_direct_d_max = 768 if is_bn2_multiblk == 0 else 256
    # BN2 dense per-core ws slot reuse (AscendC ProcessBn2MultiBlk flags).
    bn2_pc = (
        template == 1
        and layout == 0
        and deter == 0
        and bn2_need_zero == 0
        and mask_mode == 0
    )
    dv_direct = (
        template == 1
        and bn2_layout_ok
        and d_align <= bn2_direct_d_max
        and (mask_mode == 0 or (is_bn2_multiblk == 1 and bn2_need_zero == 0))
    )
    wsSelDq = 0
    wsSelDk = 0
    wsSelDv = 0
    wsIdx0Dq = 0
    wsIdx0Dk = 0
    wsIdx0Dv = 0
    if bn2_pc and not bn2_all_direct:
        wsSelDq = 1
        wsSelDk = 1
        wsIdx0Dq = sched.cBlockIdx
        wsIdx0Dk = sched.cBlockIdx
        if not dv_direct:
            wsSelDv = 1
            wsIdx0Dv = sched.cBlockIdx
    hasDqReader = 0
    hasDkDvReader = 0
    # K 常驻门控（对齐 AscendC IS_TSCM_REUSE_K）：同列(task 的 (b,n2,s2o) 相同)
    # 才免装 K/V；d_align>192 无 L1 单槽 K 复用。GQA 下同一份 KV 被 G 个 g 头
    # 共享，除同一 g 内跨 s1o 外，还要计入跨 g 的复用：
    #   * TND 列链新序 (b,n2,s2o,g,s1o)：每列 G*S1O-1 次复用；
    #   * 非 TND 旧序 (b,n2,g,s2o,s1o)：S2O>1 时跨 g 不同列，仅 S2O==1 时
    #     末尾 g 与下一 g 首尾仍是同列，额外 G-1 次复用。
    # 仍保留省载数>=32 的门槛：极小 case 常驻机制省下的搬运不足以抵消控制开销。
    if layout == 1 and constInfo.tndVariable == 1 and mask_mode in (0, 3, 4):
        kvSavings = (
            constInfo.bSize
            * constInfo.n2Size
            * constInfo.s2Outer
            * (constInfo.gSize * constInfo.s1Outer - 1)
        )
    else:
        kvSavings = (
            constInfo.bSize
            * constInfo.n2Size
            * constInfo.gSize
            * constInfo.s2Outer
            * (constInfo.s1Outer - 1)
        )
        if constInfo.s2Outer == 1:
            kvSavings = kvSavings + constInfo.bSize * constInfo.n2Size * (
                constInfo.gSize - 1
            )
    kvRes = d_align <= 192 and kvSavings >= 32
    if oldTndSwz == 1:
        index = tnd_swz_next(
            constInfo,
            sched.meta,
            sched.fagOff,
            sched.coreNum,
            sched.swzTotal,
            swzOld,
            sched.cuQ,
            sched.cuKv,
            sched.usedQ,
            sched.usedKv,
        )
    elif useSwizzle == 1:
        index = swizzle_lookup(constInfo, sched, swzN, swzT, taskId)
    else:
        index = skip_invalid(
            constInfo,
            cursor,
            sched.blockEnd,
            sched.cuQ,
            sched.cuKv,
            sched.usedQ,
            sched.usedKv,
            batchCursor,
        )
    while True:
        hasCurrent = 0
        kPrev = hasCurrent
        # 末迭代(index<0)不读 following;无条件初始化以保跨块引用可解析。
        following = -1
        # cur 无条件取槽(parser 不做跨块条件推导;末迭代 index<0 时该槽值不被读)。
        cur = runInfos[(taskId + 1) % 3]
        if index >= 0:
            hasCurrent = 1
            if taskId == 0:
                set_run_info(
                    constInfo,
                    runInfos[1],
                    0,
                    index,
                    0,
                    0,
                    sched.cuQ,
                    sched.cuKv,
                    sched.usedQ,
                    sched.usedKv,
                    batchCursor,
                )
            if layout == 1 and constInfo.tndVariable == 1:
                apply_l0c_s2_tnd(runInfos, cur, taskId, kvRes)
            elif last_index >= 0:
                # TND 等长档新序: (b,n2,s2o) 列链跨 g 连续，列号按 gS1o 分桶
                # (mask 0/3/4，镜像 BuildTnd 路径选择)；BSND/旁路 mask1/2
                # 保持旧 (b,n2,g,s2o) 列判定。
                if layout == 1 and mask_mode in (0, 3, 4):
                    gS1o = constInfo.gSize * constInfo.s1Outer
                    sameCol = last_index // gS1o == index // gS1o
                else:
                    sameCol = kv_block_same(constInfo, last_index, index)
                if sameCol:
                    cur.dkvAcc = 1
                    # 同列时 dK/dV 必须跨 s1o 累加; K 常驻仅额外门控 loadKV。
                    if kvRes:
                        cur.loadKV = 0
            last_index = index
            # K 常驻:MM3 读 K 的环槽由「当前 task 是否转环」决定(仅 <=192 档生效)。
            if d_align <= 192:
                kPrev = cur.loadKV
            else:
                kPrev = hasCurrent
            # run-ahead:task 0 无前置预取,stripe0 前 just-in-time 装 Q/dO 进 slot0。
            if d_align <= 128 and taskId == 0:
                prefetch_qdo(constInfo, cur, gm, buf, 0)
            if oldTndSwz == 1:
                following = tnd_swz_next(
                    constInfo,
                    sched.meta,
                    sched.fagOff,
                    sched.coreNum,
                    sched.swzTotal,
                    swzOld,
                    sched.cuQ,
                    sched.cuKv,
                    sched.usedQ,
                    sched.usedKv,
                )
            elif useSwizzle == 1:
                following = swizzle_lookup(constInfo, sched, swzN, swzT, taskId + 1)
            else:
                following = skip_invalid(
                    constInfo,
                    index + 1,
                    sched.blockEnd,
                    sched.cuQ,
                    sched.cuKv,
                    sched.usedQ,
                    sched.usedKv,
                    batchCursor,
                )
            if following >= 0:
                set_run_info(
                    constInfo,
                    runInfos[(taskId + 2) % 3],
                    taskId + 1,
                    following,
                    0,
                    taskId + 1,
                    sched.cuQ,
                    sched.cuKv,
                    sched.usedQ,
                    sched.usedKv,
                    batchCursor,
                )
            for stripe in pl.range(
                0, (cur.s1RealSize + VECTOR_BASEM - 1) // VECTOR_BASEM
            ):
                slot = issued % UB_BUF_NUM
                if issued >= UB_BUF_NUM:
                    pl.system.wait_cross_core(
                        pipe=pl.PipeType.FIX, event_id=QKDXV_RES_RELEASE[slot]
                    )
                mm1 = buf.mm1_res.next()
                mm2 = buf.mm2_res.next()
                iterate_mm12(constInfo, cur, gm, buf, stripe, mm1, mm2, taskId % 2, 1)
                pl.system.set_cross_core(
                    pipe=pl.PipeType.FIX, event_id=QKDXV_RES_READY[slot]
                )
                issued = issued + 1
        if taskId > 0:
            prev = runInfos[taskId % 3]
            if not (layout == 1 and constInfo.tndVariable == 1):
                prev.flushDkv = 1
                if index >= 0:
                    # 同 KV 块(bo,n2o,s2o)续积不 flush;不含 g 维,口径同上。
                    if layout == 1 and mask_mode in (0, 3, 4):
                        gS1oP = constInfo.gSize * constInfo.s1Outer
                        sameColP = index // gS1oP == prev.gIdx // gS1oP
                    else:
                        sameColP = kv_block_same(constInfo, index, prev.gIdx)
                    if sameColP:
                        prev.flushDkv = 0
            # K 槽内容与 MM12(t) stripe 0 的装载一致;块相同则 MM3(prev) 免重装。
            # 末迭代(index<0)无 cur,且上一个迭代里 MM3(prev-1) 若 kReuse==0 会把
            # K(prev-1) 装进单槽,所以槽里不一定是 prev 的 K:必须重装。
            if index >= 0:
                prev.kReuse = (
                    (cur.idx0KV == prev.idx0KV)
                    * (cur.keyOffset == prev.keyOffset)
                    * (cur.idx2KV == prev.idx2KV)
                    * (cur.s2RealSizeP8 == prev.s2RealSizeP8)
                )
            else:
                prev.kReuse = 0
            # MM4/MM5(prev) 的 Q/dO 整段重装提前发射（d>128 单槽档）：Q 在
            # MM3 之前（重叠 MM3 的 MAC 窗口），dO 在 MM3 与 MM4 之间（排在
            # ds 的 UB->L1 拷贝之后，不推迟 MM3；重叠 MM4）。发射点前移，
            # 槽内容时序不变，数值恒等；详见 fag_block_cube.prefetch_prev_*。
            prefetch_prev_q(constInfo, prev, gm, buf, hasCurrent, 1)
            pl.system.wait_cross_core(pipe=pl.PipeType.MTE1, event_id=DS_READY)
            if bn2_pc and not bn2_all_direct and hasDqReader == 1 and prev.s2oIdx == 0:
                pl.system.wait_cross_core(pipe=pl.PipeType.FIX, event_id=WS_DQ_FREE)
            if bn2_all_direct:
                iterate_mm_dsk(
                    constInfo, prev, gm, buf, kPrev, gm.tensor_dq_out, wsSelDq, wsIdx0Dq
                )
            else:
                iterate_mm_dsk(
                    constInfo, prev, gm, buf, kPrev, gm.tensor_dq_ws, wsSelDq, wsIdx0Dq
                )
            if bn2_pc and not bn2_all_direct and prev.s2oIdx == constInfo.s2Outer - 1:
                hasDqReader = 1
                pl.system.set_cross_core(pipe=pl.PipeType.FIX, event_id=WS_DQ_READY)
            if (
                bn2_pc
                and not bn2_all_direct
                and hasDkDvReader == 1
                and prev.s1oIdx == 0
            ):
                pl.system.wait_cross_core(pipe=pl.PipeType.FIX, event_id=WS_DKV_FREE)
            if bn2_all_direct:
                prefetch_prev_do(constInfo, prev, gm, buf, hasCurrent)
                iterate_mm_dsq(
                    constInfo,
                    prev,
                    gm,
                    buf,
                    hasCurrent,
                    gm.tensor_dk_out,
                    (taskId + 1) % 2,
                    1,
                    wsSelDk,
                    wsIdx0Dk,
                )
            else:
                prefetch_prev_do(constInfo, prev, gm, buf, hasCurrent)
                iterate_mm_dsq(
                    constInfo,
                    prev,
                    gm,
                    buf,
                    hasCurrent,
                    gm.tensor_dk_ws,
                    (taskId + 1) % 2,
                    1,
                    wsSelDk,
                    wsIdx0Dk,
                )
            if bn2_pc and not bn2_all_direct and prev.flushDkv == 1:
                hasDkDvReader = 1
                pl.system.set_cross_core(pipe=pl.PipeType.FIX, event_id=WS_DK_READY)
            pl.system.set_cross_core(pipe=pl.PipeType.MTE1, event_id=DS_RELEASE)
            pl.system.wait_cross_core(pipe=pl.PipeType.MTE1, event_id=POUT_READY)
            if bn2_all_direct:
                iterate_mm_pdy(
                    constInfo,
                    prev,
                    gm,
                    buf,
                    hasCurrent,
                    gm.tensor_dv_out,
                    (taskId + 1) % 2,
                    1,
                    1,
                    wsSelDv,
                    wsIdx0Dv,
                )
            else:
                if dv_direct:
                    iterate_mm_pdy(
                        constInfo,
                        prev,
                        gm,
                        buf,
                        hasCurrent,
                        gm.tensor_dv_out,
                        (taskId + 1) % 2,
                        1,
                        1,
                        wsSelDv,
                        wsIdx0Dv,
                    )
                else:
                    iterate_mm_pdy(
                        constInfo,
                        prev,
                        gm,
                        buf,
                        hasCurrent,
                        gm.tensor_dv_ws,
                        (taskId + 1) % 2,
                        1,
                        0,
                        wsSelDv,
                        wsIdx0Dv,
                    )
            if bn2_pc and not bn2_all_direct and not dv_direct and prev.flushDkv == 1:
                pl.system.set_cross_core(pipe=pl.PipeType.FIX, event_id=WS_DV_READY)
            pl.system.set_cross_core(pipe=pl.PipeType.MTE1, event_id=POUT_RELEASE)
        # run-ahead:把下一 task 的 Q/dO 预取进 slot(taskId+1)%2,与其 MM12 重叠,
        # 免 cube 在每个 task 边界空等 MTE1 GM->L1 装填。放在 MM345(prev) 之后:
        # 该槽此刻正被 MM5(prev) 读取,MTE1 顺序保证本预取的写在其后。
        if d_align <= 128:
            if index >= 0:
                if following >= 0:
                    prefetch_qdo(
                        constInfo,
                        runInfos[(taskId + 2) % 3],
                        gm,
                        buf,
                        (taskId + 1) % 2,
                    )
        if index < 0:
            break
        cursor = index + 1
        index = following
        taskId = taskId + 1
    # Exactly the final min(issued,3) releases remain outstanding.
    for i in pl.range(pl.max(issued - UB_BUF_NUM, 0), issued):
        pl.system.wait_cross_core(
            pipe=pl.PipeType.FIX, event_id=QKDXV_RES_RELEASE[i % UB_BUF_NUM]
        )
    pl.system.set_cross_core(pipe=pl.PipeType.FIX, event_id=ALL_DONE)


def prefetch_next_stripe(constInfo, info, stripe, gm, buf):
    set_stripe_half(constInfo, info, stripe)
    prefetch_vec2(
        constInfo,
        info,
        stripe,
        gm,
        buf.prefetch_lse.next(),
        buf.prefetch_sfmg.next(),
        buf.mask_ub.next(),
        buf.mask_pre_ub.next(),
    )


def run_vector_arch92(
    constInfo,
    sched,
    gm,
    buf,
    runInfos,
    sink,
    bn2_all_direct,
    dq_out_gm,
    dq_ws_gm,
    dq_c0_gm,
):
    bn2_layout_ok = layout == 0 or (layout == 1 and bn2_need_zero == 0)
    bn2_direct_d_max = 768 if is_bn2_multiblk == 0 else 256
    postPipelined = (
        template == 1
        and layout == 0
        and deter == 0
        and bn2_need_zero == 0
        and mask_mode == 0
    )
    dv_direct = (
        template == 1
        and bn2_layout_ok
        and d_align <= bn2_direct_d_max
        and (mask_mode == 0 or (is_bn2_multiblk == 1 and bn2_need_zero == 0))
    )
    bn2_pc = postPipelined
    taskId = 0
    issued = 0
    preRunId = 2
    runId = 0
    nextRunId = 1
    batchCursor = init_tnd_batch_cursor()
    swzN = init_nontnd_swizzle_cursor()
    swzT = init_tnd_swizzle_cursor()
    swzOld = init_tnd_swz_cursor(sched.cBlockIdx)
    useSwizzle = swizzle_enabled(constInfo, sched)
    oldTndSwz = 0
    if layout == 1:
        oldTndSwz = pl.min(pl.max(sched.swzTotal, 0), 1)
        sinkOk = (
            1
            - sched.sink
            + sched.sink * pl.min(pl.max(sched.swzWorking - 1073741824, 0), 1)
        )
        oldTndSwz = oldTndSwz * sinkOk
    # D192/Dv128 dQ 两跳槽（单槽，.current() 不转游标）：语句位预取 tile，
    # 运行期分支内的调用实参不允许属性方法链（vector 侧解析器限制）。
    dq_stage_ub = buf.dq_stage.next()
    dropBits = buf.drop_bits.next()
    dropIdx = buf.drop_idx.next()
    dropHigh = buf.drop_high.next()
    dropCursor = init_drop_cursor()
    dropSeed = pl.const(0, pl.DT_UINT64)
    dropOffset = pl.const(0, pl.DT_UINT64)
    dropInvKeep = 1.0
    dropThresh = pl.astype(0, pl.DT_UINT8)
    if has_drop == 1:
        if constInfo.seedOpt == 1:
            dropSeed = pl.getval(gm.tensor_seed, 0)
        if constInfo.offsetOpt == 1:
            dropOffset = pl.getval(gm.tensor_offset, 0)
        dropInvKeep = 1.0 / constInfo.keepProb
        dropThresh = pl.astype(constInfo.keepProbU8, pl.DT_UINT8)
    dropState = pl.make_tuple(
        bits=dropBits,
        idx=dropIdx,
        high=dropHigh,
        cursor=dropCursor,
        seed=dropSeed,
        offset=dropOffset,
        invKeep=dropInvKeep,
        thresh=dropThresh,
    )
    # D192/Dv128 dQ 两跳槽（norm 档）：预置首个 RELEASE，与 cube 侧第一次
    # fix 前的 wait 配对（事件 auto-clear，此后 1:1 FIFO，见 drain_dq_stage）。
    if d_align == 192 and dv_align == 128 and deter == 0:
        pl.system.set_cross_core(
            pipe=pl.PipeType.MTE3, event_id=fag_common.DQ_STAGE_RELEASE
        )
    if oldTndSwz == 1:
        index = tnd_swz_next(
            constInfo,
            sched.meta,
            sched.fagOff,
            sched.coreNum,
            sched.swzTotal,
            swzOld,
            sched.cuQ,
            sched.cuKv,
            sched.usedQ,
            sched.usedKv,
        )
    elif useSwizzle == 1:
        index = swizzle_lookup(constInfo, sched, swzN, swzT, taskId)
    else:
        index = skip_invalid(
            constInfo,
            sched.blockStart,
            sched.blockEnd,
            sched.cuQ,
            sched.cuKv,
            sched.usedQ,
            sched.usedKv,
            batchCursor,
        )
    if index >= 0:
        set_run_info_vec(
            constInfo,
            runInfos[runId],
            0,
            index,
            0,
            0,
            sched.cuQ,
            sched.cuKv,
            sched.usedQ,
            sched.usedKv,
            batchCursor,
        )
        prefetch_next_stripe(constInfo, runInfos[runId], 0, gm, buf)
    while index >= 0:
        cur = runInfos[runId]
        # set_run_info(constInfo, cur, taskId, index, 0, taskId)
        if oldTndSwz == 1:
            following = tnd_swz_next(
                constInfo,
                sched.meta,
                sched.fagOff,
                sched.coreNum,
                sched.swzTotal,
                swzOld,
                sched.cuQ,
                sched.cuKv,
                sched.usedQ,
                sched.usedKv,
            )
        elif useSwizzle == 1:
            following = swizzle_lookup(constInfo, sched, swzN, swzT, taskId + 1)
        else:
            following = skip_invalid(
                constInfo,
                index + 1,
                sched.blockEnd,
                sched.cuQ,
                sched.cuKv,
                sched.usedQ,
                sched.usedKv,
                batchCursor,
            )
        stripes = (cur.s1RealSize + VECTOR_BASEM - 1) // VECTOR_BASEM
        for stripe in pl.range(0, stripes):
            # set_stripe_info(constInfo, cur, stripe)
            curHalfS1 = cur.halfS1RealSize
            curHalfS2 = cur.s2RealSize
            mm1 = buf.mm1_res.next()
            mm2 = buf.mm2_res.next()
            ds = buf.ds_out.next()
            p = buf.p_out.next()
            ds_copy = buf.ds_copy.next()
            p_copy = buf.p_copy.next()
            lse = buf.lse_ub.next()
            sfmg = buf.sfmg_ub.next()
            mask = buf.compute_mask.next()
            # Prefetch the next stripe/task; all four views use the next slot.
            # preview = runInfos[nextRunId]
            if stripe + 1 < stripes:
                # set_run_info(constInfo, preview, taskId, index, 0, taskId)
                prefetch_next_stripe(constInfo, cur, stripe + 1, gm, buf)
            elif following >= 0:
                preview = runInfos[nextRunId]
                set_run_info_vec(
                    constInfo,
                    preview,
                    taskId + 1,
                    following,
                    0,
                    taskId + 1,
                    sched.cuQ,
                    sched.cuKv,
                    sched.usedQ,
                    sched.usedKv,
                    batchCursor,
                )
                prefetch_next_stripe(constInfo, preview, 0, gm, buf)
            slot = issued % UB_BUF_NUM
            pl.system.wait_cross_core(
                pipe=pl.PipeType.V, event_id=QKDXV_RES_READY[slot]
            )
            if has_drop == 1:
                drop_prepare_tile(
                    constInfo, sched, cur, dropState, stripe, curHalfS1, layout
                )
                drop_in_place_vf(mm1, dropState.bits, curHalfS1, dropState.invKeep)
            if bn2_all_direct:
                process_vec2_scaled(
                    constInfo,
                    curHalfS1,
                    curHalfS2,
                    mm2,
                    lse,
                    mask,
                    mm1,
                    sfmg,
                )
            else:
                process_vec2_fast(
                    constInfo,
                    curHalfS1,
                    curHalfS2,
                    mm2,
                    lse,
                    mask,
                    mm1,
                    sfmg,
                )

            # MM1 now contains FP32 dS; use the same cast/NZ conversion as P.
            cast_p_vf(ds, mm1, curHalfS1)
            if stripe == 0:
                pl.system.wait_cross_core(pipe=pl.PipeType.MTE3, event_id=DS_RELEASE)
            copy_ub2l1(
                buf.ds_l1.current(),
                ds_copy,
                stripe * VECTOR_BASEM,
                curHalfS1,
                curHalfS2,
            )
            if stripe + 1 == stripes:
                pl.system.set_cross_core(pipe=pl.PipeType.MTE3, event_id=DS_READY)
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
                if d_align == 192 and dv_align == 128 and deter == 0 and taskId > 0:
                    if stripe == 0:
                        drain_dq_stage_row(
                            constInfo, runInfos[preRunId], dq_stage_ub, dq_c0_gm, 0
                        )
                        if runInfos[preRunId].s1RealSize > 128:
                            drain_dq_stage_row(
                                constInfo, runInfos[preRunId], dq_stage_ub, dq_c0_gm, 1
                            )
            else:
                if stripe + 1 == stripes:
                    # A2 original placement for non-split keys
                    if d_align == 192 and dv_align == 128 and deter == 0:
                        if taskId > 0:
                            if bn2_all_direct:
                                drain_dq_stage(
                                    constInfo,
                                    runInfos[preRunId],
                                    dq_stage_ub,
                                    dq_out_gm,
                                )
                            else:
                                drain_dq_stage(
                                    constInfo,
                                    runInfos[preRunId],
                                    dq_stage_ub,
                                    dq_ws_gm,
                                )
            if has_drop == 1:
                drop_p_cast_vf(p, mm2, dropState.bits, curHalfS1, dropState.invKeep)
            else:
                cast_p_vf(p, mm2, curHalfS1)
            if sink == 0:
                pl.system.set_cross_core(
                    pipe=pl.PipeType.V, event_id=QKDXV_RES_RELEASE[slot]
                )
            if stripe == 0:
                pl.system.wait_cross_core(pipe=pl.PipeType.MTE3, event_id=POUT_RELEASE)
            copy_ub2l1(
                buf.p_l1.current(),
                p_copy,
                stripe * VECTOR_BASEM,
                curHalfS1,
                curHalfS2,
            )
            # P has been inserted into L1, so its UB slot can be reused as the
            # fp32 dsink partial tile. P/dP are still live in mm2/mm1; the slot
            # release below must stay after this read.
            if sink == 1:
                headQ = cur.n2oIdx * constInfo.gSize + cur.goIdx
                sink_val = pl.getval(gm.tensor_sinks, headQ)
                process_sink_partial(
                    constInfo,
                    cur,
                    mm2,
                    mm1,
                    sfmg,
                    lse,
                    buf.sink_part_ub.next(),
                    sink_val,
                    buf.sink_acc_ub.current(),
                    curHalfS1,
                    curHalfS2,
                )
            if stripe + 1 == stripes:
                pl.system.set_cross_core(pipe=pl.PipeType.MTE3, event_id=POUT_READY)
            if sink == 1:
                pl.system.set_cross_core(
                    pipe=pl.PipeType.V, event_id=QKDXV_RES_RELEASE[slot]
                )
            issued = issued + 1
        # BN2 流水 post：在 task 边界就地收割上一 task 的 ws 段（对齐 ASC
        # ProcessMulsAndCast 时机），post 与后续 task 的 vec2 重叠。
        if postPipelined and not bn2_all_direct and taskId > 0:
            prevP = runInfos[preRunId]
            wsSelArg = 0
            wsIdx0Arg = 0
            wsIdx2Arg = 0
            if bn2_pc:
                wsSelArg = 1
                wsIdx0Arg = sched.cBlockIdx
            if prevP.s2oIdx == constInfo.s2Outer - 1:
                if bn2_pc:
                    pl.system.wait_cross_core(
                        pipe=pl.PipeType.MTE2, event_id=WS_DQ_READY
                    )
                process_post_task(
                    gm.tensor_dq_ws,
                    gm.tensor_dq_out,
                    buf.pipe_f32,
                    buf.pipe_f16,
                    constInfo.scaleValue,
                    prevP.s1RealSize,
                    constInfo.dSize,
                    prevP.idx0Q,
                    prevP.queryOffset,
                    prevP.idx2Q,
                    wsSelArg,
                    wsIdx0Arg,
                    wsIdx2Arg,
                )
                if bn2_pc:
                    pl.system.set_cross_core(pipe=pl.PipeType.MTE2, event_id=WS_DQ_FREE)
            sameCol = (
                (prevP.boIdx == cur.boIdx)
                * (prevP.n2oIdx == cur.n2oIdx)
                * (prevP.s2oIdx == cur.s2oIdx)
            )
            if sameCol == 0:
                if bn2_pc:
                    pl.system.wait_cross_core(
                        pipe=pl.PipeType.MTE2, event_id=WS_DK_READY
                    )
                process_post_task(
                    gm.tensor_dk_ws,
                    gm.tensor_dk_out,
                    buf.pipe_f32,
                    buf.pipe_f16,
                    constInfo.scaleValue,
                    prevP.s2RealSize,
                    constInfo.dSize,
                    prevP.idx0KV,
                    prevP.keyOffset,
                    prevP.idx2KV,
                    wsSelArg,
                    wsIdx0Arg,
                    wsIdx2Arg,
                )
                if not dv_direct:
                    if bn2_pc:
                        pl.system.wait_cross_core(
                            pipe=pl.PipeType.MTE2, event_id=WS_DV_READY
                        )
                    process_post_task(
                        gm.tensor_dv_ws,
                        gm.tensor_dv_out,
                        buf.pipe_f32,
                        buf.pipe_f16,
                        1.0,
                        prevP.s2RealSize,
                        constInfo.dvSize,
                        prevP.idx0KV,
                        prevP.keyOffset,
                        prevP.idx2KV,
                        wsSelArg,
                        wsIdx0Arg,
                        wsIdx2Arg,
                    )
                if bn2_pc:
                    pl.system.set_cross_core(
                        pipe=pl.PipeType.MTE2, event_id=WS_DKV_FREE
                    )
        taskId = taskId + 1
        preRunId = runId
        runId = nextRunId
        nextRunId = nextRunId + 1 if nextRunId + 1 < 3 else 0
        index = following
    # D192/Dv128 dQ 两跳槽收尾：排空末 task（cube 的末迭代 index<0 时做
    # MM3(last)）。此后 cube 只等 DS/POUT 收尾，不会与排空互相等待。
    if d_align == 192 and dv_align == 128 and deter == 0:
        if bn2_all_direct:
            drain_dq_stage(constInfo, runInfos[preRunId], dq_stage_ub, dq_out_gm)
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
            drain_dq_stage(constInfo, runInfos[preRunId], dq_stage_ub, dq_c0_gm)
        else:
            drain_dq_stage(constInfo, runInfos[preRunId], dq_stage_ub, dq_ws_gm)
    if sink == 1:
        process_sink_flush(
            constInfo,
            gm.tensor_dsink_ws,
            sched.cBlockIdx,
            buf.sink_acc_ub.current(),
            buf.sink_part_ub.next(),
        )
    pl.system.wait_cross_core(pipe=pl.PipeType.MTE3, event_id=DS_RELEASE)
    pl.system.wait_cross_core(pipe=pl.PipeType.MTE3, event_id=POUT_RELEASE)
    pl.system.wait_cross_core(pipe=pl.PipeType.V, event_id=ALL_DONE)
    # 末 task 的 drain post（循环内只收割到倒数第二个 task）。
    if postPipelined and not bn2_all_direct and taskId > 0:
        prevP = runInfos[preRunId]
        wsSelArg = 0
        wsIdx0Arg = 0
        wsIdx2Arg = 0
        if bn2_pc:
            wsSelArg = 1
            wsIdx0Arg = sched.cBlockIdx
        if prevP.s2oIdx == constInfo.s2Outer - 1:
            if bn2_pc:
                pl.system.wait_cross_core(pipe=pl.PipeType.MTE2, event_id=WS_DQ_READY)
            process_post_task(
                gm.tensor_dq_ws,
                gm.tensor_dq_out,
                buf.pipe_f32,
                buf.pipe_f16,
                constInfo.scaleValue,
                prevP.s1RealSize,
                constInfo.dSize,
                prevP.idx0Q,
                prevP.queryOffset,
                prevP.idx2Q,
                wsSelArg,
                wsIdx0Arg,
                wsIdx2Arg,
            )
        if sched.blockEnd >= constInfo.totalBlockNum:
            colEnd = 1
        else:
            nxt = sched.blockEnd
            nxtBo = nxt // constInfo.n2GS1oS2o
            nxtN2 = (nxt % constInfo.n2GS1oS2o) // constInfo.gS1oS2o
            nxtS2o = (nxt % constInfo.s1oS2o) // constInfo.s1Outer
            colEnd = (
                (nxtBo != prevP.boIdx)
                + (nxtN2 != prevP.n2oIdx)
                + (nxtS2o != prevP.s2oIdx)
            )
            colEnd = pl.min(colEnd, 1)
        if colEnd == 1:
            if bn2_pc:
                pl.system.wait_cross_core(pipe=pl.PipeType.MTE2, event_id=WS_DK_READY)
            process_post_task(
                gm.tensor_dk_ws,
                gm.tensor_dk_out,
                buf.pipe_f32,
                buf.pipe_f16,
                constInfo.scaleValue,
                prevP.s2RealSize,
                constInfo.dSize,
                prevP.idx0KV,
                prevP.keyOffset,
                prevP.idx2KV,
                wsSelArg,
                wsIdx0Arg,
                wsIdx2Arg,
            )
            if not dv_direct:
                if bn2_pc:
                    pl.system.wait_cross_core(
                        pipe=pl.PipeType.MTE2, event_id=WS_DV_READY
                    )
                process_post_task(
                    gm.tensor_dv_ws,
                    gm.tensor_dv_out,
                    buf.pipe_f32,
                    buf.pipe_f16,
                    1.0,
                    prevP.s2RealSize,
                    constInfo.dvSize,
                    prevP.idx0KV,
                    prevP.keyOffset,
                    prevP.idx2KV,
                    wsSelArg,
                    wsIdx0Arg,
                    wsIdx2Arg,
                )
