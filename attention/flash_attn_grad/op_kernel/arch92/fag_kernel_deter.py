# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""arch92 deterministic Process: closed-form rounds, striped MM12(current), then MM345(previous).

与 ``fag_kernel_norm`` 的唯一差别是「取块」和「写回定序」：

* 取块不再读 metadata 的 [blockStart, blockEnd)，改由 ``fag_deter`` 的核上闭式
  按 (cBlockIdx, roundId) 直接算出 fusedIdx；空槽轮不出块但保留轮号。
* dq/dk 与 dv 的 atomic 写回分别被一把 INTER_BLOCK token 串起来：同一物理轮内
  各核的有效块在 dq / dk / dv 上互不相交（fag_deter 的构造保证），跨轮再靠
  token 排队，于是 fp32 累加次序与核的执行顺序无关。

token 必须逐轮对齐：所有核都跑 [firstRound, endRound] 这一段物理轮，空槽轮也要
各持一次 token（``hasPrev == 0`` 分支），否则轮号一错位定序就失效。收尾多跑
一轮，把最后一轮取到的那块 task 的 MM345 也算完。
"""

import inspect

import pypto_pro.language as pl

import fag_block_cube
import fag_block_vec
import fag_common
import fag_deter
import fag_schedule

# 这两个 flag 是按 slot 下标取的，必须在运行期真的是一份具名数组：codegen 只把
# 入口闭包里可见的 list 提升成全局数组，故这里显式引入（其余 list 不灌进来，
# 免得和必须具名的 ping-pong flag 抢提升）。
_PINGPONG_LISTS = frozenset({"QKDXV_RES_READY", "QKDXV_RES_RELEASE"})


def _bind_helpers():
    g = globals()
    for mod in (fag_block_cube, fag_block_vec, fag_common, fag_deter, fag_schedule):
        for name, val in vars(mod).items():
            if name.startswith("_") or inspect.ismodule(val):
                continue
            if isinstance(val, list) and name not in _PINGPONG_LISTS:
                continue
            g[name] = val


_bind_helpers()


def find_next_valid_deter(
    constInfo,
    cBlockIdx,
    coreNum,
    startRound,
    endRound,
    cuQ=None,
    cuKv=None,
    usedQ=None,
    usedKv=None,
):
    """从 startRound 起找下一个有效任务，返回 (fusedIdx, round)；无任务返回 (-1, endRound)。

    调用方缓存结果，只在该有效任务被消费后继续前瞻，所以每个物理轮只解码一次。
    游标不参与 token：空轮仍由主循环逐轮透传同步。变长 TND 需要 cu/seqused 做
    逐 batch 有效性裁剪，非 TND 传 None 即可。
    """
    searchRound = pl.astype(startRound, pl.DT_INT64)
    nextIdx = pl.const(-1, pl.DT_INT64)
    nextRound = pl.astype(endRound, pl.DT_INT64)
    while searchRound < endRound:
        candidate = deter_lin_gidx(
            constInfo, cBlockIdx, coreNum, searchRound, cuQ, cuKv, usedQ, usedKv
        )
        if candidate >= 0:
            nextIdx = candidate
            nextRound = searchRound
            break
        searchRound = searchRound + 1
    return nextIdx, nextRound


def run_cube_deter(constInfo, sched, gm, buf, runInfos):
    cBlockIdx = sched.cBlockIdx
    coreNum = sched.coreNum
    pl.system.set_cross_core(pipe=pl.PipeType.MTE1, event_id=DS_RELEASE)
    pl.system.set_cross_core(pipe=pl.PipeType.MTE1, event_id=POUT_RELEASE)
    pl.system.set_cross_core(
        pipe=pl.PipeType.FIX,
        event_id=SYNC_DQ_DETER_FIX_FLAG,
        sync_mode=pl.CrossCoreSyncMode.INTER_BLOCK,
    )
    pl.system.set_cross_core(
        pipe=pl.PipeType.FIX,
        event_id=SYNC_DV_DETER_FIX_FLAG,
        sync_mode=pl.CrossCoreSyncMode.INTER_BLOCK,
    )
    firstRound, endRound = deter_lin_round_bounds(
        constInfo,
        coreNum,
        sched.cuQ,
        sched.cuKv,
        sched.usedQ,
        sched.usedKv,
    )
    nextIdx, nextRound = find_next_valid_deter(
        constInfo,
        cBlockIdx,
        coreNum,
        firstRound,
        endRound,
        sched.cuQ,
        sched.cuKv,
        sched.usedQ,
        sched.usedKv,
    )
    taskId = 0
    issued = 0
    pending = 0
    last_index = -1
    roundId = firstRound
    # 多跑一轮收尾：最后一轮 fetch 的 task 在下一轮才做 MM345。
    while roundId <= endRound:
        index = -1
        if roundId == nextRound:
            index = nextIdx
            nextIdx, nextRound = find_next_valid_deter(
                constInfo,
                cBlockIdx,
                coreNum,
                roundId + 1,
                endRound,
                sched.cuQ,
                sched.cuKv,
                sched.usedQ,
                sched.usedKv,
            )
        hasCurrent = 0
        hasPrev = pending
        if index >= 0:
            hasCurrent = 1
            pending = pending + 1
            cur = runInfos[taskId % 2]
            batchCursor = init_tnd_batch_cursor()
            set_run_info(
                constInfo,
                cur,
                taskId,
                index,
                0,
                taskId,
                sched.cuQ,
                sched.cuKv,
                sched.usedQ,
                sched.usedKv,
                batchCursor,
            )
            # 确定性档默认不跨 task 蓄 L0C：每次写回都自己成一块，累加次序只由
            # token 决定。dense MHA（layout0/mask0/g==1）例外：cal_dense 的
            # 单个超轮会把同一 (b,s2) 列的全部 s1o 分给同一核、按连续物理轮
            # 扫描（fused = higher*s1o*s2o + y*s1o + x，x<s1o，故 index//s1o
            # 只随列变化）。该列整段 dK/dV 由单核独占，L0C 蓄起来的和与执行
            # 时序无关，可安全合并成一次 atomicAdd；这与非确定性档的 s2 分组
            # 判据完全一致。d_align>128 时 MM345 走 shared acc、不看这两个标志。
            cur.dkvAcc = 0
            cur.flushDkv = 1
            if layout == 0 and mask_mode == 0 and constInfo.gSize == 1:
                if last_index >= 0:
                    if last_index // constInfo.s1Outer == index // constInfo.s1Outer:
                        cur.dkvAcc = 1
                last_index = index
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
                iterate_mm12(constInfo, cur, gm, buf, stripe, mm1, mm2)
                pl.system.set_cross_core(
                    pipe=pl.PipeType.FIX, event_id=QKDXV_RES_READY[slot]
                )
                issued = issued + 1
        # 第一轮只发 MM12，没有上一块可收尾；之后每轮恰好收尾一块（或透传 token）。
        if roundId > firstRound:
            prev = runInfos[(taskId + 1) % 2]
            if hasPrev == 1:
                # 同一 (b,s2) 列还有后续 s1o 时继续在 L0C 蓄，不中途写回。
                prev.flushDkv = 1
                if layout == 0 and mask_mode == 0 and constInfo.gSize == 1:
                    if index >= 0:
                        if index // constInfo.s1Outer == prev.gIdx // constInfo.s1Outer:
                            prev.flushDkv = 0
                pl.system.wait_cross_core(pipe=pl.PipeType.MTE1, event_id=DS_READY)
                pl.system.wait_cross_core(
                    pipe=pl.PipeType.FIX,
                    event_id=SYNC_DQ_DETER_FIX_FLAG,
                    sync_mode=pl.CrossCoreSyncMode.INTER_BLOCK,
                )
                iterate_mm_dsk(constInfo, prev, gm, buf, hasCurrent)
                iterate_mm_dsq(constInfo, prev, gm, buf, hasCurrent)
                pl.system.set_cross_core(
                    pipe=pl.PipeType.FIX,
                    event_id=SYNC_DQ_DETER_FIX_FLAG,
                    sync_mode=pl.CrossCoreSyncMode.INTER_BLOCK,
                )
                pl.system.set_cross_core(pipe=pl.PipeType.MTE1, event_id=DS_RELEASE)
                pl.system.wait_cross_core(pipe=pl.PipeType.MTE1, event_id=POUT_READY)
                pl.system.wait_cross_core(
                    pipe=pl.PipeType.FIX,
                    event_id=SYNC_DV_DETER_FIX_FLAG,
                    sync_mode=pl.CrossCoreSyncMode.INTER_BLOCK,
                )
                iterate_mm_pdy(constInfo, prev, gm, buf, hasCurrent)
                pl.system.set_cross_core(
                    pipe=pl.PipeType.FIX,
                    event_id=SYNC_DV_DETER_FIX_FLAG,
                    sync_mode=pl.CrossCoreSyncMode.INTER_BLOCK,
                )
                pl.system.set_cross_core(pipe=pl.PipeType.MTE1, event_id=POUT_RELEASE)
                pending = pending - 1
            else:
                # 空槽轮也要透传 token，否则其它核会在这一轮一直等。
                pl.system.wait_cross_core(
                    pipe=pl.PipeType.FIX,
                    event_id=SYNC_DQ_DETER_FIX_FLAG,
                    sync_mode=pl.CrossCoreSyncMode.INTER_BLOCK,
                )
                pl.system.set_cross_core(
                    pipe=pl.PipeType.FIX,
                    event_id=SYNC_DQ_DETER_FIX_FLAG,
                    sync_mode=pl.CrossCoreSyncMode.INTER_BLOCK,
                )
                pl.system.wait_cross_core(
                    pipe=pl.PipeType.FIX,
                    event_id=SYNC_DV_DETER_FIX_FLAG,
                    sync_mode=pl.CrossCoreSyncMode.INTER_BLOCK,
                )
                pl.system.set_cross_core(
                    pipe=pl.PipeType.FIX,
                    event_id=SYNC_DV_DETER_FIX_FLAG,
                    sync_mode=pl.CrossCoreSyncMode.INTER_BLOCK,
                )
        # taskId 在收尾之后才推进：prev 取 (taskId + 1) % 2 才能稳定指向另一槽（上一块）。
        if index >= 0:
            taskId = taskId + 1
        roundId = roundId + 1
    # Exactly the final min(issued,3) releases remain outstanding.
    for i in pl.range(pl.max(issued - UB_BUF_NUM, 0), issued):
        pl.system.wait_cross_core(
            pipe=pl.PipeType.FIX, event_id=QKDXV_RES_RELEASE[i % UB_BUF_NUM]
        )
    # 收掉最后一把 token：等所有核都放完最后一轮，写回才算全部落地。
    pl.system.wait_cross_core(
        pipe=pl.PipeType.FIX,
        event_id=SYNC_DQ_DETER_FIX_FLAG,
        sync_mode=pl.CrossCoreSyncMode.INTER_BLOCK,
    )
    pl.system.wait_cross_core(
        pipe=pl.PipeType.FIX,
        event_id=SYNC_DV_DETER_FIX_FLAG,
        sync_mode=pl.CrossCoreSyncMode.INTER_BLOCK,
    )
    pl.system.set_cross_core(pipe=pl.PipeType.FIX, event_id=ALL_DONE)


def prefetch_next_stripe(constInfo, info, stripe, gm, buf):
    set_stripe_info(constInfo, info, stripe)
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


def run_vector_deter(constInfo, sched, gm, buf, runInfos, sink=0):
    cBlockIdx = sched.cBlockIdx
    coreNum = sched.coreNum
    firstRound, endRound = deter_lin_round_bounds(
        constInfo,
        coreNum,
        sched.cuQ,
        sched.cuKv,
        sched.usedQ,
        sched.usedKv,
    )
    nextIdx, nextRound = find_next_valid_deter(
        constInfo,
        cBlockIdx,
        coreNum,
        firstRound,
        endRound,
        sched.cuQ,
        sched.cuKv,
        sched.usedQ,
        sched.usedKv,
    )
    taskId = 0
    issued = 0
    roundId = firstRound
    while roundId < endRound:
        index = -1
        if roundId == nextRound:
            index = nextIdx
            nextIdx, nextRound = find_next_valid_deter(
                constInfo,
                cBlockIdx,
                coreNum,
                roundId + 1,
                endRound,
                sched.cuQ,
                sched.cuKv,
                sched.usedQ,
                sched.usedKv,
            )
        if index >= 0:
            cur = runInfos[taskId % 2]
            batchCursor = init_tnd_batch_cursor()
            set_run_info(
                constInfo,
                cur,
                taskId,
                index,
                0,
                taskId,
                sched.cuQ,
                sched.cuKv,
                sched.usedQ,
                sched.usedKv,
                batchCursor,
            )
            # 本条 task 的 stripe 0 在解码处就预取：确定性档的下一块可能隔了若干
            # 空槽轮，交给"上一条 task 的最后一个 stripe"去预取会取到旧数据。
            prefetch_next_stripe(constInfo, cur, 0, gm, buf)
            stripes = (cur.s1RealSize + VECTOR_BASEM - 1) // VECTOR_BASEM
            for stripe in pl.range(0, stripes):
                mm1 = buf.mm1_res.next()
                mm2 = buf.mm2_res.next()
                ds = buf.ds_out.next()
                p = buf.p_out.next()
                ds_copy = buf.ds_copy.next()
                p_copy = buf.p_copy.next()
                lse = buf.lse_ub.next()
                sfmg = buf.sfmg_ub.next()
                mask = buf.compute_mask.next()
                if stripe + 1 < stripes:
                    prefetch_next_stripe(constInfo, cur, stripe + 1, gm, buf)
                set_stripe_info(constInfo, cur, stripe)
                slot = issued % UB_BUF_NUM
                pl.system.wait_cross_core(
                    pipe=pl.PipeType.V, event_id=QKDXV_RES_READY[slot]
                )
                process_vec2(
                    constInfo,
                    cur,
                    stripe,
                    gm.tensor_lse,
                    mm2,
                    lse,
                    gm.tensor_mask,
                    mask,
                    p,
                    mm1,
                    sfmg,
                )
                # dsink partial reads fp32 P/dS (mm2/mm1) before the UB slot is
                # released to AIC; same order as the non-deterministic path.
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
                    )
                # MM1 now contains FP32 dS; use the same cast/NZ conversion as P.
                cast_p_vf(ds, mm1, cur.halfS1RealSize)
                if stripe == 0:
                    pl.system.wait_cross_core(
                        pipe=pl.PipeType.MTE3, event_id=DS_RELEASE
                    )
                copy_ub2l1(
                    buf.ds_l1.current(),
                    ds_copy,
                    stripe * VECTOR_BASEM,
                    cur.halfS1RealSize,
                    cur.s2RealSize,
                )
                if stripe + 1 == stripes:
                    pl.system.set_cross_core(pipe=pl.PipeType.MTE3, event_id=DS_READY)
                cast_p_vf(p, mm2, cur.halfS1RealSize)
                # Both V reads are finished; MTE3 owns separate dS/P output slots.
                pl.system.set_cross_core(
                    pipe=pl.PipeType.V, event_id=QKDXV_RES_RELEASE[slot]
                )
                if stripe == 0:
                    pl.system.wait_cross_core(
                        pipe=pl.PipeType.MTE3, event_id=POUT_RELEASE
                    )
                copy_ub2l1(
                    buf.p_l1.current(),
                    p_copy,
                    stripe * VECTOR_BASEM,
                    cur.halfS1RealSize,
                    cur.s2RealSize,
                )
                if stripe + 1 == stripes:
                    pl.system.set_cross_core(pipe=pl.PipeType.MTE3, event_id=POUT_READY)
                issued = issued + 1
            taskId = taskId + 1
        roundId = roundId + 1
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
