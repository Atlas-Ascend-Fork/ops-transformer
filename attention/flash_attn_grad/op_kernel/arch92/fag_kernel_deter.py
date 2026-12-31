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
import fag_dropout
import fag_schedule

# 这两个 flag 是按 slot 下标取的，必须在运行期真的是一份具名数组：codegen 只把
# 入口闭包里可见的 list 提升成全局数组，故这里显式引入（其余 list 不灌进来，
# 免得和必须具名的 ping-pong flag 抢提升）。
_PINGPONG_LISTS = frozenset({"QKDXV_RES_READY", "QKDXV_RES_RELEASE"})


def _bind_helpers():
    g = globals()
    for mod in (
        fag_block_cube,
        fag_block_vec,
        fag_common,
        fag_deter,
        fag_dropout,
        fag_schedule,
    ):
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
    causal_plan=None,
    band_plan=None,
    all_square=0,
    plan_off=-1,
    plan_max_round=-1,
    meta=None,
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
            constInfo,
            cBlockIdx,
            coreNum,
            searchRound,
            cuQ,
            cuKv,
            usedQ,
            usedKv,
            causal_plan,
            band_plan,
            all_square,
            plan_off,
            plan_max_round,
            meta,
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
    meta = sched.meta
    plan_off = meta_plan_offset(meta)
    plan_max_round = meta_plan_scalar(meta, plan_off, 0, 0, PLAN_W_MAXROUND)
    plan_type = meta_plan_scalar(meta, plan_off, 0, 0, PLAN_W_DETERTYPE)
    plan_step = meta_plan_scalar(meta, plan_off, 0, 0, PLAN_W_PREFIXSTEP)
    if plan_step < 1:
        plan_step = 1
    # 切片前缀里追加的极大值位置 = ceil((B+1)/step)
    max_idx = (constInfo.bSize + plan_step) // plan_step
    # causal/band schedule params are loop-invariant: read the host metadata
    # plan (AscendC NEW_DETER scalars). The plan is guaranteed for det=1.
    all_square = pl.astype(0, pl.DT_INT64)
    c_mp = pl.astype(0, pl.DT_INT64)
    c_rw = pl.astype(0, pl.DT_INT64)
    c_r0 = pl.astype(0, pl.DT_INT64)
    c_r1 = pl.astype(0, pl.DT_INT64)
    c_r2 = pl.astype(0, pl.DT_INT64)
    c_cd = pl.astype(0, pl.DT_INT64)
    b_mp = pl.astype(0, pl.DT_INT64)
    b_r0 = pl.astype(0, pl.DT_INT64)
    b_r1 = pl.astype(0, pl.DT_INT64)
    if mask_mode == 3:
        all_square = eq_const(plan_type, 3)
        c_mp = plan_max_round // 2
        c_rw = meta_plan_prefix(meta, plan_off, 0, PLAN_W_DETERPREFIX0, max_idx)
        c_r0 = meta_plan_prefix(meta, plan_off, 0, PLAN_W_DETERPREFIX0, max_idx + 1)
        c_r1 = meta_plan_prefix(meta, plan_off, 0, PLAN_W_DETERPREFIX1, max_idx)
        c_r2 = meta_plan_prefix(meta, plan_off, 0, PLAN_W_DETERPREFIX2, max_idx)
        c_cd = meta_plan_scalar(meta, plan_off, 0, 0, PLAN_W_COREDIVIDE)
        b_mp = plan_max_round // 2
        b_r0 = meta_plan_prefix(meta, plan_off, 0, PLAN_W_DETERPREFIX0, max_idx)
        b_r1 = meta_plan_prefix(meta, plan_off, 0, PLAN_W_DETERPREFIX1, max_idx)
    elif mask_mode == 4:
        b_mp = plan_max_round // 2
        b_r0 = meta_plan_prefix(meta, plan_off, 0, PLAN_W_DETERPREFIX0, max_idx)
        b_r1 = meta_plan_prefix(meta, plan_off, 0, PLAN_W_DETERPREFIX1, max_idx)
    causal_plan = pl.make_tuple(mp=c_mp, rw=c_rw, r0=c_r0, r1=c_r1, r2=c_r2, cd=c_cd)
    band_plan = pl.make_tuple(mp=b_mp, r0=b_r0, r1=b_r1)
    balOk, balR0, balStartBatch, balPartCum, balHead = balanced_band_state(
        constInfo, cBlockIdx, coreNum, plan_off, meta, b_r0
    )
    pl.system.set_cross_core(pipe=pl.PipeType.MTE1, event_id=DS_RELEASE)
    pl.system.set_cross_core(pipe=pl.PipeType.MTE1, event_id=POUT_RELEASE)
    if balOk == 0:
        pl.system.set_cross_core(
            pipe=pl.PipeType.FIX,
            event_id=SYNC_DQ_DETER_FIX_FLAG,
            sync_mode=pl.CrossCoreSyncMode.INTER_BLOCK,
        )
    firstRound = pl.astype(0, pl.DT_INT64)
    endRound = pl.max(plan_max_round, pl.astype(0, pl.DT_INT64))
    if balOk == 1:
        endRound = 2 * balR0 + 2 * balPartCum
    else:
        firstRound, endRound = deter_lin_round_bounds(
            constInfo,
            coreNum,
            sched.cuQ,
            sched.cuKv,
            sched.usedQ,
            sched.usedKv,
            plan_off,
            plan_max_round,
            meta,
        )
    nextIdx = pl.astype(-1, pl.DT_INT64)
    nextRound = endRound
    if balOk == 0:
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
            causal_plan,
            band_plan,
            all_square,
            plan_off,
            plan_max_round,
            meta,
        )
    taskId = 0
    issued = 0
    pending = 0
    # TND MHA band (mask 4, g == 1): rounds with r <= r0 are the whole-band
    # phase where each core owns whole (b, head) columns exclusively, so there
    # is no cross-core dQ/dK/dV write overlap and the global FIX token is
    # unnecessary for determinism.  Dense-expansion rounds (r > r0) still sync.
    if mask_mode == 4:
        mpAll = plan_max_round // 2
        r0All = b_r0
    # K常驻门控 同列连续task免重装K.
    # GQA的确定性调度会把同列多个g s1o连续排到同一核，复用次数按
    # B*N2*S2O*(G*S1O-1)估计
    kvSavings = (
        constInfo.bSize
        * constInfo.n2Size
        * pl.max(constInfo.s2Outer, 1)
        * pl.max(constInfo.gSize * pl.max(constInfo.s1Outer, 1) - 1, 0)
    )
    kvRes = d_align <= 192 and kvSavings >= 32
    kPrev = 0
    # Previous real task's column identity for the isS2IdxNoChange check.
    last_s2o = pl.astype(-1, pl.DT_INT64)
    last_bo = pl.astype(-1, pl.DT_INT64)
    last_n2o = pl.astype(-1, pl.DT_INT64)
    # 1 if an empty physical round happened since the last real task. An empty
    # round flushes the pending dK/dV but does NOT clear the resident L0C, so the
    # next same-column task must start a fresh accumulator (dkvAcc=0) or it would
    # double-count the already-stored partial sum.
    empty_since_last = pl.astype(0, pl.DT_INT64)
    roundId = firstRound
    # 多跑一轮收尾：最后一轮 fetch 的 task 在下一轮才做 MM345。
    while roundId <= endRound:
        index = pl.astype(-1, pl.DT_INT64)
        if balOk == 1:
            if roundId < endRound:
                index = balanced_band_gidx(
                    constInfo,
                    cBlockIdx,
                    coreNum,
                    roundId,
                    balR0,
                    balStartBatch,
                    balPartCum,
                    balHead,
                    sched.cuQ,
                    sched.cuKv,
                    sched.usedQ,
                    sched.usedKv,
                    causal_plan,
                    band_plan,
                    all_square,
                    plan_off,
                    plan_max_round,
                    meta,
                )
        else:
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
                    causal_plan,
                    band_plan,
                    all_square,
                    plan_off,
                    plan_max_round,
                    meta,
                )
        if index < 0:
            empty_since_last = pl.astype(1, pl.DT_INT64)
        hasCurrent = 0
        hasPrev = pending
        kPrev = hasCurrent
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
            # isS2IdxNoChange（对齐 AscendC kernel_base_david.h:936 /
            # block_cube_david.h:1038-1054,1224-1238）：连续两个真实 task 若属于
            # 同一 (b,n2,s2o) 列，就把 dK/dV 继续蓄在 L0C、换列时才 flush。与
            # AscendC 一致，不受 layout/mask/deter 限制；d_align>128 时 MM345 仍走
            # shared acc、不看这两个标志。schedule 的 (core,round) 顺序固定，
            # 跨核切列时仍用 atomicAdd（deter 档 directDkv 恒 0），所以 fp32
            # 求和的分组与顺序只由物理轮决定，逐位可复现。
            cur.dkvAcc = 0
            cur.flushDkv = 1
            cur.loadKV = 1
            if taskId > 0:
                if empty_since_last == 0:
                    if (
                        cur.s2oIdx == last_s2o
                        and cur.boIdx == last_bo
                        and cur.n2oIdx == last_n2o
                    ):
                        cur.dkvAcc = 1
                        if kvRes:
                            cur.loadKV = 0
            # MM3(prev)的K槽 当前task若重装 则prev K在previous槽
            # 复用则未转槽 prev K仍在current槽
            if d_align <= 192:
                kPrev = cur.loadKV
            else:
                kPrev = 1
            empty_since_last = pl.astype(0, pl.DT_INT64)
            last_s2o = cur.s2oIdx
            last_bo = cur.boIdx
            last_n2o = cur.n2oIdx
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
                iterate_mm12(constInfo, cur, gm, buf, stripe, mm1, mm2, taskId % 2, 0)
                pl.system.set_cross_core(
                    pipe=pl.PipeType.FIX, event_id=QKDXV_RES_READY[slot]
                )
                issued = issued + 1
        # 第一轮只发 MM12，没有上一块可收尾；之后每轮恰好收尾一块（或透传 token）。
        if roundId > firstRound:
            cur = runInfos[taskId % 2]
            prev = runInfos[(taskId + 1) % 2]
            if hasPrev == 1:
                # 同一 (b,s2) 列还有后续 s1o 时继续在 L0C 蓄，不中途写回。
                prev.flushDkv = 1
                # Continue accumulating prev's dK/dV in L0C only when the current
                # task is still in the same (b,n2,s2o) column (AscendC
                # isS2IdxNoChange). Empty rounds (index<0) must flush.
                if index >= 0:
                    if (
                        cur.s2oIdx == prev.s2oIdx
                        and cur.boIdx == prev.boIdx
                        and cur.n2oIdx == prev.n2oIdx
                    ):
                        prev.flushDkv = 0
                # MM4/MM5(prev) 的 Q/dO 整段重装提前发射（d>128 单槽档，
                # 同 fag_kernel_norm；deter 的 Q 单槽连 d192v128 也重装）。
                # Q 在 DS_READY/token 等待之前发射，重叠 MM3；dO 在 MM3 与
                # MM4 之间。槽内容时序不变，数值恒等。
                prefetch_prev_q(constInfo, prev, gm, buf, hasCurrent, 0)
                pl.system.wait_cross_core(pipe=pl.PipeType.MTE1, event_id=DS_READY)
                syncNow = pl.astype(1, pl.DT_INT64)
                if mask_mode == 4:
                    mrAll = roundId
                    if roundId >= mpAll:
                        mrAll = roundId - mpAll
                    syncNow = pl.min(pl.max(mrAll - r0All + 1, 0), 1)
                if balOk == 1:
                    syncNow = pl.astype(0, pl.DT_INT64)
                if syncNow == 1:
                    pl.system.wait_cross_core(
                        pipe=pl.PipeType.FIX,
                        event_id=SYNC_DQ_DETER_FIX_FLAG,
                        sync_mode=pl.CrossCoreSyncMode.INTER_BLOCK,
                    )
                iterate_mm_dsk(constInfo, prev, gm, buf, kPrev, gm.tensor_dq_ws)
                prefetch_prev_do(constInfo, prev, gm, buf, hasCurrent)
                iterate_mm_dsq(
                    constInfo,
                    prev,
                    gm,
                    buf,
                    hasCurrent,
                    gm.tensor_dk_ws,
                    (taskId + 1) % 2,
                    0,
                )
                pl.system.set_cross_core(pipe=pl.PipeType.MTE1, event_id=DS_RELEASE)
                pl.system.wait_cross_core(pipe=pl.PipeType.MTE1, event_id=POUT_READY)
                iterate_mm_pdy(
                    constInfo,
                    prev,
                    gm,
                    buf,
                    hasCurrent,
                    gm.tensor_dv_ws,
                    (taskId + 1) % 2,
                    0,
                )
                pl.system.set_cross_core(pipe=pl.PipeType.MTE1, event_id=POUT_RELEASE)
                if syncNow == 1:
                    pl.system.set_cross_core(
                        pipe=pl.PipeType.FIX,
                        event_id=SYNC_DQ_DETER_FIX_FLAG,
                        sync_mode=pl.CrossCoreSyncMode.INTER_BLOCK,
                    )
                pending = pending - 1
            else:
                # 空槽轮也要透传 token，否则其它核会在这一轮一直等。
                syncNow2 = pl.astype(1, pl.DT_INT64)
                if mask_mode == 4:
                    mrAll2 = roundId
                    if roundId >= mpAll:
                        mrAll2 = roundId - mpAll
                    syncNow2 = pl.min(pl.max(mrAll2 - r0All + 1, 0), 1)
                if balOk == 1:
                    syncNow2 = pl.astype(0, pl.DT_INT64)
                if syncNow2 == 1:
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
    if balOk == 0:
        pl.system.wait_cross_core(
            pipe=pl.PipeType.FIX,
            event_id=SYNC_DQ_DETER_FIX_FLAG,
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
    meta = sched.meta
    plan_off = meta_plan_offset(meta)
    plan_max_round = meta_plan_scalar(meta, plan_off, 0, 0, PLAN_W_MAXROUND)
    plan_type = meta_plan_scalar(meta, plan_off, 0, 0, PLAN_W_DETERTYPE)
    plan_step = meta_plan_scalar(meta, plan_off, 0, 0, PLAN_W_PREFIXSTEP)
    if plan_step < 1:
        plan_step = 1
    # 切片前缀里追加的极大值位置 = ceil((B+1)/step)
    max_idx = (constInfo.bSize + plan_step) // plan_step
    # causal/band schedule params are loop-invariant: read the host metadata
    # plan (AscendC NEW_DETER scalars). The plan is guaranteed for det=1.
    all_square = pl.astype(0, pl.DT_INT64)
    c_mp = pl.astype(0, pl.DT_INT64)
    c_rw = pl.astype(0, pl.DT_INT64)
    c_r0 = pl.astype(0, pl.DT_INT64)
    c_r1 = pl.astype(0, pl.DT_INT64)
    c_r2 = pl.astype(0, pl.DT_INT64)
    c_cd = pl.astype(0, pl.DT_INT64)
    b_mp = pl.astype(0, pl.DT_INT64)
    b_r0 = pl.astype(0, pl.DT_INT64)
    b_r1 = pl.astype(0, pl.DT_INT64)
    if mask_mode == 3:
        all_square = eq_const(plan_type, 3)
        c_mp = plan_max_round // 2
        c_rw = meta_plan_prefix(meta, plan_off, 0, PLAN_W_DETERPREFIX0, max_idx)
        c_r0 = meta_plan_prefix(meta, plan_off, 0, PLAN_W_DETERPREFIX0, max_idx + 1)
        c_r1 = meta_plan_prefix(meta, plan_off, 0, PLAN_W_DETERPREFIX1, max_idx)
        c_r2 = meta_plan_prefix(meta, plan_off, 0, PLAN_W_DETERPREFIX2, max_idx)
        c_cd = meta_plan_scalar(meta, plan_off, 0, 0, PLAN_W_COREDIVIDE)
        b_mp = plan_max_round // 2
        b_r0 = meta_plan_prefix(meta, plan_off, 0, PLAN_W_DETERPREFIX0, max_idx)
        b_r1 = meta_plan_prefix(meta, plan_off, 0, PLAN_W_DETERPREFIX1, max_idx)
    elif mask_mode == 4:
        b_mp = plan_max_round // 2
        b_r0 = meta_plan_prefix(meta, plan_off, 0, PLAN_W_DETERPREFIX0, max_idx)
        b_r1 = meta_plan_prefix(meta, plan_off, 0, PLAN_W_DETERPREFIX1, max_idx)
    causal_plan = pl.make_tuple(mp=c_mp, rw=c_rw, r0=c_r0, r1=c_r1, r2=c_r2, cd=c_cd)
    band_plan = pl.make_tuple(mp=b_mp, r0=b_r0, r1=b_r1)
    balOk, balR0, balStartBatch, balPartCum, balHead = balanced_band_state(
        constInfo, cBlockIdx, coreNum, plan_off, meta, b_r0
    )
    firstRound = pl.astype(0, pl.DT_INT64)
    endRound = pl.max(plan_max_round, pl.astype(0, pl.DT_INT64))
    if balOk == 1:
        endRound = 2 * balR0 + 2 * balPartCum
    else:
        firstRound, endRound = deter_lin_round_bounds(
            constInfo,
            coreNum,
            sched.cuQ,
            sched.cuKv,
            sched.usedQ,
            sched.usedKv,
            plan_off,
            plan_max_round,
            meta,
        )
    nextIdx = pl.astype(-1, pl.DT_INT64)
    nextRound = endRound
    if balOk == 0:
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
            causal_plan,
            band_plan,
            all_square,
            plan_off,
            plan_max_round,
            meta,
        )
    taskId = 0
    issued = 0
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
    roundId = firstRound
    while roundId < endRound:
        index = pl.astype(-1, pl.DT_INT64)
        if balOk == 1:
            index = balanced_band_gidx(
                constInfo,
                cBlockIdx,
                coreNum,
                roundId,
                balR0,
                balStartBatch,
                balPartCum,
                balHead,
                sched.cuQ,
                sched.cuKv,
                sched.usedQ,
                sched.usedKv,
                causal_plan,
                band_plan,
                all_square,
                plan_off,
                plan_max_round,
                meta,
            )
        else:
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
                    causal_plan,
                    band_plan,
                    all_square,
                    plan_off,
                    plan_max_round,
                    meta,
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
                if has_drop == 1:
                    drop_prepare_tile(
                        constInfo,
                        sched,
                        cur,
                        dropState,
                        stripe,
                        cur.halfS1RealSize,
                        layout,
                    )
                    drop_in_place_vf(
                        mm1, dropState.bits, cur.halfS1RealSize, dropState.invKeep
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
                        cur.halfS1RealSize,
                        cur.s2RealSize,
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
                if has_drop == 1:
                    drop_p_cast_vf(
                        p, mm2, dropState.bits, cur.halfS1RealSize, dropState.invKeep
                    )
                else:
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
