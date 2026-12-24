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
import fag_schedule


def _bind_helpers():
    for mod in (fag_block_cube, fag_block_vec, fag_common, fag_schedule):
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
    # K 常驻门控: 仅当省下 K/V 重装的 task 数 B*N2*G*S2O*(s1o-1) 足够多时才启用。
    # GQA 下同一份 K/V 被 G 个 g 头按列各重装一遍,实际省载数远大于
    # B*N2*(s1o-1); 小 case(省得少)下常驻机制的开销 > 收益(实测 +~2us 回归),
    # 低于阈值回退逐 task 重装。
    kvRes = (
        d_align <= 192
        and constInfo.bSize
        * constInfo.n2Size
        * constInfo.gSize
        * constInfo.s2Outer
        * (constInfo.s1Outer - 1)
        >= 32
    )
    while True:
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
            pl.system.wait_cross_core(pipe=pl.PipeType.MTE1, event_id=DS_READY)
            if bn2_all_direct:
                iterate_mm_dsk(constInfo, prev, gm, buf, kPrev, gm.tensor_dq_out)
                iterate_mm_dsq(
                    constInfo,
                    prev,
                    gm,
                    buf,
                    hasCurrent,
                    gm.tensor_dk_out,
                    (taskId + 1) % 2,
                    1,
                )
            else:
                iterate_mm_dsk(constInfo, prev, gm, buf, kPrev, gm.tensor_dq_ws)
                iterate_mm_dsq(
                    constInfo,
                    prev,
                    gm,
                    buf,
                    hasCurrent,
                    gm.tensor_dk_ws,
                    (taskId + 1) % 2,
                    1,
                )
            pl.system.set_cross_core(pipe=pl.PipeType.MTE1, event_id=DS_RELEASE)
            pl.system.wait_cross_core(pipe=pl.PipeType.MTE1, event_id=POUT_READY)
            dv_direct = (
                template == 1
                and layout == 0
                and d_align <= 256
                and (mask_mode == 0 or (is_bn2_multiblk == 1 and bn2_need_zero == 0))
            )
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
                    )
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


def run_vector_arch92(constInfo, sched, gm, buf, runInfos, sink, bn2_all_direct):
    taskId = 0
    issued = 0
    preRunId = 2
    runId = 0
    nextRunId = 1
    batchCursor = init_tnd_batch_cursor()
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
        taskId = taskId + 1
        preRunId = runId
        runId = nextRunId
        nextRunId = nextRunId + 1 if nextRunId + 1 < 3 else 0
        index = following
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
