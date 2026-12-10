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


def run_cube_arch92(constInfo, sched, gm, buf, runInfos):
    pl.system.set_cross_core(pipe=pl.PipeType.MTE1, event_id=DS_RELEASE)
    pl.system.set_cross_core(pipe=pl.PipeType.MTE1, event_id=POUT_RELEASE)
    taskId = 0
    issued = 0
    cursor = sched.blockStart
    last_index = -1
    batchCursor = init_tnd_batch_cursor()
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
        if index >= 0:
            hasCurrent = 1
            cur = runInfos[taskId % 2]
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
            if layout == 1 and constInfo.tndVariable == 1:
                apply_l0c_s2_tnd(runInfos, cur, taskId)
            elif last_index >= 0:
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
        if taskId > 0:
            prev = runInfos[(taskId + 1) % 2]
            if not (layout == 1 and constInfo.tndVariable == 1):
                prev.flushDkv = 1
                if index >= 0:
                    if index // constInfo.s1Outer == prev.gIdx // constInfo.s1Outer:
                        prev.flushDkv = 0
            pl.system.wait_cross_core(pipe=pl.PipeType.MTE1, event_id=DS_READY)
            iterate_mm_dsk(constInfo, prev, gm, buf, hasCurrent)
            iterate_mm_dsq(constInfo, prev, gm, buf, hasCurrent)
            pl.system.set_cross_core(pipe=pl.PipeType.MTE1, event_id=DS_RELEASE)
            pl.system.wait_cross_core(pipe=pl.PipeType.MTE1, event_id=POUT_READY)
            iterate_mm_pdy(constInfo, prev, gm, buf, hasCurrent)
            pl.system.set_cross_core(pipe=pl.PipeType.MTE1, event_id=POUT_RELEASE)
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


def run_vector_arch92(constInfo, sched, gm, buf, runInfos, sink):
    taskId = 0
    issued = 0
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
        set_run_info(
            constInfo,
            runInfos[0],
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
        prefetch_next_stripe(constInfo, runInfos[0], 0, gm, buf)
    while index >= 0:
        cur = runInfos[taskId % 2]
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
            # preview = runInfos[(taskId + 1) % 2]
            if stripe + 1 < stripes:
                # set_run_info(constInfo, preview, taskId, index, 0, taskId)
                prefetch_next_stripe(constInfo, cur, stripe + 1, gm, buf)
            elif following >= 0:
                preview = runInfos[(taskId + 1) % 2]
                set_run_info(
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
            set_stripe_info(constInfo, cur, stripe)
            slot = issued % UB_BUF_NUM
            pl.system.wait_cross_core(
                pipe=pl.PipeType.V, event_id=QKDXV_RES_READY[slot]
            )
            # process_vec2(constInfo, cur, stripe, gm.tensor_lse, mm2, lse,
            #              gm.tensor_mask, mask, p)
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

            # MM1 now contains FP32 dS; use the same cast/NZ conversion as P.
            cast_p_vf(ds, mm1, cur.halfS1RealSize)
            # broadcast_sub_mul_cast_vf(ds, mm1, mm2, sfmg, constInfo.scaleValue, cur.halfS1RealSize, cur.s2RealSize)
            if stripe == 0:
                pl.system.wait_cross_core(pipe=pl.PipeType.MTE3, event_id=DS_RELEASE)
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
            if stripe == 0:
                pl.system.wait_cross_core(pipe=pl.PipeType.MTE3, event_id=POUT_RELEASE)
            copy_ub2l1(
                buf.p_l1.current(),
                p_copy,
                stripe * VECTOR_BASEM,
                cur.halfS1RealSize,
                cur.s2RealSize,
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
                )
            if stripe + 1 == stripes:
                pl.system.set_cross_core(pipe=pl.PipeType.MTE3, event_id=POUT_READY)
            # Both V reads (and dsink) are finished; MTE3 owns dS/P output slots.
            pl.system.set_cross_core(
                pipe=pl.PipeType.V, event_id=QKDXV_RES_RELEASE[slot]
            )
            issued = issued + 1
        taskId = taskId + 1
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
