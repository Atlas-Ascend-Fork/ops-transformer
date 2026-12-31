# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""arch92 launcher: compact GM views, pre, C/V main loop, post.
主循环按 tilingkey 的 ``deter`` 位编译期二选一：非确定性档读 metadata 的
[blockStart, blockEnd) 区间；确定性档不读分核区间，改由 ``fag_kernel_deter``
的核上闭式按物理轮取块。pre 清零与 post cast 的行区间两种档共用，仍来自
metadata —— 它按启动核数均分，与取块方式无关。
"""

import inspect
import pypto_pro.language as pl
import fag_block_cube
import fag_block_vec
import fag_buffers
import fag_common
import fag_schedule
from fag_tiling import FlashAttnGradTilingData
from fag_kernel_norm import run_cube_arch92, run_vector_arch92
from fag_kernel_deter import run_cube_deter, run_vector_deter

_PINGPONG_LISTS = frozenset({"QKDXV_RES_READY", "QKDXV_RES_RELEASE"})


# 功能：做tensor和workspace声明，模板的路由【在kernel.py】具体实现
# todo:将run_cube_arch92 和 run_vector_arch92写在一起
def _bind_helpers():
    g = globals()
    for mod in (fag_block_cube, fag_block_vec, fag_buffers, fag_common, fag_schedule):
        for name, val in vars(mod).items():
            if name.startswith("_") or inspect.ismodule(val):
                continue
            if isinstance(val, list) and name not in _PINGPONG_LISTS:
                continue
            g[name] = val


_bind_helpers()


def flash_attn_grad_arch92(
    q: pl.Ptr[pl.DT_UINT8],
    k: pl.Ptr[pl.DT_UINT8],
    v: pl.Ptr[pl.DT_UINT8],
    dout: pl.Ptr[pl.DT_UINT8],
    attn_out: pl.Ptr[pl.DT_UINT8],
    softmax_lse: pl.Ptr[pl.DT_UINT8],
    cu_seqlens_q: pl.Ptr[pl.DT_UINT8],
    cu_seqlens_kv: pl.Ptr[pl.DT_UINT8],
    seqused_q: pl.Ptr[pl.DT_UINT8],
    seqused_kv: pl.Ptr[pl.DT_UINT8],
    attn_mask: pl.Ptr[pl.DT_UINT8],
    metadata: pl.Ptr[pl.DT_UINT8],
    sinks: pl.Ptr[pl.DT_UINT8],
    seed: pl.Ptr[pl.DT_UINT8],
    offset: pl.Ptr[pl.DT_UINT8],
    dq: pl.Ptr[pl.DT_UINT8],
    dk: pl.Ptr[pl.DT_UINT8],
    dv: pl.Ptr[pl.DT_UINT8],
    dsink: pl.Ptr[pl.DT_UINT8],
    workspace: pl.Ptr[pl.DT_UINT8],
    tiling: FlashAttnGradTilingData,
    d_align,
    dv_align,
    swizzle,
    deter,
    sink,
):
    coreNum = pl.get_block_num()
    # Create unconditionally: PyPTO's parser cannot merge a tensor defined in a
    # runtime `if` with a None in the other branch. Non-TND ignores these views.
    cu_q_tensor = pl.make_tensor(cu_seqlens_q, [tiling.b + 1], [1], dtype=pl.DT_INT32)
    cu_kv_tensor = pl.make_tensor(cu_seqlens_kv, [tiling.b + 1], [1], dtype=pl.DT_INT32)
    used_q_tensor = pl.make_tensor(seqused_q, [tiling.b], [1], dtype=pl.DT_INT32)
    used_kv_tensor = pl.make_tensor(seqused_kv, [tiling.b], [1], dtype=pl.DT_INT32)
    seed_tensor = pl.make_tensor(seed, [1], [1], dtype=pl.DT_UINT64)
    offset_tensor = pl.make_tensor(offset, [1], [1], dtype=pl.DT_UINT64)
    meta = pl.make_tensor(metadata, [META_VIEW_LEN], [1], dtype=pl.DT_INT32)
    one64 = pl.const(1, pl.DT_INT64)
    fagOff = pl.getval(meta, META_HEAD_FAG_START_INDEX) * one64
    s1maxMeta = pl.getval(meta, fagOff + META_S1MAX_REAL)
    s2maxMeta = pl.getval(meta, fagOff + META_S2MAX_REAL)
    allNonEmptyMeta = pl.getval(meta, fagOff + META_S1S2_NONEMPTY)
    maxValidBBLenMeta = pl.getval(meta, fagOff + META_FAG_FACTOR)
    swzTaskNumMeta = pl.getval(meta, fagOff + META_SWZ_TASK_NUM)
    swzActiveCoreMeta = pl.getval(meta, fagOff + META_SWZ_ACTIVE_CORES)
    swzModeMeta = pl.getval(meta, fagOff + META_SWZ_MODE)
    swzEligibleMeta = pl.getval(meta, fagOff + META_SWZ_ELIGIBLE)
    swzWorkLo = pl.astype(pl.getval(meta, fagOff + META_SWZ_WORK_LO), pl.DT_UINT32)
    swzWorkHi = pl.astype(pl.getval(meta, fagOff + META_SWZ_WORK_HI), pl.DT_INT64)
    swzWorkingMeta = pl.astype(swzWorkLo, pl.DT_INT64) + swzWorkHi * 4294967296
    normalL2Meta = pl.astype(tiling.deterL2Bytes, pl.DT_INT64)
    constInfo = set_const_info(
        tiling,
        coreNum,
        cu_q_tensor,
        cu_kv_tensor,
        used_q_tensor,
        used_kv_tensor,
        deter,
        s1maxMeta,
        s2maxMeta,
        allNonEmptyMeta,
        template,
        is_bn2_multiblk,
        bn2_need_zero,
        mask_mode,
        d_align,
    )
    # Legacy TND column-swizzle flag: metadata stores -totalColumns at
    # TND_STARTS[B] when enabled (mask 0/3/4, B<=79). Only variable TND uses it;
    # this path is independent of the newer non-TND SwizzleMeta fields.
    if layout == 1:
        swzGuard = 1 - pl.min(pl.max(constInfo.bSize - META_TND_SWZ_MAX_B, 0), 1)
        swzIdx = pl.min(constInfo.bSize, META_TND_SWZ_MAX_B)
        swzSigned = pl.astype(
            pl.getval(meta, fagOff + META_TND_PREFIX + swzIdx), pl.DT_INT64
        )
        swzTotal = pl.max(-swzSigned, 0) * swzGuard * constInfo.tndVariable
    else:
        swzTotal = pl.astype(0, pl.DT_INT64)
    # 等长 TND（layout==1, bn2_need_zero==0）的 GM 布局与 BSND 四维视图逐元素
    # 重合，BN2 single 同样每个输出元素单写者，可复用非 TND 的直写/流水路径；
    # 变长 TND 走 bn2_need_zero==1（需要补零），继续保留通用 workspace 路径。
    bn2_layout_ok = layout == 0 or (layout == 1 and bn2_need_zero == 0)
    # BN2 single 的 S1/S2 都 <=128，单个 task 写完整输出；D>256 的 768 档
    # 同样可由单写者直写，不应因 d_align<=256 退回 fp32 workspace+pre/post。
    bn2_direct_d_max = 768 if is_bn2_multiblk == 0 else 256
    dv_direct = (
        template == 1
        and bn2_layout_ok
        and d_align <= bn2_direct_d_max
        and (mask_mode == 0 or (is_bn2_multiblk == 1 and bn2_need_zero == 0))
    )
    # BN2 单块本来每个输出元素单写者；BN2 multiblk 在 dense、S2 单列
    # （s2Outer==1）时 dQ 也单写者、dK/dV 在同一核的 head 内 L0C 续积后
    # 一次 flush，同样满足直写条件（用 scaled VF 省掉 post 的 scale/cast）。
    bn2_all_direct = (
        dv_direct
        and sink == 0
        and d_align == dv_align
        and (is_bn2_multiblk == 0 or constInfo.s2Outer == 1)
    )
    # BN2 家族 dense 档：vector 主循环 task 边界就地 post 上一 task 的 ws 段，
    # 去掉全局 barrier；mask!=0 存在 skip 会破坏列链尾判定，不进入流水域。
    bn2_post_pipelined = (
        template == 1
        and layout == 0
        and deter == 0
        and bn2_need_zero == 0
        and mask_mode == 0
    )
    # BN2 dense per-core workspace slot reuse (mirrors AscendC
    # ProcessBn2MultiBlk): same domain as post pipelining (dense, no skip).
    bn2_pc = bn2_post_pipelined
    dQ = constInfo.dSize
    viewD2Q = constInfo.viewD2Q
    d2dQ = viewD2Q * dQ
    s1ndQ = constInfo.s1ViewSize * d2dQ
    dV = constInfo.dvSize
    viewD0KV = constInfo.viewD0KV
    viewD2KV = constInfo.viewD2KV
    d2dKV = viewD2KV * dQ
    s2ndKV = constInfo.s2ViewSize * d2dKV
    d2dQv = viewD2Q * dV
    s1ndQv = constInfo.s1ViewSize * d2dQv
    d2dKVv = viewD2KV * dV
    s2ndKVv = constInfo.s2ViewSize * d2dKVv
    tensor_q = pl.make_tensor(
        q,
        [constInfo.viewD0Q, constInfo.s1ViewSize, viewD2Q, dQ],
        [s1ndQ, d2dQ, dQ, 1],
        dtype=input_dtype,
    )
    tensor_k = pl.make_tensor(
        k,
        [viewD0KV, constInfo.s2ViewSize, viewD2KV, dQ],
        [s2ndKV, d2dKV, dQ, 1],
        dtype=input_dtype,
    )
    tensor_k_nt = pl.make_tensor(
        k,
        [viewD0KV, constInfo.s2ViewSize, viewD2KV, dQ],
        [s2ndKV, d2dKV, dQ, 1],
        dtype=input_dtype,
    )
    tensor_v = pl.make_tensor(
        v,
        [viewD0KV, constInfo.s2ViewSize, viewD2KV, dV],
        [s2ndKVv, d2dKVv, dV, 1],
        dtype=input_dtype,
    )
    tensor_dy = pl.make_tensor(
        dout,
        [constInfo.viewD0Q, constInfo.s1ViewSize, viewD2Q, dV],
        [s1ndQv, d2dQv, dV, 1],
        dtype=input_dtype,
    )
    tensor_y = pl.make_tensor(
        attn_out,
        [constInfo.viewD0Q, constInfo.s1ViewSize, viewD2Q, dV],
        [s1ndQv, d2dQv, dV, 1],
        dtype=input_dtype,
    )
    n1Size = constInfo.n2Size * constInfo.gSize
    if layout == 1:
        # TND lse is [N1, T1] token-major; equal-length T1 = B*S1.
        tensor_lse = pl.make_tensor(
            softmax_lse,
            [n1Size, constInfo.t1Size],
            [constInfo.t1Size, 1],
            dtype=pl.DT_FP32,
        )
    else:
        tensor_lse = pl.make_tensor(
            softmax_lse,
            [constInfo.bSize, n1Size, constInfo.s1Size, 1],
            [n1Size * constInfo.s1Size, constInfo.s1Size, 1, 1],
            dtype=pl.DT_FP32,
        )
    ws_ptr = pl.make_ptr(workspace, dtype=pl.DT_FP32)
    if bn2_pc:
        pcS1Rows = (tiling.s1 + 255) // 256 * 256
        pcS2Rows = (tiling.s2 + 127) // 128 * 128
        wsRowsQ = coreNum * pcS1Rows
        wsRowsKV = coreNum * pcS2Rows
    else:
        wsRowsQ = tiling.b * tiling.s1 * tiling.n1
        wsRowsKV = tiling.b * tiling.s2 * tiling.n2
    dq_workspace = ws_ptr
    dk_workspace = pl.addptr(dq_workspace, wsRowsQ * tiling.d)
    dv_workspace = pl.addptr(dk_workspace, wsRowsKV * tiling.d)
    dsinkElems = constInfo.aivCount * n1Size
    dsink_workspace = pl.addptr(dv_workspace, wsRowsKV * tiling.dv)
    sfmg_workspace = pl.addptr(dsink_workspace, dsinkElems)
    # Create both views unconditionally: PyPTO cannot merge tensor definitions
    # from a runtime if. Non-TND and equal TND use the 4D view; variable TND uses
    # the token-major [N1,T1,1] view.
    tensor_sfmg = pl.make_tensor(
        sfmg_workspace,
        [constInfo.bSize, n1Size, constInfo.s1Size, 1],
        [n1Size * constInfo.s1Size, constInfo.s1Size, 1, 1],
        dtype=pl.DT_FP32,
    )
    tensor_sfmg_tnd = pl.make_tensor(
        sfmg_workspace,
        [n1Size, constInfo.t1Size, 1],
        [constInfo.t1Size, 1, 1],
        dtype=pl.DT_FP32,
    )
    if bn2_pc:
        tensor_dq_ws = pl.make_tensor(
            dq_workspace,
            [coreNum, pcS1Rows, 1, dQ],
            [pcS1Rows * dQ, dQ, dQ, 1],
            dtype=pl.DT_FP32,
        )
        tensor_dk_ws = pl.make_tensor(
            dk_workspace,
            [coreNum, pcS2Rows, 1, dQ],
            [pcS2Rows * dQ, dQ, dQ, 1],
            dtype=pl.DT_FP32,
        )
        tensor_dv_ws = pl.make_tensor(
            dv_workspace,
            [coreNum, pcS2Rows, 1, dV],
            [pcS2Rows * dV, dV, dV, 1],
            dtype=pl.DT_FP32,
        )
    else:
        tensor_dq_ws = pl.make_tensor(
            dq_workspace,
            [constInfo.viewD0Q, constInfo.s1ViewSize, viewD2Q, dQ],
            [s1ndQ, d2dQ, dQ, 1],
            dtype=pl.DT_FP32,
        )
        tensor_dk_ws = pl.make_tensor(
            dk_workspace,
            [viewD0KV, constInfo.s2ViewSize, viewD2KV, dQ],
            [s2ndKV, d2dKV, dQ, 1],
            dtype=pl.DT_FP32,
        )
        tensor_dv_ws = pl.make_tensor(
            dv_workspace,
            [viewD0KV, constInfo.s2ViewSize, viewD2KV, dV],
            [s2ndKVv, d2dKVv, dV, 1],
            dtype=pl.DT_FP32,
        )
    tensor_dq_ws_c0 = pl.make_tensor(
        dq_workspace,
        [constInfo.bSize, n1Size, constInfo.s1Size, 128],
        [n1Size * constInfo.s1Size * 128, constInfo.s1Size * 128, 128, 1],
        dtype=pl.DT_FP32,
    )
    dq_c1_ptr = pl.addptr(dq_workspace, wsRowsQ * 128)
    tensor_dq_ws_c1 = pl.make_tensor(
        dq_c1_ptr,
        [constInfo.bSize, n1Size, constInfo.s1Size, 64],
        [n1Size * constInfo.s1Size * 64, constInfo.s1Size * 64, 64, 1],
        dtype=pl.DT_FP32,
    )
    tensor_dv_out4d = pl.make_tensor(
        dv,
        [viewD0KV, constInfo.s2ViewSize, viewD2KV, dV],
        [s2ndKVv, d2dKVv, dV, 1],
        dtype=input_dtype,
    )
    tensor_dq_out4d = pl.make_tensor(
        dq,
        [constInfo.viewD0Q, constInfo.s1ViewSize, viewD2Q, dQ],
        [s1ndQ, d2dQ, dQ, 1],
        dtype=input_dtype,
    )
    tensor_dk_out4d = pl.make_tensor(
        dk,
        [viewD0KV, constInfo.s2ViewSize, viewD2KV, dQ],
        [s2ndKV, d2dKV, dQ, 1],
        dtype=input_dtype,
    )
    dqElems = constInfo.bSize * constInfo.s1Size * n1Size * dQ
    dkElems = constInfo.bSize * constInfo.s2Size * constInfo.n2Size * dQ
    dvElems = constInfo.bSize * constInfo.s2Size * constInfo.n2Size * dV
    tensor_dq_ws_flat = pl.make_tensor(
        dq_workspace, [1, dqElems], [dqElems, 1], dtype=pl.DT_FP32
    )
    tensor_dk_ws_flat = pl.make_tensor(
        dk_workspace, [1, dkElems], [dkElems, 1], dtype=pl.DT_FP32
    )
    tensor_dv_ws_flat = pl.make_tensor(
        dv_workspace, [1, dvElems], [dvElems, 1], dtype=pl.DT_FP32
    )
    tensor_dq_out = pl.make_tensor(dq, [1, dqElems], [dqElems, 1], dtype=input_dtype)
    tensor_dk_out = pl.make_tensor(dk, [1, dkElems], [dkElems, 1], dtype=input_dtype)
    tensor_dv_out = pl.make_tensor(dv, [1, dvElems], [dvElems, 1], dtype=input_dtype)
    tensor_sinks = pl.make_tensor(sinks, [n1Size], [1], dtype=pl.DT_FP32)
    tensor_dsink_ws = pl.make_tensor(
        dsink_workspace, [1, dsinkElems], [dsinkElems, 1], dtype=pl.DT_FP32
    )
    tensor_dsink_out = pl.make_tensor(dsink, [1, n1Size], [n1Size, 1], dtype=pl.DT_FP32)
    v1w = dv_align
    if mask_mode != 0:
        tensor_mask = pl.make_tensor(
            attn_mask,
            [ATTEN_MASK_COMPRESS, ATTEN_MASK_COMPRESS],
            [ATTEN_MASK_COMPRESS, 1],
            dtype=pl.DT_UINT8,
        )
    else:
        tensor_mask = tensor_lse
    cBlockIdx = pl.get_block_idx()
    coreNum = constInfo.coreNum
    blockStart = (
        pl.getval(meta, fagOff + META_FAG_BLOCK_STARTS_OFFSET + cBlockIdx) * one64
    )
    blockEnd = pl.getval(meta, fagOff + META_FAG_BLOCK_ENDS_OFFSET + cBlockIdx) * one64
    dqRowStart = pl.getval(meta, fagOff + META_DQ_STARTS + cBlockIdx) * one64
    dqRowEnd = pl.getval(meta, fagOff + META_DQ_ENDS + cBlockIdx) * one64
    dkvRowStart = pl.getval(meta, fagOff + META_DKV_STARTS + cBlockIdx) * one64
    dkvRowEnd = pl.getval(meta, fagOff + META_DKV_ENDS + cBlockIdx) * one64
    if template != 1:
        dqRowsT = constInfo.t1Size * n1Size
        dkvRowsT = constInfo.t2Size * constInfo.n2Size
        dqRowStart = dqRowsT * cBlockIdx // coreNum
        dqRowEnd = dqRowsT * (cBlockIdx + 1) // coreNum
        dkvRowStart = dkvRowsT * cBlockIdx // coreNum
        dkvRowEnd = dkvRowsT * (cBlockIdx + 1) // coreNum
    numBlocks = blockEnd - blockStart
    mm1_res = make_mm1_res()
    mm2_res = make_mm2_res()
    ds_l1 = make_ds_l1()
    p_l1 = make_p_l1()
    ds_t_l1 = make_ds_t_l1()
    p_t_l1 = make_p_t_l1()
    with pl.section_vector():
        zero_ub = make_pre_zero_buffer_f32()
        if not bn2_pc:
            process_pre_arch92(
                constInfo,
                tensor_dq_ws_flat,
                tensor_dk_ws_flat,
                tensor_dv_ws_flat,
                dQ,
                dV,
                zero_ub.current(),
                dqRowStart,
                dqRowEnd,
                dkvRowStart,
                dkvRowEnd,
                not dv_direct,
            )
        if sink == 1:
            process_sink_zero(tensor_dsink_ws, constInfo, zero_ub.current(), cBlockIdx)
            process_sink_acc_zero(constInfo, make_sink_acc_ub(v1w).current())
    with pl.section_vector():
        front_gm = pl.make_tuple(
            tensor_y=tensor_y,
            tensor_dy=tensor_dy,
            tensor_sfmg=tensor_sfmg,
            tensor_sfmg_tnd=tensor_sfmg_tnd,
        )
        front_buf = pl.make_tuple(
            y=make_y_ub(v1w), dy=make_dy_ub(v1w), sfmg=make_front_sfmg_ub(v1w)
        )
        process_front_arch92(
            constInfo, front_gm, front_buf, make_run_infos(), dqRowStart, dqRowEnd, v1w
        )
        if layout == 1 and constInfo.tndVariable == 1:
            process_front_tnd(
                constInfo,
                front_gm,
                front_buf,
                cu_q_tensor,
                cu_kv_tensor,
                cBlockIdx,
                coreNum,
                v1w,
            )
    pl.system.sync_all()
    with pl.section_cube():
        q_l1 = make_q_l1()
        k_l1 = make_k_l1()
        k_l1_n = make_k_nd_l1()
        v_l1 = make_v_l1()
        do_l1 = make_do_l1()
        q_lo = make_q_lo_l1()
        q_hi = make_q_hi_l1()
        do_lo = make_do_lo_l1()
        do_hi = make_do_hi_l1()
        # 768 档 MM12 的 64 行 A 侧视图；其余档位不引用，声明会被剪掉。
        q_st = make_q_stripe_l1()
        do_st = make_do_stripe_l1()
        left = make_l0a()
        right = make_l0b()
        # D192/Dv128：MM12 走 4x16K 窄 A 环，MM3/4/5 走跨槽宽对视图；
        # 其余档位两者都别名标准环（同对象同游标，行为零变化）。
        if d_align == 192 and dv_align == 128:
            left_mm12 = make_l0a_mm12_d192dv128()
            left_wide = make_l0a_wide_d192dv128()
        else:
            left_mm12 = left
            left_wide = left
        # D192/Dv128：dQ N128 块两跳中转槽（其余档不引用，剪枝）。
        dq_stage = make_ub_dq_stage_d192dv128()
        # 64 档窄 L0 别名（同址同 mutex）：MM12 的 A/B 侧与 MM345 的 B 侧。
        # 其余档位不引用，声明会被剪掉。
        left_narrow = make_l0a_narrow()
        right_tall = make_l0b_tall()
        right_short = make_l0b_short()
        acc_n64 = make_l0c_acc_n64()
        dk_n64 = make_l0c_dk_n64()
        # (192,192)/(256,256) 仅 dV 驻留档的尾块视图；其余档位不引用，声明会被剪掉。
        dv_tail = make_l0c_dv_tail()
        # 同档 flush 的整宽出口视图（仅 dV 保留；dQ/dK 合并已回退）。
        dv_full = make_l0c_dv_full()
        acc = make_l0c_acc()
        acc_qk = make_l0c_qk()
        acc_dxv = make_l0c_dxv()
        dk_acc = make_l0c_dk()
        dv_acc = make_l0c_dv()
        runInfos = make_run_infos()
        sched = pl.make_tuple(
            cBlockIdx=cBlockIdx,
            coreNum=coreNum,
            blockStart=blockStart,
            blockEnd=blockEnd,
            numBlocks=numBlocks,
            cuQ=cu_q_tensor,
            cuKv=cu_kv_tensor,
            usedQ=used_q_tensor,
            usedKv=used_kv_tensor,
            meta=meta,
            fagOff=fagOff,
            swzTotal=swzTotal,
            maxValidBBLen=maxValidBBLenMeta,
            swzTaskNum=swzTaskNumMeta,
            swzActiveCore=swzActiveCoreMeta,
            swzMode=swzModeMeta,
            swzEligible=swzEligibleMeta,
            swzWorking=swzWorkingMeta,
            normalL2Bytes=normalL2Meta,
            sink=sink,
        )
        gm = pl.make_tuple(
            tensor_q=tensor_q,
            tensor_k=tensor_k,
            tensor_k_nt=tensor_k_nt,
            tensor_dy=tensor_dy,
            tensor_v=tensor_v,
            tensor_dq_ws=tensor_dq_ws,
            tensor_dq_ws_c1=tensor_dq_ws_c1,
            tensor_dk_ws=tensor_dk_ws,
            tensor_dv_ws=tensor_dv_ws,
            tensor_dq_out=tensor_dq_out4d,
            tensor_dk_out=tensor_dk_out4d,
            tensor_dv_out=tensor_dv_out4d,
        )
        buf = pl.make_tuple(
            mm1_res=mm1_res,
            mm2_res=mm2_res,
            q_l1=q_l1,
            k_l1=k_l1,
            k_l1_n=k_l1_n,
            v_l1=v_l1,
            do_l1=do_l1,
            q_lo=q_lo,
            q_hi=q_hi,
            do_lo=do_lo,
            do_hi=do_hi,
            q_st=q_st,
            do_st=do_st,
            left=left,
            left_mm12=left_mm12,
            left_wide=left_wide,
            dq_stage=dq_stage,
            right=right,
            left_narrow=left_narrow,
            right_tall=right_tall,
            right_short=right_short,
            acc_n64=acc_n64,
            dk_n64=dk_n64,
            dv_tail=dv_tail,
            dv_full=dv_full,
            acc=acc,
            acc_qk=acc_qk,
            acc_dxv=acc_dxv,
            dk_acc=dk_acc,
            dv_acc=dv_acc,
            ds_l1=ds_l1,
            ds_t_l1=ds_t_l1,
            p_t_l1=p_t_l1,
        )
        if deter == 0:
            run_cube_arch92(constInfo, sched, gm, buf, runInfos, bn2_all_direct)
        else:
            run_cube_deter(constInfo, sched, gm, buf, runInfos)
    with pl.section_vector():
        subIdx = 0
        ds_out = make_ds_out_ub(v1w)
        p_out = make_p_out_ub(v1w)
        sfmg_ub = make_sfmg_ub(v1w)
        lse_ub = make_lse_ub(v1w)
        mask_ub = make_mask_view(v1w)
        mask_pre_ub = make_mask_pre_view(v1w)
        runInfos = make_run_infos()
        sched = pl.make_tuple(
            cBlockIdx=cBlockIdx,
            coreNum=coreNum,
            blockStart=blockStart,
            blockEnd=blockEnd,
            numBlocks=numBlocks,
            subIdx=subIdx,
            v1w=v1w,
            cuQ=cu_q_tensor,
            cuKv=cu_kv_tensor,
            usedQ=used_q_tensor,
            usedKv=used_kv_tensor,
            meta=meta,
            fagOff=fagOff,
            swzTotal=swzTotal,
            maxValidBBLen=maxValidBBLenMeta,
            swzTaskNum=swzTaskNumMeta,
            swzActiveCore=swzActiveCoreMeta,
            swzMode=swzModeMeta,
            swzEligible=swzEligibleMeta,
            swzWorking=swzWorkingMeta,
            normalL2Bytes=normalL2Meta,
            sink=sink,
        )
        if bn2_post_pipelined:
            gm = pl.make_tuple(
                tensor_sfmg=tensor_sfmg,
                tensor_sfmg_tnd=tensor_sfmg_tnd,
                tensor_lse=tensor_lse,
                tensor_mask=tensor_mask,
                tensor_y=tensor_y,
                tensor_dy=tensor_dy,
                tensor_sinks=tensor_sinks,
                tensor_dsink_ws=tensor_dsink_ws,
                tensor_seed=seed_tensor,
                tensor_offset=offset_tensor,
                tensor_dq_ws=tensor_dq_ws,
                tensor_dk_ws=tensor_dk_ws,
                tensor_dv_ws=tensor_dv_ws,
                tensor_dq_out=tensor_dq_out4d,
                tensor_dk_out=tensor_dk_out4d,
                tensor_dv_out=tensor_dv_out4d,
            )
            buf = pl.make_tuple(
                mm1_res=mm1_res,
                mm2_res=mm2_res,
                ds_out=ds_out,
                ds_copy=make_ds_copy_ub(v1w),
                p_copy=make_p_copy_ub(v1w),
                p_out=p_out,
                prefetch_lse=make_lse_ub(v1w),
                prefetch_sfmg=make_sfmg_ub(v1w),
                compute_mask=make_mask_view(v1w),
                sfmg_ub=sfmg_ub,
                lse_ub=lse_ub,
                mask_ub=mask_ub,
                mask_pre_ub=mask_pre_ub,
                ds_l1=ds_l1,
                p_l1=p_l1,
                sink_part_ub=make_sink_part_ub(v1w),
                sink_acc_ub=make_sink_acc_ub(v1w),
                pipe_f32=make_pipe_post_f32_buffer(),
                pipe_f16=make_pipe_post_f16_buffer(),
                drop_bits=make_drop_bits(v1w),
                drop_idx=make_drop_idx(v1w),
                drop_high=make_drop_high(v1w),
                dq_stage=make_ub_dq_stage_d192dv128(),
            )
        else:
            gm = pl.make_tuple(
                tensor_sfmg=tensor_sfmg,
                tensor_sfmg_tnd=tensor_sfmg_tnd,
                tensor_lse=tensor_lse,
                tensor_mask=tensor_mask,
                tensor_y=tensor_y,
                tensor_dy=tensor_dy,
                tensor_sinks=tensor_sinks,
                tensor_dsink_ws=tensor_dsink_ws,
                tensor_seed=seed_tensor,
                tensor_offset=offset_tensor,
            )
            buf = pl.make_tuple(
                mm1_res=mm1_res,
                mm2_res=mm2_res,
                ds_out=ds_out,
                ds_copy=make_ds_copy_ub(v1w),
                p_copy=make_p_copy_ub(v1w),
                p_out=p_out,
                prefetch_lse=make_lse_ub(v1w),
                prefetch_sfmg=make_sfmg_ub(v1w),
                compute_mask=make_mask_view(v1w),
                sfmg_ub=sfmg_ub,
                lse_ub=lse_ub,
                mask_ub=mask_ub,
                mask_pre_ub=mask_pre_ub,
                ds_l1=ds_l1,
                p_l1=p_l1,
                sink_part_ub=make_sink_part_ub(v1w),
                sink_acc_ub=make_sink_acc_ub(v1w),
                drop_bits=make_drop_bits(v1w),
                drop_idx=make_drop_idx(v1w),
                drop_high=make_drop_high(v1w),
                dq_stage=make_ub_dq_stage_d192dv128(),
            )
        if deter == 0:
            run_vector_arch92(
                constInfo,
                sched,
                gm,
                buf,
                runInfos,
                sink,
                bn2_all_direct,
                tensor_dq_out4d,
                tensor_dq_ws,
                tensor_dq_ws_c0,
            )
        else:
            run_vector_deter(constInfo, sched, gm, buf, runInfos, sink)
    if not bn2_all_direct and not (bn2_post_pipelined and sink == 0):
        pl.system.sync_all()
    with pl.section_vector():
        dqRowStartP = dqRowStart
        dqRowEndP = dqRowEnd
        dkvRowStartP = dkvRowStart
        dkvRowEndP = dkvRowEnd
        if layout == 1 and constInfo.tndVariable == 1:
            dqRowsT = constInfo.t1Size * n1Size
            dkvRowsT = constInfo.t2Size * constInfo.n2Size
            dqRowStartP = dqRowsT * cBlockIdx // coreNum
            dqRowEndP = dqRowsT * (cBlockIdx + 1) // coreNum
            dkvRowStartP = dkvRowsT * cBlockIdx // coreNum
            dkvRowEndP = dkvRowsT * (cBlockIdx + 1) // coreNum
        post_f32 = make_post_f32_buffer()
        post_f16 = make_post_f16_buffer()
        if not bn2_all_direct and not bn2_post_pipelined:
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
                sp0f = make_split_c0_f32()
                sp1f = make_split_c1_f32()
                sp0h = make_split_c0_f16()
                sp1h = make_split_c1_f16()
                process_post_dq_split(
                    constInfo,
                    tensor_dq_ws_c0,
                    tensor_dq_ws_c1,
                    tensor_dq_out4d,
                    sp0f,
                    sp1f,
                    sp0h,
                    sp1h,
                    constInfo.scaleValue,
                    cBlockIdx,
                    coreNum,
                )
            else:
                process_post(
                    tensor_dq_ws_flat,
                    tensor_dq_out,
                    post_f32,
                    post_f16,
                    constInfo.scaleValue,
                    dqRowStartP * dQ,
                    (dqRowEndP - dqRowStartP) * dQ,
                )
            process_post(
                tensor_dk_ws_flat,
                tensor_dk_out,
                post_f32,
                post_f16,
                constInfo.scaleValue,
                dkvRowStartP * dQ,
                (dkvRowEndP - dkvRowStartP) * dQ,
            )
        if not dv_direct and not bn2_post_pipelined:
            process_post(
                tensor_dv_ws_flat,
                tensor_dv_out,
                post_f32,
                post_f16,
                1.0,
                dkvRowStartP * dV,
                (dkvRowEndP - dkvRowStartP) * dV,
            )
        if sink == 1:
            # 每个核只归约自己负责的 head 列段，列内仍按 slot 升序累加，
            # 结果与单核串行归约逐位一致；避免小 case 的 sink 收尾只压在 0 核。
            sink_red_ub = make_sink_red_post_ub(v1w)
            sink_row_ub = make_sink_row_post_ub(v1w)
            process_sink_reduce(
                constInfo,
                tensor_dsink_ws,
                tensor_dsink_out,
                sink_red_ub.current(),
                sink_row_ub.current(),
                constInfo.aivCount,
                cBlockIdx,
                coreNum,
            )
