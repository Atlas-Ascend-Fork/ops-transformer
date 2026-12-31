# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""FAG kernel 的公共定义。

这里只放**跨 cube / vector / schedule 三侧共享**的东西：基本块尺寸、D 轴分块
策略表、NZ 分形常量、CV 跨核同步 flag，以及两个贯穿全流程的结构体
``FagConstInfo`` / ``FagRunInfo``。

不要往这里放地址(见 :mod:`fag_mem`)或任何带 ``pl.load`` / ``pl.matmul`` 的
计算(见 :mod:`fag_block_cube` / :mod:`fag_block_vec`)。
"""

import pypto_pro.language as pl


# ---- 基本块尺寸 ----
CUBE_BASEM = 256  # metadata task height
CUBE_BASEN = 128  # s2 对齐 128
# D 的分配宽度。这不是普通常量，而是 tilingkey 字段 d_align 的取值之一 ——
# 见 FlashAttnGradTilingKey.d_align 与下方 D_CHUNKS 的说明。
# 需要按档变化的站点一律用 d_align(tilingkey 字段，trace 期常量)；这个名字只
# 在「明确指 128 这一档」时用，例如 fag_mem 里 BN2 复用的那张图。
HEAD_DIM_ALIGN = 128  # D 对齐 128 档
BLOCK_ELEMS_F16 = 16

# D 分档表。64/128/192/256 四档整头常驻 L1，Cube 的 K/N 微块按 128 列切；
# 768 档覆盖 256 < D <= 768，整头进不了 512KB L1，物理窗宽固定 D_WIN=256，
# 由 fag_block_cube 在运行期按窗重装（口径同老 arch92 的 !IS_TSCM_FULL_LOAD）。
# 768 档的窗内切分是运行期算的（窗数 ceil(D/D_WIN)、窗内块数 ceil(winW/D_STEP)），
# 下面 OFF0/W0/OFF1/W1 只描述它的第 0 窗，供静态查表的站点取值。
D_NCHUNKS = {64: 1, 128: 1, 192: 2, 256: 2, 768: 6}
D_CHUNK_OFF0 = {64: 0, 128: 0, 192: 0, 256: 0, 768: 0}
D_CHUNK_W0 = {64: 128, 128: 128, 192: 128, 256: 128, 768: 128}
D_CHUNK_OFF1 = {64: 0, 128: 0, 192: 128, 256: 128, 768: 128}
D_CHUNK_W1 = {64: 0, 128: 0, 192: 64, 256: 128, 768: 128}
D_CHUNK_MAXW = {64: 128, 128: 128, 192: 128, 256: 128, 768: 128}
# 64 档物理宽对齐 native A6(dAlign=64)：Q/dO/K/V 的 L1 行宽取 64，GM->L1
# 按物理行宽传输，128 宽对 D=32/64 是 2x/4x 字节浪费。L0 微块用同址窄别名
# (fag_buffers.make_l0a_narrow 等)承接 64 宽维的 move。
# 768 档物理宽仍是 256：L1 只驻留一个窗，其余按窗重装。
D_PHYS_W = {64: 64, 128: 128, 192: 192, 256: 256, 768: 256}

# 768 档的窗几何：D_WIN 是 L1 一次能驻留的列数，D_STEP 是窗内 L0 微块列宽。
# 二者与老 arch92 的 l1LoopSize(256) / l0BaseN(128) 一一对应。
# 窗数 = (D + D_WIN - 1) // D_WIN，块数 = (D + D_STEP - 1) // D_STEP，
# 都在 fag_block_cube 里按运行期 D 现算，不额外建表。
D_WIN = 256
D_STEP = 128
# 整头常驻 L1 的 D 上限；超过就走 D_WIN 按窗重装。
D_FULL_LOAD_MAX = 256

# (192,192)/(256,256) 仅 dV 驻留档（2x64K 共享环 + dV 专属段）总开关。
# 置 0 回退默认 4 槽共享环（HEAD 布局），仅作问题定位用；正式构建保持 1。
L0C_DVRES_EQ_ENABLE = 1

CV_CORE_RATIO = 1
VECTOR_BASEM = 64  # one AIV processes up to four stripes per task
VECTOR_BASEN = CUBE_BASEN

# 单个 VF 寄存器的 fp32 / 16-bit(fp16/bf16) lane 数
VF_LANES = 64
VF_LANES_F16 = 128  # fp16/bf16 同宽，256B 寄存器各 128 lane
# 压缩 mask 边长 2048，minValue = 0xFF7FFFFF
ATTEN_MASK_COMPRESS = 2048
ATTEN_MASK_MIN = -3.4028234663852886e38

# 兼容测试脚本导出的别名
TILE_M = CUBE_BASEM
TILE_N = CUBE_BASEN
TILE_D = HEAD_DIM_ALIGN


# ---- NZ 分形排布常量 ----
# v3/v4 的融合 VF 直接以 NZ 写出，随后 insert 进 CV 共享 L1；
# 搬运在 fag_block_vec.copy_ub2l1，这里只放几何。
# NZ 分形：16-bit(fp16/bf16) 的 C0 = 16 元素 = 32B(一个 DataBlock)
FRACTAL_C0 = 16
UB_BLOCK_BYTES = 32
# 一个分形列占 VECTOR_BASEM*C0 个 16-bit = (64*16)*2/32 = 64 个 32B block，
# 末尾 +1 垫一个 block 错开 bank：
#   blockStride = (srcM * blockN) * sizeof(T1) / blockSize + 1
NZP_BLOCK_STRIDE = (VECTOR_BASEM * FRACTAL_C0) * 2 // UB_BLOCK_BYTES + 1  # 65
NZP_REPEAT_STRIDE = 1
NZP_ROWS = VECTOR_BASEM + 1  # 65

# Cross-core event IDs match the old arch92 non-deterministic kernel.
QKDXV_RES_READY = [0, 1, 2]
QKDXV_RES_RELEASE = [3, 4, 5]
DS_READY = 8
POUT_READY = 9
DS_RELEASE = 10
POUT_RELEASE = 11
ALL_DONE = 12
# BN2流水post：cube在MM345(prev)的FIX TSTORE后 set vector post在
# MTE2管线上 wait
WS_READY = 13
# D192/Dv128 dQ 两跳槽交接（norm 档专用）：cube fix 前等 RELEASE（首个由
# vector 启动时预置配对）、fix 后置 READY；vector 逐行 wait READY→排空→
# set RELEASE，与 cube 的 fix 严格 1:1 FIFO 配对。14/15 只在 GS template0
# 的 norm/deter 域使用，与 BN2 template1 的 WS_DQ_READY/WS_DK_READY 互斥。
DQ_STAGE_READY = 14
DQ_STAGE_RELEASE = 15
UB_BUF_NUM = 3
PRELOAD_TIMES = 2
# 确定性档的跨核 token（INTER_BLOCK）。dq 与 dk 共用一把、dv 单独一把：
# 两者以 DS_RELEASE / POUT_RELEASE 为界，正好是主循环里 MM345 的两段。
SYNC_DQ_DETER_FIX_FLAG = 6
SYNC_DV_DETER_FIX_FLAG = 7
# BN2 per-core ws handshake
# event ids 6/7 are reused only in the mutually exclusive deter==0
# domain; 13 reuses WS_READY
WS_DQ_FREE = SYNC_DQ_DETER_FIX_FLAG
WS_DV_READY = SYNC_DV_DETER_FIX_FLAG
WS_DQ_READY = 14
WS_DK_READY = 15
WS_DKV_FREE = WS_READY


# ==================================================================
#  SetConstInfo
# ==================================================================
def set_const_info(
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
    tmpl,
    isBn2Multi,
    bn2NeedZero,
    maskMode,
    dAlign,
):
    s1Size = tiling.s1
    s2Size = tiling.s2
    # Non-variable TND keeps the Phase-1 BSND view; variable TND moves to the
    # packed [1,T,N,D] view and the per-batch cursor.
    t1Size = tiling.b * tiling.s1
    t2Size = tiling.b * tiling.s2
    viewD0Q = tiling.viewD0Q
    viewD0KV = tiling.viewD0KV
    s1ViewSize = tiling.s1
    s2ViewSize = tiling.s2
    tndVariable = 0
    # 1 iff every batch has both a non-empty Q and KV prefix (variable TND reads
    # the real flag from metadata below). TND single-writer dK/dV/dQ fast paths
    # skip the fp32 workspace zero fill, so they must know no batch is pruned.
    allNonEmpty = pl.astype(1, pl.DT_INT64)
    if layout == 1:
        t1Size = pl.astype(pl.getval(cu_q_tensor, tiling.b), pl.DT_INT64)
        t2Size = pl.astype(pl.getval(cu_kv_tensor, tiling.b), pl.DT_INT64)
        s1Max = tiling.s1
        s2Max = tiling.s2
        if (
            t1Size != tiling.b * tiling.s1
            or t2Size != tiling.b * tiling.s2
            or tiling.sequsedQOptional == 1
            or tiling.sequsedKvOptional == 1
        ):
            tndVariable = 1
            viewD0Q = 1
            viewD0KV = 1
            s1ViewSize = t1Size
            s2ViewSize = t2Size
            # The AICPU split builder already walked the cu offsets; the true
            # per-batch maxesand the "no empty batch" flag ride in the metadata
            # instead of a dependent on-device B-scan (~14us per batch step).
            s1Max = s1maxMeta
            s2Max = s2maxMeta
            allNonEmpty = allNonEmptyMeta
        s1Size = s1Max
        s2Size = s2Max
    s1Outer = (s1Size + CUBE_BASEM - 1) // CUBE_BASEM
    s2Outer = (s2Size + CUBE_BASEN - 1) // CUBE_BASEN
    # Single-writer dK/dV fast path (aligned with AscendC's dense MHA overwrite
    # / "isDkResident" idea): dense (mask0), MHA (g==1), one S1 block, no
    # seqused. Every (b,n2,s2o) task then owns its dK/dV rows exactly once, so
    # the final store can overwrite instead of atomicAdd and the fp32 workspace
    # needs no zero fill. This also holds for TND (layout==1): the TND workspace
    # is token-major and every (token,n2) row is produced by exactly one task
    # when g==1 and s1Outer==1, so skipping the zero fill is still safe.
    one_g = 1 - pl.min(pl.max(tiling.gSize - 1, 0), 1)
    one_s1 = 1 - pl.min(pl.max(s1Outer - 1, 0), 1)
    no_used_q = 1 - pl.min(pl.max(tiling.sequsedQOptional, 0), 1)
    no_used_kv = 1 - pl.min(pl.max(tiling.sequsedKvOptional, 0), 1)
    no_mask = 1 - pl.min(pl.max(tiling.maskMode, 0), 1)
    # Keep the deterministic TND byte-identical to before: the old code never
    # used these single-writer fast paths on layout==1. Restrict the TND
    # extension to the non-deterministic kernel (deter==0); layout==0 is
    # unchanged for both modes.
    tndOk = 1 if layout == 0 else (allNonEmpty if deter == 0 else 0)
    directDkv = one_g * one_s1 * no_used_q * no_used_kv * no_mask * tndOk
    # Single-writer dQ fast path (same idea as directDkv, but the reduction axis
    # is S2): when S2 fits one 128-column block (s2Outer==1), a dQ element
    # (b, head, s1 row, d) is produced by exactly one task, so the fp32
    # workspace store can overwrite instead of atomicAdd. For dense mask0 with
    # no seqused every row is written, so the dQ zero-fill is removable too;
    # masked/seqused variants keep the zero fill (to clear skipped rows) but
    # still drop the atomic. Works for BSND and TND alike: the token-major TND
    # dQ view already uses the same strides for store and post-cast, and with
    # s2Outer==1 each (token,head) is written once.
    singleWriterDq = 1 - pl.min(pl.max(s2Outer - 1, 0), 1)
    denseDq = 1 - pl.min(pl.max(tiling.maskMode, 0), 1)
    no_used_q_dq = 1 - pl.min(pl.max(tiling.sequsedQOptional, 0), 1)
    no_used_kv_dq = 1 - pl.min(pl.max(tiling.sequsedKvOptional, 0), 1)
    dqSingleWriter = singleWriterDq
    directDq = dqSingleWriter * denseDq * no_used_q_dq * no_used_kv_dq * tndOk
    # BN2/BN2MultiBlk fast path
    bn2Multi = 1 if (tmpl == 1 and isBn2Multi == 1) else 0
    bn2NoZero = 1 if (tmpl == 1 and bn2NeedZero == 0) else 0
    bn2NoZeroDkv = 1 if (bn2NoZero == 1 and (maskMode == 0 or bn2Multi == 1)) else 0
    bn2NoZeroDq = 1 if (bn2NoZero == 1 and maskMode == 0) else 0
    smallD = 1 if dAlign <= 128 else 0
    dkvOneWrite = smallD + one_s1 - smallD * one_s1
    bn2DkvOneWrite = bn2NoZeroDkv * dkvOneWrite
    directDkv = directDkv + bn2DkvOneWrite - directDkv * bn2DkvOneWrite
    directDq = directDq + bn2NoZeroDq - directDq * bn2NoZeroDq
    bn2DqFirstWrite = bn2NoZeroDq * (1 - dqSingleWriter)
    bn2DkvFirstWrite = (
        bn2NoZero
        * (1 if maskMode == 0 else 0)
        * (1 - dkvOneWrite)
        * (1 if layout == 0 else 0)
    )
    # dQ plane-owned fast path (BSND dense non-deter): grid order is
    # b -> n2 -> g -> s2o -> s1o, so all s2o tasks of one (b,n2,g) plane are
    # contiguous. When planes divide coreNum evenly, every core owns complete
    # planes and runs s2o=0 (overwrite) before s2o>0 (AtomicAdd) on the same
    # rows; pre-zero of the dQ workspace can then be skipped.
    if layout == 0 and deter == 0:
        dqPlanes = tiling.b * tiling.n2 * tiling.gSize
        planeRem = dqPlanes % coreNum
        planeAligned = 1 - pl.min(pl.max(planeRem, 0), 1)
        planeOwned = (
            denseDq * no_used_q_dq * no_used_kv_dq * (1 - dqSingleWriter) * planeAligned
        )
        directDq = directDq + planeOwned - directDq * planeOwned
        bn2DqFirstWrite = bn2DqFirstWrite + planeOwned - bn2DqFirstWrite * planeOwned
    return pl.struct(
        "FagConstInfo",
        bSize=tiling.b,
        n2Size=tiling.n2,
        s1Size=s1Size,
        s2Size=s2Size,
        t1Size=t1Size,
        t2Size=t2Size,
        s1ViewSize=s1ViewSize,
        s2ViewSize=s2ViewSize,
        tndVariable=tndVariable,
        dSize=tiling.d,
        # V/dO/attn_out/dv 的 head 维。Host 要求 Dv == D，唯一例外 D=192/Dv=128。
        # Dv 是纯运行期数值：cube 侧 tile 一律按 d_align 分配，Dv 只决定填多少列；
        # vector 侧才按 dv_align 选档（见 fag_kernel.py 的 v1w）。
        dvSize=tiling.dv,
        dAlign=(tiling.d + BLOCK_ELEMS_F16 - 1) // BLOCK_ELEMS_F16 * BLOCK_ELEMS_F16,
        dEvenSize=(tiling.d + 1) // 2,
        dOddSize=tiling.d // 2,
        dvEvenSize=(tiling.dv + 1) // 2,
        dvOddSize=tiling.dv // 2,
        scaleValue=tiling.scaleValue,
        keepProb=tiling.keepProb,
        hasDrop=pl.astype(tiling.keepProbUint8 < 255, pl.DT_INT64),
        keepProbU8=tiling.keepProbUint8,
        seedOpt=tiling.seedTensorOptional,
        offsetOpt=tiling.offsetTensorOptional,
        s1Outer=s1Outer,
        s2Outer=s2Outer,
        s1CvTail=s1Size - (s1Outer - 1) * CUBE_BASEM,
        s2CvTail=s2Size - (s2Outer - 1) * CUBE_BASEN,
        # BSND: [B,S,N,D] 的行距
        n2D=tiling.n2 * tiling.d,
        s1oS2o=s1Outer * s2Outer,
        # 块网格为 b -> n2 -> g -> s2o -> s1o（g 在 n2 之内、s2o 之外）。
        # 下面三个常量是对应层级的块数：
        #   s1oS2o     : 一个 (b,n2,g) 内的块数
        #   gS1oS2o    : 一个 (b,n2)   内的块数
        #   n2GS1oS2o  : 一个 b        内的块数
        gS1oS2o=tiling.gSize * s1Outer * s2Outer,
        n2GS1oS2o=tiling.n2 * tiling.gSize * s1Outer * s2Outer,
        totalBlockNum=tiling.b * tiling.n2 * tiling.gSize * s1Outer * s2Outer,
        gSize=tiling.gSize,
        coreNum=coreNum,
        # 布局视图参数(BSND/BNSD 统一四维视图)，见 FlashAttnGradTilingData 注释。
        # Q 侧 n1=n2*G 个 head，KV 侧 n2 个，故两套。
        viewD0Q=viewD0Q,
        viewD2Q=tiling.viewD2Q,
        coefB0Q=tiling.coefB0Q,
        viewD0KV=viewD0KV,
        viewD2KV=tiling.viewD2KV,
        coefB0KV=tiling.coefB0KV,
        coefN0=tiling.coefN0,
        coefN2=tiling.coefN2,
        maskMode=tiling.maskMode,
        winLeft=tiling.winLeft,
        winRight=tiling.winRight,
        sparseType=tiling.sparseType,
        s1Token=tiling.s1Token,
        s2Token=tiling.s2Token,
        sequsedQOptional=tiling.sequsedQOptional,
        sequsedKvOptional=tiling.sequsedKvOptional,
        directDkv=directDkv,
        # dQ: single writer (overwrite) and dense (skip workspace zero).
        dqSingleWriter=dqSingleWriter,
        directDq=directDq,
        bn2DqFirstWrite=bn2DqFirstWrite,
        bn2DkvFirstWrite=bn2DkvFirstWrite,
        totalPerBatchNum=tiling.totalPerBatchNum,
        bandP=(pl.max(tiling.s1Token, 0) + CUBE_BASEM - 1) // CUBE_BASEM,
        bandQ=(pl.max(tiling.s2Token, 0) + CUBE_BASEN - 1) // CUBE_BASEN,
        n1Size=tiling.n2 * tiling.gSize,
        # sinkOptional=tiling.sinkOptional,
        aivCount=coreNum * CV_CORE_RATIO,
    )


def make_run_infos():
    return pl.struct_array(
        3,  # 统一 3 槽:cube 侧 3 槽前瞻(pre/cur/next),vector/deter 侧只用槽 0/1;parser 要求字面量整数
        "FagRunInfo",
        boIdx=0,
        n2oIdx=0,
        s1oIdx=0,
        s2oIdx=0,
        s1RealSize=0,
        s2RealSize=0,
        s2RealSizeP8=0,
        halfS1RealSize=0,
        queryOffset=0,
        keyOffset=0,
        queryOffsetLocal=0,
        goIdx=0,
        idx0Q=0,
        idx2Q=0,
        idx0KV=0,
        idx2KV=0,
        loadBase=0,
        rowShift=0,
        tokenBaseQ=0,
        tokenBaseKV=0,
        batchS1Len=0,
        batchS2Len=0,
        keyOffsetLocal=0,
        loadKV=0,
        dkvAcc=0,
        flushDkv=0,
        # D=256 档 MM3: 单 K 槽刚被本 task 的 MM12(stripe 0) 装过,
        # 若与上一 task 的 KV 块相同(kReuse==1)则 MM3 免重装。
        kReuse=0,
        directDkv=0,
        readyRound=0,
        gIdx=0,
        dqFirst=1,
        dqLast=1,
        dkvFirst=1,
    )
