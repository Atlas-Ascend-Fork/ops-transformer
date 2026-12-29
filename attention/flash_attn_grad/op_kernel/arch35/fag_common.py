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

不要往这里放地址(见 :mod:`memory.fag_mem`)或任何带 ``pl.load`` / ``pl.matmul`` 的
计算(见 :mod:`compute.fag_block_cube` / :mod:`compute.fag_block_vec`)。
"""

import pypto_pro.language as pl
from fag_tiling import Tmpl

from fag_colsplit import ceil_div_signed, col_prefix_body

# Metadata reader offsets shared by scheduling and Vector writeback.
# Keep values aligned with flash_attn_grad_metadata_split.h; the optional
# TND tail is sized by Host metadataWordCount.
META_HEAD_FAG_START_INDEX = 7
META_FAG_BLOCK_STARTS_OFFSET = 8
META_FAG_BLOCK_ENDS_OFFSET = 44
META_FAG_PRE_AIV_NUM = 121
META_FAG_DQ_ROWS = 122
META_FAG_DKV_ROWS = 123
META_FAG_DQ_ROW_STARTS = 124
META_FAG_DQ_ROW_ENDS = 196
META_FAG_DKV_ROW_STARTS = 268
META_FAG_DKV_ROW_ENDS = 340
META_FAG_AIV_LIST_NUM = 72

# ---- 基本块尺寸 ----
CUBE_BASEM = 128  # s1 对齐 128
CUBE_BASEN = 128  # s2 对齐 128
# D 的分配宽度。这不是普通常量，而是 tilingkey 字段 d_align 的取值之一 ——
# 见 FlashAttnGradTilingKey.d_align 与下方 D_CHUNKS 的说明。
# 需要按档变化的站点一律用 d_align(tilingkey 字段，trace 期常量)；这个名字只
# 在「明确指 128 这一档」时用，例如 fag_mem 里 BN2 复用的那张图。
HEAD_DIM_ALIGN = 128  # D 对齐 128 档
BLOCK_ELEMS_F16 = 16

# sfmg 前移 sp 缓冲的窗口规格（fag_mem 分配 / fag_buffers 视图 / process_presfmg
# 枚举三方同口径）。zt 缩到 32KB 后，窗口由 [0x11000,0x21000) 扩到
# [0x9000,0x40000)=220KB：分时复用 mm1 次槽、mm2_res 与主图
# （y/dy/nzp/sfmg/lse/cast/l0c_load_ub），pre 与主循环由 sync_all 隔开。
# 四个槽（sp_y×2 + sp_dy×2）全双，sp_out 另占 2×rows×4B，行数按下式取 8 的
# 倍数（sp_out DN tile 的 32B 对齐）：
#   rows ≤ (220KB - 2*rows*4B) / (4 * SP_WORK_W * 2B)
#   128 → 216 行、192 → 144 行、256/768 → 104 行。
# SP_ROWS/SP_WORK_W 保留外层窗口与原内存预算；Dv>256 的实际规约微块
# 在 pre 使用最多 32×768、inline 使用 8×768，输出仍写同一扁平窗口。
# sp 的 mutex 号复用主图 tile 的号（见 fag_mem），让“pre 最后一次 store →
# 主循环首次 load”有显式依赖；主图 tile 在 pre 阶段全部不活跃，故地址可复用。
SP_ROWS = {128: 216, 192: 144, 256: 104, 768: 104, 512: 104}
SP_WORK_W = {128: 128, 192: 192, 256: 256, 768: 256, 512: 256}

# ---- 每档的 D 轴分块表 ----
# D<=128 只有一块，展开后就是一次完整的 matmul，不产生分块开销。
# D=192 切成等宽两块 96+96 而非 128+64：实测(bench_dsplit.py/bench_dsplit_n.py，
# 双点斜率法 + 5 次中位数，单位 us/次完整 D 遍历)
#     方案            MM2(D 在 K 轴)   dQ/dK(D 在 N 轴)
#     96+96  (DB)         0.466            0.738
#     128+64 (DB)         0.549 (+15.2%)   0.818 (+9.8%)
#     192 单发(无 DB)      0.781            1.123
# 两段等宽时 mac 与 MTE1 的节拍整齐；128+64 的第二段只有一半宽，盖不住前段。
# 分块的首要目的是保住 L0A/L0B 双缓冲：[128,96]16-bit=24KB，x2=48KB<=64KB。
# 若直接按 192 单发，L0 tile 变 48KB，双缓冲放不下 —— 那是之前 319->184us
# 的最大一项优化。96=6*16 满足 16-bit 的 C0=16 分形对齐。
#
# 表拆成几个**平铺的标量表**而不是一个嵌套元组表：把 tuple-of-tuples 赋给
# 局部变量(哪怕只是 `chunks = TABLE[d_align]` 之后再下标取)会让 codegen 报
# "Array tuple assignment ... has elements without a C++ name"。
D_NCHUNKS = {64: 1, 128: 1, 192: 2, 256: 2, 768: 6, 512: 4}
D_CHUNK_OFF0 = {64: 0, 128: 0, 192: 0, 256: 0, 768: 0, 512: 0}
D_CHUNK_W0 = {64: 64, 128: 128, 192: 96, 256: 128, 768: 128, 512: 128}
D_CHUNK_OFF1 = {64: 0, 128: 0, 192: 96, 256: 128, 768: 128, 512: 128}
D_CHUNK_W1 = {64: 0, 128: 0, 192: 96, 256: 128, 768: 128, 512: 128}
# L0A/L0B/L0C 按最宽的一块声明，足以装下任一块
D_CHUNK_MAXW = {64: 64, 128: 128, 192: 96, 256: 128, 768: 128, 512: 128}

# Cube L1/L0 物理宽钉在 128（d_align=64 只是 tilingkey 分档，Acc/L1 仍按
# 128 开）。pre/post 已改成 1D 元素切，不再用列宽表。V1 列宽见 v1w。
# 768 档物理宽仍 256：整头 768 进 L1 会超 512KB，按窗重载（docs/D256设计.md）。
# 64 档仍是 128 ，受 pypto 前端约束
D_PHYS_W = {64: 128, 128: 128, 192: 192, 256: 256, 768: 256, 512: 256}

# ---- D 轴分块几何 ----
# cube 侧按这套几何写 workspace，vector 侧从 workspace 读回 cast 必须用同一套，
# 否则列偏移/有效宽度对不上。故放在公共层，cube/vec 都只消费、不各自持有一份。
# 768 档：物理窗 256、窗内 128+128。
D768_STEP = 128
D768_PHYS = 256


def _chunk_step(resource_bn2s2=False):
    return (
        D768_STEP
        if d_align >= 512
        else (D_CHUNK_W0_bn2s2[d_align] if resource_bn2s2 else D_CHUNK_W0[d_align])
    )


def _chunk_off(i, resource_bn2s2=False):
    return i * _chunk_step(resource_bn2s2)


def _chunk_local(i, resource_bn2s2=False):
    return (i % 2) * D768_STEP if d_align >= 512 else _chunk_off(i, resource_bn2s2)


def _chunk_win(i):
    return (i // 2) * D768_PHYS if d_align >= 512 else 0


def _chunk_valid_d(dimSize, i, resource_bn2s2=False):
    """第 i 块沿 D/Dv 的有效列数：按真实 dim 截断，空块为 0。"""
    return pl.max(
        pl.min(_chunk_step(resource_bn2s2), dimSize - _chunk_off(i, resource_bn2s2)), 0
    )


def dv_chunk_valid(constInfo, chunkIdx, resource_bn2s2=False):
    return _chunk_valid_d(constInfo.dvSize, chunkIdx, resource_bn2s2)


# ---- 公开的 D 分块几何（cube 写 / vector 读，口径必须一致）----


def chunk_off(chunkIdx, resource_bn2s2=False):
    return _chunk_off(chunkIdx, resource_bn2s2)


def chunk_local(chunkIdx, resource_bn2s2=False):
    """768 档的窗内偏移（L1 按 256 物理窗重载用）；其余档等于全局偏移。"""
    return _chunk_local(chunkIdx, resource_bn2s2)


def chunk_win(chunkIdx):
    """768 档的物理窗基址；其余档恒为 0。"""
    return _chunk_win(chunkIdx)


def chunk_valid_d(dimSize, chunkIdx, resource_bn2s2=False):
    return _chunk_valid_d(dimSize, chunkIdx, resource_bn2s2)


CV_CORE_RATIO = 2
VECTOR_BASEM = CUBE_BASEM // CV_CORE_RATIO  # 64，每个 vector 子核处理半个 S1
VECTOR_BASEN = CUBE_BASEN

# 单个 VF 寄存器的 fp32 / 16-bit(fp16/bf16) lane 数
VF_LANES = 64
VF_LANES_F16 = 128  # fp16/bf16 同宽，256B 寄存器各 128 lane
# 压缩 mask 边长 2048，minValue = 0xFF7FFFFF
# dsink 槽位按 [aiv][headQ] 分 128 列一块（chunk-major）排布，收尾归约才能
# 用 2D tile 一次 load 多行：同 chunk 下相邻 AIV 的行间距恰为 VECTOR_BASEN。
SINK_REDUCE_BATCH = 4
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

# ---- cross core sync flags ----
SYNC_C1_TO_V2_FLAG = [0, 1]  # mm1(dO@V^T) 结果就绪，按 taskId&1 ping-pong
SYNC_C2_TO_V2_FLAG = [2, 3]  # mm2(Q@K^T)  结果就绪，按 taskId&1 ping-pong
SYNC_V3_TO_C3_FLAG = 4  # dS 已由 UB 落入 L1，dq/dk 可以开算
SYNC_V4_TO_C5_FLAG = 5  # P  已由 UB 落入 L1，dv 可以开算
SYNC_C4_TO_V3_FLAG = 8  # 反向：dqk 已读完 dS L1，vector 可覆写
SYNC_C5_TO_V4_FLAG = 9  # 反向：dv  已读完 P  L1，vector 可覆写
# 反向：vector 已读完 mm1/mm2 的 UB 槽位，cube 可以覆写。
# mm1/mm2 各只有 2 个槽位，
# 而 cube 领先 vector 两个 task，故 task N 要写的槽位正是 vector 刚读完
# 的 task N-2 那块，必须显式等这个 flag 才能覆写。
SYNC_V2_TO_C1_FLAG = [10, 11]
SYNC_V2_TO_C2_FLAG = [12, 13]
# BN2 1-ahead：mm3/mm4 的 fp32 fixpipe → 独立 Muls+Cast
SYNC_C3_TO_V5_FLAG = 6  # mm3 fp32 已进 mm1 UB，v5 可 Muls+Cast dQ
SYNC_C4_TO_V6_FLAG = 7  # mm4 fp32 已进 mm2 UB，v6 可 Muls+Cast dK
# cube 在下一轮 mm1/mm2 前等 v6 写完，避免覆写仍在用的 mm1/mm2 槽
SYNC_DETER_FIX_FLAG = 14
# newDeter template0 的三段 FIX token。事件 6/7 在 BN2 分支使用，
# 事件 14 也只在与 template0 编译期互斥的路径使用，因此可以安全复用。
SYNC_DQ_DETER_FIX_FLAG = 6
SYNC_DK_DETER_FIX_FLAG = 7
SYNC_DV_DETER_FIX_FLAG = 14

# Narrow GS normal P/dS L1 slot 1. Slot 0 retains flags 4/5/8/9.
# A5 INTRA_BLOCK expands the logical ID to id/id+16 for the two AIVs, so
# logical IDs must stay in 0..15. Reuse 6/7/14 from the compile-time-exclusive
# BN2/deterministic paths; 15 is otherwise unused in the normal main loop.
# pre/post sync_all is outside the main loop; its intra-block tokens and the
# main-loop tokens must be fully consumed before the next phase starts.
SYNC_V3_TO_C3_DB1_FLAG = 6
SYNC_V4_TO_C5_DB1_FLAG = 7
SYNC_C4_TO_V3_DB1_FLAG = 14
SYNC_C5_TO_V4_DB1_FLAG = 15

# preload3 保留三份 RunInfo。非 swizzle GS 使用上一任务/物理轮的后半计算，
# 同时预取下一有效任务的 Q/dO；swizzle 路径仍保留原有两轮延迟。
# 具体延迟由各流水决定，不能直接把槽位数当成计算延迟。
PRELOAD_TIMES = 3


def use_deter_tnd_d192_scores():
    # NEW_DETER MHA causal. Keep Dv192 out of the Dv128 manual mutex policy.
    return (
        template == Tmpl.BN2GS1S2
        and layout == 1
        and mask_mode == 3
        and swizzle == 0
        and d_align == 192
        and dv_align == 192
        and deter == 1
        and deter_family == 13
        and sink == 0
        and has_drop == 1
        and nz_out == 0
        and input_dtype == pl.DT_FP16
    )


def use_deter_sink_unitflag():
    # ASC ENABLE_UNITFLAG for TND GQA BAND and right-down causal sink.
    # The existing MAD/FIX pairs use the next valid KV target for flushDkv.
    return (
        template == Tmpl.BN2GS1S2
        and layout == 1
        and swizzle == 0
        and deter == 1
        and sink == 1
        and has_drop == 0
        and d_align == dv_align
        and (
            (
                mask_mode == 4
                and deter_family == 14
                and (
                    d_align == 128
                    or (nz_out == 0 and (d_align == 64 or d_align == 256))
                )
            )
            or (
                mask_mode == 3
                and nz_out == 0
                and (d_align == 128 or d_align == 256)
                and (
                    (deter_family == 16 and input_dtype == pl.DT_BF16)
                    or (deter_family == 19 and input_dtype == pl.DT_FP16)
                    or (
                        deter_family == 20
                        and (
                            (d_align == 128 and input_dtype == pl.DT_BF16)
                            or (d_align == 256 and input_dtype == pl.DT_FP16)
                        )
                    )
                )
            )
        )
    )


def use_deter_gqa_sink_scores():
    # NEW_DETER TND BAND/causal GS sink. NZ has been checked for FP16 only.
    return use_deter_sink_unitflag() and (nz_out == 0 or input_dtype == pl.DT_FP16)


def use_deter_gqa_dense_d256():
    # ASC NEW_DETER, dense TND GQA. Sequence lengths still select dV
    # residency at launch and the V2/V3 width on each actual tile.
    return (
        template == Tmpl.BN2GS1S2
        and layout == 1
        and deter == 1
        and deter_family == 14
        and mask_mode == 0
        and swizzle == 0
        and has_drop == 0
        and sink == 0
        and nz_out == 0
        and d_align == 256
        and dv_align == 256
        and input_dtype == pl.DT_FP16
    )


# ==================================================================
#  SetConstInfo
# ==================================================================
def set_const_info(tiling, coreNum, cu_q_tensor, cu_kv_tensor):
    """由 tiling、运行期核数与 cu_seqlens 视图推导初始化信息。

    coreNum 不在 tiling 里(TilingData 没有该字段)，改由调用方从
    pl.get_block_num() 取：这是 host SetBlockDim 启动的 cube 数，dense 下
    等于 metadata blockOuter。cube/vector 两侧同一口径，set/wait 才能配对。

    分核开关用 tilingkey 裸名 ``swizzle``，不要再写进本结构体：字段会
    被当成运行期值，``if constInfo.enableSwizzle`` 两路都编进同一份二进制。

    t1Size/t2Size 在此统一计算：TND 读取 cu_seqlens[B]，固定布局为 B*S，
    不读取可能为空的 cu_seqlens 输入。
    逻辑 s1Size/s2Size 始终保留 tiling 的最大序列长度；GM 视图长度单列，
    不影响分核、mask 坐标或 host 预留的 workspace 分段容量。
    """
    t1Size = tiling.b * tiling.s1
    t2Size = tiling.b * tiling.s2
    viewD0Q = tiling.viewD0Q
    viewD0KV = tiling.viewD0KV
    s1ViewSize = tiling.s1
    s2ViewSize = tiling.s2
    if layout == 1:
        t1Size = pl.astype(pl.getval(cu_q_tensor, tiling.b), pl.DT_INT64)
        t2Size = pl.astype(pl.getval(cu_kv_tensor, tiling.b), pl.DT_INT64)
        viewD0Q = 1
        viewD0KV = 1
        s1ViewSize = t1Size
        s2ViewSize = t2Size
    s1Outer = (tiling.s1 + CUBE_BASEM - 1) // CUBE_BASEM
    s2Outer = (tiling.s2 + CUBE_BASEN - 1) // CUBE_BASEN
    # mask3 的 s1Token 可能是 INT32_MAX + s1 - s2，这里不读它。
    # mask0 不走 packed 反查，列几何折叠成整矩形。
    if mask_mode == 0:
        colP = 0
        colQ = 0
        packedPerHead = s1Outer * s2Outer
    else:
        colQ = ceil_div_signed(tiling.s2Token, CUBE_BASEM)
        colQ = pl.min(colQ, s2Outer - 1)
        if mask_mode == 3:
            colP = s1Outer - 1
            colLastHi = s1Outer - 1
        else:
            colP = ceil_div_signed(tiling.s1Token, CUBE_BASEM)
            colP = pl.min(colP, s1Outer - 1)
            lc = ((tiling.s2 + 63) // 64) * 64
            colLastHi = pl.min(
                ceil_div_signed(lc + tiling.s1Token, CUBE_BASEM) - 1, s1Outer - 1
            )
        lastLo = pl.max(s2Outer - 1 - colQ, 0)
        packedPerHead = col_prefix_body(s1Outer, colP, colQ, s2Outer - 1) + pl.max(
            colLastHi - lastLo + 1, 0
        )
    singleKvDq = False
    if (
        template == Tmpl.BN2GS1S2
        and layout == 0
        and swizzle == 1
        and mask_mode == 4
        and d_align == 192
        and dv_align == 192
        and deter == 0
        and sink == 0
        and nz_out == 0
        and has_drop == 0
    ):
        # Every physical query row has exactly one KV tile, even if its input mask contains zeros.
        singleKvDq = (
            s2Outer == 1
            and packedPerHead == s1Outer
            and tiling.sequsedQOptional == 0
            and tiling.sequsedKvOptional == 0
            and tiling.s1Token >= tiling.s1 - 1
            and tiling.s2Token >= tiling.s2 - 1
        )
    # Normal GS uses the same maxValidBBLen as ASC's balanced valid-block split.
    # These are derived scalar fields, not additions to the public tiling ABI.
    normalMaxValidBlocks = (
        pl.astype(packedPerHead, pl.DT_INT64) * tiling.b * tiling.n2 * tiling.gSize
        + coreNum
        - 1
    ) // coreNum
    normalLengthLimit = 6
    if tiling.s1 >= 16384:
        normalLengthLimit = (tiling.s1 // 16384) * 8
    normalContinuousBlocks = pl.max(pl.min(normalMaxValidBlocks, normalLengthLimit), 1)
    if (
        template == Tmpl.BN2GS1S2
        and layout == 0
        and swizzle == 1
        and mask_mode == 3
        and d_align == 64
        and dv_align == 64
        and deter == 0
        and sink == 0
        and has_drop == 0
    ):
        if (
            s1Outer <= 2
            and s2Outer <= 2
            and tiling.d <= 16
            and tiling.dv <= 16
            and tiling.b * tiling.n2 >= coreNum
        ):
            # Own every query head of a KV head to keep its unaligned dK/dV updates on one core.
            normalContinuousBlocks = pl.max(packedPerHead * tiling.gSize, 1)
    # 0: contiguous; 1: dense; 2: paired causal; 3: paired causal with split tail.
    normalSwizzleKind = 0
    packDq128 = False
    wholeDkvOwner = False
    directDvOwner = False
    if (
        template == Tmpl.BN2GS1S2
        and layout == 0
        and swizzle == 1
        and mask_mode == 0
        and d_align == 128
        and dv_align == 128
        and deter == 0
        and sink == 0
        and nz_out == 0
        and has_drop == 0
    ):
        # A complete column reuses K/V and accumulates dK/dV locally. Rotate
        # Q rows across columns so neighboring cores update different dQ rows.
        columns = pl.astype(tiling.b, pl.DT_INT64) * tiling.n1 * s2Outer
        if (
            tiling.sequsedQOptional == 0
            and tiling.sequsedKvOptional == 0
            and s1Outer >= normalLengthLimit
            and s1Outer <= coreNum
            and columns >= coreNum
            and (columns % coreNum == 0 or columns >= 32 * coreNum)
        ):
            normalSwizzleKind = 1
            # All query rows of the KV column stay together. With one column
            # per core, each additional query head follows its predecessor.
            wholeDkvOwner = (
                (tiling.gSize == 1 or s2Outer == coreNum)
                and tiling.d % 8 == 0
                and tiling.dv % 8 == 0
            )
        # Long dense swizzle also assigns complete KV columns. With G=1
        # no other head contributes, so the last flush can overwrite dK/dV.
        # Ownership is independent of the 16-bit output type.
        if (
            tiling.sparseType == 0
            and tiling.gSize == 1
            and tiling.d == 128
            and tiling.dv == 128
            and tiling.s1 >= 32768
            and tiling.s2 >= 32768
            and tiling.s1 % CUBE_BASEM == 0
            and tiling.s2 % CUBE_BASEN == 0
            and tiling.sequsedQOptional == 0
            and tiling.sequsedKvOptional == 0
        ):
            wholeDkvOwner = True
            # A full, unmasked BSND MHA column has exactly one owner.
            # The last resident FP32 dV can be cast by FIX without a GM round trip.
            if (
                input_dtype == pl.DT_FP16
                and tiling.coefN2 == 1
                and tiling.s1 == tiling.s2
            ):
                directDvOwner = True
    if (
        template == Tmpl.BN2GS1S2
        and layout == 0
        and swizzle == 1
        and mask_mode == 0
        and d_align == 256
        and dv_align == 256
        and deter == 0
        and sink == 0
        and nz_out == 0
        and has_drop == 0
    ):
        # A whole KV column can reuse K/V and accumulate dV until its last row.
        columns = pl.astype(tiling.b, pl.DT_INT64) * tiling.n1 * s2Outer
        if (
            tiling.sequsedQOptional + tiling.sequsedKvOptional == 0
            and tiling.gSize == 1
            and (
                # Short BNSD MHA: assigning whole columns avoids repeatedly
                # loading KV and flushing partial dV on balanced FP16 grids.
                (
                    input_dtype == pl.DT_FP16
                    and tiling.coefN2 == 0
                    and tiling.d == 256
                    and tiling.dv == 256
                    and tiling.s1 == tiling.s2
                    and tiling.sparseType == 0
                    and s1Outer > 2 * normalContinuousBlocks
                    and s1Outer <= coreNum
                    and columns >= 32 * coreNum
                    and columns % coreNum == 0
                )
                or s1Outer == normalContinuousBlocks
                or (
                    s1Outer == 2 * normalContinuousBlocks
                    and s1Outer <= coreNum
                    and columns >= 32 * coreNum
                )
                # Keep complete columns on balanced square grids. With few
                # heads and multiple full S2 waves, each core can keep K/V
                # and the dV panels for a full S1 sweep. Diagonal rotation
                # then gives adjacent cores distinct dQ rows within a head.
                or (
                    input_dtype == pl.DT_BF16
                    and tiling.d == 256
                    and tiling.dv == 256
                    and tiling.s1 == tiling.s2
                    and s1Outer > 2 * normalContinuousBlocks
                    and columns % coreNum == 0
                    and (
                        (
                            (s1Outer == coreNum or 2 * s1Outer == coreNum)
                            and columns <= 32 * coreNum
                        )
                        or (
                            s2Outer > coreNum
                            and s2Outer % coreNum == 0
                            and tiling.b * tiling.n1 <= coreNum
                        )
                    )
                )
            )
            and s1Outer > 1
            and s2Outer > 1
            and tiling.s1 % CUBE_BASEM == 0
            and tiling.s2 % CUBE_BASEN == 0
        ):
            normalSwizzleKind = 1
        # Full BSND MHA columns have one dV writer. Keep dK atomic: it is
        # streamed in D panels, unlike the two resident FP32 dV panels.
        # A partial final wave adds less than 1/64 relative load imbalance.
        if (
            input_dtype == pl.DT_BF16
            and tiling.coefN2 == 1
            and tiling.gSize == 1
            and tiling.sparseType == 0
            and tiling.d == 256
            and tiling.dv == 256
            and tiling.s1 == tiling.s2
            and tiling.s1 % CUBE_BASEM == 0
            and tiling.sequsedQOptional + tiling.sequsedKvOptional == 0
            and s2Outer >= 2 * coreNum
            and tiling.s1 >= 4096
            and columns >= 64 * coreNum
            and (
                tiling.b * tiling.n1 <= coreNum
                # Balanced multi-wave MHA: every core owns complete KV columns.
                # Retain the full dV on chip even for more heads than cores.
                or (s2Outer >= 4 * coreNum and s2Outer % coreNum == 0)
            )
        ):
            normalSwizzleKind = 1
            directDvOwner = True
    # Keep whole S2 columns together on balanced, dense MHA grids.
    # All S1 rows of a column retain K/V. No direct-ownership shortcut:
    # the original atomic stores and zero-initialization remain in force.
    if (
        template == Tmpl.BN2GS1S2
        and layout == 0
        and swizzle == 1
        and mask_mode == 0
        and deter == 0
        and has_drop == 0
        and nz_out == 0
        and (
            (
                input_dtype == pl.DT_FP16
                and d_align == 256
                and dv_align == 256
                and sink == 0
            )
            or (
                input_dtype == pl.DT_BF16
                and d_align == 128
                and dv_align == 128
                and sink == 1
            )
        )
    ):
        denseCols = pl.astype(tiling.b, pl.DT_INT64) * tiling.n1 * s2Outer
        if (
            tiling.sparseType == 0
            and tiling.coefN2 == 1
            and tiling.gSize == 1
            and tiling.sequsedQOptional + tiling.sequsedKvOptional == 0
            and tiling.s1 == tiling.s2
            and tiling.d == tiling.dv
            and tiling.d % 8 == 0
            and s1Outer > normalContinuousBlocks
            and s1Outer <= 2 * normalContinuousBlocks
            and denseCols >= 32 * coreNum
            and denseCols % coreNum == 0
            and (sink == 1 or tiling.s1 % CUBE_BASEM == 0)
        ):
            normalSwizzleKind = 1
    if layout == 0 and deter == 0:
        if tiling.sparseType == 0 and tiling.s1 >= 32768 and tiling.s2 >= 32768:
            normalSwizzleKind = 1
        if mask_mode == 4:
            if (
                tiling.s1Token >= tiling.s1
                and tiling.s2Token >= tiling.s2
                and tiling.s1 >= 32768
                and tiling.s2 >= 32768
            ):
                normalSwizzleKind = 1
        if tiling.sparseType == 1 and tiling.s1 == tiling.s2 and tiling.s1 >= 32768:
            normalSwizzleKind = 2
            if (
                template == Tmpl.BN2GS1S2
                and swizzle == 1
                and mask_mode == 3
                and d_align == 128
                and dv_align == 128
                and input_dtype == pl.DT_BF16
                and sink == 0
                and has_drop == 0
                and nz_out == 0
            ):
                # Even GQA groups have no unpaired head. Only split the last
                # incomplete round; dK/dV remain atomic across its owners.
                if (
                    tiling.gSize % 2 == 0
                    and tiling.s1 % CUBE_BASEM == 0
                    and tiling.d == 128
                    and tiling.dv == 128
                    and tiling.sequsedQOptional == 0
                    and tiling.sequsedKvOptional == 0
                ):
                    normalSwizzleKind = 3
                    # Amortize the final BSND scatter only on wide head
                    # grids, where interleaved dQ writes have long strides.
                    packDq128 = (
                        tiling.coefN2 == 1
                        and tiling.gSize == 16
                        and tiling.n1 >= 2 * coreNum
                    )
    normalSwizzleEnabled = 1
    if layout == 1 and swizzle == 1 and deter == 0:
        # Shape equality is only the host candidate test. Prove BOTH physical
        # cu arrays here; incorrect max-length declarations fall back to the
        # metadata linear schedule, retaining physical TND and its LSE view.
        for batch in pl.range(0, tiling.b + 1):
            qBase = pl.astype(pl.getval(cu_q_tensor, batch), pl.DT_INT64)
            kvBase = pl.astype(pl.getval(cu_kv_tensor, batch), pl.DT_INT64)
            if qBase != batch * tiling.s1 or kvBase != batch * tiling.s2:
                normalSwizzleEnabled = 0
        if tiling.sequsedQOptional + tiling.sequsedKvOptional > 0:
            normalSwizzleEnabled = 0
        if (
            template == Tmpl.BN2GS1S2
            and d_align == 128
            and dv_align == 128
            and mask_mode == 3
            and has_drop == 0
            and sink == 0
            and nz_out == 0
        ):
            # ASC reclassifies uniform TND as BSND before selecting paired
            # causal columns. Only the rectangular task map is shared here.
            if (
                normalSwizzleEnabled == 1
                and tiling.sparseType == 1
                and tiling.s1 == tiling.s2
                and tiling.s1 >= 32768
            ):
                normalSwizzleKind = 2
    return pl.struct(
        "FagConstInfo",
        bSize=tiling.b,
        n2Size=tiling.n2,
        s1Size=tiling.s1,
        s2Size=tiling.s2,
        dSize=tiling.d,
        # V/dO/attn_out/dv 侧的 head dim。D 与 Dv 可以不等长(如 D=192/Dv=128)。
        # Dv 是纯运行期数值：tile 一律按 d_align 分配，Dv 只决定填多少列。
        dvSize=tiling.dv,
        dAlign=(tiling.d + BLOCK_ELEMS_F16 - 1) // BLOCK_ELEMS_F16 * BLOCK_ELEMS_F16,
        dEvenSize=(tiling.d + 1) // 2,
        dOddSize=tiling.d // 2,
        dvEvenSize=(tiling.dv + 1) // 2,
        dvOddSize=tiling.dv // 2,
        scaleValue=tiling.scaleValue,
        s1Outer=s1Outer,
        s2Outer=s2Outer,
        s1CvTail=tiling.s1 - (s1Outer - 1) * CUBE_BASEM,
        s2CvTail=tiling.s2 - (s2Outer - 1) * CUBE_BASEN,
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
        # GM 四维视图：BSND/BNSD 沿用 tiling，TND 为 [1,T,N,D]。
        # Q 侧 n1=n2*G 个 head，KV 侧 n2 个，故两套。
        t1Size=t1Size,
        t2Size=t2Size,
        s1ViewSize=s1ViewSize,
        s2ViewSize=s2ViewSize,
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
        totalPerBatchNum=tiling.totalPerBatchNum,
        deterMaxRound=tiling.deterMaxRound,
        metadataWordCount=tiling.metadataWordCount,
        deterL2Bytes=tiling.deterL2Bytes,
        deterSparseKind=tiling.deterSparseKind,
        deterDenseRound=tiling.deterDenseRound,
        deterCausalRoundsPerGroup=tiling.deterCausalRoundsPerGroup,
        deterCausalGroups=tiling.deterCausalGroups,
        deterBandMode=tiling.deterBandMode,
        deterM=tiling.deterM,
        deterN=tiling.deterN,
        deterP=tiling.deterP,
        deterQ=tiling.deterQ,
        deterRowOffset=tiling.deterRowOffset,
        deterColOffset=tiling.deterColOffset,
        deterBandPhaseCount=tiling.deterBandPhaseCount,
        deterBandTailPhaseCount=tiling.deterBandTailPhaseCount,
        deterBandK=tiling.deterBandK,
        deterBandB=tiling.deterBandB,
        deterBandG=tiling.deterBandG,
        deterBandGroupsPerChunk=tiling.deterBandGroupsPerChunk,
        deterBandFullRounds=tiling.deterBandFullRounds,
        deterBandTailRounds=tiling.deterBandTailRounds,
        deterBandTotalRounds=tiling.deterBandTotalRounds,
        deterBandPhase0Kind=tiling.deterBandPhase0Kind,
        deterBandPhase0M=tiling.deterBandPhase0M,
        deterBandPhase0N=tiling.deterBandPhase0N,
        deterBandPhase0RowOffset=tiling.deterBandPhase0RowOffset,
        deterBandPhase0ColOffset=tiling.deterBandPhase0ColOffset,
        deterBandPhase0FullRounds=tiling.deterBandPhase0FullRounds,
        deterBandPhase0TailRounds=tiling.deterBandPhase0TailRounds,
        deterBandPhase1Kind=tiling.deterBandPhase1Kind,
        deterBandPhase1M=tiling.deterBandPhase1M,
        deterBandPhase1N=tiling.deterBandPhase1N,
        deterBandPhase1RowOffset=tiling.deterBandPhase1RowOffset,
        deterBandPhase1ColOffset=tiling.deterBandPhase1ColOffset,
        deterBandPhase1FullRounds=tiling.deterBandPhase1FullRounds,
        deterBandPhase1TailRounds=tiling.deterBandPhase1TailRounds,
        deterBandPhase2Kind=tiling.deterBandPhase2Kind,
        deterBandPhase2M=tiling.deterBandPhase2M,
        deterBandPhase2N=tiling.deterBandPhase2N,
        deterBandPhase2RowOffset=tiling.deterBandPhase2RowOffset,
        deterBandPhase2ColOffset=tiling.deterBandPhase2ColOffset,
        deterBandPhase2FullRounds=tiling.deterBandPhase2FullRounds,
        deterBandPhase2TailRounds=tiling.deterBandPhase2TailRounds,
        deterBandPhase3Kind=tiling.deterBandPhase3Kind,
        deterBandPhase3M=tiling.deterBandPhase3M,
        deterBandPhase3N=tiling.deterBandPhase3N,
        deterBandPhase3RowOffset=tiling.deterBandPhase3RowOffset,
        deterBandPhase3ColOffset=tiling.deterBandPhase3ColOffset,
        deterBandPhase3FullRounds=tiling.deterBandPhase3FullRounds,
        deterBandPhase3TailRounds=tiling.deterBandPhase3TailRounds,
        deterBandPhase4Kind=tiling.deterBandPhase4Kind,
        deterBandPhase4M=tiling.deterBandPhase4M,
        deterBandPhase4N=tiling.deterBandPhase4N,
        deterBandPhase4RowOffset=tiling.deterBandPhase4RowOffset,
        deterBandPhase4ColOffset=tiling.deterBandPhase4ColOffset,
        deterBandPhase4FullRounds=tiling.deterBandPhase4FullRounds,
        deterBandPhase4TailRounds=tiling.deterBandPhase4TailRounds,
        deterBandTailPhase0Kind=tiling.deterBandTailPhase0Kind,
        deterBandTailPhase0M=tiling.deterBandTailPhase0M,
        deterBandTailPhase0N=tiling.deterBandTailPhase0N,
        deterBandTailPhase0RowOffset=tiling.deterBandTailPhase0RowOffset,
        deterBandTailPhase0ColOffset=tiling.deterBandTailPhase0ColOffset,
        deterBandTailPhase0FullRounds=tiling.deterBandTailPhase0FullRounds,
        deterBandTailPhase0TailRounds=tiling.deterBandTailPhase0TailRounds,
        deterBandTailPhase1Kind=tiling.deterBandTailPhase1Kind,
        deterBandTailPhase1M=tiling.deterBandTailPhase1M,
        deterBandTailPhase1N=tiling.deterBandTailPhase1N,
        deterBandTailPhase1RowOffset=tiling.deterBandTailPhase1RowOffset,
        deterBandTailPhase1ColOffset=tiling.deterBandTailPhase1ColOffset,
        deterBandTailPhase1FullRounds=tiling.deterBandTailPhase1FullRounds,
        deterBandTailPhase1TailRounds=tiling.deterBandTailPhase1TailRounds,
        deterBandTailPhase2Kind=tiling.deterBandTailPhase2Kind,
        deterBandTailPhase2M=tiling.deterBandTailPhase2M,
        deterBandTailPhase2N=tiling.deterBandTailPhase2N,
        deterBandTailPhase2RowOffset=tiling.deterBandTailPhase2RowOffset,
        deterBandTailPhase2ColOffset=tiling.deterBandTailPhase2ColOffset,
        deterBandTailPhase2FullRounds=tiling.deterBandTailPhase2FullRounds,
        deterBandTailPhase2TailRounds=tiling.deterBandTailPhase2TailRounds,
        deterBandTailPhase3Kind=tiling.deterBandTailPhase3Kind,
        deterBandTailPhase3M=tiling.deterBandTailPhase3M,
        deterBandTailPhase3N=tiling.deterBandTailPhase3N,
        deterBandTailPhase3RowOffset=tiling.deterBandTailPhase3RowOffset,
        deterBandTailPhase3ColOffset=tiling.deterBandTailPhase3ColOffset,
        deterBandTailPhase3FullRounds=tiling.deterBandTailPhase3FullRounds,
        deterBandTailPhase3TailRounds=tiling.deterBandTailPhase3TailRounds,
        deterBandTailPhase4Kind=tiling.deterBandTailPhase4Kind,
        deterBandTailPhase4M=tiling.deterBandTailPhase4M,
        deterBandTailPhase4N=tiling.deterBandTailPhase4N,
        deterBandTailPhase4RowOffset=tiling.deterBandTailPhase4RowOffset,
        deterBandTailPhase4ColOffset=tiling.deterBandTailPhase4ColOffset,
        deterBandTailPhase4FullRounds=tiling.deterBandTailPhase4FullRounds,
        deterBandTailPhase4TailRounds=tiling.deterBandTailPhase4TailRounds,
        colP=colP,
        colQ=colQ,
        singleKvDq=singleKvDq,
        wholeDkvOwner=wholeDkvOwner,
        packDq128=packDq128,
        directDvOwner=directDvOwner,
        packedPerHead=packedPerHead,
        normalSwizzleKind=normalSwizzleKind,
        normalContinuousBlocks=normalContinuousBlocks,
        normalMaxValidBlocks=normalMaxValidBlocks,
        normalSwizzleEnabled=normalSwizzleEnabled,
        bandP=(pl.max(tiling.s1Token, 0) + CUBE_BASEM - 1) // CUBE_BASEM,
        bandQ=(pl.max(tiling.s2Token, 0) + CUBE_BASEN - 1) // CUBE_BASEN,
        n1Size=tiling.n2 * tiling.gSize,
        sequsedQOptional=tiling.sequsedQOptional,
        sequsedKvOptional=tiling.sequsedKvOptional,
        # sfmg 前移开关：host 按 fasg enablePreSfmg 判据决定，写/读两侧共用。
        enablePreSfmg=tiling.enablePreSfmg,
        aivCount=coreNum * 2,
    )


def make_run_infos():
    """FagRunInfo runInfos[PRELOAD_TIMES]，用于 cv ping pong。

    3 份而非 2 份：cube 领先 vector 两个 task，同一时刻 N / N-1 / N-2
    三组 runInfo 都还活着。

    必须以字面量构造后再逐字段赋值：struct 字段按 int64_t 生成，
    直接用派生表达式(uint64_t)初始化会触发 -Wc++11-narrowing。
    """
    return pl.struct_array(
        3,  # == PRELOAD_TIMES，parser 要求字面量整数
        "FagRunInfo",
        boIdx=0,
        n2oIdx=0,
        s1oIdx=0,
        nzQTile=0,
        nzKvTile=0,
        s2oIdx=0,
        s1RealSize=0,
        s2RealSize=0,
        halfS1RealSize=0,
        firstHalfS1RealSize=0,
        firstHalfS2RealSize=0,
        queryOffset=0,
        keyOffset=0,
        goIdx=0,
        idx0Q=0,
        idx2Q=0,
        idx0KV=0,
        idx2KV=0,
        loadBase=0,
        loadBaseTnd=0,
        tokenBaseQ=0,
        tokenBaseKV=0,
        batchS1Len=0,
        batchS2Len=0,
        rowShift=0,
        loadKV=0,
        dkvAcc=0,
        flushDkv=0,
        readyRound=0,
        gIdx=0,
        dqFirst=1,
        dqLast=1,
    )


def make_swizzle_run_infos():
    """ASC's three entries plus prevRunInfo, kept in a single ring.

    Reading N+1 must preserve the N-2 descriptor until C5/C3/C4 finish.
    The struct_array parser requires a literal length.
    """
    return pl.struct_array(
        4,
        "FagRunInfo",
        boIdx=0,
        n2oIdx=0,
        s1oIdx=0,
        nzQTile=0,
        nzKvTile=0,
        s2oIdx=0,
        s1RealSize=0,
        s2RealSize=0,
        halfS1RealSize=0,
        firstHalfS1RealSize=0,
        firstHalfS2RealSize=0,
        queryOffset=0,
        keyOffset=0,
        goIdx=0,
        idx0Q=0,
        idx2Q=0,
        idx0KV=0,
        idx2KV=0,
        loadBase=0,
        loadBaseTnd=0,
        tokenBaseQ=0,
        tokenBaseKV=0,
        batchS1Len=0,
        batchS2Len=0,
        rowShift=0,
        loadKV=0,
        dkvAcc=0,
        flushDkv=0,
        readyRound=0,
        gIdx=0,
        dqFirst=1,
        dqLast=1,
    )


def make_run_infos_2():
    """1-ahead：runInfos[2]（BN2 与 D=256 共用）。"""
    return pl.struct_array(
        2,
        "FagRunInfo",
        boIdx=0,
        n2oIdx=0,
        s1oIdx=0,
        nzQTile=0,
        nzKvTile=0,
        s2oIdx=0,
        s1RealSize=0,
        s2RealSize=0,
        halfS1RealSize=0,
        firstHalfS1RealSize=0,
        firstHalfS2RealSize=0,
        queryOffset=0,
        keyOffset=0,
        goIdx=0,
        idx0Q=0,
        idx2Q=0,
        idx0KV=0,
        idx2KV=0,
        loadBase=0,
        loadBaseTnd=0,
        tokenBaseQ=0,
        tokenBaseKV=0,
        batchS1Len=0,
        batchS2Len=0,
        rowShift=0,
        loadKV=0,
        dkvAcc=0,
        flushDkv=0,
        readyRound=0,
        gIdx=0,
        dqFirst=1,
        dqLast=1,
    )


# BN2S2-specific implementation. Names remain distinct from the public family.
# Resource layout, metadata protocol and task order are preserved.

import pypto_pro.language as pl

from fag_colsplit import ceil_div_signed, col_prefix_body_bn2s2

# ---- 基本块尺寸 ----
CUBE_BASEM_bn2s2 = 128  # s1 对齐 128
CUBE_BASEN_bn2s2 = 128  # s2 对齐 128
# D 的分配宽度。这不是普通常量，而是 tilingkey 字段 d_align 的取值之一 ——
# 见 FlashAttnGradTilingKey.d_align 与下方 D_CHUNKS 的说明。
# 需要按档变化的站点一律用 d_align(tilingkey 字段，trace 期常量)；这个名字只
# 在「明确指 128 这一档」时用，例如 fag_mem 里 BN2 复用的那张图。
HEAD_DIM_ALIGN_bn2s2 = 128  # D 对齐 128 档
BLOCK_ELEMS_F16_bn2s2 = 16

# ---- 每档的 D 轴分块表 ----
# D<=128 只有一块，展开后就是一次完整的 matmul，不产生分块开销。
# D=192 切成等宽两块 96+96 而非 128+64：实测(bench_dsplit.py/bench_dsplit_n.py，
# 双点斜率法 + 5 次中位数，单位 us/次完整 D 遍历)
#     方案            MM2(D 在 K 轴)   dQ/dK(D 在 N 轴)
#     96+96  (DB)         0.466            0.738
#     128+64 (DB)         0.549 (+15.2%)   0.818 (+9.8%)
#     192 单发(无 DB)      0.781            1.123
# 两段等宽时 mac 与 MTE1 的节拍整齐；128+64 的第二段只有一半宽，盖不住前段。
# 分块的首要目的是保住 L0A/L0B 双缓冲：[128,96]16-bit=24KB，x2=48KB<=64KB。
# 若直接按 192 单发，L0 tile 变 48KB，双缓冲放不下 —— 那是之前 319->184us
# 的最大一项优化。96=6*16 满足 16-bit 的 C0=16 分形对齐。
#
# 表拆成几个**平铺的标量表**而不是一个嵌套元组表：把 tuple-of-tuples 赋给
# 局部变量(哪怕只是 `chunks = TABLE[d_align]` 之后再下标取)会让 codegen 报
# "Array tuple assignment ... has elements without a C++ name"。
D_NCHUNKS_bn2s2 = D_NCHUNKS
D_CHUNK_OFF0_bn2s2 = D_CHUNK_OFF0
D_CHUNK_W0_bn2s2 = {
    64: 128,
    128: 128,
    192: 96,
    256: 128,
    512: 128,
    768: 128,
}  # D<=128 一块 128；192=96+96；256=128+128；768 走 6 块循环
D_CHUNK_OFF1_bn2s2 = D_CHUNK_OFF1
D_CHUNK_W1_bn2s2 = D_CHUNK_W1
# L0A/L0B/L0C 按最宽的一块声明，足以装下任一块
D_CHUNK_MAXW_bn2s2 = {64: 128, 128: 128, 192: 96, 256: 128, 768: 128, 512: 128}

# Cube L1/L0 物理宽钉在 128（d_align=64 只是 tilingkey 分档，Acc/L1 仍按
# 128 开）。pre/post 已改成 1D 元素切，不再用列宽表。V1 列宽见 v1w。
# 确定性768档保留已验证的双common整头布局；新增普通512档按256列窗重载。
D_PHYS_W_bn2s2 = {64: 128, 128: 128, 192: 192, 256: 256, 768: 768, 512: 256}

CV_CORE_RATIO_bn2s2 = 2
VECTOR_BASEM_bn2s2 = (
    CUBE_BASEM_bn2s2 // CV_CORE_RATIO_bn2s2
)  # 64，每个 vector 子核处理半个 S1
VECTOR_BASEN_bn2s2 = CUBE_BASEN_bn2s2

# 单个 VF 寄存器的 fp32 / 16-bit(fp16/bf16) lane 数
VF_LANES_bn2s2 = 64
VF_LANES_F16_bn2s2 = 128  # fp16/bf16 同宽，256B 寄存器各 128 lane
# 压缩 mask 边长 2048，minValue = 0xFF7FFFFF
ATTEN_MASK_COMPRESS_bn2s2 = 2048
ATTEN_MASK_MIN_bn2s2 = -3.4028234663852886e38

# 兼容测试脚本导出的别名
TILE_M_bn2s2 = CUBE_BASEM_bn2s2
TILE_N_bn2s2 = CUBE_BASEN_bn2s2
TILE_D_bn2s2 = HEAD_DIM_ALIGN_bn2s2


# ---- NZ 分形排布常量 ----
# v3/v4 的融合 VF 直接以 NZ 写出，随后 insert 进 CV 共享 L1；
# 搬运在 fag_block_vec.copy_ub2l1，这里只放几何。
# NZ 分形：16-bit(fp16/bf16) 的 C0 = 16 元素 = 32B(一个 DataBlock)
FRACTAL_C0_bn2s2 = 16
UB_BLOCK_BYTES_bn2s2 = 32
# 一个分形列占 VECTOR_BASEM*C0 个 16-bit = (64*16)*2/32 = 64 个 32B block，
# 末尾 +1 垫一个 block 错开 bank：
#   blockStride = (srcM * blockN) * sizeof(T1) / blockSize + 1
NZP_BLOCK_STRIDE_bn2s2 = (
    VECTOR_BASEM_bn2s2 * FRACTAL_C0_bn2s2
) * 2 // UB_BLOCK_BYTES_bn2s2 + 1  # 65
NZP_REPEAT_STRIDE_bn2s2 = 1
NZP_ROWS_bn2s2 = VECTOR_BASEM_bn2s2 + 1  # 65

# ---- cross core sync flags ----
SYNC_C1_TO_V2_FLAG_bn2s2 = [0, 1]  # mm1(dO@V^T) 结果就绪，按 taskId&1 ping-pong
SYNC_C2_TO_V2_FLAG_bn2s2 = [2, 3]  # mm2(Q@K^T)  结果就绪，按 taskId&1 ping-pong
SYNC_V3_TO_C3_FLAG_bn2s2 = 4  # dS 已由 UB 落入 L1，dq/dk 可以开算
SYNC_V4_TO_C5_FLAG_bn2s2 = 5  # P  已由 UB 落入 L1，dv 可以开算
SYNC_C4_TO_V3_FLAG_bn2s2 = 8  # 反向：dqk 已读完 dS L1，vector 可覆写
SYNC_C5_TO_V4_FLAG_bn2s2 = 9  # 反向：dv  已读完 P  L1，vector 可覆写
# 反向：vector 已读完 mm1/mm2 的 UB 槽位，cube 可以覆写。
# mm1/mm2 各只有 2 个槽位，
# 而 cube 领先 vector 两个 task，故 task N 要写的槽位正是 vector 刚读完
# 的 task N-2 那块，必须显式等这个 flag 才能覆写。
SYNC_V2_TO_C1_FLAG_bn2s2 = [10, 11]
SYNC_V2_TO_C2_FLAG_bn2s2 = [12, 13]
# BN2 1-ahead：mm3/mm4 的 fp32 fixpipe → 独立 Muls+Cast
SYNC_C3_TO_V5_FLAG_bn2s2 = 6  # mm3 fp32 已进 mm1 UB，v5 可 Muls+Cast dQ
SYNC_C4_TO_V6_FLAG_bn2s2 = 7  # mm4 fp32 已进 mm2 UB，v6 可 Muls+Cast dK
# cube 在下一轮 mm1/mm2 前等 v6 写完，避免覆写仍在用的 mm1/mm2 槽
SYNC_DETER_FIX_FLAG_bn2s2 = 14
# newDeter template0 的三段 FIX token。事件 6/7 在 BN2 分支使用，
# 事件 14 也只在与 template0 编译期互斥的路径使用，因此可以安全复用。
SYNC_DQ_DETER_FIX_FLAG_bn2s2 = 6
SYNC_DK_DETER_FIX_FLAG_bn2s2 = 7
SYNC_DV_DETER_FIX_FLAG_bn2s2 = 14
# BN2S2+deter d≤128 直出档的 dK 槽位握手**奇偶对**（奇偶 = 任务号 = mm2 槽位）。
# 老算子靠单循环「相邻步骤」把 mm4 列末 fixpipe 与 v5 消费结构性配对（任务
# 身份由程序顺序携带）；PTO 的 cube/vector 双 section 没有这个结构，任务身份
# 必须显式编进事件：set/wait 都按任务号奇偶配对，陈旧高电平/顺序错配不可能
# 跨任务成立——即把 C1/C2_TO_V2 + V2_TO_C1/C2 的 ping-pong 模式移植到直出
# 握手。复用说明：7/14 与 BN2/老 deter 的单事件编译期互斥（template+deter 位
# 区分二进制）；10/11 在 BN2S2+deter 二进制空闲（V2_TO_C1 仅非 deter 路径 set，
# deter 的 vector 从不 set V2、cube 从不 wait V2）。
SYNC_C4_TO_V6_PP_FLAG_bn2s2 = [7, 10]
SYNC_DKV_RELEASE_PP_FLAG_bn2s2 = [14, 11]

# Only the ordinary wide-column pipeline uses these pairs. Its one-task
# lookahead does not use the mm1/mm2 reverse credits (10,12); flag 15 is
# free between the pre/post barriers. Each column bank has its own credits.
WIDE_DK_READY_bn2s2 = [7, 10]
WIDE_DV_READY_bn2s2 = [6, 12]
WIDE_KV_READ_DONE_bn2s2 = [14, 15]

# cube 领先 vector 的 task 数。PRELOAD_TIMES=3：首轮连发两组
# mm2+mm1(共四次 matmul)填满两个 UB 槽位，之后第 N 组的 cube 计算与
# 第 N-2 组的 vector 计算重叠。runInfos 需要 3 份(N / N-1 / N-2)。
PRELOAD_TIMES_bn2s2 = 3


# ==================================================================
#  SetConstInfo
# ==================================================================
def set_const_info_bn2s2(tiling, coreNum, cu_q_tensor, cu_kv_tensor):
    """由 tiling、运行期核数与 cu_seqlens 视图推导初始化信息。

    coreNum 不在 tiling 里(TilingData 没有该字段)，改由调用方从
    pl.get_block_num() 取：这是 host SetBlockDim 启动的 cube 数，dense 下
    等于 metadata blockOuter。cube/vector 两侧同一口径，set/wait 才能配对。

    分核开关用 tilingkey 裸名 ``swizzle``，不要再写进本结构体：字段会
    被当成运行期值，``if constInfo.enableSwizzle`` 两路都编进同一份二进制。

    t1Size/t2Size 在此统一计算：TND 读取 cu_seqlens[B]，固定布局为 B*S，
    不读取可能为空的 cu_seqlens 输入。
    逻辑 s1Size/s2Size 始终保留 tiling 的最大序列长度；GM 视图长度单列，
    不影响分核、mask 坐标或 host 预留的 workspace 分段容量。
    """
    t1Size = tiling.b * tiling.s1
    t2Size = tiling.b * tiling.s2
    viewD0Q = tiling.viewD0Q
    viewD0KV = tiling.viewD0KV
    s1ViewSize = tiling.s1
    s2ViewSize = tiling.s2
    if layout == 1:
        t1Size = pl.astype(pl.getval(cu_q_tensor, tiling.b), pl.DT_INT64)
        t2Size = pl.astype(pl.getval(cu_kv_tensor, tiling.b), pl.DT_INT64)
        viewD0Q = 1
        viewD0KV = 1
        s1ViewSize = t1Size
        s2ViewSize = t2Size
    s1Outer = (tiling.s1 + CUBE_BASEM_bn2s2 - 1) // CUBE_BASEM_bn2s2
    s2Outer = (tiling.s2 + CUBE_BASEN_bn2s2 - 1) // CUBE_BASEN_bn2s2
    # mask3 的 s1Token 可能是 INT32_MAX + s1 - s2，这里不读它。
    # mask0 不走 packed 反查，列几何折叠成整矩形。
    if mask_mode == 0:
        colP = 0
        colQ = 0
        packedPerHead = s1Outer * s2Outer
    else:
        colQ = ceil_div_signed(tiling.s2Token, CUBE_BASEM_bn2s2)
        colQ = pl.min(colQ, s2Outer - 1)
        if mask_mode == 3:
            colP = s1Outer - 1
            colLastHi = s1Outer - 1
        else:
            colP = ceil_div_signed(tiling.s1Token, CUBE_BASEM_bn2s2)
            colP = pl.min(colP, s1Outer - 1)
            lc = ((tiling.s2 + 63) // 64) * 64
            colLastHi = pl.min(
                ceil_div_signed(lc + tiling.s1Token, CUBE_BASEM_bn2s2) - 1, s1Outer - 1
            )
        lastLo = pl.max(s2Outer - 1 - colQ, 0)
        packedPerHead = col_prefix_body_bn2s2(
            s1Outer, colP, colQ, s2Outer - 1
        ) + pl.max(colLastHi - lastLo + 1, 0)
    return pl.struct(
        "FagConstInfo",
        bSize=tiling.b,
        enablePreSfmg=tiling.enablePreSfmg,
        normalL2Bytes=tiling.planL2Bytes,
        normalMetadataWords=tiling.metadataWordCount,
        normalSwizzleEnabled=pl.const(0, pl.DT_INT64),
        normalSwizzleKind=pl.const(0, pl.DT_INT64),
        fixedGsHasPadding=pl.const(0, pl.DT_INT64),
        completeKvOwner=pl.const(0, pl.DT_INT64),
        singleFallbackBatch=pl.const(-1, pl.DT_INT64),
        wideKvSlots=pl.const(0, pl.DT_INT64),
        wideKvDoubleBuffer=pl.const(0, pl.DT_INT64),
        normalContinuousBlocks=pl.const(1, pl.DT_INT64),
        n2Size=tiling.n2,
        s1Size=tiling.s1,
        s2Size=tiling.s2,
        dSize=tiling.d,
        # V/dO/attn_out/dv 侧的 head dim。D 与 Dv 可以不等长(如 D=192/Dv=128)。
        # Dv 是纯运行期数值：tile 一律按 d_align 分配，Dv 只决定填多少列。
        dvSize=tiling.dv,
        dAlign=(tiling.d + BLOCK_ELEMS_F16_bn2s2 - 1)
        // BLOCK_ELEMS_F16_bn2s2
        * BLOCK_ELEMS_F16_bn2s2,
        dEvenSize=(tiling.d + 1) // 2,
        dOddSize=tiling.d // 2,
        dvEvenSize=(tiling.dv + 1) // 2,
        dvOddSize=tiling.dv // 2,
        scaleValue=tiling.scaleValue,
        s1Outer=s1Outer,
        s2Outer=s2Outer,
        s1CvTail=tiling.s1 - (s1Outer - 1) * CUBE_BASEM_bn2s2,
        s2CvTail=tiling.s2 - (s2Outer - 1) * CUBE_BASEN_bn2s2,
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
        # GM 四维视图：BSND/BNSD 沿用 tiling，TND 为 [1,T,N,D]。
        # Q 侧 n1=n2*G 个 head，KV 侧 n2 个，故两套。
        t1Size=t1Size,
        t2Size=t2Size,
        s1ViewSize=s1ViewSize,
        s2ViewSize=s2ViewSize,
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
        totalPerBatchNum=tiling.totalPerBatchNum,
        colP=colP,
        colQ=colQ,
        packedPerHead=packedPerHead,
        bandP=(pl.max(tiling.s1Token, 0) + CUBE_BASEM_bn2s2 - 1) // CUBE_BASEM_bn2s2,
        bandQ=(pl.max(tiling.s2Token, 0) + CUBE_BASEN_bn2s2 - 1) // CUBE_BASEN_bn2s2,
        n1Size=tiling.n2 * tiling.gSize,
        sequsedQOptional=tiling.sequsedQOptional,
        sequsedKvOptional=tiling.sequsedKvOptional,
        aivCount=coreNum * 2,
    )


def make_normal_run_infos_bn2s2():
    """Three scalar records for lookahead; the two CV data slots stay paired."""
    return pl.struct_array(
        3,
        "FagRunInfo",
        boIdx=0,
        n2oIdx=0,
        s1oIdx=0,
        s2oIdx=0,
        s1RealSize=0,
        s2RealSize=0,
        halfS1RealSize=0,
        firstHalfS1RealSize=64,
        firstHalfS2RealSize=0,
        queryOffset=0,
        keyOffset=0,
        goIdx=0,
        idx0Q=0,
        idx2Q=0,
        idx0KV=0,
        idx2KV=0,
        loadBase=0,
        loadBaseTnd=0,
        tokenBaseQ=0,
        tokenBaseKV=0,
        batchS1Len=0,
        batchS2Len=0,
        rowShift=0,
        loadKV=0,
        dkvAcc=0,
        flushDkv=0,
        readyRound=0,
        gIdx=0,
        dqFirst=1,
        dqLast=1,
    )


# ==================================================================
# BN2S2 TND metadata 确定性的运行状态
# ==================================================================


def plan_run_info_bn2s2():
    # A separate struct keeps the existing BN2/GS/nondeterministic ABI unchanged.
    return pl.struct(
        "FagPlanRunInfo",
        boIdx=pl.astype(0, pl.DT_INT64),
        n2oIdx=pl.astype(0, pl.DT_INT64),
        goIdx=pl.astype(0, pl.DT_INT64),
        s1oIdx=pl.astype(0, pl.DT_INT64),
        s2oIdx=pl.astype(0, pl.DT_INT64),
        s1RealSize=pl.astype(0, pl.DT_INT64),
        s2RealSize=pl.astype(0, pl.DT_INT64),
        halfS1RealSize=pl.astype(0, pl.DT_INT64),
        firstHalfS1RealSize=pl.astype(0, pl.DT_INT64),
        firstHalfS2RealSize=pl.astype(0, pl.DT_INT64),
        halfS2RealSize=pl.astype(0, pl.DT_INT64),
        queryOffset=pl.astype(0, pl.DT_INT64),
        keyOffset=pl.astype(0, pl.DT_INT64),
        idx0Q=pl.astype(0, pl.DT_INT64),
        idx2Q=pl.astype(0, pl.DT_INT64),
        idx0KV=pl.astype(0, pl.DT_INT64),
        idx2KV=pl.astype(0, pl.DT_INT64),
        loadBase=pl.astype(0, pl.DT_INT64),
        loadBaseTnd=pl.astype(0, pl.DT_INT64),
        tokenBaseQ=pl.astype(0, pl.DT_INT64),
        tokenBaseKV=pl.astype(0, pl.DT_INT64),
        batchS1Len=pl.astype(0, pl.DT_INT64),
        batchS2Len=pl.astype(0, pl.DT_INT64),
        rowShift=pl.astype(0, pl.DT_INT64),
        loadKV=pl.astype(1, pl.DT_INT64),
        dkvAcc=pl.astype(0, pl.DT_INT64),
        flushDkv=pl.astype(1, pl.DT_INT64),
        readyRound=pl.astype(0, pl.DT_INT64),
        taskId=pl.astype(0, pl.DT_INT64),
        specialIndex=pl.astype(-1, pl.DT_INT64),
        columnKey=pl.astype(-1, pl.DT_INT64),
        dkOutOffset=pl.astype(0, pl.DT_INT64),
        dvOutOffset=pl.astype(0, pl.DT_INT64),
        sinkOffset=pl.astype(0, pl.DT_INT64),
    )


def plan_run_infos_bn2s2():
    # Same scalar fields as plan_run_info, plus cube-only slot release state.
    # The offline check compares field sets to prevent silent ABI drift.
    return pl.struct_array(
        2,
        "FagPlanRunSlots",
        boIdx=pl.astype(0, pl.DT_INT64),
        n2oIdx=pl.astype(0, pl.DT_INT64),
        goIdx=pl.astype(0, pl.DT_INT64),
        s1oIdx=pl.astype(0, pl.DT_INT64),
        s2oIdx=pl.astype(0, pl.DT_INT64),
        s1RealSize=pl.astype(0, pl.DT_INT64),
        s2RealSize=pl.astype(0, pl.DT_INT64),
        halfS1RealSize=pl.astype(0, pl.DT_INT64),
        firstHalfS1RealSize=pl.astype(0, pl.DT_INT64),
        firstHalfS2RealSize=pl.astype(0, pl.DT_INT64),
        halfS2RealSize=pl.astype(0, pl.DT_INT64),
        queryOffset=pl.astype(0, pl.DT_INT64),
        keyOffset=pl.astype(0, pl.DT_INT64),
        idx0Q=pl.astype(0, pl.DT_INT64),
        idx2Q=pl.astype(0, pl.DT_INT64),
        idx0KV=pl.astype(0, pl.DT_INT64),
        idx2KV=pl.astype(0, pl.DT_INT64),
        loadBase=pl.astype(0, pl.DT_INT64),
        loadBaseTnd=pl.astype(0, pl.DT_INT64),
        tokenBaseQ=pl.astype(0, pl.DT_INT64),
        tokenBaseKV=pl.astype(0, pl.DT_INT64),
        batchS1Len=pl.astype(0, pl.DT_INT64),
        batchS2Len=pl.astype(0, pl.DT_INT64),
        rowShift=pl.astype(0, pl.DT_INT64),
        loadKV=pl.astype(1, pl.DT_INT64),
        dkvAcc=pl.astype(0, pl.DT_INT64),
        flushDkv=pl.astype(1, pl.DT_INT64),
        readyRound=pl.astype(0, pl.DT_INT64),
        taskId=pl.astype(0, pl.DT_INT64),
        specialIndex=pl.astype(-1, pl.DT_INT64),
        columnKey=pl.astype(-1, pl.DT_INT64),
        dkOutOffset=pl.astype(0, pl.DT_INT64),
        dvOutOffset=pl.astype(0, pl.DT_INT64),
        sinkOffset=pl.astype(0, pl.DT_INT64),
        directPending=pl.astype(0, pl.DT_INT64),
    )


def plan_pipeline_state_bn2s2():
    return pl.struct(
        "FagPlanPipeline",
        fetched=pl.astype(0, pl.DT_INT64),
        retired=pl.astype(0, pl.DT_INT64),
        nextRound=pl.astype(-1, pl.DT_INT64),
        nextBatch=pl.astype(-1, pl.DT_INT64),
        nextHead=pl.astype(-1, pl.DT_INT64),
        nextRow=pl.astype(-1, pl.DT_INT64),
        nextCol=pl.astype(-1, pl.DT_INT64),
        previousKey=pl.astype(-1, pl.DT_INT64),
        issue=pl.astype(0, pl.DT_INT64),
        retire=pl.astype(0, pl.DT_INT64),
        issueSlot=pl.astype(0, pl.DT_INT64),
        retireSlot=pl.astype(0, pl.DT_INT64),
    )
