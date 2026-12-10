/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file quant_flash_attn_common_def_mxfp8_softmax_fp16.h
 * \brief QuantFlashAttn MxFP8 Softmax FP16 公共定义：尺寸常量、六条跨核事件、ConstInfo / RunInfo
 */

#ifndef CRA_LFD_QUANT_FLASH_ATTN_COMMON_DEF_MXFP8_SOFTMAX_FP16_H_
#define CRA_LFD_QUANT_FLASH_ATTN_COMMON_DEF_MXFP8_SOFTMAX_FP16_H_

#include <cstdint>

// ===== 基础尺寸常量 =====
// M/S2 基本块与 AICPU metadata 的 mBaseSize / s2BaseSize 一致。
constexpr uint32_t MX_GROUP = 32;     // Mx 量化：每 32 个元素一个 e8m0 指数
constexpr uint32_t S1_BASE_NUM = 128; // S1 分块步长
constexpr uint32_t S2_BASE_NUM = 512; // S2 分块步长

constexpr uint32_t S2_SUB_LOOP_NUM = S2_BASE_NUM / 2;                 // 256：一个 subLoop 的列数
constexpr uint32_t S1_SUB_BLOCK_NUM = S1_BASE_NUM / 2;                // 64：每个 AIV 承担的行数
constexpr uint32_t AIV_SUBBLOCK_NUM = S1_BASE_NUM / S1_SUB_BLOCK_NUM; // 2：每个 S1 分块对应的 AIV 子块数
// ===== 跨核通道（通道号与参考实现一致）=====
constexpr uint16_t CROSS_CORE_SYNC_C1_V1 = 0;        // S 缓冲 0：AIC 填 / AIV 消费
constexpr uint16_t CROSS_CORE_SYNC_C1_V1_SECOND = 1; // S 缓冲 1
constexpr uint16_t CROSS_CORE_SYNC_V1_P_READY = 2;   // P 就绪（AIV -> AIC）
constexpr uint16_t CROSS_CORE_SYNC_C2_V2 = 3;        // pv（双向）
constexpr uint16_t CROSS_CORE_SYNC_P_FREE = 4;       // P 缓冲可覆盖（AIC -> AIV）
constexpr uint32_t AIV_EVENT_ID_OFFSET = 16U;        // SYNC_MODE_4 每个 AIV 子块的跨核事件 id 跨度

template <typename T>
__aicore__ inline T CeilDiv(T a, T b)
{
    return (b == static_cast<T>(0)) ? static_cast<T>(0) : (a + b - 1) / b;
}

// 向上对齐到 16：C1 的分形粒度。Mmad 的 M/N 与 Fixpipe 的 mSize/nSize 都按 16 行/列分形工作，
// 两边必须取同一个对齐值（Fixpipe 不开 channelSplit 时 nSize 必须是 16 的倍数）。
__aicore__ inline uint32_t AlignUp16(uint32_t x)
{
    return (x + 15U) & ~15U;
}

constexpr uint32_t PRELOAD_N = 3; // 预取三轮任务，C1/V1/C2/V2 四段流水
// PRELOAD_TASK_CACHE_NUM = 4：RunInfo 缓存 / state 缓冲数（P 的 L1 缓冲数见 L1_P_BUFCNT = PRELOAD_N）
constexpr uint32_t PRELOAD_TASK_CACHE_NUM = PRELOAD_N + 1;

// ===== C1 的 M 方向分块与 unitFlag 预留 =====
constexpr uint32_t MM1_M_TILE_NUM = S1_SUB_BLOCK_NUM; // 64：一次 Fixpipe 搬的 M 行数（= AIV 行宽）
constexpr uint32_t MM1_FIX_PER_MMAD = S1_BASE_NUM / MM1_M_TILE_NUM; // 2：一个 Mmad 结果被几次 Fixpipe 消费
// unitFlag：0=关闭。开启需满足 Mmad 与 Fixpipe 数据量 1:1（见 block_cube 的 static_assert）
constexpr uint8_t QFA_C1_UNIT_FLAG = 3U;

// ===== L1 缓冲：基址由上一段累加推导，总容量见 L1_TOTAL_SIZE =====
constexpr uint32_t L1_Q_BASE = 0U;
constexpr uint32_t L1_Q_SLOT_SIZE = 16384U;
constexpr uint32_t L1_Q_BUFCNT = 2U;
constexpr uint32_t L1_QSCALE_BASE = L1_Q_BASE + L1_Q_BUFCNT * L1_Q_SLOT_SIZE;
constexpr uint32_t L1_QSCALE_SLOT_SIZE = 512U;
constexpr uint32_t L1_QSCALE_BUFCNT = 2U;
constexpr uint32_t L1_K_BASE = L1_QSCALE_BASE + L1_QSCALE_BUFCNT * L1_QSCALE_SLOT_SIZE;
constexpr uint32_t L1_K_SLOT_SIZE = 65536U;
constexpr uint32_t L1_K_BUFCNT = 2U;
constexpr uint32_t L1_KSCALE_BASE = L1_K_BASE + L1_K_BUFCNT * L1_K_SLOT_SIZE;
constexpr uint32_t L1_KSCALE_SLOT_SIZE = 2048U;
constexpr uint32_t L1_KSCALE_BUFCNT = 2U;
constexpr uint32_t L1_V_BASE = L1_KSCALE_BASE + L1_KSCALE_BUFCNT * L1_KSCALE_SLOT_SIZE;
constexpr uint32_t L1_V_SLOT_SIZE = 65536U;
constexpr uint32_t L1_V_BUFCNT = 2U;
constexpr uint32_t L1_VSCALE_BASE = L1_V_BASE + L1_V_BUFCNT * L1_V_SLOT_SIZE;
constexpr uint32_t L1_VSCALE_SLOT_SIZE = 2048U;
constexpr uint32_t L1_VSCALE_BUFCNT = 2U;
constexpr uint32_t L1_P_BASE = L1_VSCALE_BASE + L1_VSCALE_BUFCNT * L1_VSCALE_SLOT_SIZE;
constexpr uint32_t L1_P_SLOT_SIZE = 65536U;
constexpr uint32_t L1_P_ROUND_SIZE = 32768U; // 每轮(S2 256 列)的 P：128 行 x 256 列 + 按 AIV 分半
constexpr uint32_t L1_P_BUFCNT = PRELOAD_N;
constexpr uint32_t L1_PSCALE_BASE = L1_P_BASE + L1_P_BUFCNT * L1_P_SLOT_SIZE;
constexpr uint32_t L1_PSCALE_SLOT_SIZE = 2560U;  // 2 subLoop x 1280B（每 AIV 640B）
constexpr uint32_t L1_PSCALE_BUFCNT = PRELOAD_N; // 与 P 缓冲同深度（按 pSlot 寻址）
constexpr uint32_t L1_TOTAL_SIZE = L1_PSCALE_BASE + L1_PSCALE_BUFCNT * L1_PSCALE_SLOT_SIZE;

// ===== L0（C1：L0A=Q / L0B=K^T；C2：L0A=P / L0B=V）=====
constexpr uint32_t L0A_SLOT_SIZE = 32768U; // Q 只用 16KB，P 用满 32KB
constexpr uint32_t L0A_BUFCNT = 2U;
constexpr uint32_t L0B_SLOT_SIZE = 32768U; // K 的 256 列 = 32KB，V 的 256 行 = 32KB
constexpr uint32_t L0B_BUFCNT = 2U;
constexpr uint32_t L0C_SLOT_SIZE = 131072U; // [128,256] fp32 = 128KB（C2 的 [128,128] 只占一半）
constexpr uint32_t L0C_BUFCNT = 2U;
constexpr uint32_t L0A_TOTAL_SIZE = L0A_SLOT_SIZE * L0A_BUFCNT;
constexpr uint32_t L0B_TOTAL_SIZE = L0B_SLOT_SIZE * L0B_BUFCNT;
constexpr uint32_t L0C_TOTAL_SIZE = L0C_SLOT_SIZE * L0C_BUFCNT;
static_assert(L0A_TOTAL_SIZE <= 64U * 1024U, "L0A overflow");
static_assert(L0B_TOTAL_SIZE <= 64U * 1024U, "L0B overflow");
static_assert(L0C_TOTAL_SIZE <= 256U * 1024U, "L0C overflow");

// ===== UB（AIV）：mm1ResUB 是 AIC Fixpipe 的输出、由 AIV 消费 =====
// ===== UB 布局（单 V 核，V1 重写版）：P 原地压缩进 S 段，不再单独占 16KB =====
constexpr uint32_t UB_MM1RES_BASE = 0U;
constexpr uint32_t UB_MM1RES_SLOT_SIZE = 65536U; // S：[64,512] half = 64KB/缓冲
constexpr uint32_t UB_MM1RES_BUFCNT = 2U;
constexpr uint32_t S_SLOT_NUM = UB_MM1RES_BUFCNT; // S 在 UB 的双缓冲数（跨核 id 按 S 缓冲分）
constexpr uint32_t UB_MM1RES_SEG_SIZE = 32768U; // 一个 subLoop 的段（= 半个缓冲）；P 原地压缩在其前 16KB

constexpr uint32_t UB_MM2RES_BASE = UB_MM1RES_BASE + UB_MM1RES_SLOT_SIZE * UB_MM1RES_BUFCNT;
constexpr uint32_t UB_MM2RES_SLOT_SIZE = 32768U; // pv：[64,128] float = 32KB/缓冲
constexpr uint32_t UB_MM2RES_BUFCNT = 2U;

constexpr uint32_t UB_ACC_BASE = UB_MM2RES_BASE + UB_MM2RES_SLOT_SIZE * UB_MM2RES_BUFCNT;
constexpr uint32_t UB_ACC_SIZE = 32768U; // acc：[64,128] float

// 行和：[64] float/行 x PRELOAD_TASK_CACHE_NUM 个 rowSlot，跨 subLoop 原地累加（带 2^Δk 重缩放）
constexpr uint32_t UB_ROWSUM_BASE = UB_ACC_BASE + UB_ACC_SIZE;
constexpr uint32_t UB_ROWSUM_SLOT_SIZE = 256U;                // [64] float
constexpr uint32_t UB_ROWSUM_BUFCNT = PRELOAD_TASK_CACHE_NUM; // PRELOAD_TASK_CACHE_NUM = 4

// 行 max 暂存：一个行组 16 行 = 16 half = 32B（StoreUnAlign / StoreUnAlignPost 的输出）
constexpr uint32_t UB_ROWMAX_BASE = UB_ROWSUM_BASE + UB_ROWSUM_BUFCNT * UB_ROWSUM_SLOT_SIZE;
constexpr uint32_t UB_ROWMAX_SIZE = 256U; // 分配 256B（内容 64 half = 4 组 x 16，装全 64 行）
                                          // 必须 256B：DIST_NORM 一次读满 VL=256B，不足会越界

// 滚动 k（跨 S2 循环单调累积的整数最大值），每个 rowSlot 一份：[64] half
constexpr uint32_t UB_ACCMAX_BASE = UB_ROWMAX_BASE + UB_ROWMAX_SIZE;
constexpr uint32_t UB_ACCMAX_SLOT_SIZE = 256U;                // 分配 256B（内容 64 half）；同上，需 256B
constexpr uint32_t UB_ACCMAX_BUFCNT = PRELOAD_TASK_CACHE_NUM; // PRELOAD_TASK_CACHE_NUM = 4

// 跨块 rescale 因子 2^(K - K_prev)：[64] float x PRELOAD_TASK_CACHE_NUM 个 rowSlot
constexpr uint32_t UB_RESCALE_BASE = UB_ACCMAX_BASE + UB_ACCMAX_BUFCNT * UB_ACCMAX_SLOT_SIZE;
constexpr uint32_t UB_RESCALE_SLOT_SIZE = 256U;                // [64] float
constexpr uint32_t UB_RESCALE_BUFCNT = PRELOAD_TASK_CACHE_NUM; // PRELOAD_TASK_CACHE_NUM = 4

// 本 subLoop 的 k_i（两个 subLoop 各一份）：[64] half
constexpr uint32_t UB_KUSED_BASE = UB_RESCALE_BASE + UB_RESCALE_BUFCNT * UB_RESCALE_SLOT_SIZE;
constexpr uint32_t UB_KUSED_SLOT_SIZE = 256U; // 每个缓冲 256B（= 一个完整向量寄存器，避免半个缓冲写入）
constexpr uint32_t UB_KUSED_BUFCNT = 2U;

// P NZ 打包的 Gather 索引表
constexpr uint32_t UB_PNZIDX_BASE = UB_KUSED_BASE + UB_KUSED_BUFCNT * UB_KUSED_SLOT_SIZE;
constexpr uint32_t UB_PNZIDX_SIZE = 256U;

// p_scale 标量暂存：DataCopyPad 读 4B 到 UB 后取标量
constexpr uint32_t UB_PS_SCALAR_BASE = UB_PNZIDX_BASE + UB_PNZIDX_SIZE;
constexpr uint32_t UB_PS_SCALAR_SIZE = 256U; // 一个完整向量寄存器宽度

// d = K_old − k_used 的 float 暂存（[64] float）
constexpr uint32_t UB_RESCALE_SCRATCH_BASE = UB_PS_SCALAR_BASE + UB_PS_SCALAR_SIZE;
// 打包阶段把 4×64 个 float 写入 UB、再按 +32/+96/+160/+224 偏移读回，实现 lane 位移，
// 最后一个读窗口到 224*4+256 = 1152B，所以分配 1280B（5 个 256B 分段）
constexpr uint32_t UB_RESCALE_SCRATCH_SIZE = 1280U; // [320] float

// 【Gather 索引表】128 B（row-major 重排用），独占以免与 lane 索引向量冲突
constexpr uint32_t UB_GATHER_IDX_BASE = UB_RESCALE_SCRATCH_BASE + UB_RESCALE_SCRATCH_SIZE;
constexpr uint32_t UB_GATHER_IDX_SIZE = 256U;

constexpr uint32_t UB_TOTAL_SIZE = UB_GATHER_IDX_BASE + UB_GATHER_IDX_SIZE;
constexpr uint32_t UB_CAPACITY_SIZE = 253952U;

// V2 输出暂存：acc(fp32) -> bf16 行主序，32 行 x 128 列 x 2B = 8192B（分两批落 GM）
constexpr uint32_t UB_V2OUT_BASE = UB_TOTAL_SIZE;
constexpr uint32_t UB_V2OUT_SIZE = 8192U;
// V2 的 bf16 交织还原索引：128 个 uint16，idx[j] = (j < 64) ? 2j : 2(j-64)+1
constexpr uint32_t UB_V2IDX_BASE = UB_V2OUT_BASE + UB_V2OUT_SIZE;
constexpr uint32_t UB_V2IDX_SIZE = 256U;
static_assert(UB_V2IDX_BASE + UB_V2IDX_SIZE <= UB_CAPACITY_SIZE, "UB v2 staging exceeds capacity");

// V2 的跨 S2 块重缩放因子 = 本 task 各 subLoop 因子的乘积 = 2^(K_prev_task − K_cur_task)，下标 loop %
// PRELOAD_TASK_CACHE_NUM（= 4）
constexpr uint32_t UB_TASKFACTOR_BASE = UB_V2IDX_BASE + UB_V2IDX_SIZE;
constexpr uint32_t UB_TASKFACTOR_SLOT_SIZE = 256U;                // [64] float
constexpr uint32_t UB_TASKFACTOR_BUFCNT = PRELOAD_TASK_CACHE_NUM; // 4：V2 晚 PRELOAD_N 个 task 读
constexpr uint32_t UB_TASKFACTOR_SIZE = UB_TASKFACTOR_SLOT_SIZE * UB_TASKFACTOR_BUFCNT;
static_assert(UB_TASKFACTOR_BASE + UB_TASKFACTOR_SIZE <= UB_CAPACITY_SIZE, "UB taskfactor exceeds capacity");

// [LSE] softmax log-sum-exp 暂存：[64] float = 256B（行块 LSE 结果；VF StoreAlign 整 VL 写 256B）
//   + 256B 余量，接在 taskFactor 之后（末端与容量关系见下方 static_assert）
// UB 布局末端由下方 static_assert 保证不越界（UB_CAPACITY_SIZE 为硬件上限）
constexpr uint32_t UB_LSE_BASE = UB_TASKFACTOR_BASE + UB_TASKFACTOR_SIZE;
constexpr uint32_t UB_LSE_SIZE = 512U;
static_assert(UB_LSE_BASE + UB_LSE_SIZE <= UB_CAPACITY_SIZE, "UB lse staging exceeds capacity");

static_assert(UB_TOTAL_SIZE <= UB_CAPACITY_SIZE, "UB layout exceeds capacity");

constexpr uint8_t SYNC_MODE_4 = 4; // 模式 4：AIV 侧 0–15、AIC 侧 0–31

// ===== metadata 头索引（与 AICPU 侧 quant_flash_attn_metadata_aicpu 对齐）=====
constexpr uint32_t META_HEAD_SECTION_NUM_INDEX = 0U;
constexpr uint32_t META_HEAD_IS_FD_INDEX = 1U;
constexpr uint32_t META_HEAD_M_BASE_SIZE_INDEX = 2U;
constexpr uint32_t META_HEAD_S2_BASE_SIZE_INDEX = 3U;
constexpr uint32_t META_HEAD_AIC_NUM_INDEX = 4U;
constexpr uint32_t META_HEAD_AIV_NUM_INDEX = 5U;
constexpr uint32_t META_HEAD_NEED_INIT_OUTPUT_INDEX = 15U;

// metadata 头总字数（与 AICPU 侧 HEAD_METADATA_SIZE = 16 对齐，NEED_INIT_OUTPUT_INDEX = 15 在内）
constexpr uint32_t META_HEAD_U32_NUM = 16U;
static_assert(META_HEAD_U32_NUM == META_HEAD_NEED_INIT_OUTPUT_INDEX + 1U,
              "META_HEAD_U32_NUM must cover NEED_INIT_OUTPUT_INDEX");

// ===== ConstInfo：整个核只读一次的信息 =====
struct ConstInfo {
    // shape（来自 tiling）
    uint32_t bSize = 0;
    uint32_t t1Size = 0;
    uint32_t t2Size = 0;
    uint32_t n2Size = 0;
    uint32_t gSize = 0;
    uint32_t realN2Size = 0; // n2Size * gSize
    uint32_t realGSize = 1;  // 本仓不合轴：恒为 1
    uint32_t s1Size = 0;
    uint32_t s2Size = 0;
    uint32_t dSize = 0;
    uint32_t dSizeV = 0;
    uint32_t cuSeqLensQSize = 0;
    uint32_t cuSeqLensKvSize = 0;
    uint32_t seqUsedQSize = 0;
    uint32_t seqUsedKvSize = 0;
    float scaleValue = 1.0f;
    uint32_t coreNum = 0;
    bool isSoftmaxLseEnable = false;
    bool needInitOutput = false;

    // metadata 头（AICPU 生成）
    uint32_t metaMBaseSize = 0;
    uint32_t metaS2BaseSize = 0;
    uint32_t sectionNum = 0;
    uint32_t metaAicNum = 0;
    uint32_t metaAivNum = 0;

    // 核信息
    uint32_t aicIdx = 0;
    uint32_t aivIdx = 0;
    uint32_t subBlockIdx = 0; // AIV 子核号：0 → S1 前半，1 → S1 后半
};

// ===== RunInfo：一个 task 的信息 =====
struct RunInfoMxfp8SoftmaxFp16 {
    uint32_t loop = 0;    // 全局任务编号，用于 PRELOAD_TASK_CACHE_NUM 取模索引
    uint32_t mloop = 0;   // 当前处理第几行 [bN2, gS1]，rowSlot = mloop % PRELOAD_TASK_CACHE_NUM
    bool isValid = false; // 当前 RunInfo 缓冲是否有效

    uint32_t bIdx = 0;      // batch 索引
    uint32_t n2Idx = 0;     // head 索引（折叠头 bN2 % realN2Size）
    uint32_t s1Idx = 0;     // S1 轴 token 索引
    uint32_t s2Idx = 0;     // S2 轴起始 token 索引
    uint32_t realN2Idx = 0; // 折叠头索引（realN2 = n2Size×G），common 层 offsetCalculator 寻址用
    uint32_t gS1Idx = 0;    // G 与 S1 合并后的行索引（realGSize==1 时等于 s1Idx）

    uint32_t actMSize = 0;                 // 当前切块 M 轴实际长度（<= S1_BASE_NUM）
    uint32_t actMSizeAlign16 = 0;          // 对齐到 16（C1 分形粒度；Mmad.m 与 Fixpipe.srcStride 同源）
    uint32_t actSingleLoopS2Size = 0;      // 当前 S2 分块实际长度（<= S2_BASE_NUM）
    uint32_t actSingleLoopS2SizeAlign = 0; // 对齐到 32
    uint32_t actVecS1Size = 0;             // 本 AIV 核负责的 S1 行数（<= S1_SUB_BLOCK_NUM）

    bool isFirstS2Loop = false; // 该 [bN2, gS1] 行的首个 S2 分块
    bool isLastS2Loop = false;  // 该 [bN2, gS1] 行的最后一个 S2 分块

    // V1 维护的 softmax 在线状态（跨 subLoop 与跨 S2 分块累积），rowSlot = mloop % PRELOAD_TASK_CACHE_NUM（共 4 份）
    uint32_t rowSlot = 0; // 行级状态缓冲 rowSumUB / accMaxUB 的编号

    // P 的 L1 缓冲共 PRELOAD_N 份、按 loop 轮转复用；覆盖前需等 AIC 发 P_FREE
    uint32_t pSlot = 0;
};

#endif // CRA_LFD_QUANT_FLASH_ATTN_COMMON_DEF_MXFP8_SOFTMAX_FP16_H_
