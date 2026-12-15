/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file quant_flash_attn_common_def.h
 * \brief
 */

#ifndef QUANT_FLASH_ATTN_COMMON_DEF_H_
#define QUANT_FLASH_ATTN_COMMON_DEF_H_

#include "quant_flash_attn_template_tiling_key.h"
#include "../../common/op_kernel/memcopy/parser.h"

namespace QFA_KERNEL {

constexpr float FLOAT_ZERO = 0;
// BUFFER 的字节数
static constexpr uint32_t BUFFER_SIZE_BYTE_32B = 32U;
static constexpr uint32_t BUFFER_SIZE_BYTE_64B = 64U;
static constexpr uint32_t BUFFER_SIZE_BYTE_256B = 256U;
static constexpr uint32_t BUFFER_SIZE_BYTE_512B = 512U;
static constexpr uint32_t BUFFER_SIZE_BYTE_1K = 1024U;
static constexpr uint32_t BUFFER_SIZE_BYTE_2K = 2048U;
static constexpr uint32_t BUFFER_SIZE_BYTE_4K = 4096U;
static constexpr uint32_t BUFFER_SIZE_BYTE_8K = 8192U;
static constexpr uint32_t BUFFER_SIZE_BYTE_16K = 16384U;
static constexpr uint32_t BUFFER_SIZE_BYTE_32K = 32768U;
static constexpr uint32_t BUFFER_SIZE_BYTE_64K = 65536U;
static constexpr uint32_t BUFFER_SIZE_BYTE_128K = 131072U;

// ===== MxFP4 DN/ND 基础尺寸与硬件对齐常量（参考 MxFP8 common_def 风格统一定义）=====
static constexpr uint32_t M_BASE_SIZE = 128U;
static constexpr uint32_t S1_BASE_SIZE = M_BASE_SIZE;
static constexpr uint32_t S2_BASE_SIZE = 256U;
static constexpr uint32_t D_BASE_SIZE = 128U;
static constexpr uint32_t DV_BASE_SIZE = 128U;
static constexpr uint32_t S1_SUB_BLOCK_SIZE = M_BASE_SIZE / 2U; // 64：单个 AIV 承担的 M 行数
static constexpr uint32_t AIV_SUB_BLOCK_NUM = 2U;               // AIC:AIV = 1:2
static constexpr uint32_t AIV_EVENT_ID_OFFSET = 16U;            // SYNC_MODE_4 子块跨核事件偏移
static constexpr uint32_t ND_MAX_M_ROWS = 64U;        // ND 模板 M 维上限（与 host 端 ND_MAX_M_ROWS 一致）
static constexpr uint32_t QK_L0_S2_SPLIT_SIZE = 128U; // C1 单次 L0 S2 切片长度

static constexpr uint32_t FRACTAL_M_SIZE = 16U;     // 分形行/列粒度
static constexpr uint32_t FRACTAL_M_SHIFT = 4U;     // log2(16)
static constexpr uint32_t C0_BYTES = 32U;           // L1/L0 C0 块字节数
static constexpr uint32_t C0_SHIFT = 5U;            // log2(32)
static constexpr uint32_t MXFP_GROUP_SIZE = 32U;    // MxFP4 每 32 元素共享 1 个 e8m0 scale
static constexpr uint32_t V_SCALE_GROUP_SIZE = 64U; // V scale 64-token 打包粒度
static constexpr uint32_t V_SCALE_GROUP_SHIFT = 6U; // log2(64)
static constexpr uint32_t FP4_ELEMS_PER_BYTE = 2U;  // 2 个 fp4_e2m1 元素占 1B
static constexpr uint32_t FP4_ROW_BYTES_D128 = D_BASE_SIZE / FP4_ELEMS_PER_BYTE;             // 64B
static constexpr uint32_t K_SCALE_ROW_BYTES_D128 = D_BASE_SIZE / MXFP_GROUP_SIZE;            // 4B
static constexpr uint32_t PA_NZ_KSCALE_CELL_BYTES = FRACTAL_M_SIZE * K_SCALE_ROW_BYTES_D128; // 64B (16 tokens * 4B)
static constexpr uint32_t PA_NZ_D1_PLANES = D_BASE_SIZE / (MXFP_GROUP_SIZE * 2U);            // 2 (D/64)
static constexpr uint32_t PA_NZ_VSCALE_D3_PLANES = D_BASE_SIZE / FRACTAL_M_SIZE;             // 8
static constexpr uint32_t S2_LOOP_BATCH = 16U; // 每 16 个 softmax 循环组成一个 pscale tile 批次

static constexpr uint32_t L1_Q_BUFCNT = 1U;
static constexpr uint32_t L1_KV_BUFCNT = 4U;
static constexpr uint32_t L1_P_BUFCNT = 20U;
static constexpr uint32_t TILE_MAX_BUFCNT = 4U;
static constexpr uint32_t UPDATE_SCALE_BUFCNT = 4U;
static constexpr uint32_t PSCALE_SRC_STRIDE = 5U; // pscale 网格：4 个 y 单元 + 1 pad
static constexpr uint32_t L1_SINGLE_GLOBAL_MAX_ELEMS = M_BASE_SIZE;
static constexpr uint32_t SINGLE_PSCALE_BYTES = C0_BYTES * PSCALE_SRC_STRIDE * 8U; // 1280B
static constexpr uint32_t SINGLE_GROUP_MAX_ELEMS = 4U * M_BASE_SIZE;               // 512 half
static constexpr uint32_t ND_IDX_BYTES = 3328U;
static constexpr uint32_t DN_IDX_BYTES = 256U;
static constexpr uint32_t ND_P_CHUNK_BYTES = ND_MAX_M_ROWS * FP4_ROW_BYTES_D128;  // 64 行 x 64B
static constexpr uint32_t ND_S_CHUNK_ELEMS = ND_MAX_M_ROWS * QK_L0_S2_SPLIT_SIZE; // 64 行 x 128 half

// 硬件存储容量上限
static constexpr uint32_t L1_CAPACITY_SIZE = 512U * 1024U;
static constexpr uint32_t L0A_CAPACITY_SIZE = 64U * 1024U;
static constexpr uint32_t L0B_CAPACITY_SIZE = 64U * 1024U;
static constexpr uint32_t L0C_CAPACITY_SIZE = 256U * 1024U;
static constexpr uint32_t UB_CAPACITY_SIZE = 253952U;

// metadata 头索引（与 AICPU 侧对齐）
static constexpr uint32_t META_HEAD_U32_NUM = 16U;
static constexpr uint32_t META_HEAD_SECTION_NUM_INDEX = 0U;
static constexpr uint32_t META_HEAD_IS_FD_INDEX = 1U;

// ===== 统一位运算对齐工具 =====
__aicore__ inline constexpr uint32_t AlignUp2(uint32_t x)
{
    return (x + 1U) & ~1U;
}
__aicore__ inline constexpr uint32_t AlignUp4(uint32_t x)
{
    return (x + 3U) & ~3U;
}
__aicore__ inline constexpr uint32_t AlignUp8(uint32_t x)
{
    return (x + 7U) & ~7U;
}
__aicore__ inline constexpr uint32_t AlignUp16(uint32_t x)
{
    return (x + 15U) & ~15U;
}
__aicore__ inline constexpr uint32_t AlignUp32(uint32_t x)
{
    return (x + 31U) & ~31U;
}
__aicore__ inline constexpr uint32_t AlignUp64(uint32_t x)
{
    return (x + 63U) & ~63U;
}
__aicore__ inline constexpr uint32_t AlignUp128(uint32_t x)
{
    return (x + 127U) & ~127U;
}

// ===== 编译期 L1 / L0 / UB 内存布局（Cube 与 Vector 共享唯一数据源，避免重复计算与偏移漂移）=====
template <bool IS_ND>
struct QfaMxfp4MemLayout {
    // ----- L1 -----
    static constexpr uint32_t L1_P_SLOT_SIZE =
        (IS_ND ? ND_MAX_M_ROWS : M_BASE_SIZE) * S2_BASE_SIZE / FP4_ELEMS_PER_BYTE; // ND: 8K, DN: 16K
    static constexpr uint32_t L1_P_DESCALE_SLOT_SIZE =
        M_BASE_SIZE * 2U * (S2_BASE_SIZE / V_SCALE_GROUP_SIZE + 1U);                                  // 1.25K
    static constexpr uint32_t L1_Q_SLOT_SIZE = M_BASE_SIZE * D_BASE_SIZE / FP4_ELEMS_PER_BYTE;        // 8K
    static constexpr uint32_t L1_Q_DESCALE_SLOT_SIZE = M_BASE_SIZE * (D_BASE_SIZE / MXFP_GROUP_SIZE); // 0.5K
    static constexpr uint32_t L1_KV_SLOT_SIZE =
        (S2_BASE_SIZE * 2U) * D_BASE_SIZE / FP4_ELEMS_PER_BYTE; // 32K (s2 pair max 512 rows)
    static constexpr uint32_t L1_KV_DESCALE_SLOT_SIZE = (S2_BASE_SIZE * 2U) * (D_BASE_SIZE / MXFP_GROUP_SIZE);   // 2K
    static constexpr uint32_t L1_VSUM_SIZE = S2_BASE_SIZE * (D_BASE_SIZE + FRACTAL_M_SIZE) / FP4_ELEMS_PER_BYTE; // 18K
    static constexpr uint32_t L1_VSCALE_SUM_SIZE =
        (S2_BASE_SIZE / V_SCALE_GROUP_SIZE) * ((D_BASE_SIZE + FRACTAL_M_SIZE) / FRACTAL_M_SIZE) * C0_BYTES; // 1.125K
    static constexpr uint32_t L1_GLOBAL_MAX_ELEMS =
        L1_SINGLE_GLOBAL_MAX_ELEMS * AIV_SUB_BLOCK_NUM * TILE_MAX_BUFCNT; // 1024 half
    static constexpr uint32_t L1_GLOBAL_MAX_BYTES = L1_GLOBAL_MAX_ELEMS * sizeof(uint16_t);

    static constexpr uint32_t L1_P_BASE = 0U;
    static constexpr uint32_t L1_P_DESCALE_BASE = L1_P_BASE + L1_P_SLOT_SIZE * L1_P_BUFCNT;
    static constexpr uint32_t L1_Q_BASE = L1_P_DESCALE_BASE + L1_P_DESCALE_SLOT_SIZE * L1_P_BUFCNT;
    static constexpr uint32_t L1_Q_DESCALE_BASE = L1_Q_BASE + L1_Q_SLOT_SIZE * L1_Q_BUFCNT;
    static constexpr uint32_t L1_KV_BASE = L1_Q_DESCALE_BASE + L1_Q_DESCALE_SLOT_SIZE * L1_Q_BUFCNT;
    static constexpr uint32_t L1_KV_DESCALE_BASE = L1_KV_BASE + L1_KV_SLOT_SIZE * L1_KV_BUFCNT;
    static constexpr uint32_t L1_VSUM_BASE = L1_KV_DESCALE_BASE + L1_KV_DESCALE_SLOT_SIZE * L1_KV_BUFCNT;
    static constexpr uint32_t L1_VSCALE_SUM_BASE = L1_VSUM_BASE + L1_VSUM_SIZE;
    static constexpr uint32_t L1_GLOBAL_MAX_BASE = L1_VSCALE_SUM_BASE + L1_VSCALE_SUM_SIZE;
    static constexpr uint32_t L1_TOTAL_SIZE = L1_GLOBAL_MAX_BASE + L1_GLOBAL_MAX_BYTES;
    static_assert(L1_TOTAL_SIZE <= L1_CAPACITY_SIZE, "L1 layout exceeds capacity");

    // ----- L0A / L0B / L0C -----
    static constexpr uint32_t QK_L0A_SLOT_SIZE = M_BASE_SIZE * D_BASE_SIZE / FP4_ELEMS_PER_BYTE; // 8K
    static constexpr uint32_t QK_L0B_SLOT_SIZE = M_BASE_SIZE * D_BASE_SIZE / FP4_ELEMS_PER_BYTE; // 8K
    static constexpr uint32_t QK_L0C_SLOT_SIZE = M_BASE_SIZE * M_BASE_SIZE * sizeof(float);      // 64K
    static constexpr uint32_t QK_L0AB_BUFCNT = 2U;
    static constexpr uint32_t QK_L0C_BUFCNT = 2U;

    static constexpr uint32_t PV_L0A_SLOT_SIZE = L1_VSUM_SIZE;                                                 // 18K
    static constexpr uint32_t PV_L0B_SLOT_SIZE = L1_VSUM_SIZE;                                                 // 18K
    static constexpr uint32_t PV_L0C_SLOT_SIZE = (D_BASE_SIZE + FRACTAL_M_SIZE) * M_BASE_SIZE * sizeof(float); // 72K
    static constexpr uint32_t PV_L0AB_BUFCNT = 2U;
    static constexpr uint32_t PV_L0C_BUFCNT = 1U;

    static constexpr uint32_t L0A_QK_BASE = 0U;
    static constexpr uint32_t L0A_PV_BASE = L0A_QK_BASE + QK_L0A_SLOT_SIZE * QK_L0AB_BUFCNT;
    static constexpr uint32_t L0A_TOTAL_SIZE = L0A_PV_BASE + PV_L0A_SLOT_SIZE * PV_L0AB_BUFCNT;
    static constexpr uint32_t L0B_QK_BASE = 0U;
    static constexpr uint32_t L0B_PV_BASE = L0B_QK_BASE + QK_L0B_SLOT_SIZE * QK_L0AB_BUFCNT;
    static constexpr uint32_t L0B_TOTAL_SIZE = L0B_PV_BASE + PV_L0B_SLOT_SIZE * PV_L0AB_BUFCNT;
    static constexpr uint32_t L0C_QK_BASE = 0U;
    static constexpr uint32_t L0C_PV_BASE = L0C_QK_BASE + QK_L0C_SLOT_SIZE * QK_L0C_BUFCNT;
    static constexpr uint32_t L0C_TOTAL_SIZE = L0C_PV_BASE + PV_L0C_SLOT_SIZE * PV_L0C_BUFCNT;
    static_assert(L0A_TOTAL_SIZE <= L0A_CAPACITY_SIZE, "L0A layout exceeds capacity");
    static_assert(L0B_TOTAL_SIZE <= L0B_CAPACITY_SIZE, "L0B layout exceeds capacity");
    static_assert(L0C_TOTAL_SIZE <= L0C_CAPACITY_SIZE, "L0C layout exceeds capacity");

    // ----- UB -----
    static constexpr uint32_t UB_S_ELEMS = (IS_ND ? ND_MAX_M_ROWS : M_BASE_SIZE) * S2_BASE_SIZE;
    static constexpr uint32_t UB_S_BUFCNT = 2U;
    static constexpr uint32_t UB_S_BYTES = UB_S_ELEMS * UB_S_BUFCNT * sizeof(uint16_t);

    static constexpr uint32_t UB_PV_ELEMS = D_BASE_SIZE * S1_SUB_BLOCK_SIZE;
    static constexpr uint32_t UB_PV_BUFCNT = 1U;
    static constexpr uint32_t UB_PV_BYTES = UB_PV_ELEMS * UB_PV_BUFCNT * sizeof(float);

    static constexpr uint32_t UB_ROWSUM_ELEMS = S1_SUB_BLOCK_SIZE;
    static constexpr uint32_t UB_ROWSUM_BUFCNT = 1U;
    static constexpr uint32_t UB_ROWSUM_BYTES = UB_ROWSUM_ELEMS * UB_ROWSUM_BUFCNT * sizeof(float);

    static constexpr uint32_t UB_P_ELEMS =
        IS_ND ? ((ND_MAX_M_ROWS * S2_BASE_SIZE) > BUFFER_SIZE_BYTE_8K ? (ND_MAX_M_ROWS * S2_BASE_SIZE) :
                                                                        BUFFER_SIZE_BYTE_8K) :
                (S1_SUB_BLOCK_SIZE * S2_BASE_SIZE);
    static constexpr uint32_t UB_P_BUFCNT = 2U;
    static constexpr uint32_t UB_P_BYTES = UB_P_ELEMS * UB_P_BUFCNT * sizeof(uint8_t);
    static constexpr uint32_t UB_S_SLOT_STRIDE_ELEMS = IS_ND ? UB_S_ELEMS : M_BASE_SIZE;
    static constexpr uint32_t UB_P_SLOT_STRIDE_BYTES = IS_ND ? UB_P_ELEMS : S2_BASE_SIZE;

    static constexpr uint32_t UB_ATTN_TRANS_ELEMS = D_BASE_SIZE * S1_SUB_BLOCK_SIZE * 9U / 8U;
    static constexpr uint32_t UB_ATTN_TRANS_BYTES = UB_ATTN_TRANS_ELEMS * sizeof(uint16_t);
    static constexpr uint32_t UB_PSCALE_SLOT_BYTES = SINGLE_PSCALE_BYTES;
    static constexpr uint32_t UB_PSCALE_BUFCNT = 8U;
    static constexpr uint32_t UB_PSCALE_BYTES = UB_PSCALE_SLOT_BYTES * UB_PSCALE_BUFCNT;
    static constexpr uint32_t UB_FD_BUFCNT = 8U;
    static constexpr uint32_t UB_SUM_FD_BYTES = UB_ROWSUM_ELEMS * UB_FD_BUFCNT * sizeof(float);
    static constexpr uint32_t UB_MAX_FD_BYTES = M_BASE_SIZE * UB_FD_BUFCNT * sizeof(uint16_t);
    static_assert(UB_ATTN_TRANS_BYTES + UB_PSCALE_BYTES + UB_SUM_FD_BYTES + UB_MAX_FD_BYTES <= UB_P_BYTES,
                  "UB reuse area exceeds P buffer");

    static constexpr uint32_t UB_ATTN_OUT_ELEMS = D_BASE_SIZE * S1_SUB_BLOCK_SIZE;
    static constexpr uint32_t UB_ATTN_OUT_BUFCNT = 1U;
    static constexpr uint32_t UB_ATTN_OUT_BYTES = UB_ATTN_OUT_ELEMS * UB_ATTN_OUT_BUFCNT * sizeof(float);

    static constexpr uint32_t UB_MAX_ELEMS = M_BASE_SIZE;
    static constexpr uint32_t UB_PEER_MAX_BUFCNT = TILE_MAX_BUFCNT;
    static constexpr uint32_t UB_PEER_GLOBAL_MAX_ELEMS = UB_MAX_ELEMS * UB_PEER_MAX_BUFCNT;
    static constexpr uint32_t UB_PEER_GLOBAL_MAX_BYTES = UB_PEER_GLOBAL_MAX_ELEMS * sizeof(uint16_t);
    static constexpr uint32_t UB_SOFTMAX_MAX_BYTES = UB_MAX_ELEMS * sizeof(uint16_t);
    static constexpr uint32_t UB_LOCAL_GROUP_MAX_ELEMS = SINGLE_GROUP_MAX_ELEMS;
    static constexpr uint32_t UB_LOCAL_GROUP_MAX_BUFCNT = L1_P_BUFCNT;
    static constexpr uint32_t UB_LOCAL_GROUP_MAX_BYTES =
        UB_LOCAL_GROUP_MAX_ELEMS * UB_LOCAL_GROUP_MAX_BUFCNT * sizeof(uint16_t);
    static constexpr uint32_t UB_LOCAL_GLOBAL_MAX_BYTES = UB_MAX_ELEMS * TILE_MAX_BUFCNT * sizeof(uint16_t);
    static constexpr uint32_t UB_UPDATE_SCALE_ELEMS = S1_SUB_BLOCK_SIZE;
    static constexpr uint32_t UB_UPDATE_SCALE_BYTES = UB_UPDATE_SCALE_ELEMS * UPDATE_SCALE_BUFCNT * sizeof(float);
    static constexpr uint32_t UB_ND2NZ_IDX_BYTES = IS_ND ? ND_IDX_BYTES : DN_IDX_BYTES;
    static constexpr uint32_t UB_ND_MAX_STAGE_ELEMS = M_BASE_SIZE * 4U; // [M][4] half
    static constexpr uint32_t UB_ND_MAX_STAGE_BYTES = IS_ND ? (UB_ND_MAX_STAGE_ELEMS * sizeof(uint16_t)) : 0U;
    static constexpr uint32_t UB_FD_MAX_STAGE_ELEMS = S1_SUB_BLOCK_SIZE;
    static constexpr uint32_t UB_FD_MAX_STAGE_BYTES = UB_FD_MAX_STAGE_ELEMS * sizeof(float);

    static constexpr uint32_t UB_MM1_RES_BASE = 0U;
    static constexpr uint32_t UB_MM2_RES_BASE = UB_MM1_RES_BASE + UB_S_BYTES;
    static constexpr uint32_t UB_LOCAL_ROWSUM_BASE = UB_MM2_RES_BASE + UB_PV_BYTES;
    static constexpr uint32_t UB_GLOBAL_ROWSUM_BASE = UB_LOCAL_ROWSUM_BASE + UB_ROWSUM_BYTES;
    static constexpr uint32_t UB_VEC1_RES_BASE = UB_GLOBAL_ROWSUM_BASE + UB_ROWSUM_BYTES;
    // 与 vec1ResUB 分时复用的子段
    static constexpr uint32_t UB_ATTN_TRANS_BASE = UB_VEC1_RES_BASE;
    static constexpr uint32_t UB_PSCALE_BASE = UB_ATTN_TRANS_BASE + UB_ATTN_TRANS_BYTES;
    static constexpr uint32_t UB_SUM_FD_BASE = UB_PSCALE_BASE + UB_PSCALE_BYTES;
    static constexpr uint32_t UB_MAX_FD_BASE = UB_SUM_FD_BASE + UB_SUM_FD_BYTES;

    static constexpr uint32_t UB_ATTN_OUT_BASE = UB_VEC1_RES_BASE + UB_P_BYTES;
    static constexpr uint32_t UB_PEER_GLOBAL_MAX_BASE = UB_ATTN_OUT_BASE + UB_ATTN_OUT_BYTES;
    static constexpr uint32_t UB_SOFTMAX_MAX_BASE = UB_PEER_GLOBAL_MAX_BASE + UB_PEER_GLOBAL_MAX_BYTES;
    static constexpr uint32_t UB_LOCAL_GROUP_MAX_BASE = UB_SOFTMAX_MAX_BASE + UB_SOFTMAX_MAX_BYTES;
    static constexpr uint32_t UB_LOCAL_GLOBAL_MAX_BASE = UB_LOCAL_GROUP_MAX_BASE + UB_LOCAL_GROUP_MAX_BYTES;
    static constexpr uint32_t UB_UPDATE_SCALE_BASE = UB_LOCAL_GLOBAL_MAX_BASE + UB_LOCAL_GLOBAL_MAX_BYTES;
    static constexpr uint32_t UB_ND2NZ_IDX_BASE = UB_UPDATE_SCALE_BASE + UB_UPDATE_SCALE_BYTES;
    static constexpr uint32_t UB_ND_MAX_STAGE_BASE = UB_ND2NZ_IDX_BASE + UB_ND2NZ_IDX_BYTES;
    // ND 独占区紧接 ndMaxStageUB 之后（按字节偏移，避免与 ndMaxStageUB 后半区重叠）；DN 借用 vec1Res 尾部空闲 4KB
    static constexpr uint32_t UB_FD_MAX_STAGE_BASE =
        IS_ND ? (UB_ND_MAX_STAGE_BASE + UB_ND_MAX_STAGE_BYTES) : (UB_ATTN_OUT_BASE - BUFFER_SIZE_BYTE_4K);
    static constexpr uint32_t UB_TOTAL_SIZE =
        IS_ND ? (UB_FD_MAX_STAGE_BASE + UB_FD_MAX_STAGE_BYTES) : (UB_ND2NZ_IDX_BASE + UB_ND2NZ_IDX_BYTES);
    static_assert(UB_TOTAL_SIZE <= UB_CAPACITY_SIZE, "UB layout exceeds capacity");

    // 清零输出时复用 UB 前段连续区
    static constexpr uint32_t UB_INIT_OUTPUT_BYTES = UB_S_BYTES + UB_PV_BYTES + 2U * UB_ROWSUM_BYTES + UB_P_BYTES +
                                                     UB_ATTN_OUT_BYTES + UB_SOFTMAX_MAX_BYTES + UB_SOFTMAX_MAX_BYTES +
                                                     UB_LOCAL_GROUP_MAX_BYTES;
    static_assert(UB_INIT_OUTPUT_BYTES <= UB_CAPACITY_SIZE, "UB init output chunk exceeds capacity");

    // FD 第二阶段 UB 布局（与 FA 分时复用，SyncAll 隔离）
    static constexpr uint32_t FD_UB_BASE = 229888U;
};

#ifndef SET_MARK2_JSELF
#define SET_MARK2_JSELF
__aicore__ inline void set_mark(uint64_t v)
{
    __asm__ __volatile__("");
    asm volatile("MOV COND, %0\n" : "+l"(v));
    __asm__ __volatile__("");
}
#endif

struct CommonConstInfo {
    /* 轴长度 */
    uint32_t bSize = 0;
    uint64_t t1Size = 0;
    uint64_t t2Size = 0;
    uint32_t dSize = 0;
    uint32_t dSizeV = 0;
    uint32_t dBasicBlock = 0;
    uint32_t gSize = 0; /* g轴的大小 */
    uint32_t n2Size = 0;
    uint32_t gRealSize = 1;
    uint64_t s1Size = 0;          /* s1总大小 */
    uint64_t s2Size = 0;          /* s2总大小 */
    uint32_t qCuSeqLensSize = 0;  /* 用户输入的cu_seqlens_q的长度 */
    uint32_t kvCuSeqLensSize = 0; /* 用户输入的cu_seqlens_kv的长度 */
    uint32_t qSeqUsedSize = 0;    /* 用户输入的seqused_q的长度 */
    uint32_t kvSeqUsedSize = 0;   /* 用户输入的seqused_kv的长度 */
    uint64_t maxSeqlenQ = 0; /* seqUsed/cuSeq 为空时每个 batch 的实际序列长度 (区别于 s1Size 物理维) */
    uint64_t maxSeqlenKv = 0; /* seqUsed/cuSeq 为空时每个 batch 的实际序列长度 (区别于 s2Size 物理维) */

    /* FA kernel meta */
    uint32_t bN2Start = 0;
    uint32_t bN2End = 0;
    uint32_t gS1OStart = 0;
    uint32_t gS1OEnd = 0;
    uint32_t s2OStart = 0;
    uint32_t s2OEnd = 0;
    uint32_t coreFirstTmpOutWsPos = 0;

    /* mask */
    uint32_t sparseMode = 0;
    uint32_t attenMaskS1Size = 0;
    uint32_t attenMaskS2Size = 0;
    int64_t preTokens = 0;
    int64_t nextTokens = 0;
    float scaleValue = 0.0;

    /* 核信息 */
    uint32_t aicIdx = 0;
    uint32_t aivIdx = 0;
    uint8_t subBlockIdx = 0;
    uint32_t coreNum = 0;

    /* FA中间结果写出workspace信息 */
    uint32_t accumOutSize = 0;
    uint32_t logSumExpSize = 0;
};

// paLayoutType 存 host FiaLayout 枚举原始值 (fia_tiling_shape.h)
constexpr uint32_t PA_LAYOUT_BBND = 23; // FiaLayout::BnBsND, 块内 (Bs, N, D)
constexpr uint32_t PA_LAYOUT_BNBD = 12; // FiaLayout::BnNBsD, 块内 (N, Bs, D)
constexpr uint32_t PA_LAYOUT_NZ = 3;    // FiaLayout::NZ,     块内 (D/32, Bs, 16B) fp4 物理分形

struct PAConstInfo {
    uint32_t blockSize = 0;
    uint32_t maxBlockNumPerBatch = 0;
    uint32_t paLayoutType = 0;
};

struct LseConstInfo {
    bool isSoftmaxLseEnable = false;
};

struct SinkConstInfo {
    bool learnableSinkFlag = false;
};

struct ConstInfo : CommonConstInfo, PAConstInfo, LseConstInfo, SinkConstInfo {};

// N_kv: 摊平 n2Size=N_q 需除 gRealSize; S1G 合轴 (gSize>1) n2Size 即 N_kv
__aicore__ inline constexpr uint32_t QfaKvHeadNum(uint32_t n2Size, uint32_t gSize, uint32_t gRealSize)
{
    return (gSize > 1) ? n2Size : n2Size / gRealSize;
}

struct CubeRunInfo {
    uint32_t loop = 0;
    bool isValid = false;
    bool isFirstS2Loop = false;
    bool isLastS2Loop = false;
    bool isUpdatePScale = false;
    bool isC2Sync = false;
    uint32_t tileMaxIdx = 0;
    uint32_t pscaleNum = 0;

    uint32_t bIdx = 0;
    uint32_t n2Idx = 0;
    uint32_t kvHeadIdx = 0;
    uint32_t gS1Idx = 0;
    uint32_t s2Idx = 0;
    uint32_t actMSize = 0;
    uint32_t actMSizeAlign128 = 0;

    uint32_t actSingleLoopS2Size = 0;
    uint32_t actSingleLoopS2SizeAlign = 0;
    uint32_t actSingleLoopS2SizeAlign16 = 0;
    uint32_t actSingleLoopS2SizeAlign64 = 0;

    uint32_t pairKVCopyS2Size = 0;
    bool prefetched = false;
};

struct VecRunInfo {
    uint32_t loop = 0;
    bool isValid = false;
    bool isFirstS2Loop = false;
    bool isLastS2Loop = false;
    bool isUpdatePScale = false;
    bool isC2Sync = false;
    uint32_t s2FirstStartVecCore = 0;
    uint32_t tileMaxIdx = 0;
    uint32_t pscaleNum = 0;
    bool isS2FirstTilePerCore = false;

    uint32_t bIdx = 0;
    uint32_t n2Idx = 0;
    uint32_t gS1Idx = 0;
    uint32_t curS2LoopIdx = 0;
    uint32_t actMSize = 0;
    uint32_t updateScaleNum = 0;

    uint32_t actSingleLoopS2Size = 0;
    uint32_t actSingleLoopS2SizeAlign = 0;
    uint32_t actSingleLoopS2SizeAlign64 = 0;

    // FD: 本行 S2 区间为完整 S2 真子区间时 partial 写 workspace 槽 faTmpOutWsPos
    bool isS2SplitCore = false;
    uint32_t faTmpOutWsPos = 0;

    // CAUSAL: 逐行阈值 t = (maskBase + kvRow) * gSize - maskRem, lane < t 置 -inf (S1G 合轴 M 行 r=t*G+g)
    // maskRem = tile 起始行号 gS1*mBaseSize 对 gSize 取余: 逐行阈值按全局行号 r = gS1*mBaseSize + lane 折算
    int32_t maskBase = 0;
    int32_t maskRem = 0;
};

// kernel stream related struct
struct FDparams {
    uint32_t fdCoreEnable = 0;
    uint32_t fdBN2Idx = 0;
    uint32_t fdMIdx = 0;
    uint32_t fdS2SplitNum = 0;
    uint32_t mStart = 0;
    uint32_t mLen = 0;
    uint32_t fdWorkspaceIdx = 0;
};

template <QFA_LAYOUT LAYOUT_Q, typename SEQLEN_T>
class SeqLensTool {
public:
    ActualSeqLensParser<ActualSeqLensMode::ACCUM, SEQLEN_T, true> cuSeqLensParser;
    ActualSeqLensParser<ActualSeqLensMode::BY_BATCH, SEQLEN_T, false> seqUsedParser;

    __aicore__ inline void Init(__gm__ uint8_t* cuSeqLensGmAddr, uint32_t cuSeqLensDims, __gm__ uint8_t* seqUsedGmAddr,
                                uint32_t seqUsedDims, uint64_t defaultSeqUsedVal)
    {
        cuSeqLensParser.Init(cuSeqLensGmAddr, cuSeqLensDims, seqUsedGmAddr, seqUsedDims);
        seqUsedParser.Init(seqUsedGmAddr, seqUsedDims, defaultSeqUsedVal);
    }

    __aicore__ inline uint64_t GetActualSeqLength(uint32_t bIdx) const
    {
        if constexpr (LAYOUT_Q == QFA_LAYOUT::TND) {
            return cuSeqLensParser.GetActualSeqLength(bIdx);
        } else {
            return seqUsedParser.GetActualSeqLength(bIdx);
        }
    }
};

} // namespace QFA_KERNEL

#endif
