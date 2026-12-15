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
 * \file mega_moe_tiling_a2a3.h
 * \brief
 */

#ifndef ASCENDC_MEGA_MOE_TILING_H
#define ASCENDC_MEGA_MOE_TILING_H

#include "moe_permute_prologue/moe_permute_prologue_tiling.h"
#include <cstdint>
#ifndef __CCE__
#include <cstdlib>
#endif

#ifdef __CCE__
#define MEGA_MOE_POLICY_HOST_DEVICE __forceinline__[host, aicore]
#else
#define MEGA_MOE_POLICY_HOST_DEVICE
#endif

namespace MegaMoeConfig {
constexpr int64_t DEFAULT_PERMUTE_CHUNK_TOKENS = 1024;
constexpr int64_t BATCHED_PERMUTE_CHUNK_TOKENS = 8192;
constexpr uint64_t A3_SINGLE_HISTOGRAM_MAX_RECV_ROWS = 4096;
constexpr uint32_t A3_BF16_INTERMEDIATE_FACTOR = 3; // GMM1 输出占 2I 列，激活结果占 I 列。

// 接收预算较小时，BF16/W4A8 逐批复用一份专家计数表，减少 workspace 开销。
MEGA_MOE_POLICY_HOST_DEVICE constexpr bool UseSingleA3Histogram(uint64_t recvRoundBudget, bool isW8A8)
{
    return !isW8A8 && recvRoundBudget <= A3_SINGLE_HISTOGRAM_MAX_RECV_ROWS;
}

constexpr int64_t A3_COMM_CHUNK = 2048;

// GMM2 复用 H 列的输入区，GMM1 输出和激活结果另占 3I 列。
MEGA_MOE_POLICY_HOST_DEVICE constexpr bool CompactBf16Rows(uint64_t hidden, uint64_t intermediate)
{
    return intermediate > 0 && hidden > A3_BF16_INTERMEDIATE_FACTOR * intermediate;
}

// 完整通信批按单批最大轮数预留，尾批按实际 token 数对应的最坏接收行数计算。
MEGA_MOE_POLICY_HOST_DEVICE constexpr uint64_t A3RoundTableSlots(uint64_t bs, uint64_t maxRecvRowsPerToken,
                                                                 uint64_t recvRoundBudget, uint64_t maxRoundsPerBatch,
                                                                 uint64_t commChunk = A3_COMM_CHUNK)
{
    const uint64_t fullBatches = bs / commChunk;
    const uint64_t tailTokens = bs % commChunk;
    return fullBatches * maxRoundsPerBatch + (tailTokens * maxRecvRowsPerToken + recvRoundBudget - 1) / recvRoundBudget;
}

enum class Platform : uint32_t {
    A2,
    A3
};

// DeepSeek-V4.1-Flash W4A8 @ Atlas A2, single server: hidden 5120, gate/up 2 * 2304 = 4608,
// 384 routed experts, topK 6, EP8. The sender-side MSD preprocess sizes its UB by hidden, so
// this shape additionally relies on SelectMsdBatchRows (a2_a3_copy_helpers.hpp) to fit 192 KB UB.
MEGA_MOE_POLICY_HOST_DEVICE constexpr bool MatchesDs41W4A8Shape(Platform platform, int64_t hiddenSize,
                                                                int64_t firstProjectionWidth, int64_t expertCount,
                                                                int64_t topK, int64_t epSize)
{
    return platform == Platform::A2 && hiddenSize == 5120 && firstProjectionWidth == 4608 && expertCount == 384 &&
           topK == 6 && epSize == 8;
}

// The operator input checker validates BF16 input before either host or kernel uses this policy.
// firstProjectionWidth is the gate/up output width (2 * intermediate size).
// The list is keyed on platform and shape only: it tells whether a shape may take the batched dispatch
// with some weight type, which is what a caller without weight information (the window estimate in the
// torch extension) needs in order to reserve for the largest chunk. Whether a particular call may take
// the batched dispatch is decided by SupportsBatchedDispatch below.
MEGA_MOE_POLICY_HOST_DEVICE constexpr bool MatchesBatchedDispatchShape(Platform platform, int64_t hiddenSize,
                                                                       int64_t firstProjectionWidth,
                                                                       int64_t expertCount, int64_t topK,
                                                                       int64_t epSize)
{
    const bool small = hiddenSize == 2048 && firstProjectionWidth == 1024 && expertCount == 256 && topK == 8 &&
                       (epSize == 2 || epSize == 4 || epSize == 8);
    const bool large = hiddenSize == 2560 && firstProjectionWidth == 1280 && expertCount == 512 && topK == 10 &&
                       (epSize == 8 || (platform == Platform::A3 && epSize == 16));
    return small || large ||
           MatchesDs41W4A8Shape(platform, hiddenSize, firstProjectionWidth, expertCount, topK, epSize);
}

// Rollback switch of the Atlas A2 W4A8 batched dispatch: MEGA_MOE_DISABLE_BATCHED_DISPATCH=1 keeps the
// legacy (non-batched) dispatch on the same build. It is read on every tiling call and only matters for
// the A2 + W4A8 shapes that the whitelist above admits to the batched dispatch.
#ifndef __CCE__
inline bool BatchedDispatchDisabledByEnv()
{
    const char* env = std::getenv("MEGA_MOE_DISABLE_BATCHED_DISPATCH");
    return env != nullptr && env[0] == '1' && env[1] == '\0';
}
#endif

// Whether a call may take the batched dispatch: a listed shape together with the types it was validated
// for. The BF16 output is required for every shape. The DeepSeek-V4.1-Flash entry on Atlas A2 is open to
// W4A8 weights only (isW4A8): only that combination was validated, and the rollback switch
// MEGA_MOE_DISABLE_BATCHED_DISPATCH covers A2 W4A8 shapes only. With other weights the shape keeps the
// standard dispatch. The other entries do not depend on the weight type.
MEGA_MOE_POLICY_HOST_DEVICE constexpr bool SupportsBatchedDispatch(Platform platform, int64_t hiddenSize,
                                                                   int64_t firstProjectionWidth, int64_t expertCount,
                                                                   int64_t topK, int64_t epSize, bool bf16Output,
                                                                   bool isW4A8)
{
    if (!bf16Output) {
        return false;
    }
    if (MatchesDs41W4A8Shape(platform, hiddenSize, firstProjectionWidth, expertCount, topK, epSize)) {
        return isW4A8;
    }
    return MatchesBatchedDispatchShape(platform, hiddenSize, firstProjectionWidth, expertCount, topK, epSize);
}

MEGA_MOE_POLICY_HOST_DEVICE constexpr int64_t GetPermuteChunk(bool useBatchedDispatch)
{
    return useBatchedDispatch ? BATCHED_PERMUTE_CHUNK_TOKENS : DEFAULT_PERMUTE_CHUNK_TOKENS;
}

// Largest batch in [0, 4] of the sender-MSD int8 -> int4 preprocess that fits ubBudgetBytes. One layout
// takes 10 * batchRows * hiddenSize + 64 * batchRows + 320 bytes. 0 means that not even one row fits; the
// caller then uses the row-wise preprocess.
MEGA_MOE_POLICY_HOST_DEVICE constexpr uint32_t SelectMsdBatchRows(uint32_t hiddenSize, uint32_t ubBudgetBytes)
{
    for (uint32_t rows = 4; rows > 0; --rows) {
        const uint64_t bytes = 10ULL * rows * hiddenSize + 64ULL * rows + 320ULL;
        if (bytes <= ubBudgetBytes) {
            return rows;
        }
    }
    return 0;
}
constexpr uint32_t SMALL_DISPATCH_EXPERTS = 16;
constexpr uint32_t DEFAULT_DISPATCH_EXPERTS = 8;
constexpr uint32_t FAST_PATH_MAX_BS = 64;
constexpr uint32_t SMALL_DISPATCH_MAX_BS = 1024;
constexpr uint32_t A2_DISPATCH_PEER_WORKERS = 4;

} // namespace MegaMoeConfig

#undef MEGA_MOE_POLICY_HOST_DEVICE

#define MEGA_MOE_QUANT_MODE_NO_QUANT 0
#define MEGA_MOE_QUANT_MODE_PER_TOKEN 1

#define MEGA_MOE_QUANT_OUT_TYPE_UNDEFINED 0
#define MEGA_MOE_QUANT_OUT_TYPE_INT8 1
#define MEGA_MOE_QUANT_OUT_TYPE_INT4 2

#define SOC_ASCEND910B 0
#define SOC_ASCEND910_93 1

constexpr uint32_t MEGA_MOE_A3_MAX_SHARED_EXPERT_NUM = 2U;

struct MegaMoeA2A3TilingData {
    uint32_t M;
    uint32_t K;
    uint32_t N;
    uint32_t expertPerRank;
    uint32_t aivNum;
    uint32_t totalUbSize;
    uint32_t topK;
    uint32_t worldSize;
    uint32_t listLen;

    uint32_t moeExpertNum;
    uint32_t epWorldSize;
    uint32_t dispatchQuantMode;
    int64_t cclBufferSize;
    uint64_t maxRecvTokenNum;

    int32_t dispatchQuantOutDtype;
    uint32_t combineQuantMode;
    uint32_t commAlgCode;
    uint32_t numMaxTokensPerRank;
    uint32_t activationCode;
    float activationClamp;
    float activationParams1;
    float activationParams2;
    uint32_t isTransposeW1;
    uint32_t isTransposeW2;

    uint32_t hasBias1;
    uint32_t hasBias2;
    uint32_t hasXActiveMask;
    uint32_t hasScales;

    uint32_t isQuantRouting;
    uint32_t isW4A8;
    uint32_t sharedExpertNum;
    uint32_t sharedGmm2Bf16;
    uint32_t sharedIsQuant;
    uint32_t sharedIsW4A8;
    uint64_t sharedWorkspaceOffset;

    int32_t activationOutDtype;
    uint32_t weight1Interleave;

    // A3 接收侧 chunk（轮次切分）：
    // recvRoundBudget = 单轮接收预算 B（route 行，= min(maxRecvTokenNum, PERMUTE_CHUNK*EP*min(topK,epr))）
    // recvRoundsMax   = 轮表份数上限 = ceil(PERMUTE_CHUNK*EP*min(topK,epr) / B)，≥1
    // A2（发送侧 chunk）：recvRoundsMax = 1，B = maxRecvTokenNum（无接收侧轮次切分；
    //   单 chunk 接收行数 <= 总接收行数 <= maxRecvTokenNum，kernel 的 maxOutputSize 取 B）。
    uint64_t recvRoundBudget;
    uint64_t recvRoundsMax;

    // ===== 通信零冗余（Dedup）=====
    // host tiling 按算子属性 combine_comm_mode（=1 且单轮可行）置位。
    // dedupOn=0 时下列字段全 0、kernel 布局与基线逐位一致；=1 时偏移由
    // host mega_moe_dedup_layout 单一口径计算并经此透传（kernel 侧重算禁止）。
    uint32_t dedupOn;
    int64_t offsetExpandedDstToSrcRow; // peermem 打包区基址（rank 段 [slots|probs]）
    int64_t dedupOffsetD;              // Dedup D 区基址
    int64_t distTokenFirstPosSize;     // workspace FP 表段字节数
    int64_t distTokenLastPosSize;      // workspace LP 表段字节数
    int64_t dedupRowMetaSize;          // workspace rowMeta 段字节数
    // Independent shared intermediate width (2 * I_s).
    uint32_t sharedN;
    uint32_t useBatchedDispatch; // Final host-selected execution policy.
};

struct MegaMoeTilingDataQuant {
    MegaMoeA2A3TilingData common;
};

struct MegaMoeTilingDataNonQuant {
    MegaMoeA2A3TilingData common;
};
#endif
