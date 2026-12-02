/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MHC_PRE_BACKWARD_SCHEDULE_CONSTANTS_H
#define MHC_PRE_BACKWARD_SCHEDULE_CONSTANTS_H

#include <cstdint>

namespace MhcPreBackward {

constexpr unsigned int BS_BLOCK_SIZE = 512U;
constexpr unsigned int MAX_PHI_ACCUMULATION_SLICES = 512U;
constexpr unsigned int HMIX_CACHE_SLOT_COUNT = 2U;
constexpr unsigned int FP32_WAVE_RESIDUAL_CORES = 64U;
constexpr unsigned int FP32_WAVE_RESIDUAL_MIN_TOKENS = 2048U;
constexpr unsigned int FP32_WAVE_RESIDUAL_MAX_TOKENS = 49152U;

// 直传块按16个token行填充，每个AIV至少分到8个物理行；GM仅访问有效行，精度写回分段仍为128行。
constexpr unsigned int DIRECT_TOKEN_ALIGNMENT = 16U;

constexpr unsigned int DIRECT_CV_TILE_ROWS = 128U;
constexpr unsigned int DIRECT_CV_TILE_COLS = 128U;
constexpr unsigned int V2_CHUNK_ELEMENTS = (DIRECT_CV_TILE_ROWS / 2U) * (DIRECT_CV_TILE_COLS / 2U);
constexpr unsigned int V2_NZ_OFFSET_BYTES = 1024U;
constexpr unsigned int DOUBLE_BUFFER_COUNT = 2U;

#if defined(__CCE_AICORE__)
#define MHC_PRE_BACKWARD_HOST_DEVICE __aicore__ inline
#else
#define MHC_PRE_BACKWARD_HOST_DEVICE inline
#endif

MHC_PRE_BACKWARD_HOST_DEVICE unsigned int NdColumnsPerCore(unsigned int ndColumns, unsigned int cubeCores)
{
    constexpr unsigned int alignment = DIRECT_CV_TILE_COLS / 2U;
    const unsigned int columns = ndColumns / cubeCores;
    return columns == 0U ? ndColumns : (columns + alignment - 1U) / alignment * alignment;
}

constexpr uint64_t WORKSPACE_RESERVE_ELEMENTS = 2U * 1024U * 1024U;
constexpr unsigned int ALPHA_PARTIAL_ELEMENTS = 64U;
constexpr unsigned int WORKSPACE_ALIGNMENT_ELEMENTS = 32U;
constexpr unsigned int GAMMA_STATE_PLANES = 4U;

MHC_PRE_BACKWARD_HOST_DEVICE constexpr uint64_t ResidualProductElements(uint64_t tokens, uint64_t fusionSize)
{
    // 四头的融合宽度为 24，每个 token 另存 4×4 个残差乘积。
    return fusionSize == 24U ? tokens * 16U : 0U;
}

MHC_PRE_BACKWARD_HOST_DEVICE constexpr uint64_t WorkspaceBaseElements(uint64_t tokens, uint64_t fusionSize,
                                                                      uint64_t vectorCores)
{
    const uint64_t elements = tokens * fusionSize + ResidualProductElements(tokens, fusionSize) +
                              ALPHA_PARTIAL_ELEMENTS * vectorCores + vectorCores * fusionSize + tokens;
    return (elements + WORKSPACE_ALIGNMENT_ELEMENTS - 1U) / WORKSPACE_ALIGNMENT_ELEMENTS * WORKSPACE_ALIGNMENT_ELEMENTS;
}

// FP32 显式追加两平面，四平面状态剩余两平面由原有预留覆盖。
static_assert(WORKSPACE_RESERVE_ELEMENTS >= 2U * 8U * 16384U, "Workspace reserve must cover gamma state planes");

MHC_PRE_BACKWARD_HOST_DEVICE uint64_t V0RowsPerCore(uint64_t tokens, uint64_t vectorCores, bool useHf32)
{
    const uint64_t rows = tokens / vectorCores;
    if (rows == 0U) {
        return tokens;
    }
    constexpr uint64_t ordinaryAlignment = 16U;
    const uint64_t ordinaryRows = (rows + ordinaryAlignment - 1U) / ordinaryAlignment * ordinaryAlignment;
    if (!useHf32) {
        return ordinaryRows;
    }
    // invRms 系数每行占一个 FP32，分核边界按 32 B 对齐。
    constexpr uint64_t coefficientAlignment = 32U / sizeof(float);
    const uint64_t average = rows + (tokens % vectorCores != 0U);
    const uint64_t balancedRows = (average + coefficientAlignment - 1U) / coefficientAlignment * coefficientAlignment;
    return balancedRows < ordinaryRows ? balancedRows : ordinaryRows;
}

// V3 bias ReduceSum 的临时区以字节计，批量沿用普通 V0/V1 的规划。
MHC_PRE_BACKWARD_HOST_DEVICE constexpr unsigned int V3BiasScratchBytes(unsigned int heads, unsigned int fusionSize)
{
    const unsigned int rows = heads > 6U ? 32U : 64U;
    return rows * fusionSize / 4U;
}

MHC_PRE_BACKWARD_HOST_DEVICE constexpr unsigned int V2NzSlotBytes(unsigned int cols, unsigned int workBytes)
{
    return (V2_CHUNK_ELEMENTS / cols + 1U) * cols * workBytes;
}

MHC_PRE_BACKWARD_HOST_DEVICE constexpr unsigned int V2CoefficientOffset(unsigned int cols, unsigned int workBytes)
{
    return V2_NZ_OFFSET_BYTES + DOUBLE_BUFFER_COUNT * V2NzSlotBytes(cols, workBytes);
}

#undef MHC_PRE_BACKWARD_HOST_DEVICE

constexpr unsigned int DIRECT_CV_UB_BYTES = 248U * 1024U;
constexpr unsigned int UB_MAIN_QUEUE_COUNT = 3U;
constexpr unsigned int UB_MAIN_QUEUE_SLOT_BYTES = 32U * 1024U;
constexpr unsigned int UB_SMALL_QUEUE_BYTES = 1024U;
constexpr unsigned int DIRECT_CV_SCRATCH_BYTES =
    DIRECT_CV_UB_BYTES - UB_MAIN_QUEUE_COUNT * DOUBLE_BUFFER_COUNT * UB_MAIN_QUEUE_SLOT_BYTES - UB_SMALL_QUEUE_BYTES;
// V0 拼接按整寄存器写入，每个目标视图末尾预留一个 FP32 向量。
constexpr unsigned int V0_VECTOR_STORE_SLACK = 64U;
constexpr unsigned int V0_VECTOR_STORE_SLACK_BYTES =
    2U * V0_VECTOR_STORE_SLACK * static_cast<unsigned int>(sizeof(float));
constexpr unsigned int DIRECT_CV_PRE_BYTES_PER_HEAD = 512U * static_cast<unsigned int>(sizeof(float));
constexpr unsigned int DIRECT_CV_VECTOR_FIXED_BYTES =
    128U * static_cast<unsigned int>(sizeof(unsigned int)) +
    (64U + 2U * 64U * 64U + 512U) * static_cast<unsigned int>(sizeof(float));
constexpr unsigned int DIRECT_CV_ROW_FIXED_BYTES =
    V2CoefficientOffset(DIRECT_CV_TILE_COLS, static_cast<unsigned int>(sizeof(float))) + DIRECT_CV_PRE_BYTES_PER_HEAD;

} // namespace MhcPreBackward

#endif
