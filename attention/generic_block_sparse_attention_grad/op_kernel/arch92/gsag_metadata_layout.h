/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GSAG_METADATA_LAYOUT_ARCH92_H
#define GSAG_METADATA_LAYOUT_ARCH92_H

#include <cstdint>

namespace gsag {
namespace arch92 {
constexpr int32_t ABI_MAGIC = 0x47534136;
constexpr int32_t BASE_M = 64;
constexpr int32_t BASE_N = 128;
constexpr int32_t MAX_CORES = 64;
constexpr int32_t HEADER_WORDS = 8;
constexpr int32_t TASK_WORDS = 4;

enum HeaderIndex {
    TASK_COUNT,
    MAGIC,
    CORE_COUNT,
    TILE_M,
    TILE_N,
    USED_CORES,
    GROUP_SIZE,
    MAX_SELECTED_Q
};
enum TaskIndex {
    BATCH,
    KV_HEAD,
    KV_BLOCK,
    KV_OFFSET
};

inline constexpr int32_t LogicalCoreCount(int64_t aic, int64_t aiv)
{
    const int64_t pairs = aic < aiv ? aic : aiv;
    return pairs <= 0 ? 0 : (pairs >= MAX_CORES ? MAX_CORES : static_cast<int32_t>(pairs));
}

// Task counts and per-core range endpoints fit int32. Word offsets into the table are int64.
inline int64_t RequiredWords(int64_t batch, int64_t kvHeads, int64_t blocks, int64_t blockSize, int64_t cores)
{
    if (batch <= 0 || kvHeads <= 0 || blocks <= 0 || blockSize < BASE_N || blockSize > INT32_MAX ||
        blockSize % 64 != 0 || cores <= 0 || cores > MAX_CORES) {
        return -1;
    }
    const int64_t subtiles = 1 + (blockSize - 1) / BASE_N;
    if (batch > INT32_MAX / kvHeads || batch * kvHeads > INT32_MAX / blocks ||
        batch * kvHeads * blocks > INT32_MAX / subtiles) {
        return -1;
    }
    return HEADER_WORDS + 2 * cores + TASK_WORDS * batch * kvHeads * blocks * subtiles;
}
} // namespace arch92
} // namespace gsag
#endif
