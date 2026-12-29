/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ENGRAM_CHECKS_H
#define ENGRAM_CHECKS_H

#if ASC_DEVKIT_MAJOR >= 9
#include "basic_api/kernel_basic_intf.h"
#else
#include "kernel_operator.h"
#endif

#define ENGRAM_COMM_CHECK(condition, ...) \
    do { \
        if (!(condition)) { \
            AscendC::printf(__VA_ARGS__); \
            AscendC::Trap(); \
        } \
    } while (false)

namespace Mc2Kernel {

__aicore__ inline void CheckEngramSfRows(int64_t numSfPacks, int64_t sfTableRows, uint32_t numRanks,
                                         int32_t numEntriesPerRank)
{
    if (numSfPacks > 0 && sfTableRows < static_cast<int64_t>(numRanks) * numEntriesPerRank) {
        AscendC::printf("Engram: SF table does not cover all ranks\n");
        AscendC::Trap();
    }
}

__aicore__ inline void CheckEngramFetchSlots(uint32_t indices, uint32_t rows)
{
    if (indices == 0U || rows == 0U) {
        AscendC::printf("Engram: training window cannot fit an index or payload slot\n");
        AscendC::Trap();
    }
}

__aicore__ inline void CheckEngramJobBudget(uint32_t jobBudget)
{
    if (jobBudget < 2U) {
        AscendC::printf("Engram: all-to-all needs a send job and a receive job, got %u\n", jobBudget);
        AscendC::Trap();
    }
}

__aicore__ inline void CheckEngramGradSlots(uint32_t rows)
{
    if (rows == 0U) {
        AscendC::printf("Engram: gradient window cannot fit a row per slot\n");
        AscendC::Trap();
    }
}

__aicore__ inline void CheckEngramCountPrefix(int32_t count, int64_t prefix, int64_t capacity)
{
    if (count < 0 || prefix > capacity || prefix > INT32_MAX) {
        AscendC::printf("Engram: negative count or row prefix exceeds capacity\n");
        AscendC::Trap();
    }
}

__aicore__ inline void CheckEngramGradCounts(int32_t sendCount, int32_t recvCount, bool isSelfRank)
{
    if (sendCount < 0 || recvCount < 0 || (isSelfRank && sendCount != recvCount)) {
        AscendC::printf("Engram: invalid gradient send/receive count\n");
        AscendC::Trap();
    }
}

__aicore__ inline void CheckEngramRowTotal(int64_t actual, int64_t expected)
{
    if (actual != expected) {
        AscendC::printf("Engram: rank counts do not match expected row total\n");
        AscendC::Trap();
    }
}

__aicore__ inline void CheckEngramReceiveRows(int64_t rows, int64_t capacity)
{
    if (rows < 0 || rows > capacity) {
        AscendC::printf("Engram: row count outside gradient receive capacity\n");
        AscendC::Trap();
    }
}

__aicore__ inline void CheckEngramRanks(uint32_t rank, uint32_t ranks, uint32_t expected, uint32_t limit)
{
    if (rank >= ranks || ranks != expected || ranks > limit) {
        AscendC::printf("Engram: communication rank differs from count tensor layout\n");
        AscendC::Trap();
    }
}

__aicore__ inline void CheckEngramSourceRank(int32_t source, uint32_t ranks)
{
    if (source < 0 || static_cast<uint32_t>(source) >= ranks) {
        AscendC::printf("Engram: invalid source rank for received gradient\n");
        AscendC::Trap();
    }
}

__aicore__ inline void CheckEngramGradientRow(int64_t arriveCount, int32_t rowCount, int64_t rowPosition,
                                              int64_t rowCapacity)
{
    if (arriveCount < 0 || arriveCount >= rowCount || rowPosition < 0 || rowPosition >= rowCapacity) {
        AscendC::printf("Engram: gradient row outside receive range\n");
        AscendC::Trap();
    }
}
} // namespace Mc2Kernel
#endif
