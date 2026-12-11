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
 * \file moe_merge_to_ranks_simt_with_ep.h
 * \brief Merge the final sorted runs directly into the inverse permutation.
 */
#ifndef MOE_MERGE_TO_RANKS_SIMT_WITH_EP_H
#define MOE_MERGE_TO_RANKS_SIMT_WITH_EP_H

#include "moe_token_permute_with_ep_common.h"
#include "simt_api/asc_simt.h"

namespace MoeTokenPermuteWithEp {
constexpr uint32_t SIMT_MERGE_THREADS = 1024;

constexpr uint32_t SIMT_MERGE_PAIR_SIZE = 2;

__simt_vf__ __aicore__ LAUNCH_BOUND(SIMT_MERGE_THREADS) inline void MergeSortedRunsToRanks(
    uint32_t firstRow, uint32_t endRow, uint32_t runLength, uint32_t lastRunLength, uint32_t runCount,
    __gm__ const float* sortedPairs, __gm__ int32_t* ranks)
{
    auto pairIndices = reinterpret_cast<__gm__ const int32_t*>(sortedPairs);
    for (uint32_t row = firstRow + threadIdx.x; row < endRow; row += blockDim.x) {
        // The last run can exceed runLength when the final core has an
        // unaligned tail. Those extra elements still belong to the last run.
        const uint32_t quotient = row / runLength;
        const uint32_t run = quotient < runCount ? quotient : runCount - 1;
        const uint32_t localRow = row - run * runLength;
        const float key = sortedPairs[row * SIMT_MERGE_PAIR_SIZE];
        const int32_t index = pairIndices[row * SIMT_MERGE_PAIR_SIZE + 1];
        uint32_t rank = localRow;
        for (uint32_t otherRun = 0; otherRun < runCount; ++otherRun) {
            if (otherRun == run) {
                continue;
            }
            const uint32_t base = otherRun * runLength;
            uint32_t low = 0;
            uint32_t high = otherRun + 1 == runCount ? lastRunLength : runLength;
            // Sort stores negated expert IDs in descending order. Original
            // positions break ties, preserving stable argsort across runs.
            while (low < high) {
                const uint32_t middle = low + (high - low) / 2;
                const uint32_t offset = (base + middle) * SIMT_MERGE_PAIR_SIZE;
                const float otherKey = sortedPairs[offset];
                const int32_t otherIndex = pairIndices[offset + 1];
                if (otherKey > key || (otherKey == key && otherIndex < index)) {
                    low = middle + 1;
                } else {
                    high = middle;
                }
            }
            rank += low;
        }
        // Each original position occurs once; no atomics or second argsort.
        ranks[index] = static_cast<int32_t>(rank);
    }
}

__aicore__ inline void MergeSortedRunsToRanksSimt(__gm__ const float* sortedPairs, __gm__ int32_t* ranks,
                                                  uint32_t totalRows, uint32_t runLength, uint32_t lastRunLength,
                                                  uint32_t runCount)
{
    const uint32_t perCoreRows = (totalRows + GetBlockNum() - 1) / GetBlockNum();
    const uint32_t firstRow = GetBlockIdx() * perCoreRows;
    if (firstRow < totalRows) {
        asc_vf_call<MergeSortedRunsToRanks>(dim3(SIMT_MERGE_THREADS), firstRow, Min(firstRow + perCoreRows, totalRows),
                                            runLength, lastRunLength, runCount, sortedPairs, ranks);
    }
}
} // namespace MoeTokenPermuteWithEp
#endif // MOE_MERGE_TO_RANKS_SIMT_WITH_EP_H
