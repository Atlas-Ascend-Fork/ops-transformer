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
 * \file moe_index_copy_simt_with_ep.h
 * \brief Parallel scatter for narrow token rows on Ascend 950.
 */
#ifndef MOE_INDEX_COPY_SIMT_WITH_EP_H
#define MOE_INDEX_COPY_SIMT_WITH_EP_H

#include "moe_token_permute_with_ep_common.h"
#include "simt_api/asc_simt.h"

namespace MoeTokenPermuteWithEp {
constexpr uint32_t SIMT_COPY_THREADS = 1024;
constexpr int64_t SIMT_COPY_MAX_COLS = 64;
constexpr int64_t SIMT_COPY_MIN_ROWS = 65536;

// Round columns up to a power-of-two thread group per row, capped at the maximum.
constexpr uint32_t SIMT_COPY_ROW_THREADS_SINGLE_COL = 1;
constexpr uint32_t SIMT_COPY_ROW_THREADS_TWO_COLS = 2;
constexpr uint32_t SIMT_COPY_ROW_THREADS_FOUR_COLS = 4;
constexpr uint32_t SIMT_COPY_ROW_THREADS_EIGHT_COLS = 8;
constexpr uint32_t SIMT_COPY_ROW_THREADS_SIXTEEN_COLS = 16;
constexpr uint32_t SIMT_COPY_ROW_THREADS_MAX = 32;

template <typename T, typename ProbsT, uint32_t RowThreads, bool IfNumOutTokens>
__simt_vf__ __aicore__ LAUNCH_BOUND(SIMT_COPY_THREADS) inline void CopyNarrowRows(
    uint32_t firstRow, uint32_t endRow, uint32_t cols, uint32_t topK, int32_t start, int32_t numOutTokens,
    __gm__ T* tokens, __gm__ ProbsT* probs, __gm__ int32_t* ranks, __gm__ T* permuteTokens, __gm__ ProbsT* permuteProbs)
{
    const uint32_t lane = threadIdx.x % RowThreads;
    const uint32_t rowStride = blockDim.x / RowThreads;
    for (uint32_t row = firstRow + threadIdx.x / RowThreads; row < endRow; row += rowStride) {
        int32_t outputRow = ranks[row];
        if constexpr (IfNumOutTokens) {
            if (outputRow < start || outputRow >= start + numOutTokens) {
                continue;
            }
            outputRow -= start;
        }
        // Tiling limits N * topK to less than 2^24; cols <= 64 keeps these
        // element offsets below 2^30. Each rank has exactly one writer.
        const uint32_t inputOffset = (row / topK) * cols;
        const uint32_t outputOffset = static_cast<uint32_t>(outputRow) * cols;
        for (uint32_t col = lane; col < cols; col += RowThreads) {
            permuteTokens[outputOffset + col] = tokens[inputOffset + col];
        }
        if (lane == 0 && probs != nullptr) {
            permuteProbs[outputRow] = probs[row];
        }
    }
}

template <typename T, typename ProbsT, bool IfNumOutTokens>
__aicore__ inline void CopyNarrowRowsSimt(GM_ADDR tokens, GM_ADDR probs, GM_ADDR ranks, GM_ADDR permuteTokens,
                                          GM_ADDR permuteProbs, const MoeTokenPermuteWithEpTilingData* tilingData)
{
    const uint32_t totalRows = static_cast<uint32_t>(tilingData->n * tilingData->topK);
    const uint32_t perCoreRows = (totalRows + GetBlockNum() - 1) / GetBlockNum();
    const uint32_t firstRow = GetBlockIdx() * perCoreRows;
    if (firstRow >= totalRows) {
        return;
    }
    const uint32_t endRow = Min(firstRow + perCoreRows, totalRows);
    const auto& copyParams = tilingData->indexCopyComputeParamsOp;
    const uint32_t cols = static_cast<uint32_t>(tilingData->cols);
    const uint32_t topK = static_cast<uint32_t>(tilingData->topK);

    if (cols == SIMT_COPY_ROW_THREADS_SINGLE_COL) {
        asc_vf_call<CopyNarrowRows<T, ProbsT, SIMT_COPY_ROW_THREADS_SINGLE_COL, IfNumOutTokens>>(
            dim3(SIMT_COPY_THREADS), firstRow, endRow, cols, topK, static_cast<int32_t>(copyParams.start),
            static_cast<int32_t>(copyParams.numOutTokens), (__gm__ T*)tokens, (__gm__ ProbsT*)probs,
            (__gm__ int32_t*)ranks, (__gm__ T*)permuteTokens, (__gm__ ProbsT*)permuteProbs);
    } else if (cols == SIMT_COPY_ROW_THREADS_TWO_COLS) {
        asc_vf_call<CopyNarrowRows<T, ProbsT, SIMT_COPY_ROW_THREADS_TWO_COLS, IfNumOutTokens>>(
            dim3(SIMT_COPY_THREADS), firstRow, endRow, cols, topK, static_cast<int32_t>(copyParams.start),
            static_cast<int32_t>(copyParams.numOutTokens), (__gm__ T*)tokens, (__gm__ ProbsT*)probs,
            (__gm__ int32_t*)ranks, (__gm__ T*)permuteTokens, (__gm__ ProbsT*)permuteProbs);
    } else if (cols <= SIMT_COPY_ROW_THREADS_FOUR_COLS) {
        asc_vf_call<CopyNarrowRows<T, ProbsT, SIMT_COPY_ROW_THREADS_FOUR_COLS, IfNumOutTokens>>(
            dim3(SIMT_COPY_THREADS), firstRow, endRow, cols, topK, static_cast<int32_t>(copyParams.start),
            static_cast<int32_t>(copyParams.numOutTokens), (__gm__ T*)tokens, (__gm__ ProbsT*)probs,
            (__gm__ int32_t*)ranks, (__gm__ T*)permuteTokens, (__gm__ ProbsT*)permuteProbs);
    } else if (cols <= SIMT_COPY_ROW_THREADS_EIGHT_COLS) {
        asc_vf_call<CopyNarrowRows<T, ProbsT, SIMT_COPY_ROW_THREADS_EIGHT_COLS, IfNumOutTokens>>(
            dim3(SIMT_COPY_THREADS), firstRow, endRow, cols, topK, static_cast<int32_t>(copyParams.start),
            static_cast<int32_t>(copyParams.numOutTokens), (__gm__ T*)tokens, (__gm__ ProbsT*)probs,
            (__gm__ int32_t*)ranks, (__gm__ T*)permuteTokens, (__gm__ ProbsT*)permuteProbs);
    } else if (cols <= SIMT_COPY_ROW_THREADS_SIXTEEN_COLS) {
        asc_vf_call<CopyNarrowRows<T, ProbsT, SIMT_COPY_ROW_THREADS_SIXTEEN_COLS, IfNumOutTokens>>(
            dim3(SIMT_COPY_THREADS), firstRow, endRow, cols, topK, static_cast<int32_t>(copyParams.start),
            static_cast<int32_t>(copyParams.numOutTokens), (__gm__ T*)tokens, (__gm__ ProbsT*)probs,
            (__gm__ int32_t*)ranks, (__gm__ T*)permuteTokens, (__gm__ ProbsT*)permuteProbs);
    } else {
        asc_vf_call<CopyNarrowRows<T, ProbsT, SIMT_COPY_ROW_THREADS_MAX, IfNumOutTokens>>(
            dim3(SIMT_COPY_THREADS), firstRow, endRow, cols, topK, static_cast<int32_t>(copyParams.start),
            static_cast<int32_t>(copyParams.numOutTokens), (__gm__ T*)tokens, (__gm__ ProbsT*)probs,
            (__gm__ int32_t*)ranks, (__gm__ T*)permuteTokens, (__gm__ ProbsT*)permuteProbs);
    }
}
} // namespace MoeTokenPermuteWithEp
#endif // MOE_INDEX_COPY_SIMT_WITH_EP_H
