/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef FLASH_ATTENTION_SCORE_GRAD_DETER_TND_SHAPE_H_
#define FLASH_ATTENTION_SCORE_GRAD_DETER_TND_SHAPE_H_

#include "deter_dense.h"

namespace commondef {
template <bool isAlign = false>
__aicore__ inline int64_t GetPrefixByBidx(const __gm__ uint8_t* actualSeqQlenAddr,
                                          const __gm__ uint8_t* actualSeqKvlenAddr, const __gm__ int64_t* prefix,
                                          int64_t bIdx, int64_t step)
{
    int64_t w = bIdx / step;

    int64_t prefixNum = prefix[w];
    if (bIdx % step > 0) {
        w = w * step;
        int64_t lastSeqQLen = w == 0 ? 0 : ((__gm__ int64_t*)actualSeqQlenAddr)[w - 1];
        int64_t lastSeqKvLen = w == 0 ? 0 : ((__gm__ int64_t*)actualSeqKvlenAddr)[w - 1];
        int64_t currentSeqQLen, currentSeqKvLen;
        while (w < bIdx) {
            currentSeqQLen = ((__gm__ int64_t*)actualSeqQlenAddr)[w];
            currentSeqKvLen = ((__gm__ int64_t*)actualSeqKvlenAddr)[w];
            prefixNum += (currentSeqQLen - lastSeqQLen) *
                         (isAlign ? AlignTo16(currentSeqKvLen - lastSeqKvLen) : (currentSeqKvLen - lastSeqKvLen));
            w += 1;
            lastSeqQLen = currentSeqQLen;
            lastSeqKvLen = currentSeqKvLen;
        }
    }
    return prefixNum;
}

__aicore__ inline void GetSeqQlenKvlenByBidx(const __gm__ uint8_t* actualSeqQlenAddr,
                                             const __gm__ uint8_t* actualSeqKvlenAddr, int64_t bIdx,
                                             int64_t& actualSeqQlen, int64_t& actualSeqKvlen)
{
    if (unlikely(bIdx == 0)) {
        actualSeqQlen = ((__gm__ int64_t*)actualSeqQlenAddr)[0];
        actualSeqKvlen = ((__gm__ int64_t*)actualSeqKvlenAddr)[0];
    } else {
        actualSeqQlen = ((__gm__ int64_t*)actualSeqQlenAddr)[bIdx] - ((__gm__ int64_t*)actualSeqQlenAddr)[bIdx - 1];
        actualSeqKvlen = ((__gm__ int64_t*)actualSeqKvlenAddr)[bIdx] - ((__gm__ int64_t*)actualSeqKvlenAddr)[bIdx - 1];
    }
}

__aicore__ inline void CalVirtualIndex(int64_t flag, int64_t& m, int64_t& n)
{
    if (m < n) {
        n = m;
    }
    if (flag == 0) {
        m = NUM_TWO * m - n + 1;
    } else if (flag == 1) {
        m = m - (n + 1) / NUM_TWO + 1;
        n = n / NUM_TWO;
    } else {
        m = m - n / NUM_TWO;
        n = (n + 1) / NUM_TWO;
    }
}

__aicore__ inline void NormalizeTNDBandOffsets(CoordinateInfo& coordinateInfo, int64_t& m, int64_t& n, int64_t& p,
                                               int64_t& q)
{
    if (p < 0) {
        coordinateInfo.mOffset = 0;
        coordinateInfo.nOffset = -p;
        n = n + p;
        q = p + q;
        p = 1;
    } else if (q < 0) {
        coordinateInfo.mOffset = -q;
        coordinateInfo.nOffset = 0;
        m = m + q;
        p = p + q;
        q = 1;
    } else {
        coordinateInfo.mOffset = 0;
        coordinateInfo.nOffset = 0;
    }
}

template <const bool IS_N_EQUAL>
__aicore__ inline void SetTNDDenseBandDimensions(int64_t& actualM, int64_t& actualN, int64_t p, int64_t q)
{
    if (p + q <= actualM) {
        if (actualN > actualM || (IS_N_EQUAL && actualN == actualM)) {
            actualN = p + q - 1;
        } else {
            actualM = p + q - 1;
        }
    } else {
        if (p + q <= actualN) {
            actualN = p + q - 1;
        }
    }
}

template <const int64_t CUBE_BASEM, const int64_t CUBE_BASEN, const bool isDense, const bool IS_N_EQUAL>
__aicore__ inline void UpdateMNPQ(int64_t actualCalcS1Token, int64_t actualCalcS2Token, CoordinateInfo& coordinateInfo,
                                  int64_t& actualM, int64_t& actualN)
{
    // sparse_mode == band 或者 RIGHT_DOWN_CASUAL时，token以右下角为基本，需要校正
    int64_t actualS1Len = coordinateInfo.actualS1Len;
    int64_t actualS2Len = coordinateInfo.actualS2Len;
    if (coordinateInfo.sparseMode == BAND || coordinateInfo.sparseMode == RIGHT_DOWN_CAUSAL) {
        actualCalcS1Token = actualCalcS1Token + actualS1Len - actualS2Len;
        actualCalcS2Token = actualCalcS2Token - actualS1Len + actualS2Len;
    }

    int64_t m = coordinateInfo.s1Outer;
    int64_t n = coordinateInfo.s2Outer;
    int64_t p = Ceil<int64_t>(actualCalcS1Token, CUBE_BASEM) + 1;
    int64_t q = Ceil<int64_t>(actualCalcS2Token, CUBE_BASEN) + 1;
    p = p > m ? m : p;
    q = q > n ? n : q;

    // 负数场景变换
    NormalizeTNDBandOffsets(coordinateInfo, m, n, p, q);

    if (p + q <= m) {
        int64_t L1 = q - 1;
        int64_t L2 = Min(n - q + 1, m + NUM_TWO - p - q);
        int64_t L3 = Max(0, Min(p + n - m - 1, p + q - NUM_TWO));

        if (L3 == 0) {
            actualM = p + q + L2 - NUM_TWO;
        } else {
            actualM = m;
        }
        actualN = L1 + L2 + L3;
    } else {
        actualM = m;
        actualN = Min(m - 1 + q, n);
    }

    coordinateInfo.m = actualM;
    coordinateInfo.n = actualN;
    coordinateInfo.p = p;
    coordinateInfo.q = q;

    if constexpr (!isDense) {
        return;
    }

    SetTNDDenseBandDimensions<IS_N_EQUAL>(actualM, actualN, p, q);
}

template <const int64_t CUBE_BASEM, const int64_t CUBE_BASEN>
__aicore__ inline void CalTNDDenseSwizzleIndex(const __gm__ uint8_t* actualSeqQlenAddr,
                                               const __gm__ uint8_t* actualSeqKvlenAddr,
                                               const __gm__ uint64_t* tndS2BlockPrefixSum, int64_t b, int64_t n2,
                                               int64_t g, int64_t j, int64_t k, int64_t r,
                                               CoordinateInfo& coordinateInfo)
{
    j -= 1;
    r -= 1;
    coordinateInfo.batchId = -1;
    int64_t n1 = n2 * g;
    for (int64_t bIdx = 0; bIdx < b; bIdx++) {
        if (r < tndS2BlockPrefixSum[bIdx + 1]) {
            int64_t actualS1Len = 0;
            int64_t actualS2Len = 0;
            GetSeqQlenKvlenByBidx(actualSeqQlenAddr, actualSeqKvlenAddr, bIdx, actualS1Len, actualS2Len);
            int64_t s1OuterTmp = (actualS1Len + CUBE_BASEM - 1) / CUBE_BASEM;
            int64_t s2OuterTmp = (actualS2Len + CUBE_BASEN - 1) / CUBE_BASEN;
            int64_t batchPrefix = static_cast<int64_t>(tndS2BlockPrefixSum[bIdx]);
            int64_t delta = r - batchPrefix;
            int64_t linearIdx = delta / s1OuterTmp * k + j;
            if (linearIdx >= s2OuterTmp * n1) {
                break;
            }
            // Keep this coordinate order identical to Python mode 2: head-major S2, then rotate S1.
            int64_t n1Idx = linearIdx / s2OuterTmp;
            int64_t s2Idx = linearIdx % s2OuterTmp;
            int64_t s1Idx = (s2Idx + delta) % s1OuterTmp;
            coordinateInfo.actualS1Len = actualS1Len;
            coordinateInfo.actualS2Len = actualS2Len;
            coordinateInfo.s1Outer = s1OuterTmp;
            coordinateInfo.s2Outer = s2OuterTmp;
            coordinateInfo.batchId = bIdx + 1;
            coordinateInfo.n2Idx = n1Idx / g + 1;
            coordinateInfo.gIdx = 1;
            coordinateInfo.s1Idx = s1Idx + 1;
            coordinateInfo.s2Idx = s2Idx + 1;
            break;
        }
    }
}

// Both schedules assign complete ownership units. Prefixes contain per-batch tile
// counts before multiplying by N2*G, at the existing compressed-prefix stride.
// Coordinates returned here are one-based, as in the existing TND decoders.
template <const bool CAUSAL_MIRROR>
__aicore__ inline void MapTNDGqaOwnedTask(int64_t g, int64_t r, int64_t pairGroup, CoordinateInfo& coordinateInfo,
                                          int64_t local, int64_t m, int64_t n)
{
    if constexpr (CAUSAL_MIRROR) {
        // N2=1, equal Q/KV lengths, even G, and pairGroup|(G/2) are Host guards.
        const int64_t virtualRows = m + 1;
        const int64_t columnTasks = virtualRows * (g / NUM_TWO);
        const int64_t columnRank = local / columnTasks;
        // Unit order is {1,m}, {2,m-1}, ...; an odd centre column occurs once.
        const int64_t y = columnRank % NUM_TWO == 0 ? columnRank / NUM_TWO + 1 : m - columnRank / NUM_TWO;
        // The common logical round, not local task offset, prevents dQ writers
        // on distinct virtual columns from colliding within the same round.
        const int64_t z = (r - 1 + y) % columnTasks;
        const int64_t a = z / pairGroup;
        const int64_t headPair = pairGroup * (a / virtualRows) + z % pairGroup;
        const int64_t x = a % virtualRows + 1;
        coordinateInfo.n2Idx = 1;
        if (x >= y + 1) {
            coordinateInfo.gIdx = NUM_TWO * headPair + 1;
            coordinateInfo.s1Idx = x - 1;
            coordinateInfo.s2Idx = y;
        } else {
            coordinateInfo.gIdx = NUM_TWO * headPair + NUM_TWO;
            coordinateInfo.s1Idx = m + 1 - x;
            coordinateInfo.s2Idx = m + 1 - y;
        }
    } else {
        const int64_t groupTasks = m * n * g;
        coordinateInfo.n2Idx = local / groupTasks + 1;
        local %= groupTasks;
        // Keep one S2 column in the existing L1 reuse path across all G heads.
        coordinateInfo.s2Idx = local / (g * m) + 1;
        coordinateInfo.gIdx = (local % (g * m)) / m + 1;
        coordinateInfo.s1Idx = local % m + 1;
    }
}

template <bool CAUSAL_MIRROR>
__aicore__ inline int64_t GetTNDGqaOwnedBatchTasks(int64_t m, int64_t n, int64_t n1)
{
    if constexpr (CAUSAL_MIRROR) {
        return m * (m + 1) / NUM_TWO * n1;
    } else {
        return m * n * n1;
    }
}

template <const int64_t CUBE_BASEM, const int64_t CUBE_BASEN, const bool CAUSAL_MIRROR>
__aicore__ inline void CalTNDGqaOwnedIndex(const __gm__ uint8_t* actualSeqQlenAddr,
                                           const __gm__ uint8_t* actualSeqKvlenAddr, const __gm__ int64_t* prefix,
                                           const __gm__ int64_t* unitStart, int64_t deterMaxRound, int64_t b,
                                           int64_t n2, int64_t g, int64_t j, int64_t r, int64_t step, int64_t pairGroup,
                                           CoordinateInfo& coordinateInfo)
{
    coordinateInfo.batchId = -1;
    if (r > deterMaxRound || unitStart[j - 1] + r > unitStart[j]) {
        return;
    }
    const int64_t task = unitStart[j - 1] + r - 1;
    const int64_t n1 = n2 * g;
    int64_t group = 0;
    if constexpr (CAUSAL_MIRROR) {
        while ((group + 1) * step < b && task >= prefix[group + 1] * n1) {
            ++group;
        }
    } else {
        // Find the last batch-group start not greater than this zero-based task.
        // The endpoint prefix, when present, is not a valid batch-group start.
        int64_t high = (b - 1) / step;
        while (group < high) {
            const int64_t middle = group + (high - group + 1) / NUM_TWO;
            if (task >= prefix[middle] * n1) {
                group = middle;
            } else {
                high = middle - 1;
            }
        }
    }
    int64_t batch = group * step;
    int64_t local = task - prefix[group] * n1;
    int64_t actualS1Len = 0;
    int64_t actualS2Len = 0;
    int64_t m = 0;
    int64_t n = 0;
    // Resolve at most one compressed-prefix interval, including its last batch.
    while (batch < b) {
        GetSeqQlenKvlenByBidx(actualSeqQlenAddr, actualSeqKvlenAddr, batch, actualS1Len, actualS2Len);
        m = (actualS1Len + CUBE_BASEM - 1) / CUBE_BASEM;
        n = (actualS2Len + CUBE_BASEN - 1) / CUBE_BASEN;
        const int64_t batchTasks = GetTNDGqaOwnedBatchTasks<CAUSAL_MIRROR>(m, n, n1);
        if (local < batchTasks) {
            break;
        }
        local -= batchTasks;
        ++batch;
    }
    if (batch >= b || m == 0 || n == 0) {
        return;
    }
    coordinateInfo.actualS1Len = actualS1Len;
    coordinateInfo.actualS2Len = actualS2Len;
    coordinateInfo.s1Outer = m;
    coordinateInfo.s2Outer = n;
    coordinateInfo.batchId = batch + 1;
    MapTNDGqaOwnedTask<CAUSAL_MIRROR>(g, r, pairGroup, coordinateInfo, local, m, n);
}

} // namespace commondef

#endif // FLASH_ATTENTION_SCORE_GRAD_DETER_TND_SHAPE_H_
