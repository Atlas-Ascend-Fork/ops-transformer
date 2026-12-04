/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef FLASH_ATTENTION_SCORE_GRAD_DETER_DENSE_H_
#define FLASH_ATTENTION_SCORE_GRAD_DETER_DENSE_H_

#if ASC_DEVKIT_MAJOR >= 9
#include "kernel_basic_intf.h"
#else
#include "kernel_operator.h"
#endif
#include "../flash_attention_score_grad_common.h"
#define FAG_GQA_BAND_INLINE __aicore__ inline
#include "../deter_gqa_band_index.h"

namespace commondef {
constexpr int64_t DETER_PREFIX_NUM = 132;
constexpr int64_t DETER_PREFIX_THRESHOLD = 128;
constexpr int64_t M_BASE_64 = 64;
constexpr int64_t N_BASE_128 = 128;

__aicore__ inline int64_t Square(int64_t num)
{
    return num * num;
}

__aicore__ inline int64_t Gcd(int64_t a, int64_t b)
{
    int64_t r;
    while (b > 0) {
        r = a % b;
        a = b;
        b = r;
    }
    return a;
}

__aicore__ inline int64_t AbsCeil(int64_t num1, int64_t num2)
{
    bool isNegative = (num1 < 0) || (num2 < 0);
    int64_t result = (abs(num1) + abs(num2) - 1) / abs(num2);
    return isNegative ? -result : result;
}

struct CoordinateInfo {
    int64_t batchId = 0;
    int64_t n2Idx = 0;
    int64_t gIdx = 0;
    int64_t s1Idx = 0;
    int64_t s2Idx = 0;

    int64_t s1Outer = 0;
    int64_t s2Outer = 0;
    int64_t actualS1Len = 0;
    int64_t actualS2Len = 0;
    int64_t sparseMode = NO_MASK;

    int64_t mOffset = 0;
    int64_t nOffset = 0;

    int64_t m = 0;
    int64_t n = 0;
    int64_t p = 0;
    int64_t q = 0;
};

template <uint8_t mode = 0>
__aicore__ inline void TransDeterRound(int64_t& r, bool& useEvenCol, int64_t rMax)
{
    if constexpr (mode == 0) {
        return;
    } else if constexpr (mode == 1) {
        useEvenCol = r % NUM_TWO == 1;
        r = (r + 1) / NUM_TWO;
        return;
    } else {
        if (r > rMax) {
            r = r - rMax;
            useEvenCol = true;
        }
        return;
    }
}

template <uint8_t mode = 0>
__aicore__ inline void TransTilingSplitMode(int64_t& m, int64_t& n, int64_t& r, bool& useEvenCol, int64_t rMax)
{
    if constexpr (mode == 0) {
        return;
    } else if constexpr (mode == 1) {
        m = Ceil<int64_t>(m, static_cast<int64_t>(NUM_TWO));
        TransDeterRound<mode>(r, useEvenCol, rMax);
        return;
    } else {
        n = Ceil<int64_t>(n, static_cast<int64_t>(NUM_TWO));
        TransDeterRound<mode>(r, useEvenCol, rMax);
        return;
    }
}

template <uint8_t mode = 0, const bool IS_TND = false>
__aicore__ inline void TransTilingSplitModeBack(CoordinateInfo& coordinateInfo, bool useEvenCol)
{
    if constexpr (mode == 0) {
        return;
    } else if constexpr (mode == 1) {
        coordinateInfo.s1Idx = useEvenCol ? coordinateInfo.s1Idx * NUM_TWO - 1 : coordinateInfo.s1Idx * NUM_TWO;
        if constexpr (IS_TND) {
            coordinateInfo.s1Outer = Ceil<int64_t>(coordinateInfo.actualS1Len, M_BASE_64);
        }
        return;
    } else {
        coordinateInfo.s2Idx = useEvenCol ? NUM_TWO * coordinateInfo.s2Idx : NUM_TWO * coordinateInfo.s2Idx - 1;
        if constexpr (IS_TND) {
            coordinateInfo.s2Outer = Ceil<int64_t>(coordinateInfo.actualS2Len, N_BASE_128);
        }
        return;
    }
}

__aicore__ inline void InitCoordinateInfo(int64_t s1Outer, int64_t s2Outer, int64_t mOffset, int64_t nOffset,
                                          CoordinateInfo& coordinateInfo)
{
    coordinateInfo.s1Outer = s1Outer;
    coordinateInfo.s2Outer = s2Outer;
    coordinateInfo.mOffset = mOffset;
    coordinateInfo.nOffset = nOffset;
}

__aicore__ inline void CalDenseIndex(int64_t k, int64_t m, int64_t n, int64_t b, int64_t j, int64_t r,
                                     CoordinateInfo& coordinate)
{
    k = Min(k, b * m);
    if (j > k) {
        coordinate.batchId = -1;
        return;
    }

    int64_t p = (Ceil<int64_t>(r, m) - 1) * k + j;
    // Determine w and y
    int64_t w = p % b;
    w = (w != 0) ? w : b;
    int64_t y = Ceil<int64_t>(p, b);

    int64_t y1 = y % m;
    y1 = (y1 != 0) ? y1 : m;
    int64_t r1 = r % m;
    r1 = (r1 != 0) ? r1 : m;

    // Calculate x
    int64_t x = y1 + r1 - 1;
    if (x > m) {
        x -= m;
    }

    // Check if all values are within the valid ranges
    if (w >= 1 && w <= b && x >= 1 && x <= m && y >= 1 && y <= n) {
        coordinate.batchId = w;
        coordinate.s1Idx = x;
        coordinate.s2Idx = y;
    } else {
        coordinate.batchId = -1;
    }
    return;
}

// Group consecutive physical heads, rotating the active core subset between chunks.
// Coordinates remain one-based; CalBandDeterIndex restores the physical window origin.
__aicore__ inline void CalGroupedBandIndex(const __gm__ optiling::fag::GqaBandSchedule& plan, int64_t j, int64_t r,
                                           CoordinateInfo& coordinate)
{
    coordinate.batchId = -1;
    const int64_t groups = plan.groupsPerChunk;
    const int64_t m = plan.phases[0].m;
    const int64_t n = plan.phases[0].n;
    if (plan.k <= 0 || plan.b <= 0 || plan.g != 1 || groups <= 0 || groups > plan.b || m <= 0 || n <= 0 ||
        plan.fullRounds <= 0 || r < 1 || r > plan.totalRounds || j < 1 || j > plan.k) {
        return;
    }

    const int64_t zeroBasedRound = r - 1;
    const int64_t fullChunks = plan.b / groups;
    const int64_t fullEnd = fullChunks * plan.fullRounds;
    const bool isTail = zeroBasedRound >= fullEnd;
    const int64_t chunk = isTail ? fullChunks : zeroBasedRound / plan.fullRounds;
    const int64_t localRound = isTail ? zeroBasedRound - fullEnd : zeroBasedRound % plan.fullRounds;
    const int64_t headBase = chunk * groups;
    const int64_t groupSize = Min(groups, plan.b - headBase);
    const int64_t chunkRounds = isTail ? plan.tailRounds : plan.fullRounds;
    if (groupSize <= 0 || localRound >= chunkRounds) {
        return;
    }

    const int64_t logicalCore = (j - 1 + headBase) % plan.k;
    const int64_t activeK = Min(plan.k, groupSize * m);
    // Rotate over all physical cores before filtering, so inactive cores cannot duplicate an owner.
    if (logicalCore >= activeK) {
        return;
    }
    CalDenseIndex(activeK, m, n, groupSize, logicalCore + 1, localRound + 1, coordinate);
    if (coordinate.batchId > 0) {
        coordinate.batchId += headBase;
    }
}

__aicore__ inline void CalDenseIndexForSingleN(int64_t k, int64_t m, int64_t b, int64_t j, int64_t r, int64_t R,
                                               CoordinateInfo& coordinate)
{
    int64_t n = 1;
    int64_t ID = (j - 1) * R + r;
    int64_t num = m * n;

    int64_t delta1 = (ID - 1) / num + 1;
    int64_t delta = ID % num;
    delta = delta == 0 ? num : delta;

    int64_t g = Gcd(m, R);
    int64_t t1 = R / g;
    int64_t t2 = m / g;

    int64_t x = ((delta - 1) % m) + 1;
    int64_t y = (delta - 1) / m + 1;

    if (t1 < n) {
        int64_t n1 = (n % t1);
        n1 = n1 == 0 ? t1 : n1;
        if (y <= n - n1) {
            int64_t delta_adj = Ceil<int64_t>(y, t1);
            delta += delta_adj;
            if (delta > delta_adj * t2 * R) {
                delta -= t2 * R;
            }
            x = ((delta - 1) % m) + 1;
            y = (delta - 1) / m + 1;
        }
    }
    coordinate.batchId = delta1;
    coordinate.s1Idx = x;
    coordinate.s2Idx = y;
}

__aicore__ inline void CalDenseSwizzleIndex(int64_t k, int64_t m, int64_t n, int64_t b, int64_t j, int64_t r,
                                            CoordinateInfo& coordinate)
{
    j = j - 1;
    r = r - 1;
    k = Min(k, b * m);
    if (j > k) {
        coordinate.batchId = -1;
        return;
    }
    int64_t p = (r / m) * k + j;
    int64_t w = p / n;
    int64_t y = p % n;
    int64_t x = (y + r) % m;
    if (x >= m) {
        x -= m;
    }
    w += 1;
    x += 1;
    y += 1;
    // Check if all values are within the valid ranges
    if (w >= 1 && w <= b && x >= 1 && x <= m && y >= 1 && y <= n) {
        coordinate.batchId = w;
        coordinate.s1Idx = x;
        coordinate.s2Idx = y;
    } else {
        coordinate.batchId = -1;
    }
    return;
}

__aicore__ inline void AdjustGqaDenseRowOffset(int64_t m, int64_t n, int64_t& g, int64_t R, int64_t& ID, int64_t& N,
                                               int64_t& b_id, int64_t& y, int64_t& w, int64_t t2, int64_t& t1_new,
                                               int64_t offset)
{
    if (t1_new < n) {
        int64_t n1 = (n % t1_new);
        n1 = n1 != 0 ? n1 : t1_new;
        if (y <= n - n1) {
            int64_t delta = Ceil<int64_t>(y, t1_new);
            ID += delta;
            if (ID > (delta - 1) * t2 * m * R + offset * t2 * R) {
                ID -= t2 * R;
            }
            b_id = ID % N;
            b_id = b_id != 0 ? b_id : N;
            b_id = Ceil<int64_t>(b_id, g);
            w = ID % g;
            w = w != 0 ? w : g;
            y = Ceil<int64_t>(ID, N);
        }
    }
}

__aicore__ inline void CalGQADenseIndex(int64_t k, int64_t m, int64_t n, int64_t b, int64_t core_id, int64_t round_id,
                                        int64_t g, CoordinateInfo& coordinate, int64_t denseRound = 0)
{
    coordinate.batchId = -1;
    k = Min(Min(k, b * g * m), b * n);
    int64_t R = denseRound > 0 ? denseRound : Max(Max(Ceil<int64_t>(b * n * g, k), Ceil<int64_t>(n, m)), g);
    if (core_id < 1 || core_id > k || round_id < 1 || round_id > R * m) {
        return;
    }
    int64_t ID = (core_id - 1) * R + Ceil<int64_t>(round_id, m);
    int64_t local_id = round_id % m;
    local_id = local_id != 0 ? local_id : m;

    int64_t num = g * n;
    if (ID > num * b) {
        return;
    }

    int64_t N = b * g;
    int64_t b_id = ID % N;
    b_id = b_id != 0 ? b_id : N;
    b_id = Ceil<int64_t>(b_id, g);
    int64_t y = Ceil<int64_t>(ID, N);
    int64_t w = ID % g;
    w = w != 0 ? w : g;

    int64_t gcd = Gcd(N, R);
    int64_t t1 = R / gcd;
    // 实际不需要计算t2也可以 因为t2*R就是t1*b
    int64_t t2 = N / gcd;

    int64_t t1_new = t1 * m;
    int64_t y1 = y % t1_new;
    y1 = y1 != 0 ? y1 : t1_new;
    int64_t offset = Ceil<int64_t>(y1, t1);

    AdjustGqaDenseRowOffset(m, n, g, R, ID, N, b_id, y, w, t2, t1_new, offset);

    int64_t x = local_id + offset - 1;
    if (x > m) {
        x -= m;
    }

    coordinate.batchId = w + (b_id - 1) * g;
    coordinate.s1Idx = x;
    coordinate.s2Idx = y;
}

__aicore__ inline void CalCausalSwizzleIndex(int64_t k, int64_t m, int64_t n, int64_t b, int64_t j, int64_t r,
                                             CoordinateInfo& coordinate)
{
    // 按照相邻B或者N拼接成一个完整S1S2
    int64_t nNew = n + 1;
    if (m != n) {
        nNew = (n - m + NUM_TWO) + (n + 1);
    }
    int64_t bNew = b >> 1;
    CalDenseSwizzleIndex(k, m, nNew, bNew, j, r, coordinate);
    if (coordinate.batchId == -1) {
        return;
    }

    int64_t w = coordinate.batchId;
    int64_t x = coordinate.s1Idx;
    int64_t y = coordinate.s2Idx;
    if (m == n) {
        if (y >= x + 1) {
            y = (n << 1) - m - y + NUM_TWO;
            x = m + 1 - x;
            w = (w << 1);
        } else {
            w = (w << 1) - 1;
        }
    } else {
        if (y >= x + (n + 1) - m + 1) {
            y = ((n + 1) << 1) - m - y + NUM_TWO;
            x = m + 1 - x;
            w = (w << 1);
        } else {
            w = (w << 1) - 1;
        }
    }

    // Check if all values are within the valid ranges
    if (w >= 1 && w <= b && x >= 1 && x <= m && y >= 1 && y <= n) {
        coordinate.batchId = w;
        coordinate.s1Idx = x;
        coordinate.s2Idx = y;
    } else {
        coordinate.batchId = -1;
    }
}

__aicore__ inline int64_t CalLeftUpCausalSwizzleMaxRound(int64_t k, int64_t m, int64_t n, int64_t b)
{
    int64_t pairCount = b >> 1;
    if (k <= 0 || m <= 0 || n <= 0 || pairCount <= 0) {
        return 0;
    }

    int64_t virtualM = m;
    int64_t virtualN = m + 1;
    int64_t activeK = Min(k, m * pairCount);
    if (m > n) {
        virtualM = NUM_TWO * m - n + 1;
        virtualN = n;
        activeK = Min(k, n * pairCount);
    }
    return virtualM * Ceil<int64_t>(virtualN * pairCount, activeK);
}

__aicore__ inline void CalLeftUpCausalSwizzleIndex(int64_t k, int64_t m, int64_t n, int64_t b, int64_t j, int64_t r,
                                                   CoordinateInfo& coordinate)
{
    coordinate.batchId = -1;
    int64_t pairCount = b >> 1;
    if (k <= 0 || m <= 0 || n <= 0 || pairCount <= 0 || j < 1 || r < 1) {
        return;
    }

    if (m <= n) {
        int64_t activeK = Min(k, m * pairCount);
        if (j > activeK) {
            return;
        }
        CalCausalSwizzleIndex(activeK, m, m, b, j, r, coordinate);
        return;
    }

    int64_t virtualM = NUM_TWO * m - n + 1;
    int64_t activeK = Min(k, n * pairCount);
    if (j > activeK) {
        return;
    }
    int64_t columnId = (r - 1) / virtualM * activeK + j - 1;
    if (columnId >= n * pairCount) {
        return;
    }

    int64_t pairId = columnId / n + 1;
    int64_t virtualS2 = columnId % n + 1;
    int64_t virtualS1 = (r - 1) % virtualM + 1;
    int64_t oddBatchLen = m - virtualS2 + 1;
    if (virtualS1 <= oddBatchLen) {
        coordinate.batchId = NUM_TWO * pairId - 1;
        coordinate.s1Idx = virtualS2 + virtualS1 - 1;
        coordinate.s2Idx = virtualS2;
        return;
    }

    int64_t evenBatchOffset = virtualS1 - oddBatchLen;
    coordinate.batchId = NUM_TWO * pairId;
    coordinate.s1Idx = m - evenBatchOffset + 1;
    coordinate.s2Idx = n - virtualS2 + 1;
}
} // namespace commondef

#endif // FLASH_ATTENTION_SCORE_GRAD_DETER_DENSE_H_
