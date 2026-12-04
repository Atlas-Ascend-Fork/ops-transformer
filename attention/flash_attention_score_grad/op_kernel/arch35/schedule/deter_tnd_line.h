/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef FLASH_ATTENTION_SCORE_GRAD_DETER_TND_LINE_H_
#define FLASH_ATTENTION_SCORE_GRAD_DETER_TND_LINE_H_

#include "deter_dense.h"
#include "deter_tnd_band.h"
#include "deter_tnd_runs.h"

namespace commondef {
__aicore__ inline int64_t GetTNDPrefixTailIndex(int64_t b, int64_t step)
{
    return b > DETER_PREFIX_THRESHOLD ? Ceil<int64_t>(b + 1, step) : b + 1;
}

__aicore__ inline void GetTNDLeftUpVirt(int64_t m, int64_t n, int64_t& virtM, int64_t& virtN)
{
    if (m < n) {
        n = m;
    }
    virtM = NUM_TWO * m - n + 1;
    virtN = n;
}

__aicore__ inline void GetTNDRightDownVirt(int64_t m, int64_t n, int64_t& virtM, int64_t& virtN)
{
    m -= GetTNDRightDownRowShift(m, n);
    if (m < 1 || n < 1) {
        virtM = 0;
        virtN = 0;
        return;
    }
    virtM = m;
    virtN = NUM_TWO * n - m + NUM_THREE;
}

constexpr int64_t TND_LINE_TINY_AREA = 8;

__aicore__ inline bool TNDRunIsLineWorthy(int64_t k, int64_t virtM, int64_t virtN, int64_t pairCount)
{
    if (virtM <= 0 || virtN <= 0 || virtM * virtN <= TND_LINE_TINY_AREA) {
        return false;
    }
    return pairCount > 0 && virtN * pairCount >= k && virtM >= Min(k, virtN);
}

__aicore__ inline int64_t CalTNDBandWideCols(int64_t m, int64_t n, int64_t p, int64_t q)
{
    const int64_t nNew = Min(m - 1 + q, n);
    const int64_t l1 = m - p;
    const int64_t l2 = p + q - m;
    const int64_t l3 = nNew - l1 - l2;
    const int64_t foldCols = Max(static_cast<int64_t>(0), l3 - p + 1);
    return nNew - foldCols;
}

__aicore__ inline int64_t CalTNDBandNarrowRounds(int64_t k, int64_t n1, int64_t m, int64_t n, int64_t p, int64_t q)
{
    const int64_t l1 = q - 1;
    const int64_t l2 = Min(n - q + 1, m + NUM_TWO - p - q);
    const int64_t l3 = Max(static_cast<int64_t>(0), Min(p + n - m - 1, p + q - NUM_TWO));
    int64_t overlap = 0;
    int64_t nNew = l1 + l2 + l3;
    if (l3 != 0 && p <= l3) {
        overlap = Min(l3 - p + 1, l1);
    }
    const int64_t seg = p + q - 1;
    return seg * Ceil<int64_t>((nNew - overlap) * n1 + overlap, k);
}

__aicore__ inline int64_t CalTNDBandLineRounds(int64_t k, int64_t n1, int64_t m, int64_t n, int64_t p, int64_t q)
{
    if (p + q < NUM_TWO) {
        return 0;
    }
    if (p >= m) {
        return Ceil<int64_t>(n * n1, k) * m;
    }
    if (p + q <= m) {
        return CalTNDBandNarrowRounds(k, n1, m, n, p, q);
    }
    return Ceil<int64_t>(CalTNDBandWideCols(m, n, p, q) * n1, k) * m;
}

__aicore__ inline void MapTNDTriToBatch(int64_t tri, int64_t n1, int64_t runHead, int64_t& batchId)
{
    batchId = (runHead + tri / n1) * n1 + (tri % n1) + 1;
}

__aicore__ inline void MapTNDCopyToBatch(int64_t copyId, int64_t n1, int64_t runHead, int64_t& batchId)
{
    MapTNDTriToBatch(copyId - 1, n1, runHead, batchId);
}

template <const int64_t CUBE_BASEM, const int64_t CUBE_BASEN, const bool LEFT_UP>
__aicore__ inline void BindTNDCausalMappedBatch(const __gm__ uint8_t* actualSeqQlenAddr,
                                                const __gm__ uint8_t* actualSeqKvlenAddr, int64_t runHead, int64_t n1,
                                                int64_t n1Id, int64_t x, int64_t y, CoordinateInfo& coordinateInfo)
{
    MapTNDTriToBatch(n1Id - 1, n1, runHead, coordinateInfo.batchId);
    int64_t realM = 0;
    int64_t realN = 0;
    LoadTNDOuterMN<CUBE_BASEM, CUBE_BASEN>(actualSeqQlenAddr, actualSeqKvlenAddr, runHead + (n1Id - 1) / n1, realM,
                                           realN, coordinateInfo);
    coordinateInfo.s1Idx = LEFT_UP ? x : (x + GetTNDRightDownRowShift(realM, realN));
    coordinateInfo.s2Idx = y;
}

template <const int64_t CUBE_BASEM, const int64_t CUBE_BASEN>
__aicore__ inline void BindTNDBandMappedBatch(const __gm__ uint8_t* actualSeqQlenAddr,
                                              const __gm__ uint8_t* actualSeqKvlenAddr, int64_t runHead, int64_t n1,
                                              int64_t copyId, int64_t x, int64_t y, int64_t rawP, int64_t rawQ,
                                              CoordinateInfo& coordinateInfo)
{
    MapTNDCopyToBatch(copyId, n1, runHead, coordinateInfo.batchId);
    coordinateInfo.p = rawP;
    coordinateInfo.q = rawQ;
    int64_t dummyM = 0;
    int64_t dummyN = 0;
    int64_t dummyP = 0;
    int64_t dummyQ = 0;
    LoadTNDBandMN<CUBE_BASEM, CUBE_BASEN>(actualSeqQlenAddr, actualSeqKvlenAddr, runHead + (copyId - 1) / n1, dummyM,
                                          dummyN, dummyP, dummyQ, coordinateInfo);
    coordinateInfo.s1Idx = x;
    coordinateInfo.s2Idx = y;
}

__aicore__ inline bool MapTNDLeftUp(int64_t m, int64_t n, int64_t pairId, int64_t pairBatchCount, int64_t& x,
                                    int64_t& y, int64_t& n1Id)
{
    if (x > m) {
        y = n + 1 - y;
        x = NUM_TWO * m + 1 - x;
        n1Id = NUM_TWO * pairId;
    } else if (x < y) {
        y = n + 1 - y;
        x = n - x;
        n1Id = NUM_TWO * pairId;
    } else {
        n1Id = NUM_TWO * pairId - 1;
    }
    return n1Id >= 1 && n1Id <= pairBatchCount && y >= 1 && y <= n && y <= x && x <= m;
}

__aicore__ inline bool MapTNDRightDown(int64_t m, int64_t n, int64_t pairId, int64_t pairBatchCount, int64_t& x,
                                       int64_t& y, int64_t& n1Id)
{
    const int64_t nExt = n + 1;
    if (y >= x + nExt - m + 1) {
        y = NUM_TWO * nExt - m - y + NUM_TWO;
        x = m + 1 - x;
        n1Id = NUM_TWO * pairId;
    } else {
        n1Id = NUM_TWO * pairId - 1;
    }
    return n1Id >= 1 && n1Id <= pairBatchCount && IsTNDRightDownValid(m, n, x, y);
}

__aicore__ inline bool MapTNDBandWide(int64_t m, int64_t n, int64_t p, int64_t q, int64_t& x, int64_t& y)
{
    const int64_t l1 = m - p;
    const int64_t l2 = p + q - m;
    const int64_t l3 = n - l1 - l2;
    const int64_t foldCols = Max(static_cast<int64_t>(0), l3 - p + 1);
    if (foldCols > 0 && y <= foldCols && x >= p + y) {
        y = n - foldCols + y;
    } else if (y <= l1 && x >= p + y) {
        return false;
    }
    if (y > l1 + l2 && x <= y - l1 - l2) {
        return false;
    }
    return x >= 1 && x <= m && y >= 1 && y <= n;
}

template <const int64_t CUBE_BASEM, const int64_t CUBE_BASEN, const bool LEFT_UP>
__aicore__ inline void MapTNDCausalLineRound(const __gm__ uint8_t* actualSeqQlenAddr,
                                             const __gm__ uint8_t* actualSeqKvlenAddr, int64_t& n1, int64_t& k,
                                             int64_t& j, CoordinateInfo& coordinateInfo, int64_t& a, int64_t& runHead,
                                             int64_t& m, int64_t& n, int64_t& virtM, int64_t& virtN,
                                             const int64_t total, const int64_t runPairs, const int64_t pairSpace,
                                             const int64_t pairRounds)
{
    if (a <= pairRounds && runPairs > 0) {
        int64_t pairId = 0;
        int64_t x = 0;
        int64_t y = 0;
        const bool ok = CalTNDDenseLine(k, virtM, virtN, runPairs, j, a, pairId, x, y);
        int64_t n1Id = 0;
        const bool mapped = ok && (LEFT_UP ? MapTNDLeftUp(m, n, pairId, pairSpace, x, y, n1Id) :
                                             MapTNDRightDown(m, n, pairId, pairSpace, x, y, n1Id));
        if (mapped) {
            BindTNDCausalMappedBatch<CUBE_BASEM, CUBE_BASEN, LEFT_UP>(actualSeqQlenAddr, actualSeqKvlenAddr, runHead,
                                                                      n1, n1Id, x, y, coordinateInfo);
        }
        return;
    }
    const int64_t singleRound = a - pairRounds;
    int64_t x = 0;
    int64_t y = 0;
    bool ok = false;
    if (LEFT_UP) {
        ok = CalTNDSingleCausalPos(k, m, n, j, singleRound, x, y);
    } else {
        int64_t w = 0;
        ok = CalTNDDenseLine(k, m, n, 1, j, singleRound, w, x, y) && IsTNDRightDownValid(m, n, x, y);
    }
    if (ok) {
        BindTNDCausalMappedBatch<CUBE_BASEM, CUBE_BASEN, LEFT_UP>(actualSeqQlenAddr, actualSeqKvlenAddr, runHead, n1,
                                                                  total, x, y, coordinateInfo);
    }
}

template <const int64_t CUBE_BASEM, const int64_t CUBE_BASEN, const bool LEFT_UP>
__aicore__ inline void CalTNDCausalLineRunIndex(const __gm__ uint8_t* actualSeqQlenAddr,
                                                const __gm__ uint8_t* actualSeqKvlenAddr, const __gm__ int64_t* prefix,
                                                int64_t b, int64_t n1, int64_t k, int64_t j, int64_t r, int64_t step,
                                                CoordinateInfo& coordinateInfo)
{
    coordinateInfo.batchId = -1;
    const int64_t batchTypeBase = BinarySearch(prefix, b, r, step);
    int64_t a = r - prefix[batchTypeBase];
    int64_t bIdx = batchTypeBase * step;
    if (bIdx >= b || a < 1) {
        return;
    }
    while (bIdx < b) {
        int64_t runHead = bIdx;
        int64_t runEnd = bIdx;
        int64_t m = 0;
        int64_t n = 0;
        ExpandTNDCausalRun<CUBE_BASEM, CUBE_BASEN>(actualSeqQlenAddr, actualSeqKvlenAddr, b, bIdx, LEFT_UP, runHead,
                                                   runEnd, m, n, coordinateInfo);
        const int64_t groupSize = runEnd - runHead + 1;
        if (bIdx > runHead || m <= 0 || n <= 0 || (m == 1 && n == 1)) {
            bIdx = runEnd + 1;
            continue;
        }
        int64_t virtM = 0;
        int64_t virtN = 0;
        if (LEFT_UP) {
            GetTNDLeftUpVirt(m, n, virtM, virtN);
        } else {
            GetTNDRightDownVirt(m, n, virtM, virtN);
        }
        const int64_t total = n1 * groupSize;
        const int64_t runPairs = total / NUM_TWO;
        const int64_t pairSpace = runPairs * NUM_TWO;
        const int64_t pairRounds = (runPairs > 0 && virtN > 0) ? (Ceil<int64_t>(virtN * runPairs, k) * virtM) : 0;
        const int64_t singleRounds =
            (total % NUM_TWO == 1) ? (LEFT_UP ? CalTNDSingleCausalRounds(k, m, n) : (Ceil<int64_t>(n, k) * m)) : 0;
        const int64_t runRounds = pairRounds + singleRounds;
        if (a <= runRounds) {
            MapTNDCausalLineRound<CUBE_BASEM, CUBE_BASEN, LEFT_UP>(actualSeqQlenAddr, actualSeqKvlenAddr, n1, k, j,
                                                                   coordinateInfo, a, runHead, m, n, virtM, virtN,
                                                                   total, runPairs, pairSpace, pairRounds);
            return;
        }
        a -= runRounds;
        bIdx = runEnd + 1;
    }
}

template <const int64_t CUBE_BASEM, const int64_t CUBE_BASEN>
__aicore__ inline void CalTNDCausalLineIndex(const __gm__ uint8_t* actualSeqQlenAddr,
                                             const __gm__ uint8_t* actualSeqKvlenAddr, const __gm__ int64_t* prefix0,
                                             const __gm__ int64_t* prefixSingle, int64_t b, int64_t N1, int64_t k,
                                             int64_t j, int64_t r, int64_t step, int64_t sparseMode,
                                             CoordinateInfo& coordinateInfo)
{
    if (r <= prefix0[0]) {
        coordinateInfo.batchId = -1;
        const int64_t task = (r - 1) * k + j;
        const int64_t bucket = BinarySearch(prefixSingle, b, task, step);
        int64_t remaining = task - prefixSingle[bucket];
        for (int64_t batch = bucket * step; batch < b; ++batch) {
            int64_t m = 0;
            int64_t n = 0;
            LoadTNDOuterMN<CUBE_BASEM, CUBE_BASEN>(actualSeqQlenAddr, actualSeqKvlenAddr, batch, m, n, coordinateInfo);
            TrimTNDCausalMN(m, n, sparseMode != RIGHT_DOWN_CAUSAL);
            if (m != 1 || n != 1) {
                continue;
            }
            if (remaining <= N1) {
                BindTNDCausalMappedBatch<CUBE_BASEM, CUBE_BASEN, true>(actualSeqQlenAddr, actualSeqKvlenAddr, batch, N1,
                                                                       remaining, 1, 1, coordinateInfo);
                return;
            }
            remaining -= N1;
        }
        return;
    }
    if (sparseMode == RIGHT_DOWN_CAUSAL) {
        CalTNDCausalLineRunIndex<CUBE_BASEM, CUBE_BASEN, false>(actualSeqQlenAddr, actualSeqKvlenAddr, prefix0, b, N1,
                                                                k, j, r, step, coordinateInfo);
    } else {
        CalTNDCausalLineRunIndex<CUBE_BASEM, CUBE_BASEN, true>(actualSeqQlenAddr, actualSeqKvlenAddr, prefix0, b, N1, k,
                                                               j, r, step, coordinateInfo);
    }
}

template <const int64_t CUBE_BASEM, const int64_t CUBE_BASEN>
__aicore__ inline void MapTNDBandLineTail(const __gm__ uint8_t* actualSeqQlenAddr,
                                          const __gm__ uint8_t* actualSeqKvlenAddr, int64_t& n1, int64_t k, int64_t j,
                                          CoordinateInfo& coordinateInfo, const int64_t rawP, const int64_t rawQ,
                                          int64_t& a, int64_t& runHead, int64_t& m, int64_t& n, int64_t p, int64_t q,
                                          const int64_t copies)
{
    const int64_t l3 = Max(static_cast<int64_t>(0), Min(p + n - m - 1, p + q - NUM_TWO));
    const int64_t seg = p + q - 1;
    const int64_t a1 = Ceil<int64_t>(a, seg);
    int64_t a2 = a % seg;
    a2 = a2 != 0 ? a2 : seg;
    if (l3 == 0 || n - m < 1) {
        const int64_t idx = (a1 - 1) * k + j;
        const int64_t w = Ceil<int64_t>(idx, n);
        int64_t y = idx % n;
        y = y != 0 ? y : n;
        const int64_t x = y + a2 - q;
        if (w >= 1 && w <= copies && x >= 1 && x <= m && y >= 1 && y <= n) {
            BindTNDBandMappedBatch<CUBE_BASEM, CUBE_BASEN>(actualSeqQlenAddr, actualSeqKvlenAddr, runHead, n1, w, x, y,
                                                           rawP, rawQ, coordinateInfo);
        }
        return;
    }
    const int64_t yAbs = (a1 - 1) * k + j;
    const int64_t xAbs = yAbs + a2 - q;
    if (xAbs < 1) {
        return;
    }
    const int64_t w = Ceil<int64_t>(xAbs, m);
    int64_t x = xAbs % m;
    x = x != 0 ? x : m;
    const int64_t y = x + q - a2;
    if (w >= 1 && w <= copies && x >= 1 && x <= m && y >= 1 && y <= n) {
        BindTNDBandMappedBatch<CUBE_BASEM, CUBE_BASEN>(actualSeqQlenAddr, actualSeqKvlenAddr, runHead, n1, w, x, y,
                                                       rawP, rawQ, coordinateInfo);
    }
}

template <const int64_t CUBE_BASEM, const int64_t CUBE_BASEN>
__aicore__ inline bool TryMapTNDWideBandLine(const __gm__ uint8_t* actualSeqQlenAddr,
                                             const __gm__ uint8_t* actualSeqKvlenAddr, int64_t& n1, int64_t& k,
                                             int64_t& j, CoordinateInfo& coordinateInfo, const int64_t rawP,
                                             const int64_t rawQ, int64_t& a, int64_t& runHead, int64_t& m, int64_t& n,
                                             int64_t& p, int64_t& q, const int64_t copies)
{
    if (p >= m) {
        int64_t w = 0;
        int64_t x = 0;
        int64_t y = 0;
        if (CalTNDDenseLine(k, m, n, copies, j, a, w, x, y) && w >= 1 && w <= copies && x >= 1 && x <= m && y >= 1 &&
            y <= n && y <= x + q - 1) {
            BindTNDBandMappedBatch<CUBE_BASEM, CUBE_BASEN>(actualSeqQlenAddr, actualSeqKvlenAddr, runHead, n1, w, x, y,
                                                           rawP, rawQ, coordinateInfo);
        }
        return true;
    }

    if (p + q > m) {
        const int64_t denseN = CalTNDBandWideCols(m, n, p, q);
        int64_t w = 0;
        int64_t x = 0;
        int64_t y = 0;
        if (CalTNDDenseLine(k, m, denseN, copies, j, a, w, x, y) && MapTNDBandWide(m, n, p, q, x, y) && w >= 1 &&
            w <= copies) {
            BindTNDBandMappedBatch<CUBE_BASEM, CUBE_BASEN>(actualSeqQlenAddr, actualSeqKvlenAddr, runHead, n1, w, x, y,
                                                           rawP, rawQ, coordinateInfo);
        }
        return true;
    }

    return false;
}

template <const int64_t CUBE_BASEM, const int64_t CUBE_BASEN>
__aicore__ inline void CalTNDBandLineIndex(const __gm__ uint8_t* actualSeqQlenAddr,
                                           const __gm__ uint8_t* actualSeqKvlenAddr, const __gm__ int64_t* prefix,
                                           int64_t b, int64_t n1, int64_t k, int64_t j, int64_t r, int64_t step,
                                           CoordinateInfo& coordinateInfo)
{
    coordinateInfo.batchId = -1;
    const int64_t rawP = coordinateInfo.p;
    const int64_t rawQ = coordinateInfo.q;
    const int64_t batchTypeBase = BinarySearch(prefix, b, r, step);
    int64_t a = r - prefix[batchTypeBase];
    int64_t bIdx = batchTypeBase * step;
    if (bIdx >= b || a < 1) {
        return;
    }

    while (bIdx < b) {
        int64_t runHead = bIdx;
        int64_t runEnd = bIdx;
        int64_t m = 0;
        int64_t n = 0;
        int64_t p = 0;
        int64_t q = 0;
        ExpandTNDBandRun<CUBE_BASEM, CUBE_BASEN>(actualSeqQlenAddr, actualSeqKvlenAddr, b, bIdx, runHead, runEnd, m, n,
                                                 p, q, coordinateInfo);
        const int64_t groupSize = runEnd - runHead + 1;
        if (bIdx > runHead) {
            bIdx = runEnd + 1;
            continue;
        }
        const int64_t copies = n1 * groupSize;
        const int64_t soloRounds = CalTNDBandLineRounds(k, copies, m, n, p, q);
        if (a > soloRounds) {
            a -= soloRounds;
            bIdx = runEnd + 1;
            continue;
        }

        if (TryMapTNDWideBandLine<CUBE_BASEM, CUBE_BASEN>(actualSeqQlenAddr, actualSeqKvlenAddr, n1, k, j,
                                                          coordinateInfo, rawP, rawQ, a, runHead, m, n, p, q, copies)) {
            return;
        }

        MapTNDBandLineTail<CUBE_BASEM, CUBE_BASEN>(actualSeqQlenAddr, actualSeqKvlenAddr, n1, k, j, coordinateInfo,
                                                   rawP, rawQ, a, runHead, m, n, p, q, copies);
        return;
    }
}

} // namespace commondef

#endif // FLASH_ATTENTION_SCORE_GRAD_DETER_TND_LINE_H_
