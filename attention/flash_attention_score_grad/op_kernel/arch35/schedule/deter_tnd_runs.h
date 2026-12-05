/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef FLASH_ATTENTION_SCORE_GRAD_DETER_TND_RUNS_H_
#define FLASH_ATTENTION_SCORE_GRAD_DETER_TND_RUNS_H_

#include "deter_dense.h"
#include "deter_tnd_shape.h"

namespace commondef {
__aicore__ inline bool CalTNDDenseLine(int64_t k, int64_t m, int64_t n, int64_t copies, int64_t j, int64_t r,
                                       int64_t& w, int64_t& x, int64_t& y)
{
    if (j < 1 || j > k || r < 1 || copies <= 0 || m <= 0 || n <= 0) {
        return false;
    }
    const int64_t delta = r - 1;
    const int64_t y1 = (delta / m) * k + j;
    if (y1 > n * copies) {
        return false;
    }
    w = (y1 - 1) / n + 1;
    y = (y1 - 1) % n + 1;
    x = (y + delta - 1) % m + 1;
    return true;
}

__aicore__ inline void CalTNDG2k(int64_t k, int64_t j, int64_t a, int64_t l1, int64_t offset, int64_t& x, int64_t& y)
{
    if (j % NUM_TWO == 1) {
        if (a <= l1 - j + 1) {
            y = j + offset;
            x = y + a - 1;
        } else {
            y = NUM_TWO * k + 1 - j + offset;
            x = y + NUM_TWO * l1 - NUM_TWO * k + 1 - a;
        }
    } else {
        if (a >= l1 - NUM_TWO * k + 1 + j) {
            y = j + offset;
            x = y + NUM_TWO * l1 - NUM_TWO * k + 1 - a;
        } else {
            y = NUM_TWO * k + 1 - j + offset;
            x = y + a - 1;
        }
    }
}

__aicore__ inline bool CalTNDCase0(int64_t m, int64_t n, int64_t j, int64_t r, int64_t& x, int64_t& y)
{
    if (j > (n / NUM_TWO) + 1 || j < 1 || r < 1) {
        return false;
    }
    if (j % NUM_TWO == 1) {
        if (r + j <= n + 1) {
            x = r + j - 1;
            y = j;
        } else {
            x = NUM_TWO * n + NUM_TWO - j - r;
            y = n + NUM_THREE - j - (n % NUM_TWO);
        }
    } else {
        if (j <= r + 1 - (n % NUM_TWO)) {
            x = n + j - r - 1 + n % NUM_TWO;
            y = j;
        } else {
            x = n + NUM_TWO + r - j - (n % NUM_TWO);
            y = n + NUM_THREE - j - (n % NUM_TWO);
        }
    }
    return y >= 1 && y <= m && y <= x && x <= m;
}

__aicore__ inline bool CalTNDCase0Rec(int64_t k, int64_t m, int64_t n, int64_t j, int64_t r, int64_t& x, int64_t& y)
{
    if (NUM_TWO * k < m + 1 && k < n) {
        CalTNDG2k(k, j, r, m, 0, x, y);
    } else {
        if (!CalTNDCase0(m, m, j, r, x, y)) {
            return false;
        }
    }
    return y >= 1 && y <= n && y <= x && x <= m;
}

__aicore__ inline int64_t CalTNDCase0RecRounds(int64_t k, int64_t m, int64_t n)
{
    if (n <= 0) {
        return 0;
    }
    if (NUM_TWO * k < m + 1 && k < n) {
        return Max(static_cast<int64_t>(0), NUM_TWO * m - NUM_TWO * k + 1);
    }
    return m;
}

__aicore__ inline int64_t CalTNDSingleCausalRounds(int64_t k, int64_t m, int64_t n)
{
    const int64_t t = n / (NUM_TWO * k);
    const int64_t ell = n % (NUM_TWO * k);
    const int64_t rounds2k = (NUM_TWO * m + 1) * t - NUM_TWO * k * t * t;
    if (ell == 0) {
        return rounds2k;
    }
    if (t == 0) {
        return CalTNDCase0RecRounds(k, m, n);
    }
    const int64_t l = m - NUM_TWO * k * t;
    const int64_t phaseCount = Ceil<int64_t>(ell, k);
    int64_t roundsTail = 0;
    for (int64_t s = 0; s < phaseCount; ++s) {
        roundsTail += Max(static_cast<int64_t>(0), l - s * k);
    }
    return rounds2k + roundsTail;
}

__aicore__ inline bool CalTNDSingleCausalPos(int64_t k, int64_t m, int64_t n, int64_t j, int64_t r, int64_t& x,
                                             int64_t& y)
{
    if (j < 1 || j > k || r < 1) {
        return false;
    }
    const int64_t t = n / (NUM_TWO * k);
    const int64_t ell = n % (NUM_TWO * k);
    const int64_t bound2k = (NUM_TWO * m + 1) * t - NUM_TWO * k * t * t;
    if (r <= bound2k) {
        int64_t a = r;
        int64_t offset = 0;
        for (int64_t i = 0; i < t; ++i) {
            const int64_t l = m - offset;
            const int64_t blockRounds = NUM_TWO * l - NUM_TWO * k + 1;
            if (a <= blockRounds) {
                CalTNDG2k(k, j, a, l, offset, x, y);
                return y >= 1 && y <= n && y <= x && x <= m;
            }
            a -= blockRounds;
            offset += NUM_TWO * k;
        }
        return false;
    }
    int64_t a = r - bound2k;
    if (ell == 0) {
        return false;
    }
    const int64_t offset = NUM_TWO * k * t;
    const int64_t l = m - offset;
    if (t == 0) {
        return CalTNDCase0Rec(k, m, n, j, a, x, y);
    }
    const int64_t phaseCount = Ceil<int64_t>(ell, k);
    for (int64_t s = 0; s < phaseCount; ++s) {
        const int64_t phaseRounds = Max(static_cast<int64_t>(0), l - s * k);
        if (a <= phaseRounds) {
            const int64_t yLocal = s * k + j;
            const int64_t xLocal = yLocal + a - 1;
            if (yLocal >= 1 && yLocal <= ell && yLocal <= xLocal && xLocal <= l) {
                x = offset + xLocal;
                y = offset + yLocal;
                return true;
            }
            return false;
        }
        a -= phaseRounds;
    }
    return false;
}

__aicore__ inline bool IsTNDRightDownValid(int64_t m, int64_t n, int64_t x, int64_t y)
{
    return x >= 1 && x <= m && y >= 1 && y <= n && y <= x + n - m + 1;
}

template <const int64_t CUBE_BASEM, const int64_t CUBE_BASEN>
__aicore__ inline void LoadTNDOuterMN(const __gm__ uint8_t* actualSeqQlenAddr, const __gm__ uint8_t* actualSeqKvlenAddr,
                                      int64_t batchType, int64_t& m, int64_t& n, CoordinateInfo& coordinateInfo)
{
    int64_t actualS1Len = 0;
    int64_t actualS2Len = 0;
    GetSeqQlenKvlenByBidx(actualSeqQlenAddr, actualSeqKvlenAddr, batchType, actualS1Len, actualS2Len);
    if (actualS1Len <= 0 || actualS2Len <= 0) {
        m = 0;
        n = 0;
    } else {
        m = (actualS1Len + CUBE_BASEM - 1) / CUBE_BASEM;
        n = (actualS2Len + CUBE_BASEN - 1) / CUBE_BASEN;
        if (m < 1) {
            m = 1;
        }
        if (n < 1) {
            n = 1;
        }
    }
    coordinateInfo.actualS1Len = actualS1Len;
    coordinateInfo.actualS2Len = actualS2Len;
    coordinateInfo.s1Outer = m;
    coordinateInfo.s2Outer = n;
}

__aicore__ inline int64_t GetTNDRightDownRowShift(int64_t m, int64_t n)
{
    return Max(static_cast<int64_t>(0), m - n - 1);
}

__aicore__ inline void TrimTNDCausalMN(int64_t& m, int64_t& n, bool leftUp)
{
    if (leftUp) {
        if (m < n) {
            n = m;
        }
    } else {
        m -= GetTNDRightDownRowShift(m, n);
    }
}

template <const int64_t CUBE_BASEM, const int64_t CUBE_BASEN>
__aicore__ inline void ExpandTNDCausalRun(const __gm__ uint8_t* actualSeqQlenAddr,
                                          const __gm__ uint8_t* actualSeqKvlenAddr, int64_t b, int64_t bIdx,
                                          bool leftUp, int64_t& runHead, int64_t& runEnd, int64_t& m, int64_t& n,
                                          CoordinateInfo& coordinateInfo)
{
    LoadTNDOuterMN<CUBE_BASEM, CUBE_BASEN>(actualSeqQlenAddr, actualSeqKvlenAddr, bIdx, m, n, coordinateInfo);
    TrimTNDCausalMN(m, n, leftUp);
    runHead = bIdx;
    while (runHead > 0) {
        int64_t prevM = 0;
        int64_t prevN = 0;
        CoordinateInfo prevInfo;
        LoadTNDOuterMN<CUBE_BASEM, CUBE_BASEN>(actualSeqQlenAddr, actualSeqKvlenAddr, runHead - 1, prevM, prevN,
                                               prevInfo);
        TrimTNDCausalMN(prevM, prevN, leftUp);
        if (prevM != m || prevN != n) {
            break;
        }
        runHead -= 1;
    }
    runEnd = bIdx;
    while (runEnd + 1 < b) {
        int64_t nextM = 0;
        int64_t nextN = 0;
        CoordinateInfo nextInfo;
        LoadTNDOuterMN<CUBE_BASEM, CUBE_BASEN>(actualSeqQlenAddr, actualSeqKvlenAddr, runEnd + 1, nextM, nextN,
                                               nextInfo);
        TrimTNDCausalMN(nextM, nextN, leftUp);
        if (nextM != m || nextN != n) {
            break;
        }
        runEnd += 1;
    }
}

template <const int64_t CUBE_BASEM, const int64_t CUBE_BASEN>
__aicore__ inline void LoadTNDBandMN(const __gm__ uint8_t* actualSeqQlenAddr, const __gm__ uint8_t* actualSeqKvlenAddr,
                                     int64_t bIdx, int64_t& m, int64_t& n, int64_t& p, int64_t& q,
                                     CoordinateInfo& coordinateInfo)
{
    LoadTNDOuterMN<CUBE_BASEM, CUBE_BASEN>(actualSeqQlenAddr, actualSeqKvlenAddr, bIdx, m, n, coordinateInfo);
    if (m < 1 || n < 1) {
        p = 0;
        q = 0;
        return;
    }
    int64_t actualP = coordinateInfo.p;
    int64_t actualQ = coordinateInfo.q;
    int64_t dummyM = 0;
    int64_t dummyN = 0;
    UpdateMNPQ<CUBE_BASEM, CUBE_BASEN, false, true>(actualP, actualQ, coordinateInfo, dummyM, dummyN);
    p = coordinateInfo.p;
    q = coordinateInfo.q;
    m = coordinateInfo.m > 0 ? coordinateInfo.m : m;
    n = coordinateInfo.n > 0 ? coordinateInfo.n : n;
}

template <const int64_t CUBE_BASEM, const int64_t CUBE_BASEN>
__aicore__ inline void ExpandTNDBandRun(const __gm__ uint8_t* actualSeqQlenAddr,
                                        const __gm__ uint8_t* actualSeqKvlenAddr, int64_t b, int64_t bIdx,
                                        int64_t& runHead, int64_t& runEnd, int64_t& m, int64_t& n, int64_t& p,
                                        int64_t& q, CoordinateInfo& coordinateInfo)
{
    const int64_t rawP = coordinateInfo.p;
    const int64_t rawQ = coordinateInfo.q;
    const int64_t rawSparseMode = coordinateInfo.sparseMode;
    LoadTNDBandMN<CUBE_BASEM, CUBE_BASEN>(actualSeqQlenAddr, actualSeqKvlenAddr, bIdx, m, n, p, q, coordinateInfo);
    runHead = bIdx;
    while (runHead > 0) {
        int64_t prevM = 0;
        int64_t prevN = 0;
        int64_t prevP = 0;
        int64_t prevQ = 0;
        CoordinateInfo prevInfo;
        prevInfo.sparseMode = rawSparseMode;
        prevInfo.p = rawP;
        prevInfo.q = rawQ;
        LoadTNDBandMN<CUBE_BASEM, CUBE_BASEN>(actualSeqQlenAddr, actualSeqKvlenAddr, runHead - 1, prevM, prevN, prevP,
                                              prevQ, prevInfo);
        if (prevM != m || prevN != n || prevP != p || prevQ != q) {
            break;
        }
        runHead -= 1;
    }
    runEnd = bIdx;
    while (runEnd + 1 < b) {
        int64_t nextM = 0;
        int64_t nextN = 0;
        int64_t nextP = 0;
        int64_t nextQ = 0;
        CoordinateInfo nextInfo;
        nextInfo.sparseMode = rawSparseMode;
        nextInfo.p = rawP;
        nextInfo.q = rawQ;
        LoadTNDBandMN<CUBE_BASEM, CUBE_BASEN>(actualSeqQlenAddr, actualSeqKvlenAddr, runEnd + 1, nextM, nextN, nextP,
                                              nextQ, nextInfo);
        if (nextM != m || nextN != n || nextP != p || nextQ != q) {
            break;
        }
        runEnd += 1;
    }
}

} // namespace commondef

#endif // FLASH_ATTENTION_SCORE_GRAD_DETER_TND_RUNS_H_
