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
 * \file deter.h
 * \brief
 */

#ifndef FLASH_ATTENTION_SCORE_GRAD_DETER_H_
#define FLASH_ATTENTION_SCORE_GRAD_DETER_H_

#include "schedule/deter_dense.h"
namespace commondef {
__aicore__ inline void CalCausalG2kSingleBatchDeterIndex(int64_t k, int64_t j, int64_t a, int64_t L1, int64_t offset,
                                                         CoordinateInfo& coordinate)
{
    int64_t x, y = 0;
    if (j % NUM_TWO == 1) { // 奇核分支
        if (a <= L1 - j + 1) {
            y = j + offset;
            x = y + a - 1;
        } else {
            y = NUM_TWO * k + 1 - j + offset;
            x = y + NUM_TWO * L1 - NUM_TWO * k + 1 - a;
        }
    } else { // 偶核分支
        if (a >= L1 - NUM_TWO * k + 1 + j) {
            y = j + offset;
            x = y + NUM_TWO * L1 - NUM_TWO * k + 1 - a;
        } else {
            y = NUM_TWO * k + 1 - j + offset;
            x = y + a - 1;
        }
    }
    coordinate.batchId = 0;
    coordinate.s1Idx = x;
    coordinate.s2Idx = y;
    return;
}

__aicore__ inline void CalCausalNoRecSingleBatchDeterIndex(int64_t k, int64_t m, int64_t n, int64_t j, int64_t r,
                                                           CoordinateInfo& coordinate)
{
    coordinate.batchId = -1;

    // 核心编号超过 ⌊n/2⌋ + 1 时无任务可处理
    if (j > (n / NUM_TWO) + 1) {
        return;
    }

    int64_t x, y = 0;
    if (j % NUM_TWO == 1) { // 奇核
        if (r + j <= n + 1) {
            x = r + j - 1;
            y = j;
        } else {
            x = NUM_TWO * n + NUM_TWO - j - r;
            y = n + NUM_THREE - j - (n % NUM_TWO);
        }
    } else { // 偶核
        if (j <= r + 1 - (n % NUM_TWO)) {
            x = n + j - r - 1 + n % NUM_TWO;
            y = j;
        } else {
            x = n + NUM_TWO + r - j - (n % NUM_TWO);
            y = n + NUM_THREE - j - (n % NUM_TWO);
        }
    }

    // 检查 (x, y) 是否在下三角范围内
    if (y >= 1 && y <= m && y <= x && x <= m) {
        coordinate.batchId = 0;
        coordinate.s1Idx = x;
        coordinate.s2Idx = y;
    }
    return;
}

// 矩形
__aicore__ inline void CalCausalRecSingleBatchDeterIndex(int64_t k, int64_t m, int64_t n, int64_t j, int64_t r,
                                                         CoordinateInfo& coordinate)
{
    int64_t x, y = 0;
    // Choose method based on core count
    if (NUM_TWO * k < m + 1 && k < n) {
        CalCausalG2kSingleBatchDeterIndex(k, j, r, m, 0, coordinate);
        x = coordinate.s1Idx;
        y = coordinate.s2Idx;
    } else {
        CalCausalNoRecSingleBatchDeterIndex(k, m, m, j, r, coordinate);
        if (coordinate.batchId != -1) {
            x = coordinate.s1Idx;
            y = coordinate.s2Idx;
        } else {
            x = m + 1;
            y = m + 1;
        }
    }

    // Check if the computed position is within the valid submatrix
    if (y >= 1 && y <= n && y <= x && x <= m) {
        coordinate.batchId = 0;
        coordinate.s1Idx = x;
        coordinate.s2Idx = y;
    } else {
        coordinate.batchId = -1;
    }
    return;
}

// 计算单batch切分
__aicore__ inline void MapCausalPairedWaves(int64_t& k, int64_t m, int64_t& j, int64_t r, CoordinateInfo& coordinate,
                                            bool& exactRoundBoundary, int64_t t1, int64_t& rm, int64_t& L1, int64_t& a,
                                            int64_t& offset)
{
    // solve for group index i
    int64_t i;
    if (exactRoundBoundary) {
        // The batch-major path must not depend on rounding a floating-point square root.
        int64_t groupLow = 1;
        int64_t groupHigh = t1;
        while (groupLow < groupHigh) {
            int64_t groupMid = groupLow + (groupHigh - groupLow) / NUM_TWO;
            int64_t endRound = (NUM_TWO * m + 1) * groupMid - NUM_TWO * k * groupMid * groupMid;
            if (r <= endRound) {
                groupHigh = groupMid;
            } else {
                groupLow = groupMid + 1;
            }
        }
        i = groupLow;
    } else {
        int64_t disc = Square((NUM_TWO * m + 1)) - NUM_EIGHT * k * r;
        i = Ceil<int64_t>(((NUM_TWO * m + 1) - sqrt(disc)), (NUM_FOUR * k));
    }
    rm = (NUM_TWO * m + 1) * (i - 1) - NUM_TWO * k * (i - 1) * (i - 1);
    offset = NUM_TWO * k * (i - 1);
    L1 = m - NUM_TWO * k * (i - 1);
    a = r - rm;
    CalCausalG2kSingleBatchDeterIndex(k, j, a, L1, offset, coordinate);
}

__aicore__ inline void CalCausalSingleBatchDeterIndex(int64_t k, int64_t m, int64_t n, int64_t j, int64_t r,
                                                      CoordinateInfo& coordinate, bool exactRoundBoundary = false)
{
    // 0. special case
    if (k >= (n / NUM_TWO) + 1) {
        CalCausalRecSingleBatchDeterIndex(k, m, n, j, r, coordinate);
        return;
    }

    // 1. compute ell and t1, t2, t3
    int64_t ell = n % k;
    int64_t t1 = n / (NUM_TWO * k);
    int64_t t2 = 0;
    int64_t t3 = (n / k) % NUM_TWO;

    int64_t rm, L1, a, offset;
    // 2. 2k-block groups
    int64_t bound1 = (NUM_TWO * m + 1) * t1 - NUM_TWO * k * t1 * t1;
    if (r <= bound1) {
        MapCausalPairedWaves(k, m, j, r, coordinate, exactRoundBoundary, t1, rm, L1, a, offset);
        return;
    } else {
        rm = bound1;
        offset = NUM_TWO * k * t1;
    }

    // 4. remaining block
    int64_t rem = t3 * k + ell;
    coordinate.batchId = -1;
    if (rem > 0) {
        L1 = m - n + rem;
        a = r - rm;
        if (t3 == 0 && j <= rem) {
            coordinate.batchId = 0;
            coordinate.s2Idx = offset + j;
            coordinate.s1Idx = coordinate.s2Idx + a - 1;
            return;
        } else if (t3 == 1) {
            CalCausalRecSingleBatchDeterIndex(k, L1, L1, j, a, coordinate);
            if (coordinate.batchId == -1) {
                return;
            }

            int64_t shift = NUM_TWO * k * t1 + NUM_THREE * k * t2;
            coordinate.s1Idx += shift;
            coordinate.s2Idx += shift;
            return;
        } else {
            return;
        }
    }
    return;
}

class CausalIndexMapper {
public:
    __aicore__ inline CausalIndexMapper(int64_t k, int64_t m, int64_t n, int64_t b, int64_t j, int64_t r,
                                        CoordinateInfo& coordinate)
        : k(k),
          m(m),
          n(n),
          b(b),
          j(j),
          r(r),
          coordinate(coordinate)
    {}

    __aicore__ inline void Run()
    {
        // 1. b1, b2, rm1
        b1 = b / k;
        b2 = b % k;
        delta = m - n;
        sizeTri = n * (m + delta + 1) / NUM_TWO;
        int64_t rm1 = b1 * sizeTri;

        y = 0;
        // --- 第一段：完整矩形 ---
        if (r <= rm1) {
            MapCausalFullBatches();
            return;
        }

        // 2. 行块压平分给 floor(b2/2) 个 batch
        t = n / k;
        ell = n % k;
        a2 = r - rm1;
        half_ = b2 / NUM_TWO;
        int64_t rm2 = (NUM_TWO * m - t * k + 1) * t * half_;
        if (a2 >= 1 && a2 <= rm2) {
            MapCausalPairedBatches();
            return;
        }

        // 3. 剩余，分两种：b2 mod2 == 1 或 else
        a3 = r - rm1 - rm2;
        rm3 = 0;
        if (b2 % NUM_TWO == 1) {
            if (TryMapCausalOddBatch()) {
                return;
            }
        }

        // 4. 零碎余数 ℓ 部分
        a4 = a3 - rm3;
        if (TryMapCausalRemainder()) {
            return;
        }
        coordinate.batchId = -1;
        return;
    }

private:
    __aicore__ inline void MapCausalFullBatches()
    {
        int64_t a = r % sizeTri;
        a = a != 0 ? a : sizeTri;
        w = Ceil<int64_t>(r, sizeTri) + b1 * (j - 1);
        int64_t n1 = n / NUM_TWO * NUM_TWO;
        int64_t L = NUM_TWO * m - n1 + 1;
        int64_t rmLocal = (n1 * L) / NUM_TWO;
        if (a <= rmLocal) {
            y = Ceil<int64_t>(a, L);
            int64_t r1 = a % L != 0 ? a % L : L;
            x = r1 + y - 1;
            if (x > m) {
                x = NUM_TWO * m + 1 - x;
                y = n1 + 1 - y;
            }
        } else {
            int64_t a1 = a - rmLocal;
            y = n;
            x = a1 - 1 + y;
        }
        w = ((w - 1) % b1) * k + (w - 1) / b1 + 1;
        w = ((w - 1) / k) * k + ((y - 1 + (w - 1)) % k) + 1;
        coordinate.batchId = w;
        coordinate.s1Idx = x;
        coordinate.s2Idx = y;
        return;
    }

    __aicore__ inline void MapCausalPairedBatches()
    {
        // 调用 dense 子块
        CalDenseIndex(k, NUM_TWO * m - t * k + 1, t * k, half_, j, a2, coordinate);
        int64_t wSub = coordinate.batchId;
        int64_t xSub = coordinate.s1Idx;
        int64_t ySub = coordinate.s2Idx;
        // 新增范围检查
        int64_t max_x = NUM_TWO * m - t * k + 1;
        int64_t max_y = t * k;
        int64_t max_w = half_;
        if (xSub >= 1 && xSub <= max_x && ySub >= 1 && ySub <= max_y && wSub >= 1 && wSub <= max_w) {
            // 计算映射
            if (xSub - ySub <= m - t * k) {
                w = NUM_TWO * wSub - 1 + b1 * k;
                x = m + 1 - xSub;
                y = t * k + 1 - ySub;
            } else {
                w = NUM_TWO * wSub + b1 * k;
                x = xSub - m + t * k - 1;
                y = ySub;
            }
            coordinate.batchId = w;
            coordinate.s1Idx = x;
            coordinate.s2Idx = y;
        } else {
            coordinate.batchId = -1;
        }
        return;
    }

    __aicore__ inline bool TryMapCausalOddBatch()
    {
        int64_t t1 = n / (NUM_TWO * k);
        int64_t t3 = t % NUM_TWO;
        // 奇数 b2
        if (t3 == 1) {
            int64_t m1 = m - t1 * NUM_TWO * k;
            rm3 = (m + m1 + 1) * t1;
            rm3 += ell == 0 ? m1 : Max(m1, NUM_TWO * m1 - NUM_TWO * k + 1);
            if (a3 >= 1 && a3 <= rm3) {
                CalCausalSingleBatchDeterIndex(k, m, n, j, a3, coordinate);
                if (coordinate.batchId != -1) {
                    coordinate.batchId = b;
                    return true;
                } else {
                    return true;
                }
            }
            b -= 1;
            b2 -= 1;
        } else {
            // 偶数 b2
            rm3 = (NUM_TWO * m - t * k + 1) * t / NUM_TWO;
            if (a3 >= 1 && a3 <= rm3) {
                CalCausalSingleBatchDeterIndex(k, m, t * k, j, a3, coordinate);
                if (coordinate.batchId != -1) {
                    coordinate.batchId = b;
                    return true;
                } else {
                    return true;
                }
            }
        }

        return false;
    }

    __aicore__ inline bool TryMapCausalEdgeCores(int64_t p, int64_t& ell1, int64_t block, int64_t res0)
    {
        int64_t offs = a4 - block * (ell1 + NUM_TWO * delta);
        // 前 res0 cores
        if (j >= 1 && j <= res0) {
            int64_t limit = (res0 - j) / b2 + Ceil<int64_t>(ell1, NUM_TWO) + delta;
            if (offs <= limit) {
                w = (k * ((a4 - 1) / (ell1 + NUM_TWO * delta)) + j) % b2;
                w = w != 0 ? w : b2;
                y = p - (res0 - j) / b2;
                x = y + offs - 1;
                if (y >= 1 && y <= ell && y <= x && x <= (ell + delta)) {
                    coordinate.batchId = b1 * k + w;
                    coordinate.s1Idx = x + t * k;
                    coordinate.s2Idx = y + t * k;
                    return true;
                }
            }
        }

        // 后 res0 cores
        if (k - res0 + 1 <= j && j <= k) {
            int64_t idx = j - (k - res0 + 1);
            int64_t limit = (ell1 - 1) / NUM_TWO - idx / b2 + delta;
            if (offs <= limit) {
                w = (k * ((a4 - 1) / (ell1 + NUM_TWO * delta)) + k + 1 - j) % b2;
                w = w != 0 ? w : b2;
                y = p + 1 + idx / b2;
                x = y + offs - 1;
                if (y >= 1 && y <= ell && y <= x && x <= (ell + delta)) {
                    coordinate.batchId = b1 * k + w;
                    coordinate.s1Idx = x + t * k;
                    coordinate.s2Idx = y + t * k;
                    return true;
                }
            }
        }

        return false;
    }

    __aicore__ inline bool TryMapCausalReflectedTail(int64_t p, int64_t ell1)
    {
        // 情况 B
        w = (k * ((a4 - 1) / (ell1 + NUM_TWO * delta)) + j) % b2;
        w = w != 0 ? w : b2;
        int64_t g = Ceil<int64_t>((k * ((a4 - 1) / (ell1 + NUM_TWO * delta)) + j), b2);
        if (g >= 1 && g <= p) {
            int64_t a5 = a4 % (ell1 + NUM_TWO * delta);
            a5 = a5 != 0 ? a5 : (ell1 + NUM_TWO * delta);
            int64_t x0, y0 = 0;
            if (g % NUM_TWO == 1) {
                if (a5 <= ell - g + 1 + delta) {
                    x0 = g + a5 - 1;
                    y0 = g;
                } else {
                    x0 = NUM_TWO * ell + NUM_TWO * delta + NUM_TWO - g - a5;
                    y0 = ell + 1 + (ell % NUM_TWO) - g;
                }
            } else {
                if (a5 >= (g + 1 + delta - (ell % NUM_TWO))) {
                    x0 = g + ell + NUM_TWO * delta + 1 - (ell % NUM_TWO) - a5;
                    y0 = g;
                } else {
                    x0 = a5 + ell - g + (ell % NUM_TWO);
                    y0 = ell + 1 + (ell % NUM_TWO) - g;
                }
            }

            if (y0 >= 1 && y0 <= ell && y0 <= x0 && x0 <= ell + delta) {
                coordinate.batchId = b1 * k + w;
                coordinate.s1Idx = x0 + t * k;
                coordinate.s2Idx = y0 + t * k;
                return true;
            }
        }

        return false;
    }

    __aicore__ inline bool TryMapCausalRemainder()
    {
        int64_t p = Ceil<int64_t>(ell, NUM_TWO);
        int64_t ell1 = ell + 1 - (ell % NUM_TWO);
        int64_t block = (b2 * p) / k;
        int64_t res0 = (b2 * p) % k;
        // 情况 A
        if (a4 > block * (ell1 + NUM_TWO * delta) && res0 <= k / NUM_TWO) {
            if (TryMapCausalEdgeCores(p, ell1, block, res0)) {
                return true;
            }
            coordinate.batchId = -1;
            return true;
        } else {
            if (TryMapCausalReflectedTail(p, ell1)) {
                return true;
            }
        }

        return false;
    }

    int64_t k;
    int64_t m;
    int64_t n;
    int64_t b;
    int64_t j;
    int64_t r;
    CoordinateInfo& coordinate;
    int64_t b1;
    int64_t b2;
    int64_t delta;
    int64_t sizeTri;
    int64_t w;
    int64_t x;
    int64_t y;
    int64_t t;
    int64_t ell;
    int64_t a2;
    int64_t half_;
    int64_t a3;
    int64_t rm3;
    int64_t a4;
};

__aicore__ inline void CalCausalIndex(int64_t k, int64_t m, int64_t n, int64_t b, int64_t j, int64_t r,
                                      CoordinateInfo& coordinate)
{
    CausalIndexMapper mapper(k, m, n, b, j, r, coordinate);
    mapper.Run();
}

class GQACausalIndexMapper {
public:
    __aicore__ inline GQACausalIndexMapper(int64_t k, int64_t m, int64_t n, int64_t b, int64_t j, int64_t r, int64_t g,
                                           CoordinateInfo& coordinate, bool exactRoundBoundary)
        : k(k),
          m(m),
          n(n),
          b(b),
          j(j),
          r(r),
          g(g),
          coordinate(coordinate),
          exactRoundBoundary(exactRoundBoundary)
    {}

    __aicore__ inline void Run()
    {
        // 1. b1, b2, rm1
        b1 = b / k;
        b2 = b % k;
        delta = m - n;
        sizeTri = n * (m + delta + 1) / NUM_TWO;
        sizeTriGroup = sizeTri * g;
        int64_t rm1 = b1 * sizeTriGroup;

        y = 0;
        // --- 第一段：完整矩形 ---
        if (r <= rm1) {
            MapGqaCausalFullBatches();
            return;
        }

        // 2. 行块压平分给 floor(b2/2) 个 batch
        t = n / k;
        ell = n % k;
        a2 = r - rm1;
        half_ = b2 / NUM_TWO;
        int64_t rm2 = (NUM_TWO * m - t * k + 1) * t * half_ * g;
        if (a2 >= 1 && a2 <= rm2) {
            MapGqaCausalPairedBatches();
            return;
        }

        // 3. 剩余，分两种：b2 mod2 == 1 或 else
        a3 = r - rm1 - rm2;
        rm3 = 0;
        if (b2 % NUM_TWO == 1) {
            if (TryMapGqaCausalOddBatch()) {
                return;
            }
        }

        // 4. 零碎余数 ℓ 部分
        a4 = a3 - rm3 * g;
        if (TryMapGqaCausalRemainder()) {
            return;
        }
        coordinate.batchId = -1;
        return;
    }

private:
    __aicore__ inline void MapGqaCausalFullBatches()
    {
        int64_t a = r % sizeTriGroup;
        a = a != 0 ? a : sizeTriGroup;
        int64_t N1_id = Ceil<int64_t>(a, sizeTri);
        a = r % sizeTri;
        a = a != 0 ? a : sizeTri;
        int64_t b_id = k * (Ceil<int64_t>(r, sizeTriGroup) - 1) + j;

        int64_t n1 = n / NUM_TWO * NUM_TWO;
        int64_t L = NUM_TWO * m - n1 + 1;
        int64_t rmLocal = (n1 * L) / NUM_TWO;
        if (a <= rmLocal) {
            y = Ceil<int64_t>(a, L);
            int64_t r1 = a % L != 0 ? a % L : L;
            x = r1 + y - 1;
            if (x > m) {
                x = NUM_TWO * m + 1 - x;
                y = n1 + 1 - y;
            }
        } else {
            int64_t a1 = a - rmLocal;
            y = n;
            x = a1 - 1 + y;
        }

        b_id = ((b_id - 1) / k) * k + ((y - 1 + (b_id - 1)) % k) + 1;
        w = (b_id - 1) * g + N1_id;

        // w = ((w - 1) % b1) * k + (w - 1) / b1 + 1;
        // w = ((w - 1) / k) * k + ((y - 1 + (w - 1)) % k) + 1;
        coordinate.batchId = w;
        coordinate.s1Idx = x;
        coordinate.s2Idx = y;
        return;
    }

    __aicore__ inline void MapGqaCausalPairedBatches()
    {
        // 调用 dense 子块
        CalGQADenseIndex(k, NUM_TWO * m - t * k + 1, t * k, half_, j, a2, g, coordinate);
        int64_t wSub = coordinate.batchId;
        int64_t xSub = coordinate.s1Idx;
        int64_t ySub = coordinate.s2Idx;
        // 新增范围检查
        int64_t max_x = NUM_TWO * m - t * k + 1;
        int64_t max_y = t * k;
        int64_t max_w = half_ * g;
        if (xSub >= 1 && xSub <= max_x && ySub >= 1 && ySub <= max_y && wSub >= 1 && wSub <= max_w) {
            // 计算映射
            int64_t b_id = Ceil<int64_t>(wSub, g);
            int64_t N1_id = wSub % g;
            N1_id = N1_id != 0 ? N1_id : g;
            if (xSub - ySub <= m - t * k) {
                b_id = NUM_TWO * b_id - 1;
                x = m + 1 - xSub;
                y = t * k + 1 - ySub;
            } else {
                b_id = NUM_TWO * b_id;
                x = xSub - m + t * k - 1;
                y = ySub;
            }
            w = b1 * k * g + (b_id - 1) * g + N1_id;
            coordinate.batchId = w;
            coordinate.s1Idx = x;
            coordinate.s2Idx = y;
        } else {
            coordinate.batchId = -1;
        }
        return;
    }

    __aicore__ inline bool TryMapGqaCausalOddBatch()
    {
        int64_t t1 = n / (NUM_TWO * k);
        int64_t t3 = t % NUM_TWO;
        // 奇数 b2
        if (t3 == 1) {
            int64_t m1 = m - t1 * NUM_TWO * k;
            rm3 = (m + m1 + 1) * t1;
            rm3 += ell == 0 ? m1 : Max(m1, NUM_TWO * m1 - NUM_TWO * k + 1);
            if (a3 >= 1 && a3 <= rm3 * g) {
                int64_t N1_id = Ceil<int64_t>(a3, rm3);
                a3 = a3 % rm3;
                a3 = a3 != 0 ? a3 : rm3;
                CalCausalSingleBatchDeterIndex(k, m, n, j, a3, coordinate, exactRoundBoundary);
                if (coordinate.batchId != -1) {
                    coordinate.batchId = (b - 1) * g + N1_id;
                    return true;
                } else {
                    return true;
                }
            }
            b -= 1;
            b2 -= 1;
        } else {
            // 偶数 b2
            rm3 = (NUM_TWO * m - t * k + 1) * t / NUM_TWO;
            if (a3 >= 1 && a3 <= rm3 * g) {
                int64_t N1_id = Ceil<int64_t>(a3, rm3);
                a3 = a3 % rm3;
                a3 = a3 != 0 ? a3 : rm3;
                CalCausalSingleBatchDeterIndex(k, m, t * k, j, a3, coordinate, exactRoundBoundary);
                if (coordinate.batchId != -1) {
                    coordinate.batchId = (b - 1) * g + N1_id;
                    return true;
                } else {
                    return true;
                }
            }
        }

        return false;
    }

    __aicore__ inline bool TryMapGqaCausalEdgeCores(int64_t N1_id, int64_t p, int64_t& ell1, int64_t block,
                                                    int64_t res0)
    {
        int64_t offs = a4 - block * (ell1 + NUM_TWO * delta);
        // 前 res0 cores
        if (j >= 1 && j <= res0) {
            int64_t limit = (res0 - j) / b2 + Ceil<int64_t>(ell1, NUM_TWO) + delta;
            if (offs <= limit) {
                w = (k * ((a4 - 1) / (ell1 + NUM_TWO * delta)) + j) % b2;
                w = w != 0 ? w : b2;
                y = p - (res0 - j) / b2;
                x = y + offs - 1;
                if (y >= 1 && y <= ell && y <= x && x <= (ell + delta)) {
                    w = (w - 1) * g + N1_id + b1 * k * g;
                    coordinate.batchId = w;
                    coordinate.s1Idx = x + t * k;
                    coordinate.s2Idx = y + t * k;
                    return true;
                }
            }
        }

        // 后 res0 cores
        if (k - res0 + 1 <= j && j <= k) {
            int64_t idx = j - (k - res0 + 1);
            int64_t limit = (ell1 - 1) / NUM_TWO - idx / b2 + delta;
            if (offs <= limit) {
                w = (k * ((a4 - 1) / (ell1 + NUM_TWO * delta)) + k + 1 - j) % b2;
                w = w != 0 ? w : b2;
                y = p + 1 + idx / b2;
                x = y + offs - 1;
                if (y >= 1 && y <= ell && y <= x && x <= (ell + delta)) {
                    w = (w - 1) * g + N1_id + b1 * k * g;
                    coordinate.batchId = w;
                    coordinate.s1Idx = x + t * k;
                    coordinate.s2Idx = y + t * k;
                    return true;
                }
            }
        }

        return false;
    }

    __aicore__ inline bool TryMapGqaCausalReflectedTail(int64_t N1_id, int64_t p, int64_t ell1)
    {
        // 情况 B
        w = (k * ((a4 - 1) / (ell1 + NUM_TWO * delta)) + j) % b2;
        w = w != 0 ? w : b2;
        int64_t gTail = Ceil<int64_t>((k * ((a4 - 1) / (ell1 + NUM_TWO * delta)) + j), b2);
        if (gTail >= 1 && gTail <= p) {
            int64_t a5 = a4 % (ell1 + NUM_TWO * delta);
            a5 = a5 != 0 ? a5 : (ell1 + NUM_TWO * delta);
            int64_t x0, y0 = 0;
            if (gTail % NUM_TWO == 1) {
                if (a5 <= ell - gTail + 1 + delta) {
                    x0 = gTail + a5 - 1;
                    y0 = gTail;
                } else {
                    x0 = NUM_TWO * ell + NUM_TWO * delta + NUM_TWO - gTail - a5;
                    y0 = ell + 1 + (ell % NUM_TWO) - gTail;
                }
            } else {
                if (a5 >= (gTail + 1 + delta - (ell % NUM_TWO))) {
                    x0 = gTail + ell + NUM_TWO * delta + 1 - (ell % NUM_TWO) - a5;
                    y0 = gTail;
                } else {
                    x0 = a5 + ell - gTail + (ell % NUM_TWO);
                    y0 = ell + 1 + (ell % NUM_TWO) - gTail;
                }
            }

            if (y0 >= 1 && y0 <= ell && y0 <= x0 && x0 <= ell + delta) {
                w = (w - 1) * g + N1_id + b1 * k * g;
                coordinate.batchId = w;
                coordinate.s1Idx = x0 + t * k;
                coordinate.s2Idx = y0 + t * k;
                return true;
            }
        }

        return false;
    }

    __aicore__ inline bool TryMapGqaCausalRemainder()
    {
        int64_t N1_id = a4 % g;
        N1_id = N1_id != 0 ? N1_id : g;
        a4 = Ceil<int64_t>(a4, g);
        int64_t p = Ceil<int64_t>(ell, NUM_TWO);
        int64_t ell1 = ell + 1 - (ell % NUM_TWO);
        int64_t block = (b2 * p) / k;
        int64_t res0 = (b2 * p) % k;
        // 情况 A
        if (a4 > block * (ell1 + NUM_TWO * delta) && res0 <= k / NUM_TWO) {
            if (TryMapGqaCausalEdgeCores(N1_id, p, ell1, block, res0)) {
                return true;
            }
            coordinate.batchId = -1;
            return true;
        } else {
            if (TryMapGqaCausalReflectedTail(N1_id, p, ell1)) {
                return true;
            }
        }

        return false;
    }

    int64_t k;
    int64_t m;
    int64_t n;
    int64_t b;
    int64_t j;
    int64_t r;
    int64_t g;
    CoordinateInfo& coordinate;
    bool exactRoundBoundary;
    int64_t b1;
    int64_t b2;
    int64_t delta;
    int64_t sizeTri;
    int64_t sizeTriGroup;
    int64_t w;
    int64_t x;
    int64_t y;
    int64_t t;
    int64_t ell;
    int64_t a2;
    int64_t half_;
    int64_t a3;
    int64_t rm3;
    int64_t a4;
};

__aicore__ inline void CalGQACausalIndex(int64_t k, int64_t m, int64_t n, int64_t b, int64_t j, int64_t r, int64_t g,
                                         CoordinateInfo& coordinate, bool exactRoundBoundary = false)
{
    GQACausalIndexMapper mapper(k, m, n, b, j, r, g, coordinate, exactRoundBoundary);
    mapper.Run();
}

// Restrict the existing column schedule to a contiguous group of flattened (B, N2).
// Global pipeline rounds and task IDs are unchanged; only these coordinates are local.
// j, r and output coordinates are 1-based. totalRounds includes the exact tail group.
__aicore__ inline void MapCausalGroupCoordinate(int64_t& k, int64_t& m, int64_t& n, int64_t& j, int64_t& g,
                                                int64_t groups, CoordinateInfo& coordinate, int64_t& groupIdx,
                                                int64_t& localGroups, int64_t& localRound)
{
    CalGQACausalIndex(k, m, n, localGroups, j, localRound, g, coordinate, true);
    // Never offset an invalid slot into a valid flattened head. Partial physical
    // tiles still use the existing CalCausalDeterIndex and IsValidForDeter checks.
    if (coordinate.batchId < 1 || coordinate.batchId > localGroups * g || coordinate.s2Idx < 1 ||
        coordinate.s2Idx > n || coordinate.s1Idx < coordinate.s2Idx || coordinate.s1Idx > m) {
        coordinate.batchId = -1;
        return;
    }
    coordinate.batchId += groupIdx * groups * g;
}

__aicore__ inline void CalGQACausalGroupedIndex(int64_t k, int64_t m, int64_t n, int64_t b, int64_t j, int64_t r,
                                                int64_t g, int64_t groups, int64_t roundsPerGroup, int64_t totalRounds,
                                                CoordinateInfo& coordinate)
{
    coordinate.batchId = -1;
    if (k <= 0 || n <= 0 || m < n || b <= 0 || g <= 0 || j < 1 || j > k || groups <= 0 || groups > b || r <= 0 ||
        r > totalRounds || roundsPerGroup <= 0) {
        return;
    }
    const int64_t fullGroupCount = b / groups;
    const int64_t fullRoundEnd = fullGroupCount * roundsPerGroup;
    int64_t groupIdx;
    int64_t localGroups;
    int64_t localRound;
    if (r <= fullRoundEnd) {
        groupIdx = (r - 1) / roundsPerGroup;
        localGroups = groups;
        localRound = (r - 1) % roundsPerGroup + 1;
    } else {
        groupIdx = fullGroupCount;
        localGroups = b % groups;
        localRound = r - fullRoundEnd;
        if (localGroups == 0) {
            return;
        }
    }
    MapCausalGroupCoordinate(k, m, n, j, g, groups, coordinate, groupIdx, localGroups, localRound);
}

struct BandInfo {
    int64_t k = 0;
    int64_t m = 0;
    int64_t n = 0;
    int64_t p = 0;
    int64_t q = 0;
    int64_t b = 0;
    int64_t b1 = 0;
    int64_t b2 = 0;
    int64_t L1 = 0;
    int64_t L2 = 0;
    int64_t L3 = 0;
    int64_t nSeg = 0;
    int64_t R1 = 0;
    int64_t R2 = 0;
    int64_t R3 = 0;
    int64_t Rm = 0;
    int64_t rm = 0;
    int64_t rm2 = 0;
    int64_t hybridPairCount = 0;
};

__aicore__ inline void GenBandHybridInfo(int64_t k, int64_t m, int64_t n, int64_t p, int64_t q, int64_t b,
                                         BandInfo& bandInfo)
{
    p = Min(p, m);
    q = Min(q, n);
    m = Min(m, n + p - 1);
    n = Min(n, m + q - 1);

    bandInfo.k = k;
    bandInfo.m = m;
    bandInfo.n = n;
    bandInfo.p = p;
    bandInfo.q = q;
    bandInfo.b = b;
    if (p + q <= m) {
        bandInfo.L1 = q - 1;
        bandInfo.L2 = Min(n - q + 1, m + NUM_TWO - p - q);
        bandInfo.L3 = Max(0, Min(p + n - m - 1, p + q - NUM_TWO));
    } else {
        bandInfo.L1 = m - p;
        bandInfo.L2 = p + q - m;
        bandInfo.L3 = Min(n - q, m - 1);
    }
    bandInfo.nSeg = bandInfo.L1 + bandInfo.L2 + bandInfo.L3;
    bandInfo.hybridPairCount = Max(0, Min(bandInfo.L1, bandInfo.L3 - p + 1));
}

// Both orientations retain the causal mapper's fixed owner for each KV column and unique
// Q row per round. For upper BAND, rotate both axes; a transpose would exchange these invariants.
__aicore__ inline void CalBandCausalIndex(const BandInfo& bandInfo, int64_t j, int64_t r, bool upper,
                                          CoordinateInfo& coordinate)
{
    const int64_t k = bandInfo.k;
    const int64_t b = bandInfo.b;
    const int64_t causalShift = upper ? bandInfo.p - 1 : bandInfo.q - 1;
    const int64_t causalSize = (upper ? bandInfo.n : bandInfo.m) + causalShift;
    const int64_t causalPairCount = b / NUM_TWO;
    const int64_t pairedBatch = causalPairCount * NUM_TWO;
    const int64_t causalK = Min(k, causalSize * causalPairCount);
    const int64_t pairRound =
        causalPairCount > 0 ? Ceil<int64_t>((causalSize + 1) * causalPairCount, causalK) * causalSize : 0;
    if ((b & 1) != 0 && r > pairRound) {
        // Keep the tail group boundary exact for both orientations, including the first round.
        CalCausalSingleBatchDeterIndex(k, causalSize, causalSize, j, r - pairRound, coordinate, true);
        if (coordinate.batchId != -1) {
            coordinate.batchId = b;
        }
    } else {
        CalCausalSwizzleIndex(k, causalSize, causalSize, pairedBatch, j, r, coordinate);
    }
    if (coordinate.batchId == -1) {
        return;
    }
    if (upper) {
        coordinate.s1Idx = causalSize + 1 - coordinate.s1Idx;
        coordinate.s2Idx = bandInfo.n + 1 - coordinate.s2Idx;
    } else {
        coordinate.s1Idx -= causalShift;
    }
    if (coordinate.s1Idx < 1 || coordinate.s1Idx > bandInfo.m || coordinate.s2Idx < 1 ||
        coordinate.s2Idx > bandInfo.n) {
        coordinate.batchId = -1;
    }
}

__aicore__ inline bool SetBandHybridCoordinate(const BandInfo& bandInfo, int64_t w, int64_t y, int64_t localRound,
                                               CoordinateInfo& coordinate)
{
    int64_t x = y + localRound - bandInfo.q;
    int64_t xMin = Max(1, y - bandInfo.q + 1);
    int64_t xMax = Min(bandInfo.m, y + bandInfo.p - 1);
    if (x < xMin || x > xMax) {
        return false;
    }
    coordinate.batchId = w;
    coordinate.s1Idx = x;
    coordinate.s2Idx = y;
    return true;
}

__aicore__ inline void CalBandHybridIndex(const BandInfo& bandInfo, int64_t j, int64_t r, CoordinateInfo& coordinate)
{
    coordinate.batchId = -1;
    int64_t slot = bandInfo.p + bandInfo.q - 1;
    int64_t colsPerBatch = bandInfo.nSeg - bandInfo.hybridPairCount;
    if (j < 1 || j > bandInfo.k || r < 1 || slot <= 0 || colsPerBatch <= 0) {
        return;
    }

    int64_t layer = (r - 1) / slot;
    int64_t localRound = (r - 1) % slot + 1;
    int64_t globalColumn = layer * bandInfo.k + j;
    if (globalColumn > bandInfo.b * colsPerBatch) {
        return;
    }
    int64_t w = (globalColumn - 1) / colsPerBatch + 1;
    int64_t localColumn = (globalColumn - 1) % colsPerBatch + 1;

    if (localColumn <= bandInfo.hybridPairCount) {
        int64_t y = localColumn;
        if (SetBandHybridCoordinate(bandInfo, w, y, localRound, coordinate)) {
            return;
        }
        int64_t seg3Index = bandInfo.p + localColumn - 1;
        y = bandInfo.L1 + bandInfo.L2 + seg3Index;
        SetBandHybridCoordinate(bandInfo, w, y, localRound, coordinate);
        return;
    }

    if (localColumn <= bandInfo.hybridPairCount + bandInfo.L2) {
        int64_t y = bandInfo.L1 + localColumn - bandInfo.hybridPairCount;
        SetBandHybridCoordinate(bandInfo, w, y, localRound, coordinate);
        return;
    }

    int64_t singleIndex = localColumn - bandInfo.hybridPairCount - bandInfo.L2;
    int64_t unpairedSeg1Count = bandInfo.L1 - bandInfo.hybridPairCount;
    if (singleIndex <= unpairedSeg1Count) {
        int64_t y = bandInfo.hybridPairCount + singleIndex;
        SetBandHybridCoordinate(bandInfo, w, y, localRound, coordinate);
        return;
    }

    int64_t unpairedSeg3Index = singleIndex - unpairedSeg1Count;
    int64_t unpairedSeg3Prefix = Min(bandInfo.p - 1, bandInfo.L3);
    int64_t seg3Index =
        unpairedSeg3Index <= unpairedSeg3Prefix ? unpairedSeg3Index : unpairedSeg3Index + bandInfo.hybridPairCount;
    int64_t y = bandInfo.L1 + bandInfo.L2 + seg3Index;
    SetBandHybridCoordinate(bandInfo, w, y, localRound, coordinate);
}

__aicore__ inline void GenBandInfo(int64_t k, int64_t m, int64_t n, int64_t p, int64_t q, int64_t b, BandInfo& bandInfo)
{
    bandInfo.k = k;
    bandInfo.m = m;
    bandInfo.n = n;
    bandInfo.p = p;
    bandInfo.q = q;
    bandInfo.b = b;

    // 1. initial b1, b2
    bandInfo.b1 = b / k;
    bandInfo.b2 = b % k;
    // p+q>m的分支
    if (p + q > m) {
        // 2. lengths
        bandInfo.L1 = m - p;
        bandInfo.L2 = p + q - m;
        bandInfo.L3 = Min(m - 1, n - q);
        // 3. redefine nSeg
        bandInfo.nSeg = bandInfo.L1 + bandInfo.L2 + bandInfo.L3;
        // 4. segment sizes
        bandInfo.R1 = (p + m - 1) * bandInfo.L1 / NUM_TWO;
        bandInfo.R2 = m * bandInfo.L2;
        bandInfo.R3 = (NUM_TWO * m - 1 - bandInfo.L3) * bandInfo.L3 / NUM_TWO;
        bandInfo.Rm = bandInfo.R1 + bandInfo.R2 + bandInfo.R3;
        // 5. rm = b1 * Rm
        bandInfo.rm = bandInfo.b1 * bandInfo.Rm;
        bandInfo.rm2 = m * Ceil<int64_t>(n * b, Min(k, b * m));
    } else {
        // p+q<=m的分支
        // 2. lengths
        bandInfo.L1 = q - 1;
        bandInfo.L2 = Min(n - q + 1, m + NUM_TWO - p - q);
        bandInfo.L3 = Max(0, Min(p + n - m - 1, p + q - NUM_TWO));
        // 3. redefine nSeg
        bandInfo.nSeg = bandInfo.L1 + bandInfo.L2 + bandInfo.L3;
        // 4. segment sizes
        bandInfo.R1 = (NUM_TWO * p - NUM_TWO + q) * bandInfo.L1 / NUM_TWO;
        bandInfo.R2 = (p + q - 1) * bandInfo.L2;
        bandInfo.R3 = (p + q - NUM_TWO) * bandInfo.L3 - (bandInfo.L3 * (bandInfo.L3 - 1)) / NUM_TWO;
        bandInfo.Rm = bandInfo.R1 + bandInfo.R2 + bandInfo.R3;
        // 5. rm = b1 * Rm
        bandInfo.rm = bandInfo.b1 * bandInfo.Rm;
        bandInfo.rm2 = Ceil<int64_t>(n * b, k) * (p + q - 1);
    }
}

__aicore__ inline void CalGQADenseIndexNoTune(int64_t k, int64_t m, int64_t n, int64_t b, int64_t core_id,
                                              int64_t round_id, int64_t g, CoordinateInfo& coordinate)
{
    coordinate.batchId = -1;
    k = Min(Min(k, b * g * m), b * n);
    int64_t R = Max(Max(Ceil<int64_t>(b * n * g, k), Ceil<int64_t>(n, m)), g);
    if (core_id < 1 || core_id > k || round_id < 1 || round_id > R * m) {
        return;
    }

    int64_t ID = (core_id - 1) * R + Ceil<int64_t>(round_id, m);
    int64_t local_id = round_id % m;
    local_id = local_id != 0 ? local_id : m;
    if (ID > g * n * b) {
        return;
    }

    int64_t N = b * g;
    int64_t b_id = ID % N;
    b_id = b_id != 0 ? b_id : N;
    b_id = Ceil<int64_t>(b_id, g);
    coordinate.s1Idx = local_id;
    coordinate.s2Idx = Ceil<int64_t>(ID, N);
    int64_t w = ID % g;
    w = w != 0 ? w : g;
    coordinate.batchId = w + (b_id - 1) * g;
}

class BandIndexMapper {
public:
    __aicore__ inline BandIndexMapper(const BandInfo& bandInfo, int64_t j, int64_t r, CoordinateInfo& coordinate)
        : bandInfo(bandInfo),
          j(j),
          r(r),
          coordinate(coordinate)
    {}

    __aicore__ inline void Run()
    {
        y = 0;
        coordinate.batchId = -1;

        k = bandInfo.k;
        m = bandInfo.m;
        n = bandInfo.n;
        p = bandInfo.p;
        q = bandInfo.q;
        b = bandInfo.b;
        b1 = bandInfo.b1;
        b2 = bandInfo.b2;
        L1 = bandInfo.L1;
        L2 = bandInfo.L2;
        L3 = bandInfo.L3;
        nSeg = bandInfo.nSeg;
        R1 = bandInfo.R1;
        R2 = bandInfo.R2;
        int64_t R3 = bandInfo.R3;
        Rm = bandInfo.Rm;
        rm = bandInfo.rm;

        // p+q>m的分支
        if (p + q > m) {
            if (r <= rm) {
                MapWideBandFullBatches();
                return;
            }

            // --- second phase: overflow rows ---
            MapWideBandPartialBatches();
            return;
        }

        // p+q<=m的分支
        if (L3 == 0) {
            m = p + q + L2 - NUM_TWO;
        }
        if (r <= rm) {
            MapNarrowBandFullBatches();
            return;
        }

        if (b2 == 0) {
            coordinate.batchId = -1;
            return;
        }

        // --- second phase: overflow rows ---
        MapNarrowBandPartialBatches();
        return;
    }

private:
    __aicore__ inline void DecodeWideBandFullBatch()
    {
        if (a <= R1) {
            int64_t L11 = L1 / NUM_TWO * NUM_TWO;
            int64_t L = NUM_TWO * p + L11 - 1;
            int64_t local_round = L11 * L / NUM_TWO;
            if (a <= local_round) {
                y = Ceil<int64_t>(a, L);
                int64_t r1 = a % L;
                r1 = r1 != 0 ? r1 : L;
                x = p + y - r1;
                if (x < 1) {
                    y = L11 + 1 - y;
                    x = 1 - x;
                }
            } else {
                x = a - local_round;
                y = L1;
            }
        } else if (a <= R1 + R2) {
            int64_t a2 = a - R1;
            y = Ceil<int64_t>(a2, m);
            x = a2 % m;
            if (x == 0) {
                x = m;
            }
            y = y + L1;
        } else {
            int64_t a3 = a - R1 - R2;

            int64_t L31 = L3 / NUM_TWO * NUM_TWO;
            int64_t L = NUM_TWO * m - L31 - 1;
            int64_t local_round = L31 * L / NUM_TWO;
            if (a3 <= local_round) {
                y = Ceil<int64_t>(a3, L);
                int64_t r1 = a3 % L;
                r1 = r1 != 0 ? r1 : L;
                x = y + r1;
                if (x > m) {
                    y = L31 + 1 - y;
                    x = NUM_TWO * m + 1 - x;
                }
            } else {
                x = m - a3 + local_round + 1;
                y = L3;
            }
            y = y + L1 + L2;
        }
    }

    __aicore__ inline void MapWideBandFullBatches()
    {
        a = r % Rm;
        w = Ceil<int64_t>(r, Rm) + b1 * (j - 1);
        if (a == 0) {
            a = Rm;
        }

        // subsegment selection
        DecodeWideBandFullBatch();
        w = ((w - 1) % b1) * k + (w - 1) / b1 + 1;
        w = ((w - 1) / k) * k + ((y - 1 + (w - 1)) % k) + 1;
        coordinate.batchId = w;
        coordinate.s1Idx = x;
        coordinate.s2Idx = y;
    }

    __aicore__ inline void MapWideBandPartialBatches()
    {
        a = r - rm;

        CalDenseIndex(k, m, n, b2, j, a, coordinate);
        w = coordinate.batchId;
        if (w != -1) {
            x = coordinate.s1Idx;
            y = coordinate.s2Idx;
            if (y <= m - p && x >= p + y) {
                return;
            }
            if (y > L1 + L2 && x <= y - L1 - L2) {
                return;
            }
            if (w > 0 && w < b2 + 1 && x > 0 && x < m + 1 && y > 0 && y < n + 1) {
                coordinate.batchId = b1 * k + w;
                coordinate.s1Idx = x;
                coordinate.s2Idx = y;
                return;
            }
        }
    }

    __aicore__ inline void DecodeNarrowBandFullBatch()
    {
        if (a <= R1) {
            int64_t L11 = L1 / NUM_TWO * NUM_TWO;
            int64_t L = NUM_TWO * p + L11 - 1;
            int64_t local_round = L11 * L / NUM_TWO;
            if (a <= local_round) {
                y = Ceil<int64_t>(a, L);
                int64_t r1 = a % L;
                r1 = r1 != 0 ? r1 : L;
                x = p + y - r1;
                if (x < 1) {
                    y = L11 + 1 - y;
                    x = 1 - x;
                }
            } else {
                x = a - local_round;
                y = L1;
            }
        } else if (a <= R1 + R2) {
            int64_t a2 = a - R1;
            y = Ceil<int64_t>(a2, (p + q - 1));
            x = a2 % (p + q - 1) + (y - 1);
            if (x == y - 1) {
                x = (p + q - 1) + y - 1;
            }
            y = y + L1;
        } else {
            int64_t a3 = a - R1 - R2;

            int64_t L31 = L3 / NUM_TWO * NUM_TWO;
            int64_t L = NUM_TWO * (p + q) - L31 - NUM_THREE;
            int64_t local_round = L31 * L / NUM_TWO;
            if (a3 <= local_round) {
                y = Ceil<int64_t>(a3, L);
                int64_t r1 = a3 % L;
                r1 = r1 != 0 ? r1 : L;
                x = y + r1 + 1 + m - (p + q);
                if (x > m) {
                    y = L31 + 1 - y;
                    x = NUM_TWO * m + 1 - x;
                }
            } else {
                x = m - a3 + local_round + 1;
                y = L3;
            }
            y = y + L1 + L2;
        }
    }

    __aicore__ inline void MapNarrowBandFullBatches()
    {
        a = r % Rm;
        w = Ceil<int64_t>(r, Rm) + b1 * (j - 1);
        if (a == 0) {
            a = Rm;
        }

        DecodeNarrowBandFullBatch();

        coordinate.batchId = w;
        coordinate.s1Idx = x;
        coordinate.s2Idx = y;
    }

    __aicore__ inline void MapNarrowBandPartialBatches()
    {
        a = r - rm;
        int64_t seg = p + q - 1;
        int64_t a1 = Ceil<int64_t>(a, seg);
        int64_t a2 = a % seg;
        a2 = a2 == 0 ? seg : a2;

        // if no L3 or nSeg - m < 1
        if (L3 == 0 || nSeg - m < 1) {
            int64_t idx = (a1 - 1) * k + j;
            w = Ceil(idx, nSeg);
            y = idx % nSeg;
            if (y == 0) {
                y = nSeg;
            }

            x = y + a2 - q;
            if (x >= 1 && x <= m) {
                coordinate.batchId = w + b1 * k;
                coordinate.s1Idx = x;
                coordinate.s2Idx = y;
                return;
            }
            return;
        }

        // else L3>0 and nSeg-m >=1
        if (L3 > 0 && nSeg - m >= 1) {
            y = (a1 - 1) * k + j;
            x = y + a2 - q;
            if (x < 1) {
                coordinate.batchId = b;
                coordinate.s1Idx = x + m;
                coordinate.s2Idx = y + m;
                return;
            }

            w = Ceil<int64_t>(x, m);
            x = x % m;
            if (x == 0) {
                x = m;
            }
            y = x + q - a2;
            if (w == b2 && y > m) {
                return;
            }
            if (y >= 1 && y <= n) {
                coordinate.batchId = w + b1 * k;
                coordinate.s1Idx = x;
                coordinate.s2Idx = y;
                return;
            }
            return;
        }
    }

    const BandInfo& bandInfo;
    int64_t j;
    int64_t r;
    CoordinateInfo& coordinate;
    int64_t w;
    int64_t x;
    int64_t y;
    int64_t k;
    int64_t m;
    int64_t n;
    int64_t p;
    int64_t q;
    int64_t b;
    int64_t b1;
    int64_t b2;
    int64_t L1;
    int64_t L2;
    int64_t L3;
    int64_t nSeg;
    int64_t R1;
    int64_t R2;
    int64_t Rm;
    int64_t rm;
    int64_t a;
};

__aicore__ inline void CalBandIndex(const BandInfo& bandInfo, int64_t j, int64_t r, CoordinateInfo& coordinate)
{
    BandIndexMapper mapper(bandInfo, j, r, coordinate);
    mapper.Run();
}

// Phase geometry and round boundaries are selected and serialized by the Host.
// All coordinates remain 1-based until CalBandDeterIndex restores the physical tensor indices.
template <bool IncludeColumnOwners>
class GQABandPiecewiseIndexMapper {
public:
    __aicore__ inline GQABandPiecewiseIndexMapper(const __gm__ optiling::fag::GqaBandSchedule& plan, int64_t j,
                                                  int64_t r, CoordinateInfo& coordinate)
        : plan(plan),
          j(j),
          r(r),
          coordinate(coordinate)
    {}

    __aicore__ inline void Run()
    {
        coordinate.batchId = -1;
        if (j < 1 || j > plan.k || r < 1 || r > plan.totalRounds || plan.groupsPerChunk <= 0 || plan.fullRounds <= 0) {
            return;
        }
        const int64_t fullChunks = plan.b / plan.groupsPerChunk;
        const int64_t fullRounds = fullChunks * plan.fullRounds;
        const bool isTail = r > fullRounds;
        chunk = isTail ? fullChunks : (r - 1) / plan.fullRounds;
        groups = isTail ? plan.b % plan.groupsPerChunk : plan.groupsPerChunk;
        localRound = isTail ? r - fullRounds : (r - 1) % plan.fullRounds + 1;
        const bool useTailPhases = isTail && plan.tailPhaseCount > 0;
        const int64_t phaseCount = useTailPhases ? plan.tailPhaseCount : plan.phaseCount;
        for (int64_t phaseIdx = 0; phaseIdx < phaseCount; ++phaseIdx) {
            const __gm__ optiling::fag::GqaBandPhase& gmPhase =
                useTailPhases ? plan.tailPhases[phaseIdx] : plan.phases[phaseIdx];
            const int64_t phaseRounds = isTail ? gmPhase.tailRounds : gmPhase.fullRounds;
            if (localRound > phaseRounds) {
                localRound -= phaseRounds;
                continue;
            }
            // Load only the selected phase's geometry; never materialize both phase arrays locally.
            optiling::fag::GqaBandPhase phase;
            phase.kind = gmPhase.kind;
            phase.m = gmPhase.m;
            phase.n = gmPhase.n;
            phase.rowOffset = gmPhase.rowOffset;
            phase.colOffset = gmPhase.colOffset;
            // Current host routes single-domain owners to dedicated template keys.
            // Keep the complete mapper available for host/device mapping oracles.
            if (TryMapGqaBandColumnOwner(phase)) {
                return;
            }
            const bool isTriangle = phase.kind == optiling::fag::GqaBandPhaseKind::LOWER_TRIANGLE ||
                                    phase.kind == optiling::fag::GqaBandPhaseKind::UPPER_TRIANGLE;
            const bool isEdgePair = optiling::fag::IsGqaBandEdgePair(phase);
            int64_t localGroups = groups;
            int64_t phaseGroupOffset = 0;
            MapGqaBandLocalPhase(phaseRounds, phase, isTriangle, isEdgePair, localGroups, phaseGroupOffset);
            // Never translate an invalid slot into a valid flattened query-head index.
            ApplyGqaBandPhaseOffsets(phase, isTriangle, isEdgePair, localGroups, phaseGroupOffset);
            return;
        }
    }

private:
    __aicore__ inline bool TryMapGqaBandColumnOwner(optiling::fag::GqaBandPhase& phase)
    {
        if constexpr (IncludeColumnOwners) {
            if (phase.kind == optiling::fag::GqaBandPhaseKind::FOLDED_UPPER_COLUMN_OWNER ||
                phase.kind == optiling::fag::GqaBandPhaseKind::FOLDED_LOWER_COLUMN_OWNER ||
                phase.kind == optiling::fag::GqaBandPhaseKind::BAND_FOLDED_COLUMN_OWNER) {
                const auto domain = optiling::fag::DecodeGqaBandFoldedDomain(phase);
                optiling::fag::GqaBandFoldedColumnOwnerIndex(plan.k, groups, plan.g, domain.m, domain.n, domain.p,
                                                             domain.q, j, localRound, coordinate.batchId,
                                                             coordinate.s1Idx, coordinate.s2Idx);
                if (coordinate.batchId > 0) {
                    coordinate.batchId += chunk * plan.groupsPerChunk * plan.g;
                    coordinate.s1Idx += domain.rowOrigin;
                    coordinate.s2Idx += domain.colOrigin;
                }
                return true;
            }
            if (phase.kind == optiling::fag::GqaBandPhaseKind::BAND_COLUMN_OWNER) {
                // A whole-band phase stores p/q in the offset fields and returns physical block coordinates.
                if (plan.groupsPerChunk == plan.b && plan.phaseCount == 1 && plan.tailPhaseCount == 0) {
                    optiling::fag::GqaBandColumnOwnerIndex(plan.k, groups, plan.g, phase.m, phase.n, phase.rowOffset,
                                                           phase.colOffset, j, localRound, coordinate.batchId,
                                                           coordinate.s1Idx, coordinate.s2Idx);
                }
                return true;
            }
            if (phase.kind == optiling::fag::GqaBandPhaseKind::LOWER_TRIANGLE_COLUMN_OWNER) {
                if (plan.groupsPerChunk == plan.b && plan.phaseCount == 1 && plan.tailPhaseCount == 0 &&
                    phase.m == phase.n) {
                    optiling::fag::GqaBandColumnOwnerIndex(plan.k, groups, plan.g, phase.m, phase.n, phase.m, 1, j,
                                                           localRound, coordinate.batchId, coordinate.s1Idx,
                                                           coordinate.s2Idx);
                    if (coordinate.batchId > 0) {
                        coordinate.s1Idx += phase.rowOffset;
                        coordinate.s2Idx += phase.colOffset;
                    }
                }
                return true;
            }
        }

        return false;
    }

    __aicore__ inline void MapGqaBandLocalPhase(const int64_t phaseRounds, optiling::fag::GqaBandPhase& phase,
                                                const bool isTriangle, const bool isEdgePair, int64_t& localGroups,
                                                int64_t& phaseGroupOffset)
    {
        if (isTriangle) {
            // Reorder whole rounds on every core together, preserving shared dK/dV uniqueness.
            const int64_t sourceRound =
                optiling::fag::GqaBandTriangleSourceRound(plan.k, phase.m, groups, plan.g, localRound);
            CalGQACausalIndex(plan.k, phase.m, phase.n, groups, j, sourceRound, plan.g, coordinate, true);
        } else if (phase.kind == optiling::fag::GqaBandPhaseKind::DIAGONAL_COLUMN_OWNER) {
            optiling::fag::GqaBandDiagonalColumnIndex(plan.k, phase.m, groups, plan.g, j, localRound,
                                                      coordinate.batchId, coordinate.s1Idx, coordinate.s2Idx);
        } else if (phase.kind == optiling::fag::GqaBandPhaseKind::DIAGONAL) {
            // Keep the local row equal on all cores before the column-dependent row translation.
            CalGQADenseIndexNoTune(plan.k, phase.m, phase.n, groups, j, localRound, plan.g, coordinate);
        } else {
            int64_t sourceRound = localRound;
            if (isEdgePair) {
                sourceRound = optiling::fag::GqaBandEdgePairSourceRound(phase, plan.k, groups, plan.g, localRound);
            } else if (phase.kind == optiling::fag::GqaBandPhaseKind::RECTANGLE_BATCH_MAJOR) {
                // The host planner proves equal rounds and identical per-column core ownership.
                const int64_t roundsPerGroup = phaseRounds / groups;
                phaseGroupOffset = (localRound - 1) / roundsPerGroup;
                sourceRound = (localRound - 1) % roundsPerGroup + 1;
                localGroups = 1;
            }
            CalGQADenseIndex(plan.k, phase.m, phase.n, localGroups, j, sourceRound, plan.g, coordinate);
        }
    }

    __aicore__ inline void ApplyGqaBandPhaseOffsets(optiling::fag::GqaBandPhase& phase, const bool isTriangle,
                                                    const bool isEdgePair, int64_t localGroups,
                                                    int64_t phaseGroupOffset)
    {
        if (coordinate.batchId < 1 || coordinate.batchId > localGroups * plan.g || coordinate.s1Idx < 1 ||
            coordinate.s1Idx > phase.m || coordinate.s2Idx < 1 || coordinate.s2Idx > phase.n ||
            (isTriangle && coordinate.s1Idx < coordinate.s2Idx)) {
            coordinate.batchId = -1;
            return;
        }
        if (phase.kind == optiling::fag::GqaBandPhaseKind::UPPER_TRIANGLE) {
            // Reverse both axes; transposing a GQA schedule would violate shared dK/dV uniqueness.
            coordinate.s1Idx = phase.m + 1 - coordinate.s1Idx;
            coordinate.s2Idx = phase.n + 1 - coordinate.s2Idx;
        } else if (phase.kind == optiling::fag::GqaBandPhaseKind::DIAGONAL) {
            coordinate.s1Idx += coordinate.s2Idx - 1;
        }
        bool applyOffset = true;
        if (isEdgePair) {
            applyOffset = coordinate.s1Idx > optiling::fag::GqaBandEdgePairSplit(phase) + coordinate.s2Idx;
        }
        if (applyOffset) {
            coordinate.s1Idx += phase.rowOffset;
            coordinate.s2Idx += phase.colOffset;
        }
        coordinate.batchId += (chunk * plan.groupsPerChunk + phaseGroupOffset) * plan.g;
    }

    const __gm__ optiling::fag::GqaBandSchedule& plan;
    int64_t j;
    int64_t r;
    CoordinateInfo& coordinate;
    int64_t chunk;
    int64_t groups;
    int64_t localRound;
};

template <bool IncludeColumnOwners = true>
__aicore__ inline void CalGQABandPiecewiseIndex(const __gm__ optiling::fag::GqaBandSchedule& plan, int64_t j, int64_t r,
                                                CoordinateInfo& coordinate)
{
    GQABandPiecewiseIndexMapper<IncludeColumnOwners> mapper(plan, j, r, coordinate);
    mapper.Run();
}

// Overlap disjoint rectangle and triangle columns inside each physical KV group.
// Every hardware core still participates in the existing global round/flush protocol;
// an unused core or an earlier-finishing group returns an empty coordinate only.
__aicore__ inline bool HasInvalidGqaOverlapSchedule(const __gm__ optiling::fag::GqaBandSchedule& plan, int64_t j,
                                                    int64_t r, const int64_t h)
{
    if (h <= 0 || h > plan.b || plan.fullRounds <= 0 || plan.phaseCount != 1 || plan.tailPhaseCount < 0 ||
        plan.tailPhaseCount > 1 || r < 1 || r > plan.totalRounds || j < 1 || j > plan.k) {
        return true;
    }

    return false;
}

__aicore__ inline bool TryMapGqaOverlapStripe(const __gm__ optiling::fag::GqaBandSchedule& plan,
                                              CoordinateInfo& coordinate, const int64_t localRound, const int64_t m,
                                              const int64_t n, int64_t& localCore, int64_t& localK)
{
    const int64_t triangleCores = m / 2;
    const int64_t stripeColumns = localK - triangleCores;
    const int64_t prefixRounds = m * plan.g;
    if (localRound <= prefixRounds) {
        if (localCore <= triangleCores) {
            const int64_t side = m - 1;
            if (localRound > optiling::fag::GqaBandOverlapTriangleRounds(m, plan.g)) {
                return true;
            }
            const int64_t sourceRound =
                optiling::fag::GqaBandTriangleSourceRound(triangleCores, side, 1, plan.g, localRound);
            CalGQACausalIndex(triangleCores, side, side, 1, localCore, sourceRound, plan.g, coordinate, true);
            if (coordinate.batchId > 0) {
                coordinate.s1Idx += 1;
                coordinate.s2Idx += n;
            }
        } else {
            const int64_t lane = localCore - triangleCores - 1;
            // Shift the stripe's query head by one relative to the triangle.
            // Their KV columns are disjoint; distinct heads separate dQ writes.
            coordinate.batchId = localRound % plan.g + 1;
            coordinate.s1Idx = ((localRound - 1) / plan.g + lane) % m + 1;
            coordinate.s2Idx = lane + 1;
        }
    } else {
        if (n <= stripeColumns) {
            return true;
        }
        // Dense's own round bound also handles groups that finish before the
        // common chunk length. Do not invoke Dense for a zero-width suffix.
        CalGQADenseIndex(localK, m, n - stripeColumns, 1, localCore, localRound - prefixRounds, plan.g, coordinate);
        if (coordinate.batchId > 0) {
            coordinate.s2Idx += stripeColumns;
        }
    }

    return false;
}

__aicore__ inline void CalGQABandOverlapIndex(const __gm__ optiling::fag::GqaBandSchedule& plan, int64_t j, int64_t r,
                                              CoordinateInfo& coordinate)
{
    coordinate.batchId = -1;
    const int64_t h = plan.groupsPerChunk;
    if (HasInvalidGqaOverlapSchedule(plan, j, r, h)) {
        return;
    }
    const int64_t fullChunks = plan.b / h;
    const int64_t fullEnd = fullChunks * plan.fullRounds;
    const bool tail = r > fullEnd;
    const int64_t chunk = tail ? fullChunks : (r - 1) / plan.fullRounds;
    const int64_t groups = tail ? plan.b % h : h;
    const int64_t localRound = tail ? r - fullEnd : r - chunk * plan.fullRounds;
    const auto& phase = tail && plan.tailPhaseCount == 1 ? plan.tailPhases[0] : plan.phases[0];
    const int64_t phaseRounds = tail ? phase.tailRounds : phase.fullRounds;
    const bool upper = phase.kind == optiling::fag::GqaBandPhaseKind::OVERLAP_UPPER;
    const int64_t m = phase.m;
    const int64_t n = phase.n;
    if ((!upper && phase.kind != optiling::fag::GqaBandPhaseKind::OVERLAP_LOWER) || localRound > phaseRounds ||
        !optiling::fag::CanUseGqaBandOverlap(plan.k, groups, plan.g, m, n)) {
        return;
    }
    int64_t group = -1;
    int64_t localCore = 0;
    int64_t localK = 0;
    if (!optiling::fag::GqaBandOverlapCoreIndex(plan.k, groups, m, n, j, group, localCore, localK)) {
        return;
    }
    if (TryMapGqaOverlapStripe(plan, coordinate, localRound, m, n, localCore, localK)) {
        return;
    }
    if (coordinate.batchId < 1) {
        return;
    }
    if (upper) {
        coordinate.s1Idx = m + 1 - coordinate.s1Idx;
        coordinate.s2Idx = n + m - coordinate.s2Idx;
    }
    coordinate.s1Idx += phase.rowOffset;
    coordinate.s2Idx += phase.colOffset;
    coordinate.batchId += (chunk * h + group) * plan.g;
}

// A new owner template contains one complete-domain phase and no generic phase dispatcher.
template <bool Balanced, bool TranslatedTriangle = false, bool Folded = false>
__aicore__ inline void CalGQABandOwnerIndex(const __gm__ optiling::fag::GqaBandSchedule& plan, int64_t j, int64_t r,
                                            CoordinateInfo& coordinate)
{
    coordinate.batchId = -1;
    const int64_t h = plan.groupsPerChunk;
    if (h <= 0 || plan.fullRounds <= 0 || r < 1 || r > plan.totalRounds || j < 1 || j > plan.k) {
        return;
    }
    const int64_t fullChunks = plan.b / h;
    const int64_t fullEnd = fullChunks * plan.fullRounds;
    const bool tail = r > fullEnd;
    const int64_t chunk = tail ? fullChunks : (r - 1) / plan.fullRounds;
    const int64_t groups = tail ? plan.b % h : h;
    const int64_t localRound = tail ? r - fullEnd : r - chunk * plan.fullRounds;
    const auto& phase = plan.phases[0];
    if constexpr (Folded) {
        // Decode a local geometry value; the serialized phase remains in GM.
        optiling::fag::GqaBandPhase foldedPhase;
        foldedPhase.kind = phase.kind;
        foldedPhase.m = phase.m;
        foldedPhase.n = phase.n;
        foldedPhase.rowOffset = phase.rowOffset;
        foldedPhase.colOffset = phase.colOffset;
        const auto domain = optiling::fag::DecodeGqaBandFoldedDomain(foldedPhase);
        optiling::fag::GqaBandFoldedColumnOwnerIndex(plan.k, groups, plan.g, domain.m, domain.n, domain.p, domain.q, j,
                                                     localRound, coordinate.batchId, coordinate.s1Idx,
                                                     coordinate.s2Idx);
        if (coordinate.batchId > 0) {
            coordinate.batchId += chunk * h * plan.g;
            coordinate.s1Idx += domain.rowOrigin;
            coordinate.s2Idx += domain.colOrigin;
        }
        return;
    } else if constexpr (TranslatedTriangle) {
        optiling::fag::GqaBandColumnOwnerIndex(plan.k, groups, plan.g, phase.m, phase.n, phase.m, 1, j, localRound,
                                               coordinate.batchId, coordinate.s1Idx, coordinate.s2Idx);
    } else if constexpr (Balanced) {
        optiling::fag::GqaBandBalancedColumnOwnerIndex(plan.k, groups, plan.g, phase.m, phase.n, phase.rowOffset,
                                                       phase.colOffset, j, localRound, coordinate.batchId,
                                                       coordinate.s1Idx, coordinate.s2Idx);
    } else {
        optiling::fag::GqaBandColumnOwnerIndex(plan.k, groups, plan.g, phase.m, phase.n, phase.rowOffset,
                                               phase.colOffset, j, localRound, coordinate.batchId, coordinate.s1Idx,
                                               coordinate.s2Idx);
    }
    if (coordinate.batchId > 0) {
        coordinate.batchId += chunk * h * plan.g;
        if constexpr (TranslatedTriangle) {
            coordinate.s1Idx += phase.rowOffset;
            coordinate.s2Idx += phase.colOffset;
        }
    }
}

__aicore__ inline void GenGQABandInfo(int64_t k, int64_t m, int64_t n, int64_t p, int64_t q, int64_t b, int64_t g,
                                      BandInfo& bandInfo)
{
    bandInfo.k = k;
    bandInfo.m = m;
    bandInfo.n = n;
    bandInfo.p = p;
    bandInfo.q = q;
    bandInfo.b = b;

    // 1. initial b1, b2
    bandInfo.b1 = b / k;
    bandInfo.b2 = b % k;
    if (p + q > m) {
        bandInfo.L1 = m - p;
        bandInfo.L2 = p + q - m;
        bandInfo.L3 = Min(m - 1, n - q);
        // redefine n
        n = bandInfo.L1 + bandInfo.L2 + bandInfo.L3;
        bandInfo.R1 = (p + m - 1) * bandInfo.L1 / NUM_TWO;
        bandInfo.R2 = m * bandInfo.L2;
    } else {
        bandInfo.L1 = q - 1;
        bandInfo.L2 = Min(n - q + 1, m + NUM_TWO - p - q);
        bandInfo.L3 = Max(0, Min(p + n - m - 1, p + q - NUM_TWO));
        // redefine m, n
        if (bandInfo.L3 == 0) {
            m = p + q + bandInfo.L2 - NUM_TWO;
        }
        n = bandInfo.L1 + bandInfo.L2 + bandInfo.L3;
    }
    bandInfo.n = n;
    // Rm_group内有列的轮次约束
    bandInfo.Rm = m * n - (m - p) * (m - p + 1) / NUM_TWO - (n - q) * (n - q + 1) / NUM_TWO;
    int64_t Rm_group = bandInfo.Rm * g;
    bandInfo.rm = bandInfo.b1 * Rm_group;

    if (p + q > m) {
        if (p + q <= n) {
            int64_t n1 = p + q - 1;
            bandInfo.rm2 = m * Max(Max(Ceil<int64_t>(bandInfo.b2 * n1 * g, k), Ceil<int64_t>(n1, m)), g);
        } else {
            bandInfo.rm2 = m * Max(Max(Ceil<int64_t>(bandInfo.b2 * n * g, k), Ceil<int64_t>(n, m)), g);
        }
    } else {
        if (n > m) {
            bandInfo.R1 =
                (p + q - 1) * Max(Max(Ceil<int64_t>(bandInfo.b2 * n * g, k), Ceil<int64_t>(n, (p + q - 1))), g);
            bandInfo.R2 =
                m * Max(Max(Ceil<int64_t>(bandInfo.b2 * (p + q - 1) * g, k), Ceil<int64_t>((p + q - 1), m)), g);
            bandInfo.rm2 = Min(bandInfo.R1, bandInfo.R2);
        } else {
            int64_t m1 = p + q - 1;
            bandInfo.rm2 = m1 * Max(Max(Ceil<int64_t>(bandInfo.b2 * n * g, k), Ceil<int64_t>(n, m1)), g);
        }
    }
}

} // namespace commondef
#include "schedule/deter_tnd_shape.h"
#include "schedule/deter_tnd_dense.h"
#include "schedule/deter_tnd_causal.h"
#include "schedule/deter_tnd_band.h"
namespace commondef {
class GQABandIndexMapper {
public:
    __aicore__ inline GQABandIndexMapper(const BandInfo& bandInfo, int64_t j, int64_t r, int64_t N1,
                                         CoordinateInfo& coordinate)
        : bandInfo(bandInfo),
          j(j),
          r(r),
          N1(N1),
          coordinate(coordinate)
    {}

    __aicore__ inline void Run()
    {
        y = 0;
        coordinate.batchId = -1;

        k = bandInfo.k;
        m = bandInfo.m;
        n = bandInfo.n;
        p = bandInfo.p;
        q = bandInfo.q;
        int64_t b = bandInfo.b;
        L1 = bandInfo.L1;
        L2 = bandInfo.L2;
        L3 = bandInfo.L3;
        Rm = bandInfo.Rm;
        int64_t rm1 = bandInfo.rm;
        Rm_group = Rm * N1;
        int64_t N1_id;

        b1 = b / k;
        b2 = b % k;
        if (r <= rm1) {
            MapGqaBandFullBatches(N1_id);
            return;
        }

        // 第二部分
        a = r - rm1;
        if (b2 == 0) {
            return;
        }
        if (p + q > m) {
            int64_t R1 = bandInfo.R1;
            int64_t R2 = bandInfo.R2;
            // 对称性好的情况特殊处理
            if (NUM_TWO * b2 == k && L1 == L3 && m > 1 && L1 > 0) {
                MapGqaBandSymmetricPair(N1_id, R1, R2);
                return;
            }

            // 拼接
            if (TryMapGqaWideBandRemainder()) {
                return;
            }
        } else {
            if (TryMapGqaNarrowBandRemainder()) {
                return;
            }
        }
        coordinate.batchId = -1;
        return;
    }

private:
    __aicore__ inline void MapGqaBandFullBatches(int64_t& N1_id)
    {
        a = r % Rm_group;
        a = a != 0 ? a : Rm_group;
        N1_id = Ceil<int64_t>(a, Rm);
        a = a % Rm;
        a = a != 0 ? a : Rm;
        b_id = k * (Ceil<int64_t>(r, Rm_group) - 1) + j;
        // 计算最终坐标
        CalPosWholeBatch(m, n, p, q, a, coordinate);
        x = coordinate.s1Idx;
        y = coordinate.s2Idx;
        b_id = ((b_id - 1) / k) * k + ((y - 1 + (b_id - 1)) % k) + 1;
        w = (b_id - 1) * N1 + N1_id;
        coordinate.batchId = w;
    }

    __aicore__ inline bool TryMapGqaBandEdgePair(int64_t& R0)
    {
        int64_t N1_id = Ceil<int64_t>(a, R0);
        a = a % R0;
        a = a != 0 ? a : R0;
        if (j % NUM_TWO == 1) {
            if (n >= NUM_THREE) {
                if (a <= p) {
                    coordinate.batchId = b1 * k * N1 + (b_id - 1) * N1 + N1_id;
                    coordinate.s1Idx = a;
                    coordinate.s2Idx = 1;
                    return true;
                } else if (p < a && a <= NUM_TWO * p) {
                    coordinate.batchId = b1 * k * N1 + (b_id - 1) * N1 + N1_id;
                    coordinate.s1Idx = L3 + a - p;
                    coordinate.s2Idx = n;
                    return true;
                }
                return true;
            }
        } else {
            y = (n + 1) / NUM_TWO;
            if (a <= p) {
                coordinate.batchId = b1 * k * N1 + (b_id - 1) * N1 + N1_id;
                coordinate.s1Idx = a + m - p;
                coordinate.s2Idx = y;
                return true;
            } else {
                x = a - p;
                if (x > m - p) {
                    coordinate.batchId = -1;
                    return true;
                } else {
                    coordinate.batchId = b1 * k * N1 + (b_id - 1) * N1 + N1_id;
                    coordinate.s1Idx = x;
                    coordinate.s2Idx = y;
                    return true;
                }
            }
        }

        return false;
    }

    __aicore__ inline bool TryMapGqaBandCenterPair(int64_t& N1_id, int64_t& R1, int64_t R2)
    {
        if (a <= R1 * N1) {
            if (L2 % NUM_TWO == 1) {
                N1_id = Ceil<int64_t>((a - p * N1), (R1 - p));
                a = (a - p * N1) % (R1 - p);
                a = a != 0 ? a : (R1 - p);
                a += p;
            } else {
                N1_id = Ceil<int64_t>(a, R1);
                a = a % R1;
                a = a != 0 ? a : R1;
            }

            int64_t L11 = L1 / 2 * 2;
            int64_t L = 2 * p + L11 - 1;
            int64_t local_round = L11 * L / 2;
            if (a <= local_round) {
                y = Ceil<int64_t>(a, L);
                int64_t r1 = a % L;
                r1 = r1 != 0 ? r1 : L;
                x = p + y - r1;
                if (x < 1) {
                    y = L11 + 1 - y;
                    x = 1 - x;
                } else {
                    x = p + y - x;
                }
            } else {
                x = a - local_round;
                y = L1;
            }
        } else if (a <= (R1 + (R2 / NUM_TWO)) * N1) {
            a -= R1 * N1;
            int64_t R_local = R2 / 2;
            N1_id = Ceil<int64_t>(a, R_local);
            a = a % R_local;
            a = a != 0 ? a : R_local;

            y = Ceil<int64_t>(a, m);
            x = a % m;
            if (x == 0) {
                x = m;
            }
            y = y + L1;
        } else {
            return true;
        }

        return false;
    }

    __aicore__ inline void MapGqaBandSymmetricPair(int64_t& N1_id, int64_t& R1, int64_t& R2)
    {
        b_id = (j + 1) / NUM_TWO;
        if (L2 % NUM_TWO == 1) {
            int64_t R0 = Max(NUM_TWO * p, m);
            R0 = m == 1 ? 1 : R0;
            // 此处1-R0的轮次优先处理
            if (a <= R0 * N1) {
                if (TryMapGqaBandEdgePair(R0)) {
                    return;
                }
            }
            a -= (R0 - p) * N1;
            R2 -= m;
        }

        if (TryMapGqaBandCenterPair(N1_id, R1, R2)) {
            return;
        }

        if (j % NUM_TWO == 0) {
            y = n + 1 - y;
            if (y <= q) {
                x = x + 1;
                if (x > m) {
                    x = x - m;
                }
            } else {
                x = L3 + y + x - n;
            }
        }
        coordinate.batchId = b1 * k * N1 + (b_id - 1) * N1 + N1_id;
        coordinate.s1Idx = x;
        coordinate.s2Idx = y;
        return;
    }

    __aicore__ inline bool TryMapGqaWideBandRemainder()
    {
        if (p + q <= n) {
            CalGQADenseIndex(k, m, p + q - 1, b2, j, a, N1, coordinate);
            if (coordinate.batchId == -1) {
                return true;
            }
            w = coordinate.batchId;
            x = coordinate.s1Idx;
            y = coordinate.s2Idx;
            if (x - p + 1 <= y && y <= x + q - 1) {
                coordinate.batchId = b1 * k * N1 + w;
                coordinate.s1Idx = x;
                coordinate.s2Idx = y;
                return true;
            } else if (y < x - p + 1 && 1 <= y + p + q - 1 && y + p + q - 1 <= n) {
                coordinate.batchId = b1 * k * N1 + w;
                coordinate.s1Idx = x;
                coordinate.s2Idx = y + p + q - 1;
                return true;
            } else {
                coordinate.batchId = -1;
                return true;
            }
        } else {
            CalGQADenseIndex(k, m, n, b2, j, a, N1, coordinate);
            if (coordinate.batchId == -1) {
                return true;
            }
            w = coordinate.batchId;
            x = coordinate.s1Idx;
            y = coordinate.s2Idx;

            if (x - p + 1 <= y && y <= x + q - 1) {
                coordinate.batchId = b1 * k * N1 + w;
                coordinate.s1Idx = x;
                coordinate.s2Idx = y;
                return true;
            } else {
                coordinate.batchId = -1;
                return true;
            }
        }

        return false;
    }

    __aicore__ inline bool TryMapGqaBandRowRemainder()
    {
        CalGQADenseIndex(k, m, p + q - 1, b2, j, a, N1, coordinate);
        if (coordinate.batchId == -1) {
            return true;
        }
        w = coordinate.batchId;
        x = coordinate.s1Idx;
        y = coordinate.s2Idx;

        if (y - q + 1 <= x && x <= p + y - 1) {
            coordinate.batchId = b1 * k * N1 + w;
            coordinate.s1Idx = x;
            coordinate.s2Idx = y;
            return true;
        } else {
            y = Ceil<int64_t>((x - (p + y - 1)), (p + q - 1)) * (p + q - 1) + y;
            if (1 <= y && y <= n) {
                coordinate.batchId = b1 * k * N1 + w;
                coordinate.s1Idx = x;
                coordinate.s2Idx = y;
                return true;
            } else {
                coordinate.batchId = -1;
                return true;
            }
        }

        return false;
    }

    __aicore__ inline bool TryMapGqaBandColumnRemainder()
    {
        CalGQADenseIndexNoTune(k, p + q - 1, n, b2, j, a, N1, coordinate);
        if (coordinate.batchId == -1) {
            return true;
        }
        w = coordinate.batchId;
        x = coordinate.s1Idx;
        y = coordinate.s2Idx;

        x = x + y - q;
        if (1 <= x && x <= m) {
            coordinate.batchId = b1 * k * N1 + w;
            coordinate.s1Idx = x;
            coordinate.s2Idx = y;
            return true;
        } else {
            coordinate.batchId = -1;
            return true;
        }

        return false;
    }

    __aicore__ inline bool TryMapGqaLongBandRemainder(int64_t r_case1, int64_t r_case2)
    {
        if (r_case2 <= r_case1) {
            if (TryMapGqaBandRowRemainder()) {
                return true;
            }
        } else {
            if (TryMapGqaBandColumnRemainder()) {
                return true;
            }
        }

        return false;
    }

    __aicore__ inline bool TryMapGqaBandShortColumns()
    {
        CalGQADenseIndex(k, p + q - 1, n, b2, j, a, N1, coordinate);
        if (coordinate.batchId == -1) {
            return true;
        }
        w = coordinate.batchId;
        x = coordinate.s1Idx;
        y = coordinate.s2Idx;

        if (x - p + 1 <= y && y <= x + q - 1) {
            coordinate.batchId = b1 * k * N1 + w;
            coordinate.s1Idx = x;
            coordinate.s2Idx = y;
            return true;
        } else {
            x = Ceil<int64_t>((y - (q + x - 1)), (p + q - 1)) * (p + q - 1) + x;
            if (1 <= x && x <= m) {
                coordinate.batchId = b1 * k * N1 + w;
                coordinate.s1Idx = x;
                coordinate.s2Idx = y;
                return true;
            } else {
                coordinate.batchId = -1;
                return true;
            }
        }

        return false;
    }

    __aicore__ inline bool TryMapGqaNarrowBandRemainder()
    {
        if (n > m) {
            int64_t r_case1 = bandInfo.R1;
            int64_t r_case2 = bandInfo.R2;
            if (TryMapGqaLongBandRemainder(r_case1, r_case2)) {
                return true;
            }
        } else {
            if (TryMapGqaBandShortColumns()) {
                return true;
            }
        }

        return false;
    }

    const BandInfo& bandInfo;
    int64_t j;
    int64_t r;
    int64_t N1;
    CoordinateInfo& coordinate;
    int64_t w;
    int64_t x;
    int64_t y;
    int64_t k;
    int64_t m;
    int64_t n;
    int64_t p;
    int64_t q;
    int64_t L1;
    int64_t L2;
    int64_t L3;
    int64_t Rm;
    int64_t Rm_group;
    int64_t a;
    int64_t b_id;
    int64_t b1;
    int64_t b2;
};

__aicore__ inline void CalGQABandIndex(const BandInfo& bandInfo, int64_t j, int64_t r, int64_t N1,
                                       CoordinateInfo& coordinate)
{
    GQABandIndexMapper mapper(bandInfo, j, r, N1, coordinate);
    mapper.Run();
}

} // namespace commondef
#include "schedule/deter_tnd_runs.h"
#include "schedule/deter_tnd_line.h"

#endif // FLASH_ATTENTION_SCORE_GRAD_DETER_H_
