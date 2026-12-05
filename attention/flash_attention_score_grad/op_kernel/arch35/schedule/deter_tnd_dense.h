/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef FLASH_ATTENTION_SCORE_GRAD_DETER_TND_DENSE_H_
#define FLASH_ATTENTION_SCORE_GRAD_DETER_TND_DENSE_H_

#include "deter_dense.h"
#include "deter_tnd_shape.h"

namespace commondef {
template <const bool IS_N_EQUAL>
__aicore__ inline int64_t FindTNDDenseBatchGroup(const __gm__ int64_t* prefix, int64_t b, int64_t step,
                                                 const __gm__ int64_t* colStart, int64_t headCount, int64_t taskIndex,
                                                 int64_t prefixMaxIndex)
{
    int64_t group = 0;
    if constexpr (!IS_N_EQUAL) {
        if (colStart != nullptr) {
            // Preserve the one-based strict comparison and the linear scan's
            // endpoint bound. In particular, the round-count suffix is not a
            // batch prefix, including when the last interval is compressed.
            int64_t high = Min(Ceil<int64_t>(b, step), prefixMaxIndex - 1);
            while (group < high) {
                const int64_t middle = group + (high - group + 1) / NUM_TWO;
                if (taskIndex > prefix[middle] * headCount) {
                    group = middle;
                } else {
                    high = middle - 1;
                }
            }
        } else {
            while (group * step < b && prefixMaxIndex > group + 1 && taskIndex > prefix[group + 1] * headCount) {
                group += 1;
            }
        }

    } else {
        while ((group + 1) * step < b && taskIndex > prefix[group + 1] * headCount) {
            group += 1;
        }
    }
    return group;
}

template <const int64_t CUBE_BASEM, const int64_t CUBE_BASEN, const uint8_t DETER_SPARSE_TYPE, const bool IS_N_EQUAL>
class TNDDenseIndexMapper {
public:
    __aicore__ inline TNDDenseIndexMapper(const __gm__ uint8_t* actualSeqQlenAddr,
                                          const __gm__ uint8_t* actualSeqKvlenAddr, const __gm__ int64_t* prefix,
                                          int64_t deterMaxRound, int64_t b, int64_t n2, int64_t g, int64_t j, int64_t r,
                                          uint8_t flag, int64_t step, CoordinateInfo& coordinateInfo,
                                          const __gm__ int64_t* colStart, int64_t headGroup)
        : actualSeqQlenAddr(actualSeqQlenAddr),
          actualSeqKvlenAddr(actualSeqKvlenAddr),
          prefix(prefix),
          deterMaxRound(deterMaxRound),
          b(b),
          n2(n2),
          g(g),
          j(j),
          r(r),
          flag(flag),
          step(step),
          coordinateInfo(coordinateInfo),
          colStart(colStart),
          headGroup(headGroup)
    {}

    __aicore__ inline void Run()
    {
        coordinateInfo.batchId = -1;
        if (r > deterMaxRound) {
            return;
        }
        n1 = n2 * g;
        // 列独占时每个核起点各不相同，区间长度也不等，超出本核区间的轮次直接空转
        ID = (j - 1) * deterMaxRound + r;
        if (colStart != nullptr) {
            ID = colStart[j - 1] + r;
            if (ID > colStart[j]) {
                return;
            }
        }

        const int64_t prefixMaxIndex = Ceil<int64_t>(b + 1, step);

        // GQA 需要将 b n2 g 转换为 b*n2 g
        w = FindTNDDenseBatchGroup<IS_N_EQUAL>(prefix, b, step, colStart, n1, ID, prefixMaxIndex);
        batchId = w;

        delta = ID - prefix[batchId] * n1;

        w = w * step;
        if (w >= b) {
            return;
        }

        actualS1Len = 0;
        actualS2Len = 0;
        LoadTNDDenseBatchDimensions();
        actualCalcS1Token = coordinateInfo.p;
        actualCalcS2Token = coordinateInfo.q;

        ApplyTNDSparseDimensions();

        if (AdvanceTNDDenseBatch()) {
            return;
        }
        currentBaseNum = m * n;
        batchId = w + 1;

        if (TryMapTNDCausalMirrorColumn()) {
            return;
        }
        if constexpr (IS_N_EQUAL) {
            MapTNDDenseHead();
        } else {
            MapTNDGqaDenseHead();
        }
        coordinateInfo.s1Idx = x;
        coordinateInfo.s2Idx = y;
        return;
    }

private:
    __aicore__ inline void LoadTNDDenseBatchDimensions()
    {
        GetSeqQlenKvlenByBidx(actualSeqQlenAddr, actualSeqKvlenAddr, w, actualS1Len, actualS2Len);

        m = (actualS1Len + CUBE_BASEM - 1) / CUBE_BASEM;
        n = (actualS2Len + CUBE_BASEN - 1) / CUBE_BASEN;
        coordinateInfo.actualS1Len = actualS1Len;
        coordinateInfo.actualS2Len = actualS2Len;
        coordinateInfo.s1Outer = m;
        coordinateInfo.s2Outer = n;
    }

    __aicore__ inline void ApplyTNDSparseDimensions()
    {
        if constexpr (DETER_SPARSE_TYPE == DETER_BAND) {
            UpdateMNPQ<CUBE_BASEM, CUBE_BASEN, true, IS_N_EQUAL>(actualCalcS1Token, actualCalcS2Token, coordinateInfo,
                                                                 m, n);
            p = coordinateInfo.p;
            q = coordinateInfo.q;
        }

        if constexpr (DETER_SPARSE_TYPE == DETER_CAUSAL) {
            CalVirtualIndex(flag, m, n);
        }
    }

    __aicore__ inline bool AdvanceTNDDenseBatch()
    {
        if (unlikely(step > 1)) {
            int64_t batchBaseNum = m * n * n1;
            while (delta > batchBaseNum && w < b) {
                delta = delta - batchBaseNum;
                w += 1;
                if (w >= b) {
                    return true;
                }
                GetSeqQlenKvlenByBidx(actualSeqQlenAddr, actualSeqKvlenAddr, w, actualS1Len, actualS2Len);
                m = (actualS1Len + CUBE_BASEM - 1) / CUBE_BASEM;
                n = (actualS2Len + CUBE_BASEN - 1) / CUBE_BASEN;
                coordinateInfo.s1Outer = m;
                coordinateInfo.s2Outer = n;
                if constexpr (DETER_SPARSE_TYPE == DETER_CAUSAL) {
                    CalVirtualIndex(flag, m, n);
                } else if constexpr (DETER_SPARSE_TYPE == DETER_BAND) {
                    coordinateInfo.actualS1Len = actualS1Len;
                    coordinateInfo.actualS2Len = actualS2Len;
                    UpdateMNPQ<CUBE_BASEM, CUBE_BASEN, true, IS_N_EQUAL>(actualCalcS1Token, actualCalcS2Token,
                                                                         coordinateInfo, m, n);
                    p = coordinateInfo.p;
                    q = coordinateInfo.q;
                }

                batchBaseNum = m * n * n1;
            }
            coordinateInfo.actualS1Len = actualS1Len;
            coordinateInfo.actualS2Len = actualS2Len;
        }

        return false;
    }

    __aicore__ inline bool TryMapTNDCausalMirrorColumn()
    {
        if constexpr (!IS_N_EQUAL && DETER_SPARSE_TYPE == DETER_CAUSAL) {
            if (colStart != nullptr && headGroup == 128) {
                // F4 preserves C4's exact coordinates and four-round dQ ordering.
                // delta-1 = pair*(m*n*g) + column*(m*g) + offset, so one
                // column quotient resolves both pair and column. Keep task/prefix
                // arithmetic and all head-count operations at signed 64 bits.
                const int64_t column = (delta - 1) / (m * g);
                const int64_t t = r - 1;
                // Host proves r<=R<UINT32_MAX, j<=36 and actual Q<=INT32_MAX
                // with 128-row blocks: a<=2^30-1 and m<=16777217. Only these
                // two nonnegative phase divisions are narrowed; a+j<2^31.
                const uint32_t a = static_cast<uint32_t>(t >> 2);
                const uint32_t virtualRows = static_cast<uint32_t>(m);
                const int64_t h = NUM_FOUR * (static_cast<int64_t>(a / virtualRows) % (g >> 2)) + (t & 3);
                const int64_t u = (a + static_cast<uint32_t>(j)) % virtualRows + 1;
                coordinateInfo.batchId = batchId;
                coordinateInfo.n2Idx = column / n + 1;
                coordinateInfo.gIdx = h + 1;
                coordinateInfo.s1Idx = u;
                coordinateInfo.s2Idx = column % n + 1;
                return true;
            }
        }

        return false;
    }

    __aicore__ inline void MapTNDDenseHead()
    {
        int64_t deltaN = (delta - 1) / currentBaseNum + 1;
        delta = delta % currentBaseNum;
        delta = delta != 0 ? delta : currentBaseNum;
        int64_t gcd = Gcd(m, deterMaxRound);
        int64_t t1 = deterMaxRound / gcd;
        int64_t t2 = m / gcd;

        x = ((delta - 1) % m) + 1;
        y = (delta - 1) / m + 1;
        if (t1 < n) {
            int64_t nTail = n % t1;
            nTail = nTail == 0 ? t1 : nTail;
            if (y <= n - nTail) {
                int64_t delta_adj = Ceil<int64_t>(y, t1);
                delta += delta_adj;
                if (delta > delta_adj * t2 * deterMaxRound) {
                    delta -= t2 * deterMaxRound;
                }
                x = ((delta - 1) % m) + 1;
                y = (delta - 1) / m + 1;
            }
        }
        coordinateInfo.batchId = (batchId - 1) * n1 + deltaN;
    }

    __aicore__ inline void RotateTNDGqaDenseColumn(int64_t& m_new)
    {
        int64_t gcd = Gcd(m_new, deterMaxRound);
        int64_t t1 = deterMaxRound / gcd;
        int64_t t2 = m_new / gcd;
        if (t1 < n) {
            int64_t nTail = (n % t1);
            nTail = nTail != 0 ? nTail : t1;
            if (y <= n - nTail) {
                int64_t delta_adj = Ceil<int64_t>(y, t1);
                delta += delta_adj;
                if (delta > delta_adj * t2 * deterMaxRound) {
                    delta -= t2 * deterMaxRound;
                }
                x = delta % m_new;
                x = x != 0 ? x : m_new;
                y = Ceil<int64_t>(delta, m_new);
            }
        }
    }

    __aicore__ inline void MapTNDGqaHeadGroup()
    {
        // Host admits one common H for the launch, with H|G and complete
        // columns/cuts/rounds divisible by H. Use the global logical round,
        // not the local column offset: within an H-round group every core
        // has a fixed virtual row and distinct query heads. Core phases
        // then keep dQ writers on different cores disjoint for the group.
        // The caller supplies r>=1 (r>R already returned above). The
        // mode1 helper restricts H to 2/4/8 here, and Host proves H|G,
        // G>=H. Thus both shifted operands are nonnegative and G/H>0.
        // 16/32 encode H=8 with a 2/4-row token window. Host proves that
        // every shared KV-pair has C*stride<=m; different core windows
        // therefore remain disjoint even across internal column boundaries.
        const int64_t rowStride = headGroup == 32 ? 4 : (headGroup == 16 ? 2 : 1);
        const int64_t hGroup = headGroup == 64 ? NUM_FOUR : (headGroup >= NUM_EIGHT ? NUM_EIGHT : headGroup);
        const int64_t headShift = hGroup == NUM_EIGHT ? 3 : (hGroup == NUM_FOUR ? 2 : 1);
        const int64_t t = r - 1;
        const int64_t a = t >> headShift;
        int64_t h;
        int64_t u;
        if (headGroup == 64) {
            // A complete column covers the M*(G/4) (row, head-group)
            // states. Consecutive core phases are distinct on this ring,
            // so each global four-round group has disjoint dQ writers.
            const int64_t groups = g >> headShift;
            const int64_t z = a + j;
            h = hGroup * (z % groups) + (t & (hGroup - 1));
            u = (z / groups) % m + 1;
        } else {
            h = hGroup * ((a / m) % (g >> headShift)) + (t & (hGroup - 1));
            u = (a + rowStride * j) % m + 1;
        }
        x = h * m + u;
    }

    __aicore__ inline void MapTNDGqaDenseHead()
    {
        currentBaseNum = currentBaseNum * g;
        int64_t deltaN = (delta - 1) / currentBaseNum + 1;
        delta = delta % currentBaseNum;
        delta = delta != 0 ? delta : currentBaseNum;

        int64_t m_new = m * g;
        x = delta % m_new;
        x = x != 0 ? x : m_new;
        y = Ceil<int64_t>(delta, m_new);

        if (colStart == nullptr) {
            RotateTNDGqaDenseColumn(m_new);
        } else if (headGroup > 1) {
            MapTNDGqaHeadGroup();
        } else {
            // 列独占的切点落在列边界上，同一 batch 内各核的 x 相位会完全重合，原来那段
            // Gcd 偏移不再适用。按虚拟列号旋转 x 即可错开：列独占保证同一轮里落在同一
            // batch 的两个核必定处于不同的列，而 y 与 y' 都在 [1, n] 内且 n < m_new。
            x = ((x - 1 + y) % m_new) + 1;
        }

        int64_t N1_id = Ceil<int64_t>(x, m);
        x = x % m;
        x = x != 0 ? x : m;
        coordinateInfo.batchId = batchId;
        coordinateInfo.n2Idx = deltaN;
        coordinateInfo.gIdx = N1_id;
    }

    const __gm__ uint8_t* actualSeqQlenAddr;
    const __gm__ uint8_t* actualSeqKvlenAddr;
    const __gm__ int64_t* prefix;
    int64_t deterMaxRound;
    int64_t b;
    int64_t n2;
    int64_t g;
    int64_t j;
    int64_t r;
    uint8_t flag;
    int64_t step;
    CoordinateInfo& coordinateInfo;
    const __gm__ int64_t* colStart;
    int64_t headGroup;
    int64_t n1;
    int64_t ID;
    int64_t w;
    int64_t batchId;
    int64_t delta;
    int64_t m;
    int64_t n;
    int64_t p;
    int64_t q;
    int64_t actualS1Len;
    int64_t actualS2Len;
    int64_t actualCalcS1Token;
    int64_t actualCalcS2Token;
    int64_t currentBaseNum;
    int64_t x;
    int64_t y;
};

template <const int64_t CUBE_BASEM, const int64_t CUBE_BASEN, const uint8_t DETER_SPARSE_TYPE = DETER_DENSE,
          const bool IS_N_EQUAL = true>
__aicore__ inline void CalTNDDenseIndex(const __gm__ uint8_t* actualSeqQlenAddr,
                                        const __gm__ uint8_t* actualSeqKvlenAddr, const __gm__ int64_t* prefix,
                                        int64_t deterMaxRound, int64_t b, int64_t n2, int64_t g, int64_t j, int64_t r,
                                        uint8_t flag, int64_t step, CoordinateInfo& coordinateInfo,
                                        const __gm__ int64_t* colStart = nullptr, int64_t headGroup = 1)
{
    TNDDenseIndexMapper<CUBE_BASEM, CUBE_BASEN, DETER_SPARSE_TYPE, IS_N_EQUAL> mapper(
        actualSeqQlenAddr, actualSeqKvlenAddr, prefix, deterMaxRound, b, n2, g, j, r, flag, step, coordinateInfo,
        colStart, headGroup);
    mapper.Run();
}

} // namespace commondef

#endif // FLASH_ATTENTION_SCORE_GRAD_DETER_TND_DENSE_H_
