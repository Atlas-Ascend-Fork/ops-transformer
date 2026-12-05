/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef FLASH_ATTENTION_SCORE_GRAD_DETER_TND_CAUSAL_H_
#define FLASH_ATTENTION_SCORE_GRAD_DETER_TND_CAUSAL_H_

#include "deter_dense.h"
#include "deter_tnd_shape.h"
#include "deter_tnd_dense.h"

namespace commondef {
__aicore__ inline void CalCausalPosWholeBatch(int64_t m, int64_t n, int64_t a, CoordinateInfo& coordinateInfo)
{
    int64_t n1 = n / NUM_TWO * NUM_TWO;
    int64_t L = NUM_TWO * m - n1 + 1;
    int64_t rm_local = (n1 * L) / NUM_TWO;
    int64_t x, y;
    if (a <= rm_local) {
        y = Ceil<int64_t>(a, L);
        int64_t r1 = a % L;
        r1 = r1 != 0 ? r1 : L;
        x = r1 + y - 1;
        if (x > m) {
            x = NUM_TWO * m + 1 - x;
            y = n1 + 1 - y;
        }
    } else {
        int64_t a1 = a - rm_local;
        y = n;
        x = a1 - 1 + y;
    }
    coordinateInfo.s1Idx = x;
    coordinateInfo.s2Idx = y;
    return;
}

__aicore__ inline void UpdataCausalMN(CoordinateInfo& coordinateInfo, int64_t& m, int64_t& n)
{
    coordinateInfo.s1Outer = m;
    coordinateInfo.s2Outer = n;
    n = m < n ? m : n;
}

template <const int64_t CUBE_BASEM, const int64_t CUBE_BASEN>
class TNDCausalIndexMapper {
public:
    __aicore__ inline TNDCausalIndexMapper(const __gm__ uint8_t* actualSeqQlenAddr,
                                           const __gm__ uint8_t* actualSeqKvlenAddr, const __gm__ int64_t* prefix0,
                                           const __gm__ int64_t* prefix1, const __gm__ int64_t* prefix2, int64_t b,
                                           int64_t N1, int64_t k, int64_t j, int64_t r, int64_t step,
                                           CoordinateInfo& coordinateInfo)
        : actualSeqQlenAddr(actualSeqQlenAddr),
          actualSeqKvlenAddr(actualSeqKvlenAddr),
          prefix0(prefix0),
          prefix1(prefix1),
          prefix2(prefix2),
          b(b),
          N1(N1),
          k(k),
          j(j),
          r(r),
          step(step),
          coordinateInfo(coordinateInfo)
    {}

    __aicore__ inline void Run()
    {
        int64_t maxRoundIndex = b > DETER_PREFIX_THRESHOLD ? Ceil<int64_t>(b + 1, step) : b + 1;
        N10 = N1 / k;
        N11 = N1 % k / NUM_TWO;
        R01 = prefix0[maxRoundIndex];
        R02 = prefix0[maxRoundIndex + 1];
        R0 = R01 + R02;
        R1 = prefix1[maxRoundIndex];
        int64_t R2 = prefix2[maxRoundIndex];
        coordinateInfo.batchId = -1;
        if (r <= R01) {
            MapTNDCausalFullHeads();
            return;
        } else if (r > R01 && r <= R0) {
            MapTNDCausalPairedHeads();
            return;
        } else if (R0 < r && r <= R0 + R1) {
            MapTNDCausalOddHead();
            return;
        } else {
            int64_t a = r - R1 - R0;
            CalTNDDenseIndex<CUBE_BASEM, CUBE_BASEN, DETER_CAUSAL>(actualSeqQlenAddr, actualSeqKvlenAddr, prefix2, R2,
                                                                   b, 1, 1, j, a, NUM_TWO, step, coordinateInfo);
            if (coordinateInfo.batchId < 0) {
                return;
            }
            int64_t m{coordinateInfo.s1Outer}, n{coordinateInfo.s2Outer};
            n = m < n ? m : n;
            coordinateInfo.s1Idx += n / NUM_TWO;

            coordinateInfo.batchId = coordinateInfo.batchId * N1;
            coordinateInfo.s1Idx = coordinateInfo.s1Idx;
            return;
        }
    }

private:
    __aicore__ inline void MapTNDCausalFullHeads()
    {
        int64_t a_judge = Ceil<int64_t>(r * NUM_TWO, N10);
        int64_t w = 0;
        while ((w + 1) * step < b && a_judge > prefix0[w + 1]) {
            w += 1;
        }
        int64_t batch_id = w * step;
        int64_t a = r - prefix0[w] * N10 / NUM_TWO;

        if (batch_id >= b) {
            return;
        }

        int64_t actualS1Len, actualS2Len, m, n;
        int64_t round_batch;

        GetSeqQlenKvlenByBidx(actualSeqQlenAddr, actualSeqKvlenAddr, batch_id, actualS1Len, actualS2Len);
        m = (actualS1Len + CUBE_BASEM - 1) / CUBE_BASEM;
        n = (actualS2Len + CUBE_BASEN - 1) / CUBE_BASEN;
        UpdataCausalMN(coordinateInfo, m, n);
        round_batch = (NUM_TWO * m - n + 1) * n / NUM_TWO;

        while (a > round_batch * N10) {
            batch_id += 1;
            if (batch_id >= b) {
                return;
            }
            GetSeqQlenKvlenByBidx(actualSeqQlenAddr, actualSeqKvlenAddr, batch_id, actualS1Len, actualS2Len);
            m = (actualS1Len + CUBE_BASEM - 1) / CUBE_BASEM;
            n = (actualS2Len + CUBE_BASEN - 1) / CUBE_BASEN;
            UpdataCausalMN(coordinateInfo, m, n);
            a = a - round_batch * N10;
            round_batch = (NUM_TWO * m - n + 1) * n / NUM_TWO;
        }

        int64_t a0 = a % round_batch;
        a0 = a0 != 0 ? a0 : round_batch;
        CalCausalPosWholeBatch(m, n, a0, coordinateInfo);
        int64_t x = coordinateInfo.s1Idx;
        int64_t y = coordinateInfo.s2Idx;

        w = (a - 1) / round_batch * k + j;
        // b1组，每组k个batch行交错
        w = ((w - 1) / k) * k + ((y - 1 + (w - 1)) % k) + 1;
        batch_id = batch_id * N1 + w;
        coordinateInfo.batchId = batch_id;
        coordinateInfo.actualS1Len = actualS1Len;
        coordinateInfo.actualS2Len = actualS2Len;
    }

    __aicore__ inline void MapTNDCausalPairedHeads()
    {
        int64_t a = r - R01;
        CalTNDDenseIndex<CUBE_BASEM, CUBE_BASEN, DETER_CAUSAL>(actualSeqQlenAddr, actualSeqKvlenAddr, prefix0, R02, b,
                                                               N11, 1, j, a, 0, step, coordinateInfo);
        if (coordinateInfo.batchId < 0) {
            return;
        }
        int64_t m{coordinateInfo.s1Outer}, n{coordinateInfo.s2Outer}, x{coordinateInfo.s1Idx}, y{coordinateInfo.s2Idx};
        n = m < n ? m : n;
        int64_t batch_id1 = Ceil<int64_t>(coordinateInfo.batchId, N11);
        int64_t batch_id2 = coordinateInfo.batchId % N11;
        batch_id2 = batch_id2 != 0 ? batch_id2 : N11;
        int64_t x_new;
        if (x >= y + m - n + 1) {
            x_new = x - (m - n + 1);
            batch_id2 = NUM_TWO * batch_id2 - 1;
        } else {
            x_new = m + 1 - x;
            y = n + 1 - y;
            batch_id2 = NUM_TWO * batch_id2;
        }
        coordinateInfo.batchId = (batch_id1 - 1) * N1 + N10 * k + batch_id2;
        coordinateInfo.s1Idx = x_new;
        coordinateInfo.s2Idx = y;
    }

    __aicore__ inline void MapTNDCausalOddHead()
    {
        int64_t a = r - R0;
        CalTNDDenseIndex<CUBE_BASEM, CUBE_BASEN, DETER_CAUSAL>(actualSeqQlenAddr, actualSeqKvlenAddr, prefix1, R1, b, 1,
                                                               1, j, a, 1, step, coordinateInfo);
        if (coordinateInfo.batchId < 0) {
            return;
        }
        int64_t m{coordinateInfo.s1Outer}, n{coordinateInfo.s2Outer}, x{coordinateInfo.s1Idx}, y{coordinateInfo.s2Idx};
        n = m < n ? m : n;
        int64_t x_new;
        if (x >= y + m - n + 1) {
            x_new = x - (m - n + 1);
        } else {
            x_new = m + 1 - x;
            y = n + 1 - y;
        }
        coordinateInfo.batchId = coordinateInfo.batchId * N1;
        coordinateInfo.s1Idx = x_new;
        coordinateInfo.s2Idx = y;
    }

    const __gm__ uint8_t* actualSeqQlenAddr;
    const __gm__ uint8_t* actualSeqKvlenAddr;
    const __gm__ int64_t* prefix0;
    const __gm__ int64_t* prefix1;
    const __gm__ int64_t* prefix2;
    int64_t b;
    int64_t N1;
    int64_t k;
    int64_t j;
    int64_t r;
    int64_t step;
    CoordinateInfo& coordinateInfo;
    int64_t N10;
    int64_t N11;
    int64_t R01;
    int64_t R02;
    int64_t R0;
    int64_t R1;
};

template <const int64_t CUBE_BASEM, const int64_t CUBE_BASEN>
__aicore__ inline void CalTNDCausalIndex(const __gm__ uint8_t* actualSeqQlenAddr,
                                         const __gm__ uint8_t* actualSeqKvlenAddr, const __gm__ int64_t* prefix0,
                                         const __gm__ int64_t* prefix1, const __gm__ int64_t* prefix2, int64_t b,
                                         int64_t N1, int64_t k, int64_t j, int64_t r, int64_t step,
                                         CoordinateInfo& coordinateInfo)
{
    TNDCausalIndexMapper<CUBE_BASEM, CUBE_BASEN> mapper(actualSeqQlenAddr, actualSeqKvlenAddr, prefix0, prefix1,
                                                        prefix2, b, N1, k, j, r, step, coordinateInfo);
    mapper.Run();
}

template <const int64_t CUBE_BASEM, const int64_t CUBE_BASEN>
class TNDGQACausalIndexMapper {
public:
    __aicore__ inline TNDGQACausalIndexMapper(const __gm__ uint8_t* actualSeqQlenAddr,
                                              const __gm__ uint8_t* actualSeqKvlenAddr, const __gm__ int64_t* prefix0,
                                              const __gm__ int64_t* prefix1, const __gm__ int64_t* prefix2, int64_t b,
                                              int64_t g, int64_t N2, int64_t k, int64_t j, int64_t r, int64_t step,
                                              bool coreDivide, CoordinateInfo& coordinateInfo,
                                              const __gm__ int64_t* colStart, int64_t headGroup)
        : actualSeqQlenAddr(actualSeqQlenAddr),
          actualSeqKvlenAddr(actualSeqKvlenAddr),
          prefix0(prefix0),
          prefix1(prefix1),
          prefix2(prefix2),
          b(b),
          g(g),
          N2(N2),
          k(k),
          j(j),
          r(r),
          step(step),
          coreDivide(coreDivide),
          coordinateInfo(coordinateInfo),
          colStart(colStart),
          headGroup(headGroup)
    {}

    __aicore__ inline void Run()
    {
        int64_t maxRoundIndex = b > DETER_PREFIX_THRESHOLD ? Ceil<int64_t>(b + 1, step) : b + 1;
        N2_1 = N2 / NUM_TWO;
        R0 = prefix0[maxRoundIndex];
        R1 = prefix1[maxRoundIndex];
        int64_t R2 = prefix2[maxRoundIndex];

        coordinateInfo.batchId = -1;
        isFlag0 = false;
        isFlag1 = false;
        isFlag2 = false;
        int64_t k2 = Ceil<int64_t>(k, N2);
        k1 = k - k2;
        curRoundId = 0;
        curCoreId = j;
        SelectTNDGqaCausalRound();

        if (isFlag0) {
            MapTNDGqaCausalPairedHeads();
            return;
        } else if (isFlag1) {
            MapTNDGqaCausalOddHead();
            return;
        } else if (isFlag2) {
            int64_t a = r - R1 - R0;
            CalTNDDenseIndex<CUBE_BASEM, CUBE_BASEN, DETER_CAUSAL, false>(actualSeqQlenAddr, actualSeqKvlenAddr,
                                                                          prefix2, R2, b, 1, g, curCoreId, curRoundId,
                                                                          NUM_TWO, step, coordinateInfo);
            if (coordinateInfo.batchId < 0) {
                return;
            }
            int64_t m{coordinateInfo.s1Outer}, n{coordinateInfo.s2Outer};
            n = m < n ? m : n;
            coordinateInfo.s1Idx += n / NUM_TWO;

            coordinateInfo.n2Idx = N2;
            coordinateInfo.s1Idx = coordinateInfo.s1Idx;
            return;
        } else {
            coordinateInfo.batchId = -1;
        }
    }

private:
    __aicore__ inline void SelectTNDGqaCausalRound()
    {
        if ((!coreDivide || (1 <= j && j <= k1)) && r <= R0) {
            isFlag0 = true;
            curRoundId = r;
        } else if (((!coreDivide && R0 < r && r <= R0 + R1) || (coreDivide && k1 < j && j <= k && r <= R1))) {
            isFlag1 = true;
            curRoundId = coreDivide ? r : r - R0;
            curCoreId = coreDivide ? j - k1 : j;
        } else if (!coreDivide || (k1 < j && j <= k)) {
            isFlag2 = true;
            curRoundId = coreDivide ? r - R1 : r - R0 - R1;
            curCoreId = coreDivide ? j - k1 : j;
        }
    }

    __aicore__ inline void MapTNDGqaCausalPairedHeads()
    {
        // 列独占只覆盖 N2 为偶数的场景，此时 flag1 / flag2 为空，切点数组只在 flag0 生效
        CalTNDDenseIndex<CUBE_BASEM, CUBE_BASEN, DETER_CAUSAL, false>(actualSeqQlenAddr, actualSeqKvlenAddr, prefix0,
                                                                      R0, b, N2_1, g, j, curRoundId, 0, step,
                                                                      coordinateInfo, colStart, headGroup);
        if (coordinateInfo.batchId < 0) {
            return;
        }
        int64_t m{coordinateInfo.s1Outer}, n{coordinateInfo.s2Outer}, x{coordinateInfo.s1Idx}, y{coordinateInfo.s2Idx};
        n = m < n ? m : n;
        int64_t x_new;
        if (x >= y + m - n + 1) {
            x_new = x - (m - n + 1);
            coordinateInfo.n2Idx = NUM_TWO * coordinateInfo.n2Idx - 1;
        } else {
            x_new = m + 1 - x;
            y = n + 1 - y;
            coordinateInfo.n2Idx = NUM_TWO * coordinateInfo.n2Idx;
        }
        coordinateInfo.s1Idx = x_new;
        coordinateInfo.s2Idx = y;
    }

    __aicore__ inline void MapTNDGqaCausalOddHead()
    {
        CalTNDDenseIndex<CUBE_BASEM, CUBE_BASEN, DETER_CAUSAL, false>(actualSeqQlenAddr, actualSeqKvlenAddr, prefix1,
                                                                      R1, b, 1, g, curCoreId, curRoundId, 1, step,
                                                                      coordinateInfo);
        if (coordinateInfo.batchId < 0) {
            return;
        }
        int64_t x_new;
        int64_t m{coordinateInfo.s1Outer}, n{coordinateInfo.s2Outer}, x{coordinateInfo.s1Idx}, y{coordinateInfo.s2Idx};
        n = m < n ? m : n;
        if (x >= y + m - n + 1) {
            x_new = x - (m - n + 1);
        } else {
            x_new = m + 1 - x;
            y = n + 1 - y;
        }
        coordinateInfo.n2Idx = N2;
        coordinateInfo.s1Idx = x_new;
        coordinateInfo.s2Idx = y;
    }

    const __gm__ uint8_t* actualSeqQlenAddr;
    const __gm__ uint8_t* actualSeqKvlenAddr;
    const __gm__ int64_t* prefix0;
    const __gm__ int64_t* prefix1;
    const __gm__ int64_t* prefix2;
    int64_t b;
    int64_t g;
    int64_t N2;
    int64_t k;
    int64_t j;
    int64_t r;
    int64_t step;
    bool coreDivide;
    CoordinateInfo& coordinateInfo;
    const __gm__ int64_t* colStart;
    int64_t headGroup;
    int64_t N2_1;
    int64_t R0;
    int64_t R1;
    bool isFlag0;
    bool isFlag1;
    bool isFlag2;
    int64_t k1;
    int64_t curRoundId;
    int64_t curCoreId;
};

template <const int64_t CUBE_BASEM, const int64_t CUBE_BASEN>
__aicore__ inline void CalTNDGQACausalIndex(const __gm__ uint8_t* actualSeqQlenAddr,
                                            const __gm__ uint8_t* actualSeqKvlenAddr, const __gm__ int64_t* prefix0,
                                            const __gm__ int64_t* prefix1, const __gm__ int64_t* prefix2, int64_t b,
                                            int64_t g, int64_t N2, int64_t k, int64_t j, int64_t r, int64_t step,
                                            bool coreDivide, CoordinateInfo& coordinateInfo,
                                            const __gm__ int64_t* colStart = nullptr, int64_t headGroup = 1)
{
    TNDGQACausalIndexMapper<CUBE_BASEM, CUBE_BASEN> mapper(actualSeqQlenAddr, actualSeqKvlenAddr, prefix0, prefix1,
                                                           prefix2, b, g, N2, k, j, r, step, coreDivide, coordinateInfo,
                                                           colStart, headGroup);
    mapper.Run();
}

} // namespace commondef

#endif // FLASH_ATTENTION_SCORE_GRAD_DETER_TND_CAUSAL_H_
