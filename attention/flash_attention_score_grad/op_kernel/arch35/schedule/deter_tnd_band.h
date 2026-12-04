/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef FLASH_ATTENTION_SCORE_GRAD_DETER_TND_BAND_H_
#define FLASH_ATTENTION_SCORE_GRAD_DETER_TND_BAND_H_

#include "deter_dense.h"
#include "deter_tnd_shape.h"
#include "deter_tnd_dense.h"

namespace commondef {
__aicore__ inline int64_t BinarySearch(const __gm__ int64_t* prefix, int64_t b, int64_t rThreshold, int64_t step)
{
    int64_t w = 0;
    while ((w + 1) * step < b && rThreshold > prefix[w + 1]) {
        w += 1;
    }
    return w;
}

class PosWholeBatchMapper {
public:
    __aicore__ inline PosWholeBatchMapper(int64_t m, int64_t n, int64_t p, int64_t q, int64_t a,
                                          CoordinateInfo& coordinateInfo)
        : m(m),
          n(n),
          p(p),
          q(q),
          a(a),
          coordinateInfo(coordinateInfo)
    {}

    __aicore__ inline void Run()
    {
        if (p + q > m) {
            MapWideBandWholeBatch();
        } else {
            MapNarrowBandWholeBatch();
        }
    }

private:
    __aicore__ inline void MapWideBandLeadingTriangle()
    {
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
    }

    __aicore__ inline void MapWideBandTrailingTriangle()
    {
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
                x = x - m + y;
            }
        } else {
            x = a3 - local_round + L3;
            y = L3;
        }
        y = y + L1 + L2;
    }

    __aicore__ inline void MapWideBandWholeBatch()
    {
        L1 = m - p;
        L2 = p + q - m;
        L3 = Min(m - 1, n - q);
        R1 = (p + m - 1) * L1 / NUM_TWO;
        R2 = m * L2;
        R3 = (NUM_TWO * m - 1 - L3) * L3 / NUM_TWO;
        Rm = R1 + R2 + R3;

        if (a <= R1) {
            MapWideBandLeadingTriangle();
        } else if (a <= R1 + R2 && m != 0) {
            int64_t a2 = a - R1;
            y = Ceil<int64_t>(a2, m);
            x = a2 % m;
            if (x == 0) {
                x = m;
            }
            y = y + L1;
        } else {
            MapWideBandTrailingTriangle();
        }
        coordinateInfo.s1Idx = x;
        coordinateInfo.s2Idx = y;
        return;
    }

    __aicore__ inline void MapNarrowBandLeadingTriangle()
    {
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
            } else {
                x = p + y - x;
            }
        } else {
            x = a - local_round;
            y = L1;
        }
    }

    __aicore__ inline void MapNarrowBandTrailingTriangle()
    {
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
                x = x - (p + q - 1) + y;
            }
        } else {
            x = a3 - local_round + L3 + m - (p + q - 1);
            y = L3;
        }
        y = y + L1 + L2;
    }

    __aicore__ inline void MapNarrowBandWholeBatch()
    {
        L1 = q - 1;
        L2 = Min(n - q + 1, m + NUM_TWO - p - q);
        L3 = Max(0, Min(p + n - m - 1, p + q - NUM_TWO));
        R1 = (NUM_TWO * p - NUM_TWO + q) * L1 / NUM_TWO;
        R2 = (p + q - 1) * L2;
        R3 = (p + q - NUM_TWO) * L3 - (L3 * (L3 - 1)) / NUM_TWO;
        Rm = R1 + R2 + R3;
        if (a <= R1) {
            MapNarrowBandLeadingTriangle();
        } else if (a <= R1 + R2) {
            int64_t a2 = a - R1;
            y = Ceil<int64_t>(a2, (p + q - 1));
            x = a2 % (p + q - 1) + (y - 1);
            if (x == y - 1) {
                x = (p + q - 1) + y - 1;
            }
            y = y + L1;
        } else {
            MapNarrowBandTrailingTriangle();
        }
        coordinateInfo.s1Idx = x;
        coordinateInfo.s2Idx = y;
        return;
    }

    int64_t m;
    int64_t n;
    int64_t p;
    int64_t q;
    int64_t a;
    CoordinateInfo& coordinateInfo;
    int64_t L1;
    int64_t L2;
    int64_t L3;
    int64_t R1;
    int64_t R2;
    int64_t R3;
    int64_t Rm;
    int64_t x;
    int64_t y;
};

__aicore__ inline void CalPosWholeBatch(int64_t m, int64_t n, int64_t p, int64_t q, int64_t a,
                                        CoordinateInfo& coordinateInfo)
{
    PosWholeBatchMapper mapper(m, n, p, q, a, coordinateInfo);
    mapper.Run();
}

template <const int64_t CUBE_BASEM, const int64_t CUBE_BASEN>
__aicore__ inline void MapTNDBandFullHeads(const __gm__ uint8_t* actualSeqQlenAddr,
                                           const __gm__ uint8_t* actualSeqKvlenAddr, const __gm__ int64_t* prefix0,
                                           int64_t& b, int64_t N1, int64_t k, int64_t j, int64_t& r, int64_t& step,
                                           CoordinateInfo& coordinateInfo, int64_t N11, int64_t& m, int64_t& n,
                                           int64_t& p, int64_t& q, int64_t& y)
{
    int64_t batch_id = BinarySearch(prefix0, b, r, step);
    int64_t a = r - prefix0[batch_id];
    int64_t round_batch = 0;
    batch_id = batch_id * step - 1;
    int64_t actualCalcS1Token = coordinateInfo.p;
    int64_t actualCalcS2Token = coordinateInfo.q;
    do {
        batch_id++;
        a = a - round_batch * N11;
        GetSeqQlenKvlenByBidx(actualSeqQlenAddr, actualSeqKvlenAddr, batch_id, coordinateInfo.actualS1Len,
                              coordinateInfo.actualS2Len);
        coordinateInfo.s1Outer = (coordinateInfo.actualS1Len + CUBE_BASEM - 1) / CUBE_BASEM;
        coordinateInfo.s2Outer = (coordinateInfo.actualS2Len + CUBE_BASEN - 1) / CUBE_BASEN;
        // 重新计算m、n、p、q
        UpdateMNPQ<CUBE_BASEM, CUBE_BASEN, false, true>(actualCalcS1Token, actualCalcS2Token, coordinateInfo, m, n);
        p = coordinateInfo.p;
        q = coordinateInfo.q;
        round_batch = m * n - (m - p) * (m - p + 1) / NUM_TWO - (n - q) * (n - q + 1) / NUM_TWO;
    } while (batch_id < b && a > round_batch * N11);

    int64_t a0 = a % round_batch;
    a0 = a0 != 0 ? a0 : round_batch;
    CalPosWholeBatch(m, n, p, q, a0, coordinateInfo);
    y = coordinateInfo.s2Idx;
    // 错位
    int64_t w = (a - 1) / round_batch * k + j;
    // b1组，每组k个batch行交错
    coordinateInfo.batchId = batch_id * N1 + w;
}

__aicore__ inline bool TryMapTNDBandTailCoordinate(CoordinateInfo& coordinateInfo, int64_t& m, int64_t& n, int64_t& p,
                                                   int64_t& q, int64_t& x, int64_t& y, int64_t batch_id)
{
    if (p + q <= m) {
        if (n >= m) {
            if (y - q + 1 <= x && x <= p + y - 1) {
                coordinateInfo.batchId = batch_id;
            } else {
                y = AbsCeil((x - (p + y - 1)), (p + q - 1)) * (p + q - 1) + y;
                coordinateInfo.batchId = batch_id;
                coordinateInfo.s1Idx = x;
                coordinateInfo.s2Idx = y;
            }
            return true;
        } else {
            if (x - p + 1 <= y && y <= x + q - 1) {
                coordinateInfo.batchId = batch_id;

            } else {
                x = AbsCeil((y - (q + x - 1)), (p + q - 1)) * (p + q - 1) + x;
                coordinateInfo.batchId = batch_id;
                coordinateInfo.s1Idx = x;
                coordinateInfo.s2Idx = y;
            }
            return true;
        }
    } else {
        if (p + q <= n) {
            if (x - p + 1 <= y && y <= x + q - 1) {
                coordinateInfo.batchId = batch_id;
            } else if (y < x - p + 1 && y + p + q - 1 <= n) {
                coordinateInfo.batchId = batch_id;
                coordinateInfo.s2Idx = y + p + q - 1;
            } else {
                coordinateInfo.batchId = -1;
            }
            return true;
        } else {
            if (x - p + 1 <= y && y <= x + q - 1) {
                coordinateInfo.batchId = batch_id;
                coordinateInfo.s1Idx = x;
                coordinateInfo.s2Idx = y;
                return true;
            }
        }
    }

    return false;
}

template <const int64_t CUBE_BASEM, const int64_t CUBE_BASEN>
__aicore__ inline void CalTNDBandIndex(const __gm__ uint8_t* actualSeqQlenAddr,
                                       const __gm__ uint8_t* actualSeqKvlenAddr, const __gm__ int64_t* prefix0,
                                       const __gm__ int64_t* prefix1, int64_t b, int64_t N1, int64_t k, int64_t j,
                                       int64_t r, int64_t step, CoordinateInfo& coordinateInfo)
{
    int64_t maxRoundIndex = b > DETER_PREFIX_THRESHOLD ? Ceil<int64_t>(b + 1, step) : b + 1;
    int64_t R0 = prefix0[maxRoundIndex];
    int64_t R1 = prefix1[maxRoundIndex];
    int64_t N11 = N1 / k;
    int64_t N12 = N1 % k;

    int64_t m, n, p, q, x, y;
    if (r <= R0) {
        MapTNDBandFullHeads<CUBE_BASEM, CUBE_BASEN>(actualSeqQlenAddr, actualSeqKvlenAddr, prefix0, b, N1, k, j, r,
                                                    step, coordinateInfo, N11, m, n, p, q, y);
        return;
    } else if (R0 < r && r <= R0 + R1) {
        int64_t a = r - R0;
        CalTNDDenseIndex<CUBE_BASEM, CUBE_BASEN, DETER_BAND>(actualSeqQlenAddr, actualSeqKvlenAddr, prefix1, R1, b, N12,
                                                             1, j, a, 0, step, coordinateInfo);
        if (coordinateInfo.batchId < 0) {
            return;
        }
        m = coordinateInfo.m;
        n = coordinateInfo.n;
        p = coordinateInfo.p;
        q = coordinateInfo.q;
        x = coordinateInfo.s1Idx;
        y = coordinateInfo.s2Idx;
        int64_t batch_id = coordinateInfo.batchId;

        int64_t batch_id2 = batch_id % N12;
        batch_id2 = batch_id2 != 0 ? batch_id2 : N12;
        batch_id = (Ceil<int64_t>(batch_id, N12) - 1) * N1 + N11 * k + batch_id2;

        if (TryMapTNDBandTailCoordinate(coordinateInfo, m, n, p, q, x, y, batch_id)) {
            return;
        }
    }
    coordinateInfo.batchId = -1;
    return;
}

__aicore__ inline bool TryMapTNDGqaBandCoordinate(CoordinateInfo& coordinateInfo, int64_t& m, int64_t& n, int64_t& p,
                                                  int64_t& q, int64_t& x, int64_t& y, int64_t batch_id)
{
    if (p + q <= m) {
        if (n > m) {
            if (y - q + 1 <= x && x <= p + y - 1) {
                coordinateInfo.batchId = batch_id;
            } else {
                y = AbsCeil((x - (p + y - 1)), (p + q - 1)) * (p + q - 1) + y;
                coordinateInfo.s1Idx = x;
                coordinateInfo.s2Idx = y;
                coordinateInfo.batchId = batch_id;
            }
            return true;
        } else {
            if (x - p + 1 <= y && y <= x + q - 1) {
                coordinateInfo.batchId = batch_id;

            } else {
                x = AbsCeil((y - (q + x - 1)), (p + q - 1)) * (p + q - 1) + x;
                coordinateInfo.s1Idx = x;
                coordinateInfo.s2Idx = y;
                coordinateInfo.batchId = batch_id;
            }
            return true;
        }
    } else {
        if (p + q <= n) {
            if (x - p + 1 <= y && y <= x + q - 1) {
                coordinateInfo.batchId = batch_id;
            } else if (y < x - p + 1 && y + p + q - 1 <= n) {
                coordinateInfo.s2Idx = y + p + q - 1;
                coordinateInfo.batchId = batch_id;
            } else {
                coordinateInfo.batchId = -1;
            }
            return true;
        } else {
            if (x - p + 1 <= y && y <= x + q - 1) {
                coordinateInfo.s1Idx = x;
                coordinateInfo.s2Idx = y;
                coordinateInfo.batchId = batch_id;
                return true;
            }
        }
    }

    return false;
}

template <const int64_t CUBE_BASEM, const int64_t CUBE_BASEN>
__aicore__ inline void CalTNDGQABandIndex(const __gm__ uint8_t* actualSeqQlenAddr,
                                          const __gm__ uint8_t* actualSeqKvlenAddr, const __gm__ int64_t* prefix0,
                                          const __gm__ int64_t* prefix1, int64_t b, int64_t g, int64_t N2, int64_t k,
                                          int64_t j, int64_t r, int64_t step, CoordinateInfo& coordinateInfo)
{
    int64_t maxRoundIndex = b > DETER_PREFIX_THRESHOLD ? Ceil<int64_t>(b + 1, step) : b + 1;
    int64_t R1 = prefix1[maxRoundIndex];

    int64_t m, n, p, q, x, y;
    if (r <= R1) {
        CalTNDDenseIndex<CUBE_BASEM, CUBE_BASEN, DETER_BAND, false>(actualSeqQlenAddr, actualSeqKvlenAddr, prefix1, R1,
                                                                    b, N2, g, j, r, 0, step, coordinateInfo);

        if (coordinateInfo.batchId < 0) {
            return;
        }
        int64_t batch_id = coordinateInfo.batchId;
        m = coordinateInfo.m;
        n = coordinateInfo.n;
        p = coordinateInfo.p;
        q = coordinateInfo.q;
        x = coordinateInfo.s1Idx;
        y = coordinateInfo.s2Idx;

        if (TryMapTNDGqaBandCoordinate(coordinateInfo, m, n, p, q, x, y, batch_id)) {
            return;
        }
    }
    coordinateInfo.batchId = -1;
    return;
}

} // namespace commondef

#endif // FLASH_ATTENTION_SCORE_GRAD_DETER_TND_BAND_H_
