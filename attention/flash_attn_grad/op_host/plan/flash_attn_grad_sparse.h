/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef FLASH_ATTN_GRAD_SPARSE_H_
#define FLASH_ATTN_GRAD_SPARSE_H_

#include <algorithm>
#include <cstdint>
#include <limits>

#include "../info/flash_attn_grad_tiling_info.h"
#include "flash_attn_grad_block_outer.h"

namespace optiling {

// SparseType: 0=DENSE, 1=CASUAL, 2=BAND.
constexpr int64_t FAG_SPARSE_DENSE = 0;
constexpr int64_t FAG_SPARSE_CASUAL = 1;
constexpr int64_t FAG_CUBE_BASE = 128;
constexpr int64_t FAG_WIN_INF = static_cast<int64_t>(std::numeric_limits<int32_t>::max());

inline void FagCorrectSparseTokens(int64_t maskMode, int64_t winLeft, int64_t winRight, int64_t s1, int64_t s2,
                                   int64_t& s1Token, int64_t& s2Token)
{
    // ProcessTokensInfo (non-TND): causal tokens then right-down pad correction.
    // mask_mode=4 的 -1 是正无穷（与正向 flash_attn 同口径）。
    if (maskMode == MASK_MODE_CAUSAL) {
        s1Token = FAG_WIN_INF;
        s2Token = 0;
    } else if (maskMode == MASK_MODE_WINDOW) {
        s1Token = (winLeft == -1) ? FAG_WIN_INF : winLeft;
        s2Token = (winRight == -1) ? FAG_WIN_INF : winRight;
    } else {
        s1Token = static_cast<int64_t>(std::numeric_limits<int32_t>::max());
        s2Token = static_cast<int64_t>(std::numeric_limits<int32_t>::max());
        return;
    }
    s1Token = s1Token + s1 - s2;
    s2Token = s2Token - s1 + s2;
}

inline int64_t FagDecideSparseType(int64_t maskMode, int64_t s1, int64_t s2, int64_t s1Token, int64_t s2Token)
{
    // GetSparseType non-TND. Mode 3/4 only; no ALL_MASK / NO_MASK / TND.
    if (maskMode != MASK_MODE_CAUSAL && maskMode != MASK_MODE_WINDOW) {
        return FAG_SPARSE_DENSE;
    }
    const bool casualCondition =
        (maskMode == MASK_MODE_CAUSAL && s1 <= s2) || (maskMode == MASK_MODE_WINDOW && s1Token >= s1 && s2Token == 0);
    if (casualCondition) {
        return FAG_SPARSE_CASUAL;
    }
    return FAG_SPARSE_TYPE_BAND;
}

// 空 s2 列或从未被覆盖的 s1 行。
// Host ORs the two; kernel pre zeros all three out tensors.
inline bool FagBn2HasInvalidOuter(int64_t s1, int64_t s2, int64_t s1Token, int64_t s2Token, bool isArch92)
{
    int64_t s1Outer = 0;
    int64_t s2Outer = 0;
    FagS1S2Outer(isArch92, s1, s2, s1Outer, s2Outer);
    if (s1Outer <= 0 || s2Outer <= 0) {
        return false;
    }
    constexpr int64_t kMaxOuter = 16;
    if (s1Outer > kMaxOuter || s2Outer > kMaxOuter) {
        return true;
    }
    int64_t s1CvInner = FagCvInner(s1, FagS1Inner(isArch92), FagS1CvRatio(isArch92));
    int64_t cvS2Inner = FagCvInner(s2, FagS2Inner(isArch92), FagS2CvRatio(isArch92));
    int64_t s2CvTail = s2 - (s2Outer - 1) * cvS2Inner;
    if (s2CvTail <= 0) {
        s2CvTail = cvS2Inner;
    }
    bool s1Seen[kMaxOuter] = {};
    bool invalidCol = false;
    for (int64_t i = 0; i < s2Outer; ++i) {
        int64_t leftIntersectionPoint = std::max(int64_t(0), cvS2Inner * i - s2Token);
        int64_t beginIdx = 0;
        if (leftIntersectionPoint > s1) {
            beginIdx = (s1 + s1CvInner - 1) / s1CvInner;
        } else {
            beginIdx = leftIntersectionPoint / s1CvInner;
        }
        int64_t cvBlockTail = (i == s2Outer - 1) ? s2CvTail : cvS2Inner;
        int64_t endIdx =
            (std::min(std::max(int64_t(0), cvS2Inner * i + cvBlockTail + s1Token), s1) + s1CvInner - 1) / s1CvInner;
        if (beginIdx >= endIdx) {
            invalidCol = true;
        }
        for (int64_t j = 0; j < s1Outer; ++j) {
            if (j >= beginIdx && j < endIdx) {
                s1Seen[j] = true;
            }
        }
    }
    for (int64_t j = 0; j < s1Outer; ++j) {
        if (!s1Seen[j]) {
            return true;
        }
    }
    return invalidCol;
}

inline int64_t FagGetTotalPerBatchNum(int64_t s1, int64_t s2, int64_t s1Outer, int64_t s2Outer, int64_t sparseType,
                                      int64_t maskMode, int64_t s1Token, int64_t s2Token)
{
    if (sparseType == FAG_SPARSE_DENSE) {
        return s1Outer * s2Outer;
    }
    if (sparseType == FAG_SPARSE_CASUAL) {
        if (s1 < s2) {
            if (maskMode == MASK_MODE_CAUSAL) {
                return ((((s2Outer << 1) - s1Outer + 1) * s1Outer) >> 1) + (s1Outer - 1);
            }
            return (((s1Outer << 1) - s1Outer + 1) * s1Outer) >> 1;
        }
        return (((s1Outer << 1) - s2Outer + 1) * s2Outer) >> 1;
    }
    int64_t p = FagCeilDiv(s1Token, FAG_CUBE_BASE);
    int64_t q = FagCeilDiv(s2Token, FAG_CUBE_BASE);
    // 将窗口的有效块跨度限制在实际 outer 范围内。
    if (s1Outer > 0 && p > s1Outer - 1) {
        p = s1Outer - 1;
    }
    if (s2Outer > 0 && q > s2Outer - 1) {
        q = s2Outer - 1;
    }
    int64_t total = 0;
    for (int64_t s2oIdx = 0; s2oIdx < s2Outer; ++s2oIdx) {
        int64_t xMin = (s2oIdx - q) > 0 ? (s2oIdx - q) : 0;
        int64_t xMax = (s1Outer - 1) > (s2oIdx + p) ? (s2oIdx + p) : (s1Outer - 1);
        int64_t length = (xMax >= xMin) ? (xMax - xMin + 1) : 0;
        if (length > 0) {
            total += length;
        }
    }
    return total;
}

// arch92: AscendC GetTotalPerBatchNum walks S1 rows with corrected tokens and
// the 256x128 tile; keep the same count so swizzle's per-head block stride is
// consistent with the kernel decoder.
inline int64_t FagGetTotalPerBatchNumArch92(int64_t s1, int64_t s2, int64_t s1Outer, int64_t s2Outer,
                                            int64_t sparseType, int64_t s1Token, int64_t s2Token)
{
    if (sparseType == FAG_SPARSE_TYPE_DENSE) {
        return s1Outer * s2Outer;
    }
    const int64_t s1Template = FagS1Inner(true);
    const int64_t s2Template = FagS2Inner(true);
    int64_t total = 0;
    for (int64_t i = 0; i < s1Outer; ++i) {
        int64_t s2SparseLeft = std::max(s1Template * i - s1Token, int64_t{0});
        int64_t s2SparseRight = std::min(std::min(s1Template * (i + 1), s1) + s2Token, s2);
        if (s2SparseRight <= s2SparseLeft) {
            continue;
        }
        int64_t jBegin = s2SparseLeft / s2Template;
        int64_t jEnd = (s2SparseRight - 1) / s2Template;
        if (jBegin < 0) {
            jBegin = 0;
        }
        if (jEnd >= s2Outer) {
            jEnd = s2Outer - 1;
        }
        if (jEnd >= jBegin) {
            total += (jEnd - jBegin + 1);
        }
    }
    return total;
}

inline void FagFillSparseInfo(FagParsedInfo& info)
{
    FagCorrectSparseTokens(info.maskMode, info.winLeft, info.winRight, info.s1, info.s2, info.s1Token, info.s2Token);
    info.sparseType = FagDecideSparseType(info.maskMode, info.s1, info.s2, info.s1Token, info.s2Token);
    int64_t s1Outer = 0;
    int64_t s2Outer = 0;
    FagS1S2Outer(info.isArch92, info.s1, info.s2, s1Outer, s2Outer);
    if (info.isArch92) {
        info.totalPerBatchNum = FagGetTotalPerBatchNumArch92(info.s1, info.s2, s1Outer, s2Outer, info.sparseType,
                                                             info.s1Token, info.s2Token);
    } else {
        info.totalPerBatchNum = FagGetTotalPerBatchNum(info.s1, info.s2, s1Outer, s2Outer, info.sparseType,
                                                       info.maskMode, info.s1Token, info.s2Token);
    }
    info.validPerBatchNum = info.totalPerBatchNum;
    if (info.totalPerBatchNum <= 0) {
        info.totalPerBatchNum = s1Outer * s2Outer;
    }
}

} // namespace optiling

#endif // FLASH_ATTN_GRAD_SPARSE_H_
