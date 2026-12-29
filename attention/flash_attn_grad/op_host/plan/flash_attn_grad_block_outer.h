/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef FLASH_ATTN_GRAD_BLOCK_OUTER_H_
#define FLASH_ATTN_GRAD_BLOCK_OUTER_H_

#include <algorithm>
#include <cstdint>

#include "../info/flash_attn_grad_tiling_info.h"

namespace optiling {

// Must match flash_attn_grad_metadata_split.h InitFagBaseDims.
constexpr int64_t FAG_S1_INNER = 64;
constexpr int64_t FAG_S2_INNER = 128;
constexpr int64_t FAG_HOST_S1CV_RATIO_DEFAULT = 2;
constexpr int64_t FAG_HOST_S2CV_RATIO_DEFAULT = 1;
constexpr uint32_t FAG_AICV_RATIO_DEFAULT = 2;
// arch92
constexpr int64_t FAG_S1_INNER_ARCH92 = 256;
constexpr int64_t FAG_S2_INNER_ARCH92 = 128;
constexpr int64_t FAG_CV_RATIO_DEFAULT_ARCH92 = 1;

inline int64_t FagCeilDiv(int64_t a, int64_t b)
{
    return (b == 0) ? 0 : (a + b - 1) / b;
}

inline int64_t FagCvInner(int64_t seq, int64_t inner, int64_t ratio)
{
    if (seq == 0) {
        return 1;
    }
    return (inner * ratio > seq) ? seq : inner * ratio;
}

inline int64_t FagS1Inner(bool isArch92)
{
    return isArch92 ? FAG_S1_INNER_ARCH92 : FAG_S1_INNER;
}

inline int64_t FagS2Inner(bool isArch92)
{
    return isArch92 ? FAG_S2_INNER_ARCH92 : FAG_S2_INNER;
}

inline int64_t FagS1CvRatio(bool isArch92)
{
    return isArch92 ? FAG_CV_RATIO_DEFAULT_ARCH92 : FAG_HOST_S1CV_RATIO_DEFAULT;
}

inline int64_t FagS2CvRatio(bool isArch92)
{
    return isArch92 ? FAG_CV_RATIO_DEFAULT_ARCH92 : FAG_HOST_S2CV_RATIO_DEFAULT;
}

inline uint32_t FagAicvRatio(bool isArch92)
{
    return isArch92 ? FAG_CV_RATIO_DEFAULT_ARCH92 : FAG_AICV_RATIO_DEFAULT;
}

inline void FagS1S2Outer(bool isArch92, int64_t s1, int64_t s2, int64_t& s1Outer, int64_t& s2Outer)
{
    int64_t s1CvInner = FagCvInner(s1, FagS1Inner(isArch92), FagS1CvRatio(isArch92));
    int64_t s2CvInner = FagCvInner(s2, FagS2Inner(isArch92), FagS2CvRatio(isArch92));
    s1Outer = (s1 == 0) ? 0 : FagCeilDiv(s1, s1CvInner);
    s2Outer = (s2 == 0) ? 0 : FagCeilDiv(s2, s2CvInner);
}

// ceil(fused / ceil(fused / aicNum)) == actual used cube cores.
// Same identity as DoFagDenseSplit / DoFagBn2DenseSplit.
inline int64_t FagDenseBlockOuter(int64_t fusedOuter, int64_t aicNum)
{
    if (fusedOuter <= 0 || aicNum <= 0) {
        return 0;
    }
    int64_t blockFactor = FagCeilDiv(fusedOuter, aicNum);
    return FagCeilDiv(fusedOuter, blockFactor);
}

// BN2: fusedOuter = b*n2*g (blockOuter counted on BN, not S tiles).
// BN2S2 dense: fusedOuter = b*n2*g*s2Outer (BN*S2 切核，S1 核内串行).
// BN2GS1S2 dense: fusedOuter = b*n2*g*s1Outer*s2Outer.

inline int64_t FagHostNonTndUsedCores(const FagParsedInfo& info, const FagKernelPlan& kernel, int64_t s1Outer,
                                      int64_t s2Outer, int64_t aicNum)
{
    if (aicNum <= 0) {
        return 1;
    }
    const int64_t bn = info.b * info.n2 * info.g;
    const int64_t validCount = info.validPerBatchNum;
    int64_t used = 0;
    if (kernel.tmpl == TMPL_BN2 && kernel.isBn2MultiBlk == 1) {
        used = (validCount > 0) ? FagDenseBlockOuter(bn, aicNum) : 0;
    } else {
        const bool dense = (info.maskMode == MASK_MODE_NO_MASK);
        const int64_t fused = dense ? info.b * info.n1 * s1Outer * s2Outer : bn * validCount;
        used = FagDenseBlockOuter(fused, aicNum);
    }
    if (used <= 0) {
        return 1;
    }
    return std::max<int64_t>(1, std::min<int64_t>(used, aicNum));
}

inline int64_t FagUsedCubeCores(int64_t tmpl, int64_t b, int64_t n2, int64_t g, int64_t s1Outer, int64_t s2Outer,
                                int64_t aicNum)
{
    int64_t fusedOuter = 0;
    switch (tmpl) {
        case TMPL_BN2GS1S2:
            fusedOuter = b * n2 * g * s1Outer * s2Outer;
            break;
        case TMPL_BN2:
            fusedOuter = b * n2 * g;
            break;
        case TMPL_BN2S2:
            // 真值口径（与 DoFagBn2s2DenseSplit 同式）：fusedOuter = b*n2*g*s2Outer。
            // metadata 切不满回退 GS 的风险由路由饱和门兜住（Feasible_Bn2S2 要求
            // usedCubes >= aicNum 才选 BN2S2），定长场景铺满整片时本公式即 aicNum；
            // sparse / TND / seqused 等不饱和场景在 schedule 侧一律全片启动。
            fusedOuter = b * n2 * g * s2Outer;
            break;
        default:
            break;
    }
    int64_t blockOuter = FagDenseBlockOuter(fusedOuter, aicNum);
    if (blockOuter <= 0) {
        return 1;
    }
    return std::min(blockOuter, aicNum);
}

} // namespace optiling

#endif // FLASH_ATTN_GRAD_BLOCK_OUTER_H_
