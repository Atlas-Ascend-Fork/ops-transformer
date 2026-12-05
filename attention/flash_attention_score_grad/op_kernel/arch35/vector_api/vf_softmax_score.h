/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef VF_SOFTMAX_SCORE_H_
#define VF_SOFTMAX_SCORE_H_

#include "vf_common_utils.h"

namespace AscendC {
#ifndef __CCE_KT_TEST__
using namespace Reg;

template <typename T>
struct TensorPseRegs {
    RegTensor<T> packed, even, odd;
    RegTensor<float> bias;
};

struct NormalizedScoreRegs {
    RegTensor<float> delta, expValue, probability, selected;
    MaskReg cmp;
};

template <typename T, bool useDataCopy>
__simd_callee__ inline void LoadTensorPse(RegTensor<T>& value, uint64_t& address, uint32_t stride)
{
    if constexpr (useDataCopy) {
        DataCopy<T, Reg::PostLiteral::POST_MODE_UPDATE>(value, ((__ubuf__ T*&)address), stride);
    } else {
        LoadAlign<T, Reg::PostLiteral::POST_MODE_UPDATE>(value, ((__ubuf__ T*&)address), stride);
    }
}

template <typename T, bool hasPse, bool useDataCopy = false>
__simd_callee__ inline void AddTensorPse(TensorPseRegs<T>& pse, RegTensor<float>& score, uint64_t& address,
                                         uint32_t stride, MaskReg& castMask, MaskReg& scoreMask)
{
    if constexpr (hasPse && (IsSameType<T, half>::value || IsSameType<T, bfloat16_t>::value)) {
        LoadTensorPse<T, useDataCopy>(pse.packed, address, stride);
        Interleave(pse.even, pse.odd, pse.packed, pse.packed);
        Cast<float, T, castTraitB162B32Even>(pse.bias, pse.even, castMask);
        Add(score, score, pse.bias, scoreMask);
    } else if constexpr (hasPse && IsSameType<T, float>::value) {
        LoadTensorPse<T, useDataCopy>(pse.bias, address, stride);
        Add(score, score, pse.bias, scoreMask);
    }
}

template <bool hasAtten, uint32_t stride>
__simd_callee__ inline void StoreNormalizedScore(NormalizedScoreRegs& regs, RegTensor<float>& score,
                                                 RegTensor<float>& minimum, RegTensor<float>& maximum,
                                                 RegTensor<float>& sum, uint64_t& maskAddress, uint64_t& dstAddress,
                                                 MaskReg& scoreMask, MaskReg& storeMask)
{
    if constexpr (hasAtten) {
        LoadAlign<uint32_t, Reg::PostLiteral::POST_MODE_UPDATE, Reg::MaskDist::DIST_DS>(
            regs.cmp, (__ubuf__ uint32_t*&)maskAddress, stride);
        Select(regs.selected, minimum, score, regs.cmp);
        Sub(regs.delta, regs.selected, maximum, scoreMask);
    } else {
        Sub(regs.delta, score, maximum, scoreMask);
    }
    Exp(regs.expValue, regs.delta, scoreMask);
    Div(regs.probability, regs.expValue, sum, scoreMask);
    StoreAlign<float, Reg::PostLiteral::POST_MODE_UPDATE, Reg::StoreDist::DIST_NORM_B32>(
        ((__ubuf__ float*&)dstAddress), regs.probability, stride, storeMask);
}
#endif
} // namespace AscendC

#endif // VF_SOFTMAX_SCORE_H_
