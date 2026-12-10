/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CRA_LFD_VF_OUT_VEC2_H_
#define CRA_LFD_VF_OUT_VEC2_H_

#include "kernel_tensor.h"

namespace CraLatestFdKernel {
using namespace CraLatestFdTiling;
using namespace CraLatestAttentionCommon;
namespace QfaVectorApi {

using namespace AscendC;
using namespace AscendC::Reg;

/* @brief V2 输出：out = acc / rowSum（fp32）-> bf16 行主序
 *        一行 dSize=128 个值 = 2 个 VL；ZERO/ONE 两次 Cast 各填一半 bf16 缓冲，
 *        Or 之后元素序为 [lo0,hi0,lo1,hi1,...]，用 Gather 还原成 [lo0..lo63,hi0..hi63] */
__simd_vf__ inline void VfOutVec2(__ubuf__ float* accBuf, __ubuf__ float* rowSumBuf, __ubuf__ uint16_t* outBuf,
                                  __ubuf__ uint16_t* idxBuf, uint32_t dSize, uint16_t baseRow, uint16_t rowNum)
{
    constexpr uint32_t kFloatPerVl = 64U;
    constexpr float kMinDivisor = 1.0e-30f;
    static constexpr CastTrait kTraitBf16Zero = {RegLayout::ZERO, SatMode::NO_SAT, MaskMergeMode::ZEROING,
                                                 RoundMode::CAST_RINT};
    static constexpr CastTrait kTraitBf16One = {RegLayout::ONE, SatMode::NO_SAT, MaskMergeMode::ZEROING,
                                                RoundMode::CAST_RINT};
    RegTensor<float> vregLo;
    RegTensor<float> vregHi;
    RegTensor<float> vregRs;
    RegTensor<bfloat16_t> vregBfLo;
    RegTensor<bfloat16_t> vregBfHi;
    RegTensor<uint16_t> vregRow;
    RegTensor<uint16_t> vregIdx;
    MaskReg pregAllF = CreateMask<float, MaskPattern::ALL>();
    MaskReg pregAllU8 = CreateMask<uint8_t, MaskPattern::ALL>();
    MaskReg pregAllU16 = CreateMask<uint16_t, MaskPattern::ALL>();

    LoadAlign(vregIdx, idxBuf);
    for (uint16_t row = 0U; row < rowNum; ++row) {
        LoadAlign<float, LoadDist::DIST_BRC_B32>(vregRs, rowSumBuf + baseRow + row);
        const uint32_t accOff = static_cast<uint32_t>(baseRow + row) * dSize;
        LoadAlign(vregLo, accBuf + accOff);
        LoadAlign(vregHi, accBuf + accOff + kFloatPerVl);
        Maxs(vregRs, vregRs, kMinDivisor, pregAllF);
        Div(vregLo, vregLo, vregRs, pregAllF);
        Div(vregHi, vregHi, vregRs, pregAllF);
        Cast<bfloat16_t, float, kTraitBf16Zero>(vregBfLo, vregLo, pregAllF);
        Cast<bfloat16_t, float, kTraitBf16One>(vregBfHi, vregHi, pregAllF);
        Or(reinterpret_cast<RegTensor<uint8_t>&>(vregBfLo), reinterpret_cast<RegTensor<uint8_t>&>(vregBfLo),
           reinterpret_cast<RegTensor<uint8_t>&>(vregBfHi), pregAllU8);
        Gather(vregRow, reinterpret_cast<RegTensor<uint16_t>&>(vregBfLo), vregIdx);
        StoreAlign(outBuf + static_cast<uint32_t>(row) * dSize, vregRow, pregAllU16);
    }
}

/* @brief wrapper：V2 输出（fp32 acc -> bf16 行主序） */
__aicore__ inline void OutVec2(const LocalTensor<float>& accUB, const LocalTensor<float>& rowSumUB,
                               const LocalTensor<uint16_t>& outUB, const LocalTensor<uint16_t>& idxUB,
                               uint32_t rowSumElem, uint32_t dSize, uint16_t baseRow, uint16_t rowNum)
{
    __ubuf__ float* acc = reinterpret_cast<__ubuf__ float*>(accUB.GetPhyAddr());
    __ubuf__ float* rsm = reinterpret_cast<__ubuf__ float*>(rowSumUB.GetPhyAddr()) + rowSumElem;
    __ubuf__ uint16_t* out = reinterpret_cast<__ubuf__ uint16_t*>(outUB.GetPhyAddr());
    __ubuf__ uint16_t* idx = reinterpret_cast<__ubuf__ uint16_t*>(idxUB.GetPhyAddr());
    VfOutVec2(acc, rsm, out, idx, dSize, baseRow, rowNum);
}
} // namespace QfaVectorApi
} // namespace CraLatestFdKernel

#endif
