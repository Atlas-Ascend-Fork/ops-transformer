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
 * \file vf_muls_sel_simple_softmax_aligned256.h
 */
#ifndef VF_MULS_SEL_SIMPLE_SOFTMAX_ALIGNED_256_H
#define VF_MULS_SEL_SIMPLE_SOFTMAX_ALIGNED_256_H
#include "kernel_tensor.h"
#include "vf_softmax_score.h"

namespace AscendC {
#ifndef __CCE_KT_TEST__
using namespace Reg;
/* **************************************************************************************************

MulsSelSimpleSoftMaxAligned256 *

************************************************************************************************* /

@INGROUP MulsSelSimpleSoftMaxAligned256
brief compute exp(sel(x * scale, mask) - max) / expSum
param [out] dst output LocalTensor
param [in] inSumTensor input expsum of last axis
param [in] inMaxTensor input max value of last axis
param [in] src input LocalTensor
param [in] tiling softmaxtiling
*/
template <typename T1>
struct AlignedPseScoreRegs {
    RegTensor<float> score, scaled, expValue, probability, selected;
    MaskReg cmp;
    TensorPseRegs<T1> pse;
};

template <typename T1, typename T, uint16_t stride, bool hasPse, bool hasAtten>
__simd_callee__ inline void StoreAlignedPseScore(AlignedPseScoreRegs<T1>& regs, __ubuf__ float* src,
                                                 __ubuf__ float* dst, uint64_t& pseAddress, uint16_t pseStride,
                                                 uint64_t& maskAddress, T scale, RegTensor<float>& minimum,
                                                 RegTensor<float>& maximum, RegTensor<float>& sum, MaskReg& inputMask,
                                                 MaskReg& dataMask, MaskReg& fullMask)
{
    DataCopy(regs.score, src);
    AddTensorPse<T1, hasPse, true>(regs.pse, regs.score, pseAddress, pseStride, inputMask, dataMask);
    Muls(regs.scaled, regs.score, scale, dataMask);
    if constexpr (hasAtten) {
        DataCopy<uint32_t, Reg::PostLiteral::POST_MODE_UPDATE, Reg::MaskDist::DIST_DS>(
            regs.cmp, (__ubuf__ uint32_t*&)maskAddress, stride);
        Select(regs.selected, minimum, regs.scaled, regs.cmp);
        FusedExpSub(regs.expValue, regs.selected, maximum, fullMask);
    } else {
        FusedExpSub(regs.expValue, regs.scaled, maximum, dataMask);
    }
    Div(regs.probability, regs.expValue, sum, dataMask);
    DataCopy<float, Reg::StoreDist::DIST_NORM_B32>(dst, regs.probability, fullMask);
}

template <typename T1, typename T, uint16_t srcN, bool hasAtten = 0, bool hasPse = 0, bool isDeter = 0>
__aicore__ inline void MulsSelSimpleSoftMaxAligned256(
    const LocalTensor<float>& dstTensor, const LocalTensor<float>& inSumTensor, const LocalTensor<float>& inMaxTensor,
    const LocalTensor<float>& srcTensor, const LocalTensor<T1>& pseTensor, const LocalTensor<uint8_t>& maskTensor,
    const T scale, const T minValue, uint32_t srcM, uint32_t realN = srcN, uint32_t pseType = 1,
    uint32_t pse_layout_type = 1, float posShift = -1.0, float slopes = -1.0)
{
    constexpr uint16_t fullExeSize = 64;
    uint16_t repeatTimes = (realN + fullExeSize - 1) / fullExeSize - 1;
    uint32_t tailSize = realN % fullExeSize == 0 ? fullExeSize : realN % fullExeSize;
    uint16_t pseStride = pse_layout_type == 1 ? 0 : srcN;
    uint16_t pseTailStride = pse_layout_type == 1 ? 0 : srcN;

    uint64_t srcLocalInt = srcTensor.GetPhyAddr();
    uint64_t dstLocalInt = dstTensor.GetPhyAddr();
    uint64_t sumLocalInt = inSumTensor.GetPhyAddr();
    uint64_t maxLocalInt = inMaxTensor.GetPhyAddr();
    uint64_t maskLocalInt = maskTensor.GetPhyAddr();
    uint64_t srcLocalIntTail = srcTensor.GetPhyAddr() + fullExeSize * 4 * repeatTimes;
    uint64_t dstLocalIntTail = dstTensor.GetPhyAddr() + fullExeSize * 4 * repeatTimes;
    uint64_t maskLocalIntTail = maskTensor.GetPhyAddr() + fullExeSize * repeatTimes;
    uint64_t pseLocalInt = pseTensor.GetPhyAddr();
    uint64_t pseLocalIntTail = pseTensor.GetPhyAddr() + fullExeSize * sizeof(T1) * repeatTimes;
    if (pseType == 1) {
        __VEC_SCOPE__
        {
            AlignedPseScoreRegs<T1> full, tail;
            RegTensor<float> vregMax;
            RegTensor<float> vregSum;
            RegTensor<float> vregMin;

            MaskReg pregFullExe = CreateMask<float, MaskPattern::ALL>();
            MaskReg pregFullExeB16 = CreateMask<half, MaskPattern::ALL>();
            MaskReg pregTailExe = UpdateMask<float>(tailSize);

            Duplicate(vregMin, minValue);

            // 64 * 128 max/sum: 64 * 8
            for (uint16_t m = 0; m < static_cast<uint16_t>(srcM); m++) {
                DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(vregMax, ((__ubuf__ float*&)maxLocalInt + m * 8));
                DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(vregSum, ((__ubuf__ float*&)sumLocalInt + m * 8));
                // 1 -> 64 【64，128】 【64，2，64】 64
                // #pragma unroll
                for (uint16_t n = 0; n < repeatTimes; n++) {
                    const uint32_t offset = m * srcN + n * fullExeSize;
                    StoreAlignedPseScore<T1, T, srcN, hasPse, hasAtten>(
                        full, (__ubuf__ float*)srcLocalInt + offset, (__ubuf__ float*)dstLocalInt + offset, pseLocalInt,
                        pseStride, maskLocalInt, scale, vregMin, vregMax, vregSum, pregFullExeB16, pregFullExe,
                        pregFullExe);
                }
                // tailLoop
                StoreAlignedPseScore<T1, T, srcN, hasPse, hasAtten>(
                    tail, (__ubuf__ float*)srcLocalIntTail + m * srcN, (__ubuf__ float*)dstLocalIntTail + m * srcN,
                    pseLocalIntTail, pseTailStride, maskLocalIntTail, scale, vregMin, vregMax, vregSum, pregFullExeB16,
                    pregTailExe, pregFullExe);
            }
        }
    }
}
#else
template <typename T1, typename T, uint16_t srcN, bool hasAtten = 0, bool hasPse = 0, bool isDeter = 0>
__aicore__ inline void MulsSelSimpleSoftMaxAligned256(
    const LocalTensor<float>& dstTensor, const LocalTensor<float>& inSumTensor, const LocalTensor<float>& inMaxTensor,
    const LocalTensor<float>& srcTensor, const LocalTensor<T1>& pseTensor, const LocalTensor<uint8_t>& maskTensor,
    const T scale, const T minValue, uint32_t srcM, uint32_t realN = srcN, uint32_t pseType = 1,
    uint32_t pse_layout_type = 1, float posShift = -1.0, float slopes = -1.0)
{}
#endif
} // namespace AscendC

#endif // VF_MULS_SEL_SIMPLE_SOFTMAX_ALIGNED_256_H
