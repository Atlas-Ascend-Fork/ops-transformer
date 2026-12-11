/* *
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file vf_reduce_sum_kl_loss_grad_arch92.h
 * \brief
 */
#ifndef VF_REDUCE_SUM_KL_LOSS_GRAD_ARCH92_H
#define VF_REDUCE_SUM_KL_LOSS_GRAD_ARCH92_H

#include "kernel_tensor.h"

namespace AscendC {
using namespace Reg;

template <typename T>
__simd_vf__ inline void ReduceSumBasicVF(uint64_t dstLocalInt, uint64_t srcLocalInt, uint64_t srcLocalIntTail,
                                         uint32_t loopTimes, uint32_t tailSize)
{
    RegTensor<float> vregSrc;
    RegTensor<float> vregSrcTail;
    RegTensor<float> vregDst;
    RegTensor<float> vregReduceSum;

    UnalignRegForStore uregRes;

    MaskReg pregFullExe = CreateMask<float, MaskPattern::ALL>();
    MaskReg pregAccu = CreateMask<T, MaskPattern::VL1>();
    MaskReg pregTailExe = UpdateMask<float>(tailSize);

    Duplicate(vregDst, 0.0f);
    for (uint16_t k = 0; k < static_cast<uint16_t>(loopTimes); k++) {
        LoadAlign<float, Reg::PostLiteral::POST_MODE_UPDATE>(vregSrc, ((__ubuf__ float*&)srcLocalInt), 64);
        Reduce<Reg::ReduceType::SUM>(vregReduceSum, vregSrc, pregFullExe);
        Add(vregDst, vregDst, vregReduceSum, pregAccu);
    }
    LoadAlign<float, Reg::PostLiteral::POST_MODE_UPDATE>(vregSrcTail, ((__ubuf__ float*&)srcLocalIntTail), 64);
    Reduce<Reg::ReduceType::SUM>(vregReduceSum, vregSrcTail, pregTailExe);
    Add(vregDst, vregDst, vregReduceSum, pregAccu);
    StoreUnAlign<T>(((__ubuf__ T*&)dstLocalInt), vregDst, uregRes, 1);
    StoreUnAlignPost<T>(((__ubuf__ T*&)dstLocalInt), uregRes, 0);
}

template <typename T, typename OUT_T>
__aicore__ inline void ReduceSumVf(const LocalTensor<OUT_T>& dstTensor, const LocalTensor<T>& srcTensor, uint32_t realK)
{
    const uint32_t fullExeSize = 64;
    uint32_t loopTimes = (realK + fullExeSize - 1) / fullExeSize - 1;
    uint32_t tailSize = realK % fullExeSize == 0 ? fullExeSize : realK % fullExeSize;
    uint64_t dstLocalInt = dstTensor.GetPhyAddr();
    uint64_t srcLocalInt = srcTensor.GetPhyAddr();
    uint64_t srcLocalIntTail = srcTensor.GetPhyAddr() + loopTimes * fullExeSize * 4;

    ReduceSumBasicVF<T>(dstLocalInt, srcLocalInt, srcLocalIntTail, loopTimes, tailSize);
}

// Accumulate a head or key contribution and retain the rounding error of the addition.
__simd_callee__ inline void GradTwoSum(Reg::RegTensor<float>& sum, Reg::RegTensor<float>& error,
                                       Reg::RegTensor<float>& a, Reg::RegTensor<float>& b, Reg::MaskReg& mask)
{
    RegTensor<float> high, bPart, aPart, aError, bError;
    Add(high, a, b, mask);
    Sub(bPart, high, a, mask);
    Sub(aPart, high, bPart, mask);
    Sub(aError, a, aPart, mask);
    Sub(bError, b, bPart, mask);
    Add(error, aError, bError, mask);
    Move(sum, high, mask);
}

__simd_callee__ inline void GradReduce(Reg::RegTensor<float>& high, Reg::RegTensor<float>& low, Reg::MaskReg& all)
{
    // Split the 64 inputs on a common binary grid. Their coarse sum fits in
    // the FP32 significand; the second reduction carries the remaining bits.
    RegTensor<float> magnitude, maxLane, bound, bias, zero, coarse, fine, lane, mainSum, tailSum;
    Abs(magnitude, high, all);
    Reduce<ReduceType::MAX>(maxLane, magnitude, all);
    Duplicate(bound, maxLane, all);
    Duplicate(zero, 0.0f);
    MaskReg finiteBias;
    CompareScalar<float, CMPMODE::LE>(finiteBias, bound, __FLT_MAX__ / 1024.0f, all);
    Select(bias, bound, zero, finiteBias);
    Muls(bias, bias, 512.0f, all);
    Add(coarse, bias, high, all);
    Sub(coarse, coarse, bias, all);
    Sub(fine, high, coarse, all);
    Add(fine, fine, low, all);
    Reduce<ReduceType::SUM>(lane, coarse, all);
    Duplicate(mainSum, lane, all);
    Reduce<ReduceType::SUM>(lane, fine, all);
    Duplicate(tailSum, lane, all);
    GradTwoSum(high, low, mainSum, tailSum, all);
}
} // namespace AscendC

#endif // VF_REDUCE_SUM_KL_LOSS_GRAD_ARCH92_H
