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
 * \file vf_softmax_grad_front_cast.h
 */
#ifndef MY_SOFTMAX_GRAD_CAST_ALIGNED512_F32_INTERFACE_H_
#define MY_SOFTMAX_GRAD_CAST_ALIGNED512_F32_INTERFACE_H_
#include "kernel_tensor.h"
#include "vf_softmax_grad_products.h"

namespace AscendC {
#ifndef __CCE_KT_TEST__
using namespace Reg;
/* **************************************************************************************************

SoftmaxGradFrontCast *
************************************************************************************************* /

@INGROUP SoftmaxGradFrontCast
brief compute :sum = reducesum(cast(grad) * cast(x))
param [out] dstTensor output LocalTensor
param [in] gradTensor input grad LocalTensor
param [in] srcTensor input src LocalTensor
*/
template <typename T1, uint32_t HEAD_DIM_ALIGN>
__simd_vf__ inline void CastAligned512F32VF320(uint64_t srcLocalInt, uint64_t dstLocalInt, uint64_t gradLocalInt,
                                               uint32_t srcM, uint32_t realN)
{
    const uint32_t fullExeSize = 64;
    uint32_t tailSize = realN % fullExeSize;
    uint32_t reduceSize = tailSize == 0 ? fullExeSize : tailSize;
    MaskReg fullMask = CreateMask<float, MaskPattern::ALL>();
    UnalignReg uregReduceSum;
    MaskReg tailMask = UpdateMask<float>(reduceSize);

    SoftmaxGradInputs inputs[] = {
        {srcLocalInt, gradLocalInt},
        OffsetSoftmaxGradInputs<T1, fullExeSize>(srcLocalInt, gradLocalInt),
        OffsetSoftmaxGradInputs<T1, fullExeSize * 2>(srcLocalInt, gradLocalInt),
        OffsetSoftmaxGradInputs<T1, fullExeSize * 3>(srcLocalInt, gradLocalInt),
        OffsetSoftmaxGradInputs<T1, fullExeSize * 4>(srcLocalInt, gradLocalInt),
    };
    GradProductRegs regs[5];
    RegTensor<float> vregAdd, vregAdd1, vregAdd2, vregAdd3;
    RegTensor<float> vregReduceSum;
    for (uint16_t m = 0; m < static_cast<uint16_t>(srcM); m++) {
        LoadGradBlocks<T1, HEAD_DIM_ALIGN>(regs, inputs);
        MultiplyGradBlocks(regs, fullMask, tailMask);
        Add(vregAdd, regs[0].product, regs[4].product, fullMask);
        Add(vregAdd1, regs[1].product, regs[3].product, fullMask);
        Add(vregAdd2, vregAdd, regs[2].product, fullMask);
        Add(vregAdd3, vregAdd2, vregAdd1, fullMask);
        ReduceSum(vregReduceSum, vregAdd3, fullMask);
        StoreUnAlign<float, Reg::PostLiteral::POST_MODE_UPDATE>(((__ubuf__ float*&)dstLocalInt), vregReduceSum,
                                                                uregReduceSum, 1);
    }
    vstas(uregReduceSum, ((__ubuf__ float*&)dstLocalInt), 0, POST_UPDATE);
}

template <typename T1, uint32_t HEAD_DIM_ALIGN>
__simd_vf__ inline void CastAligned512F32VF384(uint64_t srcLocalInt, uint64_t dstLocalInt, uint64_t gradLocalInt,
                                               uint32_t srcM, uint32_t realN)
{
    const uint32_t fullExeSize = 64;
    uint32_t tailSize = realN % fullExeSize;
    uint32_t reduceSize = tailSize == 0 ? fullExeSize : tailSize;
    MaskReg fullMask = CreateMask<float, MaskPattern::ALL>();
    UnalignReg uregReduceSum;
    MaskReg tailMask = UpdateMask<float>(reduceSize);

    SoftmaxGradInputs inputs[] = {
        {srcLocalInt, gradLocalInt},
        OffsetSoftmaxGradInputs<T1, fullExeSize>(srcLocalInt, gradLocalInt),
        OffsetSoftmaxGradInputs<T1, fullExeSize * 2>(srcLocalInt, gradLocalInt),
        OffsetSoftmaxGradInputs<T1, fullExeSize * 3>(srcLocalInt, gradLocalInt),
        OffsetSoftmaxGradInputs<T1, fullExeSize * 4>(srcLocalInt, gradLocalInt),
        OffsetSoftmaxGradInputs<T1, fullExeSize * 5>(srcLocalInt, gradLocalInt),
    };
    GradProductRegs regs[6];
    RegTensor<float> vregAdd, vregAdd1, vregAdd2, vregAdd3;
    RegTensor<float> vregReduceSum;
    for (uint16_t m = 0; m < static_cast<uint16_t>(srcM); m++) {
        LoadGradBlocks<T1, HEAD_DIM_ALIGN>(regs, inputs);
        MultiplyGradBlocks(regs, fullMask, tailMask);
        Add(vregAdd, regs[0].product, regs[5].product, fullMask);
        Add(vregAdd1, regs[1].product, regs[4].product, fullMask);
        Add(vregAdd2, regs[2].product, regs[3].product, fullMask);
        Add(vregAdd3, vregAdd, vregAdd1, fullMask);
        Add(vregAdd, vregAdd3, vregAdd2, fullMask);
        ReduceSum(vregReduceSum, vregAdd, fullMask);
        StoreUnAlign<float, Reg::PostLiteral::POST_MODE_UPDATE>(((__ubuf__ float*&)dstLocalInt), vregReduceSum,
                                                                uregReduceSum, 1);
    }
    vstas(uregReduceSum, ((__ubuf__ float*&)dstLocalInt), 0, POST_UPDATE);
}

template <typename T1, uint32_t HEAD_DIM_ALIGN>
__simd_vf__ inline void CastAligned512F32VF448(uint64_t srcLocalInt, uint64_t dstLocalInt, uint64_t gradLocalInt,
                                               uint32_t srcM, uint32_t realN)
{
    const uint32_t fullExeSize = 64;
    uint32_t tailSize = realN % fullExeSize;
    uint32_t reduceSize = tailSize == 0 ? fullExeSize : tailSize;
    MaskReg fullMask = CreateMask<float, MaskPattern::ALL>();
    UnalignReg uregReduceSum;
    MaskReg tailMask = UpdateMask<float>(reduceSize);

    SoftmaxGradInputs inputs[] = {
        {srcLocalInt, gradLocalInt},
        OffsetSoftmaxGradInputs<T1, fullExeSize>(srcLocalInt, gradLocalInt),
        OffsetSoftmaxGradInputs<T1, fullExeSize * 2>(srcLocalInt, gradLocalInt),
        OffsetSoftmaxGradInputs<T1, fullExeSize * 3>(srcLocalInt, gradLocalInt),
        OffsetSoftmaxGradInputs<T1, fullExeSize * 4>(srcLocalInt, gradLocalInt),
        OffsetSoftmaxGradInputs<T1, fullExeSize * 5>(srcLocalInt, gradLocalInt),
        OffsetSoftmaxGradInputs<T1, fullExeSize * 6>(srcLocalInt, gradLocalInt),
    };
    GradProductRegs regs[7];
    RegTensor<float> vregAdd, vregAdd1, vregAdd2, vregAdd3;
    RegTensor<float> vregAdd4;
    RegTensor<float> vregReduceSum;
    for (uint16_t m = 0; m < static_cast<uint16_t>(srcM); m++) {
        LoadGradBlocks<T1, HEAD_DIM_ALIGN>(regs, inputs);
        MultiplyGradBlocks(regs, fullMask, tailMask);
        Add(vregAdd, regs[0].product, regs[6].product, fullMask);
        Add(vregAdd1, regs[1].product, regs[5].product, fullMask);
        Add(vregAdd2, regs[2].product, regs[4].product, fullMask);
        Add(vregAdd3, vregAdd, regs[3].product, fullMask);
        Add(vregAdd4, vregAdd3, vregAdd2, fullMask);
        Add(vregAdd, vregAdd4, vregAdd1, fullMask);
        ReduceSum(vregReduceSum, vregAdd, fullMask);
        StoreUnAlign<float, Reg::PostLiteral::POST_MODE_UPDATE>(((__ubuf__ float*&)dstLocalInt), vregReduceSum,
                                                                uregReduceSum, 1);
    }
    vstas(uregReduceSum, ((__ubuf__ float*&)dstLocalInt), 0, POST_UPDATE);
}

template <typename T1, uint32_t HEAD_DIM_ALIGN>
__simd_vf__ inline void CastAligned512F32VF512(uint64_t srcLocalInt, uint64_t dstLocalInt, uint64_t gradLocalInt,
                                               uint32_t srcM, uint32_t realN)
{
    const uint32_t fullExeSize = 64;
    uint32_t tailSize = realN % fullExeSize;
    uint32_t reduceSize = tailSize == 0 ? fullExeSize : tailSize;
    MaskReg fullMask = CreateMask<float, MaskPattern::ALL>();
    UnalignReg uregReduceSum;
    MaskReg tailMask = UpdateMask<float>(reduceSize);

    SoftmaxGradInputs inputs[] = {
        {srcLocalInt, gradLocalInt},
        OffsetSoftmaxGradInputs<T1, fullExeSize>(srcLocalInt, gradLocalInt),
        OffsetSoftmaxGradInputs<T1, fullExeSize * 2>(srcLocalInt, gradLocalInt),
        OffsetSoftmaxGradInputs<T1, fullExeSize * 3>(srcLocalInt, gradLocalInt),
        OffsetSoftmaxGradInputs<T1, fullExeSize * 4>(srcLocalInt, gradLocalInt),
        OffsetSoftmaxGradInputs<T1, fullExeSize * 5>(srcLocalInt, gradLocalInt),
        OffsetSoftmaxGradInputs<T1, fullExeSize * 6>(srcLocalInt, gradLocalInt),
        OffsetSoftmaxGradInputs<T1, fullExeSize * 7>(srcLocalInt, gradLocalInt),
    };
    GradProductRegs regs[8];
    RegTensor<float> vregAdd, vregAdd1, vregAdd2, vregAdd3;
    RegTensor<float> vregAdd4, vregAdd5;
    RegTensor<float> vregReduceSum;
    for (uint16_t m = 0; m < static_cast<uint16_t>(srcM); m++) {
        LoadGradBlocks<T1, HEAD_DIM_ALIGN>(regs, inputs);
        MultiplyGradBlocks(regs, fullMask, tailMask);
        Add(vregAdd, regs[0].product, regs[7].product, fullMask);
        Add(vregAdd1, regs[1].product, regs[6].product, fullMask);
        Add(vregAdd2, regs[2].product, regs[5].product, fullMask);
        Add(vregAdd3, regs[3].product, regs[4].product, fullMask);
        Add(vregAdd4, vregAdd, vregAdd3, fullMask);
        Add(vregAdd, vregAdd1, vregAdd2, fullMask);
        Add(vregAdd5, vregAdd, vregAdd4, fullMask);
        ReduceSum(vregReduceSum, vregAdd5, fullMask);
        StoreUnAlign<float, Reg::PostLiteral::POST_MODE_UPDATE>(((__ubuf__ float*&)dstLocalInt), vregReduceSum,
                                                                uregReduceSum, 1);
    }
    vstas(uregReduceSum, ((__ubuf__ float*&)dstLocalInt), 0, POST_UPDATE);
}

template <typename T1, typename T, uint32_t srcN, uint32_t HEAD_DIM_ALIGN>
__aicore__ inline void MySoftmaxGradFrontCastAligned512F32(const LocalTensor<T>& dstTensor,
                                                           const LocalTensor<T1>& gradTensor,
                                                           const LocalTensor<T1>& srcTensor, uint32_t srcM,
                                                           uint32_t realN = srcN)
{
    uint64_t srcLocalInt = srcTensor.GetPhyAddr();
    uint64_t dstLocalInt = dstTensor.GetPhyAddr();
    uint64_t gradLocalInt = gradTensor.GetPhyAddr();

    if constexpr (srcN == 320) {
        // D=320 unroll4次
        CastAligned512F32VF320<T1, HEAD_DIM_ALIGN>(srcLocalInt, dstLocalInt, gradLocalInt, srcM, realN);
    } else if constexpr (srcN == 384) {
        // D=384 unroll5次
        CastAligned512F32VF384<T1, HEAD_DIM_ALIGN>(srcLocalInt, dstLocalInt, gradLocalInt, srcM, realN);
    } else if constexpr (srcN == 448) {
        // D=448 unroll6次
        CastAligned512F32VF448<T1, HEAD_DIM_ALIGN>(srcLocalInt, dstLocalInt, gradLocalInt, srcM, realN);
    } else if constexpr (srcN == 512) {
        // D=512 unroll7次
        CastAligned512F32VF512<T1, HEAD_DIM_ALIGN>(srcLocalInt, dstLocalInt, gradLocalInt, srcM, realN);
    }
}
#else
template <typename T1, typename T, uint32_t srcN, uint32_t HEAD_DIM_ALIGN>
__aicore__ inline void MySoftmaxGradFrontCastAligned512F32(const LocalTensor<T>& dstTensor,
                                                           const LocalTensor<T1>& gradTensor,
                                                           const LocalTensor<T1>& srcTensor, uint32_t srcM,
                                                           uint32_t realN = srcN)
{}
#endif
} // namespace AscendC

#endif // MY_SOFTMAX_GRAD_CAST_ALIGNED512_F32_INTERFACE_H_
