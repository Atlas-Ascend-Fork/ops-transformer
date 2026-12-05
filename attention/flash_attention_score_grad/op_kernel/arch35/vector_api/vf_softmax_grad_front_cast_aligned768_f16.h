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
#ifndef MY_SOFTMAX_GRAD_CAST_ALIGNED768_F16_INTERFACE_H_
#define MY_SOFTMAX_GRAD_CAST_ALIGNED768_F16_INTERFACE_H_
#include "kernel_tensor.h"
#include "vf_softmax_grad_products.h"
#include "vf_common_utils.h"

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
__simd_vf__ inline void CastAligned768F16VF640(uint64_t srcLocalInt, uint64_t dstLocalInt, uint64_t gradLocalInt,
                                               uint32_t reduceSize, uint32_t srcM, uint32_t realN)
{
    MaskReg fullMask = CreateMask<float, MaskPattern::ALL>();
    MaskReg inputMask = CreateMask<T1, MaskPattern::ALL>();
    UnalignReg uregReduceSum;
    MaskReg tailMask = UpdateMask<float>(reduceSize);
    const uint32_t fullExeSize = 128;

    SoftmaxGradInputs inputs[] = {
        {srcLocalInt, gradLocalInt},
        OffsetSoftmaxGradInputs<T1, fullExeSize>(srcLocalInt, gradLocalInt),
        OffsetSoftmaxGradInputs<T1, fullExeSize * 2>(srcLocalInt, gradLocalInt),
        OffsetSoftmaxGradInputs<T1, fullExeSize * 3>(srcLocalInt, gradLocalInt),
        OffsetSoftmaxGradInputs<T1, fullExeSize * 4>(srcLocalInt, gradLocalInt),
    };
    PackedGradProductRegs<T1> regs[5];
    RegTensor<float> vregAdd, vregAdd1, vregAdd2, vregAdd3;
    RegTensor<float> vregAddTail, vregAddTemp, vregAddTemp1, vregAddLast;
    RegTensor<float> vregReduceSum;
    for (uint16_t m = 0; m < static_cast<uint16_t>(srcM); m++) {
        if constexpr (IsSameType<T1, half>::value || IsSameType<T1, bfloat16_t>::value) {
            LoadGradBlocks<T1, HEAD_DIM_ALIGN>(regs, inputs);
            CastGradBlocks(regs, inputMask);
        }
        MultiplyPackedGradBlocks(regs, fullMask, tailMask);
        Add(vregAdd, regs[0].evenProduct, regs[0].oddProduct, fullMask);
        Add(vregAdd1, regs[1].evenProduct, regs[1].oddProduct, fullMask);
        Add(vregAdd2, regs[2].evenProduct, regs[2].oddProduct, fullMask);
        Add(vregAdd3, regs[3].evenProduct, regs[3].oddProduct, fullMask);
        Add(vregAddTail, regs[4].evenProduct, regs[4].oddProduct, tailMask);
        Add(vregAddTemp, vregAdd, vregAddTail, fullMask);
        Add(vregAddTemp1, vregAdd1, vregAdd2, fullMask);
        Add(vregAdd, vregAddTemp, vregAdd3, fullMask);
        Add(vregAddLast, vregAddTemp1, vregAdd, fullMask);
        ReduceSum(vregReduceSum, vregAddLast, fullMask);
        StoreUnAlign<float, Reg::PostLiteral::POST_MODE_UPDATE>(((__ubuf__ float*&)dstLocalInt), vregReduceSum,
                                                                uregReduceSum, 1);
    }
    vstas(uregReduceSum, ((__ubuf__ float*&)dstLocalInt), 0, POST_UPDATE);
}

template <typename T1, uint32_t HEAD_DIM_ALIGN>
__simd_vf__ inline void CastAligned768F16VF768(uint64_t srcLocalInt, uint64_t dstLocalInt, uint64_t gradLocalInt,
                                               uint32_t reduceSize, uint32_t srcM, uint32_t realN)
{
    MaskReg fullMask = CreateMask<float, MaskPattern::ALL>();
    MaskReg inputMask = CreateMask<T1, MaskPattern::ALL>();
    UnalignReg uregReduceSum;
    MaskReg tailMask = UpdateMask<float>(reduceSize);
    const uint32_t fullExeSize = 128;

    SoftmaxGradInputs inputs[] = {
        {srcLocalInt, gradLocalInt},
        OffsetSoftmaxGradInputs<T1, fullExeSize>(srcLocalInt, gradLocalInt),
        OffsetSoftmaxGradInputs<T1, fullExeSize * 2>(srcLocalInt, gradLocalInt),
        OffsetSoftmaxGradInputs<T1, fullExeSize * 3>(srcLocalInt, gradLocalInt),
        OffsetSoftmaxGradInputs<T1, fullExeSize * 4>(srcLocalInt, gradLocalInt),
        OffsetSoftmaxGradInputs<T1, fullExeSize * 5>(srcLocalInt, gradLocalInt),
    };
    PackedGradProductRegs<T1> regs[6];
    RegTensor<float> vregAdd, vregAdd1, vregAdd2, vregAdd3;
    RegTensor<float> vregAdd4, vregAddTail, vregAddTemp, vregAddTemp1;
    RegTensor<float> vregAddTemp2, vregAddLast;
    RegTensor<float> vregReduceSum;
    for (uint16_t m = 0; m < static_cast<uint16_t>(srcM); m++) {
        if constexpr (IsSameType<T1, half>::value || IsSameType<T1, bfloat16_t>::value) {
            LoadGradBlocks<T1, HEAD_DIM_ALIGN>(regs, inputs);
            CastGradBlocks(regs, inputMask);
        }
        MultiplyPackedGradBlocks(regs, fullMask, tailMask);
        Add(vregAdd, regs[0].evenProduct, regs[0].oddProduct, fullMask);
        Add(vregAdd1, regs[1].evenProduct, regs[1].oddProduct, fullMask);
        Add(vregAdd2, regs[2].evenProduct, regs[2].oddProduct, fullMask);
        Add(vregAdd3, regs[3].evenProduct, regs[3].oddProduct, fullMask);
        Add(vregAdd4, regs[4].evenProduct, regs[4].oddProduct, fullMask);
        Add(vregAddTail, regs[5].evenProduct, regs[5].oddProduct, tailMask);
        Add(vregAddTemp, vregAdd, vregAddTail, fullMask);
        Add(vregAddTemp1, vregAdd1, vregAdd2, fullMask);
        Add(vregAddTemp2, vregAdd3, vregAdd4, fullMask);
        Add(vregAdd, vregAddTemp, vregAddTemp1, fullMask);
        Add(vregAddLast, vregAddTemp2, vregAdd, fullMask);
        ReduceSum(vregReduceSum, vregAddLast, fullMask);
        StoreUnAlign<float, Reg::PostLiteral::POST_MODE_UPDATE>(((__ubuf__ float*&)dstLocalInt), vregReduceSum,
                                                                uregReduceSum, 1);
    }
    vstas(uregReduceSum, ((__ubuf__ float*&)dstLocalInt), 0, POST_UPDATE);
}

template <typename T1, typename T, uint32_t srcN, uint32_t HEAD_DIM_ALIGN>
__aicore__ inline void MySoftmaxGradFrontCastAligned768F16(const LocalTensor<T>& dstTensor,
                                                           const LocalTensor<T1>& gradTensor,
                                                           const LocalTensor<T1>& srcTensor, uint32_t srcM,
                                                           uint32_t realN = srcN)
{
    uint64_t srcLocalInt = srcTensor.GetPhyAddr();
    uint64_t dstLocalInt = dstTensor.GetPhyAddr();
    uint64_t gradLocalInt = gradTensor.GetPhyAddr();

    if constexpr (srcN == 640) {
        const uint32_t fullExeSize = 128;
        uint32_t tailSize = realN > fullExeSize * 4 ? (realN % fullExeSize) : 0;
        uint32_t reduceSize = (tailSize == 0) ? 0 : (tailSize + 1) >> 1;
        if (realN == fullExeSize * 5) {
            reduceSize = (fullExeSize + 1) >> 1;
        }
        CastAligned768F16VF640<T1, HEAD_DIM_ALIGN>(srcLocalInt, dstLocalInt, gradLocalInt, reduceSize, srcM, realN);
    } else if constexpr (srcN == 768) {
        const uint32_t fullExeSize = 128;
        uint32_t tailSize = realN > fullExeSize * 5 ? (realN % fullExeSize) : 0;
        uint32_t reduceSize = (tailSize == 0) ? 0 : (tailSize + 1) >> 1;
        if (realN == fullExeSize * 6) {
            reduceSize = (fullExeSize + 1) >> 1;
        }
        CastAligned768F16VF768<T1, HEAD_DIM_ALIGN>(srcLocalInt, dstLocalInt, gradLocalInt, reduceSize, srcM, realN);
    }
}
#else
template <typename T1, typename T, uint32_t srcN, uint32_t HEAD_DIM_ALIGN>
__aicore__ inline void MySoftmaxGradFrontCastAligned768F16(const LocalTensor<T>& dstTensor,
                                                           const LocalTensor<T1>& gradTensor,
                                                           const LocalTensor<T1>& srcTensor, uint32_t srcM,
                                                           uint32_t realN = srcN)
{}
#endif
} // namespace AscendC

#endif // MY_SOFTMAX_GRAD_CAST_ALIGNED768_F16_INTERFACE_H_
