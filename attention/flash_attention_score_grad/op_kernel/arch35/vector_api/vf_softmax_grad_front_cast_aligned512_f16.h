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
#ifndef MY_SOFTMAX_GRAD_CAST_ALIGNED512_F16_INTERFACE_H_
#define MY_SOFTMAX_GRAD_CAST_ALIGNED512_F16_INTERFACE_H_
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
__simd_vf__ inline void CastAligned512F16VF384(uint64_t srcLocalInt, uint64_t dstLocalInt, uint64_t gradLocalInt,
                                               uint64_t srcLocalInt1, uint64_t gradLocalInt1, uint64_t srcLocalIntTail,
                                               uint64_t gradLocalIntTail, uint32_t reduceSize, uint32_t srcM)
{
    MaskReg fullMask = CreateMask<float, MaskPattern::ALL>();
    MaskReg inputMask = CreateMask<T1, MaskPattern::ALL>();
    UnalignReg uregReduceSum;
    MaskReg tailMask = UpdateMask<float>(reduceSize);

    SoftmaxGradInputs inputs[] = {
        {srcLocalInt, gradLocalInt},
        {srcLocalInt1, gradLocalInt1},
        {srcLocalIntTail, gradLocalIntTail},
    };
    PackedGradProductRegs<T1> regs[3];
    RegTensor<float> vregAdd, vregAdd1, vregAddTail, vregAddLast;
    RegTensor<float> vregReduceSum;
    for (uint16_t m = 0; m < static_cast<uint16_t>(srcM); m++) {
        if constexpr (IsSameType<T1, half>::value || IsSameType<T1, bfloat16_t>::value) {
            LoadGradBlocks<T1, HEAD_DIM_ALIGN>(regs, inputs);
            CastGradBlocks(regs, inputMask);
        }
        MultiplyPackedGradBlocks(regs, fullMask, tailMask);
        Add(vregAdd, regs[0].evenProduct, regs[0].oddProduct, fullMask);
        Add(vregAdd1, regs[1].evenProduct, regs[1].oddProduct, fullMask);
        Add(vregAddTail, regs[2].evenProduct, regs[2].oddProduct, tailMask);
        Add(vregAddLast, vregAdd, vregAdd1, fullMask);
        Add(vregAdd, vregAddLast, vregAddTail, fullMask);
        ReduceSum(vregReduceSum, vregAdd, fullMask);
        StoreUnAlign<float, Reg::PostLiteral::POST_MODE_UPDATE>(((__ubuf__ float*&)dstLocalInt), vregReduceSum,
                                                                uregReduceSum, 1);
    }
    vstas(uregReduceSum, ((__ubuf__ float*&)dstLocalInt), 0, POST_UPDATE);
}

template <typename T1, uint32_t HEAD_DIM_ALIGN>
__simd_vf__ inline void CastAligned512F16VF512(uint64_t srcLocalInt, uint64_t dstLocalInt, uint64_t gradLocalInt,
                                               uint64_t srcLocalInt1, uint64_t gradLocalInt1, uint64_t srcLocalInt2,
                                               uint64_t gradLocalInt2, uint64_t srcLocalIntTail,
                                               uint64_t gradLocalIntTail, uint32_t reduceSize, uint32_t srcM)
{
    MaskReg fullMask = CreateMask<float, MaskPattern::ALL>();
    MaskReg inputMask = CreateMask<T1, MaskPattern::ALL>();
    UnalignReg uregReduceSum;
    MaskReg tailMask = UpdateMask<float>(reduceSize);

    SoftmaxGradInputs inputs[] = {
        {srcLocalInt, gradLocalInt},
        {srcLocalInt1, gradLocalInt1},
        {srcLocalInt2, gradLocalInt2},
        {srcLocalIntTail, gradLocalIntTail},
    };
    PackedGradProductRegs<T1> regs[4];
    RegTensor<float> vregAdd, vregAdd1, vregAdd2, vregAddTail;
    RegTensor<float> vregAddTemp, vregAddLast;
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
        Add(vregAddTail, regs[3].evenProduct, regs[3].oddProduct, tailMask);
        Add(vregAddTemp, vregAdd, vregAddTail, fullMask);
        Add(vregAdd, vregAdd1, vregAdd2, fullMask);
        Add(vregAddLast, vregAddTemp, vregAdd, fullMask);
        ReduceSum(vregReduceSum, vregAddLast, fullMask);
        StoreUnAlign<float, Reg::PostLiteral::POST_MODE_UPDATE>(((__ubuf__ float*&)dstLocalInt), vregReduceSum,
                                                                uregReduceSum, 1);
    }
    vstas(uregReduceSum, ((__ubuf__ float*&)dstLocalInt), 0, POST_UPDATE);
}

template <typename T1, typename T, uint32_t srcN, uint32_t HEAD_DIM_ALIGN>
__aicore__ inline void MySoftmaxGradFrontCastAligned512F16(const LocalTensor<T>& dstTensor,
                                                           const LocalTensor<T1>& gradTensor,
                                                           const LocalTensor<T1>& srcTensor, uint32_t srcM,
                                                           uint32_t realN = srcN)
{
    uint64_t srcLocalInt = srcTensor.GetPhyAddr();
    uint64_t dstLocalInt = dstTensor.GetPhyAddr();
    uint64_t gradLocalInt = gradTensor.GetPhyAddr();

    if constexpr (srcN == 384) {
        const uint32_t fullExeSize = 128;
        uint64_t srcLocalInt1 = srcTensor.GetPhyAddr() + fullExeSize * sizeof(T1);
        uint64_t gradLocalInt1 = gradTensor.GetPhyAddr() + fullExeSize * sizeof(T1);
        uint64_t srcLocalIntTail = srcTensor.GetPhyAddr() + fullExeSize * 2 * sizeof(T1);
        uint64_t gradLocalIntTail = gradTensor.GetPhyAddr() + fullExeSize * 2 * sizeof(T1);

        uint32_t tailSize = realN > fullExeSize * 2 ? (realN % fullExeSize) : 0;
        uint32_t reduceSize = (tailSize == 0) ? 0 : (tailSize + 1) >> 1;
        if (realN == fullExeSize * 3) {
            reduceSize = (fullExeSize + 1) >> 1;
        }
        CastAligned512F16VF384<T1, HEAD_DIM_ALIGN>(srcLocalInt, dstLocalInt, gradLocalInt, srcLocalInt1, gradLocalInt1,
                                                   srcLocalIntTail, gradLocalIntTail, reduceSize, srcM);
    } else if constexpr (srcN == 512) {
        const uint32_t fullExeSize = 128;
        uint64_t srcLocalInt1 = srcTensor.GetPhyAddr() + fullExeSize * sizeof(T1);
        uint64_t gradLocalInt1 = gradTensor.GetPhyAddr() + fullExeSize * sizeof(T1);
        uint64_t srcLocalInt2 = srcTensor.GetPhyAddr() + fullExeSize * 2 * sizeof(T1);
        uint64_t gradLocalInt2 = gradTensor.GetPhyAddr() + fullExeSize * 2 * sizeof(T1);
        uint64_t srcLocalIntTail = srcTensor.GetPhyAddr() + fullExeSize * 3 * sizeof(T1);
        uint64_t gradLocalIntTail = gradTensor.GetPhyAddr() + fullExeSize * 3 * sizeof(T1);

        uint32_t tailSize = realN > fullExeSize * 3 ? (realN % fullExeSize) : 0;
        uint32_t reduceSize = (tailSize == 0) ? 0 : (tailSize + 1) >> 1;
        if (realN == fullExeSize * 4) {
            reduceSize = (fullExeSize + 1) >> 1;
        }
        CastAligned512F16VF512<T1, HEAD_DIM_ALIGN>(srcLocalInt, dstLocalInt, gradLocalInt, srcLocalInt1, gradLocalInt1,
                                                   srcLocalInt2, gradLocalInt2, srcLocalIntTail, gradLocalIntTail,
                                                   reduceSize, srcM);
    }
}
#else
template <typename T1, typename T, uint32_t srcN, uint32_t HEAD_DIM_ALIGN>
__aicore__ inline void MySoftmaxGradFrontCastAligned512F16(const LocalTensor<T>& dstTensor,
                                                           const LocalTensor<T1>& gradTensor,
                                                           const LocalTensor<T1>& srcTensor, uint32_t srcM,
                                                           uint32_t realN = srcN)
{}
#endif
} // namespace AscendC

#endif // MY_SOFTMAX_GRAD_CAST_ALIGNED512_F16_INTERFACE_H_
