/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef VF_SOFTMAX_GRAD_PRODUCTS_H_
#define VF_SOFTMAX_GRAD_PRODUCTS_H_

#include "vf_common_utils.h"

namespace AscendC {
#ifndef __CCE_KT_TEST__
using namespace Reg;

struct SoftmaxGradInputs {
    uint64_t src;
    uint64_t grad;
};

template <typename T, uint32_t columns>
__simd_callee__ inline SoftmaxGradInputs OffsetSoftmaxGradInputs(uint64_t src, uint64_t grad)
{
    return {src + columns * sizeof(T), grad + columns * sizeof(T)};
}

struct GradProductRegs {
    RegTensor<float> src, grad, product;
};

template <typename T>
struct PackedGradProductRegs {
    RegTensor<T> src, grad;
    RegTensor<float> srcEven, srcOdd, gradEven, gradOdd;
    RegTensor<float> evenProduct, oddProduct;
};

template <typename T, uint32_t stride, typename Block, uint32_t blocks>
__simd_callee__ inline void LoadGradBlocks(Block (&regs)[blocks], SoftmaxGradInputs (&inputs)[blocks])
{
#pragma unroll
    for (uint32_t i = 0; i < blocks; ++i) {
        LoadAlign<T, Reg::PostLiteral::POST_MODE_UPDATE>(regs[i].src, ((__ubuf__ T*&)inputs[i].src), stride);
        LoadAlign<T, Reg::PostLiteral::POST_MODE_UPDATE>(regs[i].grad, ((__ubuf__ T*&)inputs[i].grad), stride);
    }
}

template <typename T, uint32_t blocks>
__simd_callee__ inline void CastGradBlocks(PackedGradProductRegs<T> (&regs)[blocks], MaskReg& inputMask)
{
#pragma unroll
    for (uint32_t i = 0; i < blocks; ++i) {
        Cast<float, T, castTraitB162B32Even>(regs[i].srcEven, regs[i].src, inputMask);
        if constexpr (IsSameType<T, half>::value) {
            Cast<float, T, castTraitB162B32Odd>(regs[i].srcOdd, regs[i].src, inputMask);
            Cast<float, T, castTraitB162B32Even>(regs[i].gradEven, regs[i].grad, inputMask);
        } else {
            Cast<float, T, castTraitB162B32Even>(regs[i].gradEven, regs[i].grad, inputMask);
            Cast<float, T, castTraitB162B32Odd>(regs[i].srcOdd, regs[i].src, inputMask);
        }
        Cast<float, T, castTraitB162B32Odd>(regs[i].gradOdd, regs[i].grad, inputMask);
    }
}

template <uint32_t blocks>
__simd_callee__ inline void MultiplyGradBlocks(GradProductRegs (&regs)[blocks], MaskReg& full, MaskReg& tail)
{
#pragma unroll
    for (uint32_t i = 0; i < blocks - 1; ++i) {
        Mul(regs[i].product, regs[i].grad, regs[i].src, full);
    }
    Mul(regs[blocks - 1].product, regs[blocks - 1].grad, regs[blocks - 1].src, tail);
}

template <typename T>
__simd_callee__ inline void MultiplyPackedGradBlock(PackedGradProductRegs<T>& regs, MaskReg& mask)
{
    Mul(regs.evenProduct, regs.gradEven, regs.srcEven, mask);
    Mul(regs.oddProduct, regs.gradOdd, regs.srcOdd, mask);
}

template <typename T, uint32_t blocks>
__simd_callee__ inline void MultiplyPackedGradBlocks(PackedGradProductRegs<T> (&regs)[blocks], MaskReg& full,
                                                     MaskReg& tail)
{
#pragma unroll
    for (uint32_t i = 0; i < blocks - 1; ++i) {
        MultiplyPackedGradBlock(regs[i], full);
    }
    MultiplyPackedGradBlock(regs[blocks - 1], tail);
}

#endif
} // namespace AscendC

#endif // VF_SOFTMAX_GRAD_PRODUCTS_H_
