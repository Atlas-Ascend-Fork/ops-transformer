/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef OPS_TRANSFORMER_MHC_MEGA_MHC_POST_H
#define OPS_TRANSFORMER_MHC_MEGA_MHC_POST_H

#include "kernel_operator.h"
#include "rms_norm_common.h"

namespace MegaMhc::Compute {
using namespace AscendC;

__simd_callee__ inline void BroadcastPostWeights(__ubuf__ float* src, Reg::RegTensor<float>& w0,
                                                 Reg::RegTensor<float>& w1, Reg::RegTensor<float>& w2,
                                                 Reg::RegTensor<float>& w3)
{
    Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(w0, src);
    Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(w1, src + 1U);
    Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(w2, src + 2U);
    Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(w3, src + 3U);
}

/** One source contributes to four Post destinations, in source-head order. */
template <bool INITIALIZE = false>
__simd_callee__ __forceinline__ void AccumulatePostHeads(Reg::RegTensor<float> value, Reg::RegTensor<float> w0,
                                                         Reg::RegTensor<float> w1, Reg::RegTensor<float> w2,
                                                         Reg::RegTensor<float> w3, Reg::RegTensor<float>& sum0,
                                                         Reg::RegTensor<float>& sum1, Reg::RegTensor<float>& sum2,
                                                         Reg::RegTensor<float>& sum3, Reg::MaskReg mask)
{
    if constexpr (INITIALIZE) {
        Reg::Mul(sum0, value, w0, mask);
        Reg::Mul(sum1, value, w1, mask);
        Reg::Mul(sum2, value, w2, mask);
        Reg::Mul(sum3, value, w3, mask);
    } else {
        Reg::MulAddDst(sum0, value, w0, mask);
        Reg::MulAddDst(sum1, value, w1, mask);
        Reg::MulAddDst(sum2, value, w2, mask);
        Reg::MulAddDst(sum3, value, w3, mask);
    }
}

/** Accumulate one residual head: sum[n]=FP32(source[d])*weight[n] initially, then FP32 FMA.
 * Preserve source-head order 0,1,2,3. */
template <typename T, bool INITIALIZE = false>
__simd_callee__ inline void AccumulatePostSource(__ubuf__ T* source, Reg::RegTensor<float>& w0,
                                                 Reg::RegTensor<float>& w1, Reg::RegTensor<float>& w2,
                                                 Reg::RegTensor<float>& w3, Reg::RegTensor<float>& sum0,
                                                 Reg::RegTensor<float>& sum1, Reg::RegTensor<float>& sum2,
                                                 Reg::RegTensor<float>& sum3, Reg::MaskReg& mask)
{
    Reg::RegTensor<float> value;
    LoadActivation<T>(value, source, mask);
    AccumulatePostHeads<INITIALIZE>(value, w0, w1, w2, w3, sum0, sum1, sum2, sum3, mask);
}

/** Add hPost[n]*FP32(x1[d]) onto residual-accumulated sums (preserves FP16 residual-first rounding order). */
__simd_callee__ inline void AddPostSourceTerm(Reg::RegTensor<float>& value, Reg::RegTensor<float>& post0,
                                              Reg::RegTensor<float>& post1, Reg::RegTensor<float>& post2,
                                              Reg::RegTensor<float>& post3, Reg::RegTensor<float>& sum0,
                                              Reg::RegTensor<float>& sum1, Reg::RegTensor<float>& sum2,
                                              Reg::RegTensor<float>& sum3, Reg::MaskReg& mask)
{
    Reg::RegTensor<float> term1;
    Reg::Mul(term1, value, post0, mask);
    Reg::Add(sum0, sum0, term1, mask);
    Reg::Mul(term1, value, post1, mask);
    Reg::Add(sum1, sum1, term1, mask);
    Reg::Mul(term1, value, post2, mask);
    Reg::Add(sum2, sum2, term1, mask);
    Reg::Mul(term1, value, post3, mask);
    Reg::Add(sum3, sum3, term1, mask);
}

/** Store one rounded Post head: output[d] = Cast<T>(sum[d]) for the active lanes. */
template <typename T>
__simd_callee__ inline void StorePostHead(__ubuf__ T* output, Reg::RegTensor<float>& sum, Reg::MaskReg& mask)
{
    StoreActivation<T>(output, sum, mask);
}

/** Store Cast<T>(sum) and reuse its consumed register for FP32(Cast<T>(sum)), the RMSMid input. */
template <typename T>
__simd_callee__ inline void StorePostHeadRounded(__ubuf__ T* output, Reg::RegTensor<float>& sum, Reg::MaskReg& mask)
{
    StoreActivation<T, true>(output, sum, mask);
}

/** Post[n] = Cast<T>(hPost[n] * x1 + sum_j hRes[j,n] * residual[j]).
 * BF16 starts with hPost*x1 and FMAs heads 0..3. FP16 adds hPost*x1 last.
 * Mid squares the rounded result in head pairs (0,1) and (2,3). */
template <typename T, bool ACCUMULATE_SQUARES = false>
__aicore__ inline void ComputePostFourHeads(__ubuf__ T* x1, __ubuf__ T* residual, __ubuf__ float* hPost,
                                            __ubuf__ float* hRes, __ubuf__ T* output, uint32_t rows, uint32_t d,
                                            uint32_t dStart, uint32_t dCount, __ubuf__ float* sumSquares = nullptr)
{
    const uint16_t rowCount = static_cast<uint16_t>(rows);
    const uint16_t repeatTimes = static_cast<uint16_t>((dCount + kRegLaneRounding) / kRegFloatLanes);
    __VEC_SCOPE__
    {
        Reg::MaskReg fullMask = Compute::MaskForCount(kRegFloatLanes);
        Reg::RegTensor<float> squares01;
        Reg::RegTensor<float> squares23;
        Reg::RegTensor<float> post0;
        Reg::RegTensor<float> post1;
        Reg::RegTensor<float> post2;
        Reg::RegTensor<float> post3;
        Reg::RegTensor<float> w00;
        Reg::RegTensor<float> w01;
        Reg::RegTensor<float> w02;
        Reg::RegTensor<float> w03;
        Reg::RegTensor<float> w10;
        Reg::RegTensor<float> w11;
        Reg::RegTensor<float> w12;
        Reg::RegTensor<float> w13;
        Reg::RegTensor<float> w20;
        Reg::RegTensor<float> w21;
        Reg::RegTensor<float> w22;
        Reg::RegTensor<float> w23;
        Reg::RegTensor<float> w30;
        Reg::RegTensor<float> w31;
        Reg::RegTensor<float> w32;
        Reg::RegTensor<float> w33;
        Reg::RegTensor<float> value;
        Reg::RegTensor<float> sum0;
        Reg::RegTensor<float> sum1;
        Reg::RegTensor<float> sum2;
        Reg::RegTensor<float> sum3;
        Reg::RegTensor<float> reduced;
        Reg::MaskReg mask;
        for (uint16_t row = 0; row < rowCount; ++row) {
            auto rowPost = hPost + row * kHeadCount;
            auto rowRes = hRes + row * kHeadMatrixElements;
            auto rowX1 = x1 + row * d + dStart;
            const uint32_t rowOffset = row * kHeadCount * d + dStart;
            auto residual0 = residual + rowOffset;
            auto residual1 = residual0 + d;
            auto residual2 = residual1 + d;
            auto residual3 = residual2 + d;
            auto output0 = output + rowOffset;
            auto output1 = output0 + d;
            auto output2 = output1 + d;
            auto output3 = output2 + d;
            if constexpr (ACCUMULATE_SQUARES) {
                Reg::Duplicate(squares01, 0.0f, fullMask);
                Reg::Duplicate(squares23, 0.0f, fullMask);
            }
            BroadcastPostWeights(rowPost, post0, post1, post2, post3);
            BroadcastPostWeights(rowRes, w00, w01, w02, w03);
            BroadcastPostWeights(rowRes + 4U, w10, w11, w12, w13);
            BroadcastPostWeights(rowRes + 8U, w20, w21, w22, w23);
            BroadcastPostWeights(rowRes + 12U, w30, w31, w32, w33);
            uint32_t remaining = dCount;
            for (uint16_t repeat = 0; repeat < repeatTimes; ++repeat) {
                const uint32_t column = repeat * kRegCastVectorLanes;
                mask = Reg::UpdateMask<float>(remaining);
                LoadActivation<T>(value, rowX1 + column, mask);
                constexpr bool postFirst = IsSameType<T, bfloat16_t>::value;
                if constexpr (postFirst) {
                    AccumulatePostHeads<true>(value, post0, post1, post2, post3, sum0, sum1, sum2, sum3, mask);
                }
                AccumulatePostSource<T, !postFirst>(residual0 + column, w00, w01, w02, w03, sum0, sum1, sum2, sum3,
                                                    mask);
                AccumulatePostSource<T>(residual1 + column, w10, w11, w12, w13, sum0, sum1, sum2, sum3, mask);
                AccumulatePostSource<T>(residual2 + column, w20, w21, w22, w23, sum0, sum1, sum2, sum3, mask);
                AccumulatePostSource<T>(residual3 + column, w30, w31, w32, w33, sum0, sum1, sum2, sum3, mask);
                if constexpr (!postFirst) {
                    AddPostSourceTerm(value, post0, post1, post2, post3, sum0, sum1, sum2, sum3, mask);
                }
                if constexpr (ACCUMULATE_SQUARES) {
                    StorePostHeadRounded<T>(output0 + column, sum0, mask);
                    Reg::Mul(sum0, sum0, sum0, fullMask);
                    StorePostHeadRounded<T>(output1 + column, sum1, mask);
                    Reg::MulAddDst(sum0, sum1, sum1, fullMask);
                    Reg::Add(squares01, squares01, sum0, fullMask);
                    StorePostHeadRounded<T>(output2 + column, sum2, mask);
                    Reg::Mul(sum2, sum2, sum2, fullMask);
                    StorePostHeadRounded<T>(output3 + column, sum3, mask);
                    Reg::MulAddDst(sum2, sum3, sum3, fullMask);
                    Reg::Add(squares23, squares23, sum2, fullMask);
                } else {
                    StorePostHead<T>(output0 + column, sum0, mask);
                    StorePostHead<T>(output1 + column, sum1, mask);
                    StorePostHead<T>(output2 + column, sum2, mask);
                    StorePostHead<T>(output3 + column, sum3, mask);
                }
            }
            if constexpr (ACCUMULATE_SQUARES) {
                reduced = ReduceSquarePair(squares01, squares23, fullMask);
                Reg::Store<float>(sumSquares + row, reduced, 1U);
            }
        }
    }
}

} // namespace MegaMhc::Compute

#endif // OPS_TRANSFORMER_MHC_MEGA_MHC_POST_H
