/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef OPS_TRANSFORMER_MHC_MEGA_MHC_RMS_NORM_0_MHC_POST_H
#define OPS_TRANSFORMER_MHC_MEGA_MHC_RMS_NORM_0_MHC_POST_H

#include "kernel_operator.h"
#include "mega_mhc_post.h"
#include "rms_norm_common.h"

namespace MegaMhc::Compute {
using namespace AscendC;

/** Load hOut[0:64] and optionally apply fused RMSNorm_0 inverse RMS and gamma0, rounding through T. */
template <typename T, bool WITH_RMS0>
__simd_callee__ inline void LoadRmsNorm0Value(__ubuf__ T* hOut, __ubuf__ RmsWeightType* gamma0, uint32_t column,
                                              Reg::RegTensor<float>& inverse, Reg::RegTensor<float>& value,
                                              Reg::RegTensor<T>& input, Reg::RegTensor<float>& gamma,
                                              Reg::MaskReg& mask)
{
    Reg::LoadAlign<T, Reg::LoadDist::DIST_UNPACK_B16>(input, hOut + column);
    Reg::Cast<float, T, kCastInputToFloat>(value, input, mask);
    if constexpr (WITH_RMS0) {
        LoadRmsWeight(gamma, gamma0 + column, mask);
        Reg::Mul(value, value, inverse, mask);
        Reg::Mul(value, value, gamma, mask);
        Reg::Cast<T, float, kCastFloatToInput>(input, value, mask);
        Reg::Cast<float, T, kCastInputToFloat>(value, input, mask);
    }
}

/** Store the 4 Post head slices. */
template <typename T>
__simd_callee__ inline void StoreFourPostHeads(__ubuf__ T* output0, __ubuf__ T* output1, __ubuf__ T* output2,
                                               __ubuf__ T* output3, Reg::RegTensor<float>& sum0,
                                               Reg::RegTensor<float>& sum1, Reg::RegTensor<float>& sum2,
                                               Reg::RegTensor<float>& sum3, Reg::RegTensor<T>& input,
                                               Reg::MaskReg& mask)
{
    Reg::Cast<T, float, kCastFloatToInput>(input, sum0, mask);
    Reg::StoreAlign<T, Reg::StoreDist::DIST_PACK_B32>(output0, input, mask);
    Reg::Cast<T, float, kCastFloatToInput>(input, sum1, mask);
    Reg::StoreAlign<T, Reg::StoreDist::DIST_PACK_B32>(output1, input, mask);
    Reg::Cast<T, float, kCastFloatToInput>(input, sum2, mask);
    Reg::StoreAlign<T, Reg::StoreDist::DIST_PACK_B32>(output2, input, mask);
    Reg::Cast<T, float, kCastFloatToInput>(input, sum3, mask);
    Reg::StoreAlign<T, Reg::StoreDist::DIST_PACK_B32>(output3, input, mask);
}

/** Store the 4 Post head slices and optionally accumulate squared rounded outputs for RMSMid. */
template <typename T, bool ACCUMULATE_SQUARES>
__simd_callee__ inline void StoreRmsNorm0PostHeads(__ubuf__ T* output0, __ubuf__ T* output1, __ubuf__ T* output2,
                                                   __ubuf__ T* output3, Reg::RegTensor<float>& sum0,
                                                   Reg::RegTensor<float>& sum1, Reg::RegTensor<float>& sum2,
                                                   Reg::RegTensor<float>& sum3, Reg::RegTensor<float>& squares01,
                                                   Reg::RegTensor<float>& squares23, Reg::RegTensor<T>& input,
                                                   Reg::MaskReg& mask, Reg::MaskReg& fullMask)
{
    if constexpr (ACCUMULATE_SQUARES) {
        Reg::Cast<T, float, kCastFloatToInput>(input, sum0, mask);
        Reg::StoreAlign<T, Reg::StoreDist::DIST_PACK_B32>(output0, input, mask);
        Reg::Cast<float, T, kCastInputToFloat>(sum0, input, mask);
        Reg::Mul(sum0, sum0, sum0, fullMask);
        Reg::Cast<T, float, kCastFloatToInput>(input, sum1, mask);
        Reg::StoreAlign<T, Reg::StoreDist::DIST_PACK_B32>(output1, input, mask);
        Reg::Cast<float, T, kCastInputToFloat>(sum1, input, mask);
        Reg::MulAddDst(sum0, sum1, sum1, fullMask);
        Reg::Add(squares01, squares01, sum0, fullMask);
        Reg::Cast<T, float, kCastFloatToInput>(input, sum2, mask);
        Reg::StoreAlign<T, Reg::StoreDist::DIST_PACK_B32>(output2, input, mask);
        Reg::Cast<float, T, kCastInputToFloat>(sum2, input, mask);
        Reg::Mul(sum2, sum2, sum2, fullMask);
        Reg::Cast<T, float, kCastFloatToInput>(input, sum3, mask);
        Reg::StoreAlign<T, Reg::StoreDist::DIST_PACK_B32>(output3, input, mask);
        Reg::Cast<float, T, kCastInputToFloat>(sum3, input, mask);
        Reg::MulAddDst(sum2, sum3, sum3, fullMask);
        Reg::Add(squares23, squares23, sum2, fullMask);
    } else {
        StoreFourPostHeads<T>(output0, output1, output2, output3, sum0, sum1, sum2, sum3, input, mask);
    }
}

/** Keep coefficients scalar; initialize the first FP16 residual product, otherwise use FP32 FMA. */
template <typename T, bool INITIALIZE = false>
__simd_callee__ inline void AccumulateScalarPostSource(__ubuf__ T* source, float w0, float w1, float w2, float w3,
                                                       Reg::RegTensor<float>& sum0, Reg::RegTensor<float>& sum1,
                                                       Reg::RegTensor<float>& sum2, Reg::RegTensor<float>& sum3,
                                                       Reg::MaskReg& mask)
{
    Reg::RegTensor<T> input;
    Reg::RegTensor<float> value;
    Reg::LoadAlign<T, Reg::LoadDist::DIST_UNPACK_B16>(input, source);
    Reg::Cast<float, T, kCastInputToFloat>(value, input, mask);
    if constexpr (INITIALIZE) {
        Reg::Muls(sum0, value, w0, mask);
        Reg::Muls(sum1, value, w1, mask);
        Reg::Muls(sum2, value, w2, mask);
        Reg::Muls(sum3, value, w3, mask);
    } else {
        Reg::Axpy(sum0, value, w0, mask);
        Reg::Axpy(sum1, value, w1, mask);
        Reg::Axpy(sum2, value, w2, mask);
        Reg::Axpy(sum3, value, w3, mask);
    }
}

/** Fuse x1 = Cast<T>(hOut * invRms * gamma0) into Post. Bypass uses hOut directly.
 * Load all heads before in-place stores. BF16 starts with hPost*x1, FP16 adds it last.
 * HAS_ROW_SQUARES reuses the caller's RMS0 sums. */
template <typename T, bool HAS_ROW_SQUARES = false, bool WITH_RMS0 = true>
__aicore__ inline void ComputeRmsNorm0PostNativeRow(__ubuf__ T* hOut, __ubuf__ RmsWeightType* gamma0, float epsilon,
                                                    __ubuf__ T* residual, __ubuf__ float* hPost, __ubuf__ float* hRes,
                                                    __ubuf__ T* output, uint32_t d, __ubuf__ float* sumScratch)
{
    const float meanScale = 1.0f / static_cast<float>(d);
    const uint16_t repeatTimes = static_cast<uint16_t>((d + kRegLaneRounding) / kRegFloatLanes);
    const uint16_t fullRepeats = static_cast<uint16_t>(d / kRegFloatLanes);
    const uint32_t fullElements = static_cast<uint32_t>(fullRepeats) * kRegFloatLanes;
    const uint32_t tailElements = d - fullElements;
    const uint16_t tailRepeats = static_cast<uint16_t>((tailElements + kRegLaneRounding) / kRegFloatLanes);
    if constexpr (WITH_RMS0 && !HAS_ROW_SQUARES) {
        ZeroFp32Values(sumScratch, 2U);
        AccumulateBlockedSquares<T>(hOut, d, sumScratch, sumScratch + 1U);
    }
    __VEC_SCOPE__
    {
        Reg::MaskReg fullMask = Compute::MaskForCount(kRegFloatLanes);
        const float post0 = hPost[0U];
        const float post1 = hPost[1U];
        const float post2 = hPost[2U];
        const float post3 = hPost[3U];
        const float w00 = hRes[0U];
        const float w01 = hRes[1U];
        const float w02 = hRes[2U];
        const float w03 = hRes[3U];
        const float w10 = hRes[4U];
        const float w11 = hRes[5U];
        const float w12 = hRes[6U];
        const float w13 = hRes[7U];
        const float w20 = hRes[8U];
        const float w21 = hRes[9U];
        const float w22 = hRes[10U];
        const float w23 = hRes[11U];
        const float w30 = hRes[12U];
        const float w31 = hRes[13U];
        const float w32 = hRes[14U];
        const float w33 = hRes[15U];
        Reg::RegTensor<T> input;
        Reg::RegTensor<float> value;
        Reg::RegTensor<float> gamma;
        Reg::RegTensor<float> inverse;
        Reg::RegTensor<float> scalarInverse;
        Reg::RegTensor<float> sum0;
        Reg::RegTensor<float> sum1;
        Reg::RegTensor<float> sum2;
        Reg::RegTensor<float> sum3;
        Reg::MaskReg mask;
        if constexpr (WITH_RMS0) {
            if constexpr (HAS_ROW_SQUARES) {
                InverseRmsRegister(sumScratch, meanScale, epsilon, scalarInverse);
            } else {
                InverseRmsRegister<true>(sumScratch, meanScale, epsilon, scalarInverse, sumScratch + 1U,
                                         static_cast<float>(d));
            }
            Reg::Duplicate(inverse, scalarInverse, fullMask);
        }
        auto residual0 = residual;
        auto residual1 = residual0 + d;
        auto residual2 = residual1 + d;
        auto residual3 = residual2 + d;
        auto output0 = output;
        auto output1 = output0 + d;
        auto output2 = output1 + d;
        auto output3 = output2 + d;
        if constexpr (IsSameType<T, bfloat16_t>::value && !WITH_RMS0) {
            Reg::RegTensor<T> in0, in1;
            Reg::RegTensor<float> v0, v1;
            for (uint16_t repeat = 0U; repeat < fullRepeats; ++repeat) {
                const uint32_t column = repeat * kRegCastVectorLanes;
                Reg::LoadAlign<T, Reg::LoadDist::DIST_UNPACK_B16>(in0, hOut + column);
                Reg::Cast<float, T, kCastInputToFloat>(v0, in0, fullMask);
                Reg::LoadAlign<T, Reg::LoadDist::DIST_UNPACK_B16>(in1, residual0 + column);
                Reg::Muls(sum0, v0, post0, fullMask);
                Reg::Muls(sum1, v0, post1, fullMask);
                Reg::Muls(sum2, v0, post2, fullMask);
                Reg::Muls(sum3, v0, post3, fullMask);
                Reg::Cast<float, T, kCastInputToFloat>(v1, in1, fullMask);
                Reg::LoadAlign<T, Reg::LoadDist::DIST_UNPACK_B16>(in0, residual1 + column);
                Reg::Axpy(sum0, v1, w00, fullMask);
                Reg::Axpy(sum1, v1, w01, fullMask);
                Reg::Axpy(sum2, v1, w02, fullMask);
                Reg::Axpy(sum3, v1, w03, fullMask);
                Reg::Cast<float, T, kCastInputToFloat>(v0, in0, fullMask);
                Reg::LoadAlign<T, Reg::LoadDist::DIST_UNPACK_B16>(in1, residual2 + column);
                Reg::Axpy(sum0, v0, w10, fullMask);
                Reg::Axpy(sum1, v0, w11, fullMask);
                Reg::Axpy(sum2, v0, w12, fullMask);
                Reg::Axpy(sum3, v0, w13, fullMask);
                Reg::Cast<float, T, kCastInputToFloat>(v1, in1, fullMask);
                Reg::LoadAlign<T, Reg::LoadDist::DIST_UNPACK_B16>(in0, residual3 + column);
                Reg::Axpy(sum0, v1, w20, fullMask);
                Reg::Axpy(sum1, v1, w21, fullMask);
                Reg::Axpy(sum2, v1, w22, fullMask);
                Reg::Axpy(sum3, v1, w23, fullMask);
                Reg::Cast<float, T, kCastInputToFloat>(v0, in0, fullMask);
                Reg::Axpy(sum0, v0, w30, fullMask);
                Reg::Axpy(sum1, v0, w31, fullMask);
                Reg::Axpy(sum2, v0, w32, fullMask);
                Reg::Axpy(sum3, v0, w33, fullMask);
                Reg::Cast<T, float, kCastFloatToInput>(in0, sum0, fullMask);
                Reg::Cast<T, float, kCastFloatToInput>(in1, sum1, fullMask);
                Reg::StoreAlign<T, Reg::StoreDist::DIST_PACK_B32>(output0 + column, in0, fullMask);
                Reg::Cast<T, float, kCastFloatToInput>(in0, sum2, fullMask);
                Reg::StoreAlign<T, Reg::StoreDist::DIST_PACK_B32>(output1 + column, in1, fullMask);
                Reg::Cast<T, float, kCastFloatToInput>(in1, sum3, fullMask);
                Reg::StoreAlign<T, Reg::StoreDist::DIST_PACK_B32>(output2 + column, in0, fullMask);
                Reg::StoreAlign<T, Reg::StoreDist::DIST_PACK_B32>(output3 + column, in1, fullMask);
            }
            for (uint16_t repeat = 0U; repeat < tailRepeats; ++repeat) {
                const uint32_t column = fullElements;
                mask = Compute::MaskForCount(tailElements);
                LoadRmsNorm0Value<T, WITH_RMS0>(hOut, gamma0, column, inverse, value, input, gamma, mask);
                Reg::Muls(sum0, value, post0, mask);
                Reg::Muls(sum1, value, post1, mask);
                Reg::Muls(sum2, value, post2, mask);
                Reg::Muls(sum3, value, post3, mask);
                AccumulateScalarPostSource<T>(residual0 + column, w00, w01, w02, w03, sum0, sum1, sum2, sum3, mask);
                AccumulateScalarPostSource<T>(residual1 + column, w10, w11, w12, w13, sum0, sum1, sum2, sum3, mask);
                AccumulateScalarPostSource<T>(residual2 + column, w20, w21, w22, w23, sum0, sum1, sum2, sum3, mask);
                AccumulateScalarPostSource<T>(residual3 + column, w30, w31, w32, w33, sum0, sum1, sum2, sum3, mask);
                StoreFourPostHeads<T>(output0 + column, output1 + column, output2 + column, output3 + column, sum0,
                                      sum1, sum2, sum3, input, mask);
            }
        } else {
            uint32_t remaining = d;
            for (uint16_t repeat = 0; repeat < repeatTimes; ++repeat) {
                const uint32_t column = repeat * kRegCastVectorLanes;
                mask = Reg::UpdateMask<float>(remaining);
                LoadRmsNorm0Value<T, WITH_RMS0>(hOut, gamma0, column, inverse, value, input, gamma, mask);
                if constexpr (IsSameType<T, bfloat16_t>::value) {
                    Reg::Muls(sum0, value, post0, mask);
                    Reg::Muls(sum1, value, post1, mask);
                    Reg::Muls(sum2, value, post2, mask);
                    Reg::Muls(sum3, value, post3, mask);
                    AccumulateScalarPostSource<T>(residual0 + column, w00, w01, w02, w03, sum0, sum1, sum2, sum3, mask);
                    AccumulateScalarPostSource<T>(residual1 + column, w10, w11, w12, w13, sum0, sum1, sum2, sum3, mask);
                    AccumulateScalarPostSource<T>(residual2 + column, w20, w21, w22, w23, sum0, sum1, sum2, sum3, mask);
                    AccumulateScalarPostSource<T>(residual3 + column, w30, w31, w32, w33, sum0, sum1, sum2, sum3, mask);
                } else {
                    AccumulateScalarPostSource<T, true>(residual0 + column, w00, w01, w02, w03, sum0, sum1, sum2, sum3,
                                                        mask);
                    AccumulateScalarPostSource<T, false>(residual1 + column, w10, w11, w12, w13, sum0, sum1, sum2, sum3,
                                                         mask);
                    AccumulateScalarPostSource<T, false>(residual2 + column, w20, w21, w22, w23, sum0, sum1, sum2, sum3,
                                                         mask);
                    AccumulateScalarPostSource<T, false>(residual3 + column, w30, w31, w32, w33, sum0, sum1, sum2, sum3,
                                                         mask);
                    // Keep the FP16 Post product separately rounded before adding to the residual sum.
                    Reg::RegTensor<float> postTerm;
                    Reg::Muls(postTerm, value, post0, mask);
                    Reg::Add(sum0, sum0, postTerm, mask);
                    Reg::Muls(postTerm, value, post1, mask);
                    Reg::Add(sum1, sum1, postTerm, mask);
                    Reg::Muls(postTerm, value, post2, mask);
                    Reg::Add(sum2, sum2, postTerm, mask);
                    Reg::Muls(postTerm, value, post3, mask);
                    Reg::Add(sum3, sum3, postTerm, mask);
                }
                StoreFourPostHeads<T>(output0 + column, output1 + column, output2 + column, output3 + column, sum0,
                                      sum1, sum2, sum3, input, mask);
            }
        }
    }
}

/** Process one contiguous repeat block of Post+Mid square accumulation with no runtime branches. */
template <typename T, bool WITH_RMS0>
__simd_callee__ inline void ComputeRmsNorm0PostWithMidBlock(
    __ubuf__ T* hOut, __ubuf__ RmsWeightType* gamma0, __ubuf__ T* residual, __ubuf__ T* output, uint32_t d,
    uint32_t head2, uint32_t head3, uint16_t blockStart, uint16_t blockRepeats, uint32_t& remaining,
    Reg::RegTensor<float>& inverse, Reg::RegTensor<float>& post0, Reg::RegTensor<float>& post1,
    Reg::RegTensor<float>& post2, Reg::RegTensor<float>& post3, Reg::RegTensor<float>& w00, Reg::RegTensor<float>& w01,
    Reg::RegTensor<float>& w02, Reg::RegTensor<float>& w03, Reg::RegTensor<float>& w10, Reg::RegTensor<float>& w11,
    Reg::RegTensor<float>& w12, Reg::RegTensor<float>& w13, Reg::RegTensor<float>& w20, Reg::RegTensor<float>& w21,
    Reg::RegTensor<float>& w22, Reg::RegTensor<float>& w23, Reg::RegTensor<float>& w30, Reg::RegTensor<float>& w31,
    Reg::RegTensor<float>& w32, Reg::RegTensor<float>& w33, Reg::MaskReg& fullMask, __ubuf__ float* partialOut)
{
    constexpr bool postFirst = IsSameType<T, bfloat16_t>::value;
    Reg::RegTensor<float> squares01;
    Reg::RegTensor<float> squares23;
    Reg::RegTensor<T> input;
    Reg::RegTensor<float> value;
    Reg::RegTensor<float> gamma;
    Reg::RegTensor<float> sum0;
    Reg::RegTensor<float> sum1;
    Reg::RegTensor<float> sum2;
    Reg::RegTensor<float> sum3;
    Reg::MaskReg mask;
    Reg::Duplicate(squares01, 0.0f, fullMask);
    Reg::Duplicate(squares23, 0.0f, fullMask);
    for (uint16_t step = 0U; step < blockRepeats; ++step) {
        const uint32_t column = static_cast<uint32_t>(blockStart + step) * kRegCastVectorLanes;
        mask = Reg::UpdateMask<float>(remaining);
        LoadRmsNorm0Value<T, WITH_RMS0>(hOut, gamma0, column, inverse, value, input, gamma, mask);
        if constexpr (postFirst) {
            AccumulatePostHeads<true>(value, post0, post1, post2, post3, sum0, sum1, sum2, sum3, mask);
        }
        auto src = residual + column;
        AccumulatePostSource<T, !postFirst>(src, w00, w01, w02, w03, sum0, sum1, sum2, sum3, mask);
        AccumulatePostSource<T>(src + d, w10, w11, w12, w13, sum0, sum1, sum2, sum3, mask);
        AccumulatePostSource<T>(src + head2, w20, w21, w22, w23, sum0, sum1, sum2, sum3, mask);
        AccumulatePostSource<T>(src + head3, w30, w31, w32, w33, sum0, sum1, sum2, sum3, mask);
        if constexpr (!postFirst) {
            AddPostSourceTerm(value, post0, post1, post2, post3, sum0, sum1, sum2, sum3, mask);
        }
        auto dst = output + column;
        StoreRmsNorm0PostHeads<T, true>(dst, dst + d, dst + head2, dst + head3, sum0, sum1, sum2, sum3, squares01,
                                        squares23, input, mask, fullMask);
    }
    Reg::RegTensor<float> reduced = ReduceSquarePair(squares01, squares23, fullMask);
    Reg::Store<float>(partialOut, reduced, 1U);
}

/** Post[n] = Cast<T>(hPost[n] * x1 + sum_j hRes[j,n] * residual[j]). Read all heads before overwriting.
 * Mid squares rounded Post. DEFER_FOLD keeps block sums and PANEL_MID stores them by [block, token]. */
template <typename T, bool WITH_RMS0, bool PANEL_MID, bool HAS_TAIL>
__simd_vf__ inline void ComputeRmsNorm0PostWithMidRowVf(__ubuf__ T* hOut, __ubuf__ RmsWeightType* gamma0, float epsilon,
                                                        __ubuf__ T* residual, __ubuf__ float* hPost,
                                                        __ubuf__ float* hRes, __ubuf__ T* output, uint32_t d,
                                                        __ubuf__ float* sumScratch, __ubuf__ float* blockPartials,
                                                        float meanScale, uint16_t fullBlocks, uint16_t tailRepeats)
{
    constexpr uint16_t repeatsPerBlock = PANEL_MID ? kMidBlockWidth / kRegFloatLanes : kMidSquareBlockRepeats;
    constexpr uint32_t partialStride = PANEL_MID ? kMidStatsStride : 1U;
    Reg::MaskReg fullMask = Compute::MaskForCount(kRegFloatLanes);
    Reg::RegTensor<float> post0, post1, post2, post3;
    Reg::RegTensor<float> w00, w01, w02, w03;
    Reg::RegTensor<float> w10, w11, w12, w13;
    Reg::RegTensor<float> w20, w21, w22, w23;
    Reg::RegTensor<float> w30, w31, w32, w33;
    Reg::RegTensor<float> inverse;
    Reg::RegTensor<float> scalarInverse;
    if constexpr (WITH_RMS0) {
        InverseRmsRegister<true>(sumScratch, meanScale, epsilon, scalarInverse, sumScratch + 1U, static_cast<float>(d));
        Reg::Duplicate(inverse, scalarInverse, fullMask);
    }
    BroadcastPostWeights(hPost, post0, post1, post2, post3);
    BroadcastPostWeights(hRes, w00, w01, w02, w03);
    BroadcastPostWeights(hRes + 4U, w10, w11, w12, w13);
    BroadcastPostWeights(hRes + 8U, w20, w21, w22, w23);
    BroadcastPostWeights(hRes + 12U, w30, w31, w32, w33);
    const auto head2 = 2U * d;
    const auto head3 = 3U * d;
    uint32_t remaining = d;
    for (uint16_t block = 0U; block < fullBlocks; ++block) {
        const uint16_t blockStart = static_cast<uint16_t>(block * repeatsPerBlock);
        ComputeRmsNorm0PostWithMidBlock<T, WITH_RMS0>(hOut, gamma0, residual, output, d, head2, head3, blockStart,
                                                      repeatsPerBlock, remaining, inverse, post0, post1, post2, post3,
                                                      w00, w01, w02, w03, w10, w11, w12, w13, w20, w21, w22, w23, w30,
                                                      w31, w32, w33, fullMask, blockPartials + block * partialStride);
    }
    if constexpr (HAS_TAIL) {
        const uint16_t blockStart = static_cast<uint16_t>(fullBlocks * repeatsPerBlock);
        ComputeRmsNorm0PostWithMidBlock<T, WITH_RMS0>(hOut, gamma0, residual, output, d, head2, head3, blockStart,
                                                      tailRepeats, remaining, inverse, post0, post1, post2, post3, w00,
                                                      w01, w02, w03, w10, w11, w12, w13, w20, w21, w22, w23, w30, w31,
                                                      w32, w33, fullMask, blockPartials + fullBlocks * partialStride);
    }
}

template <typename T, bool HAS_ROW_SQUARES = false, bool WITH_RMS0 = true, bool DEFER_FOLD = false,
          bool PANEL_MID = false>
__aicore__ inline void ComputeRmsNorm0PostWithMidRow(__ubuf__ T* hOut, __ubuf__ RmsWeightType* gamma0, float epsilon,
                                                     __ubuf__ T* residual, __ubuf__ float* hPost, __ubuf__ float* hRes,
                                                     __ubuf__ T* output, uint32_t d, __ubuf__ float* sumScratch,
                                                     __ubuf__ float* sumSquares = nullptr)
{
    const float meanScale = 1.0f / static_cast<float>(d);
    const uint16_t repeatTimes = static_cast<uint16_t>((d + kRegLaneRounding) / kRegFloatLanes);
    if (repeatTimes == 0U) {
        return;
    }
    constexpr uint16_t repeatsPerBlock = PANEL_MID ? kMidBlockWidth / kRegFloatLanes : kMidSquareBlockRepeats;
    const uint16_t fullBlocks = static_cast<uint16_t>(repeatTimes / repeatsPerBlock);
    const uint16_t tailRepeats = static_cast<uint16_t>(repeatTimes % repeatsPerBlock);
    const uint16_t blockCount = static_cast<uint16_t>(fullBlocks + (tailRepeats != 0U ? 1U : 0U));
    __ubuf__ float* blockPartials = PANEL_MID ? sumSquares : sumSquares + kMidPartialOffset;
    if constexpr (WITH_RMS0 && !HAS_ROW_SQUARES) {
        ZeroFp32Values(sumScratch, 2U);
        AccumulateBlockedSquares<T>(hOut, d, sumScratch, sumScratch + 1U);
    }
    if (tailRepeats == 0U) {
        asc_vf_call<ComputeRmsNorm0PostWithMidRowVf<T, WITH_RMS0, PANEL_MID, false>>(
            hOut, gamma0, epsilon, residual, hPost, hRes, output, d, sumScratch, blockPartials, meanScale, fullBlocks,
            0U);
    } else {
        asc_vf_call<ComputeRmsNorm0PostWithMidRowVf<T, WITH_RMS0, PANEL_MID, true>>(
            hOut, gamma0, epsilon, residual, hPost, hRes, output, d, sumScratch, blockPartials, meanScale, fullBlocks,
            tailRepeats);
    }
    if constexpr (!DEFER_FOLD) {
        FoldScalarPartialsCompensated(blockPartials, blockCount, sumSquares, sumSquares + 1U);
    }
}

template <typename T, bool ACCUMULATE_SQUARES = false, bool HAS_ROW_SQUARES = false, bool WITH_RMS0 = true>
__aicore__ inline void ComputeRmsNorm0PostRow(__ubuf__ T* hOut, __ubuf__ RmsWeightType* gamma0, float epsilon,
                                              __ubuf__ T* residual, __ubuf__ float* hPost, __ubuf__ float* hRes,
                                              __ubuf__ T* output, uint32_t d, __ubuf__ float* sumScratch,
                                              __ubuf__ float* sumSquares = nullptr)
{
    if constexpr (ACCUMULATE_SQUARES) {
        ComputeRmsNorm0PostWithMidRow<T, HAS_ROW_SQUARES, WITH_RMS0>(hOut, gamma0, epsilon, residual, hPost, hRes,
                                                                     output, d, sumScratch, sumSquares);
    } else {
        ComputeRmsNorm0PostNativeRow<T, HAS_ROW_SQUARES, WITH_RMS0>(hOut, gamma0, epsilon, residual, hPost, hRes,
                                                                    output, d, sumScratch);
    }
}

} // namespace MegaMhc::Compute

#endif // OPS_TRANSFORMER_MHC_MEGA_MHC_RMS_NORM_0_MHC_POST_H
