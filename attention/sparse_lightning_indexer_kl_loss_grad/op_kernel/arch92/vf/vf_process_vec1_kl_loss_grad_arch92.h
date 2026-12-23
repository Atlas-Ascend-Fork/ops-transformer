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
 * \file vf_process_vec1_kl_loss_grad_arch92.h
 * \brief
 */
#ifndef VF_PROCESS_VEC1_KL_LOSS_GRAD_ARCH92_H
#define VF_PROCESS_VEC1_KL_LOSS_GRAD_ARCH92_H

#include "kernel_tensor.h"
#include "vf_reduce_sum_kl_loss_grad_arch92.h"

namespace AscendC {
constexpr uint16_t REDUCE_SIZE = 1;
constexpr uint32_t floatRepSize = 64;
using namespace Reg;

constexpr static AscendC::Reg::CastTrait castTraitB162B32Odd = {
    AscendC::Reg::RegLayout::ONE,
    AscendC::Reg::SatMode::UNKNOWN,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::UNKNOWN,
};
constexpr static AscendC::Reg::CastTrait castTraitB162B32Even = {
    AscendC::Reg::RegLayout::ZERO,
    AscendC::Reg::SatMode::UNKNOWN,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::UNKNOWN,
};

__simd_callee__ inline void PermuteKeyPairValues(RegTensor<float>& result, RegTensor<float>& input,
                                                 __ubuf__ int32_t* indices, MaskReg& all)
{
    RegTensor<int32_t> tags, even, odd;
    RegTensor<uint32_t> lane, neighbor, permutation, one;
    MaskReg reverse, pairs, unused;
    LoadAlign(tags, indices);
    DeInterleave(even, odd, tags, tags);
    CompareScalar<int32_t, CMPMODE::LT>(reverse, even, int32_t(-1), all);
    Interleave<int32_t>(pairs, unused, reverse, reverse);
    Arange<int32_t>(reinterpret_cast<RegTensor<int32_t>&>(lane), int32_t(0));
    Duplicate(one, uint32_t(1));
    Xor(neighbor, lane, one, all);
    Select(permutation, neighbor, lane, pairs);
    Gather<float, uint32_t>(result, input, permutation);
}

template <typename T, typename INPUT_T, bool SkipEmptyHalf = false>
__simd_vf__ inline void ProcessVec1BasicVF(__ubuf__ T* dstUb, __ubuf__ T* srcUb, __ubuf__ INPUT_T* weightUb,
                                           const uint32_t m, const uint32_t nBaseSize, const uint32_t validSize,
                                           __ubuf__ int32_t* pairTags)
{
    MaskReg full = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> zero;
    Duplicate(zero, 0.0f);
    for (uint16_t col = 0; col < nBaseSize; col += floatRepSize) {
        uint32_t remaining = validSize > col ? validSize - col : 0;
        if constexpr (SkipEmptyHalf) {
            if (remaining == 0) {
                StoreAlign(dstUb + col, zero, full);
                continue;
            }
        }
        MaskReg valid = UpdateMask<float>(remaining);
        RegTensor<float> sum;
        Duplicate(sum, 0.0f);
        for (uint16_t row = 0; row < m; ++row) {
            RegTensor<float> weight;
            RegTensor<float> value;
            RegTensor<float> masked;
            RegTensor<float> product;
            RegTensor<INPUT_T> weight16;
            if constexpr (IsSameType<INPUT_T, float>::value) {
                LoadAlign<INPUT_T, Reg::LoadDist::DIST_BRC_B32>(weight, weightUb + row);
            } else {
                LoadAlign<INPUT_T, Reg::LoadDist::DIST_BRC_B16>(weight16, weightUb + row);
                Cast<float, INPUT_T, castTraitB162B32Even>(weight, weight16, full);
            }
            LoadAlign(value, srcUb + row * nBaseSize + col);
            Select(masked, value, zero, valid);
            Max(masked, masked, zero, full);
            Mul(product, masked, weight, full);
            Add(sum, sum, product, full);
        }
        __ubuf__ T* dst = dstUb + col;
        if (pairTags != nullptr) {
            RegTensor<float> originalOrder;
            PermuteKeyPairValues(originalOrder, sum, pairTags + col, full);
            StoreAlign(dst, originalOrder, full);
        } else {
            StoreAlign(dst, sum, full);
        }
    }
}

template <typename T, typename INPUT_T, bool SkipEmptyHalf = false>
__aicore__ inline void ProcessVec1Vf(const LocalTensor<T>& dstTensor, const LocalTensor<T>& srcTensor,
                                     const LocalTensor<INPUT_T>& weightTensor, const uint32_t m,
                                     const uint32_t nBaseSize, const uint32_t validSize, __ubuf__ int32_t* pairTags)
{
    __ubuf__ T* dstUb = (__ubuf__ T*)dstTensor.GetPhyAddr();
    __ubuf__ T* srcUb = (__ubuf__ T*)srcTensor.GetPhyAddr();
    __ubuf__ INPUT_T* weightUb = (__ubuf__ INPUT_T*)weightTensor.GetPhyAddr();

    ProcessVec1BasicVF<T, INPUT_T, SkipEmptyHalf>(dstUb, srcUb, weightUb, m, nBaseSize, validSize, pairTags);
}

// Process both 64-key registers with the same head weight and preserve head reduction order.
__simd_vf__ inline void ReduceFullHeadTile(__ubuf__ float* dst, __ubuf__ float* src, __ubuf__ float* weights)
{
    MaskReg all = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> zero, leftSum, rightSum;
    Duplicate(zero, 0.0f);
    Duplicate(leftSum, 0.0f);
    Duplicate(rightSum, 0.0f);
    for (uint16_t head = 0; head < floatRepSize; ++head) {
        RegTensor<float> left, right, weight;
        LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(weight, weights + head);
        LoadAlign(left, src + head * (2 * floatRepSize));
        LoadAlign(right, src + head * (2 * floatRepSize) + floatRepSize);
        Max(left, left, zero, all);
        Max(right, right, zero, all);
        Mul(left, left, weight, all);
        Mul(right, right, weight, all);
        Add(leftSum, leftSum, left, all);
        Add(rightSum, rightSum, right, all);
    }
    StoreAlign(dst, leftSum, all);
    StoreAlign(dst + floatRepSize, rightSum, all);
}

// Compensated head-weighted ReLU score accumulation for deterministic BF16 rows.
__simd_vf__ inline void GradScores(__ubuf__ float* hi, __ubuf__ float* lo, __ubuf__ float* raw, __ubuf__ float* weights,
                                   uint32_t heads, uint32_t keys)
{
    MaskReg all = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> zero;
    Duplicate(zero, 0.0f);
    for (uint16_t chunk = 0; chunk < (keys + 63) / 64; ++chunk) {
        RegTensor<float> high, low;
        Duplicate(high, 0.0f);
        Duplicate(low, 0.0f);
        for (uint16_t h = 0; h < heads; ++h) {
            RegTensor<float> x, weight, product, productError, error;
            LoadAlign(x, raw + h * 128 + chunk * 64);
            Max(x, x, zero, all);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(weight, weights + h);
            Mul(product, x, weight, all);
            Sub(productError, zero, product, all);
            MulAddDst(productError, x, weight, all);
            GradTwoSum(high, error, high, product, all);
            Add(low, low, error, all);
            Add(low, low, productError, all);
        }
        StoreAlign(hi + chunk * 64, high, all);
        StoreAlign(lo + chunk * 64, low, all);
    }
}
} // namespace AscendC

#endif // VF_PROCESS_VEC1_KL_LOSS_GRAD_ARCH92_H
