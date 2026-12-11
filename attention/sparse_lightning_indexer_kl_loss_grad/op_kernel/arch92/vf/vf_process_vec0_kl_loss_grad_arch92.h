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
 * \file vf_process_vec0_kl_loss_grad_arch92.h
 * \brief
 */
#ifndef VF_PROCESS_VEC0_KL_LOSS_GRAD_ARCH92_H
#define VF_PROCESS_VEC0_KL_LOSS_GRAD_ARCH92_H

#include "kernel_tensor.h"

namespace AscendC {
using namespace Reg;

static constexpr uint32_t FLOAT_REP_SIZE_128 = 128;

template <typename INPUT_T>
__simd_vf__ inline void Ub2UbNd2Nz128(__ubuf__ INPUT_T* dstUb, __ubuf__ INPUT_T* srcUb, uint32_t m, uint32_t n)
{
    RegTensor<INPUT_T> vreg_input_x1;
    uint32_t blockStride = m;
    uint32_t repeatStride = 1;
    uint32_t repeatSize = (uint32_t)128ULL;
    MaskReg preg16 = UpdateMask<uint16_t>(repeatSize);
    for (uint16_t i = 0; i < m; ++i) {
        LoadAlign(vreg_input_x1, srcUb + i * n);
        StoreAlign<INPUT_T, Reg::DataCopyMode::DATA_BLOCK_COPY, Reg::PostLiteral::POST_MODE_UPDATE>(
            ((__ubuf__ INPUT_T*&)dstUb), vreg_input_x1, blockStride, repeatStride, preg16);
    }
}

template <typename INPUT_T>
__simd_vf__ inline void Ub2UbNd2Nz512(__ubuf__ INPUT_T* dstUb, __ubuf__ INPUT_T* srcUb, uint32_t m, uint32_t n)
{
    RegTensor<INPUT_T> vreg_input_x1;
    RegTensor<INPUT_T> vreg_input_x2;
    RegTensor<INPUT_T> vreg_input_x3;
    RegTensor<INPUT_T> vreg_input_x4;
    uint32_t blockStride = m;
    uint32_t repeatStride = 1;
    uint32_t repeatSize = (uint32_t)128ULL;
    MaskReg preg16 = UpdateMask<uint16_t>(repeatSize);
    __ubuf__ INPUT_T* dstUb2 = dstUb + m * FLOAT_REP_SIZE_128;
    __ubuf__ INPUT_T* dstUb3 = dstUb + m * FLOAT_REP_SIZE_128 * 2;
    __ubuf__ INPUT_T* dstUb4 = dstUb + m * FLOAT_REP_SIZE_128 * 3;
    for (uint16_t i = 0; i < m; ++i) {
        LoadAlign(vreg_input_x1, srcUb + i * n);
        LoadAlign(vreg_input_x2, srcUb + i * n + FLOAT_REP_SIZE_128);
        LoadAlign(vreg_input_x3, srcUb + i * n + FLOAT_REP_SIZE_128 * 2);
        LoadAlign(vreg_input_x4, srcUb + i * n + FLOAT_REP_SIZE_128 * 3);
        StoreAlign<INPUT_T, Reg::DataCopyMode::DATA_BLOCK_COPY, Reg::PostLiteral::POST_MODE_UPDATE>(
            ((__ubuf__ INPUT_T*&)dstUb), vreg_input_x1, blockStride, repeatStride, preg16);
        StoreAlign<INPUT_T, Reg::DataCopyMode::DATA_BLOCK_COPY, Reg::PostLiteral::POST_MODE_UPDATE>(
            ((__ubuf__ INPUT_T*&)dstUb2), vreg_input_x2, blockStride, repeatStride, preg16);
        StoreAlign<INPUT_T, Reg::DataCopyMode::DATA_BLOCK_COPY, Reg::PostLiteral::POST_MODE_UPDATE>(
            ((__ubuf__ INPUT_T*&)dstUb3), vreg_input_x3, blockStride, repeatStride, preg16);
        StoreAlign<INPUT_T, Reg::DataCopyMode::DATA_BLOCK_COPY, Reg::PostLiteral::POST_MODE_UPDATE>(
            ((__ubuf__ INPUT_T*&)dstUb4), vreg_input_x4, blockStride, repeatStride, preg16);
    }
}

template <typename INPUT_T>
__aicore__ inline void Ub2UbNd2Nz(const LocalTensor<INPUT_T>& dstTensor, const LocalTensor<INPUT_T>& srcTensor,
                                  uint32_t m, uint32_t n)
{
    __ubuf__ INPUT_T* dstUb = (__ubuf__ INPUT_T*)dstTensor.GetPhyAddr();
    __ubuf__ INPUT_T* srcUb = (__ubuf__ INPUT_T*)srcTensor.GetPhyAddr();
    if (n == 512) {
        Ub2UbNd2Nz512<INPUT_T>(dstUb, srcUb, m, n);
    }
    if (n == 64 || n == 128) {
        Ub2UbNd2Nz128<INPUT_T>(dstUb, srcUb, m, n);
    }
}

// A tagged even lane stores ~high; its odd lane still holds low. -1 remains padding.
template <bool BuildDescriptors = false>
__simd_vf__ inline void MarkDescendingKeyPairs(__ubuf__ int32_t* indices, uint32_t chunks, int32_t limit,
                                               __ubuf__ int32_t* descriptors = nullptr,
                                               __ubuf__ uint32_t* flags = nullptr)
{
    constexpr int32_t maxGap = (INT32_MAX - 1) / (128 * sizeof(float)) + 1;
    MaskReg all = CreateMask<int32_t, MaskPattern::ALL>();
    RegTensor<int32_t> input, even, odd, gap, tag, encoded, unused, minusOne;
    Duplicate(minusOne, int32_t(-1));
    for (uint16_t i = 0; i < chunks; ++i) {
        LoadAlign(input, indices + i * 64);
        Max(input, input, minusOne, all);
        DeInterleave(even, odd, input, input);
        MaskReg reverse, valid;
        Compare<int32_t, CMPMODE::GT>(reverse, even, odd, all);
        CompareScalar<int32_t, CMPMODE::LT>(valid, even, limit, all);
        And(reverse, reverse, valid, all);
        CompareScalar<int32_t, CMPMODE::GE>(valid, odd, int32_t(0), all);
        And(reverse, reverse, valid, all);
        Sub(gap, even, odd, all);
        CompareScalar<int32_t, CMPMODE::LE>(valid, gap, maxGap, all);
        And(reverse, reverse, valid, all);
        Sub(tag, minusOne, even, all);
        Select(encoded, tag, even, reverse);
        Interleave(input, unused, encoded, odd);
        StoreAlign(indices + i * 64, input, all);
        if constexpr (BuildDescriptors) {
            RegTensor<int32_t> low, high, skipped;
            Select(low, odd, even, reverse);
            Select(high, even, odd, reverse);
            Sub(gap, high, low, all);
            Add(skipped, gap, minusOne, all);
            Interleave(input, unused, low, skipped);
            StoreAlign(descriptors + i * 64, input, all);

            // A compact DMA stride is in 32-byte blocks. FP32 dK has the larger row.
            // Extended DataCopyPad avoids spanning the final valid key at a tensor boundary.
            constexpr int32_t compactGap = UINT16_MAX / (128 * sizeof(float) / 32) + 1;
            const int32_t pairLimit = (limit <= compactGap + 1) ? limit : (limit - 1);
            MaskReg eligible;
            CompareScalar<int32_t, CMPMODE::GE>(eligible, low, int32_t(0), all);
            CompareScalar<int32_t, CMPMODE::LT>(valid, high, pairLimit, all);
            And(eligible, eligible, valid, all);
            Compare<int32_t, CMPMODE::GT>(valid, high, low, all);
            And(eligible, eligible, valid, all);
            CompareScalar<int32_t, CMPMODE::LE>(valid, gap, maxGap, all);
            And(eligible, eligible, valid, all);
            RegTensor<uint32_t> kind, zero, one, two;
            Duplicate(zero, uint32_t(0));
            Duplicate(one, uint32_t(1));
            Duplicate(two, uint32_t(2));
            CompareScalar<int32_t, CMPMODE::LE>(valid, gap, compactGap, all);
            Select(kind, zero, one, valid);
            Select(kind, kind, two, eligible);
            Reduce<ReduceType::MAX>(kind, kind, all);
            StoreAlign<uint32_t, StoreDist::DIST_FIRST_ELEMENT_B32>(flags + i, kind, all);
        }
    }
}

// Mark only the physical prefix. A full sum proves injectivity as well as bounds.
__simd_vf__ inline void MarkPhysicalPrefix(__ubuf__ float* marks, __ubuf__ uint32_t* indices, uint32_t length)
{
    RegTensor<float> one;
    RegTensor<uint32_t> zeroIdx;
    Duplicate(one, 1.0f);
    Duplicate(zeroIdx, uint32_t(0));
    for (uint16_t start = 0; start < length; start += 64) {
        uint32_t remaining = length - start;
        auto active = UpdateMask<uint32_t>(remaining);
        RegTensor<uint32_t> key, safeKey;
        MaskReg valid;
        LoadAlign(key, indices + start);
        CompareScalar<uint32_t, CMPMODE::LT>(valid, key, length, active);
        Select(safeKey, key, zeroIdx, valid);
        DataCopyScatter(marks, one, safeKey, valid);
    }
}

template <bool ToPhysical>
__simd_vf__ inline void MapPhysicalPrefix(__ubuf__ float* dst, __ubuf__ float* src, __ubuf__ uint32_t* indices,
                                          uint32_t length)
{
    RegTensor<uint32_t> zeroIdx;
    Duplicate(zeroIdx, uint32_t(0));
    for (uint16_t start = 0; start < length; start += 64) {
        uint32_t remaining = length - start;
        auto active = UpdateMask<uint32_t>(remaining);
        RegTensor<uint32_t> key, safeKey;
        RegTensor<float> value;
        MaskReg valid;
        LoadAlign(key, indices + start);
        CompareScalar<uint32_t, CMPMODE::LT>(valid, key, length, active);
        Select(safeKey, key, zeroIdx, valid);
        if constexpr (ToPhysical) {
            LoadAlign(value, src + start);
            DataCopyScatter(dst, value, safeKey, valid);
        } else {
            DataCopyGather(value, src, safeKey, valid);
            StoreAlign(dst + start, value, active);
        }
    }
}
} // namespace AscendC

#endif // VF_PROCESS_VEC0_KL_LOSS_GRAD_ARCH92_H
