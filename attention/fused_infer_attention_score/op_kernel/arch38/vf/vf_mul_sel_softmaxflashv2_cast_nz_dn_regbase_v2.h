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
 * \file vf_mul_sel_softmaxflashv2_cast_nz_dn_regbase_v2.h
 * \brief RegBase softmax VF implementation for the DN (transposed) layout, covering NoUpdate and Update.
 */

#ifndef MUL_SEL_SOFTMAXFLASHV2_CAST_NZ_DN_REGBASE_V2_H_
#define MUL_SEL_SOFTMAXFLASHV2_CAST_NZ_DN_REGBASE_V2_H_
#include "kernel_tensor.h"
#include "vf_store_exp.h"
namespace FaVectorApi {
using namespace AscendC;

constexpr Reg::CastTrait castTraitInt8 = {Reg::RegLayout::ZERO, Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING,
                                          RoundMode::CAST_RINT};
constexpr Reg::CastTrait castTraitSumEven = {Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING,
                                             RoundMode::UNKNOWN};
constexpr Reg::CastTrait castTraitSumOdd = {Reg::RegLayout::ONE, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING,
                                            RoundMode::UNKNOWN};

// Fill the tail (originN..ubN) with minValue, reduce the row max over the whole DN row, then scale by `scale`;
// the result is left in max0a.
template <typename T, uint16_t ubN>
__simd_callee__ inline void SoftmaxVfDnMaxPass(Reg::RegTensor<T>& max0a, __ubuf__ T* inputXLocalUB,
                                               const uint32_t originN, const uint32_t m, const T minValue,
                                               const T scale, Reg::MaskReg& pregAllB16)
{
    Reg::RegTensor<T> src00a;
    Reg::RegTensor<T> src00b;
    Reg::RegTensor<T> src01a;
    Reg::RegTensor<T> src01b;
    Reg::RegTensor<T> src02a;
    Reg::RegTensor<T> src02b;
    Reg::RegTensor<T> src03a;
    Reg::RegTensor<T> src03b;
    Reg::RegTensor<T> max1a;
    Reg::RegTensor<T> max2a;
    Reg::RegTensor<T> max3a;
    Reg::RegTensor<T> max0b;
    Reg::RegTensor<T> max1b;
    Reg::RegTensor<T> max2b;
    Reg::RegTensor<T> max3b;
    Reg::RegTensor<T> vregMin;

    Reg::Duplicate<T, T>(max0a, minValue);
    Reg::Duplicate<T, T>(max0b, minValue);
    Reg::Duplicate<T, T>(max1a, minValue);
    Reg::Duplicate<T, T>(max1b, minValue);
    Reg::Duplicate<T, T>(max2a, minValue);
    Reg::Duplicate<T, T>(max2b, minValue);
    Reg::Duplicate<T, T>(max3a, minValue);
    Reg::Duplicate<T, T>(max3b, minValue);
    Reg::Duplicate<T, T>(vregMin, minValue);

    for (uint16_t i = originN; i < ubN; ++i) {
        Reg::DataCopy<T, Reg::StoreDist::DIST_NORM_B32>(inputXLocalUB + i * m, vregMin, pregAllB16);
    }
    mem_bar(VST_VLD);

    __ubuf__ T* src0UbA = inputXLocalUB;
    __ubuf__ T* src0UbB = inputXLocalUB + m;
    __ubuf__ T* src0Ub1A = src0UbA + m * 2;
    __ubuf__ T* src0Ub1B = src0UbA + m * 3;
    __ubuf__ T* src0Ub2A = src0UbA + m * 4;
    __ubuf__ T* src0Ub2B = src0UbA + m * 5;
    __ubuf__ T* src0Ub3A = src0UbA + m * 6;
    __ubuf__ T* src0Ub3B = src0UbA + m * 7;

    for (uint16_t iterM = 0; iterM < uint16_t(ubN / 8); ++iterM) {
        auto aReg = AscendC::Reg::CreateAddrReg<T>(iterM, m * 8);
        Reg::DataCopy<T, Reg::LoadDist::DIST_NORM>(src00a, src0UbA, aReg);
        Reg::Max<T, Reg::MaskMergeMode::ZEROING>(max0a, max0a, src00a, pregAllB16);
        Reg::DataCopy<T, Reg::LoadDist::DIST_NORM>(src00b, src0UbB, aReg);
        Reg::Max<T, Reg::MaskMergeMode::ZEROING>(max0b, max0b, src00b, pregAllB16);
        Reg::DataCopy<T, Reg::LoadDist::DIST_NORM>(src01a, src0Ub1A, aReg);
        Reg::Max<T, Reg::MaskMergeMode::ZEROING>(max1a, max1a, src01a, pregAllB16);
        Reg::DataCopy<T, Reg::LoadDist::DIST_NORM>(src01b, src0Ub1B, aReg);
        Reg::Max<T, Reg::MaskMergeMode::ZEROING>(max1b, max1b, src01b, pregAllB16);
        Reg::DataCopy<T, Reg::LoadDist::DIST_NORM>(src02a, src0Ub2A, aReg);
        Reg::Max<T, Reg::MaskMergeMode::ZEROING>(max2a, max2a, src02a, pregAllB16);
        Reg::DataCopy<T, Reg::LoadDist::DIST_NORM>(src02b, src0Ub2B, aReg);
        Reg::Max<T, Reg::MaskMergeMode::ZEROING>(max2b, max2b, src02b, pregAllB16);
        Reg::DataCopy<T, Reg::LoadDist::DIST_NORM>(src03a, src0Ub3A, aReg);
        Reg::Max<T, Reg::MaskMergeMode::ZEROING>(max3a, max3a, src03a, pregAllB16);
        Reg::DataCopy<T, Reg::LoadDist::DIST_NORM>(src03b, src0Ub3B, aReg);
        Reg::Max<T, Reg::MaskMergeMode::ZEROING>(max3b, max3b, src03b, pregAllB16);
    }
    Reg::Max<T, Reg::MaskMergeMode::ZEROING>(max0a, max0a, max1a, pregAllB16);
    Reg::Max<T, Reg::MaskMergeMode::ZEROING>(max0b, max0b, max1b, pregAllB16);
    Reg::Max<T, Reg::MaskMergeMode::ZEROING>(max2a, max2a, max3a, pregAllB16);
    Reg::Max<T, Reg::MaskMergeMode::ZEROING>(max2b, max2b, max3b, pregAllB16);
    Reg::Max<T, Reg::MaskMergeMode::ZEROING>(max0a, max0a, max2a, pregAllB16);
    Reg::Max<T, Reg::MaskMergeMode::ZEROING>(max0b, max0b, max2b, pregAllB16);
    Reg::Max<T, Reg::MaskMergeMode::ZEROING>(max0a, max0a, max0b, pregAllB16);
    Reg::Muls<T, T, Reg::MaskMergeMode::ZEROING>(max0a, max0a, scale, pregAllB16);
}

// Compute exp(x - max) scaled by quantScale1, stored to xExp/xExp1; the exp sum (split into even/odd lanes) is
// accumulated into vregXSum0Even/vregXSum0Odd.
template <typename T, typename T2, uint16_t ubN>
__simd_callee__ inline void SoftmaxVfDnExpSumPass(__ubuf__ T2*& xExp, __ubuf__ T2*& xExp1, __ubuf__ T* inputXLocalUB,
                                                  Reg::RegTensor<T>& max0a, Reg::RegTensor<float>& vregXSum0Even,
                                                  Reg::RegTensor<float>& vregXSum0Odd, const uint32_t m, const T scale,
                                                  float quantScale1, const uint16_t blockStride,
                                                  Reg::MaskReg& pregAllB16, Reg::MaskReg& pregAllB32,
                                                  Reg::MaskReg& pregStoreLen)
{
    constexpr uint16_t repeatStride = 1;
    if constexpr (IsSameType<T2, int8_t>::value) {
        Reg::RegTensor<T> vregXF32a;
        Reg::RegTensor<T> vregXF32b;
        Reg::RegTensor<T> vregXF321a;
        Reg::RegTensor<T> vregXF321b;
        Reg::RegTensor<T> vregXExpEven;
        Reg::RegTensor<T> vregXExpOdd;
        Reg::RegTensor<T> vregXExpEven1;
        Reg::RegTensor<T> vregXExpOdd1;
        Reg::RegTensor<half> vregMulsResEven;
        Reg::RegTensor<half> vregMulsResOdd;
        Reg::RegTensor<half> vregMulsResEven1;
        Reg::RegTensor<half> vregMulsResOdd1;
        Reg::RegTensor<T2> vregXExpEvenF16;
        Reg::RegTensor<T2> vregXExpOddF16;
        Reg::RegTensor<T2> vregXExpEvenF161;
        Reg::RegTensor<T2> vregXExpOddF161;
        Reg::RegTensor<T2> vregXExpF16Pack;
        Reg::RegTensor<T2> vregXExpF16Packa;
        Reg::RegTensor<T2> vregXExpF161Pack;
        Reg::RegTensor<T2> vregXExpF161Packa;
        Reg::RegTensor<T> vregXSumEven;
        Reg::RegTensor<T> vregXSumOdd;
        Reg::RegTensor<T> vregXSum1Even;
        Reg::RegTensor<T> vregXSum1Odd;
        Reg::RegTensor<T> vregXSum0;
        Reg::RegTensor<T> vregXSum1;

        Reg::Duplicate<T, T>(vregXSumEven, 0);
        Reg::Duplicate<T, T>(vregXSumOdd, 0);
        Reg::Duplicate<T, T>(vregXSum1Even, 0);
        Reg::Duplicate<T, T>(vregXSum1Odd, 0);

        for (uint16_t i0 = 0; i0 < uint16_t(ubN / 4); ++i0) {
            auto aReg = AscendC::Reg::CreateAddrReg<T>(i0, m);
            Reg::DataCopy<T, Reg::LoadDist::DIST_NORM>(vregXF32a, inputXLocalUB, aReg);
            Reg::DataCopy<T, Reg::LoadDist::DIST_NORM>(vregXF32b, inputXLocalUB + ubN * m / 2, aReg);
            Reg::DataCopy<T, Reg::LoadDist::DIST_NORM>(vregXF321a, inputXLocalUB + ubN * m / 4, aReg);
            Reg::DataCopy<T, Reg::LoadDist::DIST_NORM>(vregXF321b, inputXLocalUB + ubN * m / 2 + ubN * m / 4, aReg);

            Reg::Muls<T, T, Reg::MaskMergeMode::ZEROING>(vregXF32a, vregXF32a, scale, pregAllB16);
            Reg::Muls<T, T, Reg::MaskMergeMode::ZEROING>(vregXF32b, vregXF32b, scale, pregAllB16);
            Reg::FusedExpSub<T, T, Reg::RegLayout::ONE, Reg::MaskMergeMode::ZEROING>(vregXExpEven, vregXF32a, max0a,
                                                                                     pregAllB16);
            Reg::FusedExpSub<T, T, Reg::RegLayout::ONE, Reg::MaskMergeMode::ZEROING>(vregXExpOdd, vregXF32b, max0a,
                                                                                     pregAllB16);
            Reg::Muls<half, half, Reg::MaskMergeMode::ZEROING>(vregMulsResEven, vregXExpEven, (half)quantScale1,
                                                               pregAllB16);
            Reg::Muls<half, half, Reg::MaskMergeMode::ZEROING>(vregMulsResOdd, vregXExpOdd, (half)quantScale1,
                                                               pregAllB16);

            Reg::Muls<T, T, Reg::MaskMergeMode::ZEROING>(vregXF321a, vregXF321a, scale, pregAllB16);
            Reg::Muls<T, T, Reg::MaskMergeMode::ZEROING>(vregXF321b, vregXF321b, scale, pregAllB16);
            Reg::FusedExpSub<T, T, Reg::RegLayout::ONE, Reg::MaskMergeMode::ZEROING>(vregXExpEven1, vregXF321a, max0a,
                                                                                     pregAllB16);
            Reg::FusedExpSub<T, T, Reg::RegLayout::ONE, Reg::MaskMergeMode::ZEROING>(vregXExpOdd1, vregXF321b, max0a,
                                                                                     pregAllB16);
            Reg::Muls<half, half, Reg::MaskMergeMode::ZEROING>(vregMulsResEven1, vregXExpEven1, (half)quantScale1,
                                                               pregAllB16);
            Reg::Muls<half, half, Reg::MaskMergeMode::ZEROING>(vregMulsResOdd1, vregXExpOdd1, (half)quantScale1,
                                                               pregAllB16);

            Reg::Cast<T2, T, castTraitInt8>(vregXExpEvenF16, vregMulsResEven, pregAllB16);
            Reg::Cast<T2, T, castTraitInt8>(vregXExpOddF16, vregMulsResOdd, pregAllB16);
            Reg::DeInterleave<uint8_t>(
                (Reg::RegTensor<uint8_t>&)vregXExpF16Pack, (Reg::RegTensor<uint8_t>&)vregXExpF16Packa,
                (Reg::RegTensor<uint8_t>&)vregXExpEvenF16, (Reg::RegTensor<uint8_t>&)vregXExpOddF16);

            Reg::Cast<T2, T, castTraitInt8>(vregXExpEvenF161, vregMulsResEven1, pregAllB16);
            Reg::Cast<T2, T, castTraitInt8>(vregXExpOddF161, vregMulsResOdd1, pregAllB16);
            Reg::DeInterleave<uint8_t>(
                (Reg::RegTensor<uint8_t>&)vregXExpF161Pack, (Reg::RegTensor<uint8_t>&)vregXExpF161Packa,
                (Reg::RegTensor<uint8_t>&)vregXExpEvenF161, (Reg::RegTensor<uint8_t>&)vregXExpOddF161);

            Reg::DataCopy<T2, Reg::DataCopyMode::DATA_BLOCK_COPY, Reg::PostLiteral::POST_MODE_UPDATE>(
                xExp, vregXExpF16Pack, blockStride, repeatStride, pregStoreLen);
            Reg::DataCopy<T2, Reg::DataCopyMode::DATA_BLOCK_COPY, Reg::PostLiteral::POST_MODE_UPDATE>(
                xExp1, vregXExpF161Pack, blockStride, repeatStride, pregStoreLen);

            Reg::Add<T, Reg::MaskMergeMode::ZEROING>(vregXSumEven, vregXExpEven, vregXSumEven, pregAllB16);
            Reg::Add<T, Reg::MaskMergeMode::ZEROING>(vregXSumOdd, vregXExpOdd, vregXSumOdd, pregAllB16);
            Reg::Add<T, Reg::MaskMergeMode::ZEROING>(vregXSum1Even, vregXExpEven1, vregXSum1Even, pregAllB16);
            Reg::Add<T, Reg::MaskMergeMode::ZEROING>(vregXSum1Odd, vregXExpOdd1, vregXSum1Odd, pregAllB16);
            Reg::Add<T, Reg::MaskMergeMode::ZEROING>(vregXSum0, vregXSumOdd, vregXSumEven, pregAllB16);
            Reg::Add<T, Reg::MaskMergeMode::ZEROING>(vregXSum1, vregXSum1Odd, vregXSum1Even, pregAllB16);
            Reg::Add<T, Reg::MaskMergeMode::ZEROING>(vregXSum0, vregXSum0, vregXSum1, pregAllB16);

            Reg::Cast<float, half, castTraitSumEven>(vregXSum0Even, vregXSum0, pregAllB16);
            Reg::Cast<float, half, castTraitSumOdd>(vregXSum0Odd, vregXSum0, pregAllB16);
        }
    } else {
        Reg::RegTensor<T> vregXF32a;
        Reg::RegTensor<T> vregXF32b;
        Reg::RegTensor<T> vregXExpEven;
        Reg::RegTensor<T> vregXExpOdd;
        Reg::RegTensor<float> vregXExpF32Even;
        Reg::RegTensor<float> vregXExpF32Odd;

        Reg::Duplicate<float, float>(vregXSum0Even, 0.0f);
        Reg::Duplicate<float, float>(vregXSum0Odd, 0.0f);

        for (uint16_t i0 = 0; i0 < uint16_t(ubN / 2); ++i0) {
            auto aReg = AscendC::Reg::CreateAddrReg<T>(i0, m);
            Reg::DataCopy<T, Reg::LoadDist::DIST_NORM>(vregXF32a, inputXLocalUB, aReg);
            Reg::DataCopy<T, Reg::LoadDist::DIST_NORM>(vregXF32b, inputXLocalUB + ubN * m / 2, aReg);

            Reg::Muls<T, T, Reg::MaskMergeMode::ZEROING>(vregXF32a, vregXF32a, scale, pregAllB16);
            Reg::Muls<T, T, Reg::MaskMergeMode::ZEROING>(vregXF32b, vregXF32b, scale, pregAllB16);

            Reg::FusedExpSub<T, T, Reg::RegLayout::ONE, Reg::MaskMergeMode::ZEROING>(vregXExpEven, vregXF32a, max0a,
                                                                                     pregAllB16);
            Reg::FusedExpSub<T, T, Reg::RegLayout::ONE, Reg::MaskMergeMode::ZEROING>(vregXExpOdd, vregXF32b, max0a,
                                                                                     pregAllB16);

            StoreExp(xExp, vregXExpEven, blockStride, repeatStride, pregStoreLen, quantScale1);
            StoreExp(xExp1, vregXExpOdd, blockStride, repeatStride, pregStoreLen, quantScale1);

            Reg::Cast<float, T, castTraitSumEven>(vregXExpF32Even, vregXExpEven, pregAllB16);
            Reg::Cast<float, T, castTraitSumOdd>(vregXExpF32Odd, vregXExpEven, pregAllB16);
            Reg::Add<float, Reg::MaskMergeMode::ZEROING>(vregXSum0Even, vregXExpF32Even, vregXSum0Even, pregAllB32);
            Reg::Add<float, Reg::MaskMergeMode::ZEROING>(vregXSum0Odd, vregXExpF32Odd, vregXSum0Odd, pregAllB32);

            Reg::Cast<float, T, castTraitSumEven>(vregXExpF32Even, vregXExpOdd, pregAllB16);
            Reg::Cast<float, T, castTraitSumOdd>(vregXExpF32Odd, vregXExpOdd, pregAllB16);
            Reg::Add<float, Reg::MaskMergeMode::ZEROING>(vregXSum0Even, vregXExpF32Even, vregXSum0Even, pregAllB32);
            Reg::Add<float, Reg::MaskMergeMode::ZEROING>(vregXSum0Odd, vregXExpF32Odd, vregXSum0Odd, pregAllB32);
        }
    }
}

template <typename T, typename T2, uint16_t ubN>
__simd_vf__ inline void SoftmaxVfDnNoUpdate(__ubuf__ T2* xExp, __ubuf__ T2* xExp1, __ubuf__ T* inputXLocalUB,
                                            __ubuf__ float* newGlobalSum, __ubuf__ T* newGlobalMax, const uint32_t m,
                                            const uint32_t originN, const T scale, const T minValue,
                                            const uint16_t blockStride, float quantScale1)
{
    Reg::RegTensor<T> max0a;
    Reg::RegTensor<float> vregXSum0Even;
    Reg::RegTensor<float> vregXSum0Odd;

    Reg::MaskReg pregAllB16 = Reg::CreateMask<half, Reg::MaskPattern::ALL>();
    Reg::MaskReg pregAllB32 = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    uint32_t storeLen = (uint32_t)(VECTOR_LENGTH_BYTES / sizeof(T2));
    Reg::MaskReg pregStoreLen = Reg::UpdateMask<T2>(storeLen);

    SoftmaxVfDnMaxPass<T, ubN>(max0a, inputXLocalUB, originN, m, minValue, scale, pregAllB16);
    Reg::DataCopy<T, Reg::StoreDist::DIST_NORM_B32>(newGlobalMax, max0a, pregAllB16);

    SoftmaxVfDnExpSumPass<T, T2, ubN>(xExp, xExp1, inputXLocalUB, max0a, vregXSum0Even, vregXSum0Odd, m, scale,
                                      quantScale1, blockStride, pregAllB16, pregAllB32, pregStoreLen);

    Reg::DataCopy<float, Reg::StoreDist::DIST_INTLV_B32>(newGlobalSum, vregXSum0Even, vregXSum0Odd, pregAllB32);
}

template <typename T, typename T2, uint16_t ubN>
__simd_vf__ inline void SoftmaxVfDnUpdate(__ubuf__ T2* xExp, __ubuf__ T2* xExp1, __ubuf__ T* inputXLocalUB,
                                          __ubuf__ float* newGlobalSum, __ubuf__ T* newGlobalMax,
                                          __ubuf__ float* expMaxFp32, const uint32_t m, const uint32_t originN,
                                          const T scale, const T minValue, const uint16_t blockStride,
                                          float quantScale1)
{
    Reg::RegTensor<T> max0a;
    Reg::RegTensor<T> vregXMaxF16;
    Reg::RegTensor<float> vregXMaxF32Even;
    Reg::RegTensor<float> vregXMaxF32Odd;
    Reg::RegTensor<float> vregXSum0Even;
    Reg::RegTensor<float> vregXSum0Odd;
    Reg::RegTensor<float> vregL0;
    Reg::RegTensor<float> vregL01;

    Reg::MaskReg pregAllB16 = Reg::CreateMask<half, Reg::MaskPattern::ALL>();
    Reg::MaskReg pregAllB32 = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    uint32_t storeLen = (uint32_t)(VECTOR_LENGTH_BYTES / sizeof(T2));
    Reg::MaskReg pregStoreLen = Reg::UpdateMask<T2>(storeLen);

    SoftmaxVfDnMaxPass<T, ubN>(max0a, inputXLocalUB, originN, m, minValue, scale, pregAllB16);

    Reg::DataCopy<T, Reg::LoadDist::DIST_NORM>(vregXMaxF16, newGlobalMax);
    Reg::Max<T, Reg::MaskMergeMode::ZEROING>(max0a, max0a, vregXMaxF16, pregAllB16);
    Reg::FusedExpSub<T, T, Reg::RegLayout::ONE, Reg::MaskMergeMode::ZEROING>(vregXMaxF16, vregXMaxF16, max0a,
                                                                             pregAllB16);
    Reg::DataCopy<T, Reg::StoreDist::DIST_NORM_B32>(newGlobalMax, max0a, pregAllB16);
    Reg::Cast<float, half, castTraitSumEven>(vregXMaxF32Even, vregXMaxF16, pregAllB16);
    Reg::Cast<float, half, castTraitSumOdd>(vregXMaxF32Odd, vregXMaxF16, pregAllB16);
    Reg::DataCopy<float, Reg::StoreDist::DIST_INTLV_B32>(expMaxFp32, vregXMaxF32Even, vregXMaxF32Odd, pregAllB32);

    SoftmaxVfDnExpSumPass<T, T2, ubN>(xExp, xExp1, inputXLocalUB, max0a, vregXSum0Even, vregXSum0Odd, m, scale,
                                      quantScale1, blockStride, pregAllB16, pregAllB32, pregStoreLen);

    Reg::DataCopy<float, Reg::LoadDist::DIST_DINTLV_B32>(vregL0, vregL01, newGlobalSum);
    Reg::Mul<float, Reg::MaskMergeMode::ZEROING>(vregL0, vregXMaxF32Even, vregL0, pregAllB32);
    Reg::Mul<float, Reg::MaskMergeMode::ZEROING>(vregL01, vregXMaxF32Odd, vregL01, pregAllB32);
    Reg::Add<float, Reg::MaskMergeMode::ZEROING>(vregL0, vregL0, vregXSum0Even, pregAllB32);
    Reg::Add<float, Reg::MaskMergeMode::ZEROING>(vregL01, vregL01, vregXSum0Odd, pregAllB32);
    Reg::DataCopy<float, Reg::StoreDist::DIST_INTLV_B32>(newGlobalSum, vregL0, vregL01, pregAllB32);
}

template <typename T, typename T2, uint16_t ubN = 128>
__aicore__ inline void ProcessVec1DnNoUpdateRegbaseV2(const LocalTensor<T2>& dstTensor,
                                                      const LocalTensor<float>& expSumTensor,
                                                      const LocalTensor<T>& maxTensor, const LocalTensor<T>& srcTensor,
                                                      const LocalTensor<float>& expMaxTensor, const uint32_t m,
                                                      const uint32_t originN, const T scale, const T minValue,
                                                      float quantScale1)
{
    constexpr uint16_t blockStride = IsSameType<T2, int8_t>::value ? (ubN >> 1) : ubN;

    __ubuf__ T2* xExp = (__ubuf__ T2*)dstTensor.GetPhyAddr();
    __ubuf__ T2* xExp1 = xExp + (ubN * 8);
    __ubuf__ T* inputXLocalUB = (__ubuf__ T*)srcTensor.GetPhyAddr();
    __ubuf__ float* newGlobalSum = (__ubuf__ float*)expSumTensor.GetPhyAddr();
    __ubuf__ T* newGlobalMax = (__ubuf__ T*)maxTensor.GetPhyAddr();

    SoftmaxVfDnNoUpdate<T, T2, ubN>(xExp, xExp1, inputXLocalUB, newGlobalSum, newGlobalMax, m, originN, scale, minValue,
                                    blockStride, quantScale1);
}

template <typename T, typename T2, uint16_t ubN = 128>
__aicore__ inline void ProcessVec1DnUpdateRegbaseV2(const LocalTensor<T2>& dstTensor,
                                                    const LocalTensor<float>& expSumTensor,
                                                    const LocalTensor<T>& maxTensor, const LocalTensor<T>& srcTensor,
                                                    const LocalTensor<float>& expMaxTensor, const uint32_t m,
                                                    const uint32_t originN, const T scale, const T minValue,
                                                    float quantScale1)
{
    constexpr uint16_t blockStride = IsSameType<T2, int8_t>::value ? (ubN >> 1) : ubN;

    __ubuf__ T2* xExp = (__ubuf__ T2*)dstTensor.GetPhyAddr();
    __ubuf__ T2* xExp1 = xExp + (ubN * 8);
    __ubuf__ T* inputXLocalUB = (__ubuf__ T*)srcTensor.GetPhyAddr();
    __ubuf__ float* newGlobalSum = (__ubuf__ float*)expSumTensor.GetPhyAddr();
    __ubuf__ T* newGlobalMax = (__ubuf__ T*)maxTensor.GetPhyAddr();
    __ubuf__ float* expMaxFp32 = (__ubuf__ float*)expMaxTensor.GetPhyAddr();

    SoftmaxVfDnUpdate<T, T2, ubN>(xExp, xExp1, inputXLocalUB, newGlobalSum, newGlobalMax, expMaxFp32, m, originN, scale,
                                  minValue, blockStride, quantScale1);
}

/*
 * @ingroup ProcessVec1Vf
 * @brief compute max = reducemax, exp(x-max)/sum(exp(x-max))
 * @param [out] dstTensor, output LocalTensor
 * @param [out] expSumTensor, out sum(exp(x-max)) of last axis
 * @param [out] maxTensor, out max value of last axis
 * @param [in] srcTensor, input LocalTensor
 * @param [out] expMaxTensor, output expmax LocalTensor
 * @param [in] m, input rows
 * @param [in] originN, input origin columns, support range is: 0 < originN <= ubN
 * @param [in] scale, scale value
 * @param [in] minValue, minimum value
 * @param [in] quantScale1, quant scale for softmax output
 * @param [in] isUpdate, enable flash mode
 * @param [in] ubN, padded column count of the DN softmax block (128 or 256)
 */

template <typename T, typename T2, bool isUpdate = false, uint16_t ubN = 256>
__aicore__ inline void ProcessVec1VfDnRegbaseV2(const LocalTensor<T2>& dstTensor,
                                                const LocalTensor<float>& expSumTensor, const LocalTensor<T>& maxTensor,
                                                const LocalTensor<T>& srcTensor, const LocalTensor<float>& expMaxTensor,
                                                const uint32_t m, const uint32_t originN, const T scale,
                                                const T minValue, float quantScale1)
{
    if constexpr (!isUpdate) {
        ProcessVec1DnNoUpdateRegbaseV2<T, T2, ubN>(dstTensor, expSumTensor, maxTensor, srcTensor, expMaxTensor, m,
                                                   originN, scale, minValue, quantScale1);
    } else {
        ProcessVec1DnUpdateRegbaseV2<T, T2, ubN>(dstTensor, expSumTensor, maxTensor, srcTensor, expMaxTensor, m,
                                                 originN, scale, minValue, quantScale1);
    }
}
} // namespace FaVectorApi
#endif // MUL_SEL_SOFTMAXFLASHV2_CAST_NZ_DN_REGBASE_V2_H_
