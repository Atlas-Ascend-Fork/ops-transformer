/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file indexer_quant_cache_mx_fp4_base.h
 * \brief MX-FP4 (quant_mode=3) per-block dynamic quantization primitives.
 *
 * The MX-FP4 quantization algorithm (shared-exponent / e8m0 scale + fp4 packing) is ported
 * from cann-recipes-infer moe_init_routing_group_quant/op_kernel/moe_v3_gather_mxfp4_quant_gather.h.
 * One MX block = 32 elements -> one e8m0 scale; two fp4 values are packed into one byte.
 */

#ifndef INDEXER_QUANT_CACHE_MX_FP4_BASE_H
#define INDEXER_QUANT_CACHE_MX_FP4_BASE_H

#include "kernel_operator.h"
#include "indexer_quant_cache_base.h"

namespace IndexerQuantCache {
using namespace AscendC;
using namespace AscendC::Reg;

// MX量化一个块的元素数量为32个，即1个scale对应32个x的元素
constexpr int64_t MX_BLOCK_SIZE_MXFP4 = 32LL;
// 一个VL放多少fp32->fp8的元素个数（按fp32算的一个VL能放几个元素）
constexpr int64_t OUT_ELE_NUM_ONE_BLK_MAXFP4 = 64LL;
// fp16中指数部分Mask，同时也表示fp16的INF值
constexpr uint16_t FP16_EMASK_AND_INF_VAL_MAXFP4 = 0x7c00;
// bf16中指数部分Mask，同时也表示bf16的INF值
constexpr uint16_t BF16_EMASK_AND_INF_VAL_MAXFP4 = 0x7f80;
// bfloat16的nan值（与inf值不同）
constexpr uint16_t BF16_NAN_VAL_MAXFP4 = 0x7f81;
// bf16指数位的偏移位数
constexpr int16_t BF16_EXP_SHR_BITS_MAXFP4 = 7;
// 用于计算halfScale=BF16_EXP_INVSUB-sharedExp，得到的halfScale就是1/realScale，可用于量化xQuant=x*halfScale
constexpr uint16_t BF16_EXP_INVSUB_MAXFP4 = 0x7f00;
constexpr int64_t DIGIT_TWO_MAXFP4 = 2;
constexpr uint16_t FP4_E1M2_MAX_EXP = 0x0000;
constexpr uint16_t FP4_E2M1_BF16_MAX_EXP = 0x0100;
constexpr uint16_t SPECIAL_VALUE_E2M1 = 0x00ff;
constexpr uint16_t SPECIAL_VALUE_E1M2 = 0x007f;
constexpr uint16_t NEW_MANTISSA_MAXFP4 = 0x0008;
constexpr uint16_t FP8_E8M0_NAN_VAL_MAXFP4 = 0x00ff;
constexpr uint16_t FP8_E8M0_SPECIAL_MIN_MAXFP4 = 0x0040;

__aicore__ inline uint32_t ScaleRowAlignMxFp4(uint32_t scaleCol)
{
    return ((scaleCol + 63U) / 64U) * 64U;
}

template <typename T, typename U>
__simd_callee__ inline void FP16ConvertMXFP4(AscendC::Reg::RegTensor<half>& output,
                                             AscendC::Reg::RegTensor<half>& input, AscendC::Reg::MaskReg& mask)
{
    {
        AscendC::Reg::RegTensor<uint16_t> specialValueTensor;
        AscendC::Reg::RegTensor<uint16_t> newMantissa;
        AscendC::Reg::RegTensor<uint16_t> andResult;
        AscendC::Reg::RegTensor<uint16_t> newValue;
        AscendC::Reg::MaskReg specialMask;
        AscendC::Reg::MaskReg nonzeroMask;
        uint16_t specialValue = SPECIAL_VALUE_E1M2;
        if constexpr (IsSameType<U, fp4x2_e2m1_t>::value) {
            specialValue = SPECIAL_VALUE_E2M1;
        }
        AscendC::Reg::Duplicate(specialValueTensor, specialValue);
        AscendC::Reg::Duplicate(newMantissa, NEW_MANTISSA_MAXFP4);
        AscendC::Reg::And(andResult, (AscendC::Reg::RegTensor<uint16_t>&)input, specialValueTensor, mask);
        AscendC::Reg::Compares<uint16_t, CMPMODE::GT>(nonzeroMask, andResult, 0, mask);
        AscendC::Reg::Compares<uint16_t, CMPMODE::LT>(specialMask, andResult, NEW_MANTISSA_MAXFP4, mask);
        AscendC::Reg::And(specialMask, specialMask, nonzeroMask, mask);
        AscendC::Reg::Or(newValue, (AscendC::Reg::RegTensor<uint16_t>&)input, newMantissa, mask);
        AscendC::Reg::Select<uint16_t>((AscendC::Reg::RegTensor<uint16_t>&)output, newValue,
                                       (AscendC::Reg::RegTensor<uint16_t>&)input, specialMask);
    }
}

// 计算每个 MX 块(32元素)的最大指数, 输出到 maxExpAddr
template <typename T, typename U>
__simd_vf__ inline void vfComputeMaxExpMXFP4(__ubuf__ T* srcAddr, __ubuf__ uint16_t* maxExpAddr,
                                             uint32_t totalCountInUB, uint16_t loopNum, uint32_t vlForB16,
                                             uint32_t numUbBlocksPerVReg)
{
    {
        AscendC::Reg::RegTensor<T> vdExp0;
        AscendC::Reg::RegTensor<T> vdExp1;
        AscendC::Reg::RegTensor<bfloat16_t> vdExp0BF16;
        AscendC::Reg::RegTensor<bfloat16_t> vdExp1BF16;
        AscendC::Reg::RegTensor<uint16_t> vdExpExtract0;
        AscendC::Reg::RegTensor<uint16_t> vdExpExtract1;
        AscendC::Reg::RegTensor<uint16_t> vdExpSelect0;
        AscendC::Reg::RegTensor<uint16_t> vdExpSelect1;
        AscendC::Reg::RegTensor<uint16_t> expMaskBF16;
        AscendC::Reg::Duplicate(expMaskBF16, BF16_EMASK_AND_INF_VAL_MAXFP4);
        AscendC::Reg::RegTensor<uint16_t> invalidmaskfp16;
        AscendC::Reg::Duplicate(invalidmaskfp16, FP16_EMASK_AND_INF_VAL_MAXFP4);
        AscendC::Reg::RegTensor<uint16_t> vdMaxExp;
        AscendC::Reg::MaskReg scaleMask1;
        AscendC::Reg::MaskReg scaleMask2;
        AscendC::Reg::MaskReg invalidDataMask0;
        AscendC::Reg::MaskReg invalidDataMask1;
        AscendC::Reg::UnalignRegForStore u1;
        static constexpr AscendC::Reg::CastTrait castTraitHalf2Bf16 = {
            AscendC::Reg::RegLayout::UNKNOWN, AscendC::Reg::SatMode::UNKNOWN, AscendC::Reg::MaskMergeMode::ZEROING,
            RoundMode::CAST_TRUNC};
        for (uint16_t i = 0; i < loopNum; i++) {
            scaleMask1 = AscendC::Reg::UpdateMask<T>(totalCountInUB);
            scaleMask2 = AscendC::Reg::UpdateMask<T>(totalCountInUB);
            AscendC::Reg::LoadAlign<T, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_DINTLV_B16>(vdExp0, vdExp1, srcAddr,
                                                                             vlForB16 * DIGIT_TWO_MAXFP4);

            if constexpr (IsSameType<T, half>::value) {
                AscendC::Reg::And(vdExpSelect0, (AscendC::Reg::RegTensor<uint16_t>&)vdExp0, invalidmaskfp16,
                                  scaleMask1);
                AscendC::Reg::And(vdExpSelect1, (AscendC::Reg::RegTensor<uint16_t>&)vdExp1, invalidmaskfp16,
                                  scaleMask1);
                AscendC::Reg::Compare<uint16_t, CMPMODE::NE>(invalidDataMask0, vdExpSelect0, invalidmaskfp16,
                                                             scaleMask1);
                AscendC::Reg::Compare<uint16_t, CMPMODE::NE>(invalidDataMask1, vdExpSelect1, invalidmaskfp16,
                                                             scaleMask1);
                AscendC::Reg::Cast<bfloat16_t, T, castTraitHalf2Bf16>(vdExp0BF16, vdExp0, scaleMask1);
                AscendC::Reg::Cast<bfloat16_t, T, castTraitHalf2Bf16>(vdExp1BF16, vdExp1, scaleMask1);
                AscendC::Reg::And(vdExpExtract0, (AscendC::Reg::RegTensor<uint16_t>&)vdExp0BF16, expMaskBF16,
                                  scaleMask1);
                AscendC::Reg::And(vdExpExtract1, (AscendC::Reg::RegTensor<uint16_t>&)vdExp1BF16, expMaskBF16,
                                  scaleMask1);
                AscendC::Reg::Select<uint16_t>(vdExpExtract0, vdExpExtract0, expMaskBF16, invalidDataMask0);
                AscendC::Reg::Select<uint16_t>(vdExpExtract1, vdExpExtract1, expMaskBF16, invalidDataMask1);
            } else {
                AscendC::Reg::And(vdExpExtract0, (AscendC::Reg::RegTensor<uint16_t>&)vdExp0, expMaskBF16, scaleMask1);
                AscendC::Reg::And(vdExpExtract1, (AscendC::Reg::RegTensor<uint16_t>&)vdExp1, expMaskBF16, scaleMask1);
            }

            AscendC::Reg::Max(vdMaxExp, vdExpExtract0, vdExpExtract1, scaleMask1);
            AscendC::Reg::ReduceDataBlock<AscendC::Reg::ReduceType::MAX>(vdMaxExp, vdMaxExp, scaleMask1);

            AscendC::Reg::StoreUnAlign<uint16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(maxExpAddr, vdMaxExp, u1,
                                                                                              numUbBlocksPerVReg);
        }
        AscendC::Reg::StoreUnAlignPost(maxExpAddr, u1, 0);
    }
    return;
}

template <typename T, typename U>
__simd_vf__ inline void vfComputeScaleMXFP4(__ubuf__ uint16_t* maxExpAddr, __ubuf__ uint16_t* mxScaleLocalAddr,
                                            __ubuf__ uint16_t* halfScaleLocalAddr, uint32_t validScaleInUB,
                                            uint32_t packScaleInUB, uint16_t loopNumScale, uint16_t f4Emax,
                                            uint32_t vlForB16)
{
    {
        AscendC::Reg::RegTensor<uint16_t> expMask;
        AscendC::Reg::Duplicate(expMask, BF16_EMASK_AND_INF_VAL_MAXFP4);
        AscendC::Reg::RegTensor<uint16_t> vdMaxExp;

        AscendC::Reg::MaskReg cmpResult;
        AscendC::Reg::MaskReg zeroMask;
        AscendC::Reg::MaskReg preMaskScale;
        AscendC::Reg::MaskReg packMaskScale;
        AscendC::Reg::RegTensor<uint16_t> maxExpValue;
        AscendC::Reg::Duplicate(maxExpValue, f4Emax);
        AscendC::Reg::RegTensor<uint16_t> sharedExp;
        AscendC::Reg::RegTensor<uint16_t> scaleValue;
        AscendC::Reg::RegTensor<uint16_t> scaleBias;
        AscendC::Reg::Duplicate(scaleBias, BF16_EXP_INVSUB_MAXFP4);
        AscendC::Reg::RegTensor<uint16_t> halfScale;
        AscendC::Reg::RegTensor<uint16_t> fp8NanRegTensor;
        AscendC::Reg::Duplicate(fp8NanRegTensor, FP8_E8M0_NAN_VAL_MAXFP4);
        AscendC::Reg::RegTensor<uint16_t> zeroRegTensor;
        AscendC::Reg::Duplicate(zeroRegTensor, 0);
        AscendC::Reg::RegTensor<uint16_t> nanRegTensor;
        AscendC::Reg::Duplicate(nanRegTensor, BF16_NAN_VAL_MAXFP4);
        AscendC::Reg::MaskReg invalidDataMask;
        AscendC::Reg::MaskReg specialDataMask;
        AscendC::Reg::RegTensor<uint16_t> specialExpRegTensor;
        AscendC::Reg::Duplicate(specialExpRegTensor, FP8_E8M0_SPECIAL_MIN_MAXFP4);
        for (uint16_t i = 0; i < loopNumScale; i++) {
            preMaskScale = AscendC::Reg::UpdateMask<uint16_t>(validScaleInUB);
            packMaskScale = AscendC::Reg::UpdateMask<uint16_t>(packScaleInUB);
            AscendC::Reg::LoadAlign<uint16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(vdMaxExp, maxExpAddr,
                                                                                           vlForB16);
            AscendC::Reg::Compare<uint16_t, CMPMODE::NE>(cmpResult, vdMaxExp, expMask, preMaskScale); // INF/NAN
            AscendC::Reg::Compare<uint16_t, CMPMODE::NE>(zeroMask, vdMaxExp, zeroRegTensor, preMaskScale);
            AscendC::Reg::Compare<uint16_t, CMPMODE::LE>(invalidDataMask, vdMaxExp, maxExpValue, preMaskScale);

            AscendC::Reg::Select<uint16_t>(vdMaxExp, maxExpValue, vdMaxExp, invalidDataMask);

            AscendC::Reg::Sub(sharedExp, vdMaxExp, maxExpValue, preMaskScale);
            AscendC::Reg::ShiftRights(scaleValue, sharedExp, BF16_EXP_SHR_BITS_MAXFP4, preMaskScale);

            AscendC::Reg::Select<uint16_t>(scaleValue, scaleValue, fp8NanRegTensor, cmpResult);
            AscendC::Reg::Select<uint16_t>(scaleValue, scaleValue, zeroRegTensor, zeroMask);

            AscendC::Reg::StoreAlign<uint16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                     AscendC::Reg::StoreDist::DIST_PACK_B16>(
                mxScaleLocalAddr, scaleValue, vlForB16 / DIGIT_TWO_MAXFP4, packMaskScale);

            AscendC::Reg::Compare<uint16_t, CMPMODE::EQ>(specialDataMask, sharedExp, scaleBias, preMaskScale);
            AscendC::Reg::Sub(halfScale, scaleBias, sharedExp, preMaskScale);
            AscendC::Reg::Select<uint16_t>(halfScale, halfScale, nanRegTensor, cmpResult);
            AscendC::Reg::Select<uint16_t>(halfScale, halfScale, zeroRegTensor, zeroMask);
            AscendC::Reg::Select<uint16_t>(halfScale, specialExpRegTensor, halfScale, specialDataMask);

            AscendC::Reg::StoreAlign<uint16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(
                halfScaleLocalAddr, halfScale, vlForB16, preMaskScale);
        }
    }
}

// 用 halfScale 量化 x 并将 fp4 打包(2个/字节)写到 outLocalAddr
template <typename T, typename U>
__simd_vf__ inline void vfComputeDataMXFP4(__ubuf__ T* srcAddr, __ubuf__ uint16_t* halfScaleLocalAddr,
                                           __ubuf__ int8_t* outLocalAddr, uint32_t totalCountInUB, uint16_t loopNum,
                                           uint32_t vlForB16, uint32_t numUbBlocksPerVReg)
{
    {
        AscendC::Reg::MaskReg dataMask1;
        AscendC::Reg::RegTensor<uint16_t> halfScaleForMul;
        AscendC::Reg::RegTensor<T> vdExp0;
        AscendC::Reg::RegTensor<T> vdExp1;

        AscendC::Reg::RegTensor<bfloat16_t> vdExp0BF16;
        AscendC::Reg::RegTensor<bfloat16_t> vdExp1BF16;

        AscendC::Reg::RegTensor<U> vdExp0FP4;
        AscendC::Reg::RegTensor<U> vdExp1FP4;

        static constexpr AscendC::Reg::CastTrait castTrait = {
            AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::UNKNOWN, AscendC::Reg::MaskMergeMode::ZEROING,
            AscendC::RoundMode::CAST_RINT};
        static constexpr AscendC::Reg::CastTrait castTraitHalf2Bf16 = {
            AscendC::Reg::RegLayout::UNKNOWN, AscendC::Reg::SatMode::UNKNOWN, AscendC::Reg::MaskMergeMode::ZEROING,
            AscendC::RoundMode::CAST_TRUNC};
        for (uint16_t i = 0; i < loopNum; i++) {
            dataMask1 = AscendC::Reg::UpdateMask<T>(totalCountInUB);
            AscendC::Reg::LoadAlign<T, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_DINTLV_B16>(vdExp0, vdExp1, srcAddr,
                                                                             vlForB16 * DIGIT_TWO_MAXFP4);
            AscendC::Reg::LoadAlign<uint16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_E2B_B16>(halfScaleForMul, halfScaleLocalAddr,
                                                                          numUbBlocksPerVReg);

            if constexpr (IsSameType<T, half>::value) {
                FP16ConvertMXFP4<T, U>(vdExp0, vdExp0, dataMask1);
                FP16ConvertMXFP4<T, U>(vdExp1, vdExp1, dataMask1);
                AscendC::Reg::Cast<bfloat16_t, T, castTraitHalf2Bf16>(vdExp0BF16, vdExp0, dataMask1);
                AscendC::Reg::Cast<bfloat16_t, T, castTraitHalf2Bf16>(vdExp1BF16, vdExp1, dataMask1);
                AscendC::Reg::Mul(vdExp0BF16, vdExp0BF16, (AscendC::Reg::RegTensor<bfloat16_t>&)halfScaleForMul,
                                  dataMask1);
                AscendC::Reg::Mul(vdExp1BF16, vdExp1BF16, (AscendC::Reg::RegTensor<bfloat16_t>&)halfScaleForMul,
                                  dataMask1);
                AscendC::Reg::Interleave(vdExp0BF16, vdExp1BF16, vdExp0BF16, vdExp1BF16);
                AscendC::Reg::Cast<U, bfloat16_t, castTrait>(vdExp0FP4, vdExp0BF16, dataMask1);
                AscendC::Reg::Cast<U, bfloat16_t, castTrait>(vdExp1FP4, vdExp1BF16, dataMask1);
            } else {
                AscendC::Reg::Mul(vdExp0, vdExp0, (AscendC::Reg::RegTensor<T>&)halfScaleForMul, dataMask1);
                AscendC::Reg::Mul(vdExp1, vdExp1, (AscendC::Reg::RegTensor<T>&)halfScaleForMul, dataMask1);
                AscendC::Reg::Interleave(vdExp0, vdExp1, vdExp0, vdExp1);
                AscendC::Reg::Cast<U, T, castTrait>(vdExp0FP4, vdExp0, dataMask1);
                AscendC::Reg::Cast<U, T, castTrait>(vdExp1FP4, vdExp1, dataMask1);
            }

            AscendC::Reg::StoreAlign<int8_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                     AscendC::Reg::StoreDist::DIST_PACK4_B32>(
                outLocalAddr, (AscendC::Reg::RegTensor<int8_t>&)vdExp0FP4, OUT_ELE_NUM_ONE_BLK_MAXFP4, dataMask1);
            AscendC::Reg::StoreAlign<int8_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                     AscendC::Reg::StoreDist::DIST_PACK4_B32>(
                outLocalAddr, (AscendC::Reg::RegTensor<int8_t>&)vdExp1FP4, OUT_ELE_NUM_ONE_BLK_MAXFP4, dataMask1);
        }
    }
}

// Round to E2M1 values in FP32 before the BF16/FP4 casts, avoiding double rounding.
template <typename TX>
__simd_vf__ inline void VFQuantMxFp4Ceil(__ubuf__ TX* xAddr, __ubuf__ uint8_t* yAddr, __ubuf__ uint8_t* scaleAddr,
                                         uint16_t groups)
{
    RegTensor<TX> raw;
    RegTensor<float> x, amax, scaled, magnitude, invScale;
    RegTensor<uint32_t> exponent, mantissa, increment, zero, one, mantissaMask, invExponent;
    RegTensor<uint32_t> candidate, sign, groupExponent, reduceEven, reduceOdd;
    RegTensor<float> broadcastScratch;
    RegTensor<int32_t> stepExponent, reciprocalStep;
    RegTensor<bfloat16_t> roundedBf16;
    RegTensor<fp4x2_e2m1_t> quantized;
    static constexpr CastTrait toBf16 = {RegLayout::ZERO, SatMode::NO_SAT, MaskMergeMode::ZEROING,
                                         RoundMode::CAST_RINT};
    static constexpr CastTrait toFp4 = {RegLayout::ZERO, SatMode::UNKNOWN, MaskMergeMode::ZEROING,
                                        RoundMode::CAST_RINT};
    RegTensor<uint16_t> packed16;
    RegTensor<uint8_t> packed8;
    MaskReg cmp;

    UnalignRegForStore yStore, scaleStore;
    Duplicate(zero, 0U);
    Duplicate(one, 1U);
    Duplicate(mantissaMask, 0x007fffffU);
    for (uint16_t g = 0; g < groups; g += 2) {
        // UpdateMask consumes at most 64 elements and saturates the remaining count at zero.
        // Derive the active group count from that consumption, without a VF scalar branch.
        const uint32_t remainingElements = static_cast<uint32_t>(groups - g) * 32;
        uint32_t count = remainingElements;
        MaskReg groupMask = UpdateMask<float>(count);
        uint32_t activeGroups = (remainingElements - count) / 32;
        uint32_t scaleCount = activeGroups;
        MaskReg scalarMask = UpdateMask<uint32_t>(scaleCount);
        uint32_t bf16Count = activeGroups * 32;
        MaskReg bf16Mask = UpdateMask<bfloat16_t>(bf16Count);
        uint32_t reduceCount = activeGroups * 4;
        MaskReg reduceMask = UpdateMask<uint32_t>(reduceCount);
        LoadAlign<TX, LoadDist::DIST_UNPACK_B16>(raw, xAddr + g * 32);
        Cast<float, TX, castTraitB162B32Even>(x, raw, groupMask);
        Abs(magnitude, x, groupMask);
        // Integer reduction preserves NaN/Inf detection independently of floating MAX's NaN rules.
        // Reduce each 32-element group independently: 8 -> 16 -> 32 elements.
        ReduceDataBlock<ReduceType::MAX>(groupExponent, (RegTensor<uint32_t>&)magnitude, groupMask);
        DeInterleave(reduceEven, reduceOdd, groupExponent, groupExponent);
        Max(groupExponent, reduceEven, reduceOdd, reduceMask);
        DeInterleave(reduceEven, reduceOdd, groupExponent, groupExponent);
        Max((RegTensor<uint32_t>&)amax, reduceEven, reduceOdd, scalarMask);
        ShiftRights(groupExponent, (RegTensor<uint32_t>&)amax, static_cast<int16_t>(23), scalarMask);
        Maxs(amax, amax, 0x1.8p-124f, scalarMask);    // 6 * 2^-126
        Muls(amax, amax, 0x1.555556p-3f, scalarMask); // FP32 1/6
        ShiftRights(exponent, (RegTensor<uint32_t>&)amax, static_cast<int16_t>(23), scalarMask);
        And(mantissa, (RegTensor<uint32_t>&)amax, mantissaMask, scalarMask);
        Compare<uint32_t, CMPMODE::NE>(cmp, mantissa, zero, scalarMask);
        Select(increment, one, zero, cmp);
        Add(exponent, exponent, increment, scalarMask);
        Compares<uint32_t, CMPMODE::EQ>(cmp, groupExponent, 255U, scalarMask);
        Duplicate(candidate, 255U);
        Select(exponent, candidate, exponent, cmp);
        Pack(packed16, exponent);
        Pack(packed8, packed16);
        StoreUnAlign<uint8_t, PostLiteral::POST_MODE_UPDATE>(scaleAddr, packed8, scaleStore, activeGroups);
        // Use a safe exponent for invalid groups; their data is explicitly zeroed below.
        Duplicate(candidate, 127U);
        Select(exponent, candidate, exponent, cmp);
        Duplicate(invExponent, 254U);
        Sub(invExponent, invExponent, exponent, scalarMask);
        ShiftLefts(invExponent, invExponent, static_cast<int16_t>(23), scalarMask);
        // Expand the two per-group inverse scales to 32 consecutive lanes each.
        Interleave(invScale, broadcastScratch, (RegTensor<float>&)invExponent, (RegTensor<float>&)invExponent);
        Interleave(invScale, broadcastScratch, invScale, invScale);
        Interleave(invScale, broadcastScratch, invScale, invScale);
        Interleave(invScale, broadcastScratch, invScale, invScale);
        Interleave(invScale, broadcastScratch, invScale, invScale);
        Interleave(groupExponent, reduceOdd, groupExponent, groupExponent);
        Interleave(groupExponent, reduceOdd, groupExponent, groupExponent);
        Interleave(groupExponent, reduceOdd, groupExponent, groupExponent);
        Interleave(groupExponent, reduceOdd, groupExponent, groupExponent);
        Interleave(groupExponent, reduceOdd, groupExponent, groupExponent);
        Mul(scaled, x, invScale, groupMask);
        Abs(magnitude, scaled, groupMask);
        Mins(magnitude, magnitude, 6.0f, groupMask);
        // Same exponent-based FP32 rounding strategy as DynamicMxQuant::ComputeFP4FromFp32.
        // E2M1 spacing is 2^(max(floor(log2(abs(x))), 0)-1).
        ShiftRights(stepExponent, (RegTensor<int32_t>&)magnitude, static_cast<int16_t>(23), groupMask);
        Adds(stepExponent, stepExponent, -127, groupMask);
        Maxs(stepExponent, stepExponent, 0, groupMask);
        Adds(stepExponent, stepExponent, -1, groupMask);
        Muls(reciprocalStep, stepExponent, -1, groupMask);
        Adds(reciprocalStep, reciprocalStep, 127, groupMask);
        ShiftLefts(reciprocalStep, reciprocalStep, static_cast<int16_t>(23), groupMask);
        Mul(magnitude, magnitude, (RegTensor<float>&)reciprocalStep, groupMask);
        Truncate<float, RoundMode::CAST_RINT>(magnitude, magnitude, groupMask);
        Adds(stepExponent, stepExponent, 127, groupMask);
        ShiftLefts(stepExponent, stepExponent, static_cast<int16_t>(23), groupMask);
        Mul(magnitude, magnitude, (RegTensor<float>&)stepExponent, groupMask);
        // Restore the original sign, including negative values rounded to negative zero.
        ShiftRights(sign, (RegTensor<uint32_t>&)scaled, static_cast<int16_t>(31), groupMask);
        ShiftLefts(sign, sign, static_cast<int16_t>(31), groupMask);
        Or((RegTensor<uint32_t>&)magnitude, (RegTensor<uint32_t>&)magnitude, sign, groupMask);
        Compares<uint32_t, CMPMODE::EQ>(cmp, groupExponent, 255U, groupMask);
        Select((RegTensor<uint32_t>&)magnitude, zero, (RegTensor<uint32_t>&)magnitude, cmp);
        // Rounded E2M1 values are exactly representable in BF16; casts only encode/pack them.
        Cast<bfloat16_t, float, toBf16>(roundedBf16, magnitude, groupMask);
        Pack((RegTensor<uint16_t>&)roundedBf16, (RegTensor<uint32_t>&)roundedBf16);
        Cast<fp4x2_e2m1_t, bfloat16_t, toFp4>(quantized, roundedBf16, bf16Mask);
        Pack(packed16, (RegTensor<uint32_t>&)quantized);
        Pack(packed8, packed16);
        StoreUnAlign<uint8_t, PostLiteral::POST_MODE_UPDATE>(yAddr, packed8, yStore, activeGroups * 16);
    }
    StoreUnAlignPost(yAddr, yStore, 0);
    StoreUnAlignPost(scaleAddr, scaleStore, 0);
}

// Wide-row path: reduce 256 input values at a time, then compute 64 scales together.
// Unsigned absolute FP16/BF16 encodings have the same order as their FP32 values;
// selecting a maximum before widening is exact, and also preserves NaN/Inf detection.
template <typename TX>
__simd_vf__ inline void VFMaxMxFp4CeilWide(__ubuf__ TX* xAddr, __ubuf__ uint16_t* maxAddr, uint16_t loops)
{
    RegTensor<TX> x0, x1;
    RegTensor<uint16_t> absoluteMask, maxima;
    MaskReg mask = CreateMask<uint16_t>();
    UnalignRegForStore store;
    Duplicate(absoluteMask, 0x7fffU);
    for (uint16_t i = 0; i < loops; i++) {
        LoadAlign<TX, PostLiteral::POST_MODE_UPDATE, LoadDist::DIST_DINTLV_B16>(x0, x1, xAddr, 256);
        And((RegTensor<uint16_t>&)x0, (RegTensor<uint16_t>&)x0, absoluteMask, mask);
        And((RegTensor<uint16_t>&)x1, (RegTensor<uint16_t>&)x1, absoluteMask, mask);
        Max(maxima, (RegTensor<uint16_t>&)x0, (RegTensor<uint16_t>&)x1, mask);
        ReduceDataBlock<ReduceType::MAX>(maxima, maxima, mask);
        StoreUnAlign<uint16_t, PostLiteral::POST_MODE_UPDATE>(maxAddr, maxima, store, 8);
    }
    StoreUnAlignPost(maxAddr, store, 0);
}

template <typename TX>
__simd_vf__ inline void VFScaleMxFp4CeilWide(__ubuf__ uint16_t* maxAddr, __ubuf__ uint16_t* inverseAddr,
                                             __ubuf__ uint8_t* scaleAddr, uint16_t loops)
{
    RegTensor<TX> raw;
    RegTensor<float> amax;
    RegTensor<uint32_t> originalExponent, exponent, mantissa, increment, zero, one, candidate, inverse;
    RegTensor<uint16_t> packed16;
    RegTensor<uint8_t> packed8;
    MaskReg mask = CreateMask<float>();
    MaskReg cmp;
    UnalignRegForStore store;
    Duplicate(zero, 0U);
    Duplicate(one, 1U);
    for (uint16_t i = 0; i < loops; i++) {
        LoadAlign<TX, LoadDist::DIST_UNPACK_B16>(raw, reinterpret_cast<__ubuf__ TX*>(maxAddr) + i * 64);
        Cast<float, TX, castTraitB162B32Even>(amax, raw, mask);
        ShiftRights(originalExponent, (RegTensor<uint32_t>&)amax, static_cast<int16_t>(23), mask);
        Maxs(amax, amax, 0x1.8p-124f, mask);
        Muls(amax, amax, 0x1.555556p-3f, mask);
        ShiftRights(exponent, (RegTensor<uint32_t>&)amax, static_cast<int16_t>(23), mask);
        Duplicate(candidate, 0x007fffffU);
        And(mantissa, (RegTensor<uint32_t>&)amax, candidate, mask);
        Compare<uint32_t, CMPMODE::NE>(cmp, mantissa, zero, mask);
        Select(increment, one, zero, cmp);
        Add(exponent, exponent, increment, mask);
        Compares<uint32_t, CMPMODE::EQ>(cmp, originalExponent, 255U, mask);
        Duplicate(candidate, 255U);
        Select(exponent, candidate, exponent, cmp);
        Pack(packed16, exponent);
        Pack(packed8, packed16);
        StoreUnAlign<uint8_t, PostLiteral::POST_MODE_UPDATE>(scaleAddr, packed8, store, 64);
        // Finite scale exponents are in [1, 253], so inverse powers are exact normal BF16.
        // Zero inverse marks invalid groups; the quantizer explicitly zeros their data.
        Duplicate(candidate, 254U);
        Sub(inverse, candidate, exponent, mask);
        ShiftLefts(inverse, inverse, static_cast<int16_t>(7), mask);
        Select(inverse, zero, inverse, cmp);
        StoreAlign<uint16_t, StoreDist::DIST_PACK_B32>(inverseAddr + i * 64, (RegTensor<uint16_t>&)inverse, mask);
    }
    StoreUnAlignPost(scaleAddr, store, 0);
}

__simd_callee__ inline void RoundMxFp4CeilWide(RegTensor<float>& value, RegTensor<float>& inverse, MaskReg& mask)
{
    RegTensor<float> magnitude;
    RegTensor<int32_t> step, reciprocal;
    RegTensor<uint32_t> sign, zero;
    MaskReg invalid;
    Mul(value, value, inverse, mask);
    Abs(magnitude, value, mask);
    Mins(magnitude, magnitude, 6.0f, mask);
    ShiftRights(step, (RegTensor<int32_t>&)magnitude, static_cast<int16_t>(23), mask);
    Adds(step, step, -127, mask);
    Maxs(step, step, 0, mask);
    Adds(step, step, -1, mask);
    Muls(reciprocal, step, -1, mask);
    Adds(reciprocal, reciprocal, 127, mask);
    ShiftLefts(reciprocal, reciprocal, static_cast<int16_t>(23), mask);
    Mul(magnitude, magnitude, (RegTensor<float>&)reciprocal, mask);
    Truncate<float, RoundMode::CAST_RINT>(magnitude, magnitude, mask);
    Adds(step, step, 127, mask);
    ShiftLefts(step, step, static_cast<int16_t>(23), mask);
    Mul(magnitude, magnitude, (RegTensor<float>&)step, mask);
    ShiftRights(sign, (RegTensor<uint32_t>&)value, static_cast<int16_t>(31), mask);
    ShiftLefts(sign, sign, static_cast<int16_t>(31), mask);
    Or((RegTensor<uint32_t>&)magnitude, (RegTensor<uint32_t>&)magnitude, sign, mask);
    Duplicate(zero, 0U);
    Compares<float, CMPMODE::EQ>(invalid, inverse, 0.0f, mask);
    Select((RegTensor<uint32_t>&)value, zero, (RegTensor<uint32_t>&)magnitude, invalid);
}

template <typename TX>
__simd_vf__ inline void VFDataMxFp4CeilWide(__ubuf__ TX* xAddr, __ubuf__ uint16_t* inverseAddr, __ubuf__ int8_t* yAddr,
                                            uint16_t loops)
{
    RegTensor<TX> x0, x1;
    RegTensor<bfloat16_t> inverseBf16, b0, b1, b2, b3;
    RegTensor<float> inverse, f0, f1, f2, f3;
    RegTensor<fp4x2_e2m1_t> q0, q1;
    MaskReg mask16 = CreateMask<uint16_t>();
    MaskReg mask32 = CreateMask<float>();
    static constexpr CastTrait toBf16 = {RegLayout::ZERO, SatMode::NO_SAT, MaskMergeMode::ZEROING,
                                         RoundMode::CAST_RINT};
    static constexpr CastTrait toFp4 = {RegLayout::ZERO, SatMode::UNKNOWN, MaskMergeMode::ZEROING,
                                        RoundMode::CAST_RINT};
    for (uint16_t i = 0; i < loops; i++) {
        LoadAlign<bfloat16_t, LoadDist::DIST_E2B_B16>(inverseBf16,
                                                      reinterpret_cast<__ubuf__ bfloat16_t*>(inverseAddr) + i * 8);
        Cast<float, bfloat16_t, castTraitB162B32Even>(inverse, inverseBf16, mask16);
        LoadAlign<TX, PostLiteral::POST_MODE_UPDATE, LoadDist::DIST_DINTLV_B16>(x0, x1, xAddr, 256);
        Cast<float, TX, castTraitB162B32Even>(f0, x0, mask16);
        Cast<float, TX, traitB16ToB32Layout1>(f1, x0, mask16);
        Cast<float, TX, castTraitB162B32Even>(f2, x1, mask16);
        Cast<float, TX, traitB16ToB32Layout1>(f3, x1, mask16);
        RoundMxFp4CeilWide(f0, inverse, mask32);
        RoundMxFp4CeilWide(f1, inverse, mask32);
        RoundMxFp4CeilWide(f2, inverse, mask32);
        RoundMxFp4CeilWide(f3, inverse, mask32);
        Cast<bfloat16_t, float, toBf16>(b0, f0, mask32);
        Cast<bfloat16_t, float, toBf16>(b1, f1, mask32);
        Cast<bfloat16_t, float, toBf16>(b2, f2, mask32);
        Cast<bfloat16_t, float, toBf16>(b3, f3, mask32);
        Pack((RegTensor<uint16_t>&)b0, (RegTensor<uint32_t>&)b0);
        Pack((RegTensor<uint16_t>&)b1, (RegTensor<uint32_t>&)b1);
        Pack((RegTensor<uint16_t>&)b2, (RegTensor<uint32_t>&)b2);
        Pack((RegTensor<uint16_t>&)b3, (RegTensor<uint32_t>&)b3);
        Interleave(b0, b1, b0, b1);
        Interleave(b2, b3, b2, b3);
        Interleave(b0, b2, b0, b2);
        Cast<fp4x2_e2m1_t, bfloat16_t, toFp4>(q0, b0, mask16);
        Cast<fp4x2_e2m1_t, bfloat16_t, toFp4>(q1, b2, mask16);
        StoreAlign<int8_t, PostLiteral::POST_MODE_UPDATE, StoreDist::DIST_PACK4_B32>(yAddr, (RegTensor<int8_t>&)q0, 64,
                                                                                     mask16);
        StoreAlign<int8_t, PostLiteral::POST_MODE_UPDATE, StoreDist::DIST_PACK4_B32>(yAddr, (RegTensor<int8_t>&)q1, 64,
                                                                                     mask16);
    }
}

template <typename TCache, typename TScale, typename TX>
__aicore__ inline void VFProcessDynamicMxFp4Quant(const LocalTensor<int8_t>& yLocal,
                                                  const LocalTensor<TScale>& scaleLocal, const LocalTensor<TX>& xLocal,
                                                  const LocalTensor<uint16_t>& maxExpLocal,
                                                  const LocalTensor<uint16_t>& halfScaleLocal, const uint16_t curRowNum,
                                                  const uint32_t curColNum, const int64_t scaleAlg = 0)
{
    constexpr bool isE1M2 = AscendC::IsSameType<TCache, float4_e1m2x2_t>::value;

    constexpr uint32_t vRegSize = VL_FP32 * static_cast<uint32_t>(sizeof(float));
    constexpr uint32_t ubBlockSize = 32U;
    const uint32_t vlForB16 = vRegSize / static_cast<uint32_t>(sizeof(TX));
    const uint32_t numUbBlocksPerVReg = vRegSize / ubBlockSize;

    const uint32_t scaleCol = (curColNum + MX_BLOCK_SIZE_MXFP4 - 1) / MX_BLOCK_SIZE_MXFP4;
    const uint32_t xRowAlign = RoundUp<TX>(curColNum);
    const uint32_t cacheRowAlign = RoundUp<int8_t>((curColNum + 1) / 2);
    const uint32_t scaleColPack = (scaleCol + 1U) & ~1U;

    uint16_t loopNumX =
        static_cast<uint16_t>((curColNum + vlForB16 * DIGIT_TWO_MAXFP4 - 1) / (vlForB16 * DIGIT_TWO_MAXFP4));
    uint16_t loopNumScale = static_cast<uint16_t>((scaleColPack + vlForB16 - 1) / vlForB16);
    const uint32_t scaleRowBytes = ((scaleCol * static_cast<uint32_t>(sizeof(TScale)) + 63U) / 64U) * 64U;

    auto xAddr = reinterpret_cast<__ubuf__ TX*>(xLocal.GetPhyAddr());
    auto cacheAddr = reinterpret_cast<__ubuf__ int8_t*>(yLocal.GetPhyAddr());
    auto scaleByteAddr = reinterpret_cast<__ubuf__ uint8_t*>(scaleLocal.GetPhyAddr());
    auto maxExpAddr = reinterpret_cast<__ubuf__ uint16_t*>(maxExpLocal.GetPhyAddr());
    auto halfScaleAddr = reinterpret_cast<__ubuf__ uint16_t*>(halfScaleLocal.GetPhyAddr());

    for (uint16_t r = 0; r < curRowNum; r++) {
        __ubuf__ TX* rowXAddr = xAddr + r * xRowAlign;
        __ubuf__ int8_t* rowCacheAddr = cacheAddr + r * cacheRowAlign;
        __ubuf__ uint16_t* rowScaleAddr = reinterpret_cast<__ubuf__ uint16_t*>(scaleByteAddr + r * scaleRowBytes);

        // Full batches of 64 scales keep every wide load/store within the existing scratch buffers.
        // Other widths retain the masked path, including non-32-byte-aligned packed rows.
        if (scaleAlg == 1 && curColNum % 2048 == 0) {
            VFMaxMxFp4CeilWide<TX>(rowXAddr, maxExpAddr, curColNum / 256);
            VFScaleMxFp4CeilWide<TX>(maxExpAddr, halfScaleAddr, reinterpret_cast<__ubuf__ uint8_t*>(rowScaleAddr),
                                     scaleCol / 64);
            VFDataMxFp4CeilWide<TX>(rowXAddr, halfScaleAddr, rowCacheAddr, curColNum / 256);
            continue;
        }
        if (scaleAlg == 1) {
            VFQuantMxFp4Ceil<TX>(rowXAddr, reinterpret_cast<__ubuf__ uint8_t*>(rowCacheAddr),
                                 reinterpret_cast<__ubuf__ uint8_t*>(rowScaleAddr), scaleCol);
            continue;
        }

        if constexpr (isE1M2) {
            vfComputeMaxExpMXFP4<TX, fp4x2_e1m2_t>(rowXAddr, maxExpAddr, curColNum, loopNumX, vlForB16,
                                                   numUbBlocksPerVReg);
            vfComputeScaleMXFP4<TX, fp4x2_e1m2_t>(maxExpAddr, rowScaleAddr, halfScaleAddr, scaleCol, scaleColPack,
                                                  loopNumScale, FP4_E1M2_MAX_EXP, vlForB16);
            vfComputeDataMXFP4<TX, fp4x2_e1m2_t>(rowXAddr, halfScaleAddr, rowCacheAddr, curColNum, loopNumX, vlForB16,
                                                 numUbBlocksPerVReg);
        } else {
            vfComputeMaxExpMXFP4<TX, fp4x2_e2m1_t>(rowXAddr, maxExpAddr, curColNum, loopNumX, vlForB16,
                                                   numUbBlocksPerVReg);
            vfComputeScaleMXFP4<TX, fp4x2_e2m1_t>(maxExpAddr, rowScaleAddr, halfScaleAddr, scaleCol, scaleColPack,
                                                  loopNumScale, FP4_E2M1_BF16_MAX_EXP, vlForB16);
            vfComputeDataMXFP4<TX, fp4x2_e2m1_t>(rowXAddr, halfScaleAddr, rowCacheAddr, curColNum, loopNumX, vlForB16,
                                                 numUbBlocksPerVReg);
        }
    }
}

} // namespace IndexerQuantCache

#endif // INDEXER_QUANT_CACHE_MX_FP4_BASE_H
