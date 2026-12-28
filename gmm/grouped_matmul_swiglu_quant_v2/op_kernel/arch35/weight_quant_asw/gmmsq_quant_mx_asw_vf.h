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
 * \file gmmsq_quant_mx_asw_vf.h
 * \brief SIMD-VF functions for GMM SwiGLU + MX Quantization.
 */

#pragma once

#if ASC_DEVKIT_MAJOR >= 9
#include "kernel_basic_intf.h"
#else
#include "kernel_operator.h"
#include "kernel_operator_intf.h"
#endif

namespace WeightQuantGroupedMatmul::Arch35 {

namespace MicroAPI = AscendC::MicroAPI;
using AscendC::BLOCK_CUBE;
using AscendC::VECTOR_REG_WIDTH;
using AscendC::MicroAPI::AddrReg;
using AscendC::MicroAPI::MaskReg;
using AscendC::MicroAPI::RegTensor;

static constexpr AscendC::MicroAPI::DivSpecificMode DIV_MODE = {
    AscendC::MicroAPI::MaskMergeMode::ZEROING,
    true,
};
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 9201
static constexpr AscendC::MicroAPI::DivSpecificMode DIV_MODE_MODE2_FAST = {
    AscendC::MicroAPI::MaskMergeMode::ZEROING,
    false,
    AscendC::DivAlgo::PRECISION_1ULP_FTZ_TRUE,
};
#endif

static constexpr AscendC::MicroAPI::CastTrait CAST_FP32_TO_BF16 = {
    AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::NO_SAT, AscendC::MicroAPI::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT};

/*!
 * \brief Computes SwiGLU activation using vector instructions.
 *
 * \param[in] firstSrc          Swish branch input in UB.
 * \param[in] secondSrc         Gate branch input in UB.
 * \param[in] gluResAddr        Output UB address for SwiGLU result.
 * \param[in] mSize             M dimension size.
 * \param[in] nSize             N dimension size.
 * \param[in] nSrcUbAligned     Aligned N stride for source UB.
 * \param[in] nDstUbAligned     Aligned N stride for destination UB.
 * \param[in] oneRowRepeatTimes Number of vector repeats per row.
 * \param[in] sizePerRepeat     Elements processed per vector repeat.
 */
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 9201
template <typename DataTypeIn, bool HasMulFactor = true, bool ApplyClamp = false, bool UseFastDiv = false>
#else
template <typename DataTypeIn, bool HasMulFactor = true, bool ApplyClamp = false>
#endif
__simd_vf__ inline void GmmSwigluVf(__ubuf__ DataTypeIn* firstSrc, __ubuf__ DataTypeIn* secondSrc,
                                    __ubuf__ bfloat16_t* gluResAddr, uint16_t mSize, uint16_t nSize,
                                    uint32_t nSrcUbAligned, uint32_t nDstUbAligned, uint16_t oneRowRepeatTimes,
                                    uint16_t sizePerRepeat, float clampLimit = 7.0F, float gluAlpha = 1.702F,
                                    float gluBias = 1.0F)
{
    const float scalarOne = 1.0;
    const float mulFactor = 64.0; // 64：GMM缩小64倍在此处补齐
    for (uint16_t mIdx = 0; mIdx < mSize; mIdx++) {
        uint32_t elementNum = nSize;
        AscendC::MicroAPI::MaskReg mask = AscendC::MicroAPI::UpdateMask<DataTypeIn>(elementNum);
        for (uint16_t vfBlockIdx = 0; vfBlockIdx < oneRowRepeatTimes; vfBlockIdx++) {
            AscendC::MicroAPI::RegTensor<bfloat16_t> verg4;
            AscendC::MicroAPI::RegTensor<float> swishInput, gateInput;
            AscendC::MicroAPI::RegTensor<float> verg0, verg1, verg2, verg3, swishOutput;

            uint32_t l0cOutOffset = mIdx * nSrcUbAligned + vfBlockIdx * sizePerRepeat;

            // 1. Load Swish branch
            AscendC::MicroAPI::LoadAlign(swishInput, firstSrc + l0cOutOffset);
            if constexpr (HasMulFactor) {
                MicroAPI::Muls(swishInput, swishInput, mulFactor, mask);
            }

            if constexpr (ApplyClamp) {
                MicroAPI::Mins(swishInput, swishInput, clampLimit, mask);
            }
            // Select the VF specialization outside SIMD: scalar FP32 select is not supported.
            if constexpr (ApplyClamp) {
                AscendC::MicroAPI::Muls(verg0, swishInput, -gluAlpha, mask);
            } else {
                AscendC::MicroAPI::Muls(verg0, swishInput, -scalarOne, mask);
            }
            AscendC::MicroAPI::Exp(verg1, verg0, mask);
            AscendC::MicroAPI::Adds(verg2, verg1, scalarOne, mask);
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 9201
            if constexpr (UseFastDiv) {
                AscendC::MicroAPI::Div<float, &DIV_MODE_MODE2_FAST>(swishOutput, swishInput, verg2, mask);
            } else {
                AscendC::MicroAPI::Div<float, &DIV_MODE>(swishOutput, swishInput, verg2, mask);
            }
#else
            AscendC::MicroAPI::Div<float, &DIV_MODE>(swishOutput, swishInput, verg2, mask);
#endif

            // 3. Load Gate branch
            AscendC::MicroAPI::LoadAlign(gateInput, secondSrc + l0cOutOffset);
            if constexpr (HasMulFactor) {
                MicroAPI::Muls(gateInput, gateInput, mulFactor, mask);
            }

            if constexpr (ApplyClamp) {
                MicroAPI::Maxs(gateInput, gateInput, -clampLimit, mask);
                MicroAPI::Mins(gateInput, gateInput, clampLimit, mask);
                MicroAPI::Adds(gateInput, gateInput, gluBias, mask);
            }

            // 4. SwiGLU: Swish(x) * gate
            AscendC::MicroAPI::Mul(verg3, swishOutput, gateInput, mask);

            // 5. Cast to BF16 and store
            AscendC::MicroAPI::Cast<bfloat16_t, float, CAST_FP32_TO_BF16>(verg4, verg3, mask);
            uint32_t dstUbOffset = mIdx * nDstUbAligned + vfBlockIdx * sizePerRepeat;
            AscendC::MicroAPI::StoreAlign<bfloat16_t, AscendC::MicroAPI::StoreDist::DIST_PACK_B32>(
                gluResAddr + dstUbOffset, verg4, mask);
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 9201
        }
    }
}

/*!
 * \brief Dual-vector mode-2 SwiGLU VF: interleaves two independent FP32 vectors to hide Exp/Div latency.
 */
template <typename DataTypeIn, bool HasMulFactor = false>
__simd_vf__ inline void GmmSwigluMode2DualVf(__ubuf__ DataTypeIn* firstSrc, __ubuf__ DataTypeIn* secondSrc,
                                             __ubuf__ bfloat16_t* gluResAddr, uint16_t mSize, uint16_t pairRepeatTimes,
                                             uint32_t nSrcUbAligned, uint32_t nDstUbAligned, uint16_t sizePerRepeat,
                                             float clampLimit = 7.0F, float gluAlpha = 1.5F, float gluBias = 1.0F)
{
    const float scalarOne = 1.0F;
    const float mulFactor = 64.0F;
    AscendC::MicroAPI::MaskReg mask = AscendC::MicroAPI::CreateMask<float, AscendC::MicroAPI::MaskPattern::ALL>();
    for (uint16_t mIdx = 0; mIdx < mSize; mIdx++) {
        for (uint16_t pairIdx = 0; pairIdx < pairRepeatTimes; pairIdx++) {
            uint32_t column = static_cast<uint32_t>(pairIdx) * 2U * sizePerRepeat;
            uint32_t srcOffset = static_cast<uint32_t>(mIdx) * nSrcUbAligned + column;
            AscendC::MicroAPI::RegTensor<float> a0, a1, b0, b1, exp0, exp1, out0, out1;
            AscendC::MicroAPI::RegTensor<bfloat16_t> bf0, bf1;

            AscendC::MicroAPI::LoadAlign(a0, firstSrc + srcOffset);
            AscendC::MicroAPI::LoadAlign(a1, firstSrc + srcOffset + sizePerRepeat);
            AscendC::MicroAPI::LoadAlign(b0, secondSrc + srcOffset);
            AscendC::MicroAPI::LoadAlign(b1, secondSrc + srcOffset + sizePerRepeat);
            if constexpr (HasMulFactor) {
                AscendC::MicroAPI::Muls(a0, a0, mulFactor, mask);
                AscendC::MicroAPI::Muls(a1, a1, mulFactor, mask);
                AscendC::MicroAPI::Muls(b0, b0, mulFactor, mask);
                AscendC::MicroAPI::Muls(b1, b1, mulFactor, mask);
            }
            AscendC::MicroAPI::Mins(a0, a0, clampLimit, mask);
            AscendC::MicroAPI::Mins(a1, a1, clampLimit, mask);
            AscendC::MicroAPI::Muls(exp0, a0, -gluAlpha, mask);
            AscendC::MicroAPI::Muls(exp1, a1, -gluAlpha, mask);
            AscendC::MicroAPI::Exp(exp0, exp0, mask);
            AscendC::MicroAPI::Exp(exp1, exp1, mask);
            AscendC::MicroAPI::Adds(exp0, exp0, scalarOne, mask);
            AscendC::MicroAPI::Adds(exp1, exp1, scalarOne, mask);
            AscendC::MicroAPI::Div<float, &DIV_MODE_MODE2_FAST>(out0, a0, exp0, mask);
            AscendC::MicroAPI::Div<float, &DIV_MODE_MODE2_FAST>(out1, a1, exp1, mask);
            AscendC::MicroAPI::Maxs(b0, b0, -clampLimit, mask);
            AscendC::MicroAPI::Maxs(b1, b1, -clampLimit, mask);
            AscendC::MicroAPI::Mins(b0, b0, clampLimit, mask);
            AscendC::MicroAPI::Mins(b1, b1, clampLimit, mask);
            AscendC::MicroAPI::Adds(b0, b0, gluBias, mask);
            AscendC::MicroAPI::Adds(b1, b1, gluBias, mask);
            AscendC::MicroAPI::Mul(out0, out0, b0, mask);
            AscendC::MicroAPI::Mul(out1, out1, b1, mask);
            AscendC::MicroAPI::Cast<bfloat16_t, float, CAST_FP32_TO_BF16>(bf0, out0, mask);
            AscendC::MicroAPI::Cast<bfloat16_t, float, CAST_FP32_TO_BF16>(bf1, out1, mask);
            uint32_t dstOffset = static_cast<uint32_t>(mIdx) * nDstUbAligned + column;
            AscendC::MicroAPI::StoreAlign<bfloat16_t, AscendC::MicroAPI::StoreDist::DIST_PACK_B32>(
                gluResAddr + dstOffset, bf0, mask);
            AscendC::MicroAPI::StoreAlign<bfloat16_t, AscendC::MicroAPI::StoreDist::DIST_PACK_B32>(
                gluResAddr + dstOffset + sizePerRepeat, bf1, mask);
#endif
        }
    }
}

/*!
 * \brief Extracts maximum exponent per 32-byte block from source UB.
 *
 * \param[in] srcAddr             Source UB address (bfloat16_t).
 * \param[in] maxExpAddr          Destination UB address for max exponents.
 * \param[in] totalCountInUB      Total element count in UB to process.
 * \param[in] loopNum             Number of vector loops required.
 * \param[in] vlForHalfNumber     Vector length for half precision elements.
 * \param[in] elementAfterReduce  Element count after reduction.
 */
__simd_vf__ inline void ComputeMaxExpVf(__ubuf__ bfloat16_t* srcAddr, __ubuf__ uint16_t* maxExpAddr,
                                        uint32_t totalCountInUB, uint16_t loopNum, uint32_t vlForHalfNumber,
                                        uint16_t elementAfterReduce)
{
    AscendC::MicroAPI::RegTensor<bfloat16_t> vdExp0, vdExp1;
    AscendC::MicroAPI::RegTensor<uint16_t> vdExpExtract0, vdExpExtract1;
    AscendC::MicroAPI::RegTensor<uint16_t> expMaskBF16;
    // 0x7f80：BF16 指数位掩码，不包含符号位和尾数位。
    AscendC::MicroAPI::Duplicate(expMaskBF16, static_cast<uint16_t>(0x7f80));

    AscendC::MicroAPI::RegTensor<uint16_t> vdMaxExp;
    AscendC::MicroAPI::MaskReg scaleMask1;
    AscendC::MicroAPI::UnalignReg u1;

    for (uint16_t i = 0; i < loopNum; i++) {
        scaleMask1 = AscendC::MicroAPI::UpdateMask<bfloat16_t>(totalCountInUB);

        AscendC::MicroAPI::LoadAlign<bfloat16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE,
                                     // 2：一次解交织加载两个 BF16 向量。
                                     AscendC::MicroAPI::LoadDist::DIST_DINTLV_B16>(vdExp0, vdExp1, srcAddr,
                                                                                   vlForHalfNumber * 2);

        AscendC::MicroAPI::And(vdExpExtract0, (AscendC::MicroAPI::RegTensor<uint16_t>&)vdExp0, expMaskBF16, scaleMask1);
        AscendC::MicroAPI::And(vdExpExtract1, (AscendC::MicroAPI::RegTensor<uint16_t>&)vdExp1, expMaskBF16, scaleMask1);

        AscendC::MicroAPI::Max(vdMaxExp, vdExpExtract0, vdExpExtract1, scaleMask1);
        AscendC::MicroAPI::ReduceMaxWithDataBlock(vdMaxExp, vdMaxExp, scaleMask1);

        AscendC::MicroAPI::StoreUnAlign<uint16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(
            maxExpAddr, vdMaxExp, u1, elementAfterReduce);
    }
    AscendC::MicroAPI::StoreUnAlignPost(maxExpAddr, u1, 0);
}

/*!
 * \brief Computes MX scale (E8M0) and half-scale from max exponents.
 *
 * \param[in] maxExpAddr          Source UB address for max exponents.
 * \param[in] mxScaleLocalAddr    Destination UB address for MX scale.
 * \param[in] halfScaleLocalAddr  Destination UB address for half-scale.
 * \param[in] totalScaleInUB      Total scale element count in UB.
 * \param[in] loopNumScale        Number of vector loops for scale computation.
 * \param[in] vlForHalfNumber     Vector length for half precision elements.
 * \param[in] fpEmax              FP format max exponent value.
 */
__simd_vf__ inline void ComputeScaleVf(__ubuf__ uint16_t* maxExpAddr, __ubuf__ uint16_t* mxScaleLocalAddr,
                                       __ubuf__ uint16_t* halfScaleLocalAddr, uint32_t totalScaleInUB,
                                       uint16_t loopNumScale, uint32_t vlForHalfNumber, uint16_t fpEmax)
{
    AscendC::MicroAPI::RegTensor<uint16_t> expMask, sharedExp, scaleValue, scaleOffset, halfScale, fp8NanRegTensor;
    AscendC::MicroAPI::MaskReg cmpResult, zeroMask, invalidDataMask, specialDataMask, preMaskScale;
    AscendC::MicroAPI::RegTensor<uint16_t> vdMaxExp;
    AscendC::MicroAPI::RegTensor<uint16_t> maxExpValue, zeroRegTensor, nanRegTensor, specialExpRegTensor;
    AscendC::MicroAPI::Duplicate(maxExpValue, fpEmax);
    AscendC::MicroAPI::Duplicate(expMask, static_cast<uint16_t>(0x7f80));
    // 0x7f00：构造 BF16 逆 scale 时使用的指数偏移位模式。
    AscendC::MicroAPI::Duplicate(scaleOffset, static_cast<uint16_t>(0x7f00));
    // 0x00ff：E8M0 scale 的 NaN 编码。
    AscendC::MicroAPI::Duplicate(fp8NanRegTensor, static_cast<uint16_t>(0x00ff));
    AscendC::MicroAPI::Duplicate(zeroRegTensor, static_cast<uint16_t>(0));
    // 0x7f81：BF16 NaN 位模式。
    AscendC::MicroAPI::Duplicate(nanRegTensor, static_cast<uint16_t>(0x7f81));
    // 0x0040：sharedExp == 0x7f00的边界情况
    // 0x0040：sharedExp 为 0x7f00 时的特殊逆 scale 位模式。
    AscendC::MicroAPI::Duplicate(specialExpRegTensor, static_cast<uint16_t>(0x0040));

    for (uint16_t i = 0; i < loopNumScale; i++) {
        preMaskScale = AscendC::MicroAPI::UpdateMask<uint16_t>(totalScaleInUB);

        AscendC::MicroAPI::LoadAlign<uint16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(vdMaxExp, maxExpAddr,
                                                                                                 vlForHalfNumber);
        // 检测 INF/NAN 和 zero
        AscendC::MicroAPI::Compare<uint16_t, AscendC::CMPMODE::NE>(cmpResult, vdMaxExp, expMask, preMaskScale);
        AscendC::MicroAPI::Compare<uint16_t, AscendC::CMPMODE::NE>(zeroMask, vdMaxExp, zeroRegTensor, preMaskScale);
        AscendC::MicroAPI::Compare<uint16_t, AscendC::CMPMODE::LE>(invalidDataMask, vdMaxExp, maxExpValue,
                                                                   preMaskScale);
        AscendC::MicroAPI::Select<uint16_t>(vdMaxExp, maxExpValue, vdMaxExp, invalidDataMask);

        AscendC::MicroAPI::Sub(sharedExp, vdMaxExp, maxExpValue, preMaskScale);
        // 7：右移7位
        // 7：去掉 BF16 的 7 位尾数，提取指数编码。
        AscendC::MicroAPI::ShiftRights(scaleValue, sharedExp, static_cast<int16_t>(7), preMaskScale);
        AscendC::MicroAPI::Select<uint16_t>(scaleValue, scaleValue, fp8NanRegTensor, cmpResult);
        AscendC::MicroAPI::Select<uint16_t>(scaleValue, scaleValue, zeroRegTensor, zeroMask);

        AscendC::MicroAPI::StoreAlign<uint16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE,
                                      AscendC::MicroAPI::StoreDist::DIST_PACK_B16>(mxScaleLocalAddr, scaleValue,
                                                                                   vlForHalfNumber >> 1, preMaskScale);

        AscendC::MicroAPI::Compare<uint16_t, AscendC::CMPMODE::EQ>(specialDataMask, sharedExp, scaleOffset,
                                                                   preMaskScale);

        AscendC::MicroAPI::Sub(halfScale, scaleOffset, sharedExp, preMaskScale);
        AscendC::MicroAPI::Select<uint16_t>(halfScale, halfScale, nanRegTensor, cmpResult);
        AscendC::MicroAPI::Select<uint16_t>(halfScale, halfScale, zeroRegTensor, zeroMask);
        AscendC::MicroAPI::Select<uint16_t>(halfScale, specialExpRegTensor, halfScale, specialDataMask);

        AscendC::MicroAPI::StoreAlign<uint16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(
            halfScaleLocalAddr, halfScale, vlForHalfNumber, preMaskScale);
    }
}

/*!
 * \brief Transposes MX scale layout from interleaved to block format per row.
 *
 * \param[in] srcAddr     Source UB address for scale data.
 * \param[in] dstAddr     Destination UB address for transposed scale block.
 * \param[in] mSize       M dimension size.
 * \param[in] scaleBlockN Number of scale elements per block.
 */
__simd_vf__ inline void TransMxScaleLayoutVf(__ubuf__ int8_t* srcAddr, __ubuf__ int8_t* dstAddr, uint16_t mSize,
                                             uint16_t scaleBlockN)
{
    for (uint16_t mIdx = 0; mIdx < mSize; ++mIdx) {
        uint32_t elemNum = scaleBlockN;
        AscendC::MicroAPI::MaskReg maskScaleN = AscendC::MicroAPI::UpdateMask<int8_t>(elemNum);
        AscendC::MicroAPI::RegTensor<int8_t> vreg0;
        AscendC::MicroAPI::UnalignReg u0;

        auto srcUb = srcAddr + mIdx * scaleBlockN;
        AscendC::MicroAPI::LoadUnAlignPre(u0, srcUb);
        AscendC::MicroAPI::LoadUnAlign(vreg0, u0, srcUb);

        auto dstUb = dstAddr + mIdx * AscendC::ONE_BLK_SIZE;
        AscendC::MicroAPI::StoreAlign<int8_t, AscendC::MicroAPI::StoreDist::DIST_NORM_B8>(dstUb, vreg0, maskScaleN);
    }
}

/*!
 * \brief Quantizes FP8 data using computed half-scale.
 *
 * \param[in] srcAddr             Source UB address (bfloat16_t).
 * \param[in] halfScaleLocalAddr  Half-scale UB address.
 * \param[in] outLocalAddr        Output UB address (int8_t).
 * \param[in] totalCountInUB      Total element count in UB to quantize.
 * \param[in] loopNum             Number of vector loops required.
 * \param[in] vlForHalfNumber     Vector length for half precision elements.
 * \param[in] elementAfterReduce  Element count after reduction.
 */
template <typename DataTypeOut>
__simd_vf__ inline void ComputeDataForQuantTargetFp8Vf(__ubuf__ bfloat16_t* srcAddr,
                                                       __ubuf__ uint16_t* halfScaleLocalAddr,
                                                       __ubuf__ int8_t* outLocalAddr, uint32_t totalCountInUB,
                                                       uint16_t loopNum, uint32_t vlForHalfNumber,
                                                       uint16_t elementAfterReduce)
{
    // 2：为拆分转换和打包存储建立双倍计数的 mask。
    uint32_t totalCountInUB2 = totalCountInUB * 2;

    AscendC::MicroAPI::MaskReg dataMask1, dataMask2, dataMask3, dataMask4;
    AscendC::MicroAPI::RegTensor<uint16_t> halfScaleForMul;
    AscendC::MicroAPI::RegTensor<bfloat16_t> vdExp0, vdExp1;
    AscendC::MicroAPI::RegTensor<float> vdExp0FP32Zero, vdExp0FP32One, vdExp1FP32Zero, vdExp1FP32One;
    AscendC::MicroAPI::RegTensor<DataTypeOut> vdExp0FP8Zero, vdExp0FP8One, vdExp1FP8Zero, vdExp1FP8One;

    static constexpr AscendC::MicroAPI::CastTrait castTraitZero = {
        AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::UNKNOWN,
        AscendC::MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};
    static constexpr AscendC::MicroAPI::CastTrait castTraitOne = {
        AscendC::MicroAPI::RegLayout::ONE, AscendC::MicroAPI::SatMode::UNKNOWN,
        AscendC::MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};
    static constexpr AscendC::MicroAPI::CastTrait castTrait32to8 = {
        AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::SAT, AscendC::MicroAPI::MaskMergeMode::ZEROING,
        AscendC::RoundMode::CAST_RINT};

    for (uint16_t i = 0; i < loopNum; i++) {
        dataMask1 = AscendC::MicroAPI::UpdateMask<bfloat16_t>(totalCountInUB);
        dataMask2 = AscendC::MicroAPI::UpdateMask<bfloat16_t>(totalCountInUB);
        dataMask3 = AscendC::MicroAPI::UpdateMask<bfloat16_t>(totalCountInUB2);
        dataMask4 = AscendC::MicroAPI::UpdateMask<bfloat16_t>(totalCountInUB2);

        AscendC::MicroAPI::LoadAlign<bfloat16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE,
                                     // 2：一次解交织加载两个 BF16 向量。
                                     AscendC::MicroAPI::LoadDist::DIST_DINTLV_B16>(vdExp0, vdExp1, srcAddr,
                                                                                   vlForHalfNumber * 2);

        AscendC::MicroAPI::LoadAlign<uint16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE,
                                     AscendC::MicroAPI::LoadDist::DIST_E2B_B16>(halfScaleForMul, halfScaleLocalAddr,
                                                                                elementAfterReduce);

        AscendC::MicroAPI::Mul(vdExp0, vdExp0, (AscendC::MicroAPI::RegTensor<bfloat16_t>&)halfScaleForMul, dataMask1);
        AscendC::MicroAPI::Mul(vdExp1, vdExp1, (AscendC::MicroAPI::RegTensor<bfloat16_t>&)halfScaleForMul, dataMask1);

        AscendC::MicroAPI::Interleave(vdExp0, vdExp1, vdExp0, vdExp1);

        AscendC::MicroAPI::Cast<float, bfloat16_t, castTraitZero>(vdExp0FP32Zero, vdExp0, dataMask1);
        AscendC::MicroAPI::Cast<float, bfloat16_t, castTraitOne>(vdExp0FP32One, vdExp0, dataMask1);
        AscendC::MicroAPI::Interleave(vdExp0FP32Zero, vdExp0FP32One, vdExp0FP32Zero, vdExp0FP32One);
        AscendC::MicroAPI::Cast<DataTypeOut, float, castTrait32to8>(vdExp0FP8Zero, vdExp0FP32Zero, dataMask3);
        AscendC::MicroAPI::Cast<DataTypeOut, float, castTrait32to8>(vdExp0FP8One, vdExp0FP32One, dataMask3);

        AscendC::MicroAPI::Cast<float, bfloat16_t, castTraitZero>(vdExp1FP32Zero, vdExp1, dataMask2);
        AscendC::MicroAPI::Cast<float, bfloat16_t, castTraitOne>(vdExp1FP32One, vdExp1, dataMask2);
        AscendC::MicroAPI::Interleave(vdExp1FP32Zero, vdExp1FP32One, vdExp1FP32Zero, vdExp1FP32One);
        AscendC::MicroAPI::Cast<DataTypeOut, float, castTrait32to8>(vdExp1FP8Zero, vdExp1FP32Zero, dataMask4);
        AscendC::MicroAPI::Cast<DataTypeOut, float, castTrait32to8>(vdExp1FP8One, vdExp1FP32One, dataMask4);

        // 64：使用DIST_PACK4_B32进行搬运4个float8拼成一个float32，256 / 4 = 64
        AscendC::MicroAPI::StoreAlign<int8_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE,
                                      AscendC::MicroAPI::StoreDist::DIST_PACK4_B32>(
            // 64：每次 PACK4 存储后输出地址前进 64 个 int8 元素。
            outLocalAddr, (AscendC::MicroAPI::RegTensor<int8_t>&)vdExp0FP8Zero, static_cast<int64_t>(64), dataMask3);
        AscendC::MicroAPI::StoreAlign<int8_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE,
                                      AscendC::MicroAPI::StoreDist::DIST_PACK4_B32>(
            // 64：每次 PACK4 存储后输出地址前进 64 个 int8 元素。
            outLocalAddr, (AscendC::MicroAPI::RegTensor<int8_t>&)vdExp0FP8One, static_cast<int64_t>(64), dataMask3);
        AscendC::MicroAPI::StoreAlign<int8_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE,
                                      AscendC::MicroAPI::StoreDist::DIST_PACK4_B32>(
            // 64：每次 PACK4 存储后输出地址前进 64 个 int8 元素。
            outLocalAddr, (AscendC::MicroAPI::RegTensor<int8_t>&)vdExp1FP8Zero, static_cast<int64_t>(64), dataMask4);
        AscendC::MicroAPI::StoreAlign<int8_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE,
                                      AscendC::MicroAPI::StoreDist::DIST_PACK4_B32>(
            // 64：每次 PACK4 存储后输出地址前进 64 个 int8 元素。
            outLocalAddr, (AscendC::MicroAPI::RegTensor<int8_t>&)vdExp1FP8One, static_cast<int64_t>(64), dataMask4);
    }
}

#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 9201

/*!
 * rief Fast FP8 quantization using direct BF16->FP8 conversion (DAV9201).
 */
template <typename DataTypeOut>
__simd_vf__ inline void ComputeDataForQuantTargetFp8FastVf(__ubuf__ bfloat16_t* srcAddr,
                                                           __ubuf__ uint16_t* halfScaleLocalAddr,
                                                           __ubuf__ int8_t* outLocalAddr, uint32_t totalCountInUB,
                                                           uint16_t loopNum, uint32_t vlForHalfNumber,
                                                           uint16_t elementAfterReduce)
{
    uint32_t remainingPairs = (totalCountInUB + 1U) / 2U;
    uint32_t remainingOut = totalCountInUB;
    AscendC::MicroAPI::MaskReg dataMask, outMask;
    AscendC::MicroAPI::MaskReg fullB8 = AscendC::MicroAPI::CreateMask<uint8_t>();
    AscendC::MicroAPI::RegTensor<uint16_t> halfScaleForMul;
    AscendC::MicroAPI::RegTensor<bfloat16_t> vdExp0, vdExp1;
    AscendC::MicroAPI::RegTensor<DataTypeOut> vdExp0FP8, vdExp1FP8;
    AscendC::MicroAPI::RegTensor<uint8_t> merged;

    static constexpr AscendC::MicroAPI::CastTrait castTraitEven = {
        AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::SAT, AscendC::MicroAPI::MaskMergeMode::ZEROING,
        AscendC::RoundMode::CAST_RINT};
    static constexpr AscendC::MicroAPI::CastTrait castTraitOdd = {
        AscendC::MicroAPI::RegLayout::ONE, AscendC::MicroAPI::SatMode::SAT, AscendC::MicroAPI::MaskMergeMode::ZEROING,
        AscendC::RoundMode::CAST_RINT};

    for (uint16_t i = 0; i < loopNum; i++) {
        dataMask = AscendC::MicroAPI::UpdateMask<bfloat16_t>(remainingPairs);
        outMask = AscendC::MicroAPI::UpdateMask<int8_t>(remainingOut);

        AscendC::MicroAPI::LoadAlign<bfloat16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE,
                                     AscendC::MicroAPI::LoadDist::DIST_DINTLV_B16>(vdExp0, vdExp1, srcAddr,
                                                                                   vlForHalfNumber * 2);
        AscendC::MicroAPI::LoadAlign<uint16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE,
                                     AscendC::MicroAPI::LoadDist::DIST_E2B_B16>(halfScaleForMul, halfScaleLocalAddr,
                                                                                elementAfterReduce);

        AscendC::MicroAPI::Mul(vdExp0, vdExp0, (AscendC::MicroAPI::RegTensor<bfloat16_t>&)halfScaleForMul, dataMask);
        AscendC::MicroAPI::Mul(vdExp1, vdExp1, (AscendC::MicroAPI::RegTensor<bfloat16_t>&)halfScaleForMul, dataMask);

        AscendC::MicroAPI::Cast<DataTypeOut, bfloat16_t, castTraitEven>(vdExp0FP8, vdExp0, dataMask);
        AscendC::MicroAPI::Cast<DataTypeOut, bfloat16_t, castTraitOdd>(vdExp1FP8, vdExp1, dataMask);
        AscendC::MicroAPI::Or(merged, (AscendC::MicroAPI::RegTensor<uint8_t>&)vdExp0FP8,
                              (AscendC::MicroAPI::RegTensor<uint8_t>&)vdExp1FP8, fullB8);
        AscendC::MicroAPI::StoreAlign<int8_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE,
                                      AscendC::MicroAPI::StoreDist::DIST_NORM_B8>(
            outLocalAddr, (AscendC::MicroAPI::RegTensor<int8_t>&)merged, static_cast<int64_t>(vlForHalfNumber * 2),
            outMask);
    }
}

#endif
} // namespace WeightQuantGroupedMatmul::Arch35
