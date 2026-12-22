/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ARCH35_CHUNK_KDA_FWD_PREPARE_VEC_H
#define ARCH35_CHUNK_KDA_FWD_PREPARE_VEC_H

#include <type_traits>

#include "kernel_operator.h"

#include "chunk_kda_fwd_prepare_policy.h"
#include "../../chunk_kda_fwd_struct.h"
#include "chunk_kda_fwd_prepare_utils.h"

namespace KdaPrepare::Arch35 {

namespace Detail {

using namespace AscendC::MicroAPI;

constexpr CastTrait kHalfToFloatZero = {
    RegLayout::ZERO,
    SatMode::SAT,
    MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_NONE,
};
constexpr CastTrait kHalfToFloatOne = {
    RegLayout::ONE,
    SatMode::SAT,
    MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_NONE,
};

template <typename T, bool Broadcast = false>
__simd_callee__ inline void LoadIn(RegTensor<T>& dst, __ubuf__ T* src)
{
    if constexpr (Broadcast) {
        if constexpr (std::is_same<T, float>::value) {
            LoadAlign<T, LoadDist::DIST_BRC_B32>(dst, src);
        } else {
            LoadAlign<T, LoadDist::DIST_BRC_B16>(dst, src);
        }
    } else {
        LoadAlign<T, LoadDist::DIST_NORM>(dst, src);
    }
}

template <typename T>
__simd_callee__ inline void CastHalf2Float(RegTensor<float>& low, RegTensor<float>& high, RegTensor<T>& src,
                                           MaskReg& mask)
{
    Cast<float, T, kHalfToFloatZero>(low, src, mask);
    Cast<float, T, kHalfToFloatOne>(high, src, mask);
}

template <typename T>
__simd_callee__ inline void ZeroElements(__ubuf__ T* dst, uint32_t elements)
{
    constexpr uint32_t kStepWords = 256U / sizeof(uint32_t);
    MaskReg mask = CreateMask<uint32_t, MaskPattern::ALL>();
    RegTensor<uint32_t> zero;
    Duplicate(zero, 0U, mask);
    __ubuf__ uint32_t* words = reinterpret_cast<__ubuf__ uint32_t*>(dst);
    const uint32_t wordCount = static_cast<uint32_t>((static_cast<uint64_t>(elements) * sizeof(T)) / sizeof(uint32_t));
    for (uint32_t offset = 0; offset < wordCount; offset += kStepWords) {
        StoreAlign(words + offset, zero, mask);
    }
}

template <typename GateT>
__simd_vf__ inline void ZeroStageV0InputsVf(__ubuf__ InputT* q, __ubuf__ InputT* k, __ubuf__ GateT* gate,
                                            __ubuf__ float* dtBias)
{
    ZeroElements<InputT>(q, Shape::kChunkRows * Shape::kHeadDim);
    ZeroElements<InputT>(k, Shape::kChunkRows * Shape::kHeadDim);
    ZeroElements<GateT>(gate, Shape::kChunkRows * Shape::kHeadDim);
    ZeroElements<float>(dtBias, Shape::kHeadDim);
}

template <typename T>
__simd_vf__ inline void ZeroMatrixVf(__ubuf__ T* dst, uint32_t elements)
{
    ZeroElements<T>(dst, elements);
}

constexpr static CastTrait kFp32ToInputRintZero = {
    RegLayout::ZERO,
    SatMode::NO_SAT,
    MaskMergeMode::MERGING,
    AscendC::RoundMode::CAST_RINT,
};
constexpr static CastTrait kFp32ToInputRintOne = {
    RegLayout::ONE,
    SatMode::NO_SAT,
    MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};
constexpr static CastTrait kFp32ToInputRintZeroing = {
    RegLayout::ZERO,
    SatMode::NO_SAT,
    MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};

__simd_callee__ inline void CastFp32ToInputRint(RegTensor<InputT>& dst, RegTensor<float>& low, RegTensor<float>& high,
                                                MaskReg& mask)
{
    Cast<InputT, float, kFp32ToInputRintOne>(dst, high, mask);
    Cast<InputT, float, kFp32ToInputRintZero>(dst, low, mask);
}

template <typename T>
__simd_callee__ inline void Load128AsFp32(RegTensor<float>& low, RegTensor<float>& high, __ubuf__ T* src,
                                          RegTensor<T>& packedScratch, MaskReg& packedMask)
{
    if constexpr (std::is_same<T, float>::value) {
        // 连续的 128 个 FP32 元素按偶、奇维拆入两个 64-lane 寄存器，
        // 与 BF16 的 CastHalf2Float 结果保持同一维度语义。
        LoadAlign<float, LoadDist::DIST_DINTLV_B32>(low, high, src);
    } else {
        LoadIn<T, false>(packedScratch, src);
        CastHalf2Float<T>(low, high, packedScratch, packedMask);
    }
}

__simd_callee__ inline void Store128FromFp32(__ubuf__ InputT* dst, RegTensor<float>& low, RegTensor<float>& high,
                                             RegTensor<InputT>& packedScratch, MaskReg& floatMask, MaskReg& packedMask)
{
    CastFp32ToInputRint(packedScratch, low, high, floatMask);
    StoreAlign(dst, packedScratch, packedMask);
}

__simd_callee__ inline void Store64FromFp32(__ubuf__ InputT* dst, RegTensor<float>& value,
                                            RegTensor<InputT>& packedScratch, MaskReg& floatMask)
{
    Cast<InputT, float, kFp32ToInputRintZeroing>(packedScratch, value, floatMask);
    StoreAlign<InputT, StoreDist::DIST_PACK_B32>(dst, packedScratch, floatMask);
}

__simd_callee__ inline void Store32FromFp32(__ubuf__ InputT* dst, RegTensor<float>& value,
                                            RegTensor<InputT>& packedScratch, MaskReg& rowMask)
{
    Cast<InputT, float, kFp32ToInputRintZeroing>(packedScratch, value, rowMask);
    StoreAlign<InputT, StoreDist::DIST_PACK_B32>(dst, packedScratch, rowMask);
}

template <typename T>
__simd_callee__ inline void LoadScalarAsFp32(RegTensor<float>& dst, __ubuf__ T* src, RegTensor<T>& rawScratch,
                                             RegTensor<float>& unusedScratch, MaskReg& inputMask)
{
    if constexpr (std::is_same<T, float>::value) {
        LoadIn<float, true>(dst, src);
    } else {
        LoadIn<T, true>(rawScratch, src);
        CastHalf2Float<T>(dst, unusedScratch, rawScratch, inputMask);
    }
}

__simd_callee__ inline void ExpPair(RegTensor<float>& low, RegTensor<float>& high, float lower, float upper,
                                    MaskReg& mask)
{
    using Domain = ExpDomainTraits;
    Maxs(low, low, lower, mask);
    Maxs(high, high, lower, mask);
    Mins(low, low, upper, mask);
    Mins(high, high, upper, mask);
    Muls(low, low, Domain::expInputScale, mask);
    Muls(high, high, Domain::expInputScale, mask);
    Exp(low, low, mask);
    Exp(high, high, mask);
}

// V0 的循环和指令均属于一次 VF。有效行和尾行分开执行，
// 保证循环体中只有编译期模式分支。
template <typename GateT, typename BetaT, typename CompilePolicy, bool BETA_SEQUENCE_MAJOR>
__simd_vf__ inline void StageV0Vf(__ubuf__ InputT* q, __ubuf__ InputT* k, __ubuf__ GateT* rawGate,
                                  __ubuf__ BetaT* betaRaw, __ubuf__ float* dtBias, __ubuf__ float* aLog,
                                  __ubuf__ float* g, __ubuf__ float* gRef, __ubuf__ float* gLast,
                                  __ubuf__ float* betaEff, uint16_t validRows, uint16_t validDim, float lowerBound,
                                  bool hasDtBias, bool hasALog)
{
    using Domain = ExpDomainTraits;
    MaskReg fullMask = CreateMask<float, MaskPattern::ALL>();
    MaskReg gatePackedMask = CreateMask<GateT, MaskPattern::ALL>();
    MaskReg betaInputMask = CreateMask<BetaT, MaskPattern::ALL>();
    uint32_t activeDim = validDim / 2;
    MaskReg mask = UpdateMask<float>(activeDim);
    RegTensor<float> carryLow;
    RegTensor<float> carryHigh;
    RegTensor<float> biasLow;
    RegTensor<float> biasHigh;
    RegTensor<float> a;
    RegTensor<float> gateLow;
    RegTensor<float> gateHigh;
    RegTensor<GateT> gatePackedScratch;
    RegTensor<float> one;
    RegTensor<float> positiveLow;
    RegTensor<float> positiveHigh;
    RegTensor<float> softplusLow;
    RegTensor<float> softplusHigh;
    RegTensor<float> sumLow;
    RegTensor<float> sumHigh;
    RegTensor<float> residualLow;
    RegTensor<float> residualHigh;
    Duplicate(carryLow, 0.0F, fullMask);
    Duplicate(carryHigh, 0.0F, fullMask);

    // dt_bias 和 A_log 都是 head 常量，在行循环前只判断和读取一次。
    if constexpr (CompilePolicy::gateMode != GateMode::PrecomputedStep) {
        if (hasDtBias) {
            LoadAlign<float, LoadDist::DIST_DINTLV_B32>(biasLow, biasHigh, dtBias);
        } else {
            Duplicate(biasLow, 0.0F, mask);
            Duplicate(biasHigh, 0.0F, mask);
        }
        if (hasALog) {
            LoadIn<float, true>(a, aLog);
            Exp(a, a, mask); // 计算 a_h=exp(A_log[h])。
        } else {
            Duplicate(a, 1.0F, mask);
        }
        if constexpr (CompilePolicy::safeGate || CompilePolicy::gateMode == GateMode::SafeSigmoid) {
            Duplicate(one, 1.0F, mask);
        }
    }

    // Gate activation and chunk-local prefix scan over the effective head dimension.
    for (uint16_t row = 0; row < validRows; ++row) {
        Load128AsFp32(gateLow, gateHigh, rawGate + row * Shape::kHeadDim, gatePackedScratch, gatePackedMask);
        if constexpr (CompilePolicy::gateMode != GateMode::PrecomputedStep) {
            Add(gateLow, gateLow, biasLow, mask);
            Add(gateHigh, gateHigh, biasHigh, mask);
            if constexpr (CompilePolicy::safeGate || CompilePolicy::gateMode == GateMode::SafeSigmoid) {
                Mul(gateLow, gateLow, a, mask);
                Mul(gateHigh, gateHigh, a, mask);
                Muls(gateLow, gateLow, -1.0F, mask);
                Muls(gateHigh, gateHigh, -1.0F, mask);
                Exp(gateLow, gateLow, mask);
                Exp(gateHigh, gateHigh, mask);
                Adds(gateLow, gateLow, 1.0F, mask);
                Adds(gateHigh, gateHigh, 1.0F, mask);
                Div(gateLow, one, gateLow, mask);
                Div(gateHigh, one, gateHigh, mask);
                Muls(gateLow, gateLow, lowerBound, mask);
                Muls(gateHigh, gateHigh, lowerBound, mask);
            } else {
                Maxs(positiveLow, gateLow, 0.0F, mask);
                Maxs(positiveHigh, gateHigh, 0.0F, mask);
                Abs(softplusLow, gateLow, mask);
                Abs(softplusHigh, gateHigh, mask);
                Muls(softplusLow, softplusLow, -1.0F, mask);
                Muls(softplusHigh, softplusHigh, -1.0F, mask);
                Exp(softplusLow, softplusLow, mask);
                Exp(softplusHigh, softplusHigh, mask);
                // log1p(u) = Ln(1+u) + r/(1+u)，r = u - (fl(1+u)-1)：
                // 直接取 Ln(1+u) 会把 1+u 的舍入按 1/u 放大，小 u（门控
                // 接近 0）时相对误差可达 1e-4~1e-2，双标杆 L1 下会超限。
                Adds(sumLow, softplusLow, 1.0F, mask);
                Adds(sumHigh, softplusHigh, 1.0F, mask);
                Adds(residualLow, sumLow, -1.0F, mask);
                Adds(residualHigh, sumHigh, -1.0F, mask);
                Sub(residualLow, softplusLow, residualLow, mask);
                Sub(residualHigh, softplusHigh, residualHigh, mask);
                Adds(softplusLow, sumLow, 0.0F, mask);
                Adds(softplusHigh, sumHigh, 0.0F, mask);
                Ln(softplusLow, softplusLow, mask);
                Ln(softplusHigh, softplusHigh, mask);
                Div(residualLow, residualLow, sumLow, mask);
                Div(residualHigh, residualHigh, sumHigh, mask);
                Add(softplusLow, softplusLow, residualLow, mask);
                Add(softplusHigh, softplusHigh, residualHigh, mask);
                Add(gateLow, positiveLow, softplusLow, mask);
                Add(gateHigh, positiveHigh, softplusHigh, mask);
                Mul(gateLow, gateLow, a, mask);
                Mul(gateHigh, gateHigh, a, mask);
                Muls(gateLow, gateLow, -1.0F, mask);
                Muls(gateHigh, gateHigh, -1.0F, mask);
            }
        }
        // USE_EXP2=true 时 G 保存 log2 值；false 时保存自然对数值。
        Muls(gateLow, gateLow, Domain::stepScale, mask);
        Muls(gateHigh, gateHigh, Domain::stepScale, mask);
        Add(carryLow, carryLow, gateLow, mask);
        Add(carryHigh, carryHigh, gateHigh, mask);
        StoreAlign<float, StoreDist::DIST_INTLV_B32>(g + row * Shape::kHeadDim, carryLow, carryHigh, fullMask);
    }

    // G 先完整落到 UB，然后在循环外取四个局部参考行。
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    RegTensor<float> refLow;
    RegTensor<float> refHigh;
    {
        RegTensor<float> zero;
        Duplicate(zero, 0.0F, fullMask);
        StoreAlign(gRef, zero, fullMask);
        StoreAlign(gRef + 64, zero, fullMask);
        StoreAlign(gRef + Shape::kHeadDim, zero, fullMask);
        StoreAlign(gRef + Shape::kHeadDim + 64, zero, fullMask);
        StoreAlign(gRef + 2 * Shape::kHeadDim, zero, fullMask);
        StoreAlign(gRef + 2 * Shape::kHeadDim + 64, zero, fullMask);
        StoreAlign(gRef + 3 * Shape::kHeadDim, zero, fullMask);
        StoreAlign(gRef + 3 * Shape::kHeadDim + 64, zero, fullMask);
        StoreAlign(gLast, zero, fullMask);
        StoreAlign(gLast + 64, zero, fullMask);
    }
    if (validRows > 0) {
        const uint16_t end = validRows < 16 ? validRows : 16;
        const uint16_t refRow = end / 2;
        LoadAlign<float, LoadDist::DIST_DINTLV_B32>(refLow, refHigh, g + refRow * Shape::kHeadDim);
        StoreAlign(gRef, refLow, fullMask);
        StoreAlign(gRef + 64, refHigh, fullMask);
    }
    if (validRows > 16) {
        const uint16_t end = validRows < 32 ? validRows : 32;
        const uint16_t refRow = (16 + end) / 2;
        LoadAlign<float, LoadDist::DIST_DINTLV_B32>(refLow, refHigh, g + refRow * Shape::kHeadDim);
        StoreAlign(gRef + Shape::kHeadDim, refLow, fullMask);
        StoreAlign(gRef + Shape::kHeadDim + 64, refHigh, fullMask);
    }
    if (validRows > 32) {
        const uint16_t end = validRows < 48 ? validRows : 48;
        const uint16_t refRow = (32 + end) / 2;
        LoadAlign<float, LoadDist::DIST_DINTLV_B32>(refLow, refHigh, g + refRow * Shape::kHeadDim);
        StoreAlign(gRef + 2 * Shape::kHeadDim, refLow, fullMask);
        StoreAlign(gRef + 2 * Shape::kHeadDim + 64, refHigh, fullMask);
    }
    if (validRows > 48) {
        const uint16_t refRow = (48 + validRows) / 2;
        LoadAlign<float, LoadDist::DIST_DINTLV_B32>(refLow, refHigh, g + refRow * Shape::kHeadDim);
        StoreAlign(gRef + 3 * Shape::kHeadDim, refLow, fullMask);
        StoreAlign(gRef + 3 * Shape::kHeadDim + 64, refHigh, fullMask);
    }
    if (validRows > 0) {
        const uint16_t lastRow = validRows - 1;
        LoadAlign<float, LoadDist::DIST_DINTLV_B32>(refLow, refHigh, g + lastRow * Shape::kHeadDim);
        StoreAlign(gLast, refLow, fullMask);
        StoreAlign(gLast + 64, refHigh, fullMask);
    }

    RegTensor<float> beta;
    RegTensor<BetaT> betaRawScratch;
    RegTensor<float> betaUnused;
    constexpr uint16_t kBetaRowElements = BETA_SEQUENCE_MAJOR ? 32 / sizeof(BetaT) : 1;
    for (uint16_t row = 0; row < validRows; ++row) {
        LoadScalarAsFp32(beta, betaRaw + row * kBetaRowElements, betaRawScratch, betaUnused, betaInputMask);
        // Raw 模式只把 BF16/FP32 输入统一转成 FP32。
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(betaEff + row, beta, mask);
    }
}

template <uint16_t BAND, typename CompilePolicy>
__simd_callee__ inline void ComputeStageV1KMinusBand(__ubuf__ InputT* kInput, __ubuf__ float* g, __ubuf__ float* gRef,
                                                     __ubuf__ InputT* kMinus, uint16_t validRows, MaskReg& mask,
                                                     MaskReg& packedMask, RegTensor<InputT>& packedScratch,
                                                     RegTensor<float>& zero)
{
    using Domain = ExpDomainTraits;
    constexpr uint16_t prefixRows = Shape::kPrefixRows[BAND];
    constexpr uint16_t bandBegin = BAND * Shape::kSubChunkRows;
    constexpr uint32_t prefixBase = Shape::kSubChunkRows * Shape::kHeadDim * BAND * (BAND + 1) / 2;
    constexpr float lower = Domain::StoredBound(ExpDomain::kScoreLowerBase2);
    constexpr float upper = Domain::StoredBound(ExpDomain::kScoreUpperBase2);
    const uint16_t rowsInChunk = validRows < prefixRows ? validRows : prefixRows;
    const uint16_t computeRows = bandBegin < validRows ? rowsInChunk : 0;
    // gRef 的 band 参考行与 row 无关：每 chunk-head 由 2xN 次装载降为 2 次。
    RegTensor<float> refLow;
    RegTensor<float> refHigh;
    RegTensor<float> gateLow;
    RegTensor<float> gateHigh;
    RegTensor<float> expLow;
    RegTensor<float> expHigh;
    RegTensor<float> outLow;
    RegTensor<float> outHigh;
    RegTensor<float> kLow;
    RegTensor<float> kHigh;
    LoadAlign(refLow, gRef + BAND * Shape::kHeadDim);
    LoadAlign(refHigh, gRef + BAND * Shape::kHeadDim + 64);
    for (uint16_t row = 0; row < computeRows; ++row) {
        LoadAlign<float, LoadDist::DIST_DINTLV_B32>(gateLow, gateHigh, g + row * Shape::kHeadDim);
        Sub(expLow, refLow, gateLow, mask);
        Sub(expHigh, refHigh, gateHigh, mask);
        ExpPair(expLow, expHigh, lower, upper, mask);
        Load128AsFp32(kLow, kHigh, kInput + row * Shape::kHeadDim, packedScratch, packedMask);
        Mul(outLow, kLow, expLow, mask);
        Mul(outHigh, kHigh, expHigh, mask);
        Store128FromFp32(kMinus + prefixBase + row * Shape::kHeadDim, outLow, outHigh, packedScratch, mask, packedMask);
    }
    for (uint16_t row = computeRows; row < prefixRows; ++row) {
        Store128FromFp32(kMinus + prefixBase + row * Shape::kHeadDim, zero, zero, packedScratch, mask, packedMask);
    }
}

template <uint16_t BAND, typename CompilePolicy>
__simd_callee__ inline void ComputeStageV1PlusBand(__ubuf__ InputT* qInput, __ubuf__ InputT* kInput, __ubuf__ float* g,
                                                   __ubuf__ float* gRef, __ubuf__ InputT* qPlus, __ubuf__ InputT* kPlus,
                                                   uint16_t validRows, MaskReg& mask, MaskReg& packedMask,
                                                   RegTensor<InputT>& packedScratch, RegTensor<float>& zero)
{
    using Domain = ExpDomainTraits;
    constexpr uint16_t kBandBegin = BAND * Shape::kSubChunkRows;
    constexpr float lower = Domain::StoredBound(ExpDomain::kScoreLowerBase2);
    constexpr float upper = Domain::StoredBound(ExpDomain::kScoreUpperBase2);
    const uint16_t bandEnd =
        validRows < kBandBegin + Shape::kSubChunkRows ? validRows : kBandBegin + Shape::kSubChunkRows;
    const uint16_t computeRows = validRows > kBandBegin ? bandEnd - kBandBegin : 0;
    // gRef 的 band 参考行与 row 无关：每 chunk-head 由 2xN 次装载降为 2 次。
    RegTensor<float> refLow;
    RegTensor<float> refHigh;
    RegTensor<float> qLow;
    RegTensor<float> qHigh;
    RegTensor<float> kLow;
    RegTensor<float> kHigh;
    RegTensor<float> expLow;
    RegTensor<float> expHigh;
    LoadAlign(refLow, gRef + BAND * Shape::kHeadDim);
    LoadAlign(refHigh, gRef + BAND * Shape::kHeadDim + 64);
    for (uint16_t bandRow = 0; bandRow < computeRows; ++bandRow) {
        const uint16_t row = kBandBegin + bandRow;
        LoadAlign<float, LoadDist::DIST_DINTLV_B32>(expLow, expHigh, g + row * Shape::kHeadDim);
        Sub(expLow, expLow, refLow, mask);
        Sub(expHigh, expHigh, refHigh, mask);
        ExpPair(expLow, expHigh, lower, upper, mask);
        Load128AsFp32(qLow, qHigh, qInput + row * Shape::kHeadDim, packedScratch, packedMask);
        Load128AsFp32(kLow, kHigh, kInput + row * Shape::kHeadDim, packedScratch, packedMask);
        Mul(qLow, qLow, expLow, mask);
        Mul(qHigh, qHigh, expHigh, mask);
        Mul(kLow, kLow, expLow, mask);
        Mul(kHigh, kHigh, expHigh, mask);
        Store128FromFp32(qPlus + row * Shape::kHeadDim, qLow, qHigh, packedScratch, mask, packedMask);
        Store128FromFp32(kPlus + row * Shape::kHeadDim, kLow, kHigh, packedScratch, mask, packedMask);
    }
    for (uint16_t bandRow = computeRows; bandRow < Shape::kSubChunkRows; ++bandRow) {
        const uint16_t row = kBandBegin + bandRow;
        Store128FromFp32(qPlus + row * Shape::kHeadDim, zero, zero, packedScratch, mask, packedMask);
        Store128FromFp32(kPlus + row * Shape::kHeadDim, zero, zero, packedScratch, mask, packedMask);
    }
}

template <typename CompilePolicy>
__simd_vf__ inline void StageV1Vf(__ubuf__ InputT* qInput, __ubuf__ InputT* kInput, __ubuf__ float* g,
                                  __ubuf__ float* gRef, __ubuf__ InputT* qPlus, __ubuf__ InputT* kPlus,
                                  __ubuf__ InputT* kMinus, uint16_t validRows)
{
    MaskReg mask = CreateMask<float, MaskPattern::ALL>();
    MaskReg packedMask = CreateMask<InputT, MaskPattern::ALL>();
    RegTensor<InputT> packedScratch;
    RegTensor<float> zero;
    Duplicate(zero, 0.0F, mask);

    // 四个 Kminus 前缀区固定展开，每区再分有效行和尾行。
    ComputeStageV1KMinusBand<0, CompilePolicy>(kInput, g, gRef, kMinus, validRows, mask, packedMask, packedScratch,
                                               zero);
    ComputeStageV1KMinusBand<1, CompilePolicy>(kInput, g, gRef, kMinus, validRows, mask, packedMask, packedScratch,
                                               zero);
    ComputeStageV1KMinusBand<2, CompilePolicy>(kInput, g, gRef, kMinus, validRows, mask, packedMask, packedScratch,
                                               zero);
    ComputeStageV1KMinusBand<3, CompilePolicy>(kInput, g, gRef, kMinus, validRows, mask, packedMask, packedScratch,
                                               zero);

    // Kminus 完成后再按四段生成 Qplus/Kplus，避免 Khat 被提前覆盖，
    // 同时让 Gref 地址在每个 VF callee 中保持编译期常量。
    ComputeStageV1PlusBand<0, CompilePolicy>(qInput, kInput, g, gRef, qPlus, kPlus, validRows, mask, packedMask,
                                             packedScratch, zero);
    ComputeStageV1PlusBand<1, CompilePolicy>(qInput, kInput, g, gRef, qPlus, kPlus, validRows, mask, packedMask,
                                             packedScratch, zero);
    ComputeStageV1PlusBand<2, CompilePolicy>(qInput, kInput, g, gRef, qPlus, kPlus, validRows, mask, packedMask,
                                             packedScratch, zero);
    ComputeStageV1PlusBand<3, CompilePolicy>(qInput, kInput, g, gRef, qPlus, kPlus, validRows, mask, packedMask,
                                             packedScratch, zero);
}

template <uint16_t BAND>
__simd_callee__ inline void UnpackStageV3Band(__ubuf__ float* rawScore, __ubuf__ float* betaEff, __ubuf__ InputT* aqk,
                                              __ubuf__ float* lkk, __ubuf__ float* b, uint16_t validBandRows,
                                              float scale, MaskReg& full, MaskReg& lowerColumnMask,
                                              MaskReg& upperColumnMask, RegTensor<float>& zero,
                                              RegTensor<InputT>& packedScratch)
{
    constexpr uint16_t kBandBegin = BAND * Shape::kSubChunkRows;
    constexpr uint16_t kColumns = (BAND + 1) * Shape::kSubChunkRows;
    constexpr uint32_t kStackedBase = Shape::kSubChunkRows * Shape::kSubChunkRows * BAND * (BAND + 1);
    constexpr uint32_t kAkkBandOffset = Shape::kSubChunkRows * kColumns;

    RegTensor<float> aqkRow;
    RegTensor<float> akkRow;
    RegTensor<float> beta;
    MaskReg aqkMask;
    MaskReg akkMask;
    for (uint16_t bandRow = 0; bandRow < validBandRows; ++bandRow) {
        const uint16_t row = kBandBegin + bandRow;
        LoadAlign(aqkRow, rawScore + kStackedBase + bandRow * kColumns);
        LoadAlign(akkRow, rawScore + kStackedBase + kAkkBandOffset + bandRow * kColumns);
        uint32_t aqkCount = static_cast<uint32_t>(row) + 1;
        uint32_t akkCount = static_cast<uint32_t>(row);
        aqkMask = UpdateMask<float>(aqkCount);
        akkMask = UpdateMask<float>(akkCount);
        Select(aqkRow, aqkRow, zero, aqkMask);
        Select(akkRow, akkRow, zero, akkMask);
        Muls(aqkRow, aqkRow, scale, full);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(beta, betaEff + row);
        Mul(akkRow, akkRow, beta, full);
        Store64FromFp32(aqk + row * Shape::kChunkRows, aqkRow, packedScratch, full);
        if constexpr (BAND < 2) {
            StoreAlign(lkk + row * Shape::kChunkRows, akkRow, lowerColumnMask);
        } else {
            StoreAlign(b + (row - 32) * 32, akkRow, lowerColumnMask);
            StoreAlign(lkk + row * Shape::kChunkRows, akkRow, upperColumnMask);
        }
    }
    for (uint16_t bandRow = validBandRows; bandRow < Shape::kSubChunkRows; ++bandRow) {
        const uint16_t row = kBandBegin + bandRow;
        if constexpr (BAND < 2) {
            StoreAlign(lkk + row * Shape::kChunkRows, zero, lowerColumnMask);
        } else {
            StoreAlign(b + (row - 32) * 32, zero, lowerColumnMask);
            StoreAlign(lkk + row * Shape::kChunkRows, zero, upperColumnMask);
        }
    }
}

__simd_vf__ inline void StageV3Vf(__ubuf__ float* rawScore, __ubuf__ float* betaEff, __ubuf__ InputT* aqk,
                                  __ubuf__ float* lkk, __ubuf__ float* b, __ubuf__ float* x0, __ubuf__ float* x1,
                                  __ubuf__ float* negX1, __ubuf__ InputT* akk, uint16_t band0Rows, uint16_t band1Rows,
                                  uint16_t band2Rows, uint16_t band3Rows, float scale)
{
    MaskReg full = CreateMask<float, MaskPattern::ALL>();
    uint32_t lowerColumnCount = 32;
    MaskReg lowerColumnMask = UpdateMask<float>(lowerColumnCount);
    RegTensor<int32_t> column;
    MaskReg upperColumnMask;
    Arange<int32_t, IndexOrder::INCREASE_ORDER>(column, 0);
    CompareScalar<int32_t, AscendC::CMPMODE::GE>(upperColumnMask, column, 32, full);

    RegTensor<float> xZero;
    RegTensor<float> one;
    RegTensor<InputT> packedScratch;
    Duplicate(xZero, 0.0F, full);
    Duplicate(one, 1.0F, full);

    // 四段 compact score 以编译期 BAND 展开，VF 内不做动态数组索引。
    UnpackStageV3Band<0>(rawScore, betaEff, aqk, lkk, b, band0Rows, scale, full, lowerColumnMask, upperColumnMask,
                         xZero, packedScratch);
    UnpackStageV3Band<1>(rawScore, betaEff, aqk, lkk, b, band1Rows, scale, full, lowerColumnMask, upperColumnMask,
                         xZero, packedScratch);
    UnpackStageV3Band<2>(rawScore, betaEff, aqk, lkk, b, band2Rows, scale, full, lowerColumnMask, upperColumnMask,
                         xZero, packedScratch);
    UnpackStageV3Band<3>(rawScore, betaEff, aqk, lkk, b, band3Rows, scale, full, lowerColumnMask, upperColumnMask,
                         xZero, packedScratch);
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();

    uint32_t rowCount = 32;
    MaskReg rowMask = UpdateMask<float>(rowCount);

    // LoadAlign 每次读取 64 个 FP32 lane。第一次写同时生成 row0 的单位行
    // 并清零 row1，剩余物理空间继续清零，避免递推读取未初始化高 lane。
    MaskReg firstColumn;
    RegTensor<float> firstTwoRows;
    CompareScalar<int32_t, AscendC::CMPMODE::EQ>(firstColumn, column, 0, full);
    Select(firstTwoRows, one, xZero, firstColumn);
    StoreAlign(x0, firstTwoRows, full);
    StoreAlign(x1, firstTwoRows, full);
    for (uint16_t offset = 64; offset < 32 * 32; offset += 64) {
        StoreAlign(x0 + offset, xZero, full);
        StoreAlign(x1 + offset, xZero, full);
    }
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();

    // X0=(I+L00)^-1，X1=(I+L11)^-1。两条递推链按相同 source
    // 交错下发，各自累加顺序不变；每行共同使用一次写后读屏障。
    RegTensor<float> result0;
    RegTensor<float> result1;
    MaskReg diagonal;
    RegTensor<float> factor0;
    RegTensor<float> factor1;
    RegTensor<float> sourceRow0;
    RegTensor<float> sourceRow1;
    RegTensor<float> product0;
    RegTensor<float> product1;
    for (uint16_t row = 1; row < 32; ++row) {
        CompareScalar<int32_t, AscendC::CMPMODE::EQ>(diagonal, column, static_cast<int32_t>(row), rowMask);
        Select(result0, one, xZero, diagonal);
        Select(result1, one, xZero, diagonal);
        for (uint16_t source = 0; source < row; ++source) {
            LoadAlign<float, LoadDist::DIST_BRC_B32>(factor0, lkk + row * 64 + source);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(factor1, lkk + (row + 32) * 64 + 32 + source);
            LoadAlign(sourceRow0, x0 + source * 32);
            LoadAlign(sourceRow1, x1 + source * 32);
            Mul(product0, sourceRow0, factor0, rowMask);
            Mul(product1, sourceRow1, factor1, rowMask);
            Sub(result0, result0, product0, rowMask);
            Sub(result1, result1, product1, rowMask);
        }
        StoreAlign(x0 + row * 32, result0, rowMask);
        StoreAlign(x1 + row * 32, result1, rowMask);
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    }
    RegTensor<float> x1Row;
    for (uint16_t row = 0; row < 32; ++row) {
        LoadAlign(x1Row, x1 + row * 32);
        Muls(x1Row, x1Row, -1.0F, rowMask);
        StoreAlign(negX1 + row * 32, x1Row, rowMask);
    }
    // q00/q11 写入最终 64x64 行主序 Akk；q01/q10 先置零，C5 只补 q10。
    RegTensor<float> diagonalRow;
    for (uint16_t row = 0; row < 32; ++row) {
        LoadAlign(diagonalRow, x0 + row * 32);
        Store32FromFp32(akk + row * 64, diagonalRow, packedScratch, rowMask);
        Store32FromFp32(akk + row * 64 + 32, xZero, packedScratch, rowMask);
    }
    for (uint16_t row = 0; row < 32; ++row) {
        Store32FromFp32(akk + (row + 32) * 64, xZero, packedScratch, rowMask);
        LoadAlign(diagonalRow, x1 + row * 32);
        Store32FromFp32(akk + (row + 32) * 64 + 32, diagonalRow, packedScratch, rowMask);
    }
}

template <typename CompilePolicy>
__simd_vf__ inline void StageV6Vf(__ubuf__ InputT* qInput, __ubuf__ InputT* kInput, __ubuf__ InputT* v,
                                  __ubuf__ float* g, __ubuf__ float* gLast, __ubuf__ float* betaEff,
                                  __ubuf__ InputT* qg, __ubuf__ InputT* kg, __ubuf__ InputT* qgScaled,
                                  __ubuf__ InputT* kBetaG, __ubuf__ InputT* vBeta, __ubuf__ InputT* vBetaResidual,
                                  uint16_t validRows, float scale)
{
    using Domain = ExpDomainTraits;
    constexpr float lower = Domain::StoredBound(ExpDomain::kGateScaleLowerBase2);
    constexpr float upper = Domain::StoredBound(ExpDomain::kGateScaleUpperBase2);
    MaskReg mask = CreateMask<float, MaskPattern::ALL>();
    MaskReg packedMask = CreateMask<InputT, MaskPattern::ALL>();
    RegTensor<InputT> packedScratch;
    RegTensor<float> zero;
    Duplicate(zero, 0.0F, mask);

    RegTensor<float> gLastLow;
    RegTensor<float> gLastHigh;
    LoadAlign(gLastLow, gLast);
    LoadAlign(gLastHigh, gLast + 64);

    RegTensor<float> qLow;
    RegTensor<float> qHigh;
    RegTensor<float> kLow;
    RegTensor<float> kHigh;
    RegTensor<float> gateLow;
    RegTensor<float> gateHigh;
    RegTensor<float> lastLow;
    RegTensor<float> lastHigh;
    RegTensor<float> kPosLow;
    RegTensor<float> kPosHigh;
    RegTensor<float> beta;

    // Keep all Vec intermediates in FP32: qg and qgScaled both derive from FP32
    // q * exp(g), and RhsK follows (k * beta) * exp(g) with a single final cast.
    for (uint16_t row = 0; row < validRows; ++row) {
        LoadAlign<float, LoadDist::DIST_DINTLV_B32>(gateLow, gateHigh, g + row * 128);
        Load128AsFp32(qLow, qHigh, qInput + row * 128, packedScratch, packedMask);
        Load128AsFp32(kLow, kHigh, kInput + row * 128, packedScratch, packedMask);

        // kg 消费 (gLast - g)：必须在 ExpPair 覆写 gate 之前成形。
        Sub(lastLow, gLastLow, gateLow, mask);
        Sub(lastHigh, gLastHigh, gateHigh, mask);
        ExpPair(gateLow, gateHigh, lower, upper, mask);
        Mul(qLow, qLow, gateLow, mask);
        Mul(qHigh, qHigh, gateHigh, mask);
        Store128FromFp32(qg + row * 128, qLow, qHigh, packedScratch, mask, packedMask);
        Muls(qLow, qLow, scale, mask);
        Muls(qHigh, qHigh, scale, mask);
        Store128FromFp32(qgScaled + row * 128, qLow, qHigh, packedScratch, mask, packedMask);

        LoadAlign<float, LoadDist::DIST_BRC_B32>(beta, betaEff + row);
        Mul(kPosLow, kLow, beta, mask);
        Mul(kPosHigh, kHigh, beta, mask);
        Mul(kPosLow, kPosLow, gateLow, mask);
        Mul(kPosHigh, kPosHigh, gateHigh, mask);
        Store128FromFp32(kBetaG + row * 128, kPosLow, kPosHigh, packedScratch, mask, packedMask);

        ExpPair(lastLow, lastHigh, lower, upper, mask);
        Mul(kLow, kLow, lastLow, mask);
        Mul(kHigh, kHigh, lastHigh, mask);
        Store128FromFp32(kg + row * 128, kLow, kHigh, packedScratch, mask, packedMask);
    }

    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();

    // Produce the value RHS (BF16 hi + residual lo); vBetaResidual aliases g.
    RegTensor<float> vLow;
    RegTensor<float> vHigh;
    RegTensor<InputT> highPacked;
    RegTensor<float> roundedLow;
    RegTensor<float> roundedHigh;
    MaskReg finiteLow;
    MaskReg finiteHigh;
    for (uint16_t row = 0; row < validRows; ++row) {
        LoadAlign<float, LoadDist::DIST_BRC_B32>(beta, betaEff + row);
        Load128AsFp32(vLow, vHigh, v + row * 128, packedScratch, packedMask);
        Mul(vLow, vLow, beta, mask);
        Mul(vHigh, vHigh, beta, mask);
        CastFp32ToInputRint(highPacked, vLow, vHigh, mask);
        StoreAlign(vBeta + row * 128, highPacked, packedMask);
        CastHalf2Float<InputT>(roundedLow, roundedHigh, highPacked, packedMask);
        Sub(vLow, vLow, roundedLow, mask);
        Sub(vHigh, vHigh, roundedHigh, mask);
        // Preserve the original high component's Inf/NaN propagation. A
        // non-finite high component has no meaningful finite residual.
        Abs(roundedLow, roundedLow, mask);
        Abs(roundedHigh, roundedHigh, mask);
        CompareScalar<float, AscendC::CMPMODE::LE>(finiteLow, roundedLow, KdaMath::kMaxFiniteFp32, mask);
        CompareScalar<float, AscendC::CMPMODE::LE>(finiteHigh, roundedHigh, KdaMath::kMaxFiniteFp32, mask);
        Select(vLow, vLow, zero, finiteLow);
        Select(vHigh, vHigh, zero, finiteHigh);
        Store128FromFp32(vBetaResidual + row * 128, vLow, vHigh, packedScratch, mask, packedMask);
    }

    // C7 reads all three RHS planes at 32/64 rows, including zero tail rows.
    const uint16_t rhsRows = validRows > 32 ? 64 : 32;
    for (uint16_t row = validRows; row < rhsRows; ++row) {
        Store128FromFp32(kBetaG + row * 128, zero, zero, packedScratch, mask, packedMask);
        Store128FromFp32(vBeta + row * 128, zero, zero, packedScratch, mask, packedMask);
        Store128FromFp32(vBetaResidual + row * 128, zero, zero, packedScratch, mask, packedMask);
    }
}

} // namespace Detail

// AIC→AIV 的三条跨核旗通道（AIV 本地编号；AIC 侧 AIV1 的编号 = 本地 +16）。
// 约定：同一旗号的 wait 只在一条 pipe 上，信用按 FIFO 消费——若两条 pipe
// 的阻塞 wait 共享一个计数器，可能互相抢走对方的信用，造成跨核停等。
// 三条通道各只服务一个消费者 stage：
constexpr uint16_t kAicToAivSlotReusableFlagId[2] = {4, 5};
// C7→V0：槽位可复用（V0 在首个 workspace 写之前 wait，MTE3 味）。
// C2→V3：raw Aqk/Akk 已写回、V1 payload 不再被读（V3 在波次循环里 wait，
// PIPE_V 味）。
constexpr uint16_t kAicToAivScoreReadyFlagId[2] = {2, 3};
// C4→V6：payload 可原址换义（V6 在首个 workspace 写之前 wait，MTE3 味）。
constexpr uint16_t kAicToAivPayloadRepurposeFlagId[2] = {6, 7};

template <typename GateT, typename BetaT, typename CompilePolicy>
class ChunkKdaFwdPrepareVec {
public:
    __aicore__ inline void Init(const PrepareKernelArgs& args, AscendC::TPipe& pipe)
    {
        pipe.InitBuffer(ubBuf_, args.tiling.ubSize);
        args_ = args;
        workgroup_ = WorkgroupId();
        aiv_ = AscendC::GetSubBlockIdx();
        qGm_.SetGlobalBuffer(reinterpret_cast<__gm__ InputT*>(args.q));
        kGm_.SetGlobalBuffer(reinterpret_cast<__gm__ InputT*>(args.k));
        vGm_.SetGlobalBuffer(reinterpret_cast<__gm__ InputT*>(args.v));
        gateGm_.SetGlobalBuffer(reinterpret_cast<__gm__ GateT*>(args.rawGate));
        betaGm_.SetGlobalBuffer(reinterpret_cast<__gm__ BetaT*>(args.beta));
        // rawGate/V 在每个 chunk/value head 只读取一次，绕过 L2 避免
        // 流式输入挤占后续阶段会再次读取的 workspace 与 gk 数据。
        vGm_.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        gateGm_.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        // HK=HV 时 Q/K 与 value head 一一对应，同样只读取一次；GVA 下
        // 同一个 QK head 会被多个 value head 复用，继续保留默认 L2 策略。
        if (args.tiling.qkHeadNum == args.tiling.valueHeadNum) {
            qGm_.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            kGm_.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        }
        if (args.dtBias != nullptr) {
            dtBiasGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(args.dtBias));
        }
        if (args.aLog != nullptr) {
            aLogGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(args.aLog));
        }
        {
            qgGm_.SetGlobalBuffer(reinterpret_cast<__gm__ InputT*>(args.qg));
        }
        qgScaledGm_.SetGlobalBuffer(reinterpret_cast<__gm__ InputT*>(args.qgScaled));
        kgGm_.SetGlobalBuffer(reinterpret_cast<__gm__ InputT*>(args.kg));
        gkGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(args.gk));
        aqkGm_.SetGlobalBuffer(reinterpret_cast<__gm__ InputT*>(args.aqk));
        {
            akkGm_.SetGlobalBuffer(reinterpret_cast<__gm__ InputT*>(args.akk));
        }
    }

    __aicore__ inline void Process()
    {
        WorkgroupTaskRange taskRange = MakeWorkgroupTaskRange(args_, workgroup_);
        ChunkRange chunk{};
        uint32_t headBegin = 0;
        uint32_t headEnd = 0;
        while (NextWorkgroupChunkHeadRange(args_, taskRange, chunk, headBegin, headEnd)) {
            ProcessChunkHeadRange(chunk, headBegin, headEnd);
        }
        // 消费最后一次 C7 free，保证每次 set 都有对应 wait
        // （与 V0 同在 MTE3 上，保持该旗号的 FIFO）。
        for (uint32_t localSlot = 0; localSlot < Shape::kComputeSlotCount; ++localSlot) {
            if (usedLocalSlot_[localSlot]) {
                AscendC::CrossCoreWaitFlag<0x4, PIPE_MTE3>(kAicToAivSlotReusableFlagId[localSlot]);
            }
        }
    }

private:
    template <typename T>
    __aicore__ inline AscendC::LocalTensor<T> GetUbBufferByByte(uint32_t offset)
    {
        return ubBuf_.template Get<uint8_t>()[offset].template ReinterpretCast<T>();
    }
    __aicore__ inline void ProcessChunkHeadRange(const ChunkRange& chunk, uint32_t headBegin, uint32_t headEnd)
    {
        // 每个 AIV 都在自己的本地 flag 空间使用同一组固定编号：
        // localSlot0/1 的 ready=0/1，free=4/5（文件常量）。AIV1 不能写 16/17/20/21。
        constexpr uint16_t kAivToAicPayloadReadyFlagId[2] = {0, 1};
        for (uint32_t groupBegin = headBegin; groupBegin < headEnd;) {
            uint32_t activeHeads = headEnd - groupBegin;
            if (activeHeads > Shape::kHeadsPerGroup) {
                activeHeads = Shape::kHeadsPerGroup;
            }
            for (uint32_t localSlot = 0; localSlot < Shape::kComputeSlotCount; ++localSlot) {
                const uint32_t localHead = aiv_ * Shape::kComputeSlotCount + localSlot;
                if (localHead >= activeHeads) {
                    continue;
                }
                const uint32_t valueHead = groupBegin + localHead;
                usedLocalSlot_[localSlot] = true;
                StageLoadInputsAndGatePrefix(chunk, valueHead, localHead, localSlot);
                StageBuildScorePayload(chunk, localHead, localSlot);
                // V1 的 72 KiB score payload 已经写入 workspace。
                AscendC::CrossCoreSetFlag<0x4, PIPE_MTE3>(kAivToAicPayloadReadyFlagId[localSlot]);
            }
            for (uint32_t localSlot = 0; localSlot < Shape::kComputeSlotCount; ++localSlot) {
                const uint32_t localHead = aiv_ * Shape::kComputeSlotCount + localSlot;
                if (localHead >= activeHeads) {
                    continue;
                }
                const uint32_t valueHead = groupBegin + localHead;
                // 等 Cube 写回 raw Aqk/Akk（此后 AIC 不再读 score payload）。
                AscendC::CrossCoreWaitFlag<0x4, PIPE_V>(kAicToAivScoreReadyFlagId[localSlot]);
                StageMaskScoresAndInvertBlocks(chunk, valueHead, localHead, localSlot);
                AscendC::CrossCoreSetFlag<0x4, PIPE_MTE3>(kAivToAicPayloadReadyFlagId[localSlot]);
            }
            for (uint32_t localSlot = 0; localSlot < Shape::kComputeSlotCount; ++localSlot) {
                const uint32_t localHead = aiv_ * Shape::kComputeSlotCount + localSlot;
                if (localHead >= activeHeads) {
                    continue;
                }
                const uint32_t valueHead = groupBegin + localHead;
                StageComputeGateScaledOutputsAndRhs(chunk, valueHead, localHead, localSlot);
                AscendC::CrossCoreSetFlag<0x4, PIPE_MTE3>(kAivToAicPayloadReadyFlagId[localSlot]);
            }
            groupBegin += activeHeads;
        }
    }

    // Stage (Vec): Load q/k/g/beta, compute log2 gate prefix G_{t,:} = sum_{tau<=t} (1/ln2)*g_act(tau,:) -> gk.
    __aicore__ inline void StageLoadInputsAndGatePrefix(const ChunkRange& chunk, uint32_t valueHead, uint32_t localHead,
                                                        uint32_t localSlot)
    {
        const uint8_t mutex = static_cast<uint8_t>(localSlot); // slot0=0，slot1=1
        const uint32_t computeSlot = Arch35Ub::kComputeSlotBase[localSlot];
        const uint32_t state = Arch35Ub::kStateBase[localSlot];
        auto q = GetUbBufferByByte<InputT>(computeSlot + Arch35Ub::kQ);
        auto k = GetUbBufferByByte<InputT>(computeSlot + Arch35Ub::kK);
        auto gate = GetUbBufferByByte<GateT>(computeSlot + Arch35Ub::kGateInput);
        auto g = GetUbBufferByByte<float>(computeSlot + Arch35Ub::kG);
        auto beta = GetUbBufferByByte<BetaT>(state + Arch35Ub::kBetaRaw);
        auto betaEff = GetUbBufferByByte<float>(state + Arch35Ub::kBetaEff);
        auto gRef = GetUbBufferByByte<float>(state + Arch35Ub::kGRef[0]);
        auto gLast = GetUbBufferByByte<float>(state + Arch35Ub::kGLast);
        auto dtBias = GetUbBufferByByte<float>(computeSlot + Arch35Ub::kV0Work);
        auto aLog = dtBias[Shape::kHeadDim];

        const uint32_t qkHead = QkHeadForValueHead(args_.tiling, valueHead);
        const int64_t qkOffset = QkInputOffset(args_.tiling, chunk, qkHead);
        const int64_t gateOffset = RawGateInputOffset(args_.tiling, chunk, valueHead);
        const int64_t betaOffset = BetaInputOffset(args_.tiling, chunk, valueHead);
        const uint32_t qkStride = args_.tiling.inputSequenceMajor ?
                                      static_cast<uint32_t>(static_cast<uint64_t>(args_.tiling.qkHeadNum - 1) *
                                                            args_.tiling.validKDim * sizeof(InputT)) :
                                      0;
        const uint32_t gateStride = args_.tiling.inputSequenceMajor ?
                                        static_cast<uint32_t>(static_cast<uint64_t>(args_.tiling.valueHeadNum - 1) *
                                                              args_.tiling.validKDim * sizeof(GateT)) :
                                        0;

        AscendC::Mutex::Lock<PIPE_V>(mutex);
        AscendC::VF_CALL<Detail::ZeroStageV0InputsVf<GateT>>(reinterpret_cast<__ubuf__ InputT*>(q.GetPhyAddr()),
                                                             reinterpret_cast<__ubuf__ InputT*>(k.GetPhyAddr()),
                                                             reinterpret_cast<__ubuf__ GateT*>(gate.GetPhyAddr()),
                                                             reinterpret_cast<__ubuf__ float*>(dtBias.GetPhyAddr()));
        AscendC::Mutex::Unlock<PIPE_V>(mutex);

        AscendC::Mutex::Lock<PIPE_MTE2>(mutex);

        AscendC::DataCopyPad(
            q, qGm_[qkOffset],
            {static_cast<uint16_t>(chunk.validRows), static_cast<uint32_t>(args_.tiling.validKDim * sizeof(InputT)),
             qkStride, static_cast<uint32_t>((128 - args_.tiling.validKDim) * sizeof(InputT) / 32), 0},
            {false, 0, 0, InputT(0)});
        AscendC::DataCopyPad(
            k, kGm_[qkOffset],
            {static_cast<uint16_t>(chunk.validRows), static_cast<uint32_t>(args_.tiling.validKDim * sizeof(InputT)),
             qkStride, static_cast<uint32_t>((128 - args_.tiling.validKDim) * sizeof(InputT) / 32), 0},
            {false, 0, 0, InputT(0)});
        AscendC::DataCopyPad(
            gate, gateGm_[gateOffset],
            {static_cast<uint16_t>(chunk.validRows), static_cast<uint32_t>(args_.tiling.validKDim * sizeof(GateT)),
             gateStride, static_cast<uint32_t>((128 - args_.tiling.validKDim) * sizeof(GateT) / 32), 0},
            {false, 0, 0, GateT(0)});
        {
            AscendC::DataCopyPad(beta, betaGm_[betaOffset],
                                 {1, static_cast<uint32_t>(chunk.validRows * sizeof(BetaT)), 0, 0, 0},
                                 {false, 0, 0, 0});
        }
        if constexpr (CompilePolicy::gateMode != GateMode::PrecomputedStep) {
            if (args_.tiling.hasDtBias) {
                AscendC::DataCopyPad(dtBias, dtBiasGm_[static_cast<int64_t>(valueHead) * args_.tiling.validKDim],
                                     {1, static_cast<uint32_t>(args_.tiling.validKDim * sizeof(float)), 0, 0, 0},
                                     {false, 0, 0, 0.0F});
            }
            if (args_.aLog != nullptr) {
                AscendC::DataCopyExtParams scalarCopy{1, static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
                AscendC::DataCopyPadExtParams<float> scalarPad{false, 0, 0, 0};
                AscendC::DataCopyPad(aLog, aLogGm_[valueHead], scalarCopy, scalarPad);
            }
        }
        AscendC::Mutex::Unlock<PIPE_MTE2>(mutex);

        AscendC::Mutex::Lock<PIPE_V>(mutex);
        {
            AscendC::VF_CALL<Detail::StageV0Vf<GateT, BetaT, CompilePolicy, false>>(
                reinterpret_cast<__ubuf__ InputT*>(q.GetPhyAddr()), reinterpret_cast<__ubuf__ InputT*>(k.GetPhyAddr()),
                reinterpret_cast<__ubuf__ GateT*>(gate.GetPhyAddr()),
                reinterpret_cast<__ubuf__ BetaT*>(beta.GetPhyAddr()),
                reinterpret_cast<__ubuf__ float*>(dtBias.GetPhyAddr()),
                reinterpret_cast<__ubuf__ float*>(aLog.GetPhyAddr()), reinterpret_cast<__ubuf__ float*>(g.GetPhyAddr()),
                reinterpret_cast<__ubuf__ float*>(gRef.GetPhyAddr()),
                reinterpret_cast<__ubuf__ float*>(gLast.GetPhyAddr()),
                reinterpret_cast<__ubuf__ float*>(betaEff.GetPhyAddr()), static_cast<uint16_t>(chunk.validRows),
                static_cast<uint16_t>(args_.tiling.validKDim), args_.tiling.lowerBound, args_.tiling.hasDtBias,
                args_.aLog != nullptr);
        }
        AscendC::Mutex::Unlock<PIPE_V>(mutex);

        const int64_t slot = WorkspaceSlotBase(workgroup_, localHead, Workspace::kArch35WorkgroupStride);
        AscendC::GlobalTensor<InputT> qContext;
        AscendC::GlobalTensor<InputT> kContext;
        qContext.SetGlobalBuffer(reinterpret_cast<__gm__ InputT*>(args_.workspace + slot + Workspace::kQInput));
        kContext.SetGlobalBuffer(reinterpret_cast<__gm__ InputT*>(args_.workspace + slot + Workspace::kKInput));
        // 等上一组 C7 释放槽位（首轮为 AIC 预发布）。wait 只需保护
        // 下面的 MTE3 workspace 写，故放在这里而不是 stage 入口：
        // 装载+VF 得以与上一组 C7 重叠。
        AscendC::CrossCoreWaitFlag<0x4, PIPE_MTE3>(kAicToAivSlotReusableFlagId[localSlot]);
        AscendC::Mutex::Lock<PIPE_MTE3>(mutex);
        AscendC::DataCopy(qContext, q, chunk.validRows * Shape::kHeadDim);
        AscendC::DataCopy(kContext, k, chunk.validRows * Shape::kHeadDim);
        AscendC::DataCopy(gkGm_[HeadTensorOffset(args_.tiling, chunk, valueHead, Shape::kHeadDim)], g,
                          chunk.validRows * Shape::kHeadDim);

        AscendC::Mutex::Unlock<PIPE_MTE3>(mutex);
    }

    // Stage (Vec): Build banded score operands Q^+ = q*2^{G-G_ref}, K^+ = k*2^{G-G_ref}, K^- = k*2^{G_ref-G}.
    __aicore__ inline void StageBuildScorePayload(const ChunkRange& chunk, uint32_t localHead, uint32_t localSlot)
    {
        const uint8_t mutex = static_cast<uint8_t>(localSlot); // slot0=0，slot1=1
        const uint32_t computeSlot = Arch35Ub::kComputeSlotBase[localSlot];
        const uint32_t state = Arch35Ub::kStateBase[localSlot];
        auto qPlus = GetUbBufferByByte<InputT>(computeSlot + Arch35Ub::kQ);
        auto kPlus = GetUbBufferByByte<InputT>(computeSlot + Arch35Ub::kK);
        auto g = GetUbBufferByByte<float>(computeSlot + Arch35Ub::kG);
        auto gRef = GetUbBufferByByte<float>(state + Arch35Ub::kGRef[0]);
        auto kMinus = GetUbBufferByByte<InputT>(computeSlot + Arch35Ub::kKMinus);

        AscendC::Mutex::Lock<PIPE_V>(mutex);
        // asc_vf_call 返回时 VF 已完成；Mutex 继续表达静态 UB 的 V 到 MTE3 生命周期。
        asc_vf_call<Detail::StageV1Vf<CompilePolicy>>(
            reinterpret_cast<__ubuf__ InputT*>(qPlus.GetPhyAddr()),
            reinterpret_cast<__ubuf__ InputT*>(kPlus.GetPhyAddr()), reinterpret_cast<__ubuf__ float*>(g.GetPhyAddr()),
            reinterpret_cast<__ubuf__ float*>(gRef.GetPhyAddr()),
            reinterpret_cast<__ubuf__ InputT*>(qPlus.GetPhyAddr()),
            reinterpret_cast<__ubuf__ InputT*>(kPlus.GetPhyAddr()),
            reinterpret_cast<__ubuf__ InputT*>(kMinus.GetPhyAddr()), static_cast<uint16_t>(chunk.validRows));
        AscendC::Mutex::Unlock<PIPE_V>(mutex);

        AscendC::GlobalTensor<InputT> payload;
        payload.SetGlobalBuffer(reinterpret_cast<__gm__ InputT*>(
            args_.workspace + WorkspaceSlotBase(workgroup_, localHead, Workspace::kArch35WorkgroupStride) +
            Workspace::kPayload));
        AscendC::Mutex::Lock<PIPE_MTE3>(mutex);
        constexpr uint32_t kQkPlusElems = Shape::kStackedGramCount * Shape::kChunkRows * Shape::kHeadDim;
        AscendC::DataCopy(payload, qPlus, kQkPlusElems);
        AscendC::DataCopy(payload[kQkPlusElems], kMinus, Shape::kKMinusTotalBytes / sizeof(InputT));
        AscendC::Mutex::Unlock<PIPE_MTE3>(mutex);
    }

    // Stage (Vec): Mask raw scores -> Aqk, Lkk; solve 32x32 diagonal inverses X0=(I+L00)^{-1}, X1=(I+L11)^{-1} & -X1.
    __aicore__ inline void StageMaskScoresAndInvertBlocks(const ChunkRange& chunk, uint32_t valueHead,
                                                          uint32_t localHead, uint32_t localSlot)
    {
        const uint8_t mutex = static_cast<uint8_t>(localSlot); // slot0=0，slot1=1
        const uint32_t computeSlot = Arch35Ub::kComputeSlotBase[localSlot];
        const uint32_t state = Arch35Ub::kStateBase[localSlot];
        auto rawScore = GetUbBufferByByte<float>(computeSlot + Arch35Ub::kRawScore);
        auto aqk = GetUbBufferByByte<InputT>(computeSlot + Arch35Ub::kAqk);
        auto lkk = GetUbBufferByByte<float>(computeSlot + Arch35Ub::kLkk);
        auto b = GetUbBufferByByte<float>(computeSlot + Arch35Ub::kB);
        auto x0 = GetUbBufferByByte<float>(computeSlot + Arch35Ub::kX0);
        auto x1 = GetUbBufferByByte<float>(computeSlot + Arch35Ub::kX1);
        auto negX1 = GetUbBufferByByte<float>(computeSlot + Arch35Ub::kNegX1);
        auto akk = GetUbBufferByByte<InputT>(computeSlot + Arch35Ub::kAkkPack);
        auto betaEff = GetUbBufferByByte<float>(state + Arch35Ub::kBetaEff);

        uint16_t remainingRows = static_cast<uint16_t>(chunk.validRows);
        const uint16_t band0Rows = remainingRows > Shape::kSubChunkRows ? Shape::kSubChunkRows : remainingRows;
        remainingRows -= band0Rows;
        const uint16_t band1Rows = remainingRows > Shape::kSubChunkRows ? Shape::kSubChunkRows : remainingRows;
        remainingRows -= band1Rows;
        const uint16_t band2Rows = remainingRows > Shape::kSubChunkRows ? Shape::kSubChunkRows : remainingRows;
        remainingRows -= band2Rows;
        const uint16_t band3Rows = remainingRows;

        AscendC::Mutex::Lock<PIPE_V>(mutex);
        // asc_vf_call 返回时 VF 已完成；Mutex 继续表达静态 UB 的 V 到 MTE3 生命周期。
        asc_vf_call<Detail::StageV3Vf>(
            reinterpret_cast<__ubuf__ float*>(rawScore.GetPhyAddr()),
            reinterpret_cast<__ubuf__ float*>(betaEff.GetPhyAddr()),
            reinterpret_cast<__ubuf__ InputT*>(aqk.GetPhyAddr()), reinterpret_cast<__ubuf__ float*>(lkk.GetPhyAddr()),
            reinterpret_cast<__ubuf__ float*>(b.GetPhyAddr()), reinterpret_cast<__ubuf__ float*>(x0.GetPhyAddr()),
            reinterpret_cast<__ubuf__ float*>(x1.GetPhyAddr()), reinterpret_cast<__ubuf__ float*>(negX1.GetPhyAddr()),
            reinterpret_cast<__ubuf__ InputT*>(akk.GetPhyAddr()), band0Rows, band1Rows, band2Rows, band3Rows,
            args_.tiling.scale);
        AscendC::Mutex::Unlock<PIPE_V>(mutex);

        AscendC::GlobalTensor<float> payload;
        payload.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(
            args_.workspace + WorkspaceSlotBase(workgroup_, localHead, Workspace::kArch35WorkgroupStride) +
            Workspace::kPayload));
        AscendC::Mutex::Lock<PIPE_MTE3>(mutex);
        AscendC::DataCopy(aqkGm_[AOutputOffset(args_.tiling, chunk, valueHead)], aqk,
                          chunk.validRows * Shape::kChunkRows);
        AscendC::DataCopy(payload[Workspace::kB / sizeof(float)], b, Shape::kQuadrantElems);
        AscendC::DataCopy(payload[Workspace::kX0 / sizeof(float)], x0, Shape::kQuadrantElems);
        AscendC::DataCopy(payload[Workspace::kNegX1 / sizeof(float)], negX1, Shape::kQuadrantElems);
        // C4 固定读取完整 64x64 矩阵，因此补零后的中转矩阵始终写入
        // 工作空间；公开 Akk 只有 T 行，尾 chunk 只能写有效行。
        AscendC::GlobalTensor<InputT> akkRelay;
        akkRelay.SetGlobalBuffer(reinterpret_cast<__gm__ InputT*>(
            args_.workspace + WorkspaceSlotBase(workgroup_, localHead, Workspace::kArch35WorkgroupStride) +
            Workspace::kPayload + Workspace::kAkk));
        AscendC::DataCopy(akkRelay, akk, Shape::kChunkRows * Shape::kChunkRows);
        {
            AscendC::DataCopy(akkGm_[AOutputOffset(args_.tiling, chunk, valueHead)], akk,
                              chunk.validRows * Shape::kChunkRows);
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(mutex);
    }

    // Stage (Vec): Compute gate-scaled qg, qgScaled, kg, WY key RHS, and BF16 high/low value residual split.
    __aicore__ inline void StageComputeGateScaledOutputsAndRhs(const ChunkRange& chunk, uint32_t valueHead,
                                                               uint32_t localHead, uint32_t localSlot)
    {
        const uint8_t mutex = static_cast<uint8_t>(localSlot); // slot0=0，slot1=1
        const uint32_t computeSlot = Arch35Ub::kComputeSlotBase[localSlot];
        const uint32_t state = Arch35Ub::kStateBase[localSlot];
        auto qg = GetUbBufferByByte<InputT>(computeSlot + Arch35Ub::kQg);
        auto kg = GetUbBufferByByte<InputT>(computeSlot + Arch35Ub::kKg);
        auto vBeta = GetUbBufferByByte<InputT>(computeSlot + Arch35Ub::kVBeta);
        auto g = GetUbBufferByByte<float>(computeSlot + Arch35Ub::kGForPost);
        auto kBetaG = GetUbBufferByByte<InputT>(computeSlot + Arch35Ub::kKBetaG);
        auto qgScaled = GetUbBufferByByte<InputT>(computeSlot + Arch35Ub::kQgScaled);
        auto betaEff = GetUbBufferByByte<float>(state + Arch35Ub::kBetaEff);
        auto gLast = GetUbBufferByByte<float>(state + Arch35Ub::kGLast);
        const int64_t slot = WorkspaceSlotBase(workgroup_, localHead, Workspace::kArch35WorkgroupStride);
        AscendC::GlobalTensor<InputT> qContext;
        AscendC::GlobalTensor<InputT> kContext;
        qContext.SetGlobalBuffer(reinterpret_cast<__gm__ InputT*>(args_.workspace + slot + Workspace::kQInput));
        kContext.SetGlobalBuffer(reinterpret_cast<__gm__ InputT*>(args_.workspace + slot + Workspace::kKInput));

        AscendC::Mutex::Lock<PIPE_V>(mutex);
        AscendC::VF_CALL<Detail::ZeroMatrixVf<InputT>>(reinterpret_cast<__ubuf__ InputT*>(vBeta.GetPhyAddr()),
                                                       Shape::kChunkRows * Shape::kHeadDim);
        AscendC::Mutex::Unlock<PIPE_V>(mutex);

        AscendC::Mutex::Lock<PIPE_MTE2>(mutex);
        AscendC::DataCopy(qg, qContext, chunk.validRows * Shape::kHeadDim);
        AscendC::DataCopy(kg, kContext, chunk.validRows * Shape::kHeadDim);
        AscendC::DataCopy(g, gkGm_[HeadTensorOffset(args_.tiling, chunk, valueHead, Shape::kHeadDim)],
                          chunk.validRows * Shape::kHeadDim);
        const int64_t vOffset = ValueInputOffset(args_.tiling, chunk, valueHead);
        const uint32_t vStride = args_.tiling.inputSequenceMajor ?
                                     static_cast<uint32_t>(static_cast<uint64_t>(args_.tiling.valueHeadNum - 1) *
                                                           args_.tiling.validVDim * sizeof(InputT)) :
                                     0;
        AscendC::DataCopyPad(
            vBeta, vGm_[vOffset],
            {static_cast<uint16_t>(chunk.validRows), static_cast<uint32_t>(args_.tiling.validVDim * sizeof(InputT)),
             vStride, static_cast<uint32_t>((128 - args_.tiling.validVDim) * sizeof(InputT) / 32), 0},
            {false, 0, 0, InputT(0)});
        AscendC::Mutex::Unlock<PIPE_MTE2>(mutex);

        AscendC::Mutex::Lock<PIPE_V>(mutex);
        AscendC::VF_CALL<Detail::StageV6Vf<CompilePolicy>>(
            reinterpret_cast<__ubuf__ InputT*>(qg.GetPhyAddr()), reinterpret_cast<__ubuf__ InputT*>(kg.GetPhyAddr()),
            reinterpret_cast<__ubuf__ InputT*>(vBeta.GetPhyAddr()), reinterpret_cast<__ubuf__ float*>(g.GetPhyAddr()),
            reinterpret_cast<__ubuf__ float*>(gLast.GetPhyAddr()),
            reinterpret_cast<__ubuf__ float*>(betaEff.GetPhyAddr()),
            reinterpret_cast<__ubuf__ InputT*>(qg.GetPhyAddr()), reinterpret_cast<__ubuf__ InputT*>(kg.GetPhyAddr()),
            reinterpret_cast<__ubuf__ InputT*>(qgScaled.GetPhyAddr()),
            reinterpret_cast<__ubuf__ InputT*>(kBetaG.GetPhyAddr()),
            reinterpret_cast<__ubuf__ InputT*>(vBeta.GetPhyAddr()),
            // V6's first loop retires all gate rows before the residual loop.
            reinterpret_cast<__ubuf__ InputT*>(g.GetPhyAddr()), static_cast<uint16_t>(chunk.validRows),
            args_.tiling.scale);
        AscendC::Mutex::Unlock<PIPE_V>(mutex);

        AscendC::GlobalTensor<InputT> kBetaRelay;
        AscendC::GlobalTensor<InputT> vBetaRelay;
        kBetaRelay.SetGlobalBuffer(
            reinterpret_cast<__gm__ InputT*>(args_.workspace + slot + Workspace::kPayload + Workspace::kKBetaG));
        vBetaRelay.SetGlobalBuffer(
            reinterpret_cast<__gm__ InputT*>(args_.workspace + slot + Workspace::kPayload + Workspace::kVBeta));
        const uint32_t rhsRows = chunk.validRows > 32 ? 64 : 32;
        // 等 C4 读完 payload（B/X0/negX1/Akk）再原址换义。wait 只需
        // 保护下面的 MTE3 写，故放在这里而不是 stage 入口：
        // 装载+VF 得以与上一组 C4/C5 重叠。
        AscendC::CrossCoreWaitFlag<0x4, PIPE_MTE3>(kAicToAivPayloadRepurposeFlagId[localSlot]);
        AscendC::Mutex::Lock<PIPE_MTE3>(mutex);
        const int64_t out = HeadTensorOffset(args_.tiling, chunk, valueHead, Shape::kHeadDim);
        {
            AscendC::DataCopy(qgGm_[out], qg, chunk.validRows * Shape::kHeadDim);
        }
        AscendC::DataCopy(qgScaledGm_[out], qgScaled, chunk.validRows * Shape::kHeadDim);
        AscendC::DataCopy(kgGm_[out], kg, chunk.validRows * Shape::kHeadDim);
        AscendC::DataCopy(kBetaRelay, kBetaG, rhsRows * Shape::kHeadDim);
        AscendC::DataCopy(vBetaRelay, vBeta, rhsRows * Shape::kValueDim);
        // The saved Q input was consumed by this stage; the same GM slot now
        // carries the value residual until C7 returns its original free credit.
        AscendC::DataCopy(qContext, g.template ReinterpretCast<InputT>(), rhsRows * Shape::kValueDim);
        AscendC::Mutex::Unlock<PIPE_MTE3>(mutex);
    }

    PrepareKernelArgs args_{};
    uint32_t workgroup_ = 0;
    uint32_t aiv_ = 0;
    bool usedLocalSlot_[2] = {false, false};
    AscendC::TBuf<AscendC::TPosition::VECCALC> ubBuf_{};
    AscendC::GlobalTensor<InputT> qGm_{};
    AscendC::GlobalTensor<InputT> kGm_{};
    AscendC::GlobalTensor<InputT> vGm_{};
    AscendC::GlobalTensor<GateT> gateGm_{};
    AscendC::GlobalTensor<BetaT> betaGm_{};
    AscendC::GlobalTensor<float> dtBiasGm_{};
    AscendC::GlobalTensor<float> aLogGm_{};
    AscendC::GlobalTensor<InputT> qgGm_{};
    AscendC::GlobalTensor<InputT> qgScaledGm_{};
    AscendC::GlobalTensor<InputT> kgGm_{};
    AscendC::GlobalTensor<float> gkGm_{};
    AscendC::GlobalTensor<InputT> aqkGm_{};
    AscendC::GlobalTensor<InputT> akkGm_{};
};

} // namespace KdaPrepare::Arch35

#endif // ARCH35_CHUNK_KDA_FWD_PREPARE_VEC_H
