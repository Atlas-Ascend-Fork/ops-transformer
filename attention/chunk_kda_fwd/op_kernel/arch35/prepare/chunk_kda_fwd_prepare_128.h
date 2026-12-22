/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Computes the full chunk triangular system in FP32 using fused MicroAPI VFs with a fixed 128-channel row width.
#pragma once
#include <type_traits>
#include "kernel_operator.h"
#include "../../chunk_kda_fwd_struct.h"

namespace KdaPrepare::Arch35 {

// Two independent AIV lanes per physical mixed-core group. No cross-lane scratch aliasing.
// Per-lane FP32 scratch (192 KiB allocation): 0x00000 rhsK (64 KiB), 0x10000 rhsV (64 KiB); invFp32 stays in UB.
constexpr uint32_t kPrepare128RhsVScratchOffset = 0x10000;
constexpr uint32_t kPrepare128LaneScratch = 0x30000;
constexpr uint32_t kPrepare128GroupScratch = 2 * kPrepare128LaneScratch;

namespace Detail128 {

using namespace AscendC::MicroAPI;

constexpr uint32_t kPadDim = 128U;
constexpr uint32_t kVecElems = 64U;

constexpr CastTrait kToFloat = {
    RegLayout::ZERO,
    SatMode::SAT,
    MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_NONE,
};

constexpr CastTrait kToLow = {
    RegLayout::ZERO,
    SatMode::SAT,
    MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};

__simd_callee__ inline void ZeroBytes(__ubuf__ uint32_t* dst, uint32_t byteSize)
{
    MaskReg mask = CreateMask<uint32_t, MaskPattern::ALL>();
    RegTensor<uint32_t> zero;
    Duplicate(zero, 0U, mask);
    const uint32_t words = byteSize / sizeof(uint32_t);
    for (uint32_t offset = 0; offset < words; offset += kVecElems) {
        StoreAlign(dst + offset, zero, mask);
    }
}

__simd_vf__ inline void ZeroStage1aInputsVf(__ubuf__ uint32_t* rawGate, uint32_t rawGateBytes,
                                            __ubuf__ uint32_t* betaRaw, uint32_t betaRawBytes,
                                            __ubuf__ uint32_t* dtBias, __ubuf__ uint32_t* aLog)
{
    ZeroBytes(rawGate, rawGateBytes);
    ZeroBytes(betaRaw, betaRawBytes);
    ZeroBytes(dtBias, kPadDim * sizeof(float));
    ZeroBytes(aLog, kVecElems * sizeof(float));
}

__simd_vf__ inline void ZeroTwoBuffersVf(__ubuf__ uint32_t* first, __ubuf__ uint32_t* second, uint32_t byteSize)
{
    ZeroBytes(first, byteSize);
    ZeroBytes(second, byteSize);
}

__simd_vf__ inline void ZeroBufferVf(__ubuf__ uint32_t* dst, uint32_t byteSize)
{
    ZeroBytes(dst, byteSize);
}

template <typename ElemT>
__simd_callee__ inline void Load64AsFp32(RegTensor<float>& dst, __ubuf__ ElemT* src, RegTensor<ElemT>& rawScratch,
                                         MaskReg mask)
{
    if constexpr (std::is_same<ElemT, float>::value) {
        LoadAlign(dst, src);
    } else {
        LoadAlign<ElemT, LoadDist::DIST_UNPACK_B16>(rawScratch, src);
        Cast<float, ElemT, kToFloat>(dst, rawScratch, mask);
    }
}

template <typename ElemT>
__simd_callee__ inline void Load128LinearAsFp32(RegTensor<float>& low, RegTensor<float>& high, __ubuf__ ElemT* src,
                                                RegTensor<ElemT>& rawScratch, MaskReg fullMask)
{
    Load64AsFp32<ElemT>(low, src, rawScratch, fullMask);
    Load64AsFp32<ElemT>(high, src + kVecElems, rawScratch, fullMask);
}

template <typename ElemT>
__simd_callee__ inline void LoadScalarBroadcastAsFp32(RegTensor<float>& dst, __ubuf__ ElemT* src,
                                                      RegTensor<ElemT>& rawScratch, MaskReg fullMask)
{
    if constexpr (std::is_same<ElemT, float>::value) {
        LoadAlign<float, LoadDist::DIST_BRC_B32>(dst, src);
    } else {
        LoadAlign<ElemT, LoadDist::DIST_BRC_B16>(rawScratch, src);
        Cast<float, ElemT, kToFloat>(dst, rawScratch, fullMask);
    }
}

template <typename T>
__simd_callee__ inline void Store64FromFp32(__ubuf__ T* dst, RegTensor<float>& src, RegTensor<T>& packedScratch,
                                            MaskReg fullMask)
{
    Cast<T, float, kToLow>(packedScratch, src, fullMask);
    StoreAlign<T, StoreDist::DIST_PACK_B32>(dst, packedScratch, fullMask);
}

template <typename T>
__simd_callee__ inline void Store128LinearFromFp32(__ubuf__ T* dst, RegTensor<float>& low, RegTensor<float>& high,
                                                   RegTensor<T>& packedScratch, MaskReg fullMask)
{
    Store64FromFp32<T>(dst, low, packedScratch, fullMask);
    Store64FromFp32<T>(dst + kVecElems, high, packedScratch, fullMask);
}

__simd_callee__ inline void Exp2ClampedReg(RegTensor<float>& value, float lower, float upper, MaskReg mask)
{
    Maxs(value, value, lower, mask);
    Mins(value, value, upper, mask);
    Muls(value, value, KdaMath::kLn2, mask);
    Exp(value, value, mask);
}

__simd_callee__ inline void Exp2ClampedPair(RegTensor<float>& low, RegTensor<float>& high, float lower, float upper,
                                            MaskReg mask)
{
    Exp2ClampedReg(low, lower, upper, mask);
    Exp2ClampedReg(high, lower, upper, mask);
}

template <bool SafeGate>
__simd_callee__ inline void ApplyGateActivation(RegTensor<float>& gate, RegTensor<float>& bias, RegTensor<float>& alpha,
                                                RegTensor<float>& lowerBoundVec, RegTensor<float>& positive,
                                                RegTensor<float>& softplus, RegTensor<float>& sum,
                                                RegTensor<float>& residual, MaskReg activeMask)
{
    Add(gate, gate, bias, activeMask);
    if constexpr (SafeGate) {
        Mul(gate, gate, alpha, activeMask);
        Muls(gate, gate, -1.0F, activeMask);
        Exp(gate, gate, activeMask);
        Adds(gate, gate, 1.0F, activeMask);
        Div(gate, lowerBoundVec, gate, activeMask);
    } else {
        // Compensated softplus retains small log1p steps.
        Maxs(positive, gate, 0.0F, activeMask);
        Abs(softplus, gate, activeMask);
        Muls(softplus, softplus, -1.0F, activeMask);
        Exp(softplus, softplus, activeMask);
        Adds(sum, softplus, 1.0F, activeMask);
        Adds(residual, sum, -1.0F, activeMask);
        Sub(residual, softplus, residual, activeMask);
        Div(residual, residual, sum, activeMask);
        Ln(softplus, sum, activeMask);
        Add(softplus, softplus, residual, activeMask);
        Add(gate, positive, softplus, activeMask);
        Mul(gate, gate, alpha, activeMask);
        Muls(gate, gate, -1.0F, activeMask);
    }
}

template <typename GateT, typename BetaT, bool UseGateInKernel, bool SafeGate, bool HasHigh>
__simd_vf__ inline void GatePrefix128Vf(__ubuf__ GateT* rawGate, __ubuf__ BetaT* betaRaw, __ubuf__ float* dtBias,
                                        __ubuf__ float* aLog, __ubuf__ float* gk, __ubuf__ float* betaFp32,
                                        uint16_t rows, uint16_t validDim, float lowerBound, bool hasDtBias,
                                        bool hasALog)
{
    MaskReg fullMask = CreateMask<float, MaskPattern::ALL>();
    MaskReg scalarMask = CreateMask<float, MaskPattern::VL1>();
    uint32_t lowActive = validDim < kVecElems ? validDim : kVecElems;
    MaskReg maskLow = UpdateMask<float>(lowActive);
    uint32_t highActive = 1U;
    if constexpr (HasHigh) {
        highActive = static_cast<uint32_t>(validDim - kVecElems);
    }
    MaskReg maskHigh = UpdateMask<float>(highActive);

    RegTensor<float> zero;
    RegTensor<float> carryLow;
    RegTensor<float> carryHigh;
    RegTensor<float> biasLow;
    RegTensor<float> biasHigh;
    RegTensor<float> alpha;
    RegTensor<float> lowerBoundVec;
    RegTensor<float> gateLow;
    RegTensor<float> gateHigh;
    RegTensor<GateT> gateRawScratch;
    RegTensor<float> positive;
    RegTensor<float> softplus;
    RegTensor<float> sum;
    RegTensor<float> residual;
    RegTensor<float> betaVal;
    RegTensor<BetaT> betaRawScratch;
    Duplicate(zero, 0.0F, fullMask);
    Duplicate(carryLow, 0.0F, fullMask);
    Duplicate(carryHigh, 0.0F, fullMask);

    if constexpr (UseGateInKernel) {
        if (hasDtBias) {
            LoadAlign(biasLow, dtBias);
            if constexpr (HasHigh) {
                LoadAlign(biasHigh, dtBias + kVecElems);
            }
        } else {
            Duplicate(biasLow, 0.0F, fullMask);
            Duplicate(biasHigh, 0.0F, fullMask);
        }
        if (hasALog) {
            LoadAlign<float, LoadDist::DIST_BRC_B32>(alpha, aLog);
            Exp(alpha, alpha, fullMask);
        } else {
            Duplicate(alpha, 1.0F, fullMask);
        }
        Duplicate(lowerBoundVec, lowerBound, fullMask);
    }

    for (uint16_t row = 0; row < rows; ++row) {
        const uint32_t rowOffset = static_cast<uint32_t>(row) * kPadDim;
        Load64AsFp32<GateT>(gateLow, rawGate + rowOffset, gateRawScratch, fullMask);
        if constexpr (UseGateInKernel) {
            ApplyGateActivation<SafeGate>(gateLow, biasLow, alpha, lowerBoundVec, positive, softplus, sum, residual,
                                          maskLow);
        }
        Select(gateLow, gateLow, zero, maskLow);
        Muls(gateLow, gateLow, KdaMath::kRcpLn2, fullMask);
        Add(carryLow, carryLow, gateLow, fullMask);
        StoreAlign(gk + rowOffset, carryLow, fullMask);

        if constexpr (HasHigh) {
            Load64AsFp32<GateT>(gateHigh, rawGate + rowOffset + kVecElems, gateRawScratch, fullMask);
            if constexpr (UseGateInKernel) {
                ApplyGateActivation<SafeGate>(gateHigh, biasHigh, alpha, lowerBoundVec, positive, softplus, sum,
                                              residual, maskHigh);
            }
            Select(gateHigh, gateHigh, zero, maskHigh);
            Muls(gateHigh, gateHigh, KdaMath::kRcpLn2, fullMask);
            Add(carryHigh, carryHigh, gateHigh, fullMask);
        }
        StoreAlign(gk + rowOffset + kVecElems, carryHigh, fullMask);
    }

    for (uint16_t row = 0; row < rows; ++row) {
        LoadScalarBroadcastAsFp32<BetaT>(betaVal, betaRaw + row, betaRawScratch, fullMask);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(betaFp32 + row, betaVal, scalarMask);
    }
}

template <typename T>
__simd_vf__ inline void ComputeQg128Vf(__ubuf__ T* q, __ubuf__ float* gk, __ubuf__ T* qgOut, __ubuf__ T* qgScaledOut,
                                       uint16_t rows, float scale)
{
    MaskReg fullMask = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> factorLow;
    RegTensor<float> factorHigh;
    RegTensor<float> qLow;
    RegTensor<float> qHigh;
    RegTensor<T> packedScratch;
    for (uint16_t row = 0; row < rows; ++row) {
        const uint32_t rowOffset = static_cast<uint32_t>(row) * kPadDim;

        LoadAlign(factorLow, gk + rowOffset);
        LoadAlign(factorHigh, gk + rowOffset + kVecElems);
        Exp2ClampedPair(factorLow, factorHigh, KdaMath::kGateScaleLowerBase2, KdaMath::kGateScaleUpperBase2, fullMask);

        Load128LinearAsFp32<T>(qLow, qHigh, q + rowOffset, packedScratch, fullMask);
        Mul(qLow, qLow, factorLow, fullMask);
        Mul(qHigh, qHigh, factorHigh, fullMask);
        Store128LinearFromFp32<T>(qgOut + rowOffset, qLow, qHigh, packedScratch, fullMask);

        Muls(qLow, qLow, scale, fullMask);
        Muls(qHigh, qHigh, scale, fullMask);
        Store128LinearFromFp32<T>(qgScaledOut + rowOffset, qLow, qHigh, packedScratch, fullMask);
    }
}

template <typename T>
__simd_vf__ inline void ComputeRhsK128Vf(__ubuf__ T* k, __ubuf__ float* gk, __ubuf__ float* betaFp32,
                                         __ubuf__ float* rhsKFp32Out, uint16_t rows)
{
    MaskReg fullMask = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> factorLow;
    RegTensor<float> factorHigh;
    RegTensor<float> kLow;
    RegTensor<float> kHigh;
    RegTensor<float> betaReg;
    RegTensor<T> rawScratch;
    for (uint16_t row = 0; row < rows; ++row) {
        const uint32_t rowOffset = static_cast<uint32_t>(row) * kPadDim;

        LoadAlign(factorLow, gk + rowOffset);
        LoadAlign(factorHigh, gk + rowOffset + kVecElems);
        Exp2ClampedPair(factorLow, factorHigh, KdaMath::kGateScaleLowerBase2, KdaMath::kGateScaleUpperBase2, fullMask);

        LoadAlign<float, LoadDist::DIST_BRC_B32>(betaReg, betaFp32 + row);
        Load128LinearAsFp32<T>(kLow, kHigh, k + rowOffset, rawScratch, fullMask);
        Mul(kLow, kLow, betaReg, fullMask);
        Mul(kHigh, kHigh, betaReg, fullMask);
        Mul(kLow, kLow, factorLow, fullMask);
        Mul(kHigh, kHigh, factorHigh, fullMask);
        StoreAlign(rhsKFp32Out + rowOffset, kLow, fullMask);
        StoreAlign(rhsKFp32Out + rowOffset + kVecElems, kHigh, fullMask);
    }
}

template <typename T>
__simd_vf__ inline void ComputeKg128Vf(__ubuf__ T* k, __ubuf__ float* gk, __ubuf__ T* kgOut, uint16_t rows)
{
    MaskReg fullMask = CreateMask<float, MaskPattern::ALL>();
    const uint32_t lastOffset = static_cast<uint32_t>(rows - 1U) * kPadDim;
    RegTensor<float> carryLow;
    RegTensor<float> carryHigh;
    LoadAlign(carryLow, gk + lastOffset);
    LoadAlign(carryHigh, gk + lastOffset + kVecElems);

    RegTensor<float> gLow;
    RegTensor<float> gHigh;
    RegTensor<float> kLow;
    RegTensor<float> kHigh;
    RegTensor<T> packedScratch;
    for (uint16_t row = 0; row < rows; ++row) {
        const uint32_t rowOffset = static_cast<uint32_t>(row) * kPadDim;

        LoadAlign(gLow, gk + rowOffset);
        LoadAlign(gHigh, gk + rowOffset + kVecElems);
        Sub(gLow, carryLow, gLow, fullMask);
        Sub(gHigh, carryHigh, gHigh, fullMask);
        Exp2ClampedPair(gLow, gHigh, KdaMath::kGateScaleLowerBase2, KdaMath::kGateScaleUpperBase2, fullMask);

        Load128LinearAsFp32<T>(kLow, kHigh, k + rowOffset, packedScratch, fullMask);
        Mul(kLow, kLow, gLow, fullMask);
        Mul(kHigh, kHigh, gHigh, fullMask);
        Store128LinearFromFp32<T>(kgOut + rowOffset, kLow, kHigh, packedScratch, fullMask);
    }
}

template <typename T>
__simd_vf__ inline void ComputeRhsV128Vf(__ubuf__ T* v, __ubuf__ float* betaFp32, __ubuf__ float* rhsVFp32Out,
                                         uint16_t rows)
{
    MaskReg fullMask = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> vLow;
    RegTensor<float> vHigh;
    RegTensor<float> betaReg;
    RegTensor<T> rawScratch;
    for (uint16_t row = 0; row < rows; ++row) {
        const uint32_t rowOffset = static_cast<uint32_t>(row) * kPadDim;

        LoadAlign<float, LoadDist::DIST_BRC_B32>(betaReg, betaFp32 + row);
        Load128LinearAsFp32<T>(vLow, vHigh, v + rowOffset, rawScratch, fullMask);
        Mul(vLow, vLow, betaReg, fullMask);
        Mul(vHigh, vHigh, betaReg, fullMask);
        StoreAlign(rhsVFp32Out + rowOffset, vLow, fullMask);
        StoreAlign(rhsVFp32Out + rowOffset + kVecElems, vHigh, fullMask);
    }
}

template <typename T, uint32_t ChunkSize>
__simd_callee__ inline void ComputeScoreRow128(
    __ubuf__ T* q, __ubuf__ T* k, __ubuf__ float* gk, __ubuf__ float* betaFp32, __ubuf__ float* aqkRowFp32,
    __ubuf__ T* aqkOut, __ubuf__ float* lowerFp32, uint16_t row, uint16_t refRow, float scale, MaskReg fullMask,
    MaskReg scalarMask, RegTensor<float>& zero, RegTensor<float>& qLow, RegTensor<float>& qHigh, RegTensor<float>& kLow,
    RegTensor<float>& kHigh, RegTensor<float>& giLow, RegTensor<float>& giHigh, RegTensor<float>& refLow,
    RegTensor<float>& refHigh, RegTensor<float>& betaReg, RegTensor<float>& kjLow, RegTensor<float>& kjHigh,
    RegTensor<float>& gjLow, RegTensor<float>& gjHigh, RegTensor<float>& fLow, RegTensor<float>& fHigh,
    RegTensor<float>& pLow, RegTensor<float>& pHigh, RegTensor<float>& sumReg, RegTensor<T>& packedScratch)
{
    const uint32_t rowOffset = static_cast<uint32_t>(row) * kPadDim;
    StoreAlign(aqkRowFp32, zero, fullMask);
    StoreAlign(aqkRowFp32 + kVecElems, zero, fullMask);
    StoreAlign(lowerFp32 + rowOffset, zero, fullMask);
    StoreAlign(lowerFp32 + rowOffset + kVecElems, zero, fullMask);

    Load128LinearAsFp32<T>(qLow, qHigh, q + rowOffset, packedScratch, fullMask);
    Load128LinearAsFp32<T>(kLow, kHigh, k + rowOffset, packedScratch, fullMask);
    LoadAlign(giLow, gk + rowOffset);
    LoadAlign(giHigh, gk + rowOffset + kVecElems);
    LoadAlign<float, LoadDist::DIST_BRC_B32>(betaReg, betaFp32 + row);

    if constexpr (!std::is_same<T, half>::value) {
        const uint32_t refOffset = static_cast<uint32_t>(refRow) * kPadDim;
        LoadAlign(refLow, gk + refOffset);
        LoadAlign(refHigh, gk + refOffset + kVecElems);
        Sub(fLow, giLow, refLow, fullMask);
        Sub(fHigh, giHigh, refHigh, fullMask);
        Exp2ClampedPair(fLow, fHigh, KdaMath::kScoreExpLowerBase2, KdaMath::kScoreExpUpperBase2, fullMask);
        Mul(qLow, qLow, fLow, fullMask);
        Mul(qHigh, qHigh, fHigh, fullMask);
        Mul(kLow, kLow, fLow, fullMask);
        Mul(kHigh, kHigh, fHigh, fullMask);
    }

    // Compute col <= row branchlessly; TriangularInverse128Vf zeroes lowerFp32[row, row] before reading it.
    for (uint16_t col = 0; col <= row; ++col) {
        const uint32_t colOffset = static_cast<uint32_t>(col) * kPadDim;

        Load128LinearAsFp32<T>(kjLow, kjHigh, k + colOffset, packedScratch, fullMask);
        LoadAlign(gjLow, gk + colOffset);
        LoadAlign(gjHigh, gk + colOffset + kVecElems);

        if constexpr (std::is_same<T, half>::value) {
            // FP16 cannot hold the two large mutually cancelling band factors.
            // Form their exponent difference in FP32 before multiplication.
            Sub(fLow, giLow, gjLow, fullMask);
            Sub(fHigh, giHigh, gjHigh, fullMask);
            Muls(fLow, fLow, KdaMath::kLn2, fullMask);
            Muls(fHigh, fHigh, KdaMath::kLn2, fullMask);
            Exp(fLow, fLow, fullMask);
            Exp(fHigh, fHigh, fullMask);
            Mul(kjLow, kjLow, fLow, fullMask);
            Mul(kjHigh, kjHigh, fHigh, fullMask);

            Mul(pLow, qLow, kjLow, fullMask);
            Mul(pHigh, qHigh, kjHigh, fullMask);
            Add(pLow, pLow, pHigh, fullMask);
            Reduce<ReduceType::SUM, float, float, MaskMergeMode::ZEROING>(sumReg, pLow, fullMask);
            Muls(sumReg, sumReg, scale, scalarMask);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(aqkRowFp32 + col, sumReg, scalarMask);

            Mul(pLow, kLow, kjLow, fullMask);
            Mul(pHigh, kHigh, kjHigh, fullMask);
            Add(pLow, pLow, pHigh, fullMask);
            Reduce<ReduceType::SUM, float, float, MaskMergeMode::ZEROING>(sumReg, pLow, fullMask);
            Mul(sumReg, sumReg, betaReg, scalarMask);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(lowerFp32 + rowOffset + col, sumReg, scalarMask);
        } else {
            Sub(fLow, refLow, gjLow, fullMask);
            Sub(fHigh, refHigh, gjHigh, fullMask);
            Exp2ClampedPair(fLow, fHigh, KdaMath::kScoreExpLowerBase2, KdaMath::kScoreExpUpperBase2, fullMask);
            Mul(kjLow, kjLow, fLow, fullMask);
            Mul(kjHigh, kjHigh, fHigh, fullMask);

            Mul(pLow, qLow, kjLow, fullMask);
            Mul(pHigh, qHigh, kjHigh, fullMask);
            Add(pLow, pLow, pHigh, fullMask);
            Reduce<ReduceType::SUM, float, float, MaskMergeMode::ZEROING>(sumReg, pLow, fullMask);
            Muls(sumReg, sumReg, scale, scalarMask);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(aqkRowFp32 + col, sumReg, scalarMask);

            Mul(pLow, kLow, kjLow, fullMask);
            Mul(pHigh, kHigh, kjHigh, fullMask);
            Add(pLow, pLow, pHigh, fullMask);
            Reduce<ReduceType::SUM, float, float, MaskMergeMode::ZEROING>(sumReg, pLow, fullMask);
            Mul(sumReg, sumReg, betaReg, scalarMask);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(lowerFp32 + rowOffset + col, sumReg, scalarMask);
        }
    }

    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    LoadAlign(kjLow, aqkRowFp32);
    Store64FromFp32<T>(aqkOut + static_cast<uint32_t>(row) * ChunkSize, kjLow, packedScratch, fullMask);
    if constexpr (ChunkSize == kPadDim) {
        LoadAlign(kjHigh, aqkRowFp32 + kVecElems);
        Store64FromFp32<T>(aqkOut + static_cast<uint32_t>(row) * ChunkSize + kVecElems, kjHigh, packedScratch,
                           fullMask);
    }
}

template <typename T, uint32_t ChunkSize>
__simd_vf__ inline void ComputeScores128Vf(__ubuf__ T* q, __ubuf__ T* k, __ubuf__ float* gk, __ubuf__ float* betaFp32,
                                           __ubuf__ float* aqkRowFp32, __ubuf__ T* aqkOut, __ubuf__ float* lowerFp32,
                                           uint16_t rows, float scale)
{
    MaskReg fullMask = CreateMask<float, MaskPattern::ALL>();
    MaskReg scalarMask = CreateMask<float, MaskPattern::VL1>();
    RegTensor<float> zero;
    RegTensor<float> qLow;
    RegTensor<float> qHigh;
    RegTensor<float> kLow;
    RegTensor<float> kHigh;
    RegTensor<float> giLow;
    RegTensor<float> giHigh;
    RegTensor<float> refLow;
    RegTensor<float> refHigh;
    RegTensor<float> betaReg;
    RegTensor<float> kjLow;
    RegTensor<float> kjHigh;
    RegTensor<float> gjLow;
    RegTensor<float> gjHigh;
    RegTensor<float> fLow;
    RegTensor<float> fHigh;
    RegTensor<float> pLow;
    RegTensor<float> pHigh;
    RegTensor<float> sumReg;
    RegTensor<T> packedScratch;
    Duplicate(zero, 0.0F, fullMask);

    if constexpr (std::is_same<T, half>::value) {
        for (uint16_t row = 0; row < rows; ++row) {
            ComputeScoreRow128<T, ChunkSize>(q, k, gk, betaFp32, aqkRowFp32, aqkOut, lowerFp32, row, 0U, scale,
                                             fullMask, scalarMask, zero, qLow, qHigh, kLow, kHigh, giLow, giHigh,
                                             refLow, refHigh, betaReg, kjLow, kjHigh, gjLow, gjHigh, fLow, fHigh, pLow,
                                             pHigh, sumReg, packedScratch);
        }
    } else {
        const uint16_t fullBandRows = static_cast<uint16_t>((rows / 16U) * 16U);
        for (uint16_t row = 0; row < fullBandRows; ++row) {
            const uint16_t refRow = static_cast<uint16_t>((row / 16U) * 16U + 8U);
            ComputeScoreRow128<T, ChunkSize>(q, k, gk, betaFp32, aqkRowFp32, aqkOut, lowerFp32, row, refRow, scale,
                                             fullMask, scalarMask, zero, qLow, qHigh, kLow, kHigh, giLow, giHigh,
                                             refLow, refHigh, betaReg, kjLow, kjHigh, gjLow, gjHigh, fLow, fHigh, pLow,
                                             pHigh, sumReg, packedScratch);
        }
        const uint16_t tailRefRow = static_cast<uint16_t>((fullBandRows + rows) / 2U);
        for (uint16_t row = fullBandRows; row < rows; ++row) {
            ComputeScoreRow128<T, ChunkSize>(q, k, gk, betaFp32, aqkRowFp32, aqkOut, lowerFp32, row, tailRefRow, scale,
                                             fullMask, scalarMask, zero, qLow, qHigh, kLow, kHigh, giLow, giHigh,
                                             refLow, refHigh, betaReg, kjLow, kjHigh, gjLow, gjHigh, fLow, fHigh, pLow,
                                             pHigh, sumReg, packedScratch);
        }
    }
}

template <typename T, uint32_t ChunkSize>
__simd_vf__ inline void TriangularInverse128Vf(__ubuf__ float* lowerFp32, __ubuf__ float* invFp32, __ubuf__ T* akkOut,
                                               uint16_t rows)
{
    MaskReg fullMask = CreateMask<float, MaskPattern::ALL>();
    MaskReg scalarMask = CreateMask<float, MaskPattern::VL1>();
    RegTensor<float> zero;
    RegTensor<float> one;
    RegTensor<float> invLow;
    RegTensor<float> invHigh;
    RegTensor<float> coeff;
    RegTensor<float> prevLow;
    RegTensor<float> prodLow;
    RegTensor<float> prevHigh;
    RegTensor<float> prodHigh;
    RegTensor<T> packedScratch;
    Duplicate(zero, 0.0F, fullMask);
    Duplicate(one, 1.0F, scalarMask);

    for (uint16_t row = 0; row < rows; ++row) {
        const uint32_t rowOffset = static_cast<uint32_t>(row) * kPadDim;
        __ubuf__ float* invRow = invFp32 + rowOffset;
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(lowerFp32 + rowOffset + row, zero, scalarMask);
        StoreAlign(invRow, zero, fullMask);
        if constexpr (ChunkSize == kPadDim) {
            StoreAlign(invRow + kVecElems, zero, fullMask);
        }
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(invRow + row, one, scalarMask);
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();

        LoadAlign(invLow, invRow);
        if constexpr (ChunkSize == kPadDim) {
            LoadAlign(invHigh, invRow + kVecElems);
        }

        // One complete ChunkSize-token triangular inverse, including cross-64 couplings when ChunkSize=128.
        // Inclusive upper bound col <= row avoids runtime nested strict-'<' loop lowering quirks;
        // lowerFp32[row, row] is exact 0.0F and invRow is finite, so col == row is a bit-exact no-op.
        for (uint16_t col = 0; col <= row; ++col) {
            const uint32_t colOffset = static_cast<uint32_t>(col) * kPadDim;
            LoadAlign<float, LoadDist::DIST_BRC_B32>(coeff, lowerFp32 + rowOffset + col);

            LoadAlign(prevLow, invFp32 + colOffset);
            Mul(prodLow, prevLow, coeff, fullMask);
            Sub(invLow, invLow, prodLow, fullMask);
            if constexpr (ChunkSize == kPadDim) {
                LoadAlign(prevHigh, invFp32 + colOffset + kVecElems);
                Mul(prodHigh, prevHigh, coeff, fullMask);
                Sub(invHigh, invHigh, prodHigh, fullMask);
            }
        }

        StoreAlign(invRow, invLow, fullMask);
        if constexpr (ChunkSize == kPadDim) {
            StoreAlign(invRow + kVecElems, invHigh, fullMask);
        }
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();

        Store64FromFp32<T>(akkOut + static_cast<uint32_t>(row) * ChunkSize, invLow, packedScratch, fullMask);
        if constexpr (ChunkSize == kPadDim) {
            Store64FromFp32<T>(akkOut + static_cast<uint32_t>(row) * ChunkSize + kVecElems, invHigh, packedScratch,
                               fullMask);
        }
    }
}

template <typename T>
__simd_vf__ inline void ComputeWyProduct128Vf(__ubuf__ float* invFp32, __ubuf__ float* rhsFp32, __ubuf__ T* out,
                                              uint16_t rows)
{
    MaskReg fullMask = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> accLow;
    RegTensor<float> accHigh;
    RegTensor<float> coeff;
    RegTensor<float> rhsLow;
    RegTensor<float> rhsHigh;
    RegTensor<T> packedScratch;
    for (uint16_t row = 0; row < rows; ++row) {
        Duplicate(accLow, 0.0F, fullMask);
        Duplicate(accHigh, 0.0F, fullMask);
        const uint32_t invRowOffset = static_cast<uint32_t>(row) * kPadDim;

        for (uint16_t col = 0; col <= row; ++col) {
            const uint32_t colOffset = static_cast<uint32_t>(col) * kPadDim;
            LoadAlign<float, LoadDist::DIST_BRC_B32>(coeff, invFp32 + invRowOffset + col);
            LoadAlign(rhsLow, rhsFp32 + colOffset);
            LoadAlign(rhsHigh, rhsFp32 + colOffset + kVecElems);
            Mul(rhsLow, rhsLow, coeff, fullMask);
            Mul(rhsHigh, rhsHigh, coeff, fullMask);
            Add(accLow, accLow, rhsLow, fullMask);
            Add(accHigh, accHigh, rhsHigh, fullMask);
        }

        const uint32_t rowOffset = static_cast<uint32_t>(row) * kPadDim;
        Store128LinearFromFp32<T>(out + rowOffset, accLow, accHigh, packedScratch, fullMask);
    }
}

} // namespace Detail128

template <typename T, typename GateT, typename BetaT, uint32_t ChunkSize>
class ChunkKdaFwdPrepareRows {
    static constexpr uint32_t PAD_DIM = 128;
    // UB layout (228 KiB total <= 248 KiB on Arch35):
    //   0x00000..0x0FFFF (64 KiB): rawGate | (q + k) | invFp32 (resident 2b->3)
    //   0x10000..0x1FFFF (64 KiB): gk (resident 1a->2a) | akkOut (2b) | rhsKFp32/rhsVFp32 (3)
    //   0x20000..0x20FFF ( 4 KiB): betaFp32, betaRaw, dtBias/aqkRowFp32, aLog
    //   0x21000..0x38FFF (96 KiB): (qgOut, qgScaledOut) | rhsKFp32 | (vIn, kgOut/rhsVFp32) |
    //                              (aqkOut, lowerFp32) | (wOut, uOut)
    static constexpr uint32_t kUbTotalBytes = 228 * 1024;
    static constexpr uint32_t kOffSlot0 = 0x00000;
    static constexpr uint32_t kOffSlot0Half = 0x08000;
    static constexpr uint32_t kOffSlot1 = 0x10000;
    static constexpr uint32_t kOffSlot1Half = 0x18000;
    static constexpr uint32_t kOffBetaFp32 = 0x20000;
    static constexpr uint32_t kOffBetaRaw = 0x20200;
    static constexpr uint32_t kOffDtBias = 0x20400;
    static constexpr uint32_t kOffALog = 0x20600;
    static constexpr uint32_t kOffWork0 = 0x21000;
    static constexpr uint32_t kOffWork1 = 0x29000;
    static constexpr uint32_t kOffWork2 = 0x31000;

    const PrepareKernelArgs& args_;
    AscendC::TPipe& pipe_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> allocation_;
    uint32_t batch_ = 0;
    uint32_t token_ = 0;
    uint32_t rows_ = 0;
    uint32_t head_ = 0;
    uint32_t qHead_ = 0;
    GM_ADDR scratch_ = nullptr;

    template <typename ElementT>
    __aicore__ inline AscendC::LocalTensor<ElementT> GetUb(uint32_t byteOffset)
    {
        return allocation_.template Get<uint8_t>()[byteOffset].template ReinterpretCast<ElementT>();
    }

    template <typename ElementT>
    __aicore__ inline __ubuf__ ElementT* GetUbPtr(uint32_t byteOffset)
    {
        return reinterpret_cast<__ubuf__ ElementT*>(GetUb<ElementT>(byteOffset).GetPhyAddr());
    }

    __aicore__ inline int64_t GetInputOffset(uint32_t row, uint32_t head, uint32_t heads, uint32_t dim) const
    {
        const auto& t = args_.tiling;
        return (t.inputSequenceMajor ? (static_cast<int64_t>(batch_) * t.seqLen + token_ + row) * heads + head :
                                       (static_cast<int64_t>(batch_) * heads + head) * t.seqLen + token_ + row) *
               dim;
    }

    __aicore__ inline int64_t GetOutputOffset(uint32_t row, uint32_t width = PAD_DIM) const
    {
        return ((static_cast<int64_t>(batch_) * args_.tiling.valueHeadNum + head_) * args_.tiling.seqLen + token_ +
                row) *
               width;
    }

    __aicore__ inline int64_t GetBetaOffset(uint32_t row) const
    {
        return GetOutputOffset(row, 1);
    }

    template <typename ElementT>
    __aicore__ inline void CopyInputMatrixToUb(AscendC::LocalTensor<ElementT> dst, GM_ADDR src, uint32_t head,
                                               uint32_t heads, uint32_t dim)
    {
        const auto& t = args_.tiling;
        const uint32_t srcStride =
            t.inputSequenceMajor ? static_cast<uint32_t>(static_cast<uint64_t>(heads - 1U) * dim * sizeof(ElementT)) :
                                   0U;
        const uint32_t dstStride = static_cast<uint32_t>((PAD_DIM - dim) * sizeof(ElementT) / 32U);
        AscendC::DataCopyExtParams copy{static_cast<uint16_t>(rows_), static_cast<uint32_t>(dim * sizeof(ElementT)),
                                        srcStride, dstStride, 0};
        AscendC::DataCopyPadExtParams<ElementT> pad{false, 0, 0, ElementT(0)};
        AscendC::GlobalTensor<ElementT> srcGm;
        srcGm.SetGlobalBuffer(reinterpret_cast<__gm__ ElementT*>(src) + GetInputOffset(0, head, heads, dim));
        AscendC::DataCopyPad(dst, srcGm, copy, pad);
    }

    __aicore__ inline bool SetChunkMetadata(uint64_t chunk)
    {
        const auto& t = args_.tiling;
        if (!t.isVarLen) {
            batch_ = chunk / t.totalChunks;
            token_ = (chunk % t.totalChunks) * ChunkSize;
            rows_ = t.seqLen - token_ < ChunkSize ? t.seqLen - token_ : ChunkSize;
            return rows_ != 0;
        }
        const KdaForward::VarLenChunkLoc loc =
            KdaForward::LocateVarLenChunk<ChunkSize>(args_.cuSeqlens, args_.chunkIndices, t.seqNum, t.seqLen, chunk);
        if (!loc.valid) {
            return false;
        }
        batch_ = 0;
        token_ = loc.tokenBegin;
        rows_ = loc.validRows;
        return true;
    }

    template <bool UseGateInKernel, bool SafeGate>
    __aicore__ inline void LaunchGatePrefix128Vf()
    {
        const auto& t = args_.tiling;
        if (t.validKDim > Detail128::kVecElems) {
            AscendC::VF_CALL<Detail128::GatePrefix128Vf<GateT, BetaT, UseGateInKernel, SafeGate, true>>(
                GetUbPtr<GateT>(kOffSlot0), GetUbPtr<BetaT>(kOffBetaRaw), GetUbPtr<float>(kOffDtBias),
                GetUbPtr<float>(kOffALog), GetUbPtr<float>(kOffSlot1), GetUbPtr<float>(kOffBetaFp32),
                static_cast<uint16_t>(rows_), static_cast<uint16_t>(t.validKDim), t.lowerBound, t.hasDtBias != 0,
                t.hasALog != 0);
        } else {
            AscendC::VF_CALL<Detail128::GatePrefix128Vf<GateT, BetaT, UseGateInKernel, SafeGate, false>>(
                GetUbPtr<GateT>(kOffSlot0), GetUbPtr<BetaT>(kOffBetaRaw), GetUbPtr<float>(kOffDtBias),
                GetUbPtr<float>(kOffALog), GetUbPtr<float>(kOffSlot1), GetUbPtr<float>(kOffBetaFp32),
                static_cast<uint16_t>(rows_), static_cast<uint16_t>(t.validKDim), t.lowerBound, t.hasDtBias != 0,
                t.hasALog != 0);
        }
    }

    // Stage 1 (sync-free): Compute log2 gate prefix G, gate-scaled q/k outputs, and FP32 WY RHS matrices.
    // Formula: G_{t,:} = sum_{tau=0..t} (1/ln2) * g_act(tau, :) -> gk
    //   qg_t = cast(q_t * 2^{G_t}),  qgScaled_t = cast(scale * (q_t * 2^{G_t}))
    //   kg_t = cast(k_t * 2^{G_{rows-1} - G_t})
    //   R^K_t = (beta_t * k_t) * 2^{G_t} (FP32),  R^V_t = beta_t * v_t (FP32) -> scratch
    __aicore__ inline void StageComputeGatePrefixAndRhs(bool waitPrevOutput)
    {
        const auto& t = args_.tiling;
        if (waitPrevOutput) {
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        }

        // Stage 1a: load rawGate, beta, dtBias, aLog -> GatePrefix128Vf -> store gk.
        AscendC::VF_CALL<Detail128::ZeroStage1aInputsVf>(
            GetUbPtr<uint32_t>(kOffSlot0), static_cast<uint32_t>(rows_ * PAD_DIM * sizeof(GateT)),
            GetUbPtr<uint32_t>(kOffBetaRaw), static_cast<uint32_t>(PAD_DIM * sizeof(BetaT)),
            GetUbPtr<uint32_t>(kOffDtBias), GetUbPtr<uint32_t>(kOffALog));
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);

        CopyInputMatrixToUb<GateT>(GetUb<GateT>(kOffSlot0), args_.rawGate, head_, t.valueHeadNum, t.validKDim);
        AscendC::GlobalTensor<BetaT> betaGm;
        betaGm.SetGlobalBuffer(reinterpret_cast<__gm__ BetaT*>(args_.beta) + GetBetaOffset(0));
        AscendC::DataCopyPad(GetUb<BetaT>(kOffBetaRaw), betaGm,
                             {1, static_cast<uint32_t>(rows_ * sizeof(BetaT)), 0, 0, 0}, {false, 0, 0, 0});
        if (t.useGateInKernel) {
            if (t.hasDtBias) {
                AscendC::GlobalTensor<float> dtBiasGm;
                dtBiasGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(args_.dtBias) +
                                         static_cast<int64_t>(head_) * t.validKDim);
                AscendC::DataCopyPad(GetUb<float>(kOffDtBias), dtBiasGm,
                                     {1, static_cast<uint32_t>(t.validKDim * sizeof(float)), 0, 0, 0},
                                     {false, 0, 0, 0.0F});
            }
            if (t.hasALog) {
                AscendC::GlobalTensor<float> aLogGm;
                aLogGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(args_.aLog) + head_);
                AscendC::DataCopyPad(GetUb<float>(kOffALog), aLogGm, {1, static_cast<uint32_t>(sizeof(float)), 0, 0, 0},
                                     {false, 0, 0, 0.0F});
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

        if (!t.useGateInKernel) {
            LaunchGatePrefix128Vf<false, false>();
        } else if (t.safeGate) {
            LaunchGatePrefix128Vf<true, true>();
        } else {
            LaunchGatePrefix128Vf<true, false>();
        }
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::GlobalTensor<float> gkGm;
        gkGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(args_.gk) + GetOutputOffset(0));
        AscendC::DataCopy(gkGm, GetUb<float>(kOffSlot1), rows_ * PAD_DIM);

        // Stage 1b part 1: load q, k -> ComputeQg128Vf (qg, qgScaled) & ComputeRhsK128Vf (FP32 rhsK).
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::VF_CALL<Detail128::ZeroTwoBuffersVf>(GetUbPtr<uint32_t>(kOffSlot0), GetUbPtr<uint32_t>(kOffSlot0Half),
                                                      static_cast<uint32_t>(rows_ * PAD_DIM * sizeof(T)));
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        CopyInputMatrixToUb<T>(GetUb<T>(kOffSlot0), args_.q, qHead_, t.qkHeadNum, t.validKDim);
        CopyInputMatrixToUb<T>(GetUb<T>(kOffSlot0Half), args_.k, qHead_, t.qkHeadNum, t.validKDim);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

        AscendC::VF_CALL<Detail128::ComputeQg128Vf<T>>(GetUbPtr<T>(kOffSlot0), GetUbPtr<float>(kOffSlot1),
                                                       GetUbPtr<T>(kOffWork0), GetUbPtr<T>(kOffWork1),
                                                       static_cast<uint16_t>(rows_), t.scale);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::GlobalTensor<T> qgGm;
        qgGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(args_.qg) + GetOutputOffset(0));
        AscendC::GlobalTensor<T> qgScaledGm;
        qgScaledGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(args_.qgScaled) + GetOutputOffset(0));
        AscendC::DataCopy(qgGm, GetUb<T>(kOffWork0), rows_ * PAD_DIM);
        AscendC::DataCopy(qgScaledGm, GetUb<T>(kOffWork1), rows_ * PAD_DIM);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);

        AscendC::VF_CALL<Detail128::ComputeRhsK128Vf<T>>(GetUbPtr<T>(kOffSlot0Half), GetUbPtr<float>(kOffSlot1),
                                                         GetUbPtr<float>(kOffBetaFp32), GetUbPtr<float>(kOffWork0),
                                                         static_cast<uint16_t>(rows_));
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::GlobalTensor<float> rhsKGm;
        rhsKGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scratch_));
        AscendC::DataCopy(rhsKGm, GetUb<float>(kOffWork0), rows_ * PAD_DIM);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);

        // Stage 1b part 2: load v -> ComputeKg128Vf (kg) & ComputeRhsV128Vf (FP32 rhsV).
        AscendC::VF_CALL<Detail128::ZeroBufferVf>(GetUbPtr<uint32_t>(kOffWork0),
                                                  static_cast<uint32_t>(rows_ * PAD_DIM * sizeof(T)));
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        CopyInputMatrixToUb<T>(GetUb<T>(kOffWork0), args_.v, head_, t.valueHeadNum, t.validVDim);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

        AscendC::VF_CALL<Detail128::ComputeKg128Vf<T>>(GetUbPtr<T>(kOffSlot0Half), GetUbPtr<float>(kOffSlot1),
                                                       GetUbPtr<T>(kOffWork1), static_cast<uint16_t>(rows_));
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::GlobalTensor<T> kgGm;
        kgGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(args_.kg) + GetOutputOffset(0));
        AscendC::DataCopy(kgGm, GetUb<T>(kOffWork1), rows_ * PAD_DIM);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);

        AscendC::VF_CALL<Detail128::ComputeRhsV128Vf<T>>(GetUbPtr<T>(kOffWork0), GetUbPtr<float>(kOffBetaFp32),
                                                         GetUbPtr<float>(kOffWork1), static_cast<uint16_t>(rows_));
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::GlobalTensor<float> rhsVGm;
        rhsVGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scratch_ + kPrepare128RhsVScratchOffset));
        AscendC::DataCopy(rhsVGm, GetUb<float>(kOffWork1), rows_ * PAD_DIM);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    }

    // Stage 2 (sync-free): Compute causal scores Aqk, strict lower system L, and triangular inverse Akk = (I + L)^{-1}.
    __aicore__ inline void StageComputeScoresAndTriangularInverse()
    {
        // Stage 2a: q, k, gk, betaFp32 are resident in UB; fuse all row/col score dot products into one VF.
        AscendC::VF_CALL<Detail128::ComputeScores128Vf<T, ChunkSize>>(
            GetUbPtr<T>(kOffSlot0), GetUbPtr<T>(kOffSlot0Half), GetUbPtr<float>(kOffSlot1),
            GetUbPtr<float>(kOffBetaFp32), GetUbPtr<float>(kOffDtBias), GetUbPtr<T>(kOffWork0),
            GetUbPtr<float>(kOffWork1), static_cast<uint16_t>(rows_), args_.tiling.scale);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::GlobalTensor<T> aqkGm;
        aqkGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(args_.aqk) + GetOutputOffset(0, ChunkSize));
        AscendC::DataCopy(aqkGm, GetUb<T>(kOffWork0), rows_ * ChunkSize);

        // Stage 2b: lowerFp32 stays at kOffWork1..2; invFp32 (kOffSlot0) and akkOut (kOffSlot1) are disjoint from aqk.
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::VF_CALL<Detail128::TriangularInverse128Vf<T, ChunkSize>>(
            GetUbPtr<float>(kOffWork1), GetUbPtr<float>(kOffSlot0), GetUbPtr<T>(kOffSlot1),
            static_cast<uint16_t>(rows_));
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::GlobalTensor<T> akkGm;
        akkGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(args_.akk) + GetOutputOffset(0, ChunkSize));
        AscendC::DataCopy(akkGm, GetUb<T>(kOffSlot1), rows_ * ChunkSize);
    }

    // Stage 3 (sync-free): Compute WY factors W = cast(inv_fp32 * R^K_fp32) and U = cast(inv_fp32 * R^V_fp32).
    __aicore__ inline void StageComputeWYFactors()
    {
        // Stage 3: invFp32 stays at kOffSlot0; drain aqk/akk MTE3 reads before reusing kOffSlot1/kOffWork0.
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);

        AscendC::GlobalTensor<float> rhsKGm;
        rhsKGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scratch_));
        AscendC::DataCopy(GetUb<float>(kOffSlot1), rhsKGm, rows_ * PAD_DIM);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

        AscendC::VF_CALL<Detail128::ComputeWyProduct128Vf<T>>(GetUbPtr<float>(kOffSlot0), GetUbPtr<float>(kOffSlot1),
                                                              GetUbPtr<T>(kOffWork0), static_cast<uint16_t>(rows_));
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::GlobalTensor<T> wGm;
        wGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(args_.w) + GetOutputOffset(0));
        AscendC::DataCopy(wGm, GetUb<T>(kOffWork0), rows_ * PAD_DIM);

        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::GlobalTensor<float> rhsVGm;
        rhsVGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scratch_ + kPrepare128RhsVScratchOffset));
        AscendC::DataCopy(GetUb<float>(kOffSlot1), rhsVGm, rows_ * PAD_DIM);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

        AscendC::VF_CALL<Detail128::ComputeWyProduct128Vf<T>>(GetUbPtr<float>(kOffSlot0), GetUbPtr<float>(kOffSlot1),
                                                              GetUbPtr<T>(kOffWork1), static_cast<uint16_t>(rows_));
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::GlobalTensor<T> uGm;
        uGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(args_.u) + GetOutputOffset(0));
        AscendC::DataCopy(uGm, GetUb<T>(kOffWork1), rows_ * PAD_DIM);
    }

public:
    __aicore__ inline ChunkKdaFwdPrepareRows(const PrepareKernelArgs& args, AscendC::TPipe& pipe)
        : args_(args),
          pipe_(pipe)
    {}

    __aicore__ inline void Process()
    {
        if ASCEND_IS_AIC {
            return;
        }
        uint32_t rank = AscendC::GetBlockIdx();
        uint32_t ranks = args_.tiling.usedCoreNum * AscendC::GetSubBlockNum();
        if (rank >= ranks) {
            return;
        }
        pipe_.InitBuffer(allocation_, kUbTotalBytes);
        scratch_ = args_.workspace + static_cast<int64_t>(rank) * kPrepare128LaneScratch;
        uint64_t chunks = args_.tiling.isVarLen ? args_.tiling.totalChunks :
                                                  static_cast<uint64_t>(args_.tiling.batch) * args_.tiling.totalChunks;
        uint64_t tasks = chunks * args_.tiling.valueHeadNum;
        bool wrotePrevTask = false;
        for (uint64_t task = rank; task < tasks; task += ranks) {
            head_ = task % args_.tiling.valueHeadNum;
            qHead_ = head_ / (args_.tiling.valueHeadNum / args_.tiling.qkHeadNum);
            if (!SetChunkMetadata(task / args_.tiling.valueHeadNum)) {
                continue;
            }
            StageComputeGatePrefixAndRhs(wrotePrevTask);
            StageComputeScoresAndTriangularInverse();
            StageComputeWYFactors();
            wrotePrevTask = true;
        }
    }
};

} // namespace KdaPrepare::Arch35
