/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef OPS_TRANSFORMER_MHC_MEGA_MHC_RMS_NORM_COMMON_H
#define OPS_TRANSFORMER_MHC_MEGA_MHC_RMS_NORM_COMMON_H

#include "kernel_operator.h"
#include "../mega_mhc_tiling_key.h"
#include <cfloat>

namespace MegaMhc::Compute {
constexpr uint32_t kRegPairLanes = 128U;
constexpr uint32_t kRegLaneRounding = 63U;
constexpr uint16_t kCompensatedPairBlockCount = 4U;
constexpr uint16_t kMidSquareBlockRepeats = 8U;
constexpr uint32_t kMidPartialOffset = 4U;
constexpr uint16_t kReductionInitialStride = 32U;
constexpr float kNewtonHalf = 0.5f;
constexpr float kNewtonThreeHalves = 1.5f;
constexpr uint32_t kHeadCount = 4U;
constexpr uint32_t kHeadMatrixElements = 16U;
constexpr uint32_t kProjectionCoefficientElements = 24U;
constexpr uint32_t kPackedNzRowStride = 8U;
constexpr uint32_t kGateGroupElements = 8U;
constexpr uint32_t kPairedRows = 2U;

using namespace AscendC;

// All supplied RMS weights share one dtype: DTYPE_X or float.
// UB planning retains FP32-sized weight buffers for either dtype.
using RmsWeightType = DTYPE_RMS_NORM_1_WEIGHT;

constexpr uint32_t kRegFloatLanes = 64;
constexpr uint32_t kRegCastVectorLanes = 64;

/** Build the low count lanes without changing the caller's loop increment (UpdateMask decrements its argument). */
__simd_callee__ inline Reg::MaskReg MaskForCount(uint32_t count)
{
    return Reg::UpdateMask<float>(count);
}

constexpr Reg::CastTrait kCastInputToFloat = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING,
                                              RoundMode::UNKNOWN};
constexpr Reg::CastTrait kCastBf16High = {Reg::RegLayout::ONE, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING,
                                          RoundMode::CAST_RINT};
constexpr Reg::CastTrait kCastFloatToInput = {Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING,
                                              RoundMode::CAST_RINT};

/** Load activations into FP32 registers; FP32 stays native while B16 widens via RNE-compatible unpack. */
template <typename T, bool ZERO_TAIL = false>
__simd_callee__ inline void LoadActivation(Reg::RegTensor<float>& value, __ubuf__ T* source, Reg::MaskReg& mask)
{
    if constexpr (IsSameType<T, float>::value) {
        Reg::LoadAlign<float>(value, source);
        if constexpr (ZERO_TAIL) {
            Reg::RegTensor<float> zero;
            Reg::Duplicate(zero, 0.0f);
            Reg::Select(value, value, zero, mask);
        }
    } else {
        Reg::RegTensor<T> raw;
        Reg::LoadAlign<T, Reg::LoadDist::DIST_UNPACK_B16>(raw, source);
        Reg::Cast<float, T, kCastInputToFloat>(value, raw, mask);
    }
}

/** Store FP32 register values to T; FP32 writes directly while B16 rounds with CAST_RINT. */
template <typename T, bool WIDEN = false>
__simd_callee__ inline void StoreActivation(__ubuf__ T* output, Reg::RegTensor<float>& value, Reg::MaskReg& mask)
{
    if constexpr (IsSameType<T, float>::value) {
        Reg::StoreAlign<float>(output, value, mask);
        if constexpr (WIDEN) {
            Reg::RegTensor<float> zero;
            auto fullMask = MaskForCount(kRegFloatLanes);
            Reg::Duplicate(zero, 0.0f, fullMask);
            Reg::Select(value, value, zero, mask);
        }
    } else {
        Reg::RegTensor<T> rounded;
        Reg::Cast<T, float, kCastFloatToInput>(rounded, value, mask);
        Reg::StoreAlign<T, Reg::StoreDist::DIST_PACK_B32>(output, rounded, mask);
        if constexpr (WIDEN) {
            Reg::Cast<float, T, kCastInputToFloat>(value, rounded, mask);
        }
    }
}

/** Convert an activation tile in UB. Each vector load precedes its packed or expanded store. */
template <typename Src, typename Dst>
__simd_vf__ inline void CastActivationVf(__ubuf__ Src* source, __ubuf__ Dst* destination, uint32_t count,
                                         uint16_t repeats)
{
    Reg::RegTensor<float> value;
    uint32_t remaining = count;
    Reg::MaskReg mask;
    for (uint16_t repeat = 0; repeat < repeats; ++repeat) {
        mask = Reg::UpdateMask<float>(remaining);
        const uint32_t offset = repeat * kRegFloatLanes;
        LoadActivation<Src>(value, source + offset, mask);
        StoreActivation<Dst>(destination + offset, value, mask);
    }
}

template <typename Src, typename Dst>
__aicore__ inline void CastActivation(__ubuf__ Src* source, __ubuf__ Dst* destination, uint32_t count)
{
    const uint16_t repeats = static_cast<uint16_t>((count + kRegFloatLanes - 1U) / kRegFloatLanes);
    asc_vf_call<CastActivationVf<Src, Dst>>(source, destination, count, repeats);
}

template <typename T>
__simd_callee__ inline void RoundActivation(Reg::RegTensor<float>& value, Reg::MaskReg& mask)
{
    if constexpr (!IsSameType<T, float>::value) {
        Reg::RegTensor<T> rounded;
        Reg::Cast<T, float, kCastFloatToInput>(rounded, value, mask);
        Reg::Cast<float, T, kCastInputToFloat>(value, rounded, mask);
    }
}

/** Load the registered RMS weight dtype and widen B16 weights before FP32 arithmetic. */
template <typename G>
__simd_callee__ inline void LoadRmsWeight(Reg::RegTensor<float>& value, __ubuf__ G* weight, Reg::MaskReg& mask)
{
    if constexpr (IsSameType<G, float>::value) {
        Reg::LoadAlign<float>(value, weight);
    } else {
        Reg::RegTensor<G> raw;
        Reg::LoadAlign<G, Reg::LoadDist::DIST_UNPACK_B16>(raw, weight);
        Reg::Cast<float, G, kCastInputToFloat>(value, raw, mask);
    }
}

/** Four independent square accumulators keep the same FMA order across input layouts. */
__simd_callee__ __forceinline__ void AccumulateFourSquares(Reg::RegTensor<float>& s0, Reg::RegTensor<float>& s1,
                                                           Reg::RegTensor<float>& s2, Reg::RegTensor<float>& s3,
                                                           Reg::RegTensor<float> v0, Reg::RegTensor<float> v1,
                                                           Reg::RegTensor<float> v2, Reg::RegTensor<float> v3,
                                                           Reg::MaskReg mask)
{
    Reg::MulAddDst(s0, v0, v0, mask);
    Reg::MulAddDst(s1, v1, v1, mask);
    Reg::MulAddDst(s2, v2, v2, mask);
    Reg::MulAddDst(s3, v3, v3, mask);
}

/** Fold (s0 + s1) + (s2 + s3) before the caller's ordinary or compensated horizontal reduction. */
__simd_callee__ __forceinline__ Reg::RegTensor<float> FoldFourSquares(Reg::RegTensor<float> s0,
                                                                      Reg::RegTensor<float> s1,
                                                                      Reg::RegTensor<float> s2,
                                                                      Reg::RegTensor<float> s3, Reg::MaskReg mask)
{
    Reg::Add(s0, s0, s1, mask);
    Reg::Add(s2, s2, s3, mask);
    Reg::Add(s0, s0, s2, mask);
    return s0;
}

/** Merge two independent square sums lane-wise before reducing the full register. */
__simd_callee__ __forceinline__ Reg::RegTensor<float> ReduceSquarePair(Reg::RegTensor<float> even,
                                                                       Reg::RegTensor<float> odd, Reg::MaskReg mask)
{
    Reg::RegTensor<float> total;
    Reg::Add(even, even, odd, mask);
    Reg::Reduce<Reg::ReduceType::SUM>(total, even, mask);
    return total;
}

/** Compute sumOut=sum_i FP32(x[i])^2.
 * Full 128-element pairs use two independent FP32 chains; the tail uses the first chain. */
template <typename T>
__aicore__ inline void AccumulateRowSquares(__ubuf__ T* inputRow, uint32_t rowLength, __ubuf__ float* sumOut)
{
    const uint16_t pairedRepeats = static_cast<uint16_t>(rowLength / kRegPairLanes);
    const uint32_t pairedElements = static_cast<uint32_t>(pairedRepeats) * kRegPairLanes;
    const uint32_t tailElements = rowLength - pairedElements;
    const uint16_t tailRepeats = static_cast<uint16_t>((tailElements + kRegLaneRounding) / kRegFloatLanes);
    __VEC_SCOPE__
    {
        Reg::MaskReg mask;
        Reg::MaskReg fullMask = Compute::MaskForCount(kRegFloatLanes);
        Reg::RegTensor<float> value0, value1, partial, sum, sumOdd;
        Reg::Duplicate(sum, 0.0f, fullMask);
        Reg::Duplicate(sumOdd, 0.0f, fullMask);
        for (uint16_t repeat = 0U; repeat < pairedRepeats; ++repeat) {
            const uint32_t offset = static_cast<uint32_t>(repeat) * kRegPairLanes;
            LoadActivation<T>(value0, inputRow + offset, fullMask);
            LoadActivation<T>(value1, inputRow + offset + kRegFloatLanes, fullMask);
            Reg::MulAddDst(sum, value0, value0, fullMask);
            Reg::MulAddDst(sumOdd, value1, value1, fullMask);
        }
        uint32_t remaining = tailElements;
        for (uint16_t repeat = 0U; repeat < tailRepeats; ++repeat) {
            const uint32_t offset = pairedElements + static_cast<uint32_t>(repeat) * kRegFloatLanes;
            mask = Reg::UpdateMask<float>(remaining);
            LoadActivation<T, true>(value0, inputRow + offset, mask);
            Reg::MulAddDst(sum, value0, value0, fullMask);
        }
        partial = ReduceSquarePair(sum, sumOdd, fullMask);
        Reg::Store<float>(sumOut, partial, 1U);
    }
}

/** Rounded sum and its signed residual. Callers decide how to merge carries and handle overflow. */
__simd_callee__ __forceinline__ Reg::RegTensor<float> TwoSum(Reg::RegTensor<float> left, Reg::RegTensor<float> right,
                                                             Reg::RegTensor<float>& sum, Reg::MaskReg mask)
{
    Reg::RegTensor<float> virtualRight;
    Reg::RegTensor<float> virtualLeft;
    Reg::RegTensor<float> leftError;
    Reg::RegTensor<float> rightError;
    Reg::Add(sum, left, right, mask);
    Reg::Sub(virtualRight, sum, left, mask);
    Reg::Sub(virtualLeft, sum, virtualRight, mask);
    Reg::Sub(leftError, left, virtualLeft, mask);
    Reg::Sub(rightError, right, virtualRight, mask);
    Reg::Add(leftError, leftError, rightError, mask);
    return leftError;
}

/** Compute 1 / sqrt(mean). The caller supplies the mean including epsilon and any active-lane mask. */
__simd_callee__ __forceinline__ Reg::RegTensor<float> InverseRoot(Reg::RegTensor<float> mean, Reg::RegTensor<float> one,
                                                                  Reg::MaskReg mask)
{
    Reg::RegTensor<float> inverse;
    Reg::Sqrt(inverse, mean, mask);
    Reg::Div(inverse, one, inverse, mask);
    return inverse;
}

/** Merge two compensated values: (left-leftCarry) += (right-rightCarry).
 * TwoSum retains the rounding residual instead of discarding it at each horizontal/tree or D-tile boundary.
 */
__simd_callee__ inline void AddCompensatedRegisters(Reg::RegTensor<float>& left, Reg::RegTensor<float>& leftCarry,
                                                    Reg::RegTensor<float>& right, Reg::RegTensor<float>& rightCarry,
                                                    Reg::MaskReg& mask)
{
    Reg::RegTensor<float> next;
    Reg::RegTensor<float> limit;
    Reg::RegTensor<float> zero;
    Reg::MaskReg finite;
    Reg::Duplicate(limit, FLT_MAX, mask);
    Reg::Duplicate(zero, 0.0f, mask);
    auto leftError = TwoSum(left, right, next, mask);
    Reg::Add(leftCarry, leftCarry, rightCarry, mask);
    Reg::Sub(leftCarry, leftCarry, leftError, mask);
    // An overflowing positive sum retains +Inf without an Inf-Inf compensation.
    Reg::Compare<float, CMPMODE::LE>(finite, next, limit, mask);
    Reg::Select(leftCarry, leftCarry, zero, finite);
    Reg::Adds(left, next, 0.0f, mask);
}

/** Fold block scalar partials into compensated (sumOut-carryOut) in a separate register scope. */
__simd_vf__ inline void FoldScalarPartialsCompensatedVf(__ubuf__ float* partials, uint16_t count,
                                                        __ubuf__ float* sumOut, __ubuf__ float* carryOut)
{
    Reg::MaskReg scalarMask = MaskForCount(1U);
    Reg::RegTensor<float> accSum;
    Reg::RegTensor<float> accCarry;
    Reg::RegTensor<float> val;
    Reg::RegTensor<float> zero;
    Reg::Duplicate(accSum, 0.0f, scalarMask);
    Reg::Duplicate(accCarry, 0.0f, scalarMask);
    Reg::Duplicate(zero, 0.0f, scalarMask);
    for (uint16_t i = 0U; i < count; ++i) {
        Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(val, partials + i);
        AddCompensatedRegisters(accSum, accCarry, val, zero, scalarMask);
    }
    Reg::Store<float>(sumOut, accSum, 1U);
    Reg::Store<float>(carryOut, accCarry, 1U);
}

__aicore__ inline void FoldScalarPartialsCompensated(__ubuf__ float* partials, uint16_t count, __ubuf__ float* sumOut,
                                                     __ubuf__ float* carryOut)
{
    asc_vf_call<FoldScalarPartialsCompensatedVf>(partials, count, sumOut, carryOut);
}

/** Fold one block lane-sum into compensated (sum-carry) and ordinarySum (for BF16 Inf/NaN guard). */
template <typename T>
__simd_callee__ inline void FoldKahanBlock(Reg::RegTensor<float>& blockSum, Reg::RegTensor<float>& ordinarySum,
                                           Reg::RegTensor<float>& sum, Reg::RegTensor<float>& carry, Reg::MaskReg& full)
{
    Reg::RegTensor<float> adjusted, next, difference;
    if constexpr (IsSameType<T, bfloat16_t>::value) {
        Reg::Add(ordinarySum, ordinarySum, blockSum, full);
    }
    Reg::Sub(adjusted, blockSum, carry, full);
    Reg::Add(next, sum, adjusted, full);
    Reg::Sub(difference, next, sum, full);
    Reg::Sub(carry, difference, adjusted, full);
    Reg::Adds(sum, next, 0.0f, full);
}

/** Accumulate pairCount 128-element pairs via two FP32 chains and fold into (sum-carry). */
template <typename T>
__simd_callee__ inline void AccumulatePairBlock(__ubuf__ T* baseRow, uint16_t pairCount,
                                                Reg::RegTensor<float>& ordinarySum, Reg::RegTensor<float>& sum,
                                                Reg::RegTensor<float>& carry, Reg::MaskReg& full)
{
    Reg::RegTensor<T> input0, input1;
    Reg::RegTensor<float> value0, value1, blk0, blk1;
    Reg::Duplicate(blk0, 0.0f, full);
    Reg::Duplicate(blk1, 0.0f, full);
    for (uint16_t p = 0U; p < pairCount; ++p) {
        const uint32_t offset = static_cast<uint32_t>(p) * kRegPairLanes;
        Reg::LoadAlign<T, Reg::LoadDist::DIST_UNPACK_B16>(input0, baseRow + offset);
        Reg::LoadAlign<T, Reg::LoadDist::DIST_UNPACK_B16>(input1, baseRow + offset + kRegFloatLanes);
        Reg::Cast<float, T, kCastInputToFloat>(value0, input0, full);
        Reg::Cast<float, T, kCastInputToFloat>(value1, input1, full);
        Reg::MulAddDst(blk0, value0, value0, full);
        Reg::MulAddDst(blk1, value1, value1, full);
    }
    Reg::Add(blk0, blk0, blk1, full);
    FoldKahanBlock<T>(blk0, ordinarySum, sum, carry, full);
}

/** Accumulate sumOut - carryOut across D tiles with two FP32 chains per 128 elements.
 * Zero both scalars once per row. */
template <typename T, bool HAS_REM_PAIRS>
__simd_vf__ inline void AccumulateBlockedSquaresVf(__ubuf__ T* inputRow, uint16_t fullBlocks, uint16_t remPairs,
                                                   uint32_t pairElements, uint32_t tailElements, uint16_t tailRepeats,
                                                   __ubuf__ float* sumOut, __ubuf__ float* carryOut)
{
    Reg::MaskReg mask;
    Reg::MaskReg full = MaskForCount(kRegFloatLanes);
    Reg::MaskReg scalar = MaskForCount(1U);
    Reg::RegTensor<T> input0;
    Reg::RegTensor<float> value0, value1, blk0, blk1, sum, carry, ordinarySum;
    if constexpr (IsSameType<T, bfloat16_t>::value) {
        Reg::Duplicate(ordinarySum, 0.0f, full);
    }
    Reg::Duplicate(sum, 0.0f, full);
    Reg::Duplicate(carry, 0.0f, full);
    for (uint16_t block = 0U; block < fullBlocks; ++block) {
        const uint32_t blockBase = static_cast<uint32_t>(block) * kCompensatedPairBlockCount * kRegPairLanes;
        AccumulatePairBlock<T>(inputRow + blockBase, kCompensatedPairBlockCount, ordinarySum, sum, carry, full);
    }
    if constexpr (HAS_REM_PAIRS) {
        const uint32_t remBase = static_cast<uint32_t>(fullBlocks) * kCompensatedPairBlockCount * kRegPairLanes;
        AccumulatePairBlock<T>(inputRow + remBase, remPairs, ordinarySum, sum, carry, full);
    }
    uint32_t remaining = tailElements;
    for (uint16_t repeat = 0U; repeat < tailRepeats; ++repeat) {
        const uint32_t offset = pairElements + static_cast<uint32_t>(repeat) * kRegFloatLanes;
        mask = Reg::UpdateMask<float>(remaining);
        Reg::LoadAlign<T, Reg::LoadDist::DIST_UNPACK_B16>(input0, inputRow + offset);
        Reg::Cast<float, T, kCastInputToFloat>(value0, input0, mask);
        Reg::Mul(blk0, value0, value0, full);
        FoldKahanBlock<T>(blk0, ordinarySum, sum, carry, full);
    }
    if constexpr (IsSameType<T, bfloat16_t>::value) {
        // The independent sum preserves overflow/NaN without extending the Kahan dependency chain.
        Reg::RegTensor<float> limit;
        Reg::RegTensor<float> zero;
        Reg::MaskReg finite;
        Reg::Duplicate(limit, FLT_MAX, full);
        Reg::Duplicate(zero, 0.0f, full);
        Reg::Compare<float, CMPMODE::LE>(finite, sum, limit, full);
        Reg::Select(sum, sum, ordinarySum, finite);
        Reg::Select(carry, carry, zero, finite);
    }
    Reg::Reduce<Reg::ReduceType::SUM>(blk0, sum, full);
    Reg::Reduce<Reg::ReduceType::SUM>(blk1, carry, full);
    Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(value0, sumOut);
    Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(value1, carryOut);
    AddCompensatedRegisters(value0, value1, blk0, blk1, scalar);
    Reg::Store<float>(sumOut, value0, 1U);
    Reg::Store<float>(carryOut, value1, 1U);
}

template <typename T, bool HAS_REM_PAIRS>
__aicore__ inline void AccumulateBlockedSquaresImpl(__ubuf__ T* inputRow, uint16_t fullBlocks, uint16_t remPairs,
                                                    uint32_t pairElements, uint32_t tailElements, uint16_t tailRepeats,
                                                    __ubuf__ float* sumOut, __ubuf__ float* carryOut)
{
    asc_vf_call<AccumulateBlockedSquaresVf<T, HAS_REM_PAIRS>>(inputRow, fullBlocks, remPairs, pairElements,
                                                              tailElements, tailRepeats, sumOut, carryOut);
}

template <typename T>
__aicore__ inline void AccumulateBlockedSquares(__ubuf__ T* inputRow, uint32_t rowLength, __ubuf__ float* sumOut,
                                                __ubuf__ float* carryOut)
{
    const uint16_t fullPairs = static_cast<uint16_t>(rowLength / kRegPairLanes);
    const uint16_t fullBlocks = static_cast<uint16_t>(fullPairs / kCompensatedPairBlockCount);
    const uint16_t remPairs = static_cast<uint16_t>(fullPairs - fullBlocks * kCompensatedPairBlockCount);
    const uint32_t pairElements = static_cast<uint32_t>(fullPairs) * kRegPairLanes;
    const uint32_t tailElements = rowLength - pairElements;
    const uint16_t tailRepeats = static_cast<uint16_t>((tailElements + kRegLaneRounding) / kRegFloatLanes);
    if (remPairs != 0U) {
        AccumulateBlockedSquaresImpl<T, true>(inputRow, fullBlocks, remPairs, pairElements, tailElements, tailRepeats,
                                              sumOut, carryOut);
    } else {
        AccumulateBlockedSquaresImpl<T, false>(inputRow, fullBlocks, remPairs, pairElements, tailElements, tailRepeats,
                                               sumOut, carryOut);
    }
}

/** Kahan accumulates squares per lane. TwoSum carries rounding errors across lanes and D tiles.
 * Zero sumOut and carryOut once per row. */
template <typename T>
__aicore__ inline void AccumulateCompensatedSquares(__ubuf__ T* inputRow, uint32_t rowLength, __ubuf__ float* sumOut,
                                                    __ubuf__ float* carryOut)
{
    const uint16_t repeats = static_cast<uint16_t>((rowLength + kRegLaneRounding) / kRegFloatLanes);
    __VEC_SCOPE__
    {
        Reg::MaskReg mask;
        Reg::MaskReg full = MaskForCount(kRegFloatLanes);
        Reg::MaskReg scalar = MaskForCount(1U);
        Reg::RegTensor<uint32_t> indices, shifted;
        Reg::RegTensor<float> value, square, sum, carry, adjusted, next, difference;
        Reg::RegTensor<float> right, rightCarry, previous, previousCarry;
        Reg::RegTensor<float> limit, zero, ordinarySum;
        Reg::MaskReg finite;
        constexpr bool preserveNonFinite = IsSameType<T, bfloat16_t>::value || IsSameType<T, float>::value;
        if constexpr (preserveNonFinite) {
            Reg::Duplicate(limit, FLT_MAX, full);
            Reg::Duplicate(zero, 0.0f, full);
            Reg::Duplicate(ordinarySum, 0.0f, full);
        }
        Reg::Duplicate(sum, 0.0f, full);
        Reg::Duplicate(carry, 0.0f, full);
        Reg::Arange(reinterpret_cast<Reg::RegTensor<int32_t>&>(indices), 0);
        Reg::Duplicate(shifted, 0U, full);
        uint32_t remaining = rowLength;
        for (uint16_t repeat = 0U; repeat < repeats; ++repeat) {
            mask = Reg::UpdateMask<float>(remaining);
            LoadActivation<T, true>(value, inputRow + repeat * kRegFloatLanes, mask);
            Reg::Mul(square, value, value, full);
            if constexpr (preserveNonFinite) {
                Reg::Add(ordinarySum, ordinarySum, square, full);
            }
            Reg::Sub(adjusted, square, carry, full);
            Reg::Add(next, sum, adjusted, full);
            Reg::Sub(difference, next, sum, full);
            Reg::Sub(carry, difference, adjusted, full);
            Reg::Adds(sum, next, 0.0f, full);
        }
        if constexpr (preserveNonFinite) {
            // The independent sum preserves overflow/NaN without extending the Kahan dependency chain.
            Reg::Compare<float, CMPMODE::LE>(finite, sum, limit, full);
            Reg::Select(sum, sum, ordinarySum, finite);
            Reg::Select(carry, carry, zero, finite);
        }
        for (uint16_t step = 0U; step < 6U; ++step) {
            const uint16_t stride = static_cast<uint16_t>(kReductionInitialStride >> step);
            mask = MaskForCount(stride);
            Reg::Adds(shifted, indices, static_cast<uint32_t>(stride), mask);
            Reg::Gather(right, sum, shifted);
            Reg::Gather(rightCarry, carry, shifted);
            AddCompensatedRegisters(sum, carry, right, rightCarry, mask);
        }
        Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(previous, sumOut);
        Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(previousCarry, carryOut);
        AddCompensatedRegisters(previous, previousCarry, sum, carry, scalar);
        Reg::Store<float>(sumOut, previous, 1U);
        Reg::Store<float>(carryOut, previousCarry, 1U);
    }
}

/** Accumulate FP32 scalars: accumulator+=partial. The caller determines the reduction order. */
__aicore__ inline void AddFp32Scalar(__ubuf__ float* accumulator, __ubuf__ float* partial)
{
    __VEC_SCOPE__
    {
        Reg::RegTensor<float> left;
        Reg::RegTensor<float> right;
        Reg::MaskReg mask = Compute::MaskForCount(1U);
        Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(left, accumulator);
        Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(right, partial);
        Reg::Add(left, left, right, mask);
        Reg::Store<float>(accumulator, left, 1U);
    }
}

/** Refine y = rsqrt(x) with y += 0.5*y*(1-x*y*y). COMPENSATED retains the carry through refinement. */
template <bool COMPENSATED = false>
__simd_callee__ inline void InverseRmsFromRegisters(Reg::RegTensor<float>& sum, Reg::RegTensor<float>& carry,
                                                    float meanScale, float epsilon, Reg::RegTensor<float>& rms,
                                                    float rowLength, Reg::MaskReg& mask)
{
    Reg::RegTensor<float> scale;
    Reg::RegTensor<float> eps;
    Reg::RegTensor<float> one;
    Reg::RegTensor<float> mean;
    Reg::RegTensor<float> negative;
    Reg::RegTensor<float> product;
    Reg::RegTensor<float> error;
    Reg::RegTensor<float> halfInverse;
    Reg::RegTensor<float> meanCarry;
    Reg::RegTensor<float> initialInverse;
    Reg::RegTensor<float> limit;
    Reg::MaskReg finite;
    Reg::Duplicate(eps, epsilon, mask);
    Reg::Duplicate(one, 1.0f, mask);
    if constexpr (COMPENSATED) {
        Reg::RegTensor<float> zeroCarry;
        // Keep the low part of (sum-carry)/length+epsilon through the inverse-square-root refinement.
        Reg::Duplicate(scale, rowLength, mask);
        Reg::Div(rms, sum, scale, mask);
        Reg::Muls(negative, scale, -1.0f, mask);
        Reg::Adds(meanCarry, sum, 0.0f, mask);
        Reg::MulAddDst(meanCarry, rms, negative, mask);
        Reg::Sub(meanCarry, meanCarry, carry, mask);
        Reg::Div(meanCarry, meanCarry, scale, mask);
        Reg::Muls(meanCarry, meanCarry, -1.0f, mask);
        Reg::Duplicate(zeroCarry, 0.0f, mask);
        AddCompensatedRegisters(rms, meanCarry, eps, zeroCarry, mask);
    } else {
        Reg::Duplicate(scale, meanScale, mask);
        Reg::Mul(rms, sum, scale, mask);
        Reg::Add(rms, rms, eps, mask);
    }
    Reg::Adds(mean, rms, 0.0f, mask);
    rms = InverseRoot(mean, one, mask);
    Reg::Adds(initialInverse, rms, 0.0f, mask);
    Reg::Muls(negative, rms, -1.0f, mask);
    Reg::Mul(product, rms, mean, mask);
    Reg::Duplicate(error, 1.0f, mask);
    Reg::MulAddDst(error, product, negative, mask);
    if constexpr (COMPENSATED) {
        // Recover the low product in mean*rms before evaluating 1-mean*rms*rms.
        Reg::RegTensor<float> productError;
        Reg::Muls(productError, product, -1.0f, mask);
        Reg::MulAddDst(productError, rms, mean, mask);
        Reg::MulAddDst(error, productError, negative, mask);
        Reg::Mul(productError, meanCarry, rms, mask);
        Reg::MulAddDst(error, productError, rms, mask);
    }
    Reg::Muls(halfInverse, rms, kNewtonHalf, mask);
    Reg::MulAddDst(rms, error, halfInverse, mask);
    // Preserve rsqrt(+Inf)=0 and NaN propagation instead of applying an invalid Newton correction.
    Reg::Duplicate(limit, FLT_MAX, mask);
    Reg::Compare<float, CMPMODE::LE>(finite, mean, limit, mask);
    Reg::Select(rms, rms, initialInverse, finite);
}

template <bool COMPENSATED = false>
__simd_callee__ inline void InverseRmsFromRegisters(Reg::RegTensor<float>& sum, Reg::RegTensor<float>& carry,
                                                    float meanScale, float epsilon, Reg::RegTensor<float>& rms,
                                                    float rowLength)
{
    Reg::MaskReg mask = Compute::MaskForCount(1U);
    InverseRmsFromRegisters<COMPENSATED>(sum, carry, meanScale, epsilon, rms, rowLength, mask);
}

/** Native inverse RMS from an in-register lane-zero sum; preserve the guarded FP32 refinement. */
__simd_callee__ inline void InverseRmsFromSumRegister(Reg::RegTensor<float>& sum, float meanScale, float epsilon,
                                                      Reg::RegTensor<float>& rms)
{
    Reg::RegTensor<float> scale;
    Reg::RegTensor<float> eps;
    Reg::RegTensor<float> one;
    Reg::RegTensor<float> mean;
    Reg::RegTensor<float> negative;
    Reg::RegTensor<float> product;
    Reg::RegTensor<float> error;
    Reg::RegTensor<float> halfInverse;
    Reg::RegTensor<float> initialInverse;
    Reg::RegTensor<float> limit;
    Reg::MaskReg finite;
    Reg::MaskReg mask = Compute::MaskForCount(1);
    Reg::Duplicate(eps, epsilon, mask);
    Reg::Duplicate(one, 1.0f, mask);
    Reg::Duplicate(scale, meanScale, mask);
    Reg::Mul(rms, sum, scale, mask);
    Reg::Add(rms, rms, eps, mask);
    Reg::Adds(mean, rms, 0.0f, mask);
    Reg::RegTensor<float> reciprocal;
    Reg::Duplicate(halfInverse, kNewtonHalf, mask);
    Reg::Duplicate(error, 1.0f, mask);
    Reg::Div(reciprocal, one, mean, mask);
    Reg::Sqrt(rms, reciprocal, mask);
    Reg::Adds(initialInverse, rms, 0.0f, mask);
    // Recover 1-mean*y*y with fused residuals and apply one FP32 refinement.
    Reg::Muls(negative, mean, -1.0f, mask);
    Reg::MulAddDst(error, negative, reciprocal, mask);
    Reg::Muls(product, rms, -1.0f, mask);
    Reg::MulAddDst(reciprocal, product, rms, mask);
    Reg::MulAddDst(error, mean, reciprocal, mask);
    Reg::Muls(halfInverse, rms, kNewtonHalf, mask);
    Reg::MulAddDst(rms, error, halfInverse, mask);
    // Preserve rsqrt(+Inf)=0 and NaN propagation instead of applying an invalid Newton correction.
    Reg::Duplicate(limit, FLT_MAX, mask);
    Reg::Compare<float, CMPMODE::LE>(finite, mean, limit, mask);
    Reg::Select(rms, rms, initialInverse, finite);
}

namespace RmsNormDetail {

/** Apply y[i]=Cast<T>(FP32(x[i])*inverse*FP32(gamma[i])) in paired 128-lane steps plus a masked tail. */
template <typename T>
__simd_callee__ inline void ApplyRmsNormRegisters(__ubuf__ T* inputRow, __ubuf__ RmsWeightType* gammaRow,
                                                  __ubuf__ T* outputRow, uint32_t rowLength,
                                                  Reg::RegTensor<float>& inverse)
{
    const uint16_t pairedRepeats = static_cast<uint16_t>(rowLength / kRegPairLanes);
    const uint32_t pairedElements = static_cast<uint32_t>(pairedRepeats) * kRegPairLanes;
    const uint32_t tailElements = rowLength - pairedElements;
    const uint16_t tailRepeats = static_cast<uint16_t>((tailElements + kRegLaneRounding) / kRegFloatLanes);
    Reg::RegTensor<T> input, input1, output, output1;
    Reg::RegTensor<float> value, value1, gamma, gamma1, scaled, scaled1;
    Reg::MaskReg mask = Compute::MaskForCount(kRegFloatLanes);
    for (uint16_t repeat = 0U; repeat < pairedRepeats; ++repeat) {
        const uint32_t offset0 = repeat * kRegPairLanes;
        const uint32_t offset1 = offset0 + kRegFloatLanes;
        Reg::LoadAlign<T, Reg::LoadDist::DIST_UNPACK_B16>(input, inputRow + offset0);
        Reg::LoadAlign<T, Reg::LoadDist::DIST_UNPACK_B16>(input1, inputRow + offset1);
        Reg::Cast<float, T, kCastInputToFloat>(value, input, mask);
        Reg::Cast<float, T, kCastInputToFloat>(value1, input1, mask);
        LoadRmsWeight(gamma, gammaRow + offset0, mask);
        LoadRmsWeight(gamma1, gammaRow + offset1, mask);
        Reg::Mul(scaled, value, inverse, mask);
        Reg::Mul(scaled1, value1, inverse, mask);
        Reg::Mul(scaled, scaled, gamma, mask);
        Reg::Mul(scaled1, scaled1, gamma1, mask);
        Reg::Cast<T, float, kCastFloatToInput>(output, scaled, mask);
        Reg::Cast<T, float, kCastFloatToInput>(output1, scaled1, mask);
        Reg::StoreAlign<T, Reg::StoreDist::DIST_PACK_B32>(outputRow + offset0, output, mask);
        Reg::StoreAlign<T, Reg::StoreDist::DIST_PACK_B32>(outputRow + offset1, output1, mask);
    }
    uint32_t remaining = tailElements;
    for (uint16_t repeat = 0U; repeat < tailRepeats; ++repeat) {
        const uint32_t offset = pairedElements + static_cast<uint32_t>(repeat) * kRegFloatLanes;
        mask = Reg::UpdateMask<float>(remaining);
        Reg::LoadAlign<T, Reg::LoadDist::DIST_UNPACK_B16>(input, inputRow + offset);
        Reg::Cast<float, T, kCastInputToFloat>(value, input, mask);
        LoadRmsWeight(gamma, gammaRow + offset, mask);
        Reg::Mul(scaled, value, inverse, mask);
        Reg::Mul(scaled, scaled, gamma, mask);
        Reg::Cast<T, float, kCastFloatToInput>(output, scaled, mask);
        Reg::StoreAlign<T, Reg::StoreDist::DIST_PACK_B32>(outputRow + offset, output, mask);
    }
}

} // namespace RmsNormDetail

/** Normalize one row in place, keeping its square sum and inverse RMS in registers. */
template <typename T, bool REFINE_MEAN = false>
__simd_vf__ inline void ComputeRmsNormInplaceVf(__ubuf__ T* row, __ubuf__ RmsWeightType* gammaRow, uint32_t rowLength,
                                                float epsilon, float meanScale, uint16_t pairedRepeats,
                                                uint32_t pairedElements, uint32_t tailElements, uint16_t sqTailRepeats)
{
    Reg::MaskReg mask;
    Reg::MaskReg fullMask = MaskForCount(kRegFloatLanes);
    Reg::RegTensor<T> input, input1;
    Reg::RegTensor<float> value, value1, product, squareSum, oddSquares, square;
    Reg::RegTensor<float> inverse;
    Reg::Duplicate(squareSum, 0.0f, fullMask);
    Reg::Duplicate(oddSquares, 0.0f, fullMask);
    for (uint16_t repeat = 0U; repeat < pairedRepeats; ++repeat) {
        const uint32_t offset = static_cast<uint32_t>(repeat) * kRegPairLanes;
        Reg::LoadAlign<T, Reg::LoadDist::DIST_UNPACK_B16>(input, row + offset);
        Reg::LoadAlign<T, Reg::LoadDist::DIST_UNPACK_B16>(input1, row + offset + kRegFloatLanes);
        Reg::Cast<float, T, kCastInputToFloat>(value, input, fullMask);
        Reg::Cast<float, T, kCastInputToFloat>(value1, input1, fullMask);
        Reg::MulAddDst(squareSum, value, value, fullMask);
        Reg::MulAddDst(oddSquares, value1, value1, fullMask);
    }
    uint32_t remaining = tailElements;
    for (uint16_t repeat = 0U; repeat < sqTailRepeats; ++repeat) {
        const uint32_t offset = pairedElements + static_cast<uint32_t>(repeat) * kRegFloatLanes;
        mask = Reg::UpdateMask<float>(remaining);
        Reg::LoadAlign<T, Reg::LoadDist::DIST_UNPACK_B16>(input, row + offset);
        Reg::Cast<float, T, kCastInputToFloat>(value, input, mask);
        Reg::Duplicate(product, 0.0f, fullMask);
        Reg::Mul(product, value, value, mask);
        Reg::Add(squareSum, squareSum, product, fullMask);
    }
    Reg::Add(squareSum, squareSum, oddSquares, fullMask);
    Reg::Reduce<Reg::ReduceType::SUM>(square, squareSum, fullMask);
    if constexpr (REFINE_MEAN) {
        Reg::Duplicate(oddSquares, 0.0f, fullMask);
        InverseRmsFromRegisters<true>(square, oddSquares, meanScale, epsilon, value, static_cast<float>(rowLength));
        square = value;
    } else {
        InverseRmsFromSumRegister(square, meanScale, epsilon, square);
    }
    Reg::Duplicate(inverse, square, fullMask);
    RmsNormDetail::ApplyRmsNormRegisters<T>(row, gammaRow, row, rowLength, inverse);
}

template <typename T, bool REFINE_MEAN = false>
__aicore__ inline void ComputeRmsNormInplace(__ubuf__ T* row, __ubuf__ RmsWeightType* gammaRow, uint32_t rowLength,
                                             float epsilon)
{
    const float meanScale = 1.0f / static_cast<float>(rowLength);
    const uint16_t pairedRepeats = static_cast<uint16_t>(rowLength / kRegPairLanes);
    const uint32_t pairedElements = static_cast<uint32_t>(pairedRepeats) * kRegPairLanes;
    const uint32_t tailElements = rowLength - pairedElements;
    const uint16_t sqTailRepeats = static_cast<uint16_t>((tailElements + kRegLaneRounding) / kRegFloatLanes);
    asc_vf_call<ComputeRmsNormInplaceVf<T, REFINE_MEAN>>(row, gammaRow, rowLength, epsilon, meanScale, pairedRepeats,
                                                         pairedElements, tailElements, sqTailRepeats);
}

template <bool COMPENSATED = false, bool REFINE_MEAN = false>
__simd_callee__ inline void InverseRmsRegister(__ubuf__ float* sumSquares, float meanScale, float epsilon,
                                               Reg::RegTensor<float>& rms, __ubuf__ float* sumCarry = nullptr,
                                               float rowLength = 1.0f)
{
    Reg::RegTensor<float> sum, carry;
    Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(sum, sumSquares);
    if constexpr (!COMPENSATED && !REFINE_MEAN) {
        InverseRmsFromSumRegister(sum, meanScale, epsilon, rms);
    } else {
        if constexpr (COMPENSATED) {
            Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(carry, sumCarry);
        } else if constexpr (REFINE_MEAN) {
            auto mask = MaskForCount(1U);
            Reg::Duplicate(carry, 0.0f, mask);
        }
        InverseRmsFromRegisters<COMPENSATED || REFINE_MEAN>(sum, carry, meanScale, epsilon, rms, rowLength);
    }
}

/** Finish one RMS statistic in UB: invRms=rsqrt(sumSquares/rowLength+epsilon), with Newton refinement. */
template <bool COMPENSATED = false, bool REFINE_MEAN = false>
__aicore__ inline void FinalizeInverseRms(__ubuf__ float* sumSquares, uint32_t rowLength, float epsilon,
                                          __ubuf__ float* invRmsOut, __ubuf__ float* sumCarry = nullptr)
{
    const float meanScale = 1.0f / static_cast<float>(rowLength);
    __VEC_SCOPE__
    {
        Reg::RegTensor<float> inverse;
        InverseRmsRegister<COMPENSATED, REFINE_MEAN>(sumSquares, meanScale, epsilon, inverse, sumCarry,
                                                     static_cast<float>(rowLength));
        Reg::Store<float>(invRmsOut, inverse, 1U);
    }
}

namespace RmsNormDetail {

/** Apply y[i]=Cast<T>(FP32(x[i])*invRms*FP32(gamma[i])).
 * FROM_SQUARES computes invRms from sumSquares; otherwise it consumes the precomputed statistic. */
template <typename T, bool FROM_SQUARES>
__simd_vf__ inline void ApplySingleNativeRowVf(__ubuf__ T* inputRow, __ubuf__ RmsWeightType* gammaRow,
                                               uint32_t rowLength, __ubuf__ float* invRms, __ubuf__ T* outputRow,
                                               float epsilon, float meanScale)
{
    Reg::RegTensor<float> inverse;
    if constexpr (FROM_SQUARES) {
        Reg::RegTensor<float> scalarInverse;
        InverseRmsRegister(invRms, meanScale, epsilon, scalarInverse);
        Reg::MaskReg fullMask = MaskForCount(kRegFloatLanes);
        Reg::Duplicate(inverse, scalarInverse, fullMask);
    } else {
        Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(inverse, invRms);
    }
    ApplyRmsNormRegisters<T>(inputRow, gammaRow, outputRow, rowLength, inverse);
}

template <typename T, bool FROM_SQUARES>
__aicore__ inline void ApplySingleNativeRow(__ubuf__ T* inputRow, __ubuf__ RmsWeightType* gammaRow, uint32_t rowLength,
                                            __ubuf__ float* invRms, __ubuf__ T* outputRow, float epsilon)
{
    const float meanScale = 1.0f / static_cast<float>(rowLength);
    asc_vf_call<ApplySingleNativeRowVf<T, FROM_SQUARES>>(inputRow, gammaRow, rowLength, invRms, outputRow, epsilon,
                                                         meanScale);
}

template <typename T, bool FROM_SQUARES>
__aicore__ inline void ApplyRow(__ubuf__ T* inputRow, __ubuf__ RmsWeightType* gammaRow, uint32_t rowLength,
                                __ubuf__ float* invRms, __ubuf__ T* outputRow, float epsilon, uint32_t rowCount = 1U)
{
    if constexpr (!IsSameType<T, float>::value) {
        if (rowCount == 1U) {
            ApplySingleNativeRow<T, FROM_SQUARES>(inputRow, gammaRow, rowLength, invRms, outputRow, epsilon);
            return;
        }
    }
    const float meanScale = 1.0f / static_cast<float>(rowLength);
    const uint16_t fullRepeats = static_cast<uint16_t>(rowLength / kRegCastVectorLanes);
    const uint32_t tailElements = rowLength % kRegCastVectorLanes;
    const uint16_t tailRepeats = static_cast<uint16_t>((tailElements + kRegLaneRounding) / kRegFloatLanes);
    __VEC_SCOPE__
    {
        for (uint16_t row = 0U; row < static_cast<uint16_t>(rowCount); ++row) {
            Reg::MaskReg mask;
            Reg::RegTensor<float> value;
            Reg::RegTensor<float> gamma;
            Reg::RegTensor<float> inverse;
            Reg::RegTensor<float> scaled;
            if constexpr (FROM_SQUARES) {
                Reg::RegTensor<float> scalarInverse;
                InverseRmsRegister(invRms + row, meanScale, epsilon, scalarInverse);
                Reg::MaskReg fullMask = MaskForCount(kRegFloatLanes);
                Reg::Duplicate(inverse, scalarInverse, fullMask);
            } else {
                Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(inverse, invRms + row);
            }
            mask = Compute::MaskForCount(kRegFloatLanes);
            for (uint16_t repeat = 0; repeat < fullRepeats; ++repeat) {
                const uint32_t offset = repeat * Compute::kRegCastVectorLanes;
                LoadActivation<T>(value, inputRow + row * rowLength + offset, mask);
                LoadRmsWeight(gamma, gammaRow + offset, mask);
                Reg::Mul(scaled, value, inverse, mask);
                Reg::Mul(scaled, scaled, gamma, mask);
                StoreActivation<T>(outputRow + row * rowLength + offset, scaled, mask);
            }
            mask = Compute::MaskForCount(tailElements);
            for (uint16_t repeat = 0U; repeat < tailRepeats; ++repeat) {
                const uint32_t offset = fullRepeats * Compute::kRegCastVectorLanes;
                LoadActivation<T>(value, inputRow + row * rowLength + offset, mask);
                LoadRmsWeight(gamma, gammaRow + offset, mask);
                Reg::Mul(scaled, value, inverse, mask);
                Reg::Mul(scaled, scaled, gamma, mask);
                StoreActivation<T>(outputRow + row * rowLength + offset, scaled, mask);
            }
        }
    }
}

} // namespace RmsNormDetail

/** Normalize independent contiguous rows in one VF, preserving each row's inverse and rounding. */
template <typename T>
__aicore__ inline void ComputeRmsNormRowsFromSquares(__ubuf__ T* input, __ubuf__ RmsWeightType* weight, uint32_t length,
                                                     uint32_t rows, float epsilon, __ubuf__ float* sumSquares)
{
    RmsNormDetail::ApplyRow<T, true>(input, weight, length, sumSquares, input, epsilon, rows);
}

/** y = Cast<T>(x * rsqrt(sumSquares / length + eps) * weight). Use squares of the rounded input. */
template <typename T>
__aicore__ inline void ComputeRmsNormFromSquares(__ubuf__ T* input, __ubuf__ RmsWeightType* weight, uint32_t length,
                                                 float epsilon, __ubuf__ float* sumSquares, __ubuf__ T* output)
{
    RmsNormDetail::ApplyRow<T, true>(input, weight, length, sumSquares, output, epsilon);
}

/** y = Cast<T>(x * inverse * weight). The inverse covers the full row, even for a short tile. */
template <typename T>
__aicore__ inline void ApplyRmsNorm(__ubuf__ T* input, __ubuf__ RmsWeightType* weight, uint32_t length,
                                    __ubuf__ float* inverse, __ubuf__ T* output)
{
    RmsNormDetail::ApplyRow<T, false>(input, weight, length, inverse, output, 0.0f);
}

/** Initialize one or more FP32 values to zero before an ordered Vector reduction. */
__simd_vf__ inline void ZeroFp32ValuesVf(__ubuf__ float* values, uint32_t valueCount, uint16_t repeats)
{
    Reg::MaskReg mask;
    Reg::RegTensor<float> zero;
    Reg::MaskReg fullMask = MaskForCount(kRegFloatLanes);
    Reg::Duplicate(zero, 0.0f, fullMask);
    uint32_t remaining = valueCount;
    for (uint16_t repeat = 0U; repeat < repeats; ++repeat) {
        mask = Reg::UpdateMask<float>(remaining);
        Reg::StoreAlign<float>(values + repeat * kRegFloatLanes, zero, mask);
    }
}

__aicore__ inline void ZeroFp32Values(__ubuf__ float* values, uint32_t valueCount)
{
    const uint16_t repeats = static_cast<uint16_t>((valueCount + kRegLaneRounding) / kRegFloatLanes);
    asc_vf_call<ZeroFp32ValuesVf>(values, valueCount, repeats);
}

/** Fold nonnegative Post square sums with FastTwoSum. Each active lane represents one token. */
template <bool GROUPED>
__simd_callee__ inline void FoldMidInverse(__ubuf__ float* partials, uint16_t count, float length, float epsilon,
                                           Reg::MaskReg& scalarMask, Reg::RegTensor<float>& inv)
{
    Reg::RegTensor<float> accSum;
    Reg::RegTensor<float> accCarry;
    Reg::RegTensor<float> val;
    Reg::RegTensor<float> zero;
    Reg::RegTensor<float> high, low, next, error, limit;
    Reg::MaskReg finite;
    Reg::Duplicate(limit, FLT_MAX, scalarMask);
    if constexpr (GROUPED) {
        Reg::LoadAlign(accSum, partials);
    } else {
        Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(accSum, partials);
    }
    Reg::Duplicate(accCarry, 0.0f, scalarMask);
    Reg::Duplicate(zero, 0.0f, scalarMask);
    for (uint16_t i = 1U; i < count; ++i) {
        if constexpr (GROUPED) {
            Reg::LoadAlign(val, partials + i * kMidStatsStride);
        } else {
            Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(val, partials + i);
        }
        Reg::Max(high, accSum, val, scalarMask);
        Reg::Min(low, accSum, val, scalarMask);
        Reg::Add(accSum, accSum, val, scalarMask);
        Reg::Sub(next, accSum, high, scalarMask);
        Reg::Sub(error, low, next, scalarMask);
        Reg::Sub(accCarry, accCarry, error, scalarMask);
    }
    // The sum of squares cannot become finite again after overflowing.
    Reg::Compare<float, CMPMODE::LE>(finite, accSum, limit, scalarMask);
    Reg::Select(accCarry, accCarry, zero, finite);
    // The compensated path divides by length directly.
    InverseRmsFromRegisters<true>(accSum, accCarry, 0.0f, epsilon, inv, length, scalarMask);
}

/** invRmsMid = rsqrt(sum(Post^2) / (N * D) + epsilon). The projection applies gamma2 per K panel. */
__simd_vf__ inline void ComputeMidWaveScalesVf(uint32_t rowLength, __ubuf__ float* sumScratch, float epsilon,
                                               uint32_t rows, uint16_t count)
{
    Reg::RegTensor<float> inv;
    Reg::MaskReg mask = MaskForCount(rows);
    FoldMidInverse<true>(sumScratch + kRegFloatLanes, count, static_cast<float>(rowLength), epsilon, mask, inv);
    Reg::StoreAlign(sumScratch, inv, mask);
}

__aicore__ inline void ComputeMidWaveScales(uint32_t rowLength, __ubuf__ float* sumScratch, float epsilon,
                                            uint32_t rows)
{
    constexpr uint32_t block = kMidBlockWidth * kHeadCount;
    const uint16_t count = static_cast<uint16_t>((rowLength + block - 1U) / block);
    asc_vf_call<ComputeMidWaveScalesVf>(rowLength, sumScratch, epsilon, rows, count);
}

/** Normalize a complete Post row in place using the same compensated reduction. */
template <typename T>
__simd_vf__ inline void ApplyMidWaveRowVf(__ubuf__ T* row, __ubuf__ RmsWeightType* gammaRow, uint32_t rowLength,
                                          __ubuf__ float* sumScratch, float epsilon, uint16_t count)
{
    Reg::RegTensor<float> inv, broadcast;
    Reg::MaskReg mask = MaskForCount(1U);
    Reg::MaskReg all = MaskForCount(kRegFloatLanes);
    FoldMidInverse<false>(sumScratch + kMidPartialOffset, count, static_cast<float>(rowLength), epsilon, mask, inv);
    Reg::Duplicate(broadcast, inv, all);
    RmsNormDetail::ApplyRmsNormRegisters<T>(row, gammaRow, row, rowLength, broadcast);
}

template <typename T>
__aicore__ inline void ApplyMidWaveRow(__ubuf__ T* row, __ubuf__ RmsWeightType* gammaRow, uint32_t rowLength,
                                       __ubuf__ float* sumScratch, float epsilon)
{
    constexpr uint32_t block = kMidSquareBlockRepeats * kRegFloatLanes * kHeadCount;
    const uint16_t count = static_cast<uint16_t>((rowLength + block - 1U) / block);
    asc_vf_call<ApplyMidWaveRowVf<T>>(row, gammaRow, rowLength, sumScratch, epsilon, count);
}

} // namespace MegaMhc::Compute

#endif // OPS_TRANSFORMER_MHC_MEGA_MHC_RMS_NORM_COMMON_H
