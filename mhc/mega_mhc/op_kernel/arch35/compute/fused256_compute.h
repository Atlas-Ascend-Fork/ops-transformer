/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef OPS_TRANSFORMER_MHC_MEGA_MHC_ARCH35_COMPUTE_FUSED256_COMPUTE_H
#define OPS_TRANSFORMER_MHC_MEGA_MHC_ARCH35_COMPUTE_FUSED256_COMPUTE_H

#include <cfloat>
#include <stdint.h>
#include "mega_mhc_pre.h"
#include "mega_mhc_2bf16_compute.h"

#define MEGA_MHC_ARCH35_DEVICE __forceinline__ __aicore__

namespace MegaMhc::Compute::Fused256 {

using T = bfloat16_t;
using RmsWt = Compute::RmsWeightType;

constexpr int Splits = 16;
constexpr int N = 80;
constexpr int CCols = 96;
template <bool TwoParts>
struct ProjectionShape {
    static constexpr int Columns = TwoParts ? 48 : N;
    static constexpr int Stride = Columns + 16; // Gram follows the projection.
};
constexpr int Half = 64;
constexpr int Worker = 4;

constexpr AscendC::Reg::CastTrait kCastOddToFloat = {AscendC::Reg::RegLayout::ONE, AscendC::Reg::SatMode::UNKNOWN,
                                                     AscendC::Reg::MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};
constexpr AscendC::Reg::CastTrait kCastFloatToOdd = {AscendC::Reg::RegLayout::ONE, AscendC::Reg::SatMode::NO_SAT,
                                                     AscendC::Reg::MaskMergeMode::ZEROING,
                                                     AscendC::RoundMode::CAST_RINT};

__simd_callee__ inline void UnpackBf16PairToFloat(AscendC::Reg::RegTensor<float>& even,
                                                  AscendC::Reg::RegTensor<float>& odd,
                                                  AscendC::Reg::RegTensor<T>& packed, AscendC::Reg::MaskReg& all16)
{
    AscendC::Reg::Cast<float, T, Compute::kCastInputToFloat>(even, packed, all16);
    AscendC::Reg::Cast<float, T, kCastOddToFloat>(odd, packed, all16);
}

/** Shared 4-head x D512 slice helper for AddH0D256 (<=16 live vector regs). */
template <uint32_t OutHeadStride, bool AccumMidSum>
__simd_callee__ inline void AddH0TokenSlice(
    __ubuf__ float* resToken, __ubuf__ bfloat16_t* inToken, __ubuf__ RmsWt* gammaSlice, __ubuf__ bfloat16_t* outToken,
    AscendC::Reg::RegTensor<float>& rhoVec, AscendC::Reg::RegTensor<float>& post0,
    AscendC::Reg::RegTensor<float>& post1, AscendC::Reg::RegTensor<float>& post2, AscendC::Reg::RegTensor<float>& post3,
    AscendC::Reg::RegTensor<float>& midAccA, AscendC::Reg::RegTensor<float>& midAccB, AscendC::Reg::MaskReg& full,
    AscendC::Reg::MaskReg& all16)
{
    using namespace AscendC;
#pragma clang loop unroll(disable)
    for (uint16_t pair = 0U; pair < 4U; ++pair) {
        const uint32_t c = static_cast<uint32_t>(pair) * 128U;
        Reg::RegTensor<T> inA, inB, hBfA, hBfB, oA, oB;
        Reg::RegTensor<float> gA, gB, hA, hB, r0A, r0B, r1A, r1B;
        Reg::LoadAlign<T, Reg::LoadDist::DIST_UNPACK_B16>(inA, inToken + c);
        Reg::LoadAlign<T, Reg::LoadDist::DIST_UNPACK_B16>(inB, inToken + c + 64U);
        Compute::LoadActivation<RmsWt>(gA, gammaSlice + c, full);
        Compute::LoadActivation<RmsWt>(gB, gammaSlice + c + 64U, full);
        Reg::Cast<float, T, Compute::kCastInputToFloat>(hA, inA, all16);
        Reg::Cast<float, T, Compute::kCastInputToFloat>(hB, inB, all16);
        Reg::Mul(hA, hA, rhoVec, full);
        Reg::Mul(hB, hB, rhoVec, full);
        Reg::Mul(hA, hA, gA, full);
        Reg::Mul(hB, hB, gB, full);
        // Casting with PART_ODD zeroes the low 16 bits, leaving exact FP32(BF16(x)) in place.
        Reg::Cast<T, float, kCastFloatToOdd>(hBfA, hA, full);
        Reg::Cast<T, float, kCastFloatToOdd>(hBfB, hB, full);
        auto& hRndA = reinterpret_cast<Reg::RegTensor<float>&>(hBfA);
        auto& hRndB = reinterpret_cast<Reg::RegTensor<float>&>(hBfB);

        Reg::LoadAlign(r0A, resToken + 0U * 512U + c);
        Reg::LoadAlign(r0B, resToken + 0U * 512U + c + 64U);
        Reg::LoadAlign(r1A, resToken + 1U * 512U + c);
        Reg::LoadAlign(r1B, resToken + 1U * 512U + c + 64U);

        Reg::MulAddDst(r0A, hRndA, post0, full);
        Reg::MulAddDst(r0B, hRndB, post0, full);
        Reg::Cast<T, float, Compute::kCastFloatToInput>(oA, r0A, full);
        Reg::Cast<T, float, Compute::kCastFloatToInput>(oB, r0B, full);
        Reg::StoreAlign<T, Reg::StoreDist::DIST_PACK_B32>(outToken + 0U * OutHeadStride + c, oA, full);
        Reg::StoreAlign<T, Reg::StoreDist::DIST_PACK_B32>(outToken + 0U * OutHeadStride + c + 64U, oB, full);
        if constexpr (AccumMidSum) {
            Reg::Cast<float, T, Compute::kCastInputToFloat>(r0A, oA, all16);
            Reg::Cast<float, T, Compute::kCastInputToFloat>(r0B, oB, all16);
            Reg::MulAddDst(midAccA, r0A, r0A, full);
            Reg::MulAddDst(midAccB, r0B, r0B, full);
        }
        Reg::LoadAlign(r0A, resToken + 2U * 512U + c);
        Reg::LoadAlign(r0B, resToken + 2U * 512U + c + 64U);

        Reg::MulAddDst(r1A, hRndA, post1, full);
        Reg::MulAddDst(r1B, hRndB, post1, full);
        Reg::Cast<T, float, Compute::kCastFloatToInput>(oA, r1A, full);
        Reg::Cast<T, float, Compute::kCastFloatToInput>(oB, r1B, full);
        Reg::StoreAlign<T, Reg::StoreDist::DIST_PACK_B32>(outToken + 1U * OutHeadStride + c, oA, full);
        Reg::StoreAlign<T, Reg::StoreDist::DIST_PACK_B32>(outToken + 1U * OutHeadStride + c + 64U, oB, full);
        if constexpr (AccumMidSum) {
            Reg::Cast<float, T, Compute::kCastInputToFloat>(r1A, oA, all16);
            Reg::Cast<float, T, Compute::kCastInputToFloat>(r1B, oB, all16);
            Reg::MulAddDst(midAccA, r1A, r1A, full);
            Reg::MulAddDst(midAccB, r1B, r1B, full);
        }
        Reg::LoadAlign(r1A, resToken + 3U * 512U + c);
        Reg::LoadAlign(r1B, resToken + 3U * 512U + c + 64U);

        Reg::MulAddDst(r0A, hRndA, post2, full);
        Reg::MulAddDst(r0B, hRndB, post2, full);
        Reg::Cast<T, float, Compute::kCastFloatToInput>(oA, r0A, full);
        Reg::Cast<T, float, Compute::kCastFloatToInput>(oB, r0B, full);
        Reg::StoreAlign<T, Reg::StoreDist::DIST_PACK_B32>(outToken + 2U * OutHeadStride + c, oA, full);
        Reg::StoreAlign<T, Reg::StoreDist::DIST_PACK_B32>(outToken + 2U * OutHeadStride + c + 64U, oB, full);
        if constexpr (AccumMidSum) {
            Reg::Cast<float, T, Compute::kCastInputToFloat>(r0A, oA, all16);
            Reg::Cast<float, T, Compute::kCastInputToFloat>(r0B, oB, all16);
            Reg::MulAddDst(midAccA, r0A, r0A, full);
            Reg::MulAddDst(midAccB, r0B, r0B, full);
        }

        Reg::MulAddDst(r1A, hRndA, post3, full);
        Reg::MulAddDst(r1B, hRndB, post3, full);
        Reg::Cast<T, float, Compute::kCastFloatToInput>(oA, r1A, full);
        Reg::Cast<T, float, Compute::kCastFloatToInput>(oB, r1B, full);
        Reg::StoreAlign<T, Reg::StoreDist::DIST_PACK_B32>(outToken + 3U * OutHeadStride + c, oA, full);
        Reg::StoreAlign<T, Reg::StoreDist::DIST_PACK_B32>(outToken + 3U * OutHeadStride + c + 64U, oB, full);
        if constexpr (AccumMidSum) {
            Reg::Cast<float, T, Compute::kCastInputToFloat>(r1A, oA, all16);
            Reg::Cast<float, T, Compute::kCastInputToFloat>(r1B, oB, all16);
            Reg::MulAddDst(midAccA, r1A, r1A, full);
            Reg::MulAddDst(midAccB, r1B, r1B, full);
        }
    }
}

template <int D, bool DirectRetainAll>
constexpr uint32_t kAddH0OutHeadStride = DirectRetainAll ? static_cast<uint32_t>(D) : 512U;

/** Fuse RMS0 and Post on 512 columns. Optional sum(BF16(x2)^2) goes to midSums[column * 8 + token].
 * DirectRetainAll keeps all four tokens in UB as [4, 4, D]. */
template <int D, bool AccumMidSum = false, bool DirectRetainAll = false>
__simd_vf__ inline void AddH0D256Vf(__ubuf__ float* residual, __ubuf__ bfloat16_t* inSlice, __ubuf__ RmsWt* gammaSlice,
                                    __ubuf__ float* rho, __ubuf__ float* post, __ubuf__ bfloat16_t* output, int column,
                                    __ubuf__ float* midSums)
{
    using namespace AscendC;
    Reg::MaskReg full = Compute::MaskForCount(Compute::kRegFloatLanes);
    Reg::MaskReg all16 = Reg::CreateMask<T, Reg::MaskPattern::ALL>();
#pragma clang loop unroll(disable)
    for (uint16_t token = 0U; token < uint16_t(Worker); ++token) {
        Reg::RegTensor<float> rhoVec, post0, post1, post2, post3, midAccA, midAccB;
        Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(rhoVec, rho + token);
        Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(post0, post + token * 4U + 0U);
        Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(post1, post + token * 4U + 1U);
        Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(post2, post + token * 4U + 2U);
        Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(post3, post + token * 4U + 3U);
        if constexpr (AccumMidSum) {
            Reg::Duplicate(midAccA, 0.0f, full);
            Reg::Duplicate(midAccB, 0.0f, full);
        }
        constexpr uint32_t OutHeadStride = kAddH0OutHeadStride<D, DirectRetainAll>;
        __ubuf__ bfloat16_t* outToken = nullptr;
        if constexpr (DirectRetainAll) {
            outToken = output + static_cast<uint32_t>(token) * 4U * static_cast<uint32_t>(D) + column * 512U;
        } else {
            outToken = output + static_cast<uint32_t>(token) * 2048U;
        }
        AddH0TokenSlice<OutHeadStride, AccumMidSum>(residual + static_cast<uint32_t>(token) * 2048U,
                                                    inSlice + static_cast<uint32_t>(token) * D, gammaSlice, outToken,
                                                    rhoVec, post0, post1, post2, post3, midAccA, midAccB, full, all16);
        if constexpr (AccumMidSum) {
            Reg::Add(midAccA, midAccA, midAccB, full);
            Reg::RegTensor<float> colSum;
            Reg::Reduce<Reg::ReduceType::SUM>(colSum, midAccA, full);
            Reg::Store<float>(midSums + static_cast<uint32_t>(column) * 8U + static_cast<uint32_t>(token), colSum, 1U);
        }
    }
}

template <int D, bool AccumMidSum = false, bool DirectRetainAll = false>
MEGA_MHC_ARCH35_DEVICE void AddH0D256(__ubuf__ float* residual, __ubuf__ bfloat16_t* input, __ubuf__ float* gamma,
                                      __ubuf__ float* rho, __ubuf__ float* post, __ubuf__ bfloat16_t* output,
                                      int column, __ubuf__ float* midSums = nullptr)
{
    static_assert(D % 512 == 0, "Post requires complete D512 panels");
    __ubuf__ bfloat16_t* inSlice = input + column * 512;
    __ubuf__ RmsWt* gammaSlice = reinterpret_cast<__ubuf__ RmsWt*>(gamma) + column * 512;
    asc_vf_call<AddH0D256Vf<D, AccumMidSum, DirectRetainAll>>(residual, inSlice, gammaSlice, rho, post, output, column,
                                                              midSums);
}

/** Finalize 4 tokens' Mid rstd from partial squared sums accumulated inside Front AddH0D256. */
template <int D>
__simd_vf__ inline void FinalizeMidRstdVf(__ubuf__ float* midSums, __ubuf__ float* rstdOut, float eps)
{
    constexpr int K = 4 * D;
    constexpr uint16_t kCols = static_cast<uint16_t>(D / 512);
    using namespace AscendC;
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    Reg::MaskReg p4 = Compute::MaskForCount(4U);
    Reg::RegTensor<float> hi, lo, x, t, v, err, tmp, inv, kVec, ones;
    Reg::Duplicate(hi, 0.0f, p4);
    Reg::Duplicate(lo, 0.0f, p4);
    for (uint16_t c = 0U; c < kCols; ++c) {
        Reg::LoadAlign(x, midSums + static_cast<uint32_t>(c) * 8U);
        Reg::Add(t, hi, x, p4);
        Reg::Sub(v, t, hi, p4);
        Reg::Sub(tmp, t, v, p4);
        Reg::Sub(err, hi, tmp, p4);
        Reg::Sub(tmp, x, v, p4);
        Reg::Add(err, err, tmp, p4);
        hi = t;
        Reg::Add(lo, lo, err, p4);
    }
    Reg::MaskReg finiteCorrection;
    Reg::Abs(tmp, lo, p4);
    Reg::CompareScalar<float, CMPMODE::LE>(finiteCorrection, tmp, FLT_MAX, p4);
    Reg::Add(inv, hi, lo, finiteCorrection);
    Reg::Select(inv, inv, hi, finiteCorrection);
    Reg::Duplicate(kVec, static_cast<float>(K), p4);
    Reg::Div(inv, inv, kVec, p4);
    Reg::Adds(inv, inv, eps, p4);
    Reg::Sqrt(inv, inv, p4);
    Reg::Duplicate(ones, 1.0f, p4);
    Reg::Div(inv, ones, inv, p4);
    Reg::StoreAlign(rstdOut, inv, p4);
}

template <int D>
MEGA_MHC_ARCH35_DEVICE void FinalizeMidRstd(__ubuf__ float* midSums, __ubuf__ float* rstdOut, float eps)
{
    asc_vf_call<FinalizeMidRstdVf<D>>(midSums, rstdOut, eps);
}

/** Fill a D-element UB weight vector with 1.0 (used once when rms_norm_0_weight is absent). */
template <int D>
__simd_vf__ inline void FillOnesVf(__ubuf__ float* dst)
{
    using namespace AscendC;
    Reg::MaskReg full = Compute::MaskForCount(Compute::kRegFloatLanes);
    Reg::RegTensor<float> ones;
    Reg::Duplicate(ones, 1.0f, full);
    for (uint16_t j = 0U; j < uint16_t(D / 64); ++j) {
        if constexpr (IsSameType<RmsWt, float>::value) {
            Reg::StoreAlign(dst + j * 64U, ones, full);
        } else {
            Reg::RegTensor<RmsWt> rounded;
            Reg::Cast<RmsWt, float, Compute::kCastFloatToInput>(rounded, ones, full);
            Reg::StoreAlign<RmsWt, Reg::StoreDist::DIST_PACK_B32>(reinterpret_cast<__ubuf__ RmsWt*>(dst) + j * 64U,
                                                                  rounded, full);
        }
    }
}

template <int D>
MEGA_MHC_ARCH35_DEVICE void FillOnes(__ubuf__ float* dst)
{
    asc_vf_call<FillOnesVf<D>>(dst);
}

/** Fill 4 FP32 rho slots with 1.0f when RMSNorm0 is skipped (identity scale in AddH0D256). */
__simd_vf__ inline void FillRhoOnesVf(__ubuf__ float* rho)
{
    using namespace AscendC;
    Reg::MaskReg p4 = Compute::MaskForCount(4U);
    Reg::RegTensor<float> ones;
    Reg::Duplicate(ones, 1.0f, p4);
    Reg::StoreAlign(rho, ones, p4);
}

MEGA_MHC_ARCH35_DEVICE void FillRhoOnes(__ubuf__ float* rho)
{
    asc_vf_call<FillRhoOnesVf>(rho);
}

/** Post uses a 4x4 block per token. Readout uses one row per token and masks the short final wave. */
template <bool Readout>
__simd_vf__ inline void PackFrontCoefficientsVf(__ubuf__ float* raw, __ubuf__ T* output, uint32_t rows)
{
    using namespace AscendC;
    Reg::MaskReg full = Compute::MaskForCount(Compute::kRegFloatLanes);
    Reg::MaskReg valid, active;
    Reg::RegTensor<float> upper, lower, value, restored;
    Reg::RegTensor<T> rounded;
    Reg::RegTensor<int32_t> signedLanes;
    Reg::RegTensor<uint32_t> mask3, mask15, pos, row, token, head, col, colToken, index, limit;
    Reg::Duplicate(upper, Compute::kBf16MaxFinite, full);
    Reg::Duplicate(lower, -Compute::kBf16MaxFinite, full);
    Reg::Arange(signedLanes, 0);
    auto& lanes = reinterpret_cast<Reg::RegTensor<uint32_t>&>(signedLanes);
    Reg::Duplicate(mask3, 3U, full);
    Reg::Duplicate(mask15, 15U, full);
    if constexpr (Readout) {
        Reg::Duplicate(limit, rows, full);
    }
#pragma clang loop unroll(disable)
    for (uint16_t block = 0U; block < 4U; ++block) {
        Reg::Adds(pos, lanes, static_cast<uint32_t>(block) * 64U, full);
        Reg::ShiftRights(row, pos, int16_t(4), full);
        Reg::And(col, pos, mask15, full);
        Reg::ShiftRights(colToken, col, int16_t(2), full);
        if constexpr (Readout) {
            Reg::Compare<uint32_t, CMPMODE::EQ>(valid, colToken, row, full);
            Reg::Compare<uint32_t, CMPMODE::LT>(active, row, limit, full);
            Reg::MaskAnd(valid, active, valid, full);
            Reg::Gather(value, raw, col, valid);
        } else {
            Reg::ShiftRights(token, row, int16_t(2), full);
            Reg::Compare<uint32_t, CMPMODE::EQ>(valid, colToken, token, full);
            Reg::And(head, row, mask3, full);
            Reg::ShiftLefts(index, col, int16_t(2), full);
            Reg::Add(index, index, head, full);
            Reg::Gather(value, raw, index, valid);
        }
        auto* plane = output + block * 64U;
        Compute::CastBf16HighPart(rounded, value, upper, lower, full);
        Reg::StoreAlign<T, Reg::StoreDist::DIST_PACK_B32>(plane, rounded, full);
        Reg::Cast<float, T, Compute::kCastInputToFloat>(restored, rounded, full);
        Reg::Sub(value, value, restored, full);
        Reg::Cast<T, float, Compute::kCastFloatToInput>(rounded, value, full);
        Reg::StoreAlign<T, Reg::StoreDist::DIST_PACK_B32>(plane + 256U, rounded, full);
        Reg::Cast<float, T, Compute::kCastInputToFloat>(restored, rounded, full);
        Reg::Sub(value, value, restored, full);
        Reg::Cast<T, float, Compute::kCastFloatToInput>(rounded, value, full);
        Reg::StoreAlign<T, Reg::StoreDist::DIST_PACK_B32>(plane + 512U, rounded, full);
    }
}

template <bool Readout>
MEGA_MHC_ARCH35_DEVICE void PackFrontCoefficients(__ubuf__ float* raw, __ubuf__ T* output, uint32_t rows)
{
    asc_vf_call<PackFrontCoefficientsVf<Readout>>(raw, output, rows);
}

/** y = RMSNorm1(BF16(sum_n(pre_n * x2_n))). Both passes use the same BF16-rounded HIn. */
template <int D>
__simd_vf__ inline void RoundReadoutRmsVf(__ubuf__ float* x, __ubuf__ T* dst, __ubuf__ float* gamma, float eps)
{
    using namespace AscendC;
    Reg::MaskReg full = Compute::MaskForCount(Compute::kRegFloatLanes);
    Reg::RegTensor<float> a, b, r0, r1, sum, inv, scale;
    Reg::RegTensor<T> h0, h1, out;
    auto& p0 = reinterpret_cast<Reg::RegTensor<float>&>(h0);
    auto& p1 = reinterpret_cast<Reg::RegTensor<float>&>(h1);
    Reg::Duplicate(a, 0.0f, full);
    Reg::Duplicate(b, 0.0f, full);
    for (uint16_t i = 0; i < static_cast<uint16_t>(D / 128); ++i) {
        auto* input = x + i * 128U;
        Reg::LoadAlign(r0, input);
        Reg::LoadAlign(r1, input + 64U);
        Reg::Cast<T, float, kCastFloatToOdd>(h0, r0, full);
        Reg::Cast<T, float, kCastFloatToOdd>(h1, r1, full);
        Reg::MulAddDst(a, p0, p0, full);
        Reg::MulAddDst(b, p1, p1, full);
    }
    Reg::Add(a, a, b, full);
    Reg::Reduce<Reg::ReduceType::SUM>(sum, a, full);
    Compute::InverseRmsFromSumRegister(sum, 1.0f / D, eps, sum);
    Reg::Duplicate(inv, sum, full);
    auto* gammaPtr = reinterpret_cast<__ubuf__ RmsWt*>(gamma);
    for (uint16_t i = 0; i < static_cast<uint16_t>(D / 64); ++i) {
        const uint32_t offset = i * 64U;
        Reg::LoadAlign(r0, x + offset);
        Compute::LoadActivation<RmsWt>(scale, gammaPtr + offset, full);
        Reg::Cast<T, float, kCastFloatToOdd>(h0, r0, full);
        Reg::Mul(r1, p0, inv, full);
        Reg::Mul(r1, r1, scale, full);
        Reg::Cast<T, float, Compute::kCastFloatToInput>(out, r1, full);
        Reg::StoreAlign<T, Reg::StoreDist::DIST_PACK_B32>(dst + offset, out, full);
    }
}

template <int D>
MEGA_MHC_ARCH35_DEVICE void RoundReadoutRms(__ubuf__ float* x, __ubuf__ T* dst, __ubuf__ float* gamma, float eps)
{
    asc_vf_call<RoundReadoutRmsVf<D>>(x, dst, gamma, eps);
}

/** Finalize one token's RMS0 inverse scalar and write it to UB. */
template <int D, bool Refine>
__simd_callee__ inline void FinishRms0Token(AscendC::Reg::RegTensor<float>& accA, AscendC::Reg::RegTensor<float>& accB,
                                            __ubuf__ float* dstRho, AscendC::Reg::RegTensor<float>& ones, float normEps,
                                            AscendC::Reg::MaskReg& full, AscendC::Reg::MaskReg& one)
{
    using namespace AscendC;
    Reg::RegTensor<float> partial;
    Reg::RegTensor<float> inverse;
    partial = ReduceSquarePair(accA, accB, full);
    if constexpr (Refine) {
        // Refine before the BF16 x1 rounding boundary: y += y * (1 - mean*y*y) / 2.
        Reg::RegTensor<float> mean, divisor, product, error, neg, halfInv, corrected;
        Reg::MaskReg finite;
        Reg::Duplicate(divisor, static_cast<float>(D), one);
        Reg::Div(mean, partial, divisor, one);
        Reg::Adds(mean, mean, normEps, one);
        inverse = InverseRoot(mean, ones, one);
        Reg::Mul(product, mean, inverse, one);
        Reg::Muls(neg, inverse, -1.0f, one);
        Reg::Adds(error, ones, 0.0f, one);
        Reg::MulAddDst(error, product, neg, one);
        Reg::Muls(halfInv, inverse, 0.5f, one);
        Reg::Adds(corrected, inverse, 0.0f, one);
        Reg::MulAddDst(corrected, error, halfInv, one);
        Reg::CompareScalar<float, CMPMODE::LE>(finite, mean, FLT_MAX, one);
        Reg::Select(inverse, corrected, inverse, finite);
    } else {
        Reg::Muls(inverse, partial, 1.0f / D, one);
        Reg::Adds(inverse, inverse, normEps, one);
        inverse = InverseRoot(inverse, ones, one);
    }
    Reg::Store<float>(dstRho, inverse, 1U);
}

/** Compute rsqrt(mean(x^2) + eps) over D per token. */
template <int D, bool Refine>
__simd_vf__ inline void Rms0Vf(__ubuf__ T* input, __ubuf__ float* rho, float normEps)
{
    using namespace AscendC;
    Reg::MaskReg full = Compute::MaskForCount(Compute::kRegFloatLanes);
    Reg::MaskReg all16 = Reg::CreateMask<T, Reg::MaskPattern::ALL>();
    Reg::MaskReg one = Compute::MaskForCount(1U);
    Reg::RegTensor<float> sl0, sh0, sl1, sh1, sl2, sh2, sl3, sh3;
    Reg::Duplicate(sl0, 0.0f, full);
    Reg::Duplicate(sh0, 0.0f, full);
    Reg::Duplicate(sl1, 0.0f, full);
    Reg::Duplicate(sh1, 0.0f, full);
    Reg::Duplicate(sl2, 0.0f, full);
    Reg::Duplicate(sh2, 0.0f, full);
    Reg::Duplicate(sl3, 0.0f, full);
    Reg::Duplicate(sh3, 0.0f, full);
    for (uint16_t j = 0U; j < uint16_t(D / 128); ++j) {
        const uint32_t c = static_cast<uint32_t>(j) * 128U;
        Reg::RegTensor<T> x0, x1, x2, x3;
        Reg::LoadAlign(x0, input + 0U * D + c);
        Reg::LoadAlign(x1, input + 1U * D + c);
        Reg::LoadAlign(x2, input + 2U * D + c);
        Reg::LoadAlign(x3, input + 3U * D + c);
        Reg::RegTensor<float> f0a, f0b, f1a, f1b, f2a, f2b, f3a, f3b;
        UnpackBf16PairToFloat(f0a, f0b, x0, all16);
        UnpackBf16PairToFloat(f1a, f1b, x1, all16);
        UnpackBf16PairToFloat(f2a, f2b, x2, all16);
        UnpackBf16PairToFloat(f3a, f3b, x3, all16);
        Reg::MulAddDst(sl0, f0a, f0a, full);
        Reg::MulAddDst(sh0, f0b, f0b, full);
        Reg::MulAddDst(sl1, f1a, f1a, full);
        Reg::MulAddDst(sh1, f1b, f1b, full);
        Reg::MulAddDst(sl2, f2a, f2a, full);
        Reg::MulAddDst(sh2, f2b, f2b, full);
        Reg::MulAddDst(sl3, f3a, f3a, full);
        Reg::MulAddDst(sh3, f3b, f3b, full);
    }
    Reg::RegTensor<float> ones;
    Reg::Duplicate(ones, 1.0f, one);
    FinishRms0Token<D, Refine>(sl0, sh0, rho + 0U, ones, normEps, full, one);
    FinishRms0Token<D, Refine>(sl1, sh1, rho + 1U, ones, normEps, full, one);
    FinishRms0Token<D, Refine>(sl2, sh2, rho + 2U, ones, normEps, full, one);
    FinishRms0Token<D, Refine>(sl3, sh3, rho + 3U, ones, normEps, full, one);
}

template <int D, bool Refine>
MEGA_MHC_ARCH35_DEVICE void Rms0(__ubuf__ T* input, __ubuf__ float* rho, float normEps)
{
    asc_vf_call<Rms0Vf<D, Refine>>(input, rho, normEps);
}

/** Store [hi, 256 * (phi - hi)] in one 48-column NZ tile. */
__simd_vf__ inline void PackPhiHf32Vf(__ubuf__ float* src, __ubuf__ T* dst, uint16_t width)
{
    using namespace AscendC;
    Reg::MaskReg full = Compute::MaskForCount(Compute::kRegFloatLanes);
    Reg::RegTensor<float> upper;
    Reg::RegTensor<float> lower;
    Reg::RegTensor<float> zeroFloat;
    Reg::Duplicate(upper, Compute::kBf16MaxFinite, full);
    Reg::Duplicate(lower, -Compute::kBf16MaxFinite, full);
    Reg::Duplicate(zeroFloat, 0.0f, full);
    Reg::MaskReg all16 = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
    Reg::RegTensor<int16_t> signedLanes;
    Reg::Arange(signedLanes, int16_t(0));
    auto& lanes = reinterpret_cast<Reg::RegTensor<uint16_t>&>(signedLanes);
    Reg::RegTensor<uint16_t> zero, one, mask15, parity, k, k16, block;
    Reg::MaskReg even;
    Reg::Duplicate(zero, uint16_t(0), all16);
    Reg::Duplicate(one, uint16_t(1), all16);
    Reg::Duplicate(mask15, uint16_t(15), all16);
    Reg::And(parity, lanes, one, all16);
    Reg::Compare<uint16_t, CMPMODE::EQ>(even, parity, zero, all16);
    Reg::ShiftRights(k, lanes, int16_t(1), all16);
    Reg::And(k16, k, mask15, all16);
    Reg::ShiftRights(block, k, int16_t(4), all16);
    Reg::RegTensor<uint16_t> block512, block256, idx48;
    Reg::ShiftLefts(block512, block, int16_t(9), all16);
    Reg::ShiftLefts(block256, block, int16_t(8), all16);
    Reg::Add(idx48, block512, block256, all16);
    Reg::Add(idx48, idx48, k16, all16);
#pragma clang loop unroll(disable)
    for (uint16_t side = 0U; side < static_cast<uint16_t>(width / 64U); ++side) {
#pragma clang loop unroll(disable)
        for (uint16_t row = 0U; row < 24U; ++row) {
            Reg::RegTensor<float> value;
            Reg::RegTensor<bfloat16_t> hi, mid;
            Reg::LoadAlign(value, src + row * width + side * 64U);
            SplitFp32PhiIntoTwoBf16(hi, mid, value, upper, lower, zeroFloat, full);
            Reg::Scatter(dst + side * 3072U + row * 16U, hi, idx48, even);
            Reg::Scatter(dst + side * 3072U + (row + 24U) * 16U, mid, idx48, even);
        }
    }
}

MEGA_MHC_ARCH35_DEVICE void PackPhiHf32(__ubuf__ float* src, __ubuf__ T* dst, uint16_t width = 128U)
{
    asc_vf_call<PackPhiHf32Vf>(src, dst, width);
}

/** Split FP32 phi values into three sequential BF16 residual planes [hi, mid, low]. */
__simd_callee__ inline void SplitPhiPlanes(AscendC::Reg::RegTensor<float>& value, AscendC::Reg::RegTensor<float>& upper,
                                           AscendC::Reg::RegTensor<float>& lower,
                                           AscendC::Reg::RegTensor<bfloat16_t>& hi,
                                           AscendC::Reg::RegTensor<bfloat16_t>& mid,
                                           AscendC::Reg::RegTensor<bfloat16_t>& low, AscendC::Reg::MaskReg& full)
{
    using namespace AscendC;
    Reg::RegTensor<float> restored;
    Compute::CastBf16HighPart(hi, value, upper, lower, full);
    Reg::Cast<float, bfloat16_t, Compute::kCastInputToFloat>(restored, hi, full);
    Reg::Sub(value, value, restored, full);
    Reg::Cast<bfloat16_t, float, Compute::kCastFloatToInput>(mid, value, full);
    Reg::Cast<float, bfloat16_t, Compute::kCastInputToFloat>(restored, mid, full);
    Reg::Sub(value, value, restored, full);
    Reg::Cast<bfloat16_t, float, Compute::kCastFloatToInput>(low, value, full);
}

template <bool CONTIGUOUS_NZ>
constexpr uint16_t kPhiOnlineSideStride = CONTIGUOUS_NZ ? 5120U : 4096U;

/** Decompose online FP32 phi[24, 128] -> 128 x 72 (or contiguous 128 x 80) BF16 L1 fractal layout in UB. */
template <bool CONTIGUOUS_NZ = false>
__simd_vf__ inline void PackPhiOnlineVf(__ubuf__ float* src, __ubuf__ T* dst)
{
    using namespace AscendC;
    Reg::MaskReg full = Compute::MaskForCount(Compute::kRegFloatLanes);
    Reg::RegTensor<float> upper, lower;
    Reg::Duplicate(upper, Compute::kBf16MaxFinite, full);
    Reg::Duplicate(lower, -Compute::kBf16MaxFinite, full);
    Reg::MaskReg all16 = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
    Reg::RegTensor<int16_t> signedLanes;
    Reg::Arange(signedLanes, int16_t(0));
    auto& lanes = reinterpret_cast<Reg::RegTensor<uint16_t>&>(signedLanes);
    Reg::RegTensor<uint16_t> zero, one, mask15, parity, k, k16, block, fullIdx, halfIdx;
    Reg::MaskReg even;
    Reg::Duplicate(zero, uint16_t(0), all16);
    Reg::Duplicate(one, uint16_t(1), all16);
    Reg::Duplicate(mask15, uint16_t(15), all16);
    Reg::And(parity, lanes, one, all16);
    Reg::Compare<uint16_t, CMPMODE::EQ>(even, parity, zero, all16);
    Reg::ShiftRights(k, lanes, int16_t(1), all16);
    Reg::And(k16, k, mask15, all16);
    Reg::ShiftRights(block, k, int16_t(4), all16);
    constexpr uint16_t SideStride = kPhiOnlineSideStride<CONTIGUOUS_NZ>;
    Reg::ShiftLefts(fullIdx, block, int16_t(10), all16);
    if constexpr (CONTIGUOUS_NZ) {
        Reg::ShiftLefts(halfIdx, block, int16_t(8), all16);
        Reg::Add(fullIdx, fullIdx, halfIdx, all16);
    }
    Reg::Add(fullIdx, fullIdx, k16, all16);
    Reg::ShiftLefts(halfIdx, block, int16_t(7), all16);
    Reg::Add(halfIdx, halfIdx, k16, all16);
    if constexpr (CONTIGUOUS_NZ) {
        for (uint16_t blk = 0U; blk < 8U; ++blk) {
            Reg::StoreAlign(reinterpret_cast<__ubuf__ uint16_t*>(dst + blk * 1280U + 72U * 16U), zero, all16);
        }
    } else {
        Reg::StoreAlign(reinterpret_cast<__ubuf__ uint16_t*>(dst + 128U * 72U), zero, all16);
    }
#pragma clang loop unroll(disable)
    for (uint16_t side = 0U; side < 2U; ++side) {
#pragma clang loop unroll(disable)
        for (uint16_t row = 0U; row < 16U; ++row) {
            Reg::RegTensor<float> value;
            Reg::RegTensor<bfloat16_t> hi, mid, low;
            Reg::LoadAlign(value, src + row * 128U + side * 64U);
            SplitPhiPlanes(value, upper, lower, hi, mid, low, full);
            Reg::Scatter(dst + side * SideStride + row * 16U, hi, fullIdx, even);
            Reg::Scatter(dst + side * SideStride + (row + 24U) * 16U, mid, fullIdx, even);
            Reg::Scatter(dst + side * SideStride + (row + 48U) * 16U, low, fullIdx, even);
        }
    }
#pragma clang loop unroll(disable)
    for (uint16_t side = 0U; side < 2U; ++side) {
#pragma clang loop unroll(disable)
        for (uint16_t row = 0U; row < 8U; ++row) {
            Reg::RegTensor<float> value;
            Reg::RegTensor<bfloat16_t> hi, mid, low;
            Reg::LoadAlign(value, src + (row + 16U) * 128U + side * 64U);
            SplitPhiPlanes(value, upper, lower, hi, mid, low, full);
            Reg::Scatter(dst + side * SideStride + (row + 16U) * 16U, hi, fullIdx, even);
            Reg::Scatter(dst + side * SideStride + (row + 40U) * 16U, mid, fullIdx, even);
            if constexpr (CONTIGUOUS_NZ) {
                Reg::Scatter(dst + side * SideStride + (row + 64U) * 16U, low, fullIdx, even);
            } else {
                Reg::Scatter(dst + 8192U + side * 512U + row * 16U, low, halfIdx, even);
            }
        }
    }
}

template <bool CONTIGUOUS_NZ = false>
MEGA_MHC_ARCH35_DEVICE void PackPhiOnline(__ubuf__ float* src, __ubuf__ T* dst)
{
    asc_vf_call<PackPhiOnlineVf<CONTIGUOUS_NZ>>(src, dst);
}

template <bool CONTIGUOUS_NZ = false>
MEGA_MHC_ARCH35_DEVICE void PackPhi3Bf16(__ubuf__ float* src, __ubuf__ T* dst)
{
    PackPhiOnline<CONTIGUOUS_NZ>(src, dst);
}

/** Dispatch 2-part HF32 or 3-part 3BF16 online Phi packing. */
template <bool TWO_PARTS, bool CONTIGUOUS_NZ = false>
MEGA_MHC_ARCH35_DEVICE void PackProjectionPhi(__ubuf__ float* src, __ubuf__ T* dst)
{
    if constexpr (TWO_PARTS) {
        PackPhiHf32(src, dst);
    } else {
        PackPhiOnline<CONTIGUOUS_NZ>(src, dst);
    }
}

/** Scatter offline packed BF16 phi[3, 24, 128] directly into 128 x 72 L1 fractal layout in UB. */
__simd_vf__ inline void PackPhiPrePackedVf(__ubuf__ T* plane0, __ubuf__ T* plane1, __ubuf__ T* plane2, __ubuf__ T* dst)
{
    using namespace AscendC;
    Reg::MaskReg p16 = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
    Reg::RegTensor<int16_t> signedLanes;
    Reg::Arange(signedLanes, int16_t(0));
    auto& lanes = reinterpret_cast<Reg::RegTensor<uint16_t>&>(signedLanes);
    Reg::RegTensor<uint16_t> zero, mask15, k16, block, full128, half128;
    Reg::Duplicate(zero, uint16_t(0), p16);
    Reg::Duplicate(mask15, uint16_t(15), p16);
    Reg::And(k16, lanes, mask15, p16);
    Reg::ShiftRights(block, lanes, int16_t(4), p16);
    Reg::ShiftLefts(full128, block, int16_t(10), p16);
    Reg::Add(full128, full128, k16, p16);
    Reg::ShiftLefts(half128, block, int16_t(7), p16);
    Reg::Add(half128, half128, k16, p16);
    Reg::StoreAlign(reinterpret_cast<__ubuf__ uint16_t*>(dst + 128U * 72U), zero, p16);
#pragma clang loop unroll(disable)
    for (uint16_t row = 0U; row < 16U; ++row) {
        Reg::RegTensor<T> hi, mid, low;
        Reg::LoadAlign(hi, plane0 + row * 128U);
        Reg::Scatter(dst + row * 16U, hi, full128, p16);
        Reg::LoadAlign(mid, plane1 + row * 128U);
        Reg::Scatter(dst + (row + 24U) * 16U, mid, full128, p16);
        Reg::LoadAlign(low, plane2 + row * 128U);
        Reg::Scatter(dst + (row + 48U) * 16U, low, full128, p16);
    }
#pragma clang loop unroll(disable)
    for (uint16_t row = 0U; row < 8U; ++row) {
        Reg::RegTensor<T> hi, mid, low;
        Reg::LoadAlign(hi, plane0 + (row + 16U) * 128U);
        Reg::Scatter(dst + (row + 16U) * 16U, hi, full128, p16);
        Reg::LoadAlign(mid, plane1 + (row + 16U) * 128U);
        Reg::Scatter(dst + (row + 40U) * 16U, mid, full128, p16);
        Reg::LoadAlign(low, plane2 + (row + 16U) * 128U);
        Reg::Scatter(dst + 8192U + row * 16U, low, half128, p16);
    }
}

MEGA_MHC_ARCH35_DEVICE void PackPhiPrePacked(__ubuf__ T* plane0, __ubuf__ T* plane1, __ubuf__ T* plane2,
                                             __ubuf__ T* dst)
{
    asc_vf_call<PackPhiPrePackedVf>(plane0, plane1, plane2, dst);
}

MEGA_MHC_ARCH35_DEVICE void PackPrePackedPhi(__ubuf__ T* plane0, __ubuf__ T* plane1, __ubuf__ T* plane2,
                                             __ubuf__ T* dst)
{
    PackPhiPrePacked(plane0, plane1, plane2, dst);
}

/** Expand three FP32 scales into pre/post/res lanes: [a0*4, a1*4, a2*16]. */
__simd_vf__ inline void PrepareAffineVf(__ubuf__ float* aff)
{
    using namespace AscendC;
    Reg::MaskReg valid = Compute::MaskForCount(24U);
    Reg::MaskReg pre, post;
    Reg::RegTensor<int32_t> lanes, c4, c8;
    Reg::RegTensor<float> a0, a1, a2, value;
    Reg::Arange(lanes, 0);
    Reg::Duplicate(c4, 4, valid);
    Reg::Duplicate(c8, 8, valid);
    Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(a0, aff + 96U + 0U);
    Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(a1, aff + 96U + 1U);
    Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(a2, aff + 96U + 2U);
    Reg::Compare<int32_t, CMPMODE::LT>(pre, lanes, c4, valid);
    Reg::Compare<int32_t, CMPMODE::LT>(post, lanes, c8, valid);
    Reg::Select(value, a1, a2, post);
    Reg::Select(value, a0, value, pre);
    Reg::StoreAlign(aff, value, valid);
}

MEGA_MHC_ARCH35_DEVICE void PrepareAffine(__ubuf__ float* aff)
{
    asc_vf_call<PrepareAffineVf>(aff);
}

/** Copy one rounded Post token's four contiguous D512 head blocks to ND in UB. */
template <int D>
__simd_vf__ inline void RetainPostTokenVf(__ubuf__ T* src, __ubuf__ T* dst)
{
    using namespace AscendC;
    Reg::MaskReg mask = Reg::CreateMask<T, Reg::MaskPattern::ALL>();
    Reg::RegTensor<T> block;
    for (uint16_t head = 0U; head < 4U; ++head) {
        for (uint16_t j = 0U; j < 4U; ++j) {
            const uint16_t lane = j * uint16_t(128);
            Reg::LoadAlign(block, src + head * 512U + lane);
            Reg::StoreAlign(dst + head * D + lane, block, mask);
        }
    }
}

template <int D>
MEGA_MHC_ARCH35_DEVICE void RetainPostToken(__ubuf__ T* src, __ubuf__ T* dstBase, int column)
{
    asc_vf_call<RetainPostTokenVf<D>>(src, dstBase + column * 512);
}

template <bool PhiPrePacked, bool TwoParts>
constexpr bool kUnscaleCompactPartials = PhiPrePacked || TwoParts;

/** Sum 2-part or 3-part BF16 projection components (unscaling packed/2-part mid by 2^-8 and packed low by 2^-16)
 * and extract Gram diagonal. */
template <bool PhiPrePacked = false, bool TwoParts = true>
__simd_vf__ inline void CompactPartialsVf(__ubuf__ float* src, __ubuf__ float* dst, int sub, uint16_t panels)
{
    constexpr int cols = ProjectionShape<TwoParts>::Stride;
    using namespace AscendC;
    Reg::MaskReg p = Compute::MaskForCount(Compute::kRegFloatLanes);
    Reg::RegTensor<int32_t> signedLanes;
    Reg::Arange(signedLanes, 0);
    auto& lanes = reinterpret_cast<Reg::RegTensor<uint32_t>&>(signedLanes);
    Reg::RegTensor<uint32_t> mask31, c24, c25, column, row, rowOffset, hIndex, mIndex, lIndex, diagonalBase, a, b;
    Reg::Duplicate(mask31, 31U, p);
    Reg::Duplicate(c24, 24U, p);
    Reg::Duplicate(c25, 25U, p);
    Reg::And(column, lanes, mask31, p);
    Reg::ShiftRights(row, lanes, int16_t(5), p);
    Reg::ShiftLefts(a, row, int16_t(6), p);
    if constexpr (TwoParts) {
        Reg::ShiftLefts(rowOffset, row, int16_t(6), p);
    } else {
        Reg::ShiftLefts(b, row, int16_t(5), p);
        Reg::Add(rowOffset, a, b, p);
    }
    Reg::Add(hIndex, rowOffset, column, p);
    Reg::Adds(mIndex, hIndex, 24U, p);
    Reg::Adds(lIndex, hIndex, 48U, p);
    Reg::Add(diagonalBase, rowOffset, row, p);
    Reg::Adds(diagonalBase, diagonalBase, static_cast<uint32_t>(ProjectionShape<TwoParts>::Columns + sub * 8), p);
    Reg::MaskReg projection, valid;
    Reg::Compare<uint32_t, CMPMODE::LT>(projection, column, c24, p);
    Reg::Compare<uint32_t, CMPMODE::LT>(valid, column, c25, p);
    for (uint16_t pair = 0U; pair < uint16_t(panels * 4U); ++pair) {
        Reg::RegTensor<uint32_t> diagonal, firstIndex;
        Reg::Adds(diagonal, diagonalBase, static_cast<uint32_t>((pair % 4U) * 2U), p);
        Reg::Select(firstIndex, hIndex, diagonal, projection);
        Reg::RegTensor<float> h, m, l, sum, result;
        Reg::Gather(h, src + pair * 2U * cols, firstIndex, valid);
        Reg::Gather(m, src + pair * 2U * cols, mIndex, projection);
        if constexpr (!TwoParts) {
            Reg::Gather(l, src + pair * 2U * cols, lIndex, projection);
        }
        if constexpr (kUnscaleCompactPartials<PhiPrePacked, TwoParts>) {
            Reg::Muls(m, m, 1.0f / 256.0f, projection);
            if constexpr (!TwoParts) {
                Reg::Muls(l, l, 1.0f / 65536.0f, projection);
            }
        }
        Reg::Add(sum, h, m, projection);
        if constexpr (!TwoParts) {
            Reg::Add(sum, sum, l, projection);
        }
        Reg::Select(result, sum, h, projection);
        Reg::StoreAlign(dst + pair * 64U, result, valid);
    }
}

template <bool PhiPrePacked = false, bool TwoParts = true>
MEGA_MHC_ARCH35_DEVICE void CompactPartials(__ubuf__ float* src, __ubuf__ float* dst, int sub,
                                            uint16_t panels = Half / 8U)
{
    asc_vf_call<CompactPartialsVf<PhiPrePacked, TwoParts>>(src, dst, sub, panels);
}

template <bool TwoParts = true, bool PhiPrePacked = false>
MEGA_MHC_ARCH35_DEVICE void CombinePrePartials(__ubuf__ float* src, __ubuf__ float* dst, int sub,
                                               uint16_t panels = Half / 8U)
{
    CompactPartials<PhiPrePacked, TwoParts>(src, dst, sub, panels);
}

/** Reduce 16 K-split partials and compute Pre/Post/Res gates for 4 tokens in UB. */
template <int D>
__simd_vf__ inline void GatesImplVf(__ubuf__ float* in, __ubuf__ float* aff, __ubuf__ float* out,
                                    __ubuf__ float* lastGate, float mhcPreNormEps, float hcEps, float hcPostScale)
{
    constexpr int K = 4 * D;
    using namespace AscendC;
    Reg::MaskReg p24 = Compute::MaskForCount(24U);
    Reg::MaskReg p8 = Compute::MaskForCount(8U);
    Reg::MaskReg p4 = Compute::MaskForCount(4U);
    Reg::MaskReg full = Compute::MaskForCount(Compute::kRegFloatLanes);
    Reg::RegTensor<float> scale, bias;
    Reg::LoadAlign(scale, aff);
    Reg::LoadAlign(bias, aff + 64U);
    Reg::RegTensor<float> firstPair, secondPair;
    Reg::LoadAlign(firstPair, in);
    Reg::LoadAlign(secondPair, in + 64U);
#pragma clang loop unroll(disable)
    for (uint16_t k = 1U; k < uint16_t(Splits); ++k) {
        __ubuf__ float* split = in + k * Worker * 32U;
        Reg::RegTensor<float> first, second;
        Reg::LoadAlign(first, split);
        Reg::Add(firstPair, firstPair, first, full);
        Reg::LoadAlign(second, split + 64U);
        Reg::Add(secondPair, secondPair, second, full);
    }
    Reg::StoreAlign(in, firstPair, full);
    Reg::StoreAlign(in + 64U, secondPair, full);
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    Reg::RegTensor<float> retained, ones;
    Reg::Duplicate(retained, 0.0f, full);
    Reg::Duplicate(ones, 1.0f, full);
    Reg::RegTensor<int32_t> postIndex;
    Reg::Arange(postIndex, 28);
#pragma clang loop unroll(disable)
    for (uint16_t t = 0U; t < uint16_t(Worker); ++t) {
        Reg::RegTensor<float> s, g, rho, z, gate, result;
        Reg::LoadAlign(s, in + t * 32U);
        Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(g, in + t * 32U + 24U);
        Reg::Muls(rho, g, 1.0f / K, p24);
        Reg::Adds(rho, rho, mhcPreNormEps, p24);
        rho = InverseRoot(rho, ones, p24);
        z = ProjectionLogits(s, rho, scale, bias, p24);
        result = MergeGateLogits(gate, z, ExpNegative(z, p8), ones, p8, p4, hcEps, hcPostScale);
        Reg::StoreAlign(out + t * 64U, result, p24);
        retained = result;
        Reg::Scatter(out + t * 64U, gate, reinterpret_cast<Reg::RegTensor<uint32_t>&>(postIndex), p8);
    }
    Reg::StoreAlign(lastGate, retained, p4);
}

template <int D>
MEGA_MHC_ARCH35_DEVICE void GatesVf(__ubuf__ float* in, __ubuf__ float* aff, __ubuf__ float* out,
                                    __ubuf__ float* lastGate, float mhcPreNormEps, float hcEps, float hcPostScale)
{
    asc_vf_call<GatesImplVf<D>>(in, aff, out, lastGate, mhcPreNormEps, hcEps, hcPostScale);
}

/** Compute paired-token gates for one 64-lane register holding two 32-float token packets. */
template <int D>
__simd_callee__ inline void EmitPairedGates(AscendC::Reg::RegTensor<float>& part, __ubuf__ float* outPair,
                                            AscendC::Reg::RegTensor<float>& scale, AscendC::Reg::RegTensor<float>& bias,
                                            AscendC::Reg::RegTensor<float>& zero, AscendC::Reg::RegTensor<float>& ones,
                                            AscendC::Reg::RegTensor<uint32_t>& indexGram,
                                            AscendC::Reg::RegTensor<uint32_t>& indexOutput,
                                            AscendC::Reg::RegTensor<uint32_t>& indexGate, AscendC::Reg::MaskReg& valid,
                                            AscendC::Reg::MaskReg& sigmoidLanes, AscendC::Reg::MaskReg& preLanes,
                                            float mhcPreNormEps, float hcEps, float hcPostScale,
                                            AscendC::Reg::RegTensor<float>& result)
{
    using namespace AscendC;
    Reg::RegTensor<float> rho, z, sigmoid, gate;
    Reg::Gather(rho, part, indexGram);
    Reg::Muls(rho, rho, 1.0f / (4 * D), valid);
    Reg::Adds(rho, rho, mhcPreNormEps, valid);
    rho = InverseRoot(rho, ones, valid);
    z = ProjectionLogits(part, rho, scale, bias, valid);
    Reg::ExpSub(sigmoid, zero, z, sigmoidLanes);
    result = MergeGateLogits(gate, z, sigmoid, ones, sigmoidLanes, preLanes, hcEps, hcPostScale);
    Reg::Scatter(outPair, result, indexOutput, valid);
    Reg::Scatter(outPair, gate, indexGate, sigmoidLanes);
}

/** Reduce K in order for two tokens at a time. gate = partial * rsqrt(gram / (4D) + eps) * scale + bias. */
template <int D>
__simd_vf__ inline void GatesVfPairedImplVf(__ubuf__ float* in, __ubuf__ float* aff, __ubuf__ float* out,
                                            __ubuf__ float* lastGate, float mhcPreNormEps, float hcEps,
                                            float hcPostScale)
{
    using namespace AscendC;
    Reg::MaskReg full = Compute::MaskForCount(64U);
    Reg::MaskReg p4 = Compute::MaskForCount(4U);
    Reg::RegTensor<float> firstPair, secondPair, low, high;
    Reg::LoadAlign(firstPair, in);
    Reg::LoadAlign(secondPair, in + 64U);
#pragma clang loop unroll(disable)
    for (uint16_t k = 1U; k < uint16_t(Splits); ++k) {
        __ubuf__ float* split = in + k * Worker * 32U;
        Reg::LoadAlign(low, split);
        Reg::LoadAlign(high, split + 64U);
        Reg::Add(firstPair, firstPair, low, full);
        Reg::Add(secondPair, secondPair, high, full);
    }
    Reg::RegTensor<int32_t> signedLanes;
    Reg::Arange(signedLanes, 0);
    auto& lanes = reinterpret_cast<Reg::RegTensor<uint32_t>&>(signedLanes);
    Reg::RegTensor<uint32_t> mask31, column, row, indexGram, indexOutput, indexGate;
    Reg::Duplicate(mask31, 31U, full);
    Reg::And(column, lanes, mask31, full);
    Reg::Sub(row, lanes, column, full);
    Reg::Adds(indexGram, row, 24U, full);
    Reg::Add(indexOutput, lanes, row, full);
    Reg::Adds(indexGate, indexOutput, 28U, full);
    Reg::MaskReg valid, sigmoidLanes, preLanes;
    Reg::CompareScalar<uint32_t, CMPMODE::LT>(valid, column, 24U, full);
    Reg::CompareScalar<uint32_t, CMPMODE::LT>(sigmoidLanes, column, 8U, full);
    Reg::CompareScalar<uint32_t, CMPMODE::LT>(preLanes, column, 4U, full);

    Reg::RegTensor<float> scale, bias, zero, ones, pre, result;
    Reg::LoadAlign(low, aff);
    Reg::LoadAlign(high, aff + 64U);
    Reg::Gather(scale, low, column);
    Reg::Gather(bias, high, column);
    Reg::Duplicate(zero, 0.0f, full);
    Reg::Duplicate(ones, 1.0f, full);
    EmitPairedGates<D>(firstPair, out, scale, bias, zero, ones, indexGram, indexOutput, indexGate, valid, sigmoidLanes,
                       preLanes, mhcPreNormEps, hcEps, hcPostScale, result);
    EmitPairedGates<D>(secondPair, out + 128U, scale, bias, zero, ones, indexGram, indexOutput, indexGate, valid,
                       sigmoidLanes, preLanes, mhcPreNormEps, hcEps, hcPostScale, result);
    Reg::RegTensor<uint32_t> lastIndex;
    Reg::Adds(lastIndex, column, 32U, full);
    Reg::Gather(pre, result, lastIndex);
    Reg::StoreAlign(lastGate, pre, p4);
}

template <int D>
MEGA_MHC_ARCH35_DEVICE void GatesVfPaired(__ubuf__ float* in, __ubuf__ float* aff, __ubuf__ float* out,
                                          __ubuf__ float* lastGate, float mhcPreNormEps, float hcEps, float hcPostScale)
{
    asc_vf_call<GatesVfPairedImplVf<D>>(in, aff, out, lastGate, mhcPreNormEps, hcEps, hcPostScale);
}

/** In-place Sinkhorn normalization on the 4 tokens' 4x4 res matrices stored at gates + t*64 + 8. */
template <bool SCALE_FIRST_COLUMNS>
__simd_vf__ inline void Sinkhorn4TokensVf(__ubuf__ float* base, float eps, uint16_t lowIterations,
                                          uint16_t highIterations)
{
    constexpr uint16_t kHalfBlockIterations = 32768U;
    constexpr uint16_t kHalfBlockRepeats = 2U;
    using namespace AscendC;
    Reg::MaskReg full = Compute::MaskForCount(Compute::kRegFloatLanes);
    Reg::MaskReg mask = Compute::MaskForCount(Worker * 4U);
    Reg::RegTensor<uint32_t> lane, token, column, index, row1Index, row2Index, row3Index, columnMask;
    Reg::RegTensor<int32_t> shift;
    Reg::Arange(reinterpret_cast<Reg::RegTensor<int32_t>&>(lane), 0);
    Reg::Duplicate(shift, 2, full);
    Reg::Duplicate(columnMask, 3U, full);
    Reg::ShiftRight(token, lane, shift, full);
    Reg::And(column, lane, columnMask, full);
    Reg::Muls(index, token, 64U, full);
    Reg::Add(index, index, column, full);
    Reg::Adds(row1Index, index, 4U, full);
    Reg::Adds(row2Index, index, 8U, full);
    Reg::Adds(row3Index, index, 12U, full);
    Reg::RegTensor<float> row0, row1, row2, row3;
    Reg::Gather(row0, base, index, mask);
    Reg::Gather(row1, base, row1Index, mask);
    Reg::Gather(row2, base, row2Index, mask);
    Reg::Gather(row3, base, row3Index, mask);
    Compute::SinkhornSoftmaxRow(row0, eps, mask);
    Compute::SinkhornSoftmaxRow(row1, eps, mask);
    Compute::SinkhornSoftmaxRow(row2, eps, mask);
    Compute::SinkhornSoftmaxRow(row3, eps, mask);
    Compute::SinkhornNormalizeColumns<SCALE_FIRST_COLUMNS>(row0, row1, row2, row3, eps, mask);
    for (uint16_t iteration = 0U; iteration < lowIterations; ++iteration) {
        Compute::SinkhornStep(row0, row1, row2, row3, eps, mask);
    }
    for (uint16_t high = 0U; high < highIterations; ++high) {
        for (uint16_t half = 0U; half < kHalfBlockRepeats; ++half) {
            for (uint16_t step = 0U; step < kHalfBlockIterations; ++step) {
                Compute::SinkhornStep(row0, row1, row2, row3, eps, mask);
            }
        }
    }
    Reg::Scatter(base, row0, index, mask);
    Reg::Scatter(base, row1, row1Index, mask);
    Reg::Scatter(base, row2, row2Index, mask);
    Reg::Scatter(base, row3, row3Index, mask);
}

template <bool SCALE_FIRST_COLUMNS>
MEGA_MHC_ARCH35_DEVICE void Sinkhorn4TokensImpl(__ubuf__ float* gates, float eps, uint32_t iterations)
{
    if (iterations == 0U) {
        return;
    }
    const uint32_t iterationCount = iterations - 1U;
    const uint16_t lowIterations = static_cast<uint16_t>(iterationCount);
    const uint16_t highIterations = static_cast<uint16_t>(iterationCount >> 16);
    asc_vf_call<Sinkhorn4TokensVf<SCALE_FIRST_COLUMNS>>(gates + 8, eps, lowIterations, highIterations);
}

MEGA_MHC_ARCH35_DEVICE void Sinkhorn4Tokens(__ubuf__ float* gates, float eps, uint32_t iterations)
{
    if (eps > Compute::kSinkhornScaleThreshold) {
        Sinkhorn4TokensImpl<true>(gates, eps, iterations);
    } else {
        Sinkhorn4TokensImpl<false>(gates, eps, iterations);
    }
}

using Compute::NormalizePackedRows;

/** Broadcast rows in their original order so the column denominator stays ((a + b) + c) + d. */
__simd_callee__ inline void NormalizePackedColumns(Reg::RegTensor<float>& values, Reg::RegTensor<uint32_t>& i0,
                                                   Reg::RegTensor<uint32_t>& i1, Reg::RegTensor<uint32_t>& i2,
                                                   Reg::RegTensor<uint32_t>& i3, float eps, Reg::MaskReg& mask)
{
    Reg::RegTensor<float> r0;
    Reg::RegTensor<float> r1;
    Reg::RegTensor<float> r2;
    Reg::RegTensor<float> r3;
    Reg::Gather(r0, values, i0);
    Reg::Gather(r1, values, i1);
    Reg::Gather(r2, values, i2);
    Reg::Gather(r3, values, i3);
    Reg::Add(r0, r0, r1, mask);
    Reg::Add(r0, r0, r2, mask);
    Reg::Add(r0, r0, r3, mask);
    Reg::Adds(r0, r0, eps, mask);
    Reg::Div(values, values, r0, mask);
}

/** Each readout step covers 256 values and leaves the two sums live. */
template <int D>
__simd_callee__ inline void ReadoutChunk(__ubuf__ T* x, __ubuf__ T* out, uint16_t segment, Reg::RegTensor<float>& g0,
                                         Reg::RegTensor<float>& g1, Reg::RegTensor<float>& g2,
                                         Reg::RegTensor<float>& g3, Reg::RegTensor<float>& sEven,
                                         Reg::RegTensor<float>& sOdd, Reg::MaskReg& all16, Reg::MaskReg& full)
{
    using namespace AscendC;
#pragma clang loop unroll(disable)
    for (uint16_t j = 0U; j < 2U; ++j) {
        const uint32_t offset = static_cast<uint32_t>(segment) * 256U + static_cast<uint32_t>(j) * 128U;
        Reg::RegTensor<T> x0, x1, x2, x3, evenBf, oddBf, merged;
        Reg::RegTensor<float> e, o, te, to;
        Reg::LoadAlign(x0, x + offset);
        Reg::LoadAlign(x1, x + offset + 1U * D);
        Reg::LoadAlign(x2, x + offset + 2U * D);
        Reg::LoadAlign(x3, x + offset + 3U * D);
        UnpackBf16PairToFloat(e, o, x0, all16);
        Reg::Mul(e, e, g0, full);
        Reg::Mul(o, o, g0, full);
        UnpackBf16PairToFloat(te, to, x1, all16);
        Reg::MulAddDst(e, te, g1, full);
        Reg::MulAddDst(o, to, g1, full);
        UnpackBf16PairToFloat(te, to, x2, all16);
        Reg::MulAddDst(e, te, g2, full);
        Reg::MulAddDst(o, to, g2, full);
        UnpackBf16PairToFloat(te, to, x3, all16);
        Reg::MulAddDst(e, te, g3, full);
        Reg::MulAddDst(o, to, g3, full);
        Reg::Cast<T, float, Compute::kCastFloatToInput>(evenBf, e, full);
        Reg::Cast<T, float, kCastFloatToOdd>(oddBf, o, full);
        Reg::Or(reinterpret_cast<Reg::RegTensor<uint16_t>&>(merged),
                reinterpret_cast<Reg::RegTensor<uint16_t>&>(evenBf), reinterpret_cast<Reg::RegTensor<uint16_t>&>(oddBf),
                all16);
        Reg::StoreAlign(out + offset, merged, all16);
        // Re-accumulate rounded BF16 h_in; oddBf already holds exact FP32(BF16(o)).
        Reg::Cast<float, T, Compute::kCastInputToFloat>(te, evenBf, all16);
        auto& toRnd = reinterpret_cast<Reg::RegTensor<float>&>(oddBf);
        Reg::MulAddDst(sEven, te, te, full);
        Reg::MulAddDst(sOdd, toRnd, toRnd, full);
    }
}

/** Combine 4 heads of x2 with Pre gates, round h_in to BF16, and compute RMSNorm1 rstd. */
template <int D, bool Fuse = false>
__simd_vf__ inline void ReadoutImplVf(__ubuf__ T* x, __ubuf__ float* g, __ubuf__ T* out, __ubuf__ float* rho,
                                      float normEps, __ubuf__ float* base, uint16_t count, float eps)
{
    using namespace AscendC;
    Reg::MaskReg full = Compute::MaskForCount(Compute::kRegFloatLanes);
    Reg::MaskReg all16 = Reg::CreateMask<T, Reg::MaskPattern::ALL>();
    Reg::MaskReg one = Compute::MaskForCount(1U);
    Reg::RegTensor<float> g0, g1, g2, g3, sEven, sOdd;
    Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(g0, g + 0U);
    Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(g1, g + 1U);
    Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(g2, g + 2U);
    Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(g3, g + 3U);
    Reg::Duplicate(sEven, 0.0f, full);
    Reg::Duplicate(sOdd, 0.0f, full);
    if constexpr (Fuse) {
        static_assert(Worker * 16 == Compute::kRegFloatLanes);
        Reg::RegTensor<uint32_t> lane, index, token, col1, col2, i0, i1, i2, i3, temp;
        Reg::Arange(reinterpret_cast<Reg::RegTensor<int32_t>&>(lane), 0);
        Reg::Duplicate(temp, 1U, full);
        Reg::Xor(col1, lane, temp, full);
        Reg::Duplicate(temp, 2U, full);
        Reg::Xor(col2, lane, temp, full);
        Reg::Duplicate(temp, 0x33U, full);
        Reg::And(i0, lane, temp, full);
        Reg::Adds(i1, i0, 4U, full);
        Reg::Adds(i2, i0, 8U, full);
        Reg::Adds(i3, i0, 12U, full);
        Reg::Duplicate(temp, 0x30U, full);
        Reg::And(token, lane, temp, full);
        Reg::Muls(index, token, 3U, full);
        Reg::Add(index, index, lane, full);
        Reg::RegTensor<float> values;
        Reg::Gather(values, base, index, full);
        for (uint16_t segment = 0; segment < count; ++segment) {
            NormalizePackedRows(values, col1, col2, eps, full);
            ReadoutChunk<D>(x, out, segment, g0, g1, g2, g3, sEven, sOdd, all16, full);
            NormalizePackedColumns(values, i0, i1, i2, i3, eps, full);
        }
        Reg::Scatter(base, values, index, full);
    }
    uint16_t startSegment = 0U;
    if constexpr (Fuse) {
        startSegment = count;
    }
    for (uint16_t segment = startSegment; segment < uint16_t(D / 256); ++segment) {
        ReadoutChunk<D>(x, out, segment, g0, g1, g2, g3, sEven, sOdd, all16, full);
    }
    Reg::RegTensor<float> inverse, ones;
    auto partial = ReduceSquarePair(sEven, sOdd, full);
    Reg::Muls(inverse, partial, 1.0f / D, one);
    Reg::Adds(inverse, inverse, normEps, one);
    Reg::Sqrt(inverse, inverse, one);
    Reg::Duplicate(ones, 1.0f, one);
    Reg::Div(inverse, ones, inverse, one);
    Reg::Store<float>(rho, inverse, 1U);
}

template <int D, bool Fuse = false>
MEGA_MHC_ARCH35_DEVICE void ReadoutVf(__ubuf__ uint16_t* input, __ubuf__ float* g, __ubuf__ uint16_t* output,
                                      __ubuf__ float* rho, float normEps, __ubuf__ float* base = nullptr,
                                      uint16_t count = 0, float eps = 0.0f)
{
    static_assert(D % 256 == 0);
    asc_vf_call<ReadoutImplVf<D, Fuse>>(reinterpret_cast<__ubuf__ T*>(input), g, reinterpret_cast<__ubuf__ T*>(output),
                                        rho, normEps, base, count, eps);
}

/** Compute rsqrt(mean(FP32(x2)^2) + eps) over all 4 heads (K=4*D) of one packed token. */
template <int D>
__simd_vf__ inline void ReduceMidVf(__ubuf__ T* x2, __ubuf__ float* inverse, float eps)
{
    constexpr int K = 4 * D;
    using namespace AscendC;
    Reg::MaskReg full = Compute::MaskForCount(Compute::kRegFloatLanes);
    Reg::MaskReg one = Compute::MaskForCount(1U);
    Reg::RegTensor<float> sum0, sum1, sum2, sum3, partial, inv, ones;
    Reg::Duplicate(sum0, 0.0f, full);
    Reg::Duplicate(sum1, 0.0f, full);
    Reg::Duplicate(sum2, 0.0f, full);
    Reg::Duplicate(sum3, 0.0f, full);
    for (uint16_t i = 0U; i < uint16_t(K / 256); ++i) {
        const uint32_t base = static_cast<uint32_t>(i) * 256U;
        Reg::RegTensor<T> x0, x1, x2r, x3;
        Reg::RegTensor<float> f0, f1, f2, f3;
        Reg::LoadAlign<T, Reg::LoadDist::DIST_UNPACK_B16>(x0, x2 + base + 0U);
        Reg::LoadAlign<T, Reg::LoadDist::DIST_UNPACK_B16>(x1, x2 + base + 64U);
        Reg::LoadAlign<T, Reg::LoadDist::DIST_UNPACK_B16>(x2r, x2 + base + 128U);
        Reg::LoadAlign<T, Reg::LoadDist::DIST_UNPACK_B16>(x3, x2 + base + 192U);
        Reg::Cast<float, T, Compute::kCastInputToFloat>(f0, x0, full);
        Reg::Cast<float, T, Compute::kCastInputToFloat>(f1, x1, full);
        Reg::Cast<float, T, Compute::kCastInputToFloat>(f2, x2r, full);
        Reg::Cast<float, T, Compute::kCastInputToFloat>(f3, x3, full);
        AccumulateFourSquares(sum0, sum1, sum2, sum3, f0, f1, f2, f3, full);
    }
    sum0 = FoldFourSquares(sum0, sum1, sum2, sum3, full);
    Reg::Reduce<Reg::ReduceType::SUM>(partial, sum0, full);
    Reg::RegTensor<float> kVec;
    Reg::Duplicate(kVec, static_cast<float>(K), one);
    Reg::Div(inv, partial, kVec, one);
    Reg::Adds(inv, inv, eps, one);
    Reg::Sqrt(inv, inv, one);
    Reg::Duplicate(ones, 1.0f, one);
    Reg::Div(inv, ones, inv, one);
    Reg::Store<float>(inverse, inv, 1U);
}

template <int D>
MEGA_MHC_ARCH35_DEVICE void ReduceMid(__ubuf__ T* x2, __ubuf__ float* inverse, float eps)
{
    asc_vf_call<ReduceMidVf<D>>(x2, inverse, eps);
}

/** Apply BF16((FP32(buf) * inverse) * gamma) across 256-elem 4-way unpacked streams for selected heads in UB. */
template <int D, int Heads>
__simd_vf__ inline void ApplyMidIntoVf(__ubuf__ T* buf, __ubuf__ float* gamma, __ubuf__ float* inverse,
                                       __ubuf__ T* output)
{
    static_assert(D % 256 == 0);
    constexpr uint16_t kBlocks = static_cast<uint16_t>(Heads * (D / 256));
    using namespace AscendC;
    Reg::MaskReg full = Compute::MaskForCount(Compute::kRegFloatLanes);
    Reg::RegTensor<float> rho;
    Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(rho, inverse);
    for (uint16_t i = 0U; i < kBlocks; ++i) {
        const uint32_t off = static_cast<uint32_t>(i) * 256U;
        __ubuf__ T* xBlock = buf + off;
        __ubuf__ T* yBlock = output + off;
        auto* gBlock = reinterpret_cast<__ubuf__ RmsWt*>(gamma) + off;
        Reg::RegTensor<T> v0, v1, v2, v3, o0, o1, o2, o3;
        Reg::RegTensor<float> f0, f1, f2, f3, g0, g1, g2, g3;
        Reg::LoadAlign<T, Reg::LoadDist::DIST_UNPACK_B16>(v0, xBlock + 0U);
        Reg::LoadAlign<T, Reg::LoadDist::DIST_UNPACK_B16>(v1, xBlock + 64U);
        Reg::LoadAlign<T, Reg::LoadDist::DIST_UNPACK_B16>(v2, xBlock + 128U);
        Reg::LoadAlign<T, Reg::LoadDist::DIST_UNPACK_B16>(v3, xBlock + 192U);
        Compute::LoadActivation<RmsWt>(g0, gBlock + 0U, full);
        Compute::LoadActivation<RmsWt>(g1, gBlock + 64U, full);
        Compute::LoadActivation<RmsWt>(g2, gBlock + 128U, full);
        Compute::LoadActivation<RmsWt>(g3, gBlock + 192U, full);
        Reg::Cast<float, T, Compute::kCastInputToFloat>(f0, v0, full);
        Reg::Cast<float, T, Compute::kCastInputToFloat>(f1, v1, full);
        Reg::Cast<float, T, Compute::kCastInputToFloat>(f2, v2, full);
        Reg::Cast<float, T, Compute::kCastInputToFloat>(f3, v3, full);
        Reg::Mul(f0, f0, rho, full);
        Reg::Mul(f1, f1, rho, full);
        Reg::Mul(f2, f2, rho, full);
        Reg::Mul(f3, f3, rho, full);
        Reg::Mul(f0, f0, g0, full);
        Reg::Mul(f1, f1, g1, full);
        Reg::Mul(f2, f2, g2, full);
        Reg::Mul(f3, f3, g3, full);
        Reg::Cast<T, float, Compute::kCastFloatToInput>(o0, f0, full);
        Reg::Cast<T, float, Compute::kCastFloatToInput>(o1, f1, full);
        Reg::Cast<T, float, Compute::kCastFloatToInput>(o2, f2, full);
        Reg::Cast<T, float, Compute::kCastFloatToInput>(o3, f3, full);
        Reg::StoreAlign<T, Reg::StoreDist::DIST_PACK_B32>(yBlock + 0U, o0, full);
        Reg::StoreAlign<T, Reg::StoreDist::DIST_PACK_B32>(yBlock + 64U, o1, full);
        Reg::StoreAlign<T, Reg::StoreDist::DIST_PACK_B32>(yBlock + 128U, o2, full);
        Reg::StoreAlign<T, Reg::StoreDist::DIST_PACK_B32>(yBlock + 192U, o3, full);
    }
}

template <int D, int Heads>
MEGA_MHC_ARCH35_DEVICE void ApplyMidInto(__ubuf__ T* buf, __ubuf__ float* gamma, __ubuf__ float* inverse,
                                         __ubuf__ T* output)
{
    asc_vf_call<ApplyMidIntoVf<D, Heads>>(buf, gamma, inverse, output);
}

template <int D, int Heads>
MEGA_MHC_ARCH35_DEVICE void ApplyMid(__ubuf__ T* buf, __ubuf__ float* gamma, __ubuf__ float* inverse)
{
    ApplyMidInto<D, Heads>(buf, gamma, inverse, buf);
}

/** Apply final RMSNorm1 scale to rounded BF16 h_in in UB. */
template <int D>
MEGA_MHC_ARCH35_DEVICE void NormalizeReadout(__ubuf__ uint16_t* output, __ubuf__ float* gamma, __ubuf__ float* rho)
{
    ApplyMid<D, 1>(reinterpret_cast<__ubuf__ T*>(output), gamma, rho);
}

} // namespace MegaMhc::Compute::Fused256

#endif // OPS_TRANSFORMER_MHC_MEGA_MHC_ARCH35_COMPUTE_FUSED256_COMPUTE_H
