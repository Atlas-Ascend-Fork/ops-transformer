/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GBSA_ARCH92_FP8_SOFTMAX_HPP
#define GBSA_ARCH92_FP8_SOFTMAX_HPP

#include "kernel_operator.h"

namespace NpuArch::Epilogue::Block {

constexpr float FP8_P_QUANT_SCALE = 448.0f;
constexpr uint32_t FP8_P_STORE_COL_COUNT = 128U;

// Convert even and odd FP32 lanes back to a single contiguous 128-byte P vector.
static __simd_callee__ inline void PackInterleavedFp8P(AscendC::Reg::RegTensor<fp8_e4m3fn_t>& packed,
                                                       AscendC::Reg::RegTensor<float>& even,
                                                       AscendC::Reg::RegTensor<float>& odd)
{
    using namespace AscendC::Reg;
    static constexpr CastTrait castEven = {RegLayout::ZERO, SatMode::SAT, MaskMergeMode::ZEROING,
                                           AscendC::RoundMode::CAST_RINT};
    static constexpr CastTrait castOdd = {RegLayout::TWO, SatMode::SAT, MaskMergeMode::ZEROING,
                                          AscendC::RoundMode::CAST_RINT};
    RegTensor<fp8_e4m3fn_t> evenBytes, oddBytes, interleaved, unused;
    MaskReg full = CreateMask<float, MaskPattern::ALL>();
    MaskReg bytes = CreateMask<uint8_t, MaskPattern::ALL>();
    Cast<fp8_e4m3fn_t, float, castEven>(evenBytes, even, full);
    Cast<fp8_e4m3fn_t, float, castOdd>(oddBytes, odd, full);
    Or(reinterpret_cast<RegTensor<uint8_t>&>(interleaved), reinterpret_cast<RegTensor<uint8_t>&>(evenBytes),
       reinterpret_cast<RegTensor<uint8_t>&>(oddBytes), bytes);
    DeInterleave(packed, unused, interleaved, interleaved);
}

// Keep the normalization statistics in FP32. Only the P operand sent to
// PV is scaled and quantized, with zeroes in the padded FP8 P columns.
template <bool IsFirstKvSTile, bool Aligned, class ElementOutput>
static __simd_vf__ inline void ComputePAndUpdateSumFP8Impl(__ubuf__ ElementOutput* pUb, __ubuf__ float* sUb,
                                                           __ubuf__ float* gmUb, __ubuf__ float* glUb,
                                                           __ubuf__ float* dmUb, uint16_t m, uint32_t n,
                                                           uint32_t blockStride, uint16_t s2BaseSize,
                                                           uint32_t paddedColumns)
{
    using namespace AscendC::Reg;
    constexpr uint32_t FLOAT_VECTOR_SIZE = FP8_P_STORE_COL_COUNT / 2U;
    constexpr uint32_t ELE_NUM_PER_C0 = 32U;
    constexpr static CastTrait castTraitZeroRint = {RegLayout::ZERO, SatMode::SAT, MaskMergeMode::ZEROING,
                                                    AscendC::RoundMode::CAST_RINT};
    RegTensor<float> sVreg;
    RegTensor<float> pVreg0;
    RegTensor<float> pVreg1;
    RegTensor<float> zeroVreg;
    RegTensor<float> sumVreg;
    RegTensor<float> llVreg;
    RegTensor<float> hmVreg;
    RegTensor<float> dmVreg;
    RegTensor<float> glVreg;
    RegTensor<ElementOutput> quantizedVreg0;
    RegTensor<ElementOutput> quantizedVreg1;
    RegTensor<ElementOutput> packedVreg;
    RegTensor<ElementOutput> packedTmpVreg;
    UnalignReg glUreg;
    MaskReg full = CreateMask<float, MaskPattern::ALL>();
    MaskReg storeMask;
    if constexpr (Aligned) {
        // Two FP32 vectors pack into only half of a byte vector.
        uint32_t storedColumns = FP8_P_STORE_COL_COUNT;
        storeMask = UpdateMask<uint8_t>(storedColumns);
    } else {
        Duplicate(zeroVreg, 0.0f);
    }
    const uint16_t columnLoops = (n + FP8_P_STORE_COL_COUNT - 1U) / FP8_P_STORE_COL_COUNT;
    for (uint16_t i = 0; i < m; ++i) {
        LoadAlign<float, LoadDist::DIST_BRC_B32>(hmVreg, gmUb + i);
        Duplicate(sumVreg, 0.0f);
        for (uint16_t j = 0; j < columnLoops; ++j) {
            const uint32_t columnOffset = j * FP8_P_STORE_COL_COUNT;
            if constexpr (Aligned) {
                LoadAlign(sVreg, sUb + i * s2BaseSize + columnOffset);
                FusedExpSub(pVreg0, sVreg, hmVreg, full);
                LoadAlign(sVreg, sUb + i * s2BaseSize + columnOffset + FLOAT_VECTOR_SIZE);
                FusedExpSub(pVreg1, sVreg, hmVreg, full);
            } else {
                const uint32_t remaining = n - columnOffset;
                uint32_t firstColumns = remaining < FLOAT_VECTOR_SIZE ? remaining : FLOAT_VECTOR_SIZE;
                uint32_t secondColumns = remaining > FLOAT_VECTOR_SIZE ? remaining - FLOAT_VECTOR_SIZE : 0U;
                secondColumns = secondColumns < FLOAT_VECTOR_SIZE ? secondColumns : FLOAT_VECTOR_SIZE;
                uint32_t storedColumns = paddedColumns - columnOffset;
                storedColumns = storedColumns < FP8_P_STORE_COL_COUNT ? storedColumns : FP8_P_STORE_COL_COUNT;
                MaskReg firstMask = UpdateMask<float>(firstColumns);
                MaskReg secondMask = UpdateMask<float>(secondColumns);
                storeMask = UpdateMask<uint8_t>(storedColumns);

                LoadAlign(sVreg, sUb + i * s2BaseSize + columnOffset);
                FusedExpSub(pVreg0, sVreg, hmVreg, firstMask);
                Select(pVreg0, pVreg0, zeroVreg, firstMask);
                Duplicate(pVreg1, 0.0f);
                if (remaining > FLOAT_VECTOR_SIZE) {
                    LoadAlign(sVreg, sUb + i * s2BaseSize + columnOffset + FLOAT_VECTOR_SIZE);
                    FusedExpSub(pVreg1, sVreg, hmVreg, secondMask);
                    Select(pVreg1, pVreg1, zeroVreg, secondMask);
                }
            }
            Add(sumVreg, sumVreg, pVreg0, full);
            Add(sumVreg, sumVreg, pVreg1, full);
            Muls(pVreg0, pVreg0, FP8_P_QUANT_SCALE, full);
            Muls(pVreg1, pVreg1, FP8_P_QUANT_SCALE, full);
            Cast<ElementOutput, float, castTraitZeroRint>(quantizedVreg0, pVreg0, full);
            Cast<ElementOutput, float, castTraitZeroRint>(quantizedVreg1, pVreg1, full);
            // FP32 registers hold consecutive columns. Compact their
            // 32-bit cast slots to 16-bit slots, then to contiguous bytes.
            DeInterleave((RegTensor<uint16_t>&)packedVreg, (RegTensor<uint16_t>&)packedTmpVreg,
                         (RegTensor<uint16_t>&)quantizedVreg0, (RegTensor<uint16_t>&)quantizedVreg1);
            DeInterleave(quantizedVreg0, quantizedVreg1, packedVreg, packedVreg);
            StoreAlign<ElementOutput, DataCopyMode::DATA_BLOCK_COPY>(
                pUb + i * ELE_NUM_PER_C0 + columnOffset * blockStride, quantizedVreg0, blockStride, storeMask);
        }
        ReduceSum(llVreg, sumVreg, full);
        if constexpr (IsFirstKvSTile) {
            StoreUnAlign<float, PostLiteral::POST_MODE_UPDATE>(glUb, llVreg, glUreg, 1);
        } else {
            LoadAlign<float, LoadDist::DIST_BRC_B32>(dmVreg, dmUb + i);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(glVreg, glUb);
            Mul(glVreg, glVreg, dmVreg, full);
            Add(glVreg, glVreg, llVreg, full);
            StoreUnAlign<float, PostLiteral::POST_MODE_UPDATE>(glUb, glVreg, glUreg, 1);
        }
    }
    vstas(glUreg, glUb, 0, POST_UPDATE);
}

template <bool IsFirstKvSTile, class ElementOutput>
static __aicore__ inline void ComputePAndUpdateSumFP8(__ubuf__ ElementOutput* pUb, __ubuf__ float* sUb,
                                                      __ubuf__ float* gmUb, __ubuf__ float* glUb, __ubuf__ float* dmUb,
                                                      uint16_t m, uint32_t n, uint32_t blockStride, uint16_t s2BaseSize,
                                                      uint32_t paddedColumns)
{
    if (n % FP8_P_STORE_COL_COUNT == 0U) {
        ComputePAndUpdateSumFP8Impl<IsFirstKvSTile, true>(pUb, sUb, gmUb, glUb, dmUb, m, n, blockStride, s2BaseSize,
                                                          paddedColumns);
    } else {
        ComputePAndUpdateSumFP8Impl<IsFirstKvSTile, false>(pUb, sUb, gmUb, glUb, dmUb, m, n, blockStride, s2BaseSize,
                                                           paddedColumns);
    }
}

} // namespace NpuArch::Epilogue::Block

#endif // GBSA_ARCH92_FP8_SOFTMAX_HPP
