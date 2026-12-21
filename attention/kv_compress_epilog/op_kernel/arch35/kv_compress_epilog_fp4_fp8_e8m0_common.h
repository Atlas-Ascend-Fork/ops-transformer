/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef KV_COMPRESS_EPILOG_FP4_FP8_E8M0_COMMON_H
#define KV_COMPRESS_EPILOG_FP4_FP8_E8M0_COMMON_H

#include "kernel_operator.h"

namespace KvCompressEpilogMx {
using namespace AscendC;
constexpr int64_t BLOCK_SIZE = 32;
constexpr uint32_t DOUBLE_BUFFER_NUM = 2;
constexpr int64_t SLOTS_PER_ROW = 8;
constexpr uint16_t FP32_REG_ELEM_NUM = 64;
constexpr uint16_t BF16_REG_ELEM_NUM = 128;
constexpr uint16_t GROUP32_VALUES_PER_LOOP = 2 * BF16_REG_ELEM_NUM;
constexpr uint16_t GROUP_SIZE_32 = 32;
constexpr uint16_t BF16_ABS_MASK = 0x7fffU; // 0b0111_1111_1111_1111, clear the BF16 sign bit.

// FP32 exponent field occupies bits [30:23].
constexpr int16_t FP32_EXPONENT_SHIFT = 23;
constexpr uint32_t FP32_EXPONENT_MASK = 0x7f800000U; // 0b0111_1111_1000_0000_0000_0000_0000_0000
// Subtract the scale bits from (254 << 23) to form the reciprocal power of two.
constexpr uint32_t INVERSE_EXPONENT_BASE = 0x7f000000U; // 0b0111_1111_0000_0000_0000_0000_0000_0000

// Add to |amax| bits before masking. The mantissa carry rounds up above the format's maximum significand.
// E2M1 (6):     0x3fffff - (2 << 23)  = 0b1111_1111_0011_1111_1111_1111_1111_1111
constexpr uint32_t E2M1_EXPONENT_OFFSET = 0xff3fffffU;
// E4M3 (448):   0x1fffff - (8 << 23)  = 0b1111_1100_0001_1111_1111_1111_1111_1111
constexpr uint32_t E4M3_EXPONENT_OFFSET = 0xfc1fffffU;
// E5M2 (57344): 0x1fffff - (15 << 23) = 0b1111_1000_1001_1111_1111_1111_1111_1111
constexpr uint32_t E5M2_EXPONENT_OFFSET = 0xf89fffffU;

// Lower bounds applied before scale calculation, with their FP32 bit patterns.
constexpr float MXFP4_MIN_AMAX = 0x1.8p-124f; // 0b0000_0001_1100_0000_0000_0000_0000_0000
constexpr float MXFP8_MIN_AMAX = 1.0e-4f;     // 0b0011_1000_1101_0001_1011_0111_0001_0111

constexpr Reg::CastTrait castTraitBf16ToFp32Even = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                                    Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
constexpr Reg::CastTrait castTraitBf16ToFp32Odd = {Reg::RegLayout::ONE, Reg::SatMode::UNKNOWN,
                                                   Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
// FP32 to BF16 and FP8 use the same rounding and saturation modes.
constexpr Reg::CastTrait castTraitFp32RintNoSat = {Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT,
                                                   Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
constexpr Reg::CastTrait castTraitFp32ToFp8Part1 = {Reg::RegLayout::ONE, Reg::SatMode::NO_SAT,
                                                    Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
constexpr Reg::CastTrait castTraitFp32ToFp8Part2 = {Reg::RegLayout::TWO, Reg::SatMode::NO_SAT,
                                                    Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
constexpr Reg::CastTrait castTraitFp32ToFp8Part3 = {Reg::RegLayout::THREE, Reg::SatMode::NO_SAT,
                                                    Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
constexpr Reg::CastTrait castTraitBf16ToFp4 = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING,
                                               RoundMode::CAST_RINT};

template <typename T>
__aicore__ inline int64_t RoundUp(int64_t num)
{
    constexpr int64_t elemNum = BLOCK_SIZE / sizeof(T);
    return (num + elemNum - 1) / elemNum * elemNum;
}

template <typename T>
__aicore__ inline void CopyIn(const GlobalTensor<T>& inputGm, const LocalTensor<T>& inputTensor, const int64_t nBurst,
                              const int64_t copyLen, int64_t srcStride = 0)
{
    constexpr int64_t elemBytes = sizeof(T);
    DataCopyExtParams dataCopyParams{static_cast<uint16_t>(nBurst), static_cast<uint32_t>(copyLen * elemBytes),
                                     srcStride * elemBytes, 0, 0};
    DataCopyPad(inputTensor, inputGm, dataCopyParams, DataCopyPadExtParams<T>{false, 0, 0, 0});
}

template <typename T, PaddingMode mode = PaddingMode::Normal>
__aicore__ inline void CopyOut(const LocalTensor<T>& outputTensor, const GlobalTensor<T>& outputGm,
                               const int64_t nBurst, const int64_t copyLen, int64_t dstStride = 0)
{
    constexpr int64_t elemBytes = sizeof(T);
    DataCopyExtParams dataCopyParams{static_cast<uint16_t>(nBurst), static_cast<uint32_t>(copyLen * elemBytes), 0,
                                     dstStride * elemBytes, 0};
    DataCopyPad<T, mode>(outputGm, outputTensor, dataCopyParams);
}

__simd_vf__ inline void ComputeGroup32AmaxVf(__ubuf__ uint16_t* xLocalAddr, __ubuf__ float* amaxAddr, uint16_t rows,
                                             uint32_t curColNum, uint32_t scaleStride)
{
    using namespace AscendC::Reg;
    MaskReg all = CreateMask<uint16_t, MaskPattern::ALL>();
    uint32_t count = GROUP32_VALUES_PER_LOOP / GROUP_SIZE_32;
    MaskReg amaxMask = UpdateMask<uint32_t>(count);
    RegTensor<uint16_t> absMask, zeros;
    Duplicate(absMask, BF16_ABS_MASK, all);
    Duplicate(zeros, static_cast<uint16_t>(0), all);
    for (uint16_t row = 0; row < rows; ++row) {
        for (uint16_t col = 0; col < curColNum; col += GROUP32_VALUES_PER_LOOP) {
            // Padding groups from the final pair of registers are never written to cache.
            RegTensor<uint16_t> even, odd, maxima, dense, unused;
            LoadAlign<uint16_t, LoadDist::DIST_DINTLV_B16>(even, odd, xLocalAddr + row * curColNum + col);
            And(even, even, absMask, all);
            And(odd, odd, absMask, all);
            Max(even, even, odd, all);
            ReduceDataBlock<ReduceType::MAX>(maxima, even, all);
            Interleave(dense, unused, zeros, maxima);
            StoreAlign(amaxAddr + row * scaleStride + col / GROUP_SIZE_32, reinterpret_cast<RegTensor<float>&>(dense),
                       amaxMask);
        }
    }
}

template <typename QuantType>
__simd_vf__ inline void ComputeGroup32InvScaleVf(__ubuf__ float* amaxAddr, __ubuf__ bfloat16_t* inverseScaleAddr,
                                                 __ubuf__ uint8_t* scaleAddr, uint16_t rows, uint32_t scaleStride,
                                                 uint32_t cacheRowBytes, uint32_t scaleColNum)
{
    using namespace AscendC::Reg;
    MaskReg all = CreateMask<float, MaskPattern::ALL>();
    constexpr bool isFp4 = IsSameType<QuantType, fp4x2_e2m1_t>::value;
    constexpr bool isE5m2 = IsSameType<QuantType, fp8_e5m2_t>::value;
    constexpr uint32_t exponentOffset =
        isFp4 ? E2M1_EXPONENT_OFFSET : (isE5m2 ? E5M2_EXPONENT_OFFSET : E4M3_EXPONENT_OFFSET);
    constexpr float minAmax = isFp4 ? MXFP4_MIN_AMAX : MXFP8_MIN_AMAX;
    RegTensor<uint32_t> mask, offset, base;
    Duplicate(mask, FP32_EXPONENT_MASK, all);
    Duplicate(offset, exponentOffset, all);
    Duplicate(base, INVERSE_EXPONENT_BASE, all);
    for (uint16_t row = 0; row < rows; ++row) {
        for (uint16_t g = 0; g < scaleStride; g += FP32_REG_ELEM_NUM) {
            RegTensor<float> value;
            RegTensor<uint32_t> bits, inverse;
            RegTensor<uint16_t> halfScale;
            RegTensor<uint8_t> byteScale;
            RegTensor<bfloat16_t> inverseBf16;
            LoadAlign(value, amaxAddr + row * scaleStride + g);
            Maxs(value, value, minAmax, all);
            Add(bits, reinterpret_cast<RegTensor<uint32_t>&>(value), offset, all);
            And(bits, bits, mask, all);
            Sub(inverse, base, bits, all);
            ShiftRights(bits, bits, FP32_EXPONENT_SHIFT, all);
            Pack(halfScale, bits);
            Pack(byteScale, halfScale);
            uint32_t scaleCount = scaleColNum - g > FP32_REG_ELEM_NUM ? FP32_REG_ELEM_NUM : scaleColNum - g;
            MaskReg scaleMask = UpdateMask<uint8_t>(scaleCount);
            StoreAlign(scaleAddr + row * cacheRowBytes + g, byteScale, scaleMask);
            Cast<bfloat16_t, float, castTraitFp32RintNoSat>(inverseBf16, reinterpret_cast<RegTensor<float>&>(inverse),
                                                            all);
            StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(inverseScaleAddr + row * scaleStride + g, inverseBf16,
                                                             all);
        }
    }
}

} // namespace KvCompressEpilogMx
#endif
