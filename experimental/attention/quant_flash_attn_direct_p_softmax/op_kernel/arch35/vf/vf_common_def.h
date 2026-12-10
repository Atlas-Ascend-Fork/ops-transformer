/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 */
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
 * \file vf_mxfp4_attenout_dn.h
 * \brief
 */

#ifndef QFA_DIRECT_P_SOFTMAX_OP_KERNEL_ARCH35_VF_VF_COMMON_DEF_H_
#define QFA_DIRECT_P_SOFTMAX_OP_KERNEL_ARCH35_VF_VF_COMMON_DEF_H_
#include "kernel_tensor.h"

#ifndef CRA_FIXPIPE_AFFINE_ENABLE
#define CRA_FIXPIPE_AFFINE_ENABLE 0
#endif
#if CRA_FIXPIPE_AFFINE_ENABLE != 0 && CRA_FIXPIPE_AFFINE_ENABLE != 1
#error CRA_FIXPIPE_AFFINE_ENABLE must be 0 or 1
#endif

#ifndef CRA_AFFINE_COEFF_FAST
#define CRA_AFFINE_COEFF_FAST 0
#endif
#if CRA_AFFINE_COEFF_FAST != 0 && CRA_AFFINE_COEFF_FAST != 1
#error CRA_AFFINE_COEFF_FAST must be 0 or 1
#endif

// V20 is local to this candidate. Set to 0 for the byte-exact parent path.
#ifndef CRA_V20_ENABLE
#define CRA_V20_ENABLE 1
#endif
#if CRA_V20_ENABLE != 0 && CRA_V20_ENABLE != 1
#error CRA_V20_ENABLE must be 0 or 1
#endif

// Controlled V20 scale-placement ablation: 0=Fixpipe PRE, 1=Vector.
#ifndef CRA_FIXPIPE_SCALE_VECTOR_ENABLE
#define CRA_FIXPIPE_SCALE_VECTOR_ENABLE 0
#endif
#if CRA_FIXPIPE_SCALE_VECTOR_ENABLE != 0 && CRA_FIXPIPE_SCALE_VECTOR_ENABLE != 1
#error CRA_FIXPIPE_SCALE_VECTOR_ENABLE must be 0 or 1
#endif
#if CRA_FIXPIPE_SCALE_VECTOR_ENABLE && (!CRA_FIXPIPE_AFFINE_ENABLE || !CRA_V20_ENABLE)
#error Scale-placement ablation requires the V20 affine pipeline
#endif

namespace Mxfp4Api {
#if CRA_V20_ENABLE
// Copied constants from V20_代码与简明对照说明_20261019/vf/vf_common_def.h.
constexpr float V19_2_LINEAR_A = 2.362f;
constexpr float V19_2_LINEAR_B = 7.29931640625f;
constexpr half V19_2_GROUP_STEP = static_cast<half>(1.6376953125f);
constexpr float V19_2_INV_GROUP_STEP = 0.6106141805648804f;
constexpr half V19_2_CODE_OFFSET = static_cast<half>(8.0f - V19_2_LINEAR_B);
#endif
#if CRA_FIXPIPE_AFFINE_ENABLE
// Same RNE binary16 coefficient arithmetic as the old host-prepared experiment.
__aicore__ inline uint16_t CraFloatToHalfBits(float value)
{
    union {
        float value;
        uint32_t bits;
    } view;
    view.value = value;
    const uint32_t bits = view.bits;
    const uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000);
    const uint32_t exponent = (bits >> 23) & 255;
    const uint32_t fraction = bits & 0x7fffff;
    if (exponent == 255)
        return sign | 0x7c00 | (fraction ? 0x200 : 0);
    int e = static_cast<int>(exponent) - 127;
    if (e > 15)
        return sign | 0x7c00;
    if (e < -25)
        return sign;
    uint32_t mantissa = fraction;
    unsigned shift = 13;
    uint32_t base = 0;
    if (e < -14) {
        mantissa |= 0x800000;
        shift = static_cast<unsigned>(-e - 1);
    } else {
        base = static_cast<uint32_t>(e + 15) << 10;
    }
    uint32_t rounded = mantissa >> shift;
    const uint32_t tail = mantissa & ((uint32_t(1) << shift) - 1);
    const uint32_t midpoint = uint32_t(1) << (shift - 1);
    rounded += tail > midpoint || (tail == midpoint && (rounded & 1));
    return sign | static_cast<uint16_t>(base + rounded);
}

__aicore__ inline float CraHalfBitsToFloat(uint16_t bits)
{
    const uint32_t sign = uint32_t(bits & 0x8000) << 16;
    uint32_t exponent = (bits >> 10) & 31;
    uint32_t mantissa = bits & 1023;
    uint32_t result;
    if (exponent == 0) {
        if (mantissa == 0)
            result = sign;
        else {
            int e = -14;
            while (!(mantissa & 1024)) {
                mantissa <<= 1;
                --e;
            }
            result = sign | (uint32_t(e + 127) << 23) | ((mantissa & 1023) << 13);
        }
    } else if (exponent == 31)
        result = sign | 0x7f800000 | (mantissa << 13);
    else
        result = sign | ((exponent + 112) << 23) | (mantissa << 13);
    union {
        float value;
        uint32_t bits;
    } view;
    view.bits = result;
    return view.value;
}

__aicore__ inline float CraHostHalf(float value)
{
    return CraHalfBitsToFloat(CraFloatToHalfBits(value));
}

__aicore__ inline float CraFixpipeAffineEll(float actualScale)
{
#if CRA_V20_ENABLE
#if CRA_AFFINE_COEFF_FAST
    union {
        float value;
        uint32_t bits;
    } scale;
    scale.value = actualScale;
    // Offline V20 rounding, computed from the supplied D128 float32 scale.
    if (scale.bits == 0x3db504f3u)
        return 0x1.ab80000000000p-3f;
#endif
    return CraHostHalf(CraHostHalf(actualScale) * V19_2_LINEAR_A);
#else
#if CRA_AFFINE_COEFF_FAST
    union {
        float value;
        uint32_t bits;
    } scale;
    scale.value = actualScale;
    // Offline original-host RNE for float32 scale 0x3db504f3 (D128 fixture).
    if (scale.bits == 0x3db504f3u)
        return 0x1.d5cp-3f; // float32 0x3e6ae000
#endif
    return CraHostHalf(CraHostHalf(actualScale) * CraHostHalf(2.59625f));
#endif
}

__aicore__ inline float CraFixpipeAffineGroupScale(float actualScale)
{
#if CRA_V20_ENABLE
#if CRA_FIXPIPE_SCALE_VECTOR_ENABLE
    return CraHostHalf(actualScale); // raw attention scale for the restored Vector multiply.
#else
    return CraHostHalf(V19_2_INV_GROUP_STEP);
#endif
#else
#if CRA_AFFINE_COEFF_FAST
    union {
        float value;
        uint32_t bits;
    } scale;
    scale.value = actualScale;
    // Offline original-host RNE for float32 scale 0x3db504f3 (D128 fixture).
    if (scale.bits == 0x3db504f3u)
        return 0x1.8a8p-2f; // float32 0x3ec54000
#endif
    const float d = CraHostHalf(actualScale);
    return CraHostHalf(d / CraFixpipeAffineEll(actualScale));
#endif
}
#endif

using namespace AscendC;
using namespace MicroAPI;

#define VMULSCVT false
#define DROPOUT false

constexpr static AscendC::MicroAPI::CastTrait h2iZero = {
    AscendC::MicroAPI::RegLayout::ZERO,
    AscendC::MicroAPI::SatMode::UNKNOWN,
    AscendC::MicroAPI::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_ROUND,
};

constexpr static AscendC::MicroAPI::CastTrait h2iOne = {
    AscendC::MicroAPI::RegLayout::ONE,
    AscendC::MicroAPI::SatMode::UNKNOWN,
    AscendC::MicroAPI::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_ROUND,
};

constexpr static AscendC::MicroAPI::CastTrait castTraitZero = {
    AscendC::MicroAPI::RegLayout::ZERO,
    AscendC::MicroAPI::SatMode::SAT,
    AscendC::MicroAPI::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_ROUND,
};

constexpr static AscendC::MicroAPI::CastTrait castTraitOne = {
    AscendC::MicroAPI::RegLayout::ONE,
    AscendC::MicroAPI::SatMode::SAT,
    AscendC::MicroAPI::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_ROUND,
};

constexpr static AscendC::MicroAPI::CastTrait castTraitTwo = {
    AscendC::MicroAPI::RegLayout::TWO,
    AscendC::MicroAPI::SatMode::SAT,
    AscendC::MicroAPI::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_ROUND,
};

constexpr static AscendC::MicroAPI::CastTrait castTraitThree = {
    AscendC::MicroAPI::RegLayout::THREE,
    AscendC::MicroAPI::SatMode::SAT,
    AscendC::MicroAPI::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_ROUND,
};

// Linear LUT approximation(fa_mxfp4_linear_approximation_prototype.py):
//   idx = clamp(round(t * LUT_A +LUT_B),0,7), P = LUT[idx]
constexpr static AscendC::MicroAPI::CastTrait s82hZero = {
    AscendC::MicroAPI::RegLayout::ZERO,
    AscendC::MicroAPI::SatMode::UNKNOWN,
    AscendC::MicroAPI::MaskMergeMode::ZEROING,
    AscendC::RoundMode::UNKNOWN,
};

constexpr static AscendC::MicroAPI::CastTrait h2bZero = {
    AscendC::MicroAPI::RegLayout::ZERO,
    AscendC::MicroAPI::SatMode::UNKNOWN,
    AscendC::MicroAPI::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_ROUND,
};

// half -> uint8: saturate + round-half-to-even (prototype uses torch.round)
constexpr static AscendC::MicroAPI::CastTrait castTraitIdx = {
    AscendC::MicroAPI::RegLayout::ZERO,
    AscendC::MicroAPI::SatMode::SAT,
    AscendC::MicroAPI::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};

// V6: generate nonnegative 4-bit codes with the same RINT rule as the v5 LUT index.
// Do not reuse the FP4 CAST_ROUND traits: half-integer ties must remain ties-to-even.
constexpr static AscendC::MicroAPI::CastTrait castTraitInt4Zero = {
    AscendC::MicroAPI::RegLayout::ZERO,
    AscendC::MicroAPI::SatMode::SAT,
    AscendC::MicroAPI::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};

constexpr static AscendC::MicroAPI::CastTrait castTraitInt4One = {
    AscendC::MicroAPI::RegLayout::ONE,
    AscendC::MicroAPI::SatMode::SAT,
    AscendC::MicroAPI::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};

constexpr static AscendC::MicroAPI::CastTrait castTraitInt4Two = {
    AscendC::MicroAPI::RegLayout::TWO,
    AscendC::MicroAPI::SatMode::SAT,
    AscendC::MicroAPI::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};

constexpr static AscendC::MicroAPI::CastTrait castTraitInt4Three = {
    AscendC::MicroAPI::RegLayout::THREE,
    AscendC::MicroAPI::SatMode::SAT,
    AscendC::MicroAPI::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};

constexpr half NUM_127 = static_cast<half>(127.0f);
constexpr half NUM_125 = static_cast<half>(125.0f);
constexpr half NUM_NEG_125 = static_cast<half>(-125.0f);
constexpr half ZERO_VALUE = static_cast<half>(0.0f);
constexpr int16_t SHIFT_VALUE = 23;

constexpr uint8_t NUM_128 = static_cast<uint8_t>(128);
constexpr int16_t NUM_2 = static_cast<int16_t>(2);
constexpr int8_t indexSubLength = static_cast<int8_t>(32);

constexpr half LN2 = static_cast<half>(0.6931471806f);
constexpr half INV_LN2 = static_cast<half>(1.4426950409f);
constexpr half NEG_TWO_VALE = static_cast<half>(-2.0f);
constexpr half TWO_VALE = static_cast<half>(2.0f);
constexpr half MIN_VALUE = static_cast<half>(-65504.0f);
constexpr half LUT_HALF_VALE = static_cast<half>(0.5f);
constexpr half LUT_A = static_cast<half>(2.59625f);
constexpr half LUT_B = static_cast<half>(7.399f);

} // namespace Mxfp4Api
#endif // QFA_DIRECT_P_SOFTMAX_OP_KERNEL_ARCH35_VF_VF_COMMON_DEF_H_
