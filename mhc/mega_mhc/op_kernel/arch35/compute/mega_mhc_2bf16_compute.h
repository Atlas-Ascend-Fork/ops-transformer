/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef OPS_TRANSFORMER_MHC_MEGA_MHC_ARCH35_COMPUTE_2BF16_COMPUTE_H
#define OPS_TRANSFORMER_MHC_MEGA_MHC_ARCH35_COMPUTE_2BF16_COMPUTE_H

#include <cfloat>
#include "rms_norm_common.h"

namespace MegaMhc::Compute {
using namespace AscendC;

constexpr float kBf16MaxFinite = 0x1.fep127f;

/** Cast the high part of finite FP32 values without overflowing BF16. */
__simd_callee__ inline void CastBf16HighPart(Reg::RegTensor<bfloat16_t>& high, Reg::RegTensor<float>& value,
                                             Reg::RegTensor<float>& upper, Reg::RegTensor<float>& lower,
                                             Reg::MaskReg& mask)
{
    Reg::RegTensor<float> magnitude;
    Reg::RegTensor<float> castInput;
    Reg::MaskReg finite;
    Reg::Abs(magnitude, value, mask);
    Reg::CompareScalar<float, CMPMODE::LE>(finite, magnitude, FLT_MAX, mask);
    Reg::Min(castInput, value, upper, mask);
    Reg::Max(castInput, castInput, lower, mask);
    Reg::Select(castInput, castInput, value, finite);
    Reg::Cast<bfloat16_t, float, kCastFloatToInput>(high, castInput, mask);
}

/** Split FP32 phi into two BF16 planes [hi, 256 * (phi - hi)], suppressing nonfinite residuals. */
__simd_callee__ inline void SplitFp32PhiIntoTwoBf16(Reg::RegTensor<bfloat16_t>& hi, Reg::RegTensor<bfloat16_t>& mid,
                                                    Reg::RegTensor<float>& value, Reg::RegTensor<float>& upper,
                                                    Reg::RegTensor<float>& lower, Reg::RegTensor<float>& zeroFloat,
                                                    Reg::MaskReg& full)
{
    Reg::RegTensor<float> magnitude;
    Reg::RegTensor<float> restored;
    Reg::MaskReg finite;
    CastBf16HighPart(hi, value, upper, lower, full);
    Reg::Cast<float, bfloat16_t, kCastInputToFloat>(restored, hi, full);
    Reg::Abs(magnitude, value, full);
    Reg::CompareScalar<float, CMPMODE::LE>(finite, magnitude, FLT_MAX, full);
    Reg::Sub(restored, value, restored, full);
    Reg::Select(restored, restored, zeroFloat, finite);
    Reg::Muls(restored, restored, 256.0f, full);
    Reg::Cast<bfloat16_t, float, kCastFloatToInput>(mid, restored, full);
}

} // namespace MegaMhc::Compute

#endif // OPS_TRANSFORMER_MHC_MEGA_MHC_ARCH35_COMPUTE_2BF16_COMPUTE_H
