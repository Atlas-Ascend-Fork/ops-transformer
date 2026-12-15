/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MEGA_MOE_DISPATCH_MX_QUANT_H
#define MEGA_MOE_DISPATCH_MX_QUANT_H

#include "../../../../common/moe/op_kernel/quantize_functions.h"
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
#include "c_api/asc_simd.h"
#endif

namespace MegaMoeImpl {

using namespace AscendC;

#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
// DynamicMxQuant scale_alg=2：BF16 尾数严格大于 0x40 时指数进位，最大值为 1.5 时不进位。
__simd_vf__ inline void ComputeMxFp4RoundUpVF(__ubuf__ uint16_t* groupMaxAbs, __ubuf__ uint16_t* scale,
                                              __ubuf__ uint16_t* reciprocal, uint32_t scaleCount)
{
    constexpr uint16_t ROUND_ADDEND = 0x003F;
    constexpr uint32_t LANES = asc_get_vf_len() / sizeof(uint16_t);
    vector_uint16_t exponentMask;
    vector_uint16_t maxExponent;
    vector_uint16_t bias;
    vector_bool all = asc_create_mask_b16(PAT_ALL);
    asc_duplicate_scalar(exponentMask, Quant::MAX_EXP_FOR_BF16, all);
    asc_duplicate_scalar(maxExponent, Quant::FP4_E2M1_BF16_MAX_EXP, all);
    asc_duplicate_scalar(bias, Quant::BF16_EXP_BIAS, all);

    uint32_t remaining = scaleCount;
    for (uint32_t offset = 0; offset < scaleCount; offset += LANES) {
        vector_bool active = asc_update_mask_b16(remaining);
        vector_uint16_t maximum;
        vector_uint16_t sharedExp;
        vector_uint16_t scaleValue;
        vector_uint16_t inverse;
        vector_bool nonFinite;
        vector_bool zero;
        asc_loadalign(maximum, groupMaxAbs + offset);
        asc_ge_scalar(nonFinite, maximum, Quant::MAX_EXP_FOR_BF16, active);
        asc_add_scalar(sharedExp, maximum, ROUND_ADDEND, active);
        asc_and(sharedExp, sharedExp, exponentMask, active);
        asc_max(sharedExp, sharedExp, maxExponent, active);
        asc_sub(sharedExp, sharedExp, maxExponent, active);
        asc_shiftright_scalar(scaleValue, sharedExp, Quant::SHR_NUM_FOR_BF16, active);
        asc_duplicate_scalar_merge(scaleValue, Quant::MAX_EXP_FOR_FP8, nonFinite);
        asc_storealign_pack(scale + offset / 2, scaleValue, active);

        // FP4 按共享指数判零。E2M1 减去两档指数后，有限输入的 sharedExp 最大为 0x7E80。
        asc_eq_scalar(zero, sharedExp, static_cast<uint16_t>(0), active);
        asc_sub(inverse, bias, sharedExp, active);
        asc_duplicate_scalar_merge(inverse, static_cast<uint16_t>(0), zero);
        asc_duplicate_scalar_merge(inverse, Quant::BF16_NAN_CUSTOM, nonFinite);
        asc_storealign(reciprocal + offset, inverse, active);
    }
}
#endif

// MoE 与共享专家复用分组统计。模式 5 需要完整绝对值，模式 4 只需要指数。
__aicore__ inline void ComputeDispatchGroupMax(__ubuf__ bfloat16_t* input, __ubuf__ uint16_t* groupMax,
                                               uint32_t hiddenDim, bool useScaleAlg)
{
    if (useScaleAlg) {
        Quant::ComputeMaxExpClip(input, groupMax, hiddenDim);
    } else {
        Quant::ComputeMaxExp(input, groupMax, hiddenDim);
    }
}

template <typename QuantOutType>
__aicore__ inline void QuantizeDispatchMxInUb(__ubuf__ bfloat16_t* input, __ubuf__ uint16_t* groupMax,
                                              __ubuf__ uint16_t* scale, __ubuf__ uint16_t* reciprocal,
                                              __ubuf__ int8_t* data, uint32_t hiddenDim, uint32_t scaleCount,
                                              bool useScaleAlg)
{
    constexpr bool IS_FP4 = Std::IsSame<QuantOutType, fp4x2_e2m1_t>::value;
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
    if (useScaleAlg) {
        if constexpr (IS_FP4) {
            asc_vf_call<ComputeMxFp4RoundUpVF>(groupMax, scale, reciprocal, scaleCount);
        } else {
            // scale_alg=1 的 max_low_bound 默认为 0，不能套用 1e-4 下限。
            Quant::ComputeScaleClip<QuantOutType, bfloat16_t, false>(groupMax, scale, reciprocal, scaleCount);
        }
    } else
#endif
    {
        Quant::ComputeScale<QuantOutType>(groupMax, scale, reciprocal, scaleCount);
    }
    if constexpr (IS_FP4) {
        Quant::ComputeFp4Data<bfloat16_t, QuantOutType, RoundMode::CAST_TRUNC, RoundMode::CAST_RINT>(input, reciprocal,
                                                                                                     data, hiddenDim);
    } else {
        Quant::ComputeFp8Data<bfloat16_t, QuantOutType, RoundMode::CAST_TRUNC, RoundMode::CAST_RINT>(input, reciprocal,
                                                                                                     data, hiddenDim);
    }
}

} // namespace MegaMoeImpl
#endif // MEGA_MOE_DISPATCH_MX_QUANT_H
