/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#pragma once
#include "layout.h"

namespace MegaMhc::Schedule::M16SplitKPaired {

// Keep the two 32-lane projection rows in registers through gate evaluation.
__simd_vf__ inline void gates_impl_vf(__ubuf__ float* in, __ubuf__ float* aff, __ubuf__ float* out, float preNormEps,
                                      float hcEps, float postScale)
{
    vector_bool p = pset_b32(PAT_ALL), p24, p8, p4;
    vector_f32 scale, bias, pair;
    vector_f32 a0, a1, a2;
    vlds(a0, aff, 0, BRC_B32);
    vlds(a1, aff + 1, 0, BRC_B32);
    vlds(a2, aff + 2, 0, BRC_B32);
    vlds(bias, aff + 64, 0, NORM);
    vlds(pair, in, 0, NORM);
#pragma clang loop unroll(disable)
    for (uint16_t k = 1; k < uint16_t(Splits); ++k) {
        vector_f32 next;
        vlds(next, in + k * 64, 0, NORM);
        vadd(pair, pair, next, p, MODE_ZEROING);
    }
    vector_u32 lanes, col, row, tmp, index, biasIdx, gIdx;
    vector_s32 lane;
    vci(lane, int32_t(0), INC_ORDER);
    lanes = (vector_u32)lane;
    vbr(tmp, uint32_t(31));
    vand(col, lanes, tmp, p, MODE_ZEROING);
    vsub(row, lanes, col, p, MODE_ZEROING);
    vadd(index, lanes, row, p, MODE_ZEROING);
    vadds(gIdx, row, uint32_t(24), p, MODE_ZEROING);
    vcmps_lt(p24, col, uint32_t(24), p);
    vcmps_lt(p8, col, uint32_t(8), p);
    vcmps_lt(p4, col, uint32_t(4), p);
    vector_f32 ones, s = pair, g, rho, z, sigmoid, gate, pre, post, result;
    vbr(ones, 1.f);
    vselr(tmp, (vector_u32)pair, gIdx);
    g = (vector_f32)tmp;
    vsel(scale, a0, a1, p4);
    vsel(scale, scale, a2, p8);
    vselr(tmp, (vector_u32)bias, col);
    bias = (vector_f32)tmp;
    vmuls(rho, g, 1.f / K, p24, MODE_ZEROING);
    vadds(rho, rho, preNormEps, p24, MODE_ZEROING);
    vsqrt(rho, rho, p24, MODE_ZEROING);
    vdiv(rho, ones, rho, p24, MODE_ZEROING);
    vmul(z, s, rho, p24, MODE_ZEROING);
    vmul(z, z, scale, p24, MODE_ZEROING);
    vadd(z, z, bias, p24, MODE_ZEROING);
    vneg(sigmoid, z, p8, MODE_ZEROING);
    vexp(sigmoid, sigmoid, p8, MODE_ZEROING);
    vadds(sigmoid, sigmoid, 1.f, p8, MODE_ZEROING);
    vdiv(sigmoid, ones, sigmoid, p8, MODE_ZEROING);
    vadds(pre, sigmoid, hcEps, p8, MODE_ZEROING);
    vmuls(post, sigmoid, postScale, p8, MODE_ZEROING);
    vsel(gate, pre, post, p4);
    vsel(result, gate, z, p8);
    vscatter(result, out, index, p24);
    vadds(biasIdx, index, uint32_t(28), p, MODE_ZEROING);
    vscatter(gate, out, biasIdx, p8);
}

MHC_MX_DEVICE void gates_vf(__ubuf__ float* in, __ubuf__ float* aff, __ubuf__ float* out, float preNormEps, float hcEps,
                            float postScale)
{
    asc_vf_call<gates_impl_vf>(in, aff, out, preNormEps, hcEps, postScale);
}
} // namespace MegaMhc::Schedule::M16SplitKPaired
