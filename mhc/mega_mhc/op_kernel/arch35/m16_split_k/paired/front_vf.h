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

namespace MegaMhc::Schedule::M16SplitKPaired::front {
__simd_vf__ inline void pack_hres_vf(__ubuf__ float* raw, __ubuf__ T* output)
{
    vector_bool p = pset_b32(PAT_ALL), pt = pset_b16(PAT_ALL);
    vector_s32 signed_lanes;
    vci(signed_lanes, int32_t(0), INC_ORDER);
    vector_u32 lanes = (vector_u32)signed_lanes;
    vector_u32 mask3, mask15;
    vbr(mask3, uint32_t(3));
    vbr(mask15, uint32_t(15));
#pragma clang loop unroll(disable)
    for (uint16_t block = 0; block < uint16_t(4); ++block) {
        vector_u32 pos, row, token, head, col, col_token, index, a, b;
        vadds(pos, lanes, uint32_t(block) * 64, p, MODE_ZEROING);
        vshrs(row, pos, int16_t(4), p, MODE_ZEROING);
        vshrs(token, row, int16_t(2), p, MODE_ZEROING);
        vand(head, row, mask3, p, MODE_ZEROING);
        vand(col, pos, mask15, p, MODE_ZEROING);
        vshrs(col_token, col, int16_t(2), p, MODE_ZEROING);
        vector_bool valid;
        vcmp_eq(valid, col_token, token, p);
        vshls(a, token, int16_t(4), p, MODE_ZEROING);
        vand(b, col, mask3, p, MODE_ZEROING);
        vshls(b, b, int16_t(2), p, MODE_ZEROING);
        vadd(index, a, b, p, MODE_ZEROING);
        vadd(index, index, head, p, MODE_ZEROING);
        vector_f32 value;
        vgather2(value, raw, index, valid);
#pragma clang loop unroll(disable)
        for (uint16_t part = 0; part < uint16_t(3); ++part) {
            vector_bf16 rounded;
            vector_f32 restored;
            vcvt(rounded, value, p, ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);
            vsts((vector_u32)rounded, reinterpret_cast<__ubuf__ uint32_t*>(output + part * 256 + block * 64), 0, PK_B32,
                 p);
            vcvt(restored, rounded, pt, PART_EVEN, MODE_ZEROING);
            vsub(value, value, restored, p, MODE_ZEROING);
        }
    }
}

MHC_MX_DEVICE void pack_hres(__ubuf__ float* raw, __ubuf__ T* output)
{
    asc_vf_call<pack_hres_vf>(raw, output);
}

__simd_vf__ inline void rms0_vf(__ubuf__ T* input, __ubuf__ float* rho, float normEps)
{
    vector_bool p = pset_b32(PAT_ALL), pt = pset_b16(PAT_ALL);
    vector_bool one = pset_b32(PAT_VL1);
    vector_f32 se0, so0, se1, so1, se2, so2, se3, so3;
    vbr(se0, 0.f);
    vbr(so0, 0.f);
    vbr(se1, 0.f);
    vbr(so1, 0.f);
    vbr(se2, 0.f);
    vbr(so2, 0.f);
    vbr(se3, 0.f);
    vbr(so3, 0.f);
    for (uint16_t j = 0; j < uint16_t(D / 128); ++j) {
        vector_bf16 x0, x1, x2, x3;
        vlds(x0, input + 0 * D + j * 128, 0, NORM);
        vlds(x1, input + 1 * D + j * 128, 0, NORM);
        vlds(x2, input + 2 * D + j * 128, 0, NORM);
        vlds(x3, input + 3 * D + j * 128, 0, NORM);
        vector_f32 e0, o0, e1, o1, e2, o2, e3, o3;
        vcvt(e0, x0, pt, PART_EVEN, MODE_ZEROING);
        vcvt(o0, x0, pt, PART_ODD, MODE_ZEROING);
        vcvt(e1, x1, pt, PART_EVEN, MODE_ZEROING);
        vcvt(o1, x1, pt, PART_ODD, MODE_ZEROING);
        vcvt(e2, x2, pt, PART_EVEN, MODE_ZEROING);
        vcvt(o2, x2, pt, PART_ODD, MODE_ZEROING);
        vcvt(e3, x3, pt, PART_EVEN, MODE_ZEROING);
        vcvt(o3, x3, pt, PART_ODD, MODE_ZEROING);
        vmula(se0, e0, e0, p, MODE_ZEROING);
        vmula(so0, o0, o0, p, MODE_ZEROING);
        vmula(se1, e1, e1, p, MODE_ZEROING);
        vmula(so1, o1, o1, p, MODE_ZEROING);
        vmula(se2, e2, e2, p, MODE_ZEROING);
        vmula(so2, o2, o2, p, MODE_ZEROING);
        vmula(se3, e3, e3, p, MODE_ZEROING);
        vmula(so3, o3, o3, p, MODE_ZEROING);
    }
    vector_f32 sum, inverse, ones;
    vbr(ones, 1.f);
    vadd(sum, se0, so0, p, MODE_ZEROING);
    vcadd(sum, sum, p, MODE_ZEROING);
    vmuls(inverse, sum, 1.f / D, one, MODE_ZEROING);
    vadds(inverse, inverse, normEps, one, MODE_ZEROING);
    vsqrt(inverse, inverse, one, MODE_ZEROING);
    vdiv(inverse, ones, inverse, one, MODE_ZEROING);
    vsts(inverse, rho + 0, 0, ONEPT_B32, p);
    vadd(sum, se1, so1, p, MODE_ZEROING);
    vcadd(sum, sum, p, MODE_ZEROING);
    vmuls(inverse, sum, 1.f / D, one, MODE_ZEROING);
    vadds(inverse, inverse, normEps, one, MODE_ZEROING);
    vsqrt(inverse, inverse, one, MODE_ZEROING);
    vdiv(inverse, ones, inverse, one, MODE_ZEROING);
    vsts(inverse, rho + 1, 0, ONEPT_B32, p);
    vadd(sum, se2, so2, p, MODE_ZEROING);
    vcadd(sum, sum, p, MODE_ZEROING);
    vmuls(inverse, sum, 1.f / D, one, MODE_ZEROING);
    vadds(inverse, inverse, normEps, one, MODE_ZEROING);
    vsqrt(inverse, inverse, one, MODE_ZEROING);
    vdiv(inverse, ones, inverse, one, MODE_ZEROING);
    vsts(inverse, rho + 2, 0, ONEPT_B32, p);
    vadd(sum, se3, so3, p, MODE_ZEROING);
    vcadd(sum, sum, p, MODE_ZEROING);
    vmuls(inverse, sum, 1.f / D, one, MODE_ZEROING);
    vadds(inverse, inverse, normEps, one, MODE_ZEROING);
    vsqrt(inverse, inverse, one, MODE_ZEROING);
    vdiv(inverse, ones, inverse, one, MODE_ZEROING);
    vsts(inverse, rho + 3, 0, ONEPT_B32, p);
}

MHC_MX_DEVICE void rms0(__ubuf__ T* input, __ubuf__ float* rho, float normEps)
{
    asc_vf_call<rms0_vf>(input, rho, normEps);
}
} // namespace MegaMhc::Schedule::M16SplitKPaired::front
