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
struct ReadoutHeads {
    vector_f32 even0, odd0, even1, odd1;
};

MHC_MX_SIMD ReadoutHeads load_heads(__ubuf__ T* x, vector_bool p16)
{
    ReadoutHeads heads;
    vector_bf16 x0, x1;
    vlds(x0, x, 0, NORM);
    vlds(x1, x + D, 0, NORM);
    vcvt(heads.even0, x0, p16, PART_EVEN, MODE_ZEROING);
    vcvt(heads.odd0, x0, p16, PART_ODD, MODE_ZEROING);
    vcvt(heads.even1, x1, p16, PART_EVEN, MODE_ZEROING);
    vcvt(heads.odd1, x1, p16, PART_ODD, MODE_ZEROING);
    return heads;
}

MHC_MX_SIMD void readout_tile(__ubuf__ T* x, __ubuf__ T* out, vector_f32 g0, vector_f32 g1, vector_f32 g2,
                              vector_f32 g3, vector_f32& se, vector_f32& so, ReadoutHeads& heads)
{
    const auto p = pset_b32(PAT_ALL), p16 = pset_b16(PAT_ALL);
    vector_bf16 x2, x3;
    vlds(x2, x + 2 * D, 0, NORM);
    vlds(x3, x + 3 * D, 0, NORM);
    vector_f32 e, o, te, to;
    vmul(e, heads.even0, g0, p, MODE_ZEROING);
    vmul(te, heads.even1, g1, p, MODE_ZEROING);
    vadd(e, e, te, p, MODE_ZEROING);
    vmul(o, heads.odd0, g0, p, MODE_ZEROING);
    vmul(to, heads.odd1, g1, p, MODE_ZEROING);
    vadd(o, o, to, p, MODE_ZEROING);

    heads = load_heads(x + 128, p16);
    vcvt(te, x2, p16, PART_EVEN, MODE_ZEROING);
    vmul(te, te, g2, p, MODE_ZEROING);
    vadd(e, e, te, p, MODE_ZEROING);
    vcvt(to, x2, p16, PART_ODD, MODE_ZEROING);
    vmul(to, to, g2, p, MODE_ZEROING);
    vadd(o, o, to, p, MODE_ZEROING);
    vcvt(te, x3, p16, PART_EVEN, MODE_ZEROING);
    vmul(te, te, g3, p, MODE_ZEROING);
    vadd(e, e, te, p, MODE_ZEROING);
    vcvt(to, x3, p16, PART_ODD, MODE_ZEROING);
    vmul(to, to, g3, p, MODE_ZEROING);
    vadd(o, o, to, p, MODE_ZEROING);

    vector_bf16 a, b;
    vector_u32 low, merged;
    vcvt(a, e, p, ROUND_R, RS_DISABLE, PART_ODD, MODE_ZEROING);
    vcvt(b, o, p, ROUND_R, RS_DISABLE, PART_ODD, MODE_ZEROING);
    vshrs(low, (vector_u32)a, int16_t(16), p, MODE_ZEROING);
    vor(merged, low, (vector_u32)b, p, MODE_ZEROING);
    vsts((vector_bf16)merged, out, 0, NORM_B16, p16);
    te = (vector_f32)a;
    to = (vector_f32)b;
    vmul(te, te, te, p, MODE_ZEROING);
    vadd(se, se, te, p, MODE_ZEROING);
    vmul(to, to, to, p, MODE_ZEROING);
    vadd(so, so, to, p, MODE_ZEROING);
}

MHC_MX_SIMD void readout_axis(__ubuf__ T* x, __ubuf__ T* out, vector_f32 g0, vector_f32 g1, vector_f32 g2,
                              vector_f32 g3, vector_f32& se, vector_f32& so, ReadoutHeads& heads)
{
    readout_tile(x, out, g0, g1, g2, g3, se, so, heads);
    readout_tile(x + 128, out + 128, g0, g1, g2, g3, se, so, heads);
}

MHC_MX_SIMD vector_f32 permute_lanes(vector_f32 values, vector_u32 index)
{
    vector_u32 bits;
    vselr(bits, (vector_u32)values, index);
    return (vector_f32)bits;
}

MHC_MX_SIMD vector_f32 axis_sum(vector_f32 values, vector_u32 first, vector_u32 second, vector_bool active)
{
    vector_f32 pair;
    vector_f32 sum;
    vadd(pair, values, permute_lanes(values, first), active, MODE_ZEROING);
    vadd(sum, pair, permute_lanes(pair, second), active, MODE_ZEROING);
    return sum;
}

MHC_MX_SIMD vector_f32 axis_sum_pairs(vector_f32 values, vector_u32 first, vector_u32 second, vector_u32 third,
                                      vector_bool active)
{
    vector_f32 left;
    vector_f32 right;
    vector_f32 sum;
    const auto a = permute_lanes(values, first);
    const auto b = permute_lanes(values, second);
    const auto c = permute_lanes(values, third);
    vadd(left, values, a, active, MODE_ZEROING);
    vadd(right, b, c, active, MODE_ZEROING);
    vadd(sum, left, right, active, MODE_ZEROING);
    return sum;
}

template <bool FirstHalf, bool FuseSinkhorn>
__simd_vf__ inline void sinkhorn_readout_vf(__ubuf__ float* gates, __ubuf__ T* x, __ubuf__ T* output,
                                            __ubuf__ float* rho, float sinkEps, float normEps)
{
    constexpr int GateStride = 64, RoundSpan = 512, AxisSpan = 256;
    static_assert(10 * RoundSpan == D);
    uint32_t n = 32;
    const auto active = plt_b32(n, POST_UPDATE), all = pset_b32(PAT_ALL);
    vector_s32 signed_lanes;
    vci(signed_lanes, int32_t(0), INC_ORDER);
    const auto lanes = (vector_u32)signed_lanes;
    vector_u32 col1, col2, row1, row2, col3, row3, index, token, offset, constant;
    vbr(constant, uint32_t(1));
    vxor(col1, lanes, constant, all, MODE_ZEROING);
    vbr(constant, uint32_t(2));
    vxor(col2, lanes, constant, all, MODE_ZEROING);
    vbr(constant, uint32_t(4));
    vxor(row1, lanes, constant, all, MODE_ZEROING);
    vbr(constant, uint32_t(8));
    vxor(row2, lanes, constant, all, MODE_ZEROING);
    vbr(constant, uint32_t(3));
    vxor(col3, lanes, constant, all, MODE_ZEROING);
    vbr(constant, uint32_t(12));
    vxor(row3, lanes, constant, all, MODE_ZEROING);
    vshrs(token, lanes, int16_t(4), all, MODE_ZEROING);
    vbr(constant, uint32_t(15));
    vand(offset, lanes, constant, all, MODE_ZEROING);
    vmuls(index, token, uint32_t(GateStride), all, MODE_ZEROING);
    vadd(index, index, offset, all, MODE_ZEROING);

    auto* logits = gates + 8;
    auto* readout = gates + (FirstHalf ? 0 : GateStride);
    vector_f32 g0, g1, g2, g3, se, so, values;
    vlds(g0, readout, 0, BRC_B32);
    vlds(g1, readout + 1, 0, BRC_B32);
    vlds(g2, readout + 2, 0, BRC_B32);
    vlds(g3, readout + 3, 0, BRC_B32);
    vbr(se, 0.f);
    vbr(so, 0.f);
    auto heads = load_heads(x, pset_b16(PAT_ALL));
    if constexpr (FuseSinkhorn) {
        vgather2(values, logits, index, active);
        if constexpr (FirstHalf) {
            vector_f32 max_pair, row_max;
            vmax(max_pair, values, permute_lanes(values, col1), active, MODE_ZEROING);
            vmax(row_max, max_pair, permute_lanes(max_pair, col2), active, MODE_ZEROING);
            vsub(values, values, row_max, active, MODE_ZEROING);
            vexp(values, values, active, MODE_ZEROING);
            auto sum = axis_sum(values, col1, col2, active);
            readout_axis(x, output, g0, g1, g2, g3, se, so, heads);
            vdiv(values, values, sum, active, MODE_ZEROING);
            vadds(values, values, sinkEps, active, MODE_ZEROING);
            sum = axis_sum(values, row1, row2, active);
            vadds(sum, sum, sinkEps, active, MODE_ZEROING);
            vdiv(values, values, sum, active, MODE_ZEROING);
            readout_axis(x + AxisSpan, output + AxisSpan, g0, g1, g2, g3, se, so, heads);
        }
#pragma clang loop unroll(disable)
        for (uint16_t i = FirstHalf ? 1 : 0; i < uint16_t(10); ++i) {
            auto sum = axis_sum_pairs(values, col1, col2, col3, active);
            vadds(sum, sum, sinkEps, active, MODE_ZEROING);
            vdiv(values, values, sum, active, MODE_ZEROING);
            readout_axis(x + i * RoundSpan, output + i * RoundSpan, g0, g1, g2, g3, se, so, heads);
            sum = axis_sum_pairs(values, row1, row2, row3, active);
            vadds(sum, sum, sinkEps, active, MODE_ZEROING);
            vdiv(values, values, sum, active, MODE_ZEROING);
            readout_axis(x + i * RoundSpan + AxisSpan, output + i * RoundSpan + AxisSpan, g0, g1, g2, g3, se, so,
                         heads);
        }
        vscatter(values, logits, index, active);
    } else {
#pragma clang loop unroll(disable)
        for (uint16_t i = 0; i < uint16_t(D / AxisSpan); ++i) {
            readout_axis(x + i * AxisSpan, output + i * AxisSpan, g0, g1, g2, g3, se, so, heads);
        }
    }
    vector_f32 sum, inverse, ones;
    vadd(sum, se, so, all, MODE_ZEROING);
    vcadd(sum, sum, all, MODE_ZEROING);
    vdup(sum, sum, all, POS_LOWEST, MODE_ZEROING);
    vmuls(inverse, sum, 1.f / D, all, MODE_ZEROING);
    vadds(inverse, inverse, normEps, all, MODE_ZEROING);
    vsqrt(inverse, inverse, all, MODE_ZEROING);
    vbr(ones, 1.f);
    vdiv(inverse, ones, inverse, all, MODE_ZEROING);
    vsts(inverse, rho, 0, ONEPT_B32, all);
}

template <bool FirstHalf, bool FuseSinkhorn>
MHC_MX_DEVICE void sinkhorn_readout(__ubuf__ float* gates, __ubuf__ T* x, __ubuf__ T* output, __ubuf__ float* rho,
                                    float sinkEps, float normEps)
{
    asc_vf_call<sinkhorn_readout_vf<FirstHalf, FuseSinkhorn>>(gates, x, output, rho, sinkEps, normEps);
}
} // namespace MegaMhc::Schedule::M16SplitKPaired
