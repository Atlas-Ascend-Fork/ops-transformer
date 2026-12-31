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
#include "device.h"
#include "simd.h"

namespace MegaMhc::Schedule::M16SplitKPaired::fp8_readout {
constexpr int Block = 32;
constexpr int Tile = 256;

MHC_MX_VF simd::Pair<vector_bf16> normalize_tile(__ubuf__ T* input, __ubuf__ float* gamma, const vector_f32& inverse)
{
    using namespace simd;
    const auto p = all<float>();
    const auto pt = all<T>();
    const auto x = load(input);
    const auto weight = load_deinterleaved(gamma);
    const auto even = mul_z(p, mul_z(p, widen<0>(pt, x), inverse), weight.low);
    const auto odd = mul_z(p, mul_z(p, widen<1>(pt, x), inverse), weight.high);
    const auto a = round_bf16<0>(p, even);
    const auto b = round_bf16<0>(p, odd);
    return {a, b};
}

// Fused RMSNorm1 + exact OCP MXFP8 quantization matching MegaMhc::Compute::MxQuant bit-for-bit.
template <bool StoreBf16, bool Quantize = true>
__simd_vf__ inline void normalize_and_quantize_vf(__ubuf__ T* values, __ubuf__ float* gamma, __ubuf__ float* rho,
                                                  __ubuf__ uint8_t* output, __ubuf__ uint8_t* scales)
{
    using namespace simd;
    const auto p32 = all<float>();
    const auto p16 = all<uint16_t>();
    const auto p8 = all<uint8_t>();

    const auto lane = bit_cast<uint16_t>(iota(int16_t(0)));
    const auto groups = shift_right_scalar_z(p16, lane, int16_t(4));
    const auto expMask = splat(uint16_t(0x7f80));
    const auto emaxBits = splat(uint16_t(0x0400));
    const auto invScaleBias = splat(uint16_t(0x7f00));
    const auto bf16Nan = splat(uint16_t(0x7f81));
    const auto e8m0Nan = splat(uint16_t(0x00ff));
    const auto minRecip = splat(uint16_t(0x0040));
    const auto zero16 = splat(uint16_t(0));
    const auto zero8 = splat(uint8_t(0));
    vector_align scale_store;
    auto* scale_cursor = scales;
#pragma clang loop unroll(disable)
    for (uint16_t row = 0; row < 2; ++row) {
        const auto inverse = load_broadcast(rho + row);
#pragma clang loop unroll_count(1)
        for (uint16_t i = 0; i < uint16_t(D / Tile); ++i) {
            const uint16_t pos = i * Tile;
            auto lo = normalize_tile(values + row * D + pos, gamma + pos, inverse);
            auto hi = normalize_tile(values + row * D + pos + Tile / 2, gamma + pos + Tile / 2, inverse);
            simd::Pair<vector_bf16> parity{unzip(lo.low, hi.low).low, unzip(lo.high, hi.high).low};
            if constexpr (StoreBf16) {
                vector_bf16 first, second;
                vintlv(first, second, parity.low, parity.high);
                vsts(first, values + row * D + pos, 0, NORM_B16, p16);
                vsts(second, values + row * D + pos + Tile / 2, 0, NORM_B16, p16);
            }
            if constexpr (Quantize) {
                // Exact OCP max-exponent extraction (matches ComputeMaxExpOCP + ComputeScaleOCP).
                auto even_exp = bit_and_z(p16, bit_cast<uint16_t>(parity.low), expMask);
                auto odd_exp = bit_and_z(p16, bit_cast<uint16_t>(parity.high), expMask);
                auto max_exp = reduce_block_max_z(p16, max_z(p16, even_exp, odd_exp));

                const auto is_finite = ne(p16, max_exp, uint16_t(0x7f80));
                auto clamped = max_z(p16, max_exp, emaxBits);
                auto shared_exp = sub_z(p16, clamped, emaxBits);
                auto scale_val = shift_right_scalar_z(p16, shared_exp, int16_t(7));
                const auto scale = select(is_finite, scale_val, e8m0Nan);
                auto packed_scales = unzip(bit_cast<uint8_t>(scale), zero8).low;
                vstus(scale_store, uint32_t(Tile / Block), packed_scales, scale_cursor, POST_UPDATE);

                auto half_scale = sub_z(p16, invScaleBias, shared_exp);
                half_scale = select(is_finite, half_scale, bf16Nan);
                half_scale = select(ne(p16, shared_exp, uint16_t(0)), half_scale, zero16);
                half_scale = select(eq(p16, shared_exp, uint16_t(0x7f00)), minRecip, half_scale);
                auto group_reciprocal = permute(half_scale, groups);
                auto reciprocal = bit_cast<T>(group_reciprocal);
                auto even = mul_z(p16, parity.low, reciprocal);
                auto odd = mul_z(p16, parity.high, reciprocal);
                auto q0 = round_fp8<0>(p32, widen<0>(p16, even));
                auto q1 = round_fp8<1>(p32, widen<0>(p16, odd));
                auto q2 = round_fp8<2>(p32, widen<1>(p16, even));
                auto q3 = round_fp8<3>(p32, widen<1>(p16, odd));
                auto packed = bit_or_z(p8, bit_or_z(p8, bit_cast<uint8_t>(q0), bit_cast<uint8_t>(q1)),
                                       bit_or_z(p8, bit_cast<uint8_t>(q2), bit_cast<uint8_t>(q3)));
                store(output + row * D + pos, packed, p8);
            }
        }
    }
    if constexpr (Quantize) {
        vstas(scale_store, scale_cursor, 0, POST_UPDATE);
    }
}

template <bool StoreBf16, bool Quantize = true>
MHC_MX_DEVICE void normalize_and_quantize(__ubuf__ uint16_t* input, __ubuf__ float* gamma, __ubuf__ float* rho,
                                          __ubuf__ uint8_t* output, __ubuf__ uint8_t* scales)
{
    static_assert(D % Tile == 0);
    auto* values = reinterpret_cast<__ubuf__ T*>(input);
    int64_t overflow = 0;
    if constexpr (Quantize) {
        overflow = AscendC::GetCtrlSpr<60, 60>();
        AscendC::SetCtrlSpr<60, 60>(0);
    }
    asc_vf_call<normalize_and_quantize_vf<StoreBf16, Quantize>>(values, gamma, rho, output, scales);
    if constexpr (Quantize) {
        AscendC::SetCtrlSpr<60, 60>(overflow);
    }
}

MHC_MX_DEVICE void store(__gm__ uint8_t* output, __gm__ uint8_t* scales, __ubuf__ uint8_t* data,
                         __ubuf__ uint8_t* scale_data, int token, int rows)
{
    constexpr int ScaleBytes = D / Block;
    static_assert(ScaleBytes % 32 == 0);
    Fused256::FenceId<AscendC::HardEvent::V_MTE3>(6);
    Fused256::CopyUbToGm<4>(output + token * D, data, 1, rows * D);
    Fused256::CopyUbToGm<4>(scales + token * ScaleBytes, scale_data, 1, rows * ScaleBytes);
}
} // namespace MegaMhc::Schedule::M16SplitKPaired::fp8_readout
