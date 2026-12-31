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
#include "../layout.h"
#include "layout.h"

namespace MegaMhc::Schedule::M16SplitKPaired::front {
constexpr int SubTile = D / (4 * FrontColumns);
constexpr int RowWidth = config::Heads * SubTile, HalfTile = FrontTokens * RowWidth;
constexpr int VectorWidth = 128, SumPitch = 64;
constexpr int MidSpan = D / 2, MidSumOffset = 128;
static_assert(RawBase + (MidSumOffset + FrontColumns * SumPitch) * sizeof(float) <= HoutBase);
static_assert(OutputSlotBytes == 2 * HalfTile * sizeof(T));
static_assert(PackedCoefBase + (FrontColumns - 1) * OutputSlotBytes <= 248 * 1024);
static_assert(FrontCvPitch + MidSpan * config::Heads * sizeof(float) <= Gamma0Base - OutputSlotBytes);

MHC_MX_DEVICE __ubuf__ T* mid_tile(int column)
{
    const int base =
        column == FrontColumns - 1 ? Gamma0Base - OutputSlotBytes : PackedCoefBase + column * OutputSlotBytes;
    return reinterpret_cast<__ubuf__ T*>(uint64_t(base));
}

__simd_vf__ inline void mid_square_vf(__ubuf__ T* values, __ubuf__ float* sums)
{
    using namespace AscendC;
    auto full = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    Reg::RegTensor<float> even0, odd0, even1, odd1, sum;
    for (uint16_t row = 0; row < uint16_t(FrontTokens); ++row) {
        Reg::Duplicate(even0, 0.f, full);
        Reg::Duplicate(odd0, 0.f, full);
        Reg::Duplicate(even1, 0.f, full);
        Reg::Duplicate(odd1, 0.f, full);
        auto* input = values + row * RowWidth;
        for (uint16_t i = 0; i < uint16_t(RowWidth / VectorWidth); ++i) {
            M16SplitK::SumSquares(input + i * VectorWidth, even0, odd0, full);
            M16SplitK::SumSquares(input + HalfTile + i * VectorWidth, even1, odd1, full);
        }
        Reg::Add(even0, even0, odd0, full);
        Reg::Add(even1, even1, odd1, full);
        Reg::Add(even0, even0, even1, full);
        Reg::Reduce<Reg::ReduceType::SUM>(sum, even0, full);
        Reg::Store<float>(sums + row, sum, 1U);
    }
}

MHC_MX_DEVICE void mid_square(__ubuf__ T* values, __ubuf__ float* sums)
{
    asc_vf_call<mid_square_vf>(values, sums);
}

__simd_vf__ inline void mid_total_vf(__ubuf__ float* sums)
{
    using namespace AscendC;
    uint32_t rows = FrontTokens;
    auto mask = Reg::UpdateMask<float>(rows);
    Reg::RegTensor<float> sum, tmp;
    Reg::LoadAlign(sum, sums);
    for (uint16_t i = 1; i < uint16_t(FrontColumns); ++i) {
        Reg::LoadAlign(tmp, sums + i * SumPitch);
        Reg::Add(sum, sum, tmp, mask);
    }
    Reg::StoreAlign(sums, sum, mask);
}

MHC_MX_DEVICE void mid_total(__ubuf__ float* sums)
{
    asc_vf_call<mid_total_vf>(sums);
}

__simd_vf__ inline void mid_inverse_vf(__ubuf__ float* sums, float eps)
{
    using namespace AscendC;
    uint32_t rows = FrontTokens;
    auto mask = Reg::UpdateMask<float>(rows);
    Reg::RegTensor<float> sum, peer, one;
    Reg::LoadAlign(sum, sums);
    Reg::LoadAlign(peer, sums + SumPitch);
    Reg::Duplicate(one, 1.f, mask);
    Reg::Add(sum, sum, peer, mask);
    Reg::Muls(sum, sum, 1.f / K, mask);
    Reg::Adds(sum, sum, eps, mask);
    Reg::Sqrt(sum, sum, mask);
    Reg::Div(sum, one, sum, mask);
    Reg::StoreAlign(sums, sum, mask);
}

MHC_MX_DEVICE void mid_inverse(__ubuf__ float* sums, float eps)
{
    asc_vf_call<mid_inverse_vf>(sums, eps);
}

__simd_vf__ inline void mid_scale_vf(__ubuf__ T* values, __ubuf__ float* gamma, __ubuf__ float* rho)
{
    using namespace AscendC;
    auto full = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    auto packed = Reg::CreateMask<T, Reg::MaskPattern::ALL>();
    Reg::RegTensor<float> w0, w1, inv, a, b;
    Reg::RegTensor<T> x, lo, hi;
    for (uint16_t i = 0; i < uint16_t(2 * RowWidth / VectorWidth); ++i) {
        const int frame = i * VectorWidth / RowWidth;
        const int column = i * VectorWidth % RowWidth;
        const int weight = column / SubTile * MidSpan + column % SubTile + frame * MidSpan / 2;
        Reg::LoadAlign<float, Reg::LoadDist::DIST_DINTLV_B32>(w0, w1, gamma + weight);
#pragma unroll
        for (uint16_t row = 0; row < uint16_t(FrontTokens); ++row) {
            auto* ptr = values + frame * HalfTile + column + row * RowWidth;
            Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(inv, rho + row);
            Reg::LoadAlign(x, ptr);
            Reg::Cast<float, T, M16SplitK::CAST_EVEN_TO_F32>(a, x, packed);
            Reg::Cast<float, T, M16SplitK::CAST_ODD_TO_F32>(b, x, packed);
            Reg::Mul(a, a, inv, full);
            Reg::Mul(b, b, inv, full);
            Reg::Mul(a, a, w0, full);
            Reg::Mul(b, b, w1, full);
            Reg::Cast<T, float, M16SplitK::CAST_F32_TO_EVEN>(lo, a, full);
            Reg::Cast<T, float, M16SplitK::CAST_F32_TO_ODD>(hi, b, full);
            using Bits = Reg::RegTensor<uint16_t>;
            Reg::Or(reinterpret_cast<Bits&>(x), reinterpret_cast<Bits&>(lo), reinterpret_cast<Bits&>(hi), packed);
            Reg::StoreAlign(ptr, x, packed);
        }
    }
}

MHC_MX_DEVICE void mid_scale(__ubuf__ T* values, __ubuf__ float* gamma, __ubuf__ float* rho)
{
    asc_vf_call<mid_scale_vf>(values, gamma, rho);
}
} // namespace MegaMhc::Schedule::M16SplitKPaired::front
