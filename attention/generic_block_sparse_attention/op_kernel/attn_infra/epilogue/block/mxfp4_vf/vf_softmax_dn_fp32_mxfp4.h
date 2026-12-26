/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GBSA_VF_SOFTMAX_DN_FP32_MXFP4_H
#define GBSA_VF_SOFTMAX_DN_FP32_MXFP4_H

#include "vf_mxfp4_common.h"
#include "../../../gbsa_base_defs.hpp"

namespace NpuArch::Epilogue::Block::GbsaMxfp4VF {

constexpr uint16_t DN_SCORE_STRIDE = BYTE_PER_VECTOR_FRACTAL / sizeof(float);

// Each lane owns one (query, head) row. Each bank owns half the query slots.
// The exact mask can differ between tokens even in the same sparse block.
__simd_vf__ inline void MaskMaxDn(__ubuf__ float* s, __ubuf__ int32_t* mask, uint16_t heads, uint16_t columns,
                                  uint16_t validKv, uint16_t firstQuery, uint16_t queries, float scale)
{
    constexpr uint16_t MASK_LANES = BYTE_PER_VECTOR_FRACTAL / sizeof(int32_t);
    constexpr uint16_t COLS_PER_STEP = 4;
    MaskReg all = CreateMask<float, MaskPattern::ALL>();
    MaskReg before;
    RegTensor<int32_t> lane, bit, candidate, flags;
    Arange(lane, 0);
    Duplicate(bit, 0);
    // The mask DMA covers only valid KV columns. Clear the rest before broadcasting the mask.
    if (validKv < columns) {
        for (uint16_t col = validKv / MASK_LANES * MASK_LANES; col < columns; col += MASK_LANES) {
            MaskReg padding;
            Compares<int32_t, CMPMODE::GE>(padding, lane, static_cast<int32_t>(validKv) - col, all);
            StoreAlign(mask + col, bit, padding);
        }
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    }
    for (uint16_t i = 0; i < queries; ++i) {
        const uint16_t q = queries - i - 1;
        Duplicate(candidate, static_cast<int32_t>(1U << (firstQuery + q)));
        Compares<int32_t, CMPMODE::LT>(before, lane, static_cast<int32_t>((q + 1) * heads), all);
        Select(bit, candidate, bit, before);
    }
    RegTensor<float> negative;
    Duplicate(negative, NEG_INF);
    for (uint16_t g = 0; g < columns / MX_SCALE_GROUP_NUM; ++g) {
        RegTensor<float> m0, m1, m2, m3;
        Duplicate(m0, NEG_INF);
        Duplicate(m1, NEG_INF);
        Duplicate(m2, NEG_INF);
        Duplicate(m3, NEG_INF);
        for (uint16_t j = 0; j < MX_SCALE_GROUP_NUM / COLS_PER_STEP; ++j) {
            const uint16_t col = g * MX_SCALE_GROUP_NUM + COLS_PER_STEP * j;
            MaskReg visible;
            auto base = s + col * DN_SCORE_STRIDE;
            RegTensor<float> v0, v1, v2, v3;
            LoadAlign<int32_t, LoadDist::DIST_BRC_B32>(flags, mask + col + 0);
            And(flags, flags, bit, all);
            Compares<int32_t, CMPMODE::NE>(visible, flags, 0, all);
            LoadAlign(v0, base + 0);
            Muls(v0, v0, scale, all);
            Select(v0, v0, negative, visible);
            Max(m0, m0, v0, all);
            StoreAlign(base + 0, v0, all);
            LoadAlign<int32_t, LoadDist::DIST_BRC_B32>(flags, mask + col + 1);
            And(flags, flags, bit, all);
            Compares<int32_t, CMPMODE::NE>(visible, flags, 0, all);
            LoadAlign(v1, base + DN_SCORE_STRIDE);
            Muls(v1, v1, scale, all);
            Select(v1, v1, negative, visible);
            Max(m1, m1, v1, all);
            StoreAlign(base + DN_SCORE_STRIDE, v1, all);
            LoadAlign<int32_t, LoadDist::DIST_BRC_B32>(flags, mask + col + 2);
            And(flags, flags, bit, all);
            Compares<int32_t, CMPMODE::NE>(visible, flags, 0, all);
            LoadAlign(v2, base + 2 * DN_SCORE_STRIDE);
            Muls(v2, v2, scale, all);
            Select(v2, v2, negative, visible);
            Max(m2, m2, v2, all);
            StoreAlign(base + 2 * DN_SCORE_STRIDE, v2, all);
            LoadAlign<int32_t, LoadDist::DIST_BRC_B32>(flags, mask + col + 3);
            And(flags, flags, bit, all);
            Compares<int32_t, CMPMODE::NE>(visible, flags, 0, all);
            LoadAlign(v3, base + 3 * DN_SCORE_STRIDE);
            Muls(v3, v3, scale, all);
            Select(v3, v3, negative, visible);
            Max(m3, m3, v3, all);
            StoreAlign(base + 3 * DN_SCORE_STRIDE, v3, all);
        }
        Max(m0, m0, m1, all);
        Max(m2, m2, m3, all);
        Max(m0, m0, m2, all);
        StoreAlign(s + (columns + g) * DN_SCORE_STRIDE, m0, all);
    }
}

// BF16 pairs occupy one 32-bit lane. Each FP4 cast then inserts one
// byte (two consecutive KV columns) into the destination word.
constexpr CastTrait DN_ONE = {RegLayout::ONE, SatMode::SAT, MaskMergeMode::ZEROING, RoundMode::CAST_ROUND};
constexpr CastTrait DN_TWO = {RegLayout::TWO, SatMode::SAT, MaskMergeMode::ZEROING, RoundMode::CAST_ROUND};
constexpr CastTrait DN_THREE = {RegLayout::THREE, SatMode::SAT, MaskMergeMode::ZEROING, RoundMode::CAST_ROUND};

template <const CastTrait& Byte>
__simd_callee__ inline void PackDnPair(RegTensor<uint32_t>& word, RegTensor<float>& a, RegTensor<float>& b, MaskReg all)
{
    RegTensor<bfloat16_t> lo, hi;
    MaskReg halves = CreateMask<uint16_t, MaskPattern::ALL>();
    Cast<bfloat16_t, float, BF16_ROUND>(lo, a, all);
    Cast<bfloat16_t, float, DN_ONE>(hi, b, all);
    Or((RegTensor<uint32_t>&)lo, (RegTensor<uint32_t>&)lo, (RegTensor<uint32_t>&)hi, all);
    Cast<fp4x2_e2m1_t, bfloat16_t, Byte>((RegTensor<fp4x2_e2m1_t>&)word, lo, halves);
}

// Read [KV,64]. P is written directly as [KV/64,rows,8] uint32 words,
// while the existing PScale and rescale stages still see [rows,KV/32].
__simd_vf__ inline void SoftmaxDnGroup32(__ubuf__ uint8_t* p, __ubuf__ float* s, __ubuf__ float* localMax,
                                         __ubuf__ float* groupSum, __ubuf__ float* groupMax,
                                         __ubuf__ float* previousMax, uint16_t rows, uint16_t columns, float negLog2Cx)
{
    constexpr uint16_t FP4_PER_WORD = sizeof(uint32_t) * 2;
    constexpr uint16_t WORDS_PER_GROUP = MX_SCALE_GROUP_NUM / FP4_PER_WORD;
    constexpr uint32_t WORDS_PER_ROW = MX_BASEK_FACTOR / FP4_PER_WORD;
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    MaskReg all = CreateMask<float, MaskPattern::ALL>();
    uint32_t count = rows;
    MaskReg active = UpdateMask<float>(count);
    RegTensor<uint32_t> lane, statsOffset, pOffset;
    Arange((RegTensor<int32_t>&)lane, 0);
    Muls(statsOffset, lane, static_cast<uint32_t>(columns / MX_SCALE_GROUP_NUM), all);
    Muls(pOffset, lane, WORDS_PER_ROW, all);
    RegTensor<float> negative, zero, running;
    Duplicate(negative, NEG_INF);
    Duplicate(zero, 0.0f);
    LoadAlign(running, previousMax);
    for (uint16_t g = 0; g < columns / MX_SCALE_GROUP_NUM; ++g) {
        RegTensor<float> base, saved, sum0;
        MaskReg valid;
        LoadAlign(base, s + (columns + g) * DN_SCORE_STRIDE);
        Compares<float, CMPMODE::GT>(valid, base, NEG_INF, all);
        Select(base, base, zero, valid);
        Muls(base, base, INV_LN2, all);
        Adds(base, base, negLog2Cx, all);
        Truncate<float, RoundMode::CAST_CEIL>(base, base, all);
        Select(saved, base, negative, valid);
        Max(running, running, saved, all);
        Scatter(localMax + g, saved, statsOffset, active);
        Muls(base, base, LN2, all);
        Adds(base, base, LN1P5, all);
        auto dst = reinterpret_cast<__ubuf__ uint32_t*>(p) + (g / 2) * rows * WORDS_PER_ROW + (g % 2) * WORDS_PER_GROUP;
        Duplicate(sum0, 0.0f);
        for (uint16_t pair = 0; pair < 2; ++pair) {
            RegTensor<float> pairSum;
            Duplicate(pairSum, 0.0f);
            for (uint16_t j = 0; j < 2; ++j) {
                const uint16_t chunk = pair * 2 + j;
                auto src = s + (g * MX_SCALE_GROUP_NUM + chunk * FP4_PER_WORD) * DN_SCORE_STRIDE;
                RegTensor<float> v0, v1, v2, v3, v4, v5, v6, v7;
                RegTensor<uint32_t> w0, w1, w2, w3;
                LoadAlign(v0, src + 0);
                Sub(v0, v0, base, all);
                Exp(v0, v0, all);
                LoadAlign(v1, src + DN_SCORE_STRIDE);
                Sub(v1, v1, base, all);
                Exp(v1, v1, all);
                LoadAlign(v2, src + 2 * DN_SCORE_STRIDE);
                Sub(v2, v2, base, all);
                Exp(v2, v2, all);
                LoadAlign(v3, src + 3 * DN_SCORE_STRIDE);
                Sub(v3, v3, base, all);
                Exp(v3, v3, all);
                LoadAlign(v4, src + 4 * DN_SCORE_STRIDE);
                Sub(v4, v4, base, all);
                Exp(v4, v4, all);
                LoadAlign(v5, src + 5 * DN_SCORE_STRIDE);
                Sub(v5, v5, base, all);
                Exp(v5, v5, all);
                LoadAlign(v6, src + 6 * DN_SCORE_STRIDE);
                Sub(v6, v6, base, all);
                Exp(v6, v6, all);
                LoadAlign(v7, src + 7 * DN_SCORE_STRIDE);
                Sub(v7, v7, base, all);
                Exp(v7, v7, all);
                PackDnPair<FP4_ROUND>(w0, v0, v1, all);
                PackDnPair<DN_ONE>(w1, v2, v3, all);
                PackDnPair<DN_TWO>(w2, v4, v5, all);
                PackDnPair<DN_THREE>(w3, v6, v7, all);
                Or(w0, w0, w1, all);
                Or(w2, w2, w3, all);
                Or(w0, w0, w2, all);
                Scatter(dst + chunk, w0, pOffset, active);
                // Sum the original FP32 exponentials, never the packed P.
                Add(v0, v0, v1, all);
                Add(v2, v2, v3, all);
                Add(v4, v4, v5, all);
                Add(v6, v6, v7, all);
                Add(v0, v0, v2, all);
                Add(v4, v4, v6, all);
                Add(v0, v0, v4, all);
                Add(pairSum, pairSum, v0, all);
            }
            Add(sum0, sum0, pairSum, all);
        }
        Scatter(groupSum + g, sum0, statsOffset, active);
    }
    StoreAlign(groupMax, running, active);
}
} // namespace NpuArch::Epilogue::Block::GbsaMxfp4VF
#endif
