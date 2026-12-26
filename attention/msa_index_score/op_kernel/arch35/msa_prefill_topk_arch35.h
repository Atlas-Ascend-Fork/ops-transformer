/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file msa_prefill_topk_arch35.h
 * \brief Stable TopK for completed MXFP4 prefill rows on Ascend 950.
 */

#ifndef MSA_PREFILL_TOPK_ARCH35_H
#define MSA_PREFILL_TOPK_ARCH35_H

#include "../msa_index_score_common.h"

// Keep rank state out of the Cube and unrelated AIV instantiations.
namespace MsaIndexScoreNs {
// A byte histogram processes four 32-bit vectors per batch.
constexpr uint32_t MSA_PREFILL_RANK_COLS = MSA_TOPK_TRUNK + MSA_FP32_PER_REPEAT * sizeof(uint32_t);
template <bool ENABLED>
struct MsaLocalRankState {};
template <bool ENABLED>
struct MsaPrefillRankState {};
} // namespace MsaIndexScoreNs

#if !defined(__DAV_C310_CUBE__) && !defined(__DAV_310R6_CUBE__) && defined(ORIG_DTYPE_QUERY) && \
    defined(ORIG_DTYPE_KEY) && defined(DT_FLOAT4_E2M1) && ORIG_DTYPE_QUERY == DT_FLOAT4_E2M1 && \
    ORIG_DTYPE_KEY == DT_FLOAT4_E2M1
#include "../msa_index_score_task.h"
#include "msa_index_score_topk_arch35.h"

namespace MsaIndexScoreNs {
namespace UniformRadixTop16 {

// Each widened half has 13 trailing zeros. Keeping the upper 19 ordered bits
// also distinguishes the FP32 fill from -inf. Use bits 12..2 for descending
// column IDs so that smaller indices win ties, including ties at the cutoff.
constexpr int16_t COLUMN_SHIFT = 2;
constexpr int16_t SIGN_SHIFT = 31;
constexpr uint32_t RANK_COLS = MSA_PREFILL_RANK_COLS;
constexpr uint32_t COLUMN_RANGE = 2U * MSA_TOPK_TRUNK;
constexpr uint32_t SCORE_MASK = ~((COLUMN_RANGE << COLUMN_SHIFT) - 1U);
constexpr int16_t EXTRA_COLUMN_BITS = 2;
static_assert(WINDOW_PAGES == (COLUMN_RANGE << EXTRA_COLUMN_BITS));
constexpr uint32_t PREFIX_MASK = ~(HISTOGRAM_BINS - 1U);
constexpr uint32_t REPEAT_BYTE = 0x01010101U;
static_assert(MSA_TOPK_TRUNK == 1024U && (WORD_LANES << COLUMN_SHIFT) == HISTOGRAM_BINS);
static_assert(RANK_COLS == MSA_TOPK_TRUNK + HISTOGRAM_INPUTS && RANK_COLS <= COLUMN_RANGE);
static_assert((COLUMN_RANGE << COLUMN_SHIFT) == (1U << 13U));
static_assert(MSA_TOPK_DEFAULT == 16U && MSA_TOPK_DEFAULT <= WORD_LANES);

// Keep both cumulative histogram halves in registers while descending the three ordered bytes.
// The count can never exceed the padded row length.
template <bool LAST>
__simd_callee__ inline void PrefillFindDigit(Reg::RegTensor<uint16_t>& lo, Reg::RegTensor<uint16_t>& hi,
                                             Reg::RegTensor<uint16_t>& rank, Reg::RegTensor<uint32_t>& digit)
{
    auto all = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
    auto words = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
    // The number of bins below the desired rank is the selected byte.
    Reg::MaskReg lower;
    Reg::MaskReg upper;
    Reg::Compare<uint16_t, CMPMODE::LT>(lower, lo, rank, all);
    Reg::Compare<uint16_t, CMPMODE::LT>(upper, hi, rank, all);
    Reg::RegTensor<uint16_t> zero;
    Reg::RegTensor<uint16_t> one;
    Reg::RegTensor<uint16_t> a;
    Reg::RegTensor<uint16_t> b;
    Reg::RegTensor<uint16_t> v;
    Reg::RegTensor<uint16_t> reduced;
    Reg::RegTensor<uint32_t> sum;
    Reg::Duplicate(zero, 0U);
    Reg::Duplicate(one, 1U);
    Reg::Select(a, one, zero, lower);
    Reg::Select(b, one, zero, upper);
    Reg::Add(v, a, b, all);
    Reg::ReduceSum(sum, v, all);
    Reg::Duplicate(digit, sum, words);
    if constexpr (LAST) {
        // Convert the ascending rank into a zero-based offset from the top of the tie group.
        Reg::RegTensor<uint16_t> ceiling;
        // A decode row can contain more columns than a prefill tile.
        Reg::Duplicate(ceiling, WINDOW_PAGES);
        Reg::Select(a, ceiling, lo, lower);
        Reg::Select(b, ceiling, hi, upper);
        Reg::Min(v, a, b, all);
        Reg::ReduceMin(reduced, v, all);
        Reg::Duplicate(v, reduced, all);
        Reg::Sub(rank, v, rank, all);
    } else {
        // Remove earlier bins before restricting the next histogram to the matching prefix.
        Reg::Select(a, lo, zero, lower);
        Reg::Select(b, hi, zero, upper);
        Reg::Max(v, a, b, all);
        Reg::ReduceMax(reduced, v, all);
        Reg::Duplicate(v, reduced, all);
        Reg::Sub(rank, rank, v, all);
    }
}

__simd_callee__ inline void PrefillAccumulate(Reg::RegTensor<uint16_t>& lo, Reg::RegTensor<uint16_t>& hi,
                                              Reg::RegTensor<uint8_t>& values, Reg::MaskReg& active)
{
    Reg::Histograms<uint8_t, uint16_t, Reg::HistogramsBinType::BIN0, Reg::HistogramsType::ACCUMULATE>(lo, values,
                                                                                                      active);
    Reg::Histograms<uint8_t, uint16_t, Reg::HistogramsBinType::BIN1, Reg::HistogramsType::ACCUMULATE>(hi, values,
                                                                                                      active);
}

template <uint32_t DIGIT>
__simd_callee__ inline void PrefillHistogram(__ubuf__ uint32_t* src, uint32_t cols, Reg::RegTensor<uint16_t>& rank,
                                             Reg::RegTensor<uint32_t>& high, Reg::RegTensor<uint32_t>& middle,
                                             Reg::RegTensor<uint32_t>& digit)
{
    auto bytes = Reg::CreateMask<uint8_t, Reg::MaskPattern::ALL>();
    Reg::RegTensor<uint16_t> lo;
    Reg::RegTensor<uint16_t> hi;
    Reg::Duplicate(lo, 0U);
    Reg::Duplicate(hi, 0U);
    Reg::RegTensor<uint32_t> a0;
    Reg::RegTensor<uint32_t> a1;
    Reg::RegTensor<uint32_t> b0;
    Reg::RegTensor<uint32_t> b1;
    Reg::RegTensor<uint8_t> d0;
    Reg::RegTensor<uint8_t> d1;
    Reg::RegTensor<uint8_t> d2;
    Reg::RegTensor<uint8_t> d3;
    for (uint16_t i = 0; i < cols / HISTOGRAM_INPUTS; ++i) {
        auto* base = src + i * HISTOGRAM_INPUTS;
        Reg::LoadAlign<uint32_t, Reg::LoadDist::DIST_DINTLV_B16>(a0, a1, base);
        Reg::LoadAlign<uint32_t, Reg::LoadDist::DIST_DINTLV_B16>(b0, b1, base + HISTOGRAM_INPUTS / 2U);
        Reg::DeInterleave(d1, d0, reinterpret_cast<Reg::RegTensor<uint8_t>&>(a1),
                          reinterpret_cast<Reg::RegTensor<uint8_t>&>(b1));
        if constexpr (DIGIT == 0U) {
            PrefillAccumulate(lo, hi, d0, bytes);
        } else {
            Reg::MaskReg eq;
            Reg::Compare<uint8_t, CMPMODE::EQ>(eq, d0, reinterpret_cast<Reg::RegTensor<uint8_t>&>(high), bytes);
            if constexpr (DIGIT == 1U) {
                PrefillAccumulate(lo, hi, d1, eq);
            } else {
                Reg::MaskReg m;
                Reg::Compare<uint8_t, CMPMODE::EQ>(m, d1, reinterpret_cast<Reg::RegTensor<uint8_t>&>(middle), bytes);
                Reg::And(m, m, eq, bytes);
                Reg::DeInterleave(d3, d2, reinterpret_cast<Reg::RegTensor<uint8_t>&>(a0),
                                  reinterpret_cast<Reg::RegTensor<uint8_t>&>(b0));
                PrefillAccumulate(lo, hi, d2, m);
            }
        }
    }
    PrefillFindDigit<DIGIT == 2U>(lo, hi, rank, digit);
}

__simd_callee__ inline void PrefillThreshold(__ubuf__ uint32_t* src, uint32_t cols, Reg::RegTensor<uint32_t>& d0,
                                             Reg::RegTensor<uint32_t>& slot)
{
    static constexpr Reg::CastTrait widen = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING,
                                             RoundMode::UNKNOWN};
    auto all = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
    auto halves = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
    Reg::RegTensor<uint16_t> rank;
    Reg::RegTensor<uint32_t> d1;
    Reg::RegTensor<uint32_t> d2;
    Reg::RegTensor<uint32_t> h;
    Reg::RegTensor<uint32_t> m;
    // Cumulative histograms are ascending and one-based.
    Reg::Duplicate(rank, cols - MSA_TOPK_DEFAULT + 1U);
    PrefillHistogram<0U>(src, cols, rank, h, m, d0);
    Reg::Muls(h, d0, REPEAT_BYTE, all);
    PrefillHistogram<1U>(src, cols, rank, h, m, d1);
    Reg::Muls(m, d1, REPEAT_BYTE, all);
    PrefillHistogram<2U>(src, cols, rank, h, m, d2);
    Reg::Cast<uint32_t, uint16_t, widen>(slot, rank, halves);
    constexpr int16_t highByteShift = (sizeof(uint32_t) - 1U) * DIGIT_BITS;
    constexpr int16_t middleByteShift = highByteShift - DIGIT_BITS;
    Reg::ShiftLefts(d0, d0, highByteShift, all);
    Reg::ShiftLefts(d1, d1, middleByteShift, all);
    Reg::ShiftLefts(d2, d2, DIGIT_BITS, all);
    Reg::Or(d0, d0, d1, all);
    Reg::Or(d0, d0, d2, all);
}

template <bool EXTENDED = false, bool FROM_STAGE = false>
__simd_callee__ inline void PrefillMapColumns(__ubuf__ uint32_t* src, __ubuf__ uint32_t* dst, uint32_t cols,
                                              uint32_t valid, uint32_t first = 0U)
{
    auto all = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
    Reg::RegTensor<uint32_t> sign;
    Reg::RegTensor<uint32_t> field;
    Reg::RegTensor<uint32_t> zero;
    Reg::RegTensor<uint32_t> bits;
    Reg::RegTensor<uint32_t> flip;
    Reg::RegTensor<uint32_t> key;
    Reg::RegTensor<uint32_t> code;
    Reg::RegTensor<int32_t> offsets;
    Reg::Duplicate(sign, FLOAT_SIGN_BIT);
    constexpr uint32_t range = EXTENDED ? WINDOW_PAGES : COLUMN_RANGE;
    constexpr uint32_t highMask = 0xc0000000U;
    Reg::RegTensor<uint32_t> leading;
    if constexpr (EXTENDED) {
        Reg::Duplicate(leading, highMask);
    }
    Reg::Duplicate(field, EXTENDED ? ((SCORE_MASK << EXTRA_COLUMN_BITS) & ~highMask) : SCORE_MASK);
    Reg::Duplicate(zero, 0U);
    Reg::Arange(offsets, 0);
    Reg::Duplicate(code, range - 1U - first);
    Reg::Sub(code, code, reinterpret_cast<Reg::RegTensor<uint32_t>&>(offsets), all);
    Reg::ShiftLefts(code, code, COLUMN_SHIFT, all);
    for (uint16_t chunk = 0; chunk < cols / WORD_LANES; ++chunk) {
        auto* row = src + chunk * WORD_LANES;
        auto live = Reg::UpdateMask<uint32_t>(valid);
        if constexpr (FROM_STAGE) {
            // Clamp the raw scores before encoding. The stage flush must not clamp keys as floats.
            Reg::RegTensor<float> fill;
            Reg::Duplicate(fill, MSA_FILL_VALUE);
            Reg::LoadAlign(bits, row);
            auto& score = reinterpret_cast<Reg::RegTensor<float>&>(bits);
            Reg::Max(score, score, fill, all);
        } else {
            Reg::LoadAlign<uint32_t, Reg::DataCopyMode::DATA_BLOCK_COPY>(bits, row, 1U, live);
        }
        NormalizeTopkZero(bits, zero, all);
        Reg::ShiftRights(reinterpret_cast<Reg::RegTensor<int32_t>&>(flip),
                         reinterpret_cast<Reg::RegTensor<int32_t>&>(bits), SIGN_SHIFT, all);
        Reg::Or(flip, flip, sign, all);
        Reg::Xor(key, bits, flip, all);
        if constexpr (EXTENDED) {
            // FP16 widened to FP32 has exponent 0, [103,142] or 255.
            // Omitting exponent bits 6 and 5 maps these monotonically to
            // 0, [7,46] or 63. Keep the sign, exponent MSB and all significand bits.
            Reg::RegTensor<uint32_t> high;
            Reg::And(high, key, leading, all);
            Reg::ShiftLefts(key, key, EXTRA_COLUMN_BITS, all);
            Reg::And(key, key, field, all);
            Reg::Or(key, key, high, all);
        } else {
            Reg::And(key, key, field, all);
        }
        Reg::Or(key, key, code, all);
        if constexpr (!FROM_STAGE) {
            Reg::Select(key, key, zero, live);
        }
        Reg::StoreAlign(dst + chunk * WORD_LANES, key, all);
        Reg::Adds(code, code, 0U - (WORD_LANES << COLUMN_SHIFT), all);
    }
}

template <bool EXTENDED = false>
__simd_callee__ inline void PrefillRefineCutoff(__ubuf__ uint32_t* src, Reg::RegTensor<uint32_t>& prefix,
                                                Reg::RegTensor<uint32_t>& slot, Reg::RegTensor<uint32_t>& cutoff)
{
    auto all = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
    Reg::RegTensor<uint32_t> mask;
    Reg::RegTensor<uint32_t> group;
    Reg::RegTensor<uint32_t> ids;
    Reg::RegTensor<uint32_t> keys;
    Reg::RegTensor<uint32_t> high;
    Reg::RegTensor<uint32_t> matches;
    Reg::RegTensor<int32_t> offsets;
    Reg::MaskReg equal;
    // The high 24 bits now determine one 64-column group. Gather only that
    // group, then index equal prefixes in ascending column order.
    constexpr uint32_t range = EXTENDED ? WINDOW_PAGES : COLUMN_RANGE;
    Reg::Duplicate(mask, (range - WORD_LANES) << COLUMN_SHIFT);
    Reg::Xor(group, prefix, mask, all);
    Reg::And(group, group, mask, all);
    Reg::ShiftRights(group, group, COLUMN_SHIFT, all);
    Reg::Arange(offsets, 0);
    Reg::Add(ids, group, reinterpret_cast<Reg::RegTensor<uint32_t>&>(offsets), all);
    Reg::Gather(keys, src, ids, all);
    Reg::Duplicate(mask, PREFIX_MASK);
    Reg::And(high, keys, mask, all);
    Reg::Compare<uint32_t, CMPMODE::EQ>(equal, high, prefix, all);
    Reg::Squeeze<uint32_t, Reg::GatherMaskMode::NO_STORE_REG>(matches, keys, equal);
    Reg::Gather(cutoff, matches, slot);
}

template <bool EXTENDED = false>
__simd_callee__ inline void RankEncodedRow(__ubuf__ uint32_t* src, __ubuf__ uint32_t* ids, uint32_t cols)
{
    // The reversed column field makes the cutoff unique.
    Reg::RegTensor<uint32_t> prefix;
    Reg::RegTensor<uint32_t> slot;
    Reg::RegTensor<uint32_t> cutoff;
    Reg::RegTensor<uint32_t> keys;
    Reg::RegTensor<uint32_t> packed;
    PrefillThreshold(src, cols, prefix, slot);
    PrefillRefineCutoff<EXTENDED>(src, prefix, slot, cutoff);
    auto all = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
    Reg::RegTensor<int32_t> index;
    Reg::MaskReg keep;
    Reg::ClearSpr<AscendC::SpecialPurposeReg::AR>();
    Reg::UnalignRegForStore store;
    for (uint16_t chunk = 0; chunk < cols / WORD_LANES; ++chunk) {
        Reg::Arange(index, static_cast<int32_t>(chunk * WORD_LANES));
        Reg::LoadAlign(keys, src + chunk * WORD_LANES);
        Reg::Compare<uint32_t, CMPMODE::GE>(keep, keys, cutoff, all);
        Reg::Squeeze<uint32_t, Reg::GatherMaskMode::STORE_REG>(
            packed, reinterpret_cast<Reg::RegTensor<uint32_t>&>(index), keep);
        Reg::StoreUnAlign<uint32_t, Reg::PostLiteral::POST_MODE_UPDATE>(ids, packed, store);
    }
    Reg::StoreUnAlignPost(ids, store);
}

__simd_callee__ inline void RankOneRow(__ubuf__ uint32_t* src, __ubuf__ uint32_t* ids, uint32_t valid, uint32_t cols,
                                       uint32_t encoded)
{
    // Invalid columns map to zero. Every visible key is larger, and the
    // reversed column field makes the cutoff unique.
    // Mask padding to zero before the full-width histograms. Rows wholly in the first
    // trunk still need just four batches, even in a request with a partial tail.
    if (valid > encoded) {
        PrefillMapColumns(src + encoded, src + encoded, cols - encoded, valid - encoded, encoded);
        Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    }
    RankEncodedRow(src, ids, cols);
}

__simd_vf__ inline void EncodePrefillRow(__ubuf__ uint32_t* row, uint32_t valid, uint32_t cols)
{
    PrefillMapColumns(row, row, cols, valid);
}

__simd_vf__ inline void SelectMappedPrefill(__ubuf__ uint32_t* row, __ubuf__ uint32_t* ids, uint32_t cols)
{
    RankEncodedRow(row, ids, cols);
}

__simd_vf__ inline void SelectDecodeRows(__ubuf__ uint32_t* src, __ubuf__ uint32_t* ids, __ubuf__ uint32_t* values,
                                         uint32_t valid, uint32_t cols)
{
    constexpr uint32_t stride = MSA_TOPK_TRUNK / 2U;
    constexpr uint32_t group = 4U;
    constexpr uint32_t k = MSA_TOPK_DEFAULT;
    Reg::RegTensor<uint32_t> a;
    Reg::RegTensor<uint32_t> b;
    for (uint16_t r = 0; r < group; ++r) {
        auto* score = src + r * stride;
        auto* scratch = score + group * stride;
        PrefillMapColumns(score, scratch, cols, valid);
        Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
        RankEncodedRow(scratch, ids + r * k, cols);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    uint32_t count = k;
    auto keep = Reg::UpdateMask<uint32_t>(count);
    for (uint16_t r = 0; r < group; ++r) {
        Reg::LoadAlign<uint32_t, Reg::DataCopyMode::DATA_BLOCK_COPY>(a, ids + r * k, 1U, keep);
        Reg::Gather(b, src + r * stride, a, keep);
        Reg::StoreAlign(values + r * k, b, keep);
    }
}

// If every visible block is selected, its output position is its page index.
// Keep padding separate from score order, including the sign of an input zero.
__simd_vf__ inline void KeepDecodeRows(__ubuf__ uint32_t* src, __ubuf__ uint32_t* ids, __ubuf__ uint32_t* values,
                                       uint32_t valid, uint32_t step, uint32_t n)
{
    constexpr uint32_t k = MSA_TOPK_DEFAULT;
    uint32_t lanes = k;
    auto output = Reg::UpdateMask<uint32_t>(lanes);
    auto live = Reg::UpdateMask<uint32_t>(valid);
    Reg::RegTensor<int32_t> order;
    Reg::RegTensor<uint32_t> index;
    Reg::RegTensor<uint32_t> empty;
    Reg::RegTensor<float> fill;
    Reg::RegTensor<uint32_t> score;
    Reg::RegTensor<uint32_t> result;
    Reg::Arange(order, 0);
    Reg::Duplicate(empty, UINT32_MAX);
    Reg::Duplicate(fill, MSA_FILL_VALUE);
    Reg::Select(index, reinterpret_cast<Reg::RegTensor<uint32_t>&>(order), empty, live);
    for (uint16_t i = 0; i < n; ++i) {
        Reg::LoadAlign<uint32_t, Reg::DataCopyMode::DATA_BLOCK_COPY>(score, src + i * step, 1U, live);
        Reg::Select(result, score, reinterpret_cast<Reg::RegTensor<uint32_t>&>(fill), live);
        Reg::StoreAlign(ids + i * k, index, output);
        Reg::StoreAlign(values + i * k, result, output);
    }
}

__simd_vf__ inline void RankWindowRows(__ubuf__ uint32_t* src, __ubuf__ uint32_t* scratch, __ubuf__ uint32_t* ids,
                                       __ubuf__ uint32_t* values, uint32_t valid, uint32_t step, uint32_t n,
                                       uint32_t cols)
{
    constexpr uint32_t k = MSA_TOPK_DEFAULT;
    Reg::RegTensor<uint32_t> a;
    Reg::RegTensor<uint32_t> b;
    for (uint16_t r = 0; r < n; ++r) {
        // Keep the original FP32 values intact for the final gather.
        PrefillMapColumns<true>(src + r * step, scratch + r * cols, cols, valid);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    for (uint16_t r = 0; r < n; ++r) {
        RankEncodedRow<true>(scratch + r * cols, ids + r * k, cols);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    uint32_t count = k;
    auto keep = Reg::UpdateMask<uint32_t>(count);
    for (uint16_t r = 0; r < n; ++r) {
        Reg::LoadAlign<uint32_t, Reg::DataCopyMode::DATA_BLOCK_COPY>(a, ids + r * k, 1U, keep);
        Reg::Gather(b, src + r * step, a, keep);
        Reg::StoreAlign(values + r * k, b, keep);
    }
}

__aicore__ inline void SelectWindowRows(__ubuf__ uint32_t* src, __ubuf__ uint32_t* scratch, __ubuf__ uint32_t* ids,
                                        __ubuf__ uint32_t* values, uint32_t valid, uint32_t step, uint32_t n)
{
    if (valid <= MSA_TOPK_DEFAULT) {
        KeepDecodeRows(src, ids, values, valid, step, n);
        return;
    }
    // Private rows are interleaved by head. A GM gather packs complete histograms instead.
    const uint32_t cols = valid <= HISTOGRAM_INPUTS ? HISTOGRAM_INPUTS : step;
    RankWindowRows(src, scratch, ids, values, valid, step, n, cols);
}

__simd_vf__ inline void SelectLocalRows(__ubuf__ uint32_t* src, __ubuf__ uint32_t* scratch, __ubuf__ uint32_t* ids,
                                        __ubuf__ uint32_t* values, uint32_t valid, uint32_t heads, uint32_t n)
{
    constexpr uint32_t rows = MSA_MXFP4_GROUPED_Q_LEN / MSA_AIV_PER_AIC;
    constexpr uint32_t step = HISTOGRAM_INPUTS;
    constexpr uint32_t k = MSA_TOPK_DEFAULT;
    constexpr uint32_t cols = HISTOGRAM_INPUTS;
    Reg::RegTensor<uint32_t> a;
    Reg::RegTensor<uint32_t> b;
    for (uint16_t r = 0; r < n; ++r) {
        // Keep the original FP32 values intact for the final gather.
        PrefillMapColumns(src + ((r % rows) * heads + r / rows) * step, scratch + r * cols, cols, valid);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    for (uint16_t r = 0; r < n; ++r) {
        RankEncodedRow(scratch + r * cols, ids + r * k, cols);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    uint32_t count = k;
    auto keep = Reg::UpdateMask<uint32_t>(count);
    for (uint16_t r = 0; r < n; ++r) {
        Reg::LoadAlign<uint32_t, Reg::DataCopyMode::DATA_BLOCK_COPY>(a, ids + r * k, 1U, keep);
        Reg::Gather(b, src + ((r % rows) * heads + r / rows) * step, a, keep);
        Reg::StoreAlign(values + r * k, b, keep);
    }
}

// The first query sees at least K pages. If the last query also sees K, every row keeps all pages.
__simd_vf__ inline void KeepAllPages(__ubuf__ int32_t* ids, uint16_t rows)
{
    uint32_t lanes = MSA_TOPK_DEFAULT;
    auto keep = Reg::UpdateMask<int32_t>(lanes);
    Reg::RegTensor<int32_t> order;
    Reg::Arange(order, 0);
    for (uint16_t r = 0; r < rows; ++r) {
        Reg::StoreAlign(ids + r * MSA_TOPK_DEFAULT, order, keep);
    }
}

__simd_vf__ inline void SelectPrefillRows(__ubuf__ uint32_t* src, __ubuf__ uint32_t* ids, uint32_t visible,
                                          uint16_t rows, uint32_t encoded)
{
    for (uint16_t r = 0; r < rows; ++r) {
        const uint32_t valid = (visible + r + MSA_BLOCK_SIZE - 1U) / MSA_BLOCK_SIZE;
        const uint32_t batches = (valid + HISTOGRAM_INPUTS - 1U) / HISTOGRAM_INPUTS;
        RankOneRow(src + r * RANK_COLS, ids + r * MSA_TOPK_DEFAULT, valid, batches * HISTOGRAM_INPUTS, encoded);
    }
}

// All shards of a request must agree on which columns are encoded.
// Only complete histograms visible to the very first query can use this representation.
__aicore__ inline uint32_t EncodedDecodeColumns(uint32_t kv)
{
    const uint32_t first = MsaCeilDiv(kv - MSA_MXFP4_GROUPED_Q_LEN + 1U, MSA_BLOCK_SIZE);
    return first - first % HISTOGRAM_INPUTS;
}

__simd_vf__ inline void EncodeDecodeStripe(__ubuf__ uint32_t* src, uint16_t rows, uint32_t first)
{
    for (uint16_t r = 0; r < rows; ++r) {
        auto* row = src + r * HISTOGRAM_INPUTS;
        PrefillMapColumns<false, true>(row, row, WORD_LANES, WORD_LANES, first);
    }
}

__simd_vf__ inline void SelectGroupedRows(__ubuf__ uint32_t* src, __ubuf__ uint32_t* ids, uint32_t cols, uint16_t rows)
{
    for (uint16_t r = 0; r < rows; ++r) {
        RankEncodedRow(src + r * RANK_COLS, ids + r * MSA_TOPK_DEFAULT, cols);
    }
}

} // namespace UniformRadixTop16

// Rank one completed task at a time. The scratch area follows both wide score pings
// and the active row-max stage. It is unused by the packed FP4 input path.
class MsaPrefillRankStream {
    // Three full 1280-column rows leave the reserved VF stack and runtime area untouched.
    static constexpr uint32_t GROUP = 3U;
    static constexpr uint32_t COLS = UniformRadixTop16::RANK_COLS;
    static constexpr uint32_t K = MSA_TOPK_DEFAULT;
    static constexpr uint32_t SHORT_SHARD_CHUNKS = 4U;
    static constexpr uint32_t PAIR_PERIOD = 2U;
    static constexpr uint32_t SINGLE_PERIOD = 3U;
    static constexpr uint32_t LANES = UniformRadixTop16::WORD_LANES;
    // Keep the ranking event separate from the stage writer. This local event can span several score windows.
    static constexpr int32_t RANK_EVENT = EVENT_ID5;
    static_assert(GROUP <= LANES && K % MSA_FP32_PER_BLOCK == 0U);

public:
    static constexpr uint32_t BUFFER_BYTES = (GROUP * (COLS + K) + LANES) * sizeof(float);

    __aicore__ inline void Init(const AscendC::LocalTensor<float>& buffer, const AscendC::GlobalTensor<float>& scores,
                                const AscendC::GlobalTensor<int32_t>& indices, GM_ADDR count, uint32_t stride,
                                bool keepCurrent)
    {
        keepCurrent_ = keepCurrent;
        rankUb_ = buffer;
        gScores_ = scores;
        gIndices_ = indices;
        hasCount_ = count != nullptr;
        if (hasCount_) {
            gCount_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(count));
        }
        stride_ = stride;
    }

    // A disabled stream leaves the normal score output untouched. Otherwise only
    // the aligned prefix containing the request's effective pages is consumed.
    __aicore__ inline uint32_t ReadColumns(const MsaTask& task) const
    {
        if (stride_ == 0U) {
            return UINT32_MAX;
        }
        const uint32_t pages = MsaCeilDiv(static_cast<uint32_t>(task.kvLen), MSA_BLOCK_SIZE);
        return MsaAlignUpPow2(pages, MSA_FP32_PER_BLOCK);
    }

    // Return the current Cube ping before advancing the previous tile's TopK.
    __aicore__ inline void Step(uint32_t seq, uint32_t chunks = 1U, bool longPair = false)
    {
        if (mapped_) {
            EmitMapped();
            return;
        }
        if (remaining_ != 0U && chunks > SHORT_SHARD_CHUNKS) {
            // On a short shard, use each returned slot to finish the previous tile.
            SelectRows(1U);
            return;
        }
        // Encode one previous row after returning the current ping. Select on the next window.
        const uint32_t period = (longPair || chunks > 1U) ? PAIR_PERIOD : SINGLE_PERIOD;
        if (remaining_ != 0U && seq % period == 0U) {
            StartMapped();
        }
    }

    __aicore__ inline void EndTask(const MsaTask& task, uint32_t subIdx, bool last)
    {
        if (stride_ == 0U) {
            return;
        }
        Drain();
        // Only the last wave may split KV. Each participant owns a disjoint
        // interval of complete rows, subdivided between the two AIVs.
        uint32_t first = 0U;
        uint32_t end = task.mActual;
        if (task.sChunks > 1U) {
            first = task.mActual * task.sChunkIdx / task.sChunks;
            end = task.mActual * (task.sChunkIdx + 1U) / task.sChunks;
        }
        const uint32_t rows = end - first;
        uint32_t m0 = 0U;
        uint32_t m1 = 0U;
        MsaC2UbGroupSplit(rows, 1U, m0, m1);
        const uint32_t split = MsaMinU32(m0, rows);
        const uint32_t lo = first + (subIdx == 0U ? 0U : split);
        const uint32_t hi = first + (subIdx == 0U ? split : rows);
        // Match FlushStageRows. A borrowed prefix is ranked by the preceding
        // task. Intersect after assigning AIVs so no local producer changes.
        constexpr uint32_t tileRows = MSA_ROW_TILE_M / 2U;
        const uint32_t skip = MsaCeilDiv(task.mStart, tileRows) * tileRows - task.mStart;
        const uint32_t owned = MsaMinU32(hi, MsaMaxU32(lo, skip));
        const uint32_t start = task.mStart + owned;
        remaining_ = hi - owned;
        base_ = task.cuQStart + start;
        visible_ = task.kvLen - task.qLen + start + 1U;
        // The stride and the row copy end on 32-byte boundaries. Fetching the padded
        // histogram width here could read the following row or run past the last one.
        readCols_ = ReadColumns(task);
        // Only KV-split rows depend on other producers. Finish a private last
        // tile while the remaining cores are still computing the split wave.
        if (!last && remaining_ != 0U) {
            Fetch();
        } else if (last && task.sChunks == 1U) {
            Finish();
        }
    }

    __aicore__ inline void Finish()
    {
        if (remaining_ != 0U) {
            Fetch();
            Drain();
            // Drain only needs to finish the final index and count writes.
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(RANK_EVENT);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(RANK_EVENT);
        }
    }

private:
    __aicore__ inline void Drain()
    {
        if (mapped_) {
            EmitMapped();
        }
        while (remaining_ != 0U) {
            SelectRows(group_ - row_);
        }
    }

    __aicore__ inline void Fetch()
    {
        row_ = 0U;
        // Stride in DataCopyPad is in bytes. Fall back to a single row for large gaps.
        const uint32_t gap = stride_ - readCols_;
        group_ = gap > UINT32_MAX / sizeof(float) ? 1U : MsaMinU32(GROUP, remaining_);
        const uint32_t skip = group_ == 1U ? 0U : gap * sizeof(float);
        // GM stride is measured in bytes. The UB gap uses whole 32-byte blocks.
        const uint32_t pad = (COLS - readCols_) / MSA_FP32_PER_BLOCK;
        const uint32_t bytes = readCols_ * sizeof(float);
        const AscendC::DataCopyExtParams copy{static_cast<uint16_t>(group_), bytes, skip, pad, 0U};
        // Publish completed score writes and wait for the previous group's output DMA.
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(RANK_EVENT);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(RANK_EVENT);
        AscendC::DataCopyPad(rankUb_, gScores_[base_ * stride_], copy, AscendC::DataCopyPadExtParams<float>{});
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(RANK_EVENT);
    }

    __aicore__ inline void PrepareGroup()
    {
        if (row_ != 0U) {
            return;
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(RANK_EVENT);
        if (!keepCurrent_) {
            return;
        }
        // HasCausalStarts checks kvLen >= qLen, so visible_ = kvLen - qLen + start + 1 is positive.
        // Boost only the last visible page of each row before radix encoding.
        for (uint32_t r = 0U; r < group_; ++r) {
            const uint32_t page = (visible_ + r - 1U) / MSA_BLOCK_SIZE;
            const uint32_t lane = page % MSA_FP32_PER_BLOCK;
            uint64_t mask[MSA_VEC_MASK_WORDS] = {1ULL << lane, 0U};
            AscendC::Duplicate<float>(rankUb_[r * COLS + page - lane], MSA_LOCAL_SCORE_LOCAL, mask, 1, 1, 0);
        }
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void StartMapped()
    {
        PrepareGroup();
        auto words = rankUb_.template ReinterpretCast<uint32_t>();
        const uint32_t valid = MsaCeilDiv(visible_ + row_, MSA_BLOCK_SIZE);
        mappedCols_ = valid <= MSA_TOPK_TRUNK ? MSA_TOPK_TRUNK : COLS;
        UniformRadixTop16::EncodePrefillRow(reinterpret_cast<__ubuf__ uint32_t*>(words[row_ * COLS].GetPhyAddr()),
                                            valid, mappedCols_);
        AscendC::PipeBarrier<PIPE_V>();
        mapped_ = true;
    }

    __aicore__ inline void EmitMapped()
    {
        auto words = rankUb_.template ReinterpretCast<uint32_t>();
        auto ids = words[GROUP * COLS];
        UniformRadixTop16::SelectMappedPrefill(reinterpret_cast<__ubuf__ uint32_t*>(words[row_ * COLS].GetPhyAddr()),
                                               reinterpret_cast<__ubuf__ uint32_t*>(ids[row_ * K].GetPhyAddr()),
                                               mappedCols_);
        mapped_ = false;
        Advance(1U);
    }

    __aicore__ inline void SelectRows(uint32_t rows)
    {
        PrepareGroup();
        auto words = rankUb_.template ReinterpretCast<uint32_t>();
        auto ids = words[GROUP * COLS];
        UniformRadixTop16::SelectPrefillRows(reinterpret_cast<__ubuf__ uint32_t*>(words[row_ * COLS].GetPhyAddr()),
                                             reinterpret_cast<__ubuf__ uint32_t*>(ids[row_ * K].GetPhyAddr()),
                                             visible_ + row_, static_cast<uint16_t>(rows), 0U);
        Advance(rows);
    }

    __aicore__ inline void Advance(uint32_t rows)
    {
        auto words = rankUb_.template ReinterpretCast<uint32_t>();
        auto ids = words[GROUP * COLS];
        row_ += rows;
        if (row_ == group_) {
            StoreGroup(ids.template ReinterpretCast<int32_t>());
            remaining_ -= group_;
            visible_ += group_;
            base_ += group_;
            if (remaining_ != 0U) {
                Fetch();
            }
        }
    }

    __aicore__ inline void StoreGroup(const AscendC::LocalTensor<int32_t>& ids)
    {
        auto counts = ids[GROUP * K];
        // The admission check guarantees at least K visible pages even for the first causal row.
        if (hasCount_) {
            AscendC::Duplicate(counts, static_cast<int32_t>(K), LANES);
        }
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(RANK_EVENT);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(RANK_EVENT);
        AscendC::DataCopyExtParams indexCopy{1U, group_ * K * static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U};
        AscendC::DataCopyPad(gIndices_[base_ * K], ids, indexCopy);
        if (hasCount_) {
            AscendC::DataCopyExtParams copy{};
            copy.blockCount = 1U;
            copy.blockLen = group_ * sizeof(int32_t);
            AscendC::DataCopyPad(gCount_[base_], counts, copy);
        }
    }

    AscendC::LocalTensor<float> rankUb_;
    AscendC::GlobalTensor<float> gScores_;
    AscendC::GlobalTensor<int32_t> gIndices_;
    AscendC::GlobalTensor<int32_t> gCount_;
    uint64_t base_ = 0U;
    bool keepCurrent_ = false;
    uint32_t stride_ = 0U;
    uint32_t visible_ = 0U;
    uint32_t readCols_ = 0U;
    uint32_t remaining_ = 0U;
    uint32_t group_ = 0U;
    uint32_t row_ = 0U;
    uint32_t mappedCols_ = 0U;
    bool mapped_ = false;
    bool hasCount_ = false;
};

template <>
struct MsaLocalRankState<true> {
    static constexpr uint32_t WIDTH = UniformRadixTop16::HISTOGRAM_INPUTS;
    static constexpr uint32_t GROUP = MSA_MXFP4_GROUPED_Q_LEN / MSA_AIV_PER_AIC;
    static constexpr uint32_t MAX_ROWS = MSA_M_ALIGN;
    static_assert(MAX_ROWS % GROUP == 0U);
    // Reuse the 64-row score area. Keep the first task, the next task and
    // the radix keys in disjoint 16-row tiles, followed by ids, values and counts.
    static constexpr uint32_t TILE_WORDS = MAX_ROWS * WIDTH;
    static constexpr uint32_t K = MSA_TOPK_DEFAULT;
    static constexpr uint32_t KEY_OFFSET = 2U * TILE_WORDS;
    static constexpr uint32_t INDEX_OFFSET = KEY_OFFSET + TILE_WORDS;
    static constexpr uint32_t VALUE_OFFSET = INDEX_OFFSET + MAX_ROWS * K;
    static constexpr uint32_t COUNT_OFFSET = VALUE_OFFSET + MAX_ROWS * K;
    static constexpr uint32_t WORDS = COUNT_OFFSET + (MAX_ROWS / GROUP) * MSA_FP32_PER_BLOCK;

    // Only the first wave can retain a whole request. A ragged prefix or a
    // split request must use the shared scores and the ordinary TopK path.
    __aicore__ inline uint32_t LocalTokens(const MsaIndexScoreTilingData* t, const AscendC::GlobalTensor<int32_t>& q,
                                           const AscendC::GlobalTensor<int32_t>& kv, uint32_t cores)
    {
        constexpr uint32_t tokens = MSA_MXFP4_GROUPED_Q_LEN;
        const uint32_t capacity = MsaMinU32(WIDTH, MsaMinU32(t->tableWidth, t->maxBlocksPerBatch));
        if (t->kvChunks != 1U || t->batch >= MSA_TOPK_LEN_CAP || capacity == 0U || t->strideOutToken < capacity ||
            t->scoreBlockStride < capacity || (t->qMaxSeq != 0U && t->qMaxSeq < tokens)) {
            return 0U;
        }
        const uint32_t active = static_cast<uint32_t>(q.GetValue(t->batch));
        const uint32_t owned = MsaMinU32(active / tokens, cores);
        if (active > t->totalQ || owned == 0U) {
            return 0U;
        }
        // Every increment is in [0, tokens] and q[0] is zero. A full prefix at
        // the last complete slot forces all preceding increments to be tokens.
        const uint32_t filled = active / tokens;
        if (static_cast<uint32_t>(q.GetValue(filled)) != filled * tokens ||
            (filled < t->batch && static_cast<uint32_t>(q.GetValue(filled + 1U)) != active)) {
            return 0U;
        }
        // One unsigned comparison covers empty, negative and over-long requests.
        // Compute the maximum before branching so all lanes take the same path.
        uint32_t last = 0U;
        uint32_t b = 0U;

        if (reinterpret_cast<uint64_t>(kv.GetPhyAddr()) % alignof(uint64_t) == 0U) {
            const auto two = kv.ReinterpretCast<uint64_t>();
            constexpr uint32_t shift = 32U;
            for (; b + 1U < owned; b += 2U) {
                const uint64_t both = two.GetValue(b / 2U);
                last = MsaMaxU32(last, static_cast<uint32_t>(both) - 1U);
                last = MsaMaxU32(last, static_cast<uint32_t>(both >> shift) - 1U);
            }
        }
        for (; b < owned; ++b) {
            last = MsaMaxU32(last, static_cast<uint32_t>(kv.GetValue(b)) - 1U);
        }
        return last < capacity * MSA_BLOCK_SIZE ? owned * tokens : 0U;
    }

    __aicore__ inline void SelectSuffix(const MsaIndexScoreTilingData* t, const AscendC::GlobalTensor<float>& scores,
                                        AscendC::GlobalTensor<int32_t>& indices, AscendC::GlobalTensor<float>& values,
                                        const AscendC::GlobalTensor<int32_t>& q,
                                        const AscendC::GlobalTensor<int32_t>& kv,
                                        const AscendC::LocalTensor<float>& buffer, GM_ADDR count)
    {
        if (localTokens_ < t->totalQ) {
            MsaIndexScoreTopk topk;
            topk.RunWindow(t, scores, indices, values, q, kv, localTokens_, buffer, count);
        }
    }

    __aicore__ inline void KeepLocal(const AscendC::LocalTensor<float>& stage, const MsaTask& task, uint32_t heads,
                                     uint32_t sub)
    {
        stage_ = stage;
        heads_ = heads;
        valid_ = task.visibleEndBlk;
        token_ = task.cuQStart + sub * GROUP;
        AscendC::Maxs<float>(stage_, stage_, MSA_FILL_VALUE, static_cast<int32_t>(heads * GROUP * WIDTH));
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void RankLocal()
    {
        if (nextHead_ >= heads_) {
            return;
        }
        const uint32_t head = nextHead_++;
        auto* buf = reinterpret_cast<__ubuf__ uint32_t*>(stage_.GetPhyAddr());
        auto* out = buf + INDEX_OFFSET + head * GROUP * K;
        UniformRadixTop16::SelectWindowRows(buf + head * WIDTH, buf + KEY_OFFSET + head * GROUP * WIDTH, out,
                                            out + MAX_ROWS * K, valid_, heads_ * WIDTH, GROUP);
    }

    __aicore__ inline void FinishLocal(uint32_t total, AscendC::GlobalTensor<int32_t>& indices,
                                       AscendC::GlobalTensor<float>& values, GM_ADDR counts)
    {
        if (heads_ == 0U) {
            return;
        }
        if (nextHead_ == 0U && valid_ > K) {
            auto* buf = reinterpret_cast<__ubuf__ uint32_t*>(stage_.GetPhyAddr());
            auto* out = buf + INDEX_OFFSET;
            UniformRadixTop16::SelectLocalRows(buf, buf + KEY_OFFSET, out, out + MAX_ROWS * K, valid_, heads_,
                                               heads_ * GROUP);
            nextHead_ = heads_;
        }
        while (nextHead_ < heads_) {
            RankLocal();
        }
        auto ids = stage_[INDEX_OFFSET].ReinterpretCast<int32_t>();
        auto val = stage_[VALUE_OFFSET];
        auto countUb = stage_[COUNT_OFFSET].ReinterpretCast<int32_t>();
        AscendC::Duplicate(countUb, static_cast<int32_t>(MsaMinU32(valid_, K)),
                           (MAX_ROWS / GROUP) * MSA_FP32_PER_BLOCK);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::DataCopyExtParams copy{};
        copy.blockCount = static_cast<uint16_t>(heads_);
        copy.blockLen = GROUP * K * sizeof(int32_t);
        copy.dstStride = (total - GROUP) * K * sizeof(int32_t);
        AscendC::DataCopyPad(indices[token_ * K], ids, copy);
        AscendC::DataCopyPad(values[token_ * K], val, copy);
        if (counts != nullptr) {
            // Each count row in UB occupies one 32 byte block.
            AscendC::GlobalTensor<int32_t> count;
            count.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(counts));
            copy.blockLen = GROUP * sizeof(int32_t);
            copy.dstStride = (total - GROUP) * sizeof(int32_t);
            AscendC::DataCopyPad(count[token_], countUb, copy);
        }
        heads_ = 0U;
    }
    AscendC::LocalTensor<float> stage_;
    uint32_t localTokens_ = 0U;
    uint32_t heads_ = 0U;
    uint32_t nextHead_ = 0U;
    uint32_t valid_ = 0U;
    uint32_t token_ = 0U;
};

template <>
struct MsaPrefillRankState<true> {
    MsaPrefillRankStream rank_;
};
} // namespace MsaIndexScoreNs
#endif
#endif // MSA_PREFILL_TOPK_ARCH35_H
