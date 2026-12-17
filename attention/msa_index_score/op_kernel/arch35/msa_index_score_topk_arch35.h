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
 * \file msa_index_score_topk_arch35.h
 * \brief 阶段 B：在已写好的 fp32 score 行上做 TopK。
 *        入选集合按分数从高到低，同分保留更小列号。
 *        写出时列号小于 tailStart 的在前（列号升序），尾块列号接在后面。
 *        选择用 Sort32 一次排完一行（或 MSA_TOPK_SORT_CHUNK 列一块再合并），不再对每个候选重扫 k 项。
 */

#ifndef MSA_INDEX_SCORE_TOPK_ARCH35_H
#define MSA_INDEX_SCORE_TOPK_ARCH35_H

#include "kernel_operator.h"
#include "../msa_index_score_common.h"

namespace MsaIndexScoreNs {

struct MsaTopkCand {
    float score;
    int32_t index;
};

// Block16 has a separate selector. Only the packed MXFP4 recipe uses the block128 fast path.
#if defined(ORIG_DTYPE_QUERY) && defined(ORIG_DTYPE_KEY) && defined(DT_FLOAT4_E2M1) && \
    ORIG_DTYPE_QUERY == DT_FLOAT4_E2M1 && ORIG_DTYPE_KEY == DT_FLOAT4_E2M1
#define MSA_COMPILE_MXFP4_TOPK16
#endif

#if defined(MSA_COMPILE_MXFP4_TOPK16)
// Uniform block128 stages contain widened FP16 maxima, signed zero, and FP32 fill/local/init.
// Their distinct IEEE bit patterns remain distinct after dropping the low eight ordered bits.
namespace UniformRadixTop16 {
using namespace AscendC;
using MsaTopk32Gather::StoreHistogram;

__simd_vf__ inline void SelectDecodeRows(__ubuf__ uint32_t* src, __ubuf__ uint32_t* ids, __ubuf__ uint32_t* values,
                                         uint32_t valid, uint32_t cols);

__aicore__ inline void SelectWindowRows(__ubuf__ uint32_t* src, __ubuf__ uint32_t* scratch, __ubuf__ uint32_t* ids,
                                        __ubuf__ uint32_t* values, uint32_t valid, uint32_t step, uint32_t n);

constexpr uint32_t WORD_LANES = MSA_FP32_PER_REPEAT;
constexpr uint32_t HISTOGRAM_INPUTS = WORD_LANES * sizeof(uint32_t) / sizeof(uint8_t);
constexpr int16_t DIGIT_BITS = 8;
constexpr uint32_t HISTOGRAM_BINS = 1U << DIGIT_BITS;
constexpr uint16_t HISTOGRAM_BATCHES_PER_ROW = MSA_TOPK_TRUNK / HISTOGRAM_INPUTS;
// Exact FP16 scores use 17 order bits after removing two redundant exponent bits.
constexpr uint32_t WINDOW_PAGES = MSA_MXFP4_RANK_PAGES;
constexpr uint16_t ROW_VECTORS = MSA_TOPK_TRUNK / WORD_LANES;
constexpr uint32_t FLOAT_SIGN_BIT = 0x80000000U;
constexpr uint32_t ALL_KEY_BITS = 0xffffffffU;

// Numeric ties must be resolved by column, even when FP16 underflow produced opposite signed zeros.
// Only the temporary ordering key changes. Gather still reads the original score.
__simd_callee__ inline void NormalizeTopkZero(Reg::RegTensor<uint32_t>& bits, Reg::RegTensor<uint32_t>& zero,
                                              Reg::MaskReg& all)
{
    Reg::MaskReg negativeZero;
    Reg::Compares<uint32_t, CMPMODE::EQ>(negativeZero, bits, FLOAT_SIGN_BIT, all);
    Reg::Select(bits, zero, bits, negativeZero);
}

constexpr uint32_t COUNT_IN_RANK = 2U * WORD_LANES;
constexpr uint32_t RANK_IN_HIST = 4U * HISTOGRAM_BINS;

__simd_callee__ inline void PackedHistogramsFirstVFImpl(__ubuf__ uint32_t* histogramsBuf, __ubuf__ uint32_t* inputBuf,
                                                        uint16_t vfLoop)
{
    Reg::MaskReg pregB32Reg0 = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
    Reg::MaskReg pregB16Reg0 = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
    Reg::MaskReg pregB8Reg0 = Reg::CreateMask<uint8_t, Reg::MaskPattern::ALL>();
    // 计算直方图cout0 0-127 cout1 128-255
    Reg::RegTensor<uint16_t> cout0;
    Reg::RegTensor<uint16_t> cout1;
    Reg::Duplicate(cout0, 0);
    Reg::Duplicate(cout1, 0);
    Reg::RegTensor<uint32_t> cout0U32Even;
    Reg::RegTensor<uint32_t> cout0U32Odd;
    Reg::RegTensor<uint32_t> cout1U32Even;
    Reg::RegTensor<uint32_t> cout1U32Odd;
    // 32bit 高16bit
    Reg::RegTensor<uint32_t> vreg0U16;
    // 32bit 低16bit
    Reg::RegTensor<uint32_t> vreg1U16;
    Reg::RegTensor<uint32_t> vreg2U16;
    Reg::RegTensor<uint32_t> vreg3U16;
    Reg::RegTensor<uint8_t> vreg0;
    Reg::RegTensor<uint8_t> vreg1;
    Reg::RegTensor<uint8_t> vreg2;
    Reg::RegTensor<uint8_t> vreg3;
    for (uint16_t i = 0; i < vfLoop; ++i) {
        Reg::LoadAlign<uint32_t, Reg::LoadDist::DIST_DINTLV_B16>(vreg1U16, vreg0U16, inputBuf + i * HISTOGRAM_INPUTS);
        Reg::LoadAlign<uint32_t, Reg::LoadDist::DIST_DINTLV_B16>(
            vreg3U16, vreg2U16, inputBuf + i * HISTOGRAM_INPUTS + HISTOGRAM_INPUTS / 2U);
        Reg::DeInterleave(vreg1, vreg0, (Reg::RegTensor<uint8_t>&)vreg0U16, (Reg::RegTensor<uint8_t>&)vreg2U16);
        Reg::Histograms<uint8_t, uint16_t, Reg::HistogramsBinType::BIN0, Reg::HistogramsType::ACCUMULATE>(cout0, vreg0,
                                                                                                          pregB8Reg0);
        Reg::Histograms<uint8_t, uint16_t, Reg::HistogramsBinType::BIN1, Reg::HistogramsType::ACCUMULATE>(cout1, vreg0,
                                                                                                          pregB8Reg0);
    }
    StoreHistogram(histogramsBuf, cout0, cout1, cout0U32Even, cout0U32Odd, cout1U32Even, cout1U32Odd, pregB16Reg0,
                   pregB32Reg0);
}

__simd_callee__ inline void PackedHistogramsSecondVFImpl(__ubuf__ uint32_t* histogramsBuf, __ubuf__ uint32_t* inputBuf,
                                                         __ubuf__ uint32_t* idx0Buf, uint16_t vfLoop)
{
    Reg::MaskReg pregB32Reg2 = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
    Reg::MaskReg pregB16Reg1 = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
    Reg::MaskReg pregB8Reg1 = Reg::CreateMask<uint8_t, Reg::MaskPattern::ALL>();
    // 计算直方图0-127 128-255
    Reg::RegTensor<uint16_t> cout0;
    Reg::RegTensor<uint16_t> cout1;
    Reg::Duplicate(cout0, 0);
    Reg::Duplicate(cout1, 0);
    Reg::RegTensor<uint32_t> cout0U32Even;
    Reg::RegTensor<uint32_t> cout0U32Odd;
    Reg::RegTensor<uint32_t> cout1U32Even;
    Reg::RegTensor<uint32_t> cout1U32Odd;
    Reg::RegTensor<uint32_t> idx0;
    Reg::LoadAlign<uint32_t, Reg::LoadDist::DIST_BRC_B8>(idx0, idx0Buf);
    Reg::RegTensor<uint32_t> vreg0U16;
    Reg::RegTensor<uint32_t> vreg1U16;
    Reg::RegTensor<uint32_t> vreg2U16;
    Reg::RegTensor<uint32_t> vreg3U16;
    Reg::RegTensor<uint8_t> vreg0;
    Reg::RegTensor<uint8_t> vreg1;
    Reg::RegTensor<uint8_t> vreg2;
    Reg::RegTensor<uint8_t> vreg3;
    for (uint16_t i = 0; i < vfLoop; ++i) {
        Reg::LoadAlign<uint32_t, Reg::LoadDist::DIST_DINTLV_B16>(vreg1U16, vreg0U16, inputBuf + i * HISTOGRAM_INPUTS);
        Reg::LoadAlign<uint32_t, Reg::LoadDist::DIST_DINTLV_B16>(
            vreg3U16, vreg2U16, inputBuf + i * HISTOGRAM_INPUTS + HISTOGRAM_INPUTS / 2U);
        Reg::DeInterleave(vreg1, vreg0, (Reg::RegTensor<uint8_t>&)vreg0U16, (Reg::RegTensor<uint8_t>&)vreg2U16);
        Reg::MaskReg pregEQ = Reg::CreateMask<uint8_t, Reg::MaskPattern::ALL>();
        Reg::Compare<uint8_t, CMPMODE::EQ>(pregEQ, vreg0, (Reg::RegTensor<uint8_t>&)idx0, pregB8Reg1);
        Reg::Histograms<uint8_t, uint16_t, Reg::HistogramsBinType::BIN0, Reg::HistogramsType::ACCUMULATE>(cout0, vreg1,
                                                                                                          pregEQ);
        Reg::Histograms<uint8_t, uint16_t, Reg::HistogramsBinType::BIN1, Reg::HistogramsType::ACCUMULATE>(cout1, vreg1,
                                                                                                          pregEQ);
    }
    StoreHistogram(histogramsBuf, cout0, cout1, cout0U32Even, cout0U32Odd, cout1U32Even, cout1U32Odd, pregB16Reg1,
                   pregB32Reg2);
}

__simd_callee__ inline void PackedHistogramsThirdVFImpl(__ubuf__ uint32_t* histogramsBuf, __ubuf__ uint32_t* inputBuf,
                                                        __ubuf__ uint32_t* idx0Buf, __ubuf__ uint32_t* idx1Buf,
                                                        uint16_t vfLoop)
{
    Reg::MaskReg pregB32Reg4 = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
    Reg::MaskReg pregB16Reg2 = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
    Reg::MaskReg pregB8Reg2 = Reg::CreateMask<uint8_t, Reg::MaskPattern::ALL>();
    // 计算直方图0-127 128-255
    Reg::RegTensor<uint16_t> cout0;
    Reg::RegTensor<uint16_t> cout1;
    Reg::Duplicate(cout0, 0);
    Reg::Duplicate(cout1, 0);
    Reg::RegTensor<uint32_t> cout0U32Even;
    Reg::RegTensor<uint32_t> cout0U32Odd;
    Reg::RegTensor<uint32_t> cout1U32Even;
    Reg::RegTensor<uint32_t> cout1U32Odd;
    Reg::RegTensor<uint32_t> idx0;
    Reg::RegTensor<uint32_t> idx1;
    Reg::LoadAlign<uint32_t, Reg::LoadDist::DIST_BRC_B8>(idx0, idx0Buf);
    Reg::LoadAlign<uint32_t, Reg::LoadDist::DIST_BRC_B8>(idx1, idx1Buf);
    Reg::RegTensor<uint32_t> vreg0U16;
    Reg::RegTensor<uint32_t> vreg1U16;
    Reg::RegTensor<uint32_t> vreg2U16;
    Reg::RegTensor<uint32_t> vreg3U16;
    Reg::RegTensor<uint8_t> vreg0;
    Reg::RegTensor<uint8_t> vreg1;
    Reg::RegTensor<uint8_t> vreg2;
    Reg::RegTensor<uint8_t> vreg3;
    for (uint16_t i = 0; i < vfLoop; ++i) {
        Reg::LoadAlign<uint32_t, Reg::LoadDist::DIST_DINTLV_B16>(vreg1U16, vreg0U16, inputBuf + i * HISTOGRAM_INPUTS);
        Reg::LoadAlign<uint32_t, Reg::LoadDist::DIST_DINTLV_B16>(
            vreg3U16, vreg2U16, inputBuf + i * HISTOGRAM_INPUTS + HISTOGRAM_INPUTS / 2U);
        Reg::DeInterleave(vreg1, vreg0, (Reg::RegTensor<uint8_t>&)vreg0U16, (Reg::RegTensor<uint8_t>&)vreg2U16);
        Reg::DeInterleave(vreg3, vreg2, (Reg::RegTensor<uint8_t>&)vreg1U16, (Reg::RegTensor<uint8_t>&)vreg3U16);
        Reg::MaskReg pregEQ0 = Reg::CreateMask<uint8_t, Reg::MaskPattern::ALL>();
        Reg::MaskReg pregEQ1 = Reg::CreateMask<uint8_t, Reg::MaskPattern::ALL>();
        Reg::Compare<uint8_t, CMPMODE::EQ>(pregEQ0, vreg0, (Reg::RegTensor<uint8_t>&)idx0, pregB8Reg2);
        Reg::Compare<uint8_t, CMPMODE::EQ>(pregEQ1, vreg1, (Reg::RegTensor<uint8_t>&)idx1, pregB8Reg2);
        Reg::MaskReg pregEQ = Reg::CreateMask<uint8_t, Reg::MaskPattern::ALL>();
        Reg::And(pregEQ, pregEQ0, pregEQ1, pregB8Reg2);
        Reg::Histograms<uint8_t, uint16_t, Reg::HistogramsBinType::BIN0, Reg::HistogramsType::ACCUMULATE>(cout0, vreg2,
                                                                                                          pregEQ);
        Reg::Histograms<uint8_t, uint16_t, Reg::HistogramsBinType::BIN1, Reg::HistogramsType::ACCUMULATE>(cout1, vreg2,
                                                                                                          pregEQ);
    }
    StoreHistogram(histogramsBuf, cout0, cout1, cout0U32Even, cout0U32Odd, cout1U32Even, cout1U32Odd, pregB16Reg2,
                   pregB32Reg4);
}

template <bool LOAD_K, bool LAST = false>

__simd_callee__ inline void PackedFindTargetBinVFImpl(__ubuf__ uint32_t* idxBuf, __ubuf__ uint32_t* nkValueBuf,
                                                      __ubuf__ uint32_t* histogramsBuf, __ubuf__ uint32_t* kValue,
                                                      uint32_t bottomK)
{
    auto all = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
    Reg::RegTensor<uint32_t> bottom;
    Reg::RegTensor<uint32_t> zero;
    Reg::RegTensor<uint32_t> one;
    Reg::RegTensor<uint32_t> lanes;
    Reg::RegTensor<uint32_t> value;
    Reg::RegTensor<uint32_t> increment;
    Reg::RegTensor<uint32_t> sum;
    Reg::RegTensor<uint32_t> digit;
    Reg::MaskReg below;
    Reg::Duplicate(zero, 0U);
    Reg::Duplicate(one, 1U);
    Reg::Duplicate(lanes, 0U);
    if constexpr (LOAD_K) {
        Reg::LoadAlign<uint32_t, Reg::LoadDist::DIST_BRC_B32>(bottom, kValue);
    } else {
        Reg::Duplicate(bottom, bottomK);
    }
    for (uint16_t chunk = 0U; chunk < HISTOGRAM_BINS / WORD_LANES; ++chunk) {
        Reg::LoadAlign(value, histogramsBuf + chunk * WORD_LANES);
        Reg::Compare<uint32_t, CMPMODE::LT>(below, value, bottom, all);
        Reg::Select(increment, one, zero, below);
        Reg::Add(lanes, lanes, increment, all);
    }
    // The cumulative histogram is monotonic. Exactly digit bins precede the target bucket.
    Reg::ReduceSum(sum, lanes, all);
    Reg::Duplicate(digit, sum, all);
    Reg::StoreAlign(idxBuf, digit, all);
    if constexpr (LAST) {
        Reg::RegTensor<uint32_t> inclusive;
        Reg::RegTensor<uint32_t> slot;
        Reg::Gather(inclusive, histogramsBuf, digit, all);
        Reg::Sub(slot, inclusive, bottom, all);
        Reg::StoreAlign(nkValueBuf + WORD_LANES, slot, all);
    } else {
        Reg::RegTensor<uint32_t> prev;
        Reg::RegTensor<uint32_t> cumulative;
        Reg::RegTensor<uint32_t> rank;
        Reg::MaskReg first;
        Reg::Compares<uint32_t, CMPMODE::EQ>(first, digit, 0U, all);
        Reg::Sub(prev, digit, one, all);
        Reg::Select(prev, zero, prev, first);
        Reg::Gather(cumulative, histogramsBuf, prev, all);
        Reg::Select(cumulative, zero, cumulative, first);
        Reg::Sub(rank, bottom, cumulative, all);
        Reg::StoreAlign(nkValueBuf, rank, all);
    }
}

__simd_callee__ inline void PackedComposeThreeByteThreshold(__ubuf__ uint32_t* out, __ubuf__ uint32_t* byte0,
                                                            __ubuf__ uint32_t* byte1, __ubuf__ uint32_t* byte2)
{
    Reg::MaskReg all = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
    Reg::RegTensor<uint32_t> high;
    Reg::RegTensor<uint32_t> mid;
    Reg::RegTensor<uint32_t> low;
    Reg::LoadAlign<uint32_t, Reg::LoadDist::DIST_BRC_B32>(high, byte0);
    Reg::LoadAlign<uint32_t, Reg::LoadDist::DIST_BRC_B32>(mid, byte1);
    Reg::LoadAlign<uint32_t, Reg::LoadDist::DIST_BRC_B32>(low, byte2);
    Reg::ShiftLefts(high, high, static_cast<int16_t>(3 * DIGIT_BITS), all);
    Reg::ShiftLefts(mid, mid, static_cast<int16_t>(2 * DIGIT_BITS), all);
    Reg::ShiftLefts(low, low, DIGIT_BITS, all);
    Reg::Or(high, high, mid, all);
    Reg::Or(high, high, low, all);
    Reg::StoreAlign<uint32_t>(out, high, all);
}

__simd_callee__ inline void PackedFindIdxEQOutputVFImpl(__ubuf__ uint32_t* outputIdxBuf, __ubuf__ uint32_t* inputBuf,
                                                        uint32_t beginIdx, __ubuf__ uint32_t* kValue, uint16_t vfLoop)
{
    Reg::MaskReg pregB32Reg9 = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
    Reg::MaskReg poutEQ;
    Reg::UnalignRegForStore alignIdx;
    Reg::RegTensor<uint32_t> kthValue;
    Reg::LoadAlign<uint32_t, Reg::LoadDist::DIST_NORM>(kthValue, kValue);
    Reg::RegTensor<uint32_t> vregInput;
    Reg::RegTensor<int32_t> idxC;
    Reg::RegTensor<uint32_t> sqzIdxOut;
    for (uint16_t i = 0; i < (uint16_t)(vfLoop); ++i) {
        Reg::Arange(idxC, beginIdx + i * WORD_LANES);
        Reg::LoadAlign<uint32_t, Reg::LoadDist::DIST_NORM>(vregInput, inputBuf + i * WORD_LANES);
        Reg::Compare<uint32_t, CMPMODE::EQ>(poutEQ, vregInput, kthValue, pregB32Reg9);
        Reg::Squeeze<uint32_t, Reg::GatherMaskMode::STORE_REG>(sqzIdxOut, (Reg::RegTensor<uint32_t>&)idxC, poutEQ);
        Reg::StoreUnAlign<uint32_t, Reg::PostLiteral::POST_MODE_UPDATE>(outputIdxBuf, sqzIdxOut, alignIdx);
    }
    Reg::StoreUnAlignPost(outputIdxBuf, alignIdx);
}

template <bool MASK_TAIL = false>
__simd_callee__ inline void MapUniformTop16Keys(__ubuf__ uint32_t* words, uint32_t valid = MSA_TOPK_TRUNK)
{
    namespace R = AscendC::Reg;
    auto all = R::CreateMask<uint32_t, R::MaskPattern::ALL>();
    R::RegTensor<uint32_t> sign;
    R::RegTensor<uint32_t> allBits;
    R::RegTensor<uint32_t> top24;
    R::RegTensor<uint32_t> bits;
    R::RegTensor<uint32_t> signBits;
    R::RegTensor<uint32_t> xorMask;
    R::RegTensor<uint32_t> ordered;
    R::MaskReg negative;
    constexpr uint32_t orderedHigh24Mask = 0xffffff00U;
    R::Duplicate(sign, FLOAT_SIGN_BIT);
    R::Duplicate(allBits, ALL_KEY_BITS);
    R::Duplicate(top24, orderedHigh24Mask);
    R::RegTensor<uint32_t> zero;
    R::Duplicate(zero, 0U);
    for (uint16_t chunk = 0U; chunk < ROW_VECTORS; ++chunk) {
        const uint32_t offset = WORD_LANES * chunk;
        R::LoadAlign(bits, words + offset);
        NormalizeTopkZero(bits, zero, all);
        R::And(signBits, bits, sign, all);
        R::Compares<uint32_t, AscendC::CMPMODE::NE>(negative, signBits, 0U, all);
        R::Select(xorMask, allBits, sign, negative);
        R::Xor(ordered, bits, xorMask, all);
        R::And(ordered, ordered, top24, all);
        if constexpr (MASK_TAIL) {
            auto visible = R::UpdateMask<uint32_t>(valid);
            R::Select(ordered, ordered, zero, visible);
        }
        R::StoreAlign(words + offset, ordered, all);
    }
}

template <bool MASK_TAIL = false>
__simd_vf__ inline void SelectPackedTop16(__ubuf__ uint32_t* src, __ubuf__ uint32_t* ids, __ubuf__ uint32_t* hist,
                                          uint32_t valid = MSA_TOPK_TRUNK)
{
    constexpr uint32_t rowBlocks = MSA_TOPK_TRUNK;
    constexpr uint32_t rankFromBottom = rowBlocks - MSA_TOPK_DEFAULT + 1U;
    auto d0 = hist + HISTOGRAM_BINS;
    auto d1 = d0 + HISTOGRAM_BINS;
    auto d2 = d1 + HISTOGRAM_BINS;
    auto rank = hist + RANK_IN_HIST;
    MapUniformTop16Keys<MASK_TAIL>(src, valid);
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    PackedHistogramsFirstVFImpl(hist, src, HISTOGRAM_BATCHES_PER_ROW);
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    PackedFindTargetBinVFImpl<false>(d0, rank, hist, rank, rankFromBottom);
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    PackedHistogramsSecondVFImpl(hist, src, d0, HISTOGRAM_BATCHES_PER_ROW);
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    PackedFindTargetBinVFImpl<true>(d1, rank, hist, rank, 0);
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    PackedHistogramsThirdVFImpl(hist, src, d0, d1, HISTOGRAM_BATCHES_PER_ROW);
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    PackedFindTargetBinVFImpl<true, true>(d2, rank, hist, rank, 0);
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    PackedComposeThreeByteThreshold(rank, d0, d1, d2);
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    Reg::ClearSpr<AscendC::SpecialPurposeReg::AR>();
    PackedFindIdxEQOutputVFImpl(ids, src, 0, rank, ROW_VECTORS);
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    auto all = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
    Reg::RegTensor<uint32_t> slot;
    Reg::RegTensor<uint32_t> bound;
    Reg::RegTensor<uint32_t> cutoff;
    Reg::RegTensor<uint32_t> keys;
    Reg::RegTensor<uint32_t> packed;
    Reg::LoadAlign<uint32_t, Reg::LoadDist::DIST_BRC_B32>(slot, rank + WORD_LANES);
    Reg::Gather(bound, ids, slot, all);
    Reg::LoadAlign<uint32_t, Reg::LoadDist::DIST_BRC_B32>(cutoff, rank);
    Reg::ClearSpr<AscendC::SpecialPurposeReg::AR>();
    Reg::UnalignRegForStore store;
    Reg::RegTensor<int32_t> index;
    Reg::MaskReg greater;
    Reg::MaskReg equal;
    Reg::MaskReg earlier;
    Reg::MaskReg keep;
    for (uint16_t chunk = 0; chunk < ROW_VECTORS; ++chunk) {
        Reg::Arange(index, static_cast<int32_t>(chunk * WORD_LANES));
        auto& ids32 = reinterpret_cast<Reg::RegTensor<uint32_t>&>(index);
        Reg::LoadAlign(keys, src + chunk * WORD_LANES);
        Reg::Compare<uint32_t, CMPMODE::GT>(greater, keys, cutoff, all);
        Reg::Compare<uint32_t, CMPMODE::EQ>(equal, keys, cutoff, all);
        Reg::Compare<uint32_t, CMPMODE::LE>(earlier, ids32, bound, all);
        Reg::And(keep, equal, earlier, all);
        Reg::Or(keep, keep, greater, all);
        Reg::Squeeze<uint32_t, Reg::GatherMaskMode::STORE_REG>(packed, ids32, keep);
        Reg::StoreUnAlign<uint32_t, Reg::PostLiteral::POST_MODE_UPDATE>(ids, packed, store);
    }
    Reg::StoreUnAlignPost(ids, store);
    Reg::Duplicate(packed, MSA_TOPK_DEFAULT);
    Reg::StoreAlign(rank + COUNT_IN_RANK, packed, all);
}

} // namespace UniformRadixTop16

// Match the monotonic float-bit mapping of RADIX_SELECT. Pad after the visible
// columns with the smallest unsigned key, retaining original order on equality.
__simd_vf__ inline void MapTop16FloatKeys(__ubuf__ uint32_t* words, uint32_t valid, uint32_t aligned)
{
    namespace R = AscendC::Reg;
    auto all = R::CreateMask<uint32_t, R::MaskPattern::ALL>();
    R::RegTensor<uint32_t> zero;
    R::RegTensor<uint32_t> sign;
    R::RegTensor<uint32_t> invert;
    R::RegTensor<uint32_t> bits;
    R::RegTensor<uint32_t> magnitudeSign;
    R::RegTensor<uint32_t> xorMask;
    R::RegTensor<uint32_t> keys;
    R::MaskReg negative;
    R::Duplicate(zero, 0U);
    R::Duplicate(sign, UniformRadixTop16::FLOAT_SIGN_BIT);
    R::Duplicate(invert, UniformRadixTop16::ALL_KEY_BITS);
    uint32_t remaining = valid;
    for (uint16_t chunk = 0; chunk < static_cast<uint16_t>(aligned / UniformRadixTop16::WORD_LANES); ++chunk) {
        const uint32_t off = UniformRadixTop16::WORD_LANES * chunk;
        auto live = R::UpdateMask<uint32_t>(remaining);
        R::LoadAlign(bits, words + off);
        UniformRadixTop16::NormalizeTopkZero(bits, zero, all);
        R::And(magnitudeSign, bits, sign, all);
        R::Compares<uint32_t, AscendC::CMPMODE::NE>(negative, magnitudeSign, 0U, all);
        R::Select(xorMask, invert, sign, negative);
        R::Xor(keys, bits, xorMask, all);
        R::Select(keys, keys, zero, live);
        R::StoreAlign(words + off, keys, all);
    }
}

// Compress positive FP32 values whose low 13 mantissa bits are zero. The pinned local
// score has a reserved largest key. Retain the full source for the per-row fallback.
__simd_vf__ inline void MapPositiveScoreKeys(__ubuf__ uint32_t* src, __ubuf__ uint32_t* keys,
                                             __ubuf__ uint32_t* unsupported, uint32_t count)
{
    namespace R = AscendC::Reg;
    constexpr uint32_t base = 0x38000000U;
    constexpr uint32_t maxDelta = 0x477fe000U - base;
    constexpr uint32_t pinnedScoreBits = 0x6fa18f08U; // MSA_LOCAL_SCORE_LOCAL as binary32.
    constexpr uint32_t lanes = UniformRadixTop16::WORD_LANES;
    constexpr uint32_t discardedMantissaMask = 0x1fffU;
    constexpr uint32_t maxCompactKey = 0xffff0000U;
    constexpr int16_t compactKeyShift = 3;
    auto all = R::CreateMask<uint32_t, R::MaskPattern::ALL>();
    R::RegTensor<uint32_t> baseBits;
    R::RegTensor<uint32_t> discardedMask;
    R::RegTensor<uint32_t> one;
    R::RegTensor<uint32_t> largestKey;
    R::RegTensor<uint32_t> exceeded;
    R::Duplicate(baseBits, base);
    R::Duplicate(discardedMask, discardedMantissaMask);
    R::Duplicate(one, 1U);
    R::Duplicate(largestKey, maxCompactKey);
    R::Duplicate(exceeded, 0U);
    for (uint16_t chunk = 0; chunk < static_cast<uint16_t>(count / lanes); ++chunk) {
        const uint32_t offset = chunk * lanes;
        R::RegTensor<uint32_t> bits;
        R::RegTensor<uint32_t> delta;
        R::RegTensor<uint32_t> discarded;
        R::RegTensor<uint32_t> projected;
        R::MaskReg range;
        R::MaskReg lowBits;
        R::MaskReg regular;
        R::MaskReg pinned;
        R::MaskReg supported;
        R::MaskReg bad;
        R::LoadAlign(bits, src + offset);
        R::Sub(delta, bits, baseBits, all);
        R::And(discarded, delta, discardedMask, all);
        R::Compares<uint32_t, AscendC::CMPMODE::LE>(range, delta, maxDelta, all);
        R::Compares<uint32_t, AscendC::CMPMODE::EQ>(lowBits, discarded, 0U, all);
        R::And(regular, range, lowBits, all);
        R::Compares<uint32_t, AscendC::CMPMODE::EQ>(pinned, bits, pinnedScoreBits, all);
        R::Or(supported, regular, pinned, all);
        R::Xor(bad, supported, all, all);
        R::Select(exceeded, one, exceeded, bad);
        R::ShiftLefts(projected, delta, compactKeyShift, all);
        R::Select(projected, largestKey, projected, pinned);
        R::StoreAlign(keys + offset, projected, all);
    }
    R::RegTensor<uint32_t> reduced;
    R::ReduceMax(reduced, exceeded, all);
    R::StoreAlign(unsupported, reduced, all);
}

#endif

class MsaIndexScoreTopk {
public:
#if defined(MSA_COMPILE_MXFP4_TOPK16)
    __aicore__ inline uint32_t WindowRowsPerTransfer(uint32_t width, uint64_t rowsToRank, uint32_t lanes) const
    {
        constexpr uint32_t group = MSA_MXFP4_GROUPED_Q_LEN / MSA_AIV_PER_AIC;
        // One, two or four rows per transfer keep both source and encoded tiles within 64 KiB.
        constexpr uint32_t room = UniformRadixTop16::WINDOW_PAGES;
        const uint32_t capacity = width <= room / 4U ? group : (width <= room / 2U ? 2U : 1U);
        // Share short queues among idle vector cores. Keep batches of four when all cores have work.
        const uint32_t load = rowsToRank <= lanes ? 1U : (rowsToRank <= 2U * lanes ? 2U : group);
        return MsaMinU32(capacity, load);
    }

    __aicore__ inline void RunWindow(const MsaIndexScoreTilingData* __restrict tiling,
                                     const AscendC::GlobalTensor<float>& score, AscendC::GlobalTensor<int32_t>& indices,
                                     AscendC::GlobalTensor<float>& values, const AscendC::GlobalTensor<int32_t>& qlen,
                                     const AscendC::GlobalTensor<int32_t>& klen, uint32_t prefix,
                                     const AscendC::LocalTensor<float>& ubTrunk, GM_ADDR sparseCount = nullptr)
    {
        ubTrunk_ = ubTrunk;
        hasCount_ = sparseCount != nullptr;
        if (hasCount_) {
            gCount_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(sparseCount));
        }

        constexpr uint32_t tokens = MSA_MXFP4_GROUPED_Q_LEN;
        constexpr uint32_t group = tokens / MSA_AIV_PER_AIC;
        const uint32_t vid = AscendC::GetBlockIdx();
        const uint32_t lanes = AscendC::GetBlockNum() * MSA_AIV_PER_AIC;
        const uint32_t active = static_cast<uint32_t>(qlen.GetValue(tiling->batch));
        const uint32_t first = prefix / tokens;
        const uint32_t requests = tiling->batch - first;
        const uint32_t width = tiling->strideOutToken;
        const uint64_t rowsToRank = static_cast<uint64_t>(requests) * tiling->numQHeads * tokens;
        const uint32_t rows = WindowRowsPerTransfer(width, rowsToRank, lanes);
        const uint32_t parts = tokens / rows;
        for (uint32_t i = vid; i < requests * tiling->numQHeads * parts; i += lanes) {
            const uint32_t slot = i / parts;
            const uint32_t head = slot / requests;
            const uint32_t b = first + slot % requests;
            const uint32_t start = active == tiling->totalQ ? b * tokens : static_cast<uint32_t>(qlen.GetValue(b));
            const uint32_t token = start + i % parts * rows;
            const uint32_t end =
                active == tiling->totalQ ? start + tokens : static_cast<uint32_t>(qlen.GetValue(b + 1U));
            if (token >= end) {
                continue;
            }
            const uint32_t n = MsaMinU32(rows, end - token);
            const uint64_t row = static_cast<uint64_t>(head) * tiling->totalQ + token;
            const int32_t length = klen.GetValue(b);
            const uint32_t valid = ValidBlocks(tiling, length, tokens, 0);
            // The temporary splits follow the token order in UB. Output remains head-major.
            const uint64_t base = (static_cast<uint64_t>(token) * tiling->numQHeads + head) * width;
            DecodeWindowRows(score, indices, values, base, row, valid, width * tiling->numQHeads, n);
        }
        const uint32_t padding = tiling->totalQ - active;
        const uint32_t groups = (padding + group - 1U) / group;
        for (uint32_t i = vid; i < groups * tiling->numQHeads; i += lanes) {
            const uint32_t head = i / groups;
            const uint32_t token = active + (i % groups) * group;
            DecodeWindowRows(score, indices, values, 0U, static_cast<uint64_t>(head) * tiling->totalQ + token, 0U, 0U,
                             MsaMinU32(group, tiling->totalQ - token));
        }
    }

#endif
    __aicore__ inline void Run(const MsaIndexScoreTilingData* __restrict tiling,
                               const AscendC::GlobalTensor<float>& score, AscendC::GlobalTensor<int32_t>& indices,
                               AscendC::GlobalTensor<float>& values, const AscendC::GlobalTensor<int32_t>& qlen,
                               const AscendC::GlobalTensor<int32_t>& klen, bool writeValues,
                               const AscendC::LocalTensor<float>& ubTrunk, GM_ADDR sparseCount = nullptr)
    {
        ubTrunk_ = ubTrunk;
        hasCount_ = sparseCount != nullptr;
        if (hasCount_) {
            gCount_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(sparseCount));
        }
        if (tiling->totalQ == 0 || tiling->numQHeads == 0 || tiling->topk == 0) {
            return;
        }
        const uint32_t subIdx = AscendC::GetBlockIdx() % MSA_AIV_PER_AIC;
        const uint32_t coreIdx = AscendC::GetBlockIdx() / MSA_AIV_PER_AIC;
        const uint32_t coreNum = AscendC::GetBlockNum();
        const uint32_t vid = coreIdx * MSA_AIV_PER_AIC + subIdx;
        const uint32_t aivNum = coreNum * MSA_AIV_PER_AIC;
#if defined(MSA_COMPILE_MXFP4_TOPK16)
        const uint64_t rows = static_cast<uint64_t>(tiling->numQHeads) * tiling->totalQ;
        constexpr uint32_t maxRowsPerAiv = 2U;
        const bool singleHead = tiling->numQHeads == 1U && tiling->numKvHeads == 1U;
        const bool pagedDecode = singleHead && tiling->headDim == MSA_K_TILE && MsaIsPaKeyLayout(tiling->keyLayout);
        const bool compact = rows <= maxRowsPerAiv * aivNum && tiling->batch <= coreNum;
        const bool resolvePerRow = pagedDecode && compact && !writeValues && tiling->topk == MSA_TOPK_DEFAULT;
        if (resolvePerRow && vid >= rows) {
            return;
        }
        CacheLens(tiling, qlen, klen);
        if (writeValues && HasUniformQuerySlots(tiling)) {
            RankUniformSlots(tiling, score, indices, values, qlen, klen, vid, aivNum, rows);
            return;
        }
        // With at most two rows per AIV, query the cached lengths for those rows directly.
        if (!resolvePerRow) {
            BuildRowMeta(tiling, qlen, klen);
        }
#else
        CacheLens(tiling, qlen, klen);
        BuildRowMeta(tiling, qlen, klen);
        const uint32_t rows = tiling->numQHeads * tiling->totalQ;
#endif
        if (tiling->topk == MSA_TOPK_MAX && rowMetaReady_ && rows <= UINT32_MAX - aivNum) {
            RunDense128(tiling, score, indices, values, qlen, klen, writeValues, vid, aivNum,
                        static_cast<uint32_t>(rows));
            return;
        }
        for (auto row = static_cast<decltype(rows)>(vid); row < rows; row += aivNum) {
            const uint32_t head = static_cast<uint32_t>(row / tiling->totalQ);
            const uint32_t token = static_cast<uint32_t>(row % tiling->totalQ);
            SelectRow(tiling, score, indices, values, qlen, klen, head, token, writeValues);
        }
    }

    // The linear scheduler has already verified identical KV lengths and eight Q rows per request.
    __aicore__ inline void RunUniform(const MsaIndexScoreTilingData* __restrict tiling,
                                      const AscendC::GlobalTensor<float>& score,
                                      AscendC::GlobalTensor<int32_t>& indices, AscendC::GlobalTensor<float>& values,
                                      const AscendC::GlobalTensor<int32_t>& qlen,
                                      const AscendC::GlobalTensor<int32_t>& klen, const AscendC::LocalTensor<float>& ub,
                                      GM_ADDR count, uint32_t split, bool dedicated = false)
    {
        ubTrunk_ = ub;
        hasCount_ = count != nullptr;
        if (hasCount_) {
            gCount_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(count));
        }
        const uint32_t vid = AscendC::GetBlockIdx();
        const uint32_t workers = AscendC::GetBlockNum() * MSA_AIV_PER_AIC;
        const int32_t kvLen = klen.GetValue(0U);
        if (dedicated) {
            // RunUniform has established the common eight-token query shape and KV
            // length. Test both endpoints of its monotone visible range, so every
            // row has the same exact Top16 count even in right-down sparse mode.
            const uint32_t tailRows = workers / MSA_AIV_PER_AIC;
            const uint32_t totalRows = tiling->totalQ;
            const uint32_t middle = totalRows - tailRows;
            constexpr int32_t queryRows = MSA_MXFP4_GROUPED_Q_LEN;
            constexpr int32_t fixedKvLength = MSA_TOPK_TRUNK * MSA_BLOCK_SIZE;
            const bool fixedRows = totalRows == tiling->batch * MSA_MXFP4_GROUPED_Q_LEN && tiling->numQHeads == 1U &&
                                   tiling->returnChoice == MSA_RETURN_INDICES && tiling->topk == MSA_TOPK_DEFAULT &&
                                   kvLen == fixedKvLength &&
                                   ValidBlocks(tiling, kvLen, queryRows, 0) == MSA_TOPK_TRUNK &&
                                   ValidBlocks(tiling, kvLen, queryRows, queryRows - 1) == MSA_TOPK_TRUNK;
            const bool fixedCount = hasCount_ && fixedRows;
            if (fixedCount) {
                hasCount_ = false;
            }
            AscendC::CrossCoreWaitFlag<0, PIPE_MTE2>(MSA_READY_PREFIX);
            if (fixedCount && vid == workers - 1U) {
                // Write from a dedicated rank worker before its first score row.
                constexpr uint32_t countScratchOffset = 4096U;
                auto counts = ubTrunk_[countScratchOffset].template ReinterpretCast<int32_t>();
                AscendC::Duplicate(counts, static_cast<int32_t>(MSA_TOPK_DEFAULT), totalRows);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID3);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID3);
                AscendC::DataCopy(gCount_, counts, totalRows);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
            }
            if ((vid & 1U) != 0U) {
                for (uint32_t row = vid / MSA_AIV_PER_AIC; row < split; row += tailRows) {
                    SelectDedicatedRow(tiling, score, indices, values, qlen, klen, row, kvLen, fixedRows);
                }
            }
            AscendC::CrossCoreWaitFlag<0, PIPE_MTE2>(MSA_READY_MIDDLE);
            if ((vid & 1U) != 0U) {
                for (uint32_t row = split + vid / MSA_AIV_PER_AIC; row < middle; row += tailRows) {
                    SelectDedicatedRow(tiling, score, indices, values, qlen, klen, row, kvLen, fixedRows);
                }
            }
            AscendC::CrossCoreWaitFlag<0, PIPE_MTE2>(MSA_READY_SUFFIX);
            if (vid < tailRows) {
                SelectDedicatedRow(tiling, score, indices, values, qlen, klen, middle + vid, kvLen, fixedRows);
            }
            return;
        }
        for (uint32_t part = 0U; part < 2U; ++part) {
            AscendC::CrossCoreWaitFlag<0, PIPE_MTE2>(part == 0U ? MSA_READY_PREFIX : MSA_READY_SUFFIX);
            const uint32_t begin = part == 0U ? 0U : split;
            const uint32_t end = part == 0U ? split : tiling->totalQ;
            for (uint32_t row = begin + vid; row < end; row += workers) {
                SelectRow<true>(tiling, score, indices, values, qlen, klen, 0U, row, false, kvLen);
            }
        }
    }

private:
    __aicore__ inline void SelectDedicatedRow(const MsaIndexScoreTilingData* __restrict tiling,
                                              const AscendC::GlobalTensor<float>& score,
                                              AscendC::GlobalTensor<int32_t>& indices,
                                              AscendC::GlobalTensor<float>& values,
                                              const AscendC::GlobalTensor<int32_t>& qlen,
                                              const AscendC::GlobalTensor<int32_t>& klen, uint32_t row, int32_t kvLen,
                                              [[maybe_unused]] bool fixedRows)
    {
#if defined(MSA_COMPILE_MXFP4_TOPK16)
        if (fixedRows) {
            SelectReadyRow16(tiling, score, indices, row);
            return;
        }
#endif
        SelectRow<true>(tiling, score, indices, values, qlen, klen, 0U, row, false, kvLen);
    }

    __aicore__ inline bool Better(const MsaTopkCand& a, const MsaTopkCand& b) const
    {
        if (a.score > b.score) {
            return true;
        }
        if (a.score < b.score) {
            return false;
        }
        return a.index < b.index;
    }

    __aicore__ inline void RecomputeWorst()
    {
        worst_ = 0;
        for (uint32_t i = 1; i < nsel_; ++i) {
            if (Better(sel_[worst_], sel_[i])) {
                worst_ = i;
            }
        }
    }

    // 拷贝长度对不齐 stride 时退回逐列扫描。集合未满时新元素若比当前最差更差，它就是新的最差。
    __aicore__ inline void Consider(float score, int32_t index, uint32_t limit)
    {
        MsaTopkCand cand{score, index};
        if (nsel_ < limit) {
            if (nsel_ == 0 || Better(sel_[worst_], cand)) {
                worst_ = nsel_;
            }
            sel_[nsel_] = cand;
            ++nsel_;
            return;
        }
        if (Better(cand, sel_[worst_])) {
            sel_[worst_] = cand;
            RecomputeWorst();
        }
    }

    // 长度前缀只搬一次。排序缓冲用 UB 低地址，这张表放在 128KB 之后。
    __aicore__ inline void CacheLens(const MsaIndexScoreTilingData* __restrict tiling,
                                     const AscendC::GlobalTensor<int32_t>& qlen,
                                     const AscendC::GlobalTensor<int32_t>& klen)
    {
        lensReady_ = false;
        const uint32_t nQ = tiling->batch + 1U;
        const bool pa = MsaIsPaKeyLayout(tiling->keyLayout);
        const uint32_t nK = pa ? tiling->batch : (tiling->batch + 1U);
        if (nQ < 2U || nQ > MSA_TOPK_LEN_CAP || nK > MSA_TOPK_LEN_CAP) {
            return;
        }
        qUb_ = ubTrunk_[MSA_TOPK_LEN_FLOAT_OFF].ReinterpretCast<int32_t>();
        kUb_ = qUb_[MSA_TOPK_LEN_CAP];
        CopyLens(qUb_, qlen, nQ);
        CopyLens(kUb_, klen, nK);
        lensReady_ = true;
    }

    __aicore__ inline void CopyLens(AscendC::LocalTensor<int32_t>& dst, const AscendC::GlobalTensor<int32_t>& src,
                                    uint32_t n)
    {
        const uint32_t aligned = n & ~(MSA_FP32_PER_BLOCK - 1U);
        if (aligned > 0U) {
            AscendC::DataCopy(dst, src, aligned);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
        }
        for (uint32_t i = aligned; i < n; ++i) {
            dst.SetValue(i, src.GetValue(i));
        }
    }

    // 每个 token 的请求长度只算一次。行循环里不再按 batch 重扫。
    __aicore__ inline void BuildRowMeta(const MsaIndexScoreTilingData* __restrict tiling,
                                        const AscendC::GlobalTensor<int32_t>& qlen,
                                        const AscendC::GlobalTensor<int32_t>& klen)
    {
        rowMetaReady_ = false;
        if (!lensReady_ || tiling->totalQ == 0U || tiling->totalQ > MSA_TOPK_META_CAP) {
            return;
        }
        qMeta_ = ubTrunk_[MSA_TOPK_META_FLOAT_OFF].ReinterpretCast<int32_t>();
        kvMeta_ = qMeta_[MSA_TOPK_META_CAP];
        tOffMeta_ = qMeta_[MSA_TOPK_META_CAP * 2U];
        const bool pa = MsaIsPaKeyLayout(tiling->keyLayout);
        uint32_t b = 0;
        for (uint32_t token = 0; token < tiling->totalQ; ++token) {
            int32_t qLen = 0;
            int32_t kvLen = 0;
            int32_t tOff = 0;
            while (b < tiling->batch) {
                const int32_t qStart = LensAt(qUb_, qlen, b);
                int32_t qCur = LensAt(qUb_, qlen, b + 1U) - qStart;
                if (qCur < 0) {
                    qCur = 0;
                }
                if (tiling->qMaxSeq > 0U && static_cast<uint32_t>(qCur) > tiling->qMaxSeq) {
                    qCur = static_cast<int32_t>(tiling->qMaxSeq);
                }
                const int32_t qEnd = qStart + qCur;
                if (static_cast<int32_t>(token) < qStart) {
                    break;
                }
                if (static_cast<int32_t>(token) >= qEnd) {
                    ++b;
                    continue;
                }
                tOff = static_cast<int32_t>(token) - qStart;
                qLen = qCur;
                if (pa) {
                    kvLen = LensAt(kUb_, klen, b);
                } else {
                    kvLen = LensAt(kUb_, klen, b + 1U) - LensAt(kUb_, klen, b);
                    if (kvLen < 0) {
                        kvLen = 0;
                    }
                    if (tiling->kMaxSeq > 0U && static_cast<uint32_t>(kvLen) > tiling->kMaxSeq) {
                        kvLen = static_cast<int32_t>(tiling->kMaxSeq);
                    }
                }
                break;
            }
            qMeta_.SetValue(token, qLen);
            kvMeta_.SetValue(token, kvLen);
            tOffMeta_.SetValue(token, tOff);
        }
        rowMetaReady_ = true;
    }

    __aicore__ inline int32_t LensAt(const AscendC::LocalTensor<int32_t>& cached,
                                     const AscendC::GlobalTensor<int32_t>& gm, uint32_t index) const
    {
        if (lensReady_) {
            return cached.GetValue(index);
        }
        return gm.GetValue(index);
    }

    __aicore__ inline int32_t VisibleEnd(const MsaIndexScoreTilingData* __restrict tiling, int32_t kvLen, int32_t qLen,
                                         int32_t tOff) const
    {
        if (tiling->sparseMode == MSA_SPARSE_MODE_RIGHT_DOWN) {
            int32_t end = kvLen - qLen + tOff + 1;
            if (end < 0) {
                end = 0;
            }
            const int32_t cap = (kvLen < 0) ? 0 : kvLen;
            if (end > cap) {
                end = cap;
            }
            return end;
        }
        return (kvLen < 0) ? 0 : kvLen;
    }

    __aicore__ inline void LoadRequest(const MsaIndexScoreTilingData* __restrict tiling,
                                       const AscendC::GlobalTensor<int32_t>& qlen,
                                       const AscendC::GlobalTensor<int32_t>& klen, uint32_t token, int32_t& qLen,
                                       int32_t& kvLen, int32_t& tOff) const
    {
        qLen = 0;
        kvLen = 0;
        tOff = 0;
        for (uint32_t b = 0; b < tiling->batch; ++b) {
            const int32_t qStart = LensAt(qUb_, qlen, b);
            int32_t qCur = LensAt(qUb_, qlen, b + 1) - qStart;
            if (qCur < 0) {
                qCur = 0;
            }
            if (tiling->qMaxSeq > 0U && static_cast<uint32_t>(qCur) > tiling->qMaxSeq) {
                qCur = static_cast<int32_t>(tiling->qMaxSeq);
            }
            const int32_t qEnd = qStart + qCur;
            if (static_cast<int32_t>(token) < qStart || static_cast<int32_t>(token) >= qEnd) {
                continue;
            }
            tOff = static_cast<int32_t>(token) - qStart;
            qLen = qCur;
            if (MsaIsPaKeyLayout(tiling->keyLayout)) {
                kvLen = LensAt(kUb_, klen, b);
            } else {
                kvLen = LensAt(kUb_, klen, b + 1) - LensAt(kUb_, klen, b);
                if (kvLen < 0) {
                    kvLen = 0;
                }
                if (tiling->kMaxSeq > 0U && static_cast<uint32_t>(kvLen) > tiling->kMaxSeq) {
                    kvLen = static_cast<int32_t>(tiling->kMaxSeq);
                }
            }
            return;
        }
    }

    __aicore__ inline uint32_t ValidBlocks(const MsaIndexScoreTilingData* __restrict tiling, int32_t kvLen,
                                           int32_t qLen, int32_t tOff) const
    {
        const int32_t visible = VisibleEnd(tiling, kvLen, qLen, tOff);
        uint32_t blocks = 0;
        if (visible > 0) {
            blocks = (static_cast<uint32_t>(visible) + MSA_BLOCK_SIZE - 1U) / MSA_BLOCK_SIZE;
        }
        uint32_t cap = tiling->maxBlocksPerBatch;
        if (MsaIsPaKeyLayout(tiling->keyLayout) && tiling->tableWidth > 0U && tiling->tableWidth < cap) {
            cap = tiling->tableWidth;
        }
        if (blocks > cap) {
            blocks = cap;
        }
        return blocks;
    }

    __aicore__ inline bool ColumnInRange(int32_t index, int32_t lo, int32_t hi) const
    {
        return index >= lo && index < hi;
    }

    // 同分时只留 room 个最小列号。out 里按列号升序，满了就丢掉更大的列号。
    __aicore__ inline void KeepSmallest(MsaTopkCand* out, uint32_t& n, uint32_t room, float score, int32_t index) const
    {
        if (n < room) {
            uint32_t pos = n;
            while (pos > 0 && out[pos - 1U].index > index) {
                out[pos] = out[pos - 1U];
                --pos;
            }
            out[pos] = {score, index};
            ++n;
            return;
        }
        if (index >= out[n - 1U].index) {
            return;
        }
        uint32_t pos = n - 1U;
        while (pos > 0 && out[pos - 1U].index > index) {
            out[pos] = out[pos - 1U];
            --pos;
        }
        out[pos] = {score, index};
    }

    // Sort32 只保证分数降序。同一分数的一段里再按列号取够剩余名额。
    __aicore__ inline void TakeTop(const AscendC::LocalTensor<float>& sorted, uint32_t nAlign, int32_t indexLo,
                                   int32_t indexHi, uint32_t limit, MsaTopkCand* out, uint32_t& nout) const
    {
        auto sortedBits = sorted.ReinterpretCast<uint32_t>();
        nout = 0;
        uint32_t i = 0;
        while (nout < limit && i < nAlign) {
            const float score = sorted.GetValue(i * MSA_TOPK_SORT_PAIR);
            uint32_t runEnd = i + 1U;
            while (runEnd < nAlign && sorted.GetValue(runEnd * MSA_TOPK_SORT_PAIR) == score) {
                ++runEnd;
            }
            uint32_t validInRun = 0;
            for (uint32_t j = i; j < runEnd; ++j) {
                const int32_t index = static_cast<int32_t>(sortedBits.GetValue(j * MSA_TOPK_SORT_PAIR + 1U));
                if (ColumnInRange(index, indexLo, indexHi)) {
                    ++validInRun;
                }
            }
            if (validInRun > 0U) {
                const uint32_t room = limit - nout;
                if (validInRun <= room) {
                    for (uint32_t j = i; j < runEnd; ++j) {
                        const int32_t index = static_cast<int32_t>(sortedBits.GetValue(j * MSA_TOPK_SORT_PAIR + 1U));
                        if (ColumnInRange(index, indexLo, indexHi)) {
                            out[nout] = {score, index};
                            ++nout;
                        }
                    }
                } else {
                    uint32_t kept = 0;
                    for (uint32_t j = i; j < runEnd; ++j) {
                        const int32_t index = static_cast<int32_t>(sortedBits.GetValue(j * MSA_TOPK_SORT_PAIR + 1U));
                        if (ColumnInRange(index, indexLo, indexHi)) {
                            KeepSmallest(out + nout, kept, room, score, index);
                        }
                    }
                    nout += kept;
                }
            }
            i = runEnd;
        }
    }

    // srcScore | srcIndex | sorted(2*n) | tmp(2*n)。nAlign 是 32 的倍数。
    __aicore__ inline void SortLoaded(uint32_t nAlign)
    {
        auto srcScore = ubTrunk_;
        auto srcIndex = ubTrunk_[nAlign].ReinterpretCast<uint32_t>();
        auto sorted = ubTrunk_[nAlign * MSA_TOPK_SORT_PAIR];
        auto tmp = ubTrunk_[nAlign * MSA_TOPK_SORT_PAIR * 2U];
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID3);
        AscendC::Sort<float, true>(sorted, srcScore, srcIndex, tmp, static_cast<int32_t>(nAlign / MSA_TOPK_SORT32_LEN));
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID3);
    }

    __aicore__ inline void SortColumns(uint32_t begin, uint32_t count, const AscendC::GlobalTensor<float>& score,
                                       uint64_t rowBase)
    {
        uint32_t nAlign = MsaAlignUpPow2(count, MSA_TOPK_SORT32_LEN);
        if (nAlign < MSA_TOPK_SORT32_LEN) {
            nAlign = MSA_TOPK_SORT32_LEN;
        }
        auto srcScore = ubTrunk_;
        uint32_t copyCount = MsaAlignUpPow2(count, MSA_FP32_PER_BLOCK);
        if (copyCount > nAlign) {
            copyCount = nAlign;
        }
        AscendC::DataCopy(srcScore, score[rowBase + begin], copyCount);
        auto srcIndexI = ubTrunk_[nAlign].ReinterpretCast<int32_t>();
        AscendC::CreateVecIndex(srcIndexI, static_cast<int32_t>(begin), nAlign);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
        for (uint32_t i = count; i < nAlign; ++i) {
            srcScore.SetValue(i, MSA_FILL_VALUE);
            srcIndexI.SetValue(i, MSA_TOPK_PAD_INDEX);
        }
        SortLoaded(nAlign);
    }

    __aicore__ inline void SortCandidates(const MsaTopkCand* a, uint32_t na, const MsaTopkCand* b, uint32_t nb,
                                          uint32_t& nAlign)
    {
        const uint32_t n = na + nb;
        nAlign = MsaAlignUpPow2(n, MSA_TOPK_SORT32_LEN);
        if (nAlign < MSA_TOPK_SORT32_LEN) {
            nAlign = MSA_TOPK_SORT32_LEN;
        }
        auto srcScore = ubTrunk_;
        auto srcIndexI = ubTrunk_[nAlign].ReinterpretCast<int32_t>();
        for (uint32_t i = 0; i < na; ++i) {
            srcScore.SetValue(i, a[i].score);
            srcIndexI.SetValue(i, a[i].index);
        }
        for (uint32_t i = 0; i < nb; ++i) {
            srcScore.SetValue(na + i, b[i].score);
            srcIndexI.SetValue(na + i, b[i].index);
        }
        for (uint32_t i = n; i < nAlign; ++i) {
            srcScore.SetValue(i, MSA_FILL_VALUE);
            srcIndexI.SetValue(i, MSA_TOPK_PAD_INDEX);
        }
        SortLoaded(nAlign);
    }

    __aicore__ inline bool ChunkCopyFits(uint32_t begin, uint32_t count, uint32_t rowStride) const
    {
        const uint32_t copyCount = MsaAlignUpPow2(count, MSA_FP32_PER_BLOCK);
        const uint32_t room = (begin < rowStride) ? (rowStride - begin) : 0U;
        return copyCount >= count && copyCount <= room;
    }

    // 多行拼成一次 Sort32。256 列、k=128 时每个 AIV 有几十行，逐行调用 Sort 的标量开销盖过排序本身。
    __aicore__ inline void RunDense128(const MsaIndexScoreTilingData* __restrict tiling,
                                       const AscendC::GlobalTensor<float>& score,
                                       AscendC::GlobalTensor<int32_t>& indices, AscendC::GlobalTensor<float>& values,
                                       const AscendC::GlobalTensor<int32_t>& qlen,
                                       const AscendC::GlobalTensor<int32_t>& klen, bool writeValues, uint32_t vid,
                                       uint32_t aivNum, uint32_t rows)
    {
        constexpr uint32_t kBatch = MSA_TOPK_DENSE_BATCH;
        uint32_t pending[kBatch];
        uint32_t nPending = 0;
        for (uint32_t row = vid; row < rows; row += aivNum) {
            const uint32_t token = row % tiling->totalQ;
            const int32_t qLen = qMeta_.GetValue(token);
            const int32_t kvLen = kvMeta_.GetValue(token);
            const int32_t tOff = tOffMeta_.GetValue(token);
            const uint32_t valid = ValidBlocks(tiling, kvLen, qLen, tOff);
            const bool dense = valid == MSA_TOPK_DENSE_COLS && ((valid / MSA_TOPK_TRUNK) * MSA_TOPK_TRUNK) == 0U &&
                               ChunkCopyFits(0U, MSA_TOPK_DENSE_COLS, tiling->strideOutToken);
            if (!dense) {
                FlushDense128(tiling, score, indices, values, qlen, klen, writeValues, pending, nPending);
                nPending = 0;
                const uint32_t head = row / tiling->totalQ;
                SelectRow(tiling, score, indices, values, qlen, klen, head, token, writeValues);
                continue;
            }
            pending[nPending] = row;
            ++nPending;
            if (nPending == kBatch) {
                FlushDense128(tiling, score, indices, values, qlen, klen, writeValues, pending, nPending);
                nPending = 0;
            }
        }
        FlushDense128(tiling, score, indices, values, qlen, klen, writeValues, pending, nPending);
    }

    __aicore__ inline void FlushDense128(const MsaIndexScoreTilingData* __restrict tiling,
                                         const AscendC::GlobalTensor<float>& score,
                                         AscendC::GlobalTensor<int32_t>& indices, AscendC::GlobalTensor<float>& values,
                                         const AscendC::GlobalTensor<int32_t>& qlen,
                                         const AscendC::GlobalTensor<int32_t>& klen, bool writeValues,
                                         const uint32_t* rows, uint32_t nRow)
    {
        constexpr uint32_t n = MSA_TOPK_DENSE_COLS;
        constexpr uint32_t k = MSA_TOPK_DENSE_K;
        constexpr uint32_t propFloats = MSA_TOPK_DENSE_PROP_FLOATS;
        if (nRow == 0U) {
            return;
        }
        auto srcScore = ubTrunk_;
        auto srcIndex = ubTrunk_[n * nRow].ReinterpretCast<uint32_t>();
        auto prop = ubTrunk_[n * nRow * MSA_TOPK_SORT_PAIR];
        auto propTmp = ubTrunk_[n * nRow * MSA_TOPK_SORT_PAIR + propFloats * nRow];
        for (uint32_t r = 0; r < nRow; ++r) {
            const uint32_t row = rows[r];
            const uint32_t head = row / tiling->totalQ;
            const uint32_t token = row - head * tiling->totalQ;
            const uint64_t rowBase = static_cast<uint64_t>(head) * tiling->strideOutHead +
                                     static_cast<uint64_t>(token) * tiling->strideOutToken;
            AscendC::DataCopy(srcScore[r * n], score[rowBase], n);
            AscendC::CreateVecIndex(srcIndex.ReinterpretCast<int32_t>()[r * n], static_cast<int32_t>(0), n);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::Sort32(prop, srcScore, srcIndex, static_cast<int32_t>(nRow * (n / MSA_TOPK_SORT32_LEN)));
        AscendC::PipeBarrier<PIPE_V>();
        uint16_t count32[MSA_TOPK_MRG_SRC_NUM] = {MSA_TOPK_SORT32_LEN, MSA_TOPK_SORT32_LEN, MSA_TOPK_SORT32_LEN,
                                                  MSA_TOPK_SORT32_LEN};
        uint32_t sortedNum[MSA_TOPK_MRG_SRC_NUM];
        constexpr uint32_t listFloats = MSA_TOPK_SORT32_PAIR_FLOATS;
        AscendC::MrgSortSrcList<float> level1(prop[0], prop[listFloats], prop[listFloats * 2U], prop[listFloats * 3U]);
        AscendC::MrgSort<float>(propTmp, level1, count32, sortedNum, MSA_TOPK_MRG_MASK_ALL,
                                static_cast<int32_t>(nRow * (n / (MSA_TOPK_SORT32_LEN * MSA_TOPK_MRG_SRC_NUM))));
        AscendC::PipeBarrier<PIPE_V>();
        uint16_t count128[MSA_TOPK_MRG_SRC_NUM] = {MSA_TOPK_DENSE_K, MSA_TOPK_DENSE_K, 0, 0};
        for (uint32_t r = 0; r < nRow; ++r) {
            auto src0 = propTmp[r * propFloats];
            auto src1 = propTmp[r * propFloats + n];
            AscendC::MrgSortSrcList<float> level2(src0, src1, src0, src0);
            AscendC::MrgSort<float>(prop[r * propFloats], level2, count128, sortedNum, MSA_TOPK_MRG_MASK_LO2, 1);
        }
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID3);
        uint8_t tied[MSA_TOPK_DENSE_BATCH] = {};
        for (uint32_t r = 0; r < nRow; ++r) {
            auto sorted = prop[r * propFloats];
            const float boundary = sorted.GetValue((k - 1U) * MSA_TOPK_SORT_PAIR);
            const float next = sorted.GetValue(k * MSA_TOPK_SORT_PAIR);
            tied[r] = (boundary == next) ? 1U : 0U;
        }
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID3);
        auto extScore = ubTrunk_[n * nRow * MSA_TOPK_SORT_PAIR + propFloats * nRow * MSA_TOPK_SORT_PAIR];
        auto extIndex = extScore[nRow * k].ReinterpretCast<uint32_t>();
        uint32_t nKeep = 0;
        uint32_t keepRow[MSA_TOPK_DENSE_BATCH];
        for (uint32_t r = 0; r < nRow; ++r) {
            if (tied[r] != 0U) {
                continue;
            }
            AscendC::Extract(extScore[nKeep * k], extIndex[nKeep * k], prop[r * propFloats],
                             static_cast<int32_t>(k / MSA_TOPK_SORT32_LEN));
            keepRow[nKeep] = rows[r];
            ++nKeep;
        }
        if (nKeep > 0U) {
            AscendC::PipeBarrier<PIPE_V>();
            auto key = srcScore;
            auto keyIndex = srcIndex.ReinterpretCast<int32_t>();
            for (uint32_t r = 0; r < nKeep; ++r) {
                AscendC::Cast(key[r * k], extIndex[r * k].ReinterpretCast<int32_t>(), AscendC::RoundMode::CAST_RINT, k);
            }
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(key, key, -1.0f, nKeep * k);
            for (uint32_t r = 0; r < nKeep; ++r) {
                AscendC::CreateVecIndex(keyIndex[r * k], static_cast<int32_t>(0), k);
            }
            auto sortedKey = prop;
            auto keyTmp = propTmp;
            AscendC::Sort32(sortedKey, key, srcIndex, static_cast<int32_t>(nKeep * (k / MSA_TOPK_SORT32_LEN)));
            AscendC::PipeBarrier<PIPE_V>();
            uint16_t countK[MSA_TOPK_MRG_SRC_NUM] = {MSA_TOPK_SORT32_LEN, MSA_TOPK_SORT32_LEN, MSA_TOPK_SORT32_LEN,
                                                     MSA_TOPK_SORT32_LEN};
            AscendC::MrgSortSrcList<float> keyMerge(sortedKey[0], sortedKey[listFloats], sortedKey[listFloats * 2U],
                                                    sortedKey[listFloats * 3U]);
            AscendC::MrgSort<float>(keyTmp, keyMerge, countK, sortedNum, MSA_TOPK_MRG_MASK_ALL,
                                    static_cast<int32_t>(nKeep));
            AscendC::PipeBarrier<PIPE_V>();
            for (uint32_t r = 0; r < nKeep; ++r) {
                auto slotOut = srcScore[r * k].ReinterpretCast<uint32_t>();
                auto dummy = srcScore[nKeep * k + r * k];
                AscendC::Extract(dummy, slotOut, keyTmp[r * (k * MSA_TOPK_SORT_PAIR)],
                                 static_cast<int32_t>(k / MSA_TOPK_SORT32_LEN));
            }
            AscendC::PipeBarrier<PIPE_V>();
            for (uint32_t r = 0; r < nKeep; ++r) {
                auto slotOut = srcScore[r * k].ReinterpretCast<uint32_t>();
                auto byteOff = prop[r * k].ReinterpretCast<uint32_t>();
                AscendC::ShiftLeft(byteOff, slotOut, MSA_TOPK_GATHER_BYTE_SHIFT, static_cast<int32_t>(k));
                auto outScore = propTmp[r * k];
                auto outIndex = propTmp[nKeep * k + r * k].ReinterpretCast<int32_t>();
                AscendC::Gather(outScore, extScore[r * k], byteOff, 0U, k);
                AscendC::Gather(outIndex, extIndex[r * k].ReinterpretCast<int32_t>(), byteOff, 0U, k);
            }
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            for (uint32_t r = 0; r < nKeep; ++r) {
                auto outScore = propTmp[r * k];
                auto outIndex = propTmp[nKeep * k + r * k].ReinterpretCast<int32_t>();
                const uint64_t outBase = static_cast<uint64_t>(keepRow[r]) * k;
                AscendC::DataCopy(indices[outBase], outIndex, k);
                if (writeValues) {
                    AscendC::DataCopy(values[outBase], outScore, k);
                }
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            for (uint32_t r = 0; r < nKeep; ++r) {
                WriteCount(keepRow[r], k);
            }
        }
        for (uint32_t r = 0; r < nRow; ++r) {
            if (tied[r] == 0U) {
                continue;
            }
            const uint32_t row = rows[r];
            const uint32_t head = row / tiling->totalQ;
            const uint32_t token = row - head * tiling->totalQ;
            SelectRow(tiling, score, indices, values, qlen, klen, head, token, writeValues);
        }
    }

    // 256 列、k=128：一次分数排序加一次列号排序，中间不再把向量流水排空。
    __aicore__ inline bool EmitDense256(const AscendC::GlobalTensor<float>& score,
                                        AscendC::GlobalTensor<int32_t>& indices, AscendC::GlobalTensor<float>& values,
                                        uint64_t rowBase, uint64_t outBase, uint32_t rowStride, bool writeValues)
    {
        constexpr uint32_t n = MSA_TOPK_DENSE_COLS;
        constexpr uint32_t k = MSA_TOPK_DENSE_K;
        if (!ChunkCopyFits(0U, n, rowStride)) {
            return false;
        }
        auto srcScore = ubTrunk_;
        auto srcIndex = ubTrunk_[n].ReinterpretCast<uint32_t>();
        auto sorted = ubTrunk_[n * MSA_TOPK_SORT_PAIR];
        auto sortTmp = ubTrunk_[n * MSA_TOPK_SORT_PAIR * 2U];
        AscendC::DataCopy(srcScore, score[rowBase], n);
        auto srcIndexI = srcIndex.ReinterpretCast<int32_t>();
        AscendC::CreateVecIndex(srcIndexI, static_cast<int32_t>(0), n);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::Sort<float, true>(sorted, srcScore, srcIndex, sortTmp, static_cast<int32_t>(n / MSA_TOPK_SORT32_LEN));
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID3);
        const float boundary = sorted.GetValue((k - 1U) * MSA_TOPK_SORT_PAIR);
        const float next = sorted.GetValue(k * MSA_TOPK_SORT_PAIR);
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID3);
        if (boundary == next) {
            return false;
        }
        auto extScore = ubTrunk_[n * MSA_TOPK_SORT_PAIR * 3U];
        auto extIndex = ubTrunk_[n * MSA_TOPK_SORT_PAIR * 3U + n].ReinterpretCast<uint32_t>();
        AscendC::Extract(extScore, extIndex, sorted, static_cast<int32_t>(n / MSA_TOPK_SORT32_LEN));
        auto key = ubTrunk_;
        AscendC::Cast(key, extIndex.ReinterpretCast<int32_t>(), AscendC::RoundMode::CAST_RINT, k);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(key, key, -1.0f, k);
        auto slotI = ubTrunk_[k].ReinterpretCast<int32_t>();
        AscendC::CreateVecIndex(slotI, static_cast<int32_t>(0), k);
        auto sorted2 = ubTrunk_[n * MSA_TOPK_SORT_PAIR];
        auto tmp2 = ubTrunk_[n * MSA_TOPK_SORT_PAIR * 2U];
        AscendC::Sort<float, true>(sorted2, key, slotI.ReinterpretCast<uint32_t>(), tmp2,
                                   static_cast<int32_t>(k / MSA_TOPK_SORT32_LEN));
        auto slotOut = ubTrunk_.ReinterpretCast<uint32_t>();
        auto dummy = ubTrunk_[k];
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Extract(dummy, slotOut, sorted2, static_cast<int32_t>(k / MSA_TOPK_SORT32_LEN));
        AscendC::PipeBarrier<PIPE_V>();
        auto byteOff = ubTrunk_[n * MSA_TOPK_SORT_PAIR].ReinterpretCast<uint32_t>();
        AscendC::ShiftLeft(byteOff, slotOut, MSA_TOPK_GATHER_BYTE_SHIFT, static_cast<int32_t>(k));
        AscendC::PipeBarrier<PIPE_V>();
        auto outScore = ubTrunk_[n * MSA_TOPK_SORT_PAIR * 2U];
        auto outIndex = ubTrunk_[n * MSA_TOPK_SORT_PAIR * 2U + k].ReinterpretCast<int32_t>();
        AscendC::Gather(outScore, extScore, byteOff, 0U, k);
        AscendC::Gather(outIndex, extIndex.ReinterpretCast<int32_t>(), byteOff, 0U, k);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::DataCopy(indices[outBase], outIndex, k);
        if (writeValues) {
            AscendC::DataCopy(values[outBase], outScore, k);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        WriteCount(outBase / k, k);
        return true;
    }

#if defined(MSA_COMPILE_MXFP4_TOPK16)
    // Radix has selected the 16 columns. Ordering by column puts the prefix before the tail.
    __aicore__ inline void WriteRadixIndices(const AscendC::LocalTensor<int32_t>& selected,
                                             AscendC::GlobalTensor<int32_t>& indices, uint64_t outBase)
    {
        constexpr uint32_t limit = MSA_TOPK_DEFAULT;
        constexpr uint32_t lanes = MSA_TOPK_SORT32_LEN;
        auto keys = ubTrunk_;
        auto pairs = selected[lanes].template ReinterpretCast<float>();
        auto ordered = ubTrunk_[lanes].ReinterpretCast<uint32_t>();
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Duplicate(selected[limit], MSA_TOPK_PAD_INDEX, lanes - limit);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(keys, selected, AscendC::RoundMode::CAST_RINT, lanes);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(keys, keys, -1.0F, lanes);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Sort32(pairs, keys, selected.ReinterpretCast<uint32_t>(), 1);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Extract(keys, ordered, pairs, 1);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::DataCopy(indices[outBase], ordered.ReinterpretCast<int32_t>(), limit);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        WriteCount(outBase / limit, limit);
    }

    // Validate the cached prefix once, including graph padding after the last active token.
    __aicore__ inline bool HasUniformQuerySlots(const MsaIndexScoreTilingData* __restrict tiling) const
    {
        constexpr uint32_t tokens = MSA_MXFP4_GROUPED_Q_LEN;
        if (!lensReady_ || tiling->numQHeads <= 1U || tiling->numKvHeads != 1U || tiling->headDim != MSA_K_TILE ||
            tiling->topk != MSA_TOPK_DEFAULT || tiling->sparseMode != MSA_SPARSE_MODE_DEFAULT ||
            tiling->queryLayout != MSA_QUERY_LAYOUT_TND || !MsaIsPaKeyLayout(tiling->keyLayout) ||
            tiling->totalQ != tiling->batch * tokens) {
            return false;
        }
        const uint32_t active = static_cast<uint32_t>(qUb_.GetValue(tiling->batch));
        if (active > tiling->totalQ) {
            return false;
        }
        for (uint32_t b = 0U; b < tiling->batch; ++b) {
            // The four-row selector needs all active rows to fit in UB.
            if (tiling->strideOutToken > MSA_TOPK_TRUNK / 2U && b * tokens < active &&
                ValidBlocks(tiling, kUb_.GetValue(b), tokens, 0) > MSA_TOPK_TRUNK / 2U) {
                return false;
            }
            const uint32_t expected = b * tokens < active ? b * tokens : active;
            if (static_cast<uint32_t>(qUb_.GetValue(b)) != expected) {
                return false;
            }
        }
        return true;
    }

    __aicore__ inline void RankUniformSlots(const MsaIndexScoreTilingData* __restrict tiling,
                                            const AscendC::GlobalTensor<float>& score,
                                            AscendC::GlobalTensor<int32_t>& indices,
                                            AscendC::GlobalTensor<float>& values,
                                            const AscendC::GlobalTensor<int32_t>& qlen,
                                            const AscendC::GlobalTensor<int32_t>& klen, uint32_t vid, uint32_t aivNum,
                                            uint64_t rows)
    {
        const uint32_t active = static_cast<uint32_t>(qUb_.GetValue(tiling->batch));
        constexpr uint32_t group = 4U;
        for (uint64_t row = vid * group; row < rows; row += aivNum * group) {
            const uint32_t head = static_cast<uint32_t>(row / tiling->totalQ);
            const uint32_t token = static_cast<uint32_t>(row % tiling->totalQ);
            const int32_t length = token < active ? kUb_.GetValue(token / MSA_MXFP4_GROUPED_Q_LEN) : 0;
            const uint32_t valid = ValidBlocks(tiling, length, MSA_MXFP4_GROUPED_Q_LEN, 0);
            if (token + group <= active && valid >= MSA_TOPK_DEFAULT && valid <= MSA_TOPK_TRUNK / 2U &&
                tiling->strideOutToken >= valid && tiling->strideOutToken - valid <= UINT32_MAX / sizeof(float)) {
                const uint64_t base = static_cast<uint64_t>(head) * tiling->strideOutHead +
                                      static_cast<uint64_t>(token) * tiling->strideOutToken;
                DecodeRows(score, indices, values, base, row, valid, tiling->strideOutToken);
                continue;
            }
            for (uint32_t j = 0U; j < group; ++j) {
                AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
                SelectRow<true>(tiling, score, indices, values, qlen, klen, head, token + j, true,
                                token + j < active ? length : 0);
            }
        }
    }

    __aicore__ inline void LoadDecodeRows(const AscendC::GlobalTensor<float>& score, uint64_t base, uint32_t valid,
                                          uint32_t stride, uint32_t cols, uint32_t rows)
    {
        AscendC::DataCopyExtParams copy{};
        copy.blockCount = static_cast<uint16_t>(rows);
        copy.blockLen = valid * sizeof(float);
        copy.srcStride = (stride - valid) * sizeof(float);
        copy.dstStride = (cols - MsaAlignUpPow2(valid, MSA_FP32_PER_BLOCK)) / MSA_FP32_PER_BLOCK;
        AscendC::DataCopyPad(ubTrunk_, score[base], copy, AscendC::DataCopyPadExtParams<float>{});
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    }

    __aicore__ inline void StoreDecodeRows(AscendC::GlobalTensor<int32_t>& indices,
                                           AscendC::GlobalTensor<float>& values, uint64_t row, uint32_t rows,
                                           uint32_t valid, const AscendC::LocalTensor<uint32_t>& ids,
                                           const AscendC::LocalTensor<uint32_t>& val,
                                           const AscendC::LocalTensor<int32_t>& count)
    {
        constexpr uint32_t k = MSA_TOPK_DEFAULT;
        const uint64_t outBase = row * k;
        AscendC::Duplicate(count, static_cast<int32_t>(MsaMinU32(valid, k)), MSA_FP32_PER_BLOCK);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::DataCopyExtParams copy{1U, rows * k * static_cast<uint32_t>(sizeof(uint32_t)), 0U, 0U, 0U};
        AscendC::DataCopyPad(indices[outBase], ids.ReinterpretCast<int32_t>(), copy);
        AscendC::DataCopyPad(values[outBase], val.ReinterpretCast<float>(), copy);
        if (hasCount_) {
            AscendC::DataCopyExtParams params{};
            params.blockCount = 1U;
            params.blockLen = rows * sizeof(int32_t);
            AscendC::DataCopyPad(gCount_[row], count, params);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    }

    __aicore__ inline void DecodeRows(const AscendC::GlobalTensor<float>& score,
                                      AscendC::GlobalTensor<int32_t>& indices, AscendC::GlobalTensor<float>& values,
                                      uint64_t base, uint64_t row, uint32_t valid, uint32_t stride)
    {
        constexpr uint32_t group = 4U;
        constexpr uint32_t cols = MSA_TOPK_TRUNK / 2U;
        constexpr uint32_t k = MSA_TOPK_DEFAULT;
        auto words = ubTrunk_.ReinterpretCast<uint32_t>();
        // The two score panels and compact outputs must stay below the cached length vectors.
        static_assert(group * (cols * 2U + 2U * k + 1U) + MSA_FP32_PER_BLOCK <= MSA_TOPK_LEN_FLOAT_OFF);
        auto ids = words[group * cols * 2U];
        auto val = ids[group * k];
        auto count = val[group * k].ReinterpretCast<int32_t>();
        LoadDecodeRows(score, base, valid, stride, cols, group);
        constexpr uint32_t width = UniformRadixTop16::HISTOGRAM_INPUTS;
        const uint32_t rankCols = valid <= width ? width : cols;
        UniformRadixTop16::SelectDecodeRows(reinterpret_cast<__ubuf__ uint32_t*>(words.GetPhyAddr()),
                                            reinterpret_cast<__ubuf__ uint32_t*>(ids.GetPhyAddr()),
                                            reinterpret_cast<__ubuf__ uint32_t*>(val.GetPhyAddr()), valid, rankCols);
        StoreDecodeRows(indices, values, row, group, valid, ids, val, count);
    }

    __aicore__ inline void DecodeWindowRows(const AscendC::GlobalTensor<float>& score,
                                            AscendC::GlobalTensor<int32_t>& indices,
                                            AscendC::GlobalTensor<float>& values, uint64_t base, uint64_t row,
                                            uint32_t valid, uint32_t stride, uint32_t n)
    {
        constexpr uint32_t group = 4U;
        constexpr uint32_t width = UniformRadixTop16::HISTOGRAM_INPUTS;
        constexpr uint32_t maxCols = UniformRadixTop16::WINDOW_PAGES;
        constexpr uint32_t k = MSA_TOPK_DEFAULT;
        static_assert(group == 4U && maxCols % (group * width) == 0U);
        static_assert(2U * (maxCols + group * k) + MSA_FP32_PER_BLOCK <= MSA_TOPK_LEN_FLOAT_OFF);
        const uint32_t cols = MsaAlignUpPow2(MsaMaxU32(1U, valid), width);
        auto words = ubTrunk_.ReinterpretCast<uint32_t>();
        auto ids = words[n * cols * 2U];
        auto val = ids[group * k];
        auto count = val[group * k].ReinterpretCast<int32_t>();
        // A whole group beyond the active prefix needs no score read or row-by-row selection.
        if (valid == 0U) {
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::Duplicate(ids, UINT32_MAX, group * k);
            AscendC::Duplicate(val.ReinterpretCast<float>(), MSA_FILL_VALUE, group * k);
        } else {
            LoadDecodeRows(score, base, valid, stride, cols, n);
            auto* src = reinterpret_cast<__ubuf__ uint32_t*>(words.GetPhyAddr());
            UniformRadixTop16::SelectWindowRows(src, src + n * cols,
                                                reinterpret_cast<__ubuf__ uint32_t*>(ids.GetPhyAddr()),
                                                reinterpret_cast<__ubuf__ uint32_t*>(val.GetPhyAddr()), valid, cols, n);
        }
        StoreDecodeRows(indices, values, row, n, valid, ids, val, count);
    }

    // Carry the selected FP32 bits as Sort32 payloads. Only the small column IDs are converted.
    __aicore__ inline void WriteRadixPairs(const AscendC::LocalTensor<float>& selectedValues,
                                           const AscendC::LocalTensor<int32_t>& selectedIndices,
                                           AscendC::GlobalTensor<int32_t>& indices,
                                           AscendC::GlobalTensor<float>& values, uint64_t outBase)
    {
        constexpr uint32_t k = MSA_TOPK_DEFAULT;
        constexpr uint32_t lanes = MSA_TOPK_SORT32_LEN;
        static_assert(lanes == k * 2U);
        // Leave the first 2 * k words and a count block for scalar writes on the next empty row.
        auto count = ubTrunk_[lanes + MSA_FP32_PER_BLOCK].ReinterpretCast<int32_t>();
        auto columns = ubTrunk_[lanes + k].ReinterpretCast<int32_t>();
        auto ordered = ubTrunk_[lanes * 2U].ReinterpretCast<uint32_t>();
        auto keys = ubTrunk_[lanes * 3U];
        auto pairs = selectedValues[lanes];
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(keys, selectedIndices, AscendC::RoundMode::CAST_RINT, k);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(keys, keys, -1.0F, k);
        AscendC::Duplicate(keys[k], MSA_FILL_VALUE, lanes - k);
        AscendC::PipeBarrier<PIPE_V>();
        // The unused payload lanes alias the adjacent selected IDs and sort after all valid columns.
        AscendC::Sort32(pairs, keys, selectedValues.ReinterpretCast<uint32_t>(), 1);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Extract(keys, ordered, pairs, 1);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(keys, keys, -1.0F, k);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(columns, keys, AscendC::RoundMode::CAST_RINT, k);
        AscendC::Duplicate(count, static_cast<int32_t>(k), MSA_FP32_PER_BLOCK);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::DataCopyExtParams params{};
        params.blockCount = 1U;
        params.blockLen = k * sizeof(int32_t);
        AscendC::DataCopyPad(indices[outBase], columns, params);
        AscendC::DataCopyPad(values[outBase], ordered.ReinterpretCast<float>(), params);
        if (hasCount_) {
            params.blockLen = sizeof(int32_t);
            AscendC::DataCopyPad(gCount_[outBase / k], count, params);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    }

#endif

    // 长行 Top16 使用阈值选择，再按 prefix/tail 列号输出。
    template <bool UNIFORM_Q8>
    __aicore__ inline bool EmitRadix16(const AscendC::GlobalTensor<float>& score,
                                       AscendC::GlobalTensor<int32_t>& indices, AscendC::GlobalTensor<float>& values,
                                       uint64_t rowBase, uint64_t outBase, uint32_t valid, uint32_t k,
                                       uint32_t rowStride, uint32_t tailStart, bool writeValues)
    {
        constexpr uint32_t kExpected = MSA_TOPK_DEFAULT;
        if (k != kExpected || valid < kExpected || valid > MSA_TOPK_SORT_CHUNK ||
            !ChunkCopyFits(0U, valid, rowStride)) {
            return false;
        }
        const uint32_t nAlign = MsaAlignUpPow2(valid, MSA_TOPK_SORT32_LEN);
        const uint32_t copyCount = MsaAlignUpPow2(valid, MSA_FP32_PER_BLOCK);
        auto srcScore = ubTrunk_;
        AscendC::DataCopy(srcScore, score[rowBase], copyCount);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        for (uint32_t i = valid; i < nAlign; ++i) {
            srcScore.SetValue(i, MSA_FILL_VALUE);
        }
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);

        auto dstValue = ubTrunk_[nAlign];
        auto dstIndex = ubTrunk_[nAlign + kExpected].ReinterpretCast<int32_t>();
        auto tmp = ubTrunk_[nAlign + kExpected * MSA_TOPK_SORT_PAIR].ReinterpretCast<uint8_t>();
        AscendC::LocalTensor<bool> finishLocal;
        TopkTiling topkTiling = {};
        AscendC::TopKInfo topkInfo{1, static_cast<int32_t>(nAlign), static_cast<int32_t>(valid)};
        static constexpr AscendC::TopKConfig radixConfig = {AscendC::TopKAlgo::RADIX_SELECT,
                                                            AscendC::TopKOrder::LARGEST, false};
        AscendC::TopK<float, false, false, false, AscendC::TopKMode::TOPK_NORMAL, radixConfig>(
            dstValue, dstIndex, srcScore, dstIndex, finishLocal, tmp, kExpected, topkTiling, topkInfo, true);
#if defined(MSA_COMPILE_MXFP4_TOPK16)
        if (!writeValues) {
            WriteRadixIndices(dstIndex, indices, outBase);
            return true;
        }
        // The consumed input row provides four vectors of scratch, separate from TopK outputs.
        constexpr uint32_t pairScratch = 4U * MSA_TOPK_SORT32_LEN;
        if (UNIFORM_Q8 && nAlign >= pairScratch && tailStart == 0U) {
            WriteRadixPairs(dstValue, dstIndex, indices, values, outBase);
            return true;
        }
#endif
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID3);
        nsel_ = kExpected;
        for (uint32_t i = 0; i < kExpected; ++i) {
            sel_[i] = {dstValue.GetValue(i), dstIndex.GetValue(i)};
        }
        WriteOutputs(indices, values, outBase, kExpected, tailStart, writeValues);
        return true;
    }

    // tailStart==0 时入选集合按列号升序即可。分数排序后用向量重排，不再逐个标量读。
    __aicore__ inline bool EmitIndexOrder(const AscendC::GlobalTensor<float>& score,
                                          AscendC::GlobalTensor<int32_t>& indices, AscendC::GlobalTensor<float>& values,
                                          uint64_t rowBase, uint64_t outBase, uint32_t valid, uint32_t limit,
                                          uint32_t k, uint32_t rowStride, bool writeValues)
    {
        uint32_t mAlign = MsaAlignUpPow2(limit, MSA_TOPK_SORT32_LEN);
        if (mAlign < MSA_TOPK_SORT32_LEN) {
            mAlign = MSA_TOPK_SORT32_LEN;
        }
        if (valid == 0U || valid > MSA_TOPK_SORT_CHUNK || k > mAlign || (k % MSA_FP32_PER_BLOCK) != 0U ||
            !ChunkCopyFits(0U, valid, rowStride)) {
            return false;
        }
        SortColumns(0U, valid, score, rowBase);
        uint32_t nAlign = MsaAlignUpPow2(valid, MSA_TOPK_SORT32_LEN);
        if (nAlign < MSA_TOPK_SORT32_LEN) {
            nAlign = MSA_TOPK_SORT32_LEN;
        }
        auto sorted = ubTrunk_[nAlign * MSA_TOPK_SORT_PAIR];
        if (limit < valid) {
            const float boundary = sorted.GetValue((limit - 1U) * MSA_TOPK_SORT_PAIR);
            const float next = sorted.GetValue(limit * MSA_TOPK_SORT_PAIR);
            AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID3);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID3);
            if (boundary == next) {
                return false;
            }
        }
        auto extScore = ubTrunk_;
        auto extIndex = ubTrunk_[nAlign].ReinterpretCast<uint32_t>();
        AscendC::Extract(extScore, extIndex, sorted, static_cast<int32_t>(nAlign / MSA_TOPK_SORT32_LEN));
        AscendC::PipeBarrier<PIPE_V>();
        const uint32_t keyBase = nAlign * MSA_TOPK_SORT_PAIR;
        const uint32_t slotBase = keyBase + mAlign;
        const uint32_t sort2 = slotBase + mAlign;
        const uint32_t tmp2 = sort2 + mAlign * MSA_TOPK_SORT_PAIR;
        auto key = ubTrunk_[keyBase];
        AscendC::Cast(key, extIndex.ReinterpretCast<int32_t>(), AscendC::RoundMode::CAST_RINT, limit);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(key, key, -1.0f, limit);
        if (mAlign > limit) {
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
            for (uint32_t i = limit; i < mAlign; ++i) {
                key.SetValue(i, MSA_FILL_VALUE);
            }
            AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
        }
        auto slotI = ubTrunk_[slotBase].ReinterpretCast<int32_t>();
        AscendC::CreateVecIndex(slotI, static_cast<int32_t>(0), mAlign);
        auto sorted2 = ubTrunk_[sort2];
        auto tmp = ubTrunk_[tmp2];
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID3);
        AscendC::Sort<float, true>(sorted2, key, slotI.ReinterpretCast<uint32_t>(), tmp,
                                   static_cast<int32_t>(mAlign / MSA_TOPK_SORT32_LEN));
        auto slotOut = ubTrunk_[keyBase].ReinterpretCast<uint32_t>();
        auto dummy = ubTrunk_[keyBase + mAlign];
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Extract(dummy, slotOut, sorted2, static_cast<int32_t>(mAlign / MSA_TOPK_SORT32_LEN));
        AscendC::PipeBarrier<PIPE_V>();
        auto byteOff = ubTrunk_[sort2].ReinterpretCast<uint32_t>();
        AscendC::ShiftLeft(byteOff, slotOut, MSA_TOPK_GATHER_BYTE_SHIFT, static_cast<int32_t>(limit));
        AscendC::PipeBarrier<PIPE_V>();
        auto outScore = ubTrunk_[tmp2];
        auto outIndex = ubTrunk_[tmp2 + k].ReinterpretCast<int32_t>();
        AscendC::Gather(outScore, extScore, byteOff, 0U, limit);
        AscendC::Gather(outIndex, extIndex.ReinterpretCast<int32_t>(), byteOff, 0U, limit);
        if (k > limit) {
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
            for (uint32_t j = limit; j < k; ++j) {
                outIndex.SetValue(j, MSA_TOPK_INVALID_INDEX);
                if (writeValues) {
                    outScore.SetValue(j, MSA_FILL_VALUE);
                }
            }
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        } else {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        }
        AscendC::DataCopy(indices[outBase], outIndex, k);
        if (writeValues) {
            AscendC::DataCopy(values[outBase], outScore, k);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        WriteCount(outBase / k, limit);
        return true;
    }

    __aicore__ inline void SelectBySort(const AscendC::GlobalTensor<float>& score, uint64_t rowBase, uint32_t valid,
                                        uint32_t limit, uint32_t rowStride)
    {
        nsel_ = 0;
        for (uint32_t begin = 0; begin < valid; begin += MSA_TOPK_SORT_CHUNK) {
            uint32_t count = valid - begin;
            if (count > MSA_TOPK_SORT_CHUNK) {
                count = MSA_TOPK_SORT_CHUNK;
            }
            if (!ChunkCopyFits(begin, count, rowStride)) {
                nsel_ = 0;
                worst_ = 0;
                for (uint32_t col = 0; col < valid; ++col) {
                    Consider(score.GetValue(rowBase + col), static_cast<int32_t>(col), limit);
                }
                return;
            }
            SortColumns(begin, count, score, rowBase);
            uint32_t nAlign = MsaAlignUpPow2(count, MSA_TOPK_SORT32_LEN);
            if (nAlign < MSA_TOPK_SORT32_LEN) {
                nAlign = MSA_TOPK_SORT32_LEN;
            }
            auto sorted = ubTrunk_[nAlign * MSA_TOPK_SORT_PAIR];
            uint32_t nChunk = 0;
            TakeTop(sorted, nAlign, static_cast<int32_t>(begin), static_cast<int32_t>(begin + count), limit, cand_,
                    nChunk);
            if (nsel_ == 0U) {
                for (uint32_t i = 0; i < nChunk; ++i) {
                    sel_[i] = cand_[i];
                }
                nsel_ = nChunk;
                continue;
            }
            uint32_t mergedAlign = 0;
            SortCandidates(sel_, nsel_, cand_, nChunk, mergedAlign);
            TakeTop(ubTrunk_[mergedAlign * MSA_TOPK_SORT_PAIR], mergedAlign, 0, MSA_TOPK_PAD_INDEX, limit, sel_, nsel_);
        }
    }

    // 前缀列号升序在前，尾块列号升序在后。用排序键代替 O(k^2) 插入。
    __aicore__ inline void OrderSelected(uint32_t tailStart)
    {
        if (nsel_ <= 1U) {
            for (uint32_t i = 0; i < nsel_; ++i) {
                cand_[i] = sel_[i];
            }
            return;
        }
        uint32_t nAlign = MsaAlignUpPow2(nsel_, MSA_TOPK_SORT32_LEN);
        if (nAlign < MSA_TOPK_SORT32_LEN) {
            nAlign = MSA_TOPK_SORT32_LEN;
        }
        auto srcScore = ubTrunk_;
        auto srcIndexI = ubTrunk_[nAlign].ReinterpretCast<int32_t>();
        constexpr float kTailBias = MSA_TOPK_TAIL_KEY_BIAS;
        for (uint32_t i = 0; i < nsel_; ++i) {
            float key = static_cast<float>(sel_[i].index);
            if (sel_[i].index >= static_cast<int32_t>(tailStart)) {
                key += kTailBias;
            }
            srcScore.SetValue(i, -key);
            srcIndexI.SetValue(i, static_cast<int32_t>(i));
        }
        for (uint32_t i = nsel_; i < nAlign; ++i) {
            srcScore.SetValue(i, MSA_FILL_VALUE);
            srcIndexI.SetValue(i, MSA_TOPK_PAD_INDEX);
        }
        SortLoaded(nAlign);
        auto sortedBits = ubTrunk_[nAlign * MSA_TOPK_SORT_PAIR].ReinterpretCast<uint32_t>();
        for (uint32_t i = 0; i < nsel_; ++i) {
            const uint32_t slot = sortedBits.GetValue(i * MSA_TOPK_SORT_PAIR + 1U);
            cand_[i] = sel_[slot];
        }
    }

    // 每行有效块数等于该行写出的非 -1 下标个数。块长 128 上它就是本行的 nsel 或 limit，随索引同一轮写出。
    __aicore__ inline void WriteCount(uint64_t row, uint32_t count)
    {
        if (!hasCount_) {
            return;
        }
        // 快路径刚用向量读过 ubTrunk_ 开头。标量覆盖同一地址前要等向量结束，否则是 UB 上的 WAR。
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
        auto slot = ubTrunk_.ReinterpretCast<int32_t>();
        slot.SetValue(0, static_cast<int32_t>(count));
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID2);
        AscendC::DataCopyExtParams params;
        params.blockCount = 1;
        params.blockLen = static_cast<uint32_t>(sizeof(int32_t));
        params.srcStride = 0;
        params.dstStride = 0;
        AscendC::DataCopyPad(gCount_[row], slot, params);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID2);
    }

    __aicore__ inline void WriteOutputs(AscendC::GlobalTensor<int32_t>& indices, AscendC::GlobalTensor<float>& values,
                                        uint64_t outBase, uint32_t k, uint32_t tailStart, bool writeValues)
    {
        OrderSelected(tailStart);
        // 先在 UB 里排好。k 是 8 的倍数时按 32B DataCopy。
        // 否则按字节 DataCopyPad，避免 32B DataCopy 写进下一行，也不走刷不干净的 GM SetValue。
        const bool copyOut = (k % MSA_FP32_PER_BLOCK) == 0U;
        auto dstIndex = ubTrunk_.ReinterpretCast<int32_t>();
        const uint32_t valueOff = MsaAlignUpPow2(k, MSA_FP32_PER_BLOCK);
        auto dstValue = ubTrunk_[valueOff];
        for (uint32_t j = 0; j < k; ++j) {
            int32_t index = MSA_TOPK_INVALID_INDEX;
            float value = MSA_FILL_VALUE;
            if (j < nsel_) {
                index = cand_[j].index;
                value = cand_[j].score;
            }
            dstIndex.SetValue(j, index);
            if (writeValues) {
                dstValue.SetValue(j, value);
            }
        }
        // DataCopyPad 的 UB 源须 32B 对齐。topk 不是 8 的倍数且同时写 values 时，
        // 紧跟在分数后的 int32 会落在 16B 边界，950 上报 MTE 地址不对齐。
        const uint32_t countElems = valueOff + (writeValues ? k : 0U);
        const uint32_t countOff = MsaAlignUpPow2(countElems, MSA_FP32_PER_BLOCK);
        auto countSlot = ubTrunk_[countOff].ReinterpretCast<int32_t>();
        if (hasCount_) {
            countSlot.SetValue(0, static_cast<int32_t>(nsel_));
        }
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        if (copyOut) {
            AscendC::DataCopy(indices[outBase], dstIndex, k);
            if (writeValues) {
                AscendC::DataCopy(values[outBase], dstValue, k);
            }
        } else {
            AscendC::DataCopyExtParams params;
            params.blockCount = 1;
            params.blockLen = k * static_cast<uint32_t>(sizeof(int32_t));
            params.srcStride = 0;
            params.dstStride = 0;
            AscendC::DataCopyPad(indices[outBase], dstIndex, params);
            if (writeValues) {
                params.blockLen = k * static_cast<uint32_t>(sizeof(float));
                AscendC::DataCopyPad(values[outBase], dstValue, params);
            }
        }
        if (hasCount_) {
            AscendC::DataCopyExtParams countParams;
            countParams.blockCount = 1;
            countParams.blockLen = static_cast<uint32_t>(sizeof(int32_t));
            countParams.srcStride = 0;
            countParams.dstStride = 0;
            AscendC::DataCopyPad(gCount_[outBase / k], countSlot, countParams);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    }

#if defined(MSA_COMPILE_MXFP4_TOPK16)
    __aicore__ inline void SelectPrefillPacked16(const AscendC::GlobalTensor<float>& score,
                                                 AscendC::GlobalTensor<int32_t>& indices, uint64_t rowBase,
                                                 uint64_t outBase, uint32_t valid)
    {
        constexpr uint32_t cols = MSA_TOPK_TRUNK;
        auto words = ubTrunk_.ReinterpretCast<uint32_t>();
        auto ids = words[cols];
        auto hist = ids[cols];
        const AscendC::DataCopyExtParams scoreCopy{1U, cols * sizeof(float), 0U, 0U, 0U};
        AscendC::DataCopyPad(ubTrunk_, score[rowBase], scoreCopy, AscendC::DataCopyPadExtParams<float>{});
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        UniformRadixTop16::SelectPackedTop16<true>(reinterpret_cast<__ubuf__ uint32_t*>(words.GetPhyAddr()),
                                                   reinterpret_cast<__ubuf__ uint32_t*>(ids.GetPhyAddr()),
                                                   reinterpret_cast<__ubuf__ uint32_t*>(hist.GetPhyAddr()), valid);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        const AscendC::DataCopyExtParams indexCopy{1U, MSA_TOPK_DEFAULT * sizeof(int32_t), 0U, 0U, 0U};
        AscendC::DataCopyPad(indices[outBase], ids.template ReinterpretCast<int32_t>(), indexCopy);
        if (hasCount_) {
            AscendC::DataCopyExtParams params{};
            params.blockCount = 1;
            params.blockLen = sizeof(int32_t);
            auto count = hist[UniformRadixTop16::RANK_IN_HIST + UniformRadixTop16::COUNT_IN_RANK]
                             .template ReinterpretCast<int32_t>();
            AscendC::DataCopyPad(gCount_[outBase / MSA_TOPK_DEFAULT], count, params);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    }

    __aicore__ inline void SelectReadyRow16(const MsaIndexScoreTilingData* __restrict tiling,
                                            const AscendC::GlobalTensor<float>& score,
                                            AscendC::GlobalTensor<int32_t>& indices, uint32_t row)
    {
        constexpr uint32_t rowBlocks = MSA_TOPK_TRUNK;
        const uint64_t rowBase = static_cast<uint64_t>(row) * tiling->strideOutToken;
        const uint64_t outBase = static_cast<uint64_t>(row) * MSA_TOPK_DEFAULT;
        auto words = ubTrunk_.ReinterpretCast<uint32_t>();
        auto ids = words[rowBlocks];
        auto hist = ids[rowBlocks];
        AscendC::DataCopy(ubTrunk_, score[rowBase], rowBlocks);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        UniformRadixTop16::SelectPackedTop16(reinterpret_cast<__ubuf__ uint32_t*>(words.GetPhyAddr()),
                                             reinterpret_cast<__ubuf__ uint32_t*>(ids.GetPhyAddr()),
                                             reinterpret_cast<__ubuf__ uint32_t*>(hist.GetPhyAddr()));
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::DataCopy(indices[outBase], ids.template ReinterpretCast<int32_t>(), MSA_TOPK_DEFAULT);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    }

#endif

    template <bool UNIFORM_Q8 = false>
    __aicore__ inline void SelectRow(const MsaIndexScoreTilingData* __restrict tiling,
                                     const AscendC::GlobalTensor<float>& score, AscendC::GlobalTensor<int32_t>& indices,
                                     AscendC::GlobalTensor<float>& values, const AscendC::GlobalTensor<int32_t>& qlen,
                                     const AscendC::GlobalTensor<int32_t>& klen, uint32_t head, uint32_t token,
                                     bool writeValues, int32_t uniformKvLen = 0)
    {
        int32_t qLen = 0;
        int32_t kvLen = 0;
        int32_t tOff = 0;
        if constexpr (UNIFORM_Q8) {
            qLen = static_cast<int32_t>(MSA_MXFP4_GROUPED_Q_LEN);
            kvLen = uniformKvLen;
            tOff = static_cast<int32_t>(token % MSA_MXFP4_GROUPED_Q_LEN);
        } else if (rowMetaReady_) {
            qLen = qMeta_.GetValue(token);
            kvLen = kvMeta_.GetValue(token);
            tOff = tOffMeta_.GetValue(token);
        } else {
            LoadRequest(tiling, qlen, klen, token, qLen, kvLen, tOff);
        }
        const uint32_t valid = ValidBlocks(tiling, kvLen, qLen, tOff);
        const uint32_t k = tiling->topk;
        const uint64_t rowBase =
            static_cast<uint64_t>(head) * tiling->strideOutHead + static_cast<uint64_t>(token) * tiling->strideOutToken;
        const uint64_t outBase = (static_cast<uint64_t>(head) * tiling->totalQ + token) * k;
        nsel_ = 0;
        worst_ = 0;
        const uint32_t limit = (valid < k) ? valid : k;
        const uint32_t tailStart = (valid / MSA_TOPK_TRUNK) * MSA_TOPK_TRUNK;
        if (limit == MSA_TOPK_DENSE_K && k == MSA_TOPK_DENSE_K && valid == MSA_TOPK_DENSE_COLS && tailStart == 0U &&
            EmitDense256(score, indices, values, rowBase, outBase, tiling->strideOutToken, writeValues)) {
            return;
        }
#if defined(MSA_COMPILE_MXFP4_TOPK16)
        if constexpr (UNIFORM_Q8) {
            // Four 256-bin groups cover the 1024 visible block scores without padding.
            constexpr uint32_t histogramBins = UniformRadixTop16::HISTOGRAM_BINS;
            constexpr uint32_t rowBlocks = MSA_TOPK_TRUNK;
            if (tiling->totalQ == tiling->batch * MSA_MXFP4_GROUPED_Q_LEN && tiling->numQHeads == 1U &&
                uniformKvLen == static_cast<int32_t>(rowBlocks * MSA_BLOCK_SIZE) && valid == rowBlocks &&
                k == MSA_TOPK_DEFAULT && !writeValues) {
                auto words = ubTrunk_.ReinterpretCast<uint32_t>();
                auto ids = words[rowBlocks];
                auto hist = ids[rowBlocks];
                AscendC::DataCopy(ubTrunk_, score[rowBase], rowBlocks);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                UniformRadixTop16::SelectPackedTop16(reinterpret_cast<__ubuf__ uint32_t*>(words.GetPhyAddr()),
                                                     reinterpret_cast<__ubuf__ uint32_t*>(ids.GetPhyAddr()),
                                                     reinterpret_cast<__ubuf__ uint32_t*>(hist.GetPhyAddr()));
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::DataCopy(indices[outBase], ids.template ReinterpretCast<int32_t>(), MSA_TOPK_DEFAULT);
                if (hasCount_) {
                    AscendC::DataCopyExtParams params{};
                    params.blockCount = 1;
                    params.blockLen = sizeof(int32_t);
                    auto constant = hist[UniformRadixTop16::RANK_IN_HIST + UniformRadixTop16::COUNT_IN_RANK]
                                        .template ReinterpretCast<int32_t>();
                    AscendC::DataCopyPad(gCount_[outBase / MSA_TOPK_DEFAULT], constant, params);
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                return;
            }
            if (valid == rowBlocks && k == MSA_TOPK_DEFAULT && !writeValues) {
                auto words = ubTrunk_.ReinterpretCast<uint32_t>();
                auto keys = words[rowBlocks];
                auto ids = keys[rowBlocks];
                auto hist = ids[rowBlocks];
                AscendC::DataCopy(ubTrunk_, score[rowBase], rowBlocks);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                constexpr uint32_t bucket0 = histogramBins;
                constexpr uint32_t bucket1 = bucket0 + histogramBins;
                constexpr uint32_t bucket2 = bucket1 + histogramBins;
                constexpr uint32_t bucket3 = bucket2 + histogramBins;
                constexpr uint32_t kth = bucket3 + histogramBins;
                auto unsupported = hist[kth + histogramBins];
                MapPositiveScoreKeys(reinterpret_cast<__ubuf__ uint32_t*>(words.GetPhyAddr()),
                                     reinterpret_cast<__ubuf__ uint32_t*>(keys.GetPhyAddr()),
                                     reinterpret_cast<__ubuf__ uint32_t*>(unsupported.GetPhyAddr()), rowBlocks);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID3);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID3);
                const bool compact = unsupported.GetValue(0U) == 0U;
                AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID3);
                AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID3);
                if (compact) {
                    MsaTopk32Gather::LiTopKVF<false, true>(ids, ids, keys, hist, hist[bucket0], hist[bucket1],
                                                           hist[bucket2], hist[bucket3], hist[kth], MSA_TOPK_DEFAULT,
                                                           rowBlocks);
                } else {
                    MapTop16FloatKeys(reinterpret_cast<__ubuf__ uint32_t*>(words.GetPhyAddr()), rowBlocks, rowBlocks);
                    AscendC::PipeBarrier<PIPE_V>();
                    MsaTopk32Gather::LiTopKVF<false>(ids, ids, words, hist, hist[bucket0], hist[bucket1], hist[bucket2],
                                                     hist[bucket3], hist[kth], MSA_TOPK_DEFAULT, rowBlocks);
                }
                WriteRadixIndices(ids.template ReinterpretCast<int32_t>(), indices, outBase);
                return;
            }
        }
#endif
#if defined(MSA_COMPILE_MXFP4_TOPK16)
        constexpr uint32_t packedColumns = MSA_TOPK_TRUNK;
        constexpr uint32_t minPackedColumns = packedColumns - MSA_FP32_PER_BLOCK + 1U;
        if constexpr (!UNIFORM_Q8) {
            if (MSA_A5_USE_C2UB && !writeValues && k == MSA_TOPK_DEFAULT &&
                tiling->queryLayout == MSA_QUERY_LAYOUT_TND && tiling->keyLayout == MSA_KEY_LAYOUT_BBND &&
                tiling->sparseMode == MSA_SPARSE_MODE_RIGHT_DOWN && tiling->numQHeads == 1U &&
                tiling->numKvHeads == 1U && tiling->headDim == MSA_K_TILE && tiling->kvChunks == 1U &&
                tiling->initBlocks == 0U && tiling->localBlocks == 0U && tiling->mxFp4WideN == 0U &&
                tiling->totalQ >= static_cast<uint64_t>(tiling->batch) * MSA_BLOCK_SIZE && valid >= minPackedColumns &&
                valid <= packedColumns && ChunkCopyFits(0U, packedColumns, tiling->strideOutToken)) {
                SelectPrefillPacked16(score, indices, rowBase, outBase, valid);
                return;
            }
        }
#endif
        if (limit == k && EmitRadix16<UNIFORM_Q8>(score, indices, values, rowBase, outBase, valid, k,
                                                  tiling->strideOutToken, tailStart, writeValues)) {
            return;
        }
        if (limit > 0U && tailStart == 0U &&
            EmitIndexOrder(score, indices, values, rowBase, outBase, valid, limit, k, tiling->strideOutToken,
                           writeValues)) {
            return;
        }
        if (limit > 0U) {
            SelectBySort(score, rowBase, valid, limit, tiling->strideOutToken);
        }
        WriteOutputs(indices, values, outBase, k, tailStart, writeValues);
    }

    MsaTopkCand sel_[MSA_TOPK_MAX];
    MsaTopkCand cand_[MSA_TOPK_MAX];
    AscendC::LocalTensor<float> ubTrunk_;
    AscendC::LocalTensor<int32_t> qUb_;
    AscendC::LocalTensor<int32_t> kUb_;
    AscendC::LocalTensor<int32_t> qMeta_;
    AscendC::LocalTensor<int32_t> kvMeta_;
    AscendC::LocalTensor<int32_t> tOffMeta_;
    uint32_t nsel_ = 0;
    uint32_t worst_ = 0;
    bool lensReady_ = false;
    bool rowMetaReady_ = false;
    bool hasCount_ = false;
    AscendC::GlobalTensor<int32_t> gCount_;
};

#undef MSA_COMPILE_MXFP4_TOPK16

} // namespace MsaIndexScoreNs

#endif // MSA_INDEX_SCORE_TOPK_ARCH35_H
