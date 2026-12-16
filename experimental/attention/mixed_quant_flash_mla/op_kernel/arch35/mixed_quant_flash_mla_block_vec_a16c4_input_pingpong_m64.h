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
 * \file mixed_quant_flash_mla_block_vec_a16c4_input_pingpong_m64.h
 * \brief A16C4 M=64 vector block: 每个 AIV 负责每个 32 行 half 中的 16 行，
 *        因此逐 half 的 softmax 计算与 A16C4 M=32 路径一致；对外 tile 为 64 行，
 *        使 KV prepare/dequant 次数减半。
 */

#ifndef MIXED_QUANT_FLASH_MLA_BLOCK_VEC_A16C4_INPUT_PINGPONG_M64_H
#define MIXED_QUANT_FLASH_MLA_BLOCK_VEC_A16C4_INPUT_PINGPONG_M64_H
#include "mixed_quant_flash_mla_common_def.h"
namespace BaseApi {
__simd_callee__ inline uint32_t A16C4VisibleCols(int32_t kvOffset, uint32_t rowIdx, uint32_t groupSize, uint32_t cols)
{
    const int32_t visible = kvOffset + static_cast<int32_t>(rowIdx / groupSize);
    return visible <= 0 ? 0U : (static_cast<uint32_t>(visible) < cols ? static_cast<uint32_t>(visible) : cols);
}

// 模板参数：FIRST 表示当前 query tile 的首个 S2 块；CAUSAL 启用因果掩码；
// FULLK 表示当前 KV tile 的 128 列全部有效（跳过第一遍掩码过滤与写回）；
// SKIPMASK 表示该因果 tile 不可能出现整行无效，可跳过第二遍逐行掩码。
template <bool FIRST, bool CAUSAL = false, bool FULLK = false, bool SKIPMASK = false>
__simd_vf__ inline void A16C4Softmax128(__ubuf__ bfloat16_t* out, __ubuf__ float* src, __ubuf__ float* oldMax,
                                        __ubuf__ float* newMax, __ubuf__ float* newSum, uint16_t rows, uint32_t cols,
                                        float scale, int32_t kvOffset = 0, uint32_t rowBase = 0, uint32_t groupSize = 1)
{
    using namespace AscendC::Reg;
    auto all = CreateMask<float, MaskPattern::ALL>();
    auto halfAll = CreateMask<bfloat16_t, MaskPattern::ALL>();
    RegTensor<float> x0, x1, m, tmp, inf, e0, e1, sum;
    RegTensor<bfloat16_t> c0, c1, p;
    Duplicate(inf, -3.402823466e38f);
    auto maxWrite = newMax;
    UnalignReg ms;
    for (uint16_t r = 0; r < rows; ++r) {
        LoadAlign(x0, src + r * 128);
        LoadAlign(x1, src + r * 128 + 64);
        Muls(x0, x0, scale, all);
        Muls(x1, x1, scale, all);
        if constexpr (!FULLK) {
            uint32_t rowCols = cols;
            if constexpr (CAUSAL) {
                rowCols = A16C4VisibleCols(kvOffset, rowBase + r, groupSize, cols);
            }
            uint32_t n0 = rowCols, n1 = rowCols > 64 ? rowCols - 64 : 0;
            auto valid0 = UpdateMask<float>(n0);
            auto valid1 = UpdateMask<float>(n1);
            Select(x0, x0, inf, valid0);
            Select(x1, x1, inf, valid1);
            StoreAlign<float, StoreDist::DIST_NORM_B32>(src + r * 128, x0, all);
            StoreAlign<float, StoreDist::DIST_NORM_B32>(src + r * 128 + 64, x1, all);
        }
        Max(m, x0, x1, all);
        Reduce<ReduceType::MAX, float, float, MaskMergeMode::ZEROING>(m, m, all);
        StoreUnAlign<float, PostLiteral::POST_MODE_UPDATE>(maxWrite, m, ms, 1);
    }
    StoreUnAlignPost<float, PostLiteral::POST_MODE_UPDATE>(maxWrite, ms, 0);
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    if constexpr (!FIRST) {
        LoadAlign(m, newMax);
        LoadAlign(tmp, oldMax);
        Max(m, m, tmp, all);
        StoreAlign<float, StoreDist::DIST_NORM_B32>(newMax, m, all);
    }
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    auto sumWrite = newSum;
    UnalignReg ss;
    static constexpr CastTrait cast0 = {RegLayout::ZERO, SatMode::NO_SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
    static constexpr CastTrait cast1 = {RegLayout::ONE, SatMode::NO_SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
    for (uint16_t r = 0; r < rows; ++r) {
        LoadAlign<float, LoadDist::DIST_BRC_B32>(m, newMax + r);
        LoadAlign<float, LoadDist::DIST_DINTLV_B32>(x0, x1, src + r * 128);
        if constexpr (FULLK) {
            // FULLK 路径跳过了第一遍的乘 scale 与写回，src 中仍是原始 bmm1 结果；
            // 这里重新乘以 scale（乘积与写回再读逐 bit 一致），无需读回带掩码路径写入的 UB tile。
            Muls(x0, x0, scale, all);
            Muls(x1, x1, scale, all);
        }
        ExpSub(e0, x0, m, all);
        ExpSub(e1, x1, m, all);
        if constexpr (CAUSAL && !SKIPMASK) {
            // The interleaved load puts even and odd columns in separate registers.
            // Explicitly zero invalid probabilities: an empty row uses a finite max
            // sentinel, so ExpSub(sentinel, sentinel) alone would produce ones.
            const uint32_t rowCols = A16C4VisibleCols(kvOffset, rowBase + r, groupSize, cols);
            uint32_t evenCols = (rowCols + 1U) / 2U;
            uint32_t oddCols = rowCols / 2U;
            auto evenValid = UpdateMask<float>(evenCols);
            auto oddValid = UpdateMask<float>(oddCols);
            Duplicate(tmp, 0.0f);
            Select(e0, e0, tmp, evenValid);
            Select(e1, e1, tmp, oddValid);
        }
        // 当因果 tile 不可能出现整行无效（kvOffset > 0）时，第一遍的哨兵值写回已让
        // ExpSub 将无效列下溢为 0，因此上面逐行的 UpdateMask/Duplicate/Select 是多余的。
        // SKIPMASK 路径跳过这段逐行掩码：尾部 drain tile 中串行暴露的 softmax 因此缩短，
        // 且不改变任何输出 bit（无效列均为 0，有效列不变）。
        Add(sum, e0, e1, all);
        Reduce<ReduceType::SUM, float, float, MaskMergeMode::ZEROING>(sum, sum, all);
        StoreUnAlign<float, PostLiteral::POST_MODE_UPDATE>(sumWrite, sum, ss, 1);
        Cast<bfloat16_t, float, cast0>(c0, e0, all);
        Cast<bfloat16_t, float, cast1>(c1, e1, all);
        Or((RegTensor<uint16_t>&)p, (RegTensor<uint16_t>&)c0, (RegTensor<uint16_t>&)c1, halfAll);
        auto dst = out + r * 16;
        StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY, PostLiteral::POST_MODE_UPDATE>(dst, p, 17, 1, halfAll);
    }
    StoreUnAlignPost<float, PostLiteral::POST_MODE_UPDATE>(sumWrite, ss, 0);
}

template <bool First>
__simd_vf__ inline void A16C4SoftmaxOnlineRow(__ubuf__ bfloat16_t* out, __ubuf__ float* src, __ubuf__ float* oldMax,
                                              __ubuf__ float* oldSum, __ubuf__ float* previousExp, uint16_t rows,
                                              float scale)
{
    using namespace AscendC::Reg;
    RegTensor<float> even, odd, mx, reduced, sum, prev, denom, factor;
    RegTensor<bfloat16_t> pEven, pOdd, packed;
    auto all = CreateMask<float, MaskPattern::ALL>();
    auto allBf16 = CreateMask<bfloat16_t, MaskPattern::ALL>();
    UnalignReg maxStore, sumStore, expStore;
    auto newMax = oldMax;
    auto newSum = oldSum;
    static constexpr CastTrait evenTrait = {RegLayout::ZERO, SatMode::NO_SAT, MaskMergeMode::ZEROING,
                                            RoundMode::CAST_RINT};
    static constexpr CastTrait oddTrait = {RegLayout::ONE, SatMode::NO_SAT, MaskMergeMode::ZEROING,
                                           RoundMode::CAST_RINT};
    for (uint16_t row = 0; row < rows; ++row) {
        LoadAlign<float, LoadDist::DIST_DINTLV_B32>(even, odd, src + row * 128);
        Muls(even, even, scale, all);
        Muls(odd, odd, scale, all);
        Max(mx, even, odd, all);
        Reduce<ReduceType::MAX, float, float, MaskMergeMode::ZEROING>(reduced, mx, all);
        Duplicate(mx, reduced, all);
        if constexpr (!First) {
            LoadAlign<float, LoadDist::DIST_BRC_B32>(prev, oldMax + row);
            Max(mx, mx, prev, all);
        }
        ExpSub(even, even, mx, all);
        ExpSub(odd, odd, mx, all);
        Add(sum, even, odd, all);
        Reduce<ReduceType::SUM, float, float, MaskMergeMode::ZEROING>(sum, sum, all);
        if constexpr (!First) {
            ExpSub(factor, prev, mx, all);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(denom, oldSum + row);
            Mul(denom, factor, denom, all);
            Add(sum, denom, sum, all);
            StoreUnAlign<float, PostLiteral::POST_MODE_UPDATE>(previousExp, factor, expStore, 1);
        }
        StoreUnAlign<float, PostLiteral::POST_MODE_UPDATE>(newMax, mx, maxStore, 1);
        StoreUnAlign<float, PostLiteral::POST_MODE_UPDATE>(newSum, sum, sumStore, 1);
        Cast<bfloat16_t, float, evenTrait>(pEven, even, all);
        Cast<bfloat16_t, float, oddTrait>(pOdd, odd, all);
        Or((RegTensor<uint16_t>&)packed, (RegTensor<uint16_t>&)pEven, (RegTensor<uint16_t>&)pOdd, allBf16);
        auto dst = out + row * 16;
        StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY, PostLiteral::POST_MODE_UPDATE>(dst, packed, 17, 1,
                                                                                             allBf16);
    }
    StoreUnAlignPost<float, PostLiteral::POST_MODE_UPDATE>(newMax, maxStore, 0);
    StoreUnAlignPost<float, PostLiteral::POST_MODE_UPDATE>(newSum, sumStore, 0);
    if constexpr (!First) {
        StoreUnAlignPost<float, PostLiteral::POST_MODE_UPDATE>(previousExp, expStore, 0);
    }
}

__simd_vf__ inline void A16C4FinalizeEmptyRows(__ubuf__ float* sum, uint32_t rows)
{
    using namespace AscendC::Reg;
    auto valid = UpdateMask<float>(rows);
    RegTensor<float> z, zero, one;
    LoadAlign(z, sum);
    Duplicate(zero, 0.0f);
    Duplicate(one, 1.0f);
    MaskReg empty;
    Compare<float, CMPMODE::EQ>(empty, z, zero, valid);
    Select(z, one, z, empty);
    StoreAlign<float, StoreDist::DIST_NORM_B32>(sum, z, valid);
}

// Build per-row broadcast layout [s0,s0,s1,s1,...,s15,s15] (32 b16/row) with
// vector ops: DIST_US_B16 2x-upsamples the 16 row scales.
__simd_vf__ inline void A16C4BuildScaleBcast(__ubuf__ bfloat16_t* bcast, __ubuf__ bfloat16_t* scales, uint16_t rows)
{
    using namespace AscendC::Reg;
    MaskReg m32 = CreateMask<bfloat16_t, MaskPattern::VL32>();
    RegTensor<bfloat16_t> s;
    __ubuf__ bfloat16_t* pOut = bcast;
    for (uint16_t r = 0; r < rows; ++r) {
        LoadAlign<bfloat16_t, LoadDist::DIST_US_B16>(s, scales + r * A16C4_SCALE_GROUPS);
        StoreAlign<bfloat16_t, PostLiteral::POST_MODE_UPDATE, StoreDist::DIST_NORM>(pOut, s, A16C4_SCALE_GROUP_ELEMS,
                                                                                    m32);
    }
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
}
// scale_broadcast: DIST_E2B_B16 broadcasts every b16 to one DataBlock (16 elems);
// the duplicated layout makes each scale span 32 elems, replacing per-c Gather.
// Load/store use running UB pointers + POST_MODE_UPDATE (store stride 264 blocks ==
// 4224 elems, the c-group stride), matching the verified micro-benchmark.
template <uint16_t NzPitch>
__simd_callee__ inline void A16C4PrepareFp4GroupNzMicro32(__ubuf__ uint8_t*& packed, __ubuf__ bfloat16_t*& bcast,
                                                          __ubuf__ bfloat16_t*& out,
                                                          AscendC::Reg::RegTensor<fp4x2_e2m1_t>& codes,
                                                          AscendC::Reg::RegTensor<bfloat16_t>& v,
                                                          AscendC::Reg::RegTensor<bfloat16_t>& scale,
                                                          AscendC::Reg::MaskReg& all)
{
    using namespace AscendC::Reg;
    static constexpr CastTrait from4 = {RegLayout::ZERO, SatMode::UNKNOWN, MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
    LoadAlign<uint8_t, PostLiteral::POST_MODE_UPDATE, LoadDist::DIST_UNPACK4_B8>((RegTensor<uint8_t>&)codes, packed,
                                                                                 A16C4_NOPE_GROUP_BYTES);
    Cast<bfloat16_t, fp4x2_e2m1_t, from4>(v, codes, all);
    LoadAlign<bfloat16_t, PostLiteral::POST_MODE_UPDATE, LoadDist::DIST_E2B_B16>(scale, bcast,
                                                                                 A16C4_SCALE_BCAST_STEP_BLOCKS);
    Mul(v, v, scale, all);
    StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY, PostLiteral::POST_MODE_UPDATE>(
        out, v, NzPitch, NzPitch * A16C4_SCALE_BCAST_STEP_BLOCKS, all);
}
template <bool HAS_ROPE, uint16_t NzPitch = A16C4_NZ_ROW_PITCH>
__simd_vf__ inline void A16C4PrepareNzMicro32(__ubuf__ uint8_t* packed, __ubuf__ bfloat16_t* bcast,
                                              __ubuf__ bfloat16_t* rope, __ubuf__ bfloat16_t* dst, uint16_t rows)
{
    using namespace AscendC::Reg;
    MaskReg all = CreateMask<bfloat16_t, MaskPattern::ALL>();
    MaskReg m64 = CreateMask<bfloat16_t, MaskPattern::VL64>();
    RegTensor<fp4x2_e2m1_t> codes;
    RegTensor<bfloat16_t> v, scale;
    __ubuf__ uint8_t* pRaw = packed;
    __ubuf__ bfloat16_t* pBc = bcast;
    __ubuf__ bfloat16_t* pRope = rope;
    __ubuf__ bfloat16_t* pRow = dst;
    for (uint16_t r = 0; r < rows; ++r) {
        __ubuf__ bfloat16_t* pOut = pRow;
        A16C4PrepareFp4GroupNzMicro32<NzPitch>(pRaw, pBc, pOut, codes, v, scale, all);
        A16C4PrepareFp4GroupNzMicro32<NzPitch>(pRaw, pBc, pOut, codes, v, scale, all);
        A16C4PrepareFp4GroupNzMicro32<NzPitch>(pRaw, pBc, pOut, codes, v, scale, all);
        A16C4PrepareFp4GroupNzMicro32<NzPitch>(pRaw, pBc, pOut, codes, v, scale, all);
        if constexpr (HAS_ROPE) {
            LoadAlign<bfloat16_t, PostLiteral::POST_MODE_UPDATE>(v, pRope, A16C4_ROPE_D);
            StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY, PostLiteral::POST_MODE_UPDATE>(pOut, v, NzPitch, 1,
                                                                                                 m64);
        }
        pRow += A16C4_NZ_TOKEN_STRIDE_ELEMS;
    }
}

} // namespace BaseApi

#include "mixed_quant_flash_mla_block_vec.h"
#include "mixed_quant_flash_mla_block_cube_a16c4_m64.h"
namespace BaseApi {
using A16C4VecBase64 =
    MixedQuantFlashMlaBlockVecFp8<bfloat16_t, float, bfloat16_t, LayOutTypeEnum::LAYOUT_TND, LayOutTypeEnum::LAYOUT_TND,
                                  static_cast<S1TemplateType>(A16C4_M64_PROFILE_M), S2TemplateType::Aligned128,
                                  DTemplateType::Aligned576, DTemplateType::Aligned512, false, KvLayoutType_PA_BNBD,
                                  true>;
template <bool FiaM12 = false>
class MixedQuantFlashMlaBlockVecA16C4InputPingpongM64 : public A16C4VecBase64 {
    GlobalTensor<uint8_t> cache_;
    GlobalTensor<bfloat16_t> scale_, rope_;
    GlobalTensor<int32_t> pages_;
    TBuf<> prep_;
    static constexpr uint32_t RAW_BYTES = qfmla_a16c4::kUbRawBytes;
    static constexpr uint32_t ROPE_BYTES = qfmla_a16c4::kUbRopeBytes;
    static constexpr uint32_t NZ_BYTES = qfmla_a16c4::kUbNzBytes;
    static constexpr uint32_t INPUT_BYTES = RAW_BYTES + qfmla_a16c4::kUbScaleBytes;
    static constexpr uint32_t STAGE1_BYTES = qfmla_a16c4::kUbStage1Bytes;
    // 16-row NZ micro-tiles (pitch 17, identical to the proven Pair geometry)
    // let the vec FP4 dequant (V) of one micro-tile overlap the MTE3 L1 store of
    // the previous one. Two such staging buffers fit the spare UB.
    static constexpr uint32_t NZ16_BYTES = (A16C4_BLOCK_ELEMS + 1U) * A16C4_HEAD_DIM_QK * A16C4_BYTES_BF16;
    static constexpr uint32_t PREP_BYTES_DB =
        A16C4_INPUT_SLOTS * INPUT_BYTES + A16C4_MAX_HALVES * ROPE_BYTES + 2U * NZ16_BYTES + qfmla_a16c4::kUbBcastBytes;
    static_assert(PREP_BYTES_DB == qfmla_a16c4::kUbPrepareDbBytes, "non-Pair prep size mismatch with contract");
    static_assert(qfmla_a16c4::kUbFixedBytes + qfmla_a16c4::kUbLongMaskIndicesBytes +
                          qfmla_a16c4::kUbShortMaskIndicesBytes + PREP_BYTES_DB <=
                      qfmla_a16c4::kRequiredUbBytes,
                  "non-Pair UB usage must be covered by kRequiredUbBytes");
    // Softmax slots: 3 in-flight task slots x 2 halves x 64 floats. The VF
    // stores a full 64-lane vector, so each half needs its own 256 B lane.
    static constexpr uint32_t SOFTMAX_HALF_ELEMS = A16C4_SOFTMAX_SLOT_ELEMS;
    static constexpr uint32_t SOFTMAX_SLOT_ELEMS = A16C4_MAX_HALVES * SOFTMAX_HALF_ELEMS;
    static constexpr uint32_t NZ_SHARED_EVENT = 10;
    static constexpr uint32_t PAIR_P_COPIED_EVENT = 12; // MTE3 to V
    static constexpr uint32_t PAIR_P_READY_EVENT = 14;  // V to MTE3
    // Second NZ staging buffer events (non-Pair only). 15 is unused in the
    // V->MTE3 direction and 13 is unused in the MTE3->V direction for this path.
    static constexpr uint32_t NZ_B1_READY_EVENT = 15; // V to MTE3
    static constexpr uint32_t NZ_B1_FREE_EVENT = 13;  // MTE3 to V
    // Reservation is per hard-event direction. These ranges do not overlap for a given direction.
    static constexpr uint32_t ROPE_INPUT_EVENT_BASE = 12;
    static constexpr uint32_t PACKED_INPUT_EVENT_BASE = ROPE_INPUT_EVENT_BASE + A16C4_MAX_HALVES;
    bool pending_[A16C4_INPUT_SLOTS] = {};
    uint32_t generation_[A16C4_INPUT_SLOTS] = {};

public:
    __aicore__ inline MixedQuantFlashMlaBlockVecA16C4InputPingpongM64(ConstInfoX& ci)
        : A16C4VecBase64(ci)
    {}
    __aicore__ inline void InitPrepare(GM_ADDR cache, GM_ADDR scale, GM_ADDR rope, GM_ADDR pages)
    {
        cache_.SetGlobalBuffer(cache);
        scale_.SetGlobalBuffer((__gm__ bfloat16_t*)scale);
        rope_.SetGlobalBuffer((__gm__ bfloat16_t*)rope);
        pages_.SetGlobalBuffer((__gm__ int32_t*)pages);
    }
    __aicore__ inline void InitVecBlock(GM_ADDR qs, GM_ADDR ks, GM_ADDR vs, GM_ADDR lse, GM_ADDR out, GM_ADDR ws,
                                        QSeqParserType& parser, GM_ADDR mask)
    {
        A16C4VecBase64::InitVecBlock(nullptr, nullptr, nullptr, lse, out, ws, parser, mask);
    }
    template <bool Pair = false>
    __aicore__ inline void InitBuffers()
    {
        using T = float;
        constexpr uint32_t extraAcc = Pair ? A16C4PairMemory::ACC_HALF_BYTES : 0U;
        struct UbLayout {
            /* Cross-core region (same offsets as the cube block) */
            uint8_t bmm1Res[1][UB_MM1_RES_BUF_BYTES]; // 16 KiB: 2 halves x 8 KiB per AIV
            uint8_t bmm2Res[1][UB_MM2_RES_BUF_BYTES]; // 64 KiB: 2 halves x 32 KiB per AIV
            /* Vec-specific region */
            uint8_t stage2Out[UB_STAGE2_OUT_BUF_BYTES + extraAcc]; // 64 KiB: 2 persistent halves
            uint8_t stage1Out[Pair ? 2 : 1][STAGE1_BYTES];         // 16-row P tile, reused per half
            uint8_t softmaxSum[A16C4_SLOTS][SOFTMAX_SLOT_ELEMS * sizeof(T)];
            uint8_t softmaxMax[A16C4_SLOTS][SOFTMAX_SLOT_ELEMS * sizeof(T)];
            uint8_t softmaxExp[A16C4_SLOTS][SOFTMAX_SLOT_ELEMS * sizeof(T)];
            uint8_t commonTmp[qfmla_a16c4::kUbCommonTmpBytes];
            uint8_t lseOut[qfmla_a16c4::kUbLseOrBroadcastBytes];
            uint8_t maxBrdcst[qfmla_a16c4::kUbLseOrBroadcastBytes];
            uint8_t sumBrdcst[qfmla_a16c4::kUbLseOrBroadcastBytes];
        };
        static_assert(sizeof(UbLayout) == qfmla_a16c4::kUbFixedBytes + extraAcc + (Pair ? STAGE1_BYTES : 0U),
                      "A16C4 UB layout mismatch");
        static_assert(UB_VSELR_INDEXES_BUF_BYTES == qfmla_a16c4::kUbLongMaskIndicesBytes,
                      "A16C4 mask index layout mismatch");

        ubMmResBuffers_ = LocalTensor<uint8_t>(TPosition::VECIN, 0,
                                               SIZE_OF_MEMBER(UbLayout, bmm1Res) + SIZE_OF_MEMBER(UbLayout, bmm2Res));
        stage2OutBuf_ = LocalTensor<uint8_t>(TPosition::VECIN, OFFSET_OF_MEMBER(UbLayout, stage2Out),
                                             SIZE_OF_MEMBER(UbLayout, stage2Out))
                            .template ReinterpretCast<T>();
        stage1OutBufs_ = LocalTensor<uint8_t>(TPosition::VECIN, OFFSET_OF_MEMBER(UbLayout, stage1Out),
                                              SIZE_OF_MEMBER(UbLayout, stage1Out));
        softmaxSumBuf_ = LocalTensor<uint8_t>(TPosition::VECIN, OFFSET_OF_MEMBER(UbLayout, softmaxSum),
                                              SIZE_OF_MEMBER(UbLayout, softmaxSum))
                             .template ReinterpretCast<T>();
        softmaxMaxBuf_ = LocalTensor<uint8_t>(TPosition::VECIN, OFFSET_OF_MEMBER(UbLayout, softmaxMax),
                                              SIZE_OF_MEMBER(UbLayout, softmaxMax))
                             .template ReinterpretCast<T>();
        softmaxExpBuf_ = LocalTensor<uint8_t>(TPosition::VECIN, OFFSET_OF_MEMBER(UbLayout, softmaxExp),
                                              SIZE_OF_MEMBER(UbLayout, softmaxExp))
                             .template ReinterpretCast<T>();
        commonTBuf_ = LocalTensor<uint8_t>(TPosition::VECIN, OFFSET_OF_MEMBER(UbLayout, commonTmp),
                                           SIZE_OF_MEMBER(UbLayout, commonTmp));
        lseOutBuf_ =
            LocalTensor<uint8_t>(TPosition::VECIN, OFFSET_OF_MEMBER(UbLayout, lseOut), SIZE_OF_MEMBER(UbLayout, lseOut))
                .template ReinterpretCast<float>();
        maxBrdcstBuf_ = LocalTensor<uint8_t>(TPosition::VECIN, OFFSET_OF_MEMBER(UbLayout, maxBrdcst),
                                             SIZE_OF_MEMBER(UbLayout, maxBrdcst))
                            .template ReinterpretCast<float>();
        sumBrdcstBuf_ = LocalTensor<uint8_t>(TPosition::VECIN, OFFSET_OF_MEMBER(UbLayout, sumBrdcst),
                                             SIZE_OF_MEMBER(UbLayout, sumBrdcst))
                            .template ReinterpretCast<float>();

        // Advance the TPipe cursor past the absolute-offset region before any
        // TBuf allocation, keeping vselr/prep buffers disjoint from it.
        TBuf<> ubLayoutPadBuf;
        GetTPipePtr()->InitBuffer(ubLayoutPadBuf, sizeof(UbLayout));
        GetTPipePtr()->InitBuffer(vselrIndexesBuf_[static_cast<int>(VselrIndexEnum::GT_64_AND_LTE_128_INDEX)],
                                  UB_VSELR_INDEXES_BUF_BYTES);
        GetTPipePtr()->InitBuffer(vselrIndexesBuf_[static_cast<int>(VselrIndexEnum::GT_0_AND_LTE_64_INDEX)],
                                  qfmla_a16c4::kUbShortMaskIndicesBytes);
        l1PBuffers_ = LocalTensor<uint8_t>(TPosition::A1, Pair ? A16C4PairMemory::P_OFFSET : A16C4Memory64::P_OFFSET,
                                           A16C4Memory64::P_SLOTS * A16C4Memory64::P_BYTES);
        GetTPipePtr()->InitBuffer(prep_, Pair ? A16C4PairMemory::PREP_BYTES : PREP_BYTES_DB);
    }
    __aicore__ inline void ArmPairedPvGroup()
    {
        for (uint32_t half = 0; half < A16C4_MAX_HALVES; ++half) {
            CrossCoreSetFlag<A16C4_CROSS_CORE_FLAG_GROUP, PIPE_V>(A16C4Memory64::MM2_FLAG + half);
        }
    }
    template <bool Pair = false>
    __aicore__ inline void UnInitCrossCoreSync()
    {
        // KV free is a single counting token per AIV channel; drain KV_SLOTS.
        for (uint32_t i = 0; i < (Pair ? A16C4PairMemory::KV_SLOTS : A16C4Memory64::KV_SLOTS); ++i) {
            CrossCoreWaitFlag<A16C4_CROSS_CORE_FLAG_GROUP, PIPE_MTE3>(A16C4Memory64::KV_FREE);
        }
        for (uint32_t i = 0; i < A16C4Memory64::P_SLOTS; ++i) {
            CrossCoreWaitFlag<A16C4_CROSS_CORE_FLAG_GROUP, PIPE_MTE3>(A16C4Memory64::P_FREE + i);
        }
    }
    template <bool Pair = false>
    __aicore__ inline void StartPrepareSection()
    {
        for (uint32_t slot = 0; slot < A16C4_INPUT_SLOTS; ++slot) {
            pending_[slot] = false;
        }
        SetFlag<HardEvent::V_MTE2>(PACKED_INPUT_EVENT_BASE);
        SetFlag<HardEvent::V_MTE2>(PACKED_INPUT_EVENT_BASE + 1);
        SetFlag<HardEvent::V_MTE2>(ROPE_INPUT_EVENT_BASE);
        SetFlag<HardEvent::V_MTE2>(ROPE_INPUT_EVENT_BASE + 1);
        SetFlag<HardEvent::MTE3_V>(PACKED_INPUT_EVENT_BASE);
        SetFlag<HardEvent::MTE3_V>(PACKED_INPUT_EVENT_BASE + 1);
        SetFlag<HardEvent::MTE3_V>(NZ_SHARED_EVENT);
        if constexpr (!Pair) {
            SetFlag<HardEvent::MTE3_V>(NZ_B1_FREE_EVENT);
        }
        if constexpr (Pair) {
            SetFlag<HardEvent::MTE3_V>(PAIR_P_COPIED_EVENT);
        }
    }
    template <bool Pair = false>
    __aicore__ inline void FinishPrepareSection()
    {
        WaitFlag<HardEvent::V_MTE2>(PACKED_INPUT_EVENT_BASE);
        WaitFlag<HardEvent::V_MTE2>(PACKED_INPUT_EVENT_BASE + 1);
        WaitFlag<HardEvent::V_MTE2>(ROPE_INPUT_EVENT_BASE);
        WaitFlag<HardEvent::V_MTE2>(ROPE_INPUT_EVENT_BASE + 1);
        WaitFlag<HardEvent::MTE3_V>(PACKED_INPUT_EVENT_BASE);
        WaitFlag<HardEvent::MTE3_V>(PACKED_INPUT_EVENT_BASE + 1);
        WaitFlag<HardEvent::MTE3_V>(NZ_SHARED_EVENT);
        if constexpr (!Pair) {
            WaitFlag<HardEvent::MTE3_V>(NZ_B1_FREE_EVENT);
        }
        PipeBarrier<PIPE_ALL>();
    }
    __aicore__ inline uint32_t PrepareCount(const RunInfoX& ri)
    {
        uint32_t local = constInfo_.subBlockIdx * A16C4_KV_ROWS_PER_AIV;
        uint32_t count = ri.actSingleLoopS2Size > local ? ri.actSingleLoopS2Size - local : 0;
        return count > A16C4_KV_ROWS_PER_AIV ? A16C4_KV_ROWS_PER_AIV : count;
    }
    __aicore__ inline uint64_t PrepareRow(const RunInfoX& ri)
    {
        uint32_t local = constInfo_.subBlockIdx * A16C4_KV_ROWS_PER_AIV;
        int32_t page = pages_.GetValue(ri.bIdx * constInfo_.maxBlockNumPerBatch + (ri.s2Idx + local) / A16C4_S2_ROWS);
        return static_cast<uint64_t>(page) * A16C4_S2_ROWS + (ri.s2Idx + local) % A16C4_S2_ROWS;
    }
    template <bool Pair = false>
    __aicore__ inline void PreloadInput(const RunInfoX& ri)
    {
        uint32_t inputSlot = Pair ? 0U : ri.loop % A16C4_INPUT_SLOTS;
        if (pending_[inputSlot] && generation_[inputSlot] == ri.loop)
            return;
        WaitFlag<HardEvent::V_MTE2>(PACKED_INPUT_EVENT_BASE + inputSlot);
        auto raw = prep_.template Get<uint8_t>()[inputSlot * INPUT_BYTES];
        auto sc = raw[RAW_BYTES].template ReinterpretCast<bfloat16_t>();
        uint32_t count = Pair ? A16C4_KV_ROWS_PER_AIV : PrepareCount(ri);
        if (count) {
            uint64_t row = PrepareRow(ri);
            DataCopy(raw, cache_[row * A16C4_FP4_ROW_BYTES], count * A16C4_FP4_ROW_BYTES);
            DataCopy(sc, scale_[row * A16C4_SCALE_GROUPS], count * A16C4_SCALE_GROUPS);
        }
        SetFlag<HardEvent::MTE2_V>(PACKED_INPUT_EVENT_BASE + inputSlot);
        generation_[inputSlot] = ri.loop;
        pending_[inputSlot] = true;
    }
    template <bool Pair = false>
    __aicore__ inline void PrepareKv(RunInfoX& ri, const RunInfoX* future)
    {
        constexpr uint32_t inputSlots = Pair ? 1U : A16C4_INPUT_SLOTS;
        uint32_t inputSlot = ri.loop % inputSlots;
        PreloadInput<Pair>(ri);
        WaitFlag<HardEvent::MTE2_V>(PACKED_INPUT_EVENT_BASE + inputSlot);
        auto base = prep_.template Get<uint8_t>();
        auto raw = base[inputSlot * INPUT_BYTES];
        auto sc = raw[RAW_BYTES].template ReinterpretCast<bfloat16_t>();
        // 16-row NZ micro-tiles with two staging buffers so the V FP4 dequant of
        // a micro-tile overlaps the MTE3 L1 store of the previous micro-tile (the
        // single buffer used to serialize them). Geometry matches the proven Pair
        // 16-row / pitch-17 layout, so the dequant math is unchanged.
        constexpr uint32_t nzBytes = NZ16_BYTES;
        constexpr uint32_t nzRows = A16C4_BLOCK_ELEMS;
        constexpr uint16_t nzPitch = static_cast<uint16_t>(nzRows + 1U);
        constexpr uint32_t microsPerRope = A16C4_HALF_ROWS / nzRows;
        constexpr uint32_t microCount = A16C4_KV_ROWS_PER_AIV / nzRows;
        constexpr uint32_t nzSpanPerSlot = Pair ? NZ16_BYTES : (2U * NZ16_BYTES);
        // Single bcast tile reused per micro-tile.
        auto bcast = base[inputSlots * INPUT_BYTES + A16C4_MAX_HALVES * ROPE_BYTES + nzSpanPerSlot]
                         .template ReinterpretCast<bfloat16_t>();
        uint32_t dr = Pair ? A16C4_ROPE_D : constInfo_.dSize - A16C4_NOPE_D;
        uint32_t count64 = Pair ? A16C4_KV_ROWS_PER_AIV : PrepareCount(ri);
        uint32_t counts[A16C4_MAX_HALVES] = {count64 > A16C4_HALF_ROWS ? A16C4_HALF_ROWS : count64,
                                             count64 > A16C4_HALF_ROWS ? count64 - A16C4_HALF_ROWS : 0};
        if (count64 && dr) {
            uint64_t row = PrepareRow(ri);
            for (uint32_t part = 0; part < A16C4_MAX_HALVES; ++part) {
                if (counts[part]) {
                    auto ro = base[inputSlots * INPUT_BYTES + part * ROPE_BYTES].template ReinterpretCast<bfloat16_t>();
                    WaitFlag<HardEvent::V_MTE2>(ROPE_INPUT_EVENT_BASE + part);
                    DataCopy(ro, rope_[(row + part * A16C4_HALF_ROWS) * A16C4_ROPE_D], counts[part] * A16C4_ROPE_D);
                    SetFlag<HardEvent::MTE2_V>(ROPE_INPUT_EVENT_BASE + part);
                }
            }
        }
        if constexpr (!Pair) {
            if (future != nullptr) {
                PreloadInput(*future);
            }
        }
        uint32_t slot = ri.loop % (Pair ? A16C4PairMemory::KV_SLOTS : A16C4Memory64::KV_SLOTS);
        auto l1 = LocalTensor<bfloat16_t>(
            TPosition::A1, (Pair ? A16C4PairMemory::Q_BYTES : A16C4Memory64::Q_BYTES) + slot * A16C4Memory64::KV_BYTES,
            A16C4Memory64::KV_BYTES / 2);
        for (uint32_t m = 0; m < microCount; ++m) {
            const uint32_t part = m / microsPerRope;
            const uint32_t ropeOffset = (m % microsPerRope) * nzRows;
            const uint32_t microOffset = m * nzRows;
            const uint32_t remaining = count64 > microOffset ? count64 - microOffset : 0U;
            const uint32_t count = remaining > nzRows ? nzRows : remaining;
            // Non-Pair alternates two NZ staging buffers; Pair keeps its single slot.
            const uint32_t nzBuf = Pair ? 0U : (m & 1U);
            const uint32_t nzReady = (nzBuf == 0U) ? NZ_SHARED_EVENT : NZ_B1_READY_EVENT;
            const uint32_t nzFree = (nzBuf == 0U) ? NZ_SHARED_EVENT : NZ_B1_FREE_EVENT;
            auto nzM = base[inputSlots * INPUT_BYTES + A16C4_MAX_HALVES * ROPE_BYTES + nzBuf * NZ16_BYTES]
                           .template ReinterpretCast<bfloat16_t>();
            auto ro = base[inputSlots * INPUT_BYTES + part * ROPE_BYTES].template ReinterpretCast<bfloat16_t>();
            // Scale expansion does not touch the NZ staging buffer still being read by MTE3.
            if (count) {
                auto scPart = sc[microOffset * A16C4_SCALE_GROUPS];
                A16C4BuildScaleBcast((__ubuf__ bfloat16_t*)bcast.GetPhyAddr(),
                                     (__ubuf__ bfloat16_t*)scPart.GetPhyAddr(), count);
            }
            WaitFlag<HardEvent::MTE3_V>(nzFree);
            if (count < nzRows) {
                Duplicate(nzM, static_cast<bfloat16_t>(0), nzBytes / A16C4_BYTES_BF16);
            }
            if (dr && counts[part] && ropeOffset == 0U) {
                WaitFlag<HardEvent::MTE2_V>(ROPE_INPUT_EVENT_BASE + part);
            }
            if (count) {
                auto rawPart = raw[microOffset * A16C4_FP4_ROW_BYTES];
                if (dr) {
                    A16C4PrepareNzMicro32<true, nzPitch>(
                        (__ubuf__ uint8_t*)rawPart.GetPhyAddr(), (__ubuf__ bfloat16_t*)bcast.GetPhyAddr(),
                        (__ubuf__ bfloat16_t*)ro[ropeOffset * A16C4_ROPE_D].GetPhyAddr(),
                        (__ubuf__ bfloat16_t*)nzM.GetPhyAddr(), count);
                } else {
                    A16C4PrepareNzMicro32<false, nzPitch>(
                        (__ubuf__ uint8_t*)rawPart.GetPhyAddr(), (__ubuf__ bfloat16_t*)bcast.GetPhyAddr(),
                        (__ubuf__ bfloat16_t*)ro.GetPhyAddr(), (__ubuf__ bfloat16_t*)nzM.GetPhyAddr(), count);
                }
            }
            if (dr && counts[part] && ropeOffset + nzRows == A16C4_HALF_ROWS) {
                SetFlag<HardEvent::V_MTE2>(ROPE_INPUT_EVENT_BASE + part);
            }
            if (m + 1U == microCount) {
                SetFlag<HardEvent::V_MTE2>(PACKED_INPUT_EVENT_BASE + inputSlot);
            }
            SetFlag<HardEvent::V_MTE3>(nzReady);
            WaitFlag<HardEvent::V_MTE3>(nzReady);
            if (m == 0U) {
                CrossCoreWaitFlag<A16C4_CROSS_CORE_FLAG_GROUP, PIPE_MTE3>(A16C4Memory64::KV_FREE);
            }
            uint32_t local = constInfo_.subBlockIdx * A16C4_KV_ROWS_PER_AIV + microOffset;
            DataCopy(l1[local * A16C4_NZ_TOKEN_STRIDE_ELEMS], nzM,
                     {static_cast<uint16_t>((Pair ? A16C4_HEAD_DIM_QK : constInfo_.dSize) / A16C4_BLOCK_ELEMS), nzRows,
                      1, A16C4_S2_ROWS - nzRows});
            SetFlag<HardEvent::MTE3_V>(nzFree);
        }
        pending_[inputSlot] = false;
        CrossCoreSetFlag<A16C4_CROSS_CORE_FLAG_GROUP, PIPE_MTE3>(A16C4Memory64::KV_READY);
    }
    // This record has one nonempty page, starting at token zero. No second raw input can be prefetched.
    __aicore__ inline void PrepareSingleShortTile(const RunInfoX& ri)
    {
        const uint16_t span = ri.actS2Size <= A16C4_HALF_ROWS ? A16C4_BLOCK_ELEMS : A16C4_HALF_ROWS;
        const uint32_t local = constInfo_.subBlockIdx * span;
        const uint32_t valid = ri.actSingleLoopS2Size > local ? ri.actSingleLoopS2Size - local : 0U;
        const uint32_t count = valid > span ? span : valid;
        if (count != 0U) {
            auto base = prep_.template Get<uint8_t>();
            auto raw = base;
            auto scale = base[RAW_BYTES].template ReinterpretCast<bfloat16_t>();
            auto rope = base[A16C4_INPUT_SLOTS * INPUT_BYTES].template ReinterpretCast<bfloat16_t>();
            auto nz = base[A16C4_INPUT_SLOTS * INPUT_BYTES + A16C4_MAX_HALVES * ROPE_BYTES]
                          .template ReinterpretCast<bfloat16_t>();
            auto bcast = base[A16C4_INPUT_SLOTS * INPUT_BYTES + A16C4_MAX_HALVES * ROPE_BYTES + NZ_BYTES]
                             .template ReinterpretCast<bfloat16_t>();
            const uint64_t row =
                static_cast<uint64_t>(pages_.GetValue(ri.bIdx * constInfo_.maxBlockNumPerBatch)) * A16C4_S2_ROWS +
                local;
            WaitFlag<HardEvent::V_MTE2>(PACKED_INPUT_EVENT_BASE);
            DataCopy(raw, cache_[row * A16C4_FP4_ROW_BYTES], count * A16C4_FP4_ROW_BYTES);
            DataCopy(scale, scale_[row * A16C4_SCALE_GROUPS], count * A16C4_SCALE_GROUPS);
            const bool hasRope = constInfo_.dSize != A16C4_NOPE_D;
            if (hasRope) {
                WaitFlag<HardEvent::V_MTE2>(ROPE_INPUT_EVENT_BASE);
                DataCopy(rope, rope_[row * A16C4_ROPE_D], count * A16C4_ROPE_D);
            }
            SetFlag<HardEvent::MTE2_V>(PACKED_INPUT_EVENT_BASE);
            WaitFlag<HardEvent::MTE2_V>(PACKED_INPUT_EVENT_BASE);
            A16C4BuildScaleBcast((__ubuf__ bfloat16_t*)bcast.GetPhyAddr(), (__ubuf__ bfloat16_t*)scale.GetPhyAddr(),
                                 count);
            WaitFlag<HardEvent::MTE3_V>(NZ_SHARED_EVENT);
            if (count < span) {
                Duplicate(nz, static_cast<bfloat16_t>(0), NZ_BYTES / A16C4_BYTES_BF16);
            }
            if (hasRope) {
                A16C4PrepareNzMicro32<true>(
                    (__ubuf__ uint8_t*)raw.GetPhyAddr(), (__ubuf__ bfloat16_t*)bcast.GetPhyAddr(),
                    (__ubuf__ bfloat16_t*)rope.GetPhyAddr(), (__ubuf__ bfloat16_t*)nz.GetPhyAddr(), count);
                SetFlag<HardEvent::V_MTE2>(ROPE_INPUT_EVENT_BASE);
            } else {
                A16C4PrepareNzMicro32<false>(
                    (__ubuf__ uint8_t*)raw.GetPhyAddr(), (__ubuf__ bfloat16_t*)bcast.GetPhyAddr(),
                    (__ubuf__ bfloat16_t*)rope.GetPhyAddr(), (__ubuf__ bfloat16_t*)nz.GetPhyAddr(), count);
            }
            SetFlag<HardEvent::V_MTE2>(PACKED_INPUT_EVENT_BASE);
            SetFlag<HardEvent::V_MTE3>(NZ_SHARED_EVENT);
            WaitFlag<HardEvent::V_MTE3>(NZ_SHARED_EVENT);
            CrossCoreWaitFlag<A16C4_CROSS_CORE_FLAG_GROUP, PIPE_MTE3>(A16C4Memory64::KV_FREE);
            auto l1 = LocalTensor<bfloat16_t>(TPosition::A1, A16C4Memory64::Q_BYTES, A16C4Memory64::KV_BYTES / 2U);
            const uint16_t skip = A16C4_HALF_ROWS - span;
            DataCopy(l1[local * A16C4_NZ_TOKEN_STRIDE_ELEMS], nz,
                     {static_cast<uint16_t>(constInfo_.dSize / A16C4_BLOCK_ELEMS), span,
                      static_cast<uint16_t>(1U + skip), static_cast<uint16_t>(A16C4_SLOTS * A16C4_M_ROWS + skip)});
            SetFlag<HardEvent::MTE3_V>(NZ_SHARED_EVENT);
        } else {
            CrossCoreWaitFlag<A16C4_CROSS_CORE_FLAG_GROUP, PIPE_MTE3>(A16C4Memory64::KV_FREE);
        }
        CrossCoreSetFlag<A16C4_CROSS_CORE_FLAG_GROUP, PIPE_MTE3>(A16C4Memory64::KV_READY);
    }
    template <bool Pair = false>
    __aicore__ inline void ProcessVec1(RunInfoX ri, bool tail = false)
    {
        auto mmBase = ubMmResBuffers_.ReinterpretCast<float>();
        auto pBase = stage1OutBufs_.ReinterpretCast<bfloat16_t>();
        auto tmp = commonTBuf_.ReinterpretCast<float>();
        uint32_t halfNum = (ri.actMSize + A16C4_HALF_ROWS - 1) / A16C4_HALF_ROWS;
        halfNum = Pair ? (tail ? 1U : A16C4_MAX_HALVES) : (halfNum > A16C4_MAX_HALVES ? A16C4_MAX_HALVES : halfNum);
        for (uint32_t half = 0; half < halfNum; ++half) {
            uint32_t halfRows = ri.actMSize > half * A16C4_HALF_ROWS ? ri.actMSize - half * A16C4_HALF_ROWS : 0;
            constexpr uint32_t rowsPerAiv =
                FiaM12 ? qfmla_a16c4::kFiaDecodeHeads / qfmla_a16c4::kCvRatio : A16C4_VEC_ROWS_PER_AIV;
            uint32_t vecIdx = constInfo_.subBlockIdx * rowsPerAiv;
            uint32_t actVec = halfRows > vecIdx ? halfRows - vecIdx : 0;
            actVec = Pair ? rowsPerAiv : (actVec > rowsPerAiv ? rowsPerAiv : actVec);
            RunInfoX hri = ri;
            hri.vecMbaseIdx = (FiaM12 ? vecIdx : ri.vecMbaseIdx) + half * A16C4_HALF_ROWS;
            hri.actVecMSize = actVec;

            uint32_t pSlot = Pair ? (tail ? 2U : half) : (ri.loop * A16C4_MAX_HALVES + half) % A16C4Memory64::P_SLOTS;
            const uint32_t mm1Slot = !Pair && halfNum == 1 ? (ri.loop & 1U) : half;
            auto mm = mmBase[mm1Slot * (UB_MM1_RES_BUF_BYTES / A16C4_MAX_HALVES / sizeof(float))];
            const uint32_t logicalHalf = tail ? 2U : half;
            const bool alternateP = Pair && ((ri.loop + logicalHalf) & 1U) != 0U;
            const uint32_t copied = alternateP ? PAIR_P_COPIED_EVENT : UB_STAGE1_COPIED_EVENT;
            const uint32_t ready = alternateP ? PAIR_P_READY_EVENT : UB_STAGE1_READY_EVENT;
            auto p = pBase[alternateP ? STAGE1_BYTES / A16C4_BYTES_BF16 : 0U];
            const uint32_t statIdx = Pair ? logicalHalf * SOFTMAX_HALF_ELEMS :
                                            (ri.mloop % A16C4_SLOTS) * SOFTMAX_SLOT_ELEMS + half * SOFTMAX_HALF_ELEMS;
            const uint32_t expIdx =
                Pair ? (3U * (ri.loop % A16C4PairMemory::KV_SLOTS) + logicalHalf) * SOFTMAX_HALF_ELEMS :
                       (ri.loop % A16C4_SLOTS) * SOFTMAX_SLOT_ELEMS + half * SOFTMAX_HALF_ELEMS;
            auto sum = softmaxSumBuf_[statIdx];
            auto mx = softmaxMaxBuf_[statIdx];
            auto ex = softmaxExpBuf_[expIdx];

            CrossCoreWaitFlag<A16C4_CROSS_CORE_FLAG_GROUP, PIPE_V>(A16C4Memory64::MM1_FLAG + mm1Slot);
            if (actVec) {
                WaitFlag<HardEvent::MTE3_V>(copied);
                // Right-down causal: Query i can see at most K-Q+i+1 KV tokens.
                // In S1G order, an M tile may start in the middle of a token's heads.
                const uint32_t rowBase = hri.gS1Idx + hri.vecMbaseIdx;
                int32_t kvOffset = 0;
                bool masked = false;
                if (constInfo_.sparseMode == fa_base_vector::RIGHT_DOWN_CAUSAL) {
                    kvOffset = static_cast<int64_t>(ri.actS2Size) - static_cast<int64_t>(ri.actS1Size) + 1 -
                               static_cast<int64_t>(ri.s2Idx);
                    masked = static_cast<int64_t>(kvOffset) + rowBase / constInfo_.realGSize <
                             static_cast<int64_t>(ri.actSingleLoopS2Size);
                }
                if (masked) {
                    // 整行无效（空行）只会在 kvOffset <= 0 时出现。长 KV decode 的因果
                    // drain tile（kvOffset > 0）中每行至少有一个可见列，第一遍哨兵值写回后
                    // 无效列会在 ExpSub 中下溢为 0，第二遍的逐行 UpdateMask/Duplicate/Select
                    // 因此多余。使用 SKIPMASK 变体可缩短串行暴露的 drain softmax，且输出
                    // 逐 bit 一致；可能产生空行时则回退到完整掩码变体。
                    const bool noEmptyRow = kvOffset > 0;
                    if (ri.isFirstS2Loop) {
                        if (noEmptyRow)
                            A16C4Softmax128<true, true, false, true>(
                                (__ubuf__ bfloat16_t*)p.GetPhyAddr(), (__ubuf__ float*)mm.GetPhyAddr(),
                                (__ubuf__ float*)mx.GetPhyAddr(), (__ubuf__ float*)mx.GetPhyAddr(),
                                (__ubuf__ float*)sum.GetPhyAddr(), actVec, ri.actSingleLoopS2Size,
                                constInfo_.scaleValue, kvOffset, rowBase, constInfo_.realGSize);
                        else
                            A16C4Softmax128<true, true>(
                                (__ubuf__ bfloat16_t*)p.GetPhyAddr(), (__ubuf__ float*)mm.GetPhyAddr(),
                                (__ubuf__ float*)mx.GetPhyAddr(), (__ubuf__ float*)mx.GetPhyAddr(),
                                (__ubuf__ float*)sum.GetPhyAddr(), actVec, ri.actSingleLoopS2Size,
                                constInfo_.scaleValue, kvOffset, rowBase, constInfo_.realGSize);
                    } else {
                        if (noEmptyRow)
                            A16C4Softmax128<false, true, false, true>(
                                (__ubuf__ bfloat16_t*)p.GetPhyAddr(), (__ubuf__ float*)mm.GetPhyAddr(),
                                (__ubuf__ float*)mx.GetPhyAddr(), (__ubuf__ float*)tmp[64].GetPhyAddr(),
                                (__ubuf__ float*)tmp.GetPhyAddr(), actVec, ri.actSingleLoopS2Size,
                                constInfo_.scaleValue, kvOffset, rowBase, constInfo_.realGSize);
                        else
                            A16C4Softmax128<false, true>(
                                (__ubuf__ bfloat16_t*)p.GetPhyAddr(), (__ubuf__ float*)mm.GetPhyAddr(),
                                (__ubuf__ float*)mx.GetPhyAddr(), (__ubuf__ float*)tmp[64].GetPhyAddr(),
                                (__ubuf__ float*)tmp.GetPhyAddr(), actVec, ri.actSingleLoopS2Size,
                                constInfo_.scaleValue, kvOffset, rowBase, constInfo_.realGSize);
                    }
                } else if constexpr (Pair) {
                    if (ri.isFirstS2Loop) {
                        A16C4SoftmaxOnlineRow<true>((__ubuf__ bfloat16_t*)p.GetPhyAddr(),
                                                    (__ubuf__ float*)mm.GetPhyAddr(), (__ubuf__ float*)mx.GetPhyAddr(),
                                                    (__ubuf__ float*)sum.GetPhyAddr(), (__ubuf__ float*)ex.GetPhyAddr(),
                                                    actVec, constInfo_.scaleValue);
                    } else {
                        A16C4SoftmaxOnlineRow<false>((__ubuf__ bfloat16_t*)p.GetPhyAddr(),
                                                     (__ubuf__ float*)mm.GetPhyAddr(), (__ubuf__ float*)mx.GetPhyAddr(),
                                                     (__ubuf__ float*)sum.GetPhyAddr(),
                                                     (__ubuf__ float*)ex.GetPhyAddr(), actVec, constInfo_.scaleValue);
                    }
                } else {
                    // 128 列全部有效的非因果 tile 不需要逐行谓词，第一遍带掩码的乘 scale
                    // 与写回是无效操作。改用 FULLK 变体在第二遍重新乘 scale（每行省去两次
                    // UB 写回与两次 select，输出逐 bit 一致）。
                    const bool fullK = ri.actSingleLoopS2Size == A16C4_S2_ROWS;
                    if (ri.isFirstS2Loop) {
                        if (fullK)
                            A16C4Softmax128<true, false, true>(
                                (__ubuf__ bfloat16_t*)p.GetPhyAddr(), (__ubuf__ float*)mm.GetPhyAddr(),
                                (__ubuf__ float*)mx.GetPhyAddr(), (__ubuf__ float*)mx.GetPhyAddr(),
                                (__ubuf__ float*)sum.GetPhyAddr(), actVec, ri.actSingleLoopS2Size,
                                constInfo_.scaleValue);
                        else
                            A16C4Softmax128<true>((__ubuf__ bfloat16_t*)p.GetPhyAddr(),
                                                  (__ubuf__ float*)mm.GetPhyAddr(), (__ubuf__ float*)mx.GetPhyAddr(),
                                                  (__ubuf__ float*)mx.GetPhyAddr(), (__ubuf__ float*)sum.GetPhyAddr(),
                                                  actVec, ri.actSingleLoopS2Size, constInfo_.scaleValue);
                    } else {
                        if (fullK)
                            A16C4Softmax128<false, false, true>(
                                (__ubuf__ bfloat16_t*)p.GetPhyAddr(), (__ubuf__ float*)mm.GetPhyAddr(),
                                (__ubuf__ float*)mx.GetPhyAddr(), (__ubuf__ float*)tmp[64].GetPhyAddr(),
                                (__ubuf__ float*)tmp.GetPhyAddr(), actVec, ri.actSingleLoopS2Size,
                                constInfo_.scaleValue);
                        else
                            A16C4Softmax128<false>((__ubuf__ bfloat16_t*)p.GetPhyAddr(),
                                                   (__ubuf__ float*)mm.GetPhyAddr(), (__ubuf__ float*)mx.GetPhyAddr(),
                                                   (__ubuf__ float*)tmp[64].GetPhyAddr(),
                                                   (__ubuf__ float*)tmp.GetPhyAddr(), actVec, ri.actSingleLoopS2Size,
                                                   constInfo_.scaleValue);
                    }
                }
                if (!ri.isFirstS2Loop && (!Pair || masked)) {
                    UpdateExpSumAndExpMax<float>(sum, mx, ex, sum, mx, commonTBuf_, actVec);
                }
                if (masked && ri.isLastS2Loop) {
                    // 空 partial 的 PV 为零且 max 为 -FLT_MAX。仅在最终归一化时把分母设为 1，
                    // 以避免 V2 与 FlashDecode（FD）归约阶段出现 0/0，同时保证它对任意有效
                    // partial 的权重仍为零。
                    A16C4FinalizeEmptyRows((__ubuf__ float*)sum.GetPhyAddr(), actVec);
                }
                SetFlag<HardEvent::V_MTE3>(ready);
                WaitFlag<HardEvent::V_MTE3>(ready);
            }
            CrossCoreSetFlag<A16C4_CROSS_CORE_FLAG_GROUP, PIPE_V>(A16C4Memory64::MM1_FLAG + mm1Slot);
            CrossCoreWaitFlag<A16C4_CROSS_CORE_FLAG_GROUP, PIPE_MTE3>(A16C4Memory64::P_FREE + pSlot);
            if (actVec) {
                auto dst = l1PBuffers_[pSlot * A16C4Memory64::P_BYTES].template ReinterpretCast<bfloat16_t>();
                DataCopy(dst[vecIdx * A16C4_NZ_TOKEN_STRIDE_ELEMS], p,
                         {A16C4_P_ROW_BLOCKS, static_cast<uint16_t>(actVec),
                          static_cast<uint16_t>(A16C4_VEC_ROWS_PER_AIV + 1 - actVec),
                          static_cast<uint16_t>(A16C4_P_SRC_PITCH_ROWS - actVec)});
                SetFlag<HardEvent::MTE3_V>(copied);
            }
            CrossCoreSetFlag<A16C4_CROSS_CORE_FLAG_GROUP, PIPE_MTE3>(A16C4Memory64::P_READY + pSlot);
            if (ri.isLastS2Loop && actVec)
                SoftmaxDataCopyOut(hri, sum, mx);
        }
    }
    template <bool Pair = false>
    __aicore__ inline void ProcessVec2(RunInfoX ri, bool tail = false)
    {
        auto mmBase = ubMmResBuffers_.ReinterpretCast<float>();
        uint32_t halfNum = (ri.actMSize + A16C4_HALF_ROWS - 1) / A16C4_HALF_ROWS;
        halfNum = Pair ? (tail ? 1U : A16C4_MAX_HALVES) : (halfNum > A16C4_MAX_HALVES ? A16C4_MAX_HALVES : halfNum);
        constexpr uint32_t groups = Pair ? A16C4Memory64::PAIR_PV_GROUPS : 1U;
        for (uint32_t step = 0; step < halfNum * groups; ++step) {
            const uint32_t half = Pair ? (halfNum == 2 ? step & 1U : 0U) : step;
            const uint16_t group = Pair ? (halfNum == 2 ? step >> 1U : step) : 0U;
            uint32_t halfRows = ri.actMSize > half * A16C4_HALF_ROWS ? ri.actMSize - half * A16C4_HALF_ROWS : 0;
            constexpr uint32_t rowsPerAiv =
                FiaM12 ? qfmla_a16c4::kFiaDecodeHeads / qfmla_a16c4::kCvRatio : A16C4_VEC_ROWS_PER_AIV;
            uint32_t vecIdx = constInfo_.subBlockIdx * rowsPerAiv;
            uint32_t actVec = halfRows > vecIdx ? halfRows - vecIdx : 0;
            actVec = Pair ? rowsPerAiv : (actVec > rowsPerAiv ? rowsPerAiv : actVec);
            RunInfoX hri = ri;
            hri.vecMbaseIdx = (FiaM12 ? vecIdx : ri.vecMbaseIdx) + half * A16C4_HALF_ROWS;
            hri.actVecMSize = actVec;

            const uint32_t logicalHalf = Pair && tail ? 2U : half;
            const uint32_t statIdx = Pair ? logicalHalf * SOFTMAX_HALF_ELEMS :
                                            (ri.mloop % A16C4_SLOTS) * SOFTMAX_SLOT_ELEMS + half * SOFTMAX_HALF_ELEMS;
            const uint32_t expIdx =
                Pair ? (3U * (ri.loop % A16C4PairMemory::KV_SLOTS) + logicalHalf) * SOFTMAX_HALF_ELEMS :
                       (ri.loop % A16C4_SLOTS) * SOFTMAX_SLOT_ELEMS + half * SOFTMAX_HALF_ELEMS;
            auto vec2ResUb = stage2OutBuf_[logicalHalf * (UB_STAGE2_OUT_BUF_BYTES / A16C4_MAX_HALVES / sizeof(float))];
            auto mmRes = mmBase[UB_MM1_RES_BUF_BYTES / sizeof(float) +
                                half * (UB_MM2_RES_BUF_BYTES / A16C4_MAX_HALVES / sizeof(float))];
            auto exp = softmaxExpBuf_[expIdx];
            auto sum = softmaxSumBuf_[statIdx];
            float deScaleV = 1.0f;
            CrossCoreWaitFlag<A16C4_CROSS_CORE_FLAG_GROUP, PIPE_V>(A16C4Memory64::MM2_FLAG + half);
            if (actVec == 0) {
                CrossCoreSetFlag<A16C4_CROSS_CORE_FLAG_GROUP, PIPE_V>(A16C4Memory64::MM2_FLAG + half);
                continue;
            }
            Mutex::Lock<PIPE_V>(UB_OUT_VEC2_RES_EVENT0);
            if (ri.isFirstS2Loop) {
                if (ri.isLastS2Loop) {
                    QfmlaOutputUpdate<true, true, Pair>(
                        (__ubuf__ float*)vec2ResUb.GetPhyAddr(), (__ubuf__ float*)mmRes.GetPhyAddr(),
                        (__ubuf__ float*)exp.GetPhyAddr(), (__ubuf__ float*)sum.GetPhyAddr(), actVec, deScaleV, group);
                } else {
                    QfmlaOutputUpdate<true, false, Pair>(
                        (__ubuf__ float*)vec2ResUb.GetPhyAddr(), (__ubuf__ float*)mmRes.GetPhyAddr(),
                        (__ubuf__ float*)exp.GetPhyAddr(), (__ubuf__ float*)sum.GetPhyAddr(), actVec, deScaleV, group);
                }
            } else {
                if (ri.isLastS2Loop) {
                    QfmlaOutputUpdate<false, true, Pair>(
                        (__ubuf__ float*)vec2ResUb.GetPhyAddr(), (__ubuf__ float*)mmRes.GetPhyAddr(),
                        (__ubuf__ float*)exp.GetPhyAddr(), (__ubuf__ float*)sum.GetPhyAddr(), actVec, deScaleV, group);
                } else {
                    QfmlaOutputUpdate<false, false, Pair>(
                        (__ubuf__ float*)vec2ResUb.GetPhyAddr(), (__ubuf__ float*)mmRes.GetPhyAddr(),
                        (__ubuf__ float*)exp.GetPhyAddr(), (__ubuf__ float*)sum.GetPhyAddr(), actVec, deScaleV, group);
                }
            }
            Mutex::Unlock<PIPE_V>(UB_OUT_VEC2_RES_EVENT0);
            CrossCoreSetFlag<A16C4_CROSS_CORE_FLAG_GROUP, PIPE_V>(A16C4Memory64::MM2_FLAG + half);
            if (ri.isLastS2Loop && group + 1U == groups) {
                if constexpr (FLASH_DECODE) {
                    if (ri.isS2SplitCore) {
                        SetFlag<HardEvent::V_MTE3>(UB_VEC2_OUT_READY_EVENT);
                    }
                }
                CopyOutAttentionOut(hri, vec2ResUb, 0, actVec);
            }
        }
    }
};
} // namespace BaseApi
#endif
