/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GBSA_BLOCK_EPILOGUE_ONLINE_SOFTMAX_ARCH35_MXFP8_UNION_HPP
#define GBSA_BLOCK_EPILOGUE_ONLINE_SOFTMAX_ARCH35_MXFP8_UNION_HPP

#include "gbsa_block_epilogue.hpp"
#include "gbsa_block_epilogue_arch35_utils.hpp"
#include "../gbsa_epilogue_dispatch_policy.hpp"
#include "../../../tla/gbsa_tla_tensor.hpp"

namespace NpuArch::Epilogue::Block::GbsaMxfp8UnionBaseVF {
using namespace AscendC;
using namespace AscendC::Reg;

__simd_vf__ inline void InitInitialMax(__ubuf__ float* maximum, uint32_t rows, float initial)
{
    RegTensor<float> negative;
    MaskReg mask = UpdateMask<float>(rows);
    Duplicate(negative, initial);
    StoreAlign(maximum, negative, mask);
}

} // namespace NpuArch::Epilogue::Block::GbsaMxfp8UnionBaseVF

namespace NpuArch::Epilogue::Block::GbsaMxfp8UnionFullVF {
using namespace AscendC;
using namespace AscendC::Reg;

// Collapse the four 64-column vectors, then reduce only this AIV's slot bits.
__simd_vf__ inline void CollectUnionVisibleSlots(__ubuf__ uint32_t* output, __ubuf__ int32_t* exactMask,
                                                 uint32_t firstSlot, uint32_t slotCount, uint16_t tiles)
{
    auto all = CreateMask<int32_t, MaskPattern::ALL>();
    RegTensor<int32_t> combined, flags, bit, present, bits;
    for (uint16_t tile = 0; tile < tiles; ++tile) {
        auto* tileMask = exactMask + tile * 256U;
        LoadAlign(combined, tileMask);
        LoadAlign(flags, tileMask + 64U);
        Or(combined, combined, flags, all);
        LoadAlign(flags, tileMask + 128U);
        Or(combined, combined, flags, all);
        LoadAlign(flags, tileMask + 192U);
        Or(combined, combined, flags, all);
        Duplicate(bits, 0);
        uint32_t lanes = 1U;
        auto first = UpdateMask<int32_t>(lanes);
        for (uint32_t slot = firstSlot; slot < firstSlot + slotCount; ++slot) {
            Duplicate(bit, static_cast<int32_t>(1U << slot));
            And(flags, combined, bit, all);
            ReduceMax(present, flags, all);
            Or(bits, bits, present, first);
        }
        StoreAlign(reinterpret_cast<__ubuf__ int32_t*>(output + tile * 8U), bits, first);
    }
}

// One lane per query/head row, one exact-mask word per KV token.
__simd_callee__ inline void DnMaskScore(__ubuf__ float* score, __ubuf__ int32_t* word, RegTensor<int32_t>& bits,
                                        RegTensor<float>& negative, RegTensor<float>& high, float scale, MaskReg live)
{
    RegTensor<int32_t> flags;
    RegTensor<float> x;
    MaskReg visible;
    LoadAlign(x, score);
    LoadAlign<int32_t, LoadDist::DIST_BRC_B32>(flags, word);
    And(flags, flags, bits, live);
    Compares<int32_t, CMPMODE::NE>(visible, flags, 0, live);
    Muls(x, x, scale, live);
    Select(x, x, negative, visible);
    Max(high, high, x, live);
    StoreAlign(score, x, live);
}

// Two 128-token regions allow the first FIX write to overlap the previous tile on smaller D.
template <bool Full>
__simd_vf__ inline void SoftmaxUnionDn(__ubuf__ float* p, __ubuf__ float* head, __ubuf__ float* tail,
                                       __ubuf__ float* maximum, __ubuf__ float* sum, __ubuf__ float* previous,
                                       uint32_t rows, uint32_t valid, float scale, float pScale, __ubuf__ int32_t* mask,
                                       uint32_t firstSlot, uint32_t slotCount, uint32_t groupSize)
{
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    const uint32_t tokens = Full ? 256U : valid;
    const uint32_t pitch = rows;
    auto live = UpdateMask<float>(rows);
    auto bytes = CreateMask<uint8_t, MaskPattern::ALL>();
    RegTensor<int32_t> lane, slot, oneBit, bits;
    Arange(lane, 0);
    Duplicate(slot, static_cast<int32_t>(firstSlot));
    Duplicate(oneBit, 1);
    for (uint16_t i = 1U; i < slotCount; ++i) {
        MaskReg next;
        Compares<int32_t, CMPMODE::GE>(next, lane, static_cast<int32_t>(i * groupSize), live);
        Add<int32_t, MaskMergeMode::MERGING>(slot, slot, oneBit, next);
    }
    ShiftLeft(bits, oneBit, slot, live);
    RegTensor<float> negative, m0, m1, m2, m3;
    Duplicate(negative, -__builtin_inff());
    LoadAlign(m0, previous);
    Duplicate(m1, -__builtin_inff());
    Duplicate(m2, -__builtin_inff());
    Duplicate(m3, -__builtin_inff());
    constexpr uint16_t stripes = 2U;
    for (uint16_t halfIdx = 0; halfIdx < stripes; ++halfIdx) {
        const uint32_t base = halfIdx * 128U;
        auto* s = halfIdx == 0 ? head : tail;
        const uint32_t count = tokens <= base ? 0U : (tokens - base < 128U ? tokens - base : 128U);
        for (uint16_t j = 0; j < count / 4U; ++j) {
            auto* src = s + j * 4U * pitch;
            auto* word = mask + base + j * 4U;
            DnMaskScore(src, word, bits, negative, m0, scale, live);
            DnMaskScore(src + pitch, word + 1U, bits, negative, m1, scale, live);
            DnMaskScore(src + 2U * pitch, word + 2U, bits, negative, m2, scale, live);
            DnMaskScore(src + 3U * pitch, word + 3U, bits, negative, m3, scale, live);
        }
        for (uint16_t j = count / 4U * 4U; j < count; ++j) {
            DnMaskScore(s + j * pitch, mask + base + j, bits, negative, m0, scale, live);
        }
        // PV consumes a multiple of 64 rows. Never read stale scores or mask words past count.
        for (uint16_t j = count; j < 128U; ++j) {
            StoreAlign(s + j * pitch, negative, live);
        }
    }
    Max(m0, m0, m1, live);
    Max(m2, m2, m3, live);
    Max(m0, m0, m2, live);
    StoreAlign(maximum, m0, live);
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();

    // Transpose four packed byte lanes into eight consecutive 32-query blocks.
    RegTensor<uint8_t> index, query, quarter, lanes;
    Arange((RegTensor<int8_t>&)lanes, int8_t{0});
    ShiftLefts(query, lanes, int16_t{2}, bytes);
    ShiftRights(quarter, lanes, int16_t{6}, bytes);
    Or(index, query, quarter, bytes);
    RegTensor<float> l0, l1, l2, l3;
    Duplicate(l0, 0.0f);
    Duplicate(l1, 0.0f);
    Duplicate(l2, 0.0f);
    Duplicate(l3, 0.0f);
    static constexpr CastTrait one = {RegLayout::ONE, SatMode::SAT, MaskMergeMode::ZEROING,
                                      AscendC::RoundMode::CAST_RINT};
    static constexpr CastTrait two = {RegLayout::TWO, SatMode::SAT, MaskMergeMode::ZEROING,
                                      AscendC::RoundMode::CAST_RINT};
    static constexpr CastTrait three = {RegLayout::THREE, SatMode::SAT, MaskMergeMode::ZEROING,
                                        AscendC::RoundMode::CAST_RINT};
    // Each stripe is 64 KV tokens plus one 32-byte block of UB padding.
    auto* dst = reinterpret_cast<__ubuf__ fp8_e4m3fn_t*>(p);
    for (uint16_t j = 0; j < 64U; ++j) {
        RegTensor<float> x0, x1, x2, x3;
        LoadAlign(x0, head + j * pitch);
        LoadAlign(x1, head + (64U + j) * pitch);
        LoadAlign(x2, tail + j * pitch);
        LoadAlign(x3, tail + (64U + j) * pitch);
        FusedExpSub(x0, x0, m0, live);
        FusedExpSub(x1, x1, m0, live);
        FusedExpSub(x2, x2, m0, live);
        FusedExpSub(x3, x3, m0, live);
        Add(l0, l0, x0, live);
        Add(l1, l1, x1, live);
        Add(l2, l2, x2, live);
        Add(l3, l3, x3, live);
        Muls(x0, x0, pScale, live);
        Muls(x1, x1, pScale, live);
        Muls(x2, x2, pScale, live);
        Muls(x3, x3, pScale, live);
        RegTensor<fp8_e4m3fn_t> q0, q1, q2, q3;
        Cast<fp8_e4m3fn_t, float, GbsaMxfp8FullVF::FP8_RINT>(q0, x0, live);
        Cast<fp8_e4m3fn_t, float, one>(q1, x1, live);
        Cast<fp8_e4m3fn_t, float, two>(q2, x2, live);
        Cast<fp8_e4m3fn_t, float, three>(q3, x3, live);
        Or((RegTensor<uint8_t>&)q0, (RegTensor<uint8_t>&)q0, (RegTensor<uint8_t>&)q1, bytes);
        Or((RegTensor<uint8_t>&)q2, (RegTensor<uint8_t>&)q2, (RegTensor<uint8_t>&)q3, bytes);
        Or((RegTensor<uint8_t>&)q0, (RegTensor<uint8_t>&)q0, (RegTensor<uint8_t>&)q2, bytes);
        RegTensor<fp8_e4m3fn_t> packed;
        Gather(packed, q0, index);
        StoreAlign<fp8_e4m3fn_t, DataCopyMode::DATA_BLOCK_COPY>(dst + j * 32U, packed, 65U, bytes);
    }
    Add(l0, l0, l1, live);
    Add(l2, l2, l3, live);
    Add(l0, l0, l2, live);
    StoreAlign(sum, l0, live);
}

__simd_vf__ inline void EmptyUnionDn(__ubuf__ float* p, __ubuf__ float* maximum, __ubuf__ float* sum,
                                     __ubuf__ float* previous, bool clearP)
{
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    auto all = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> oldMax, zero;
    LoadAlign(oldMax, previous);
    Duplicate(zero, 0.0f);
    StoreAlign(maximum, oldMax, all);
    StoreAlign(sum, zero, all);
    if (clearP) {
        for (uint16_t i = 0; i < 65U; ++i) {
            StoreAlign(p + i * 64U, zero, all);
        }
    }
}

} // namespace NpuArch::Epilogue::Block::GbsaMxfp8UnionFullVF

namespace NpuArch::Epilogue::Block {

template <uint32_t RowCapacity = 16U, uint32_t TileTokens = 512U, bool Union = false, bool Dn = false>
class SoftmaxMxfp8Union {
public:
    using ArchTag = Arch::AtlasA5;
    uint32_t D, R;
    struct Buffers {
        uint32_t KV;
        uint32_t LOCAL_ROW_SUM_OFFSET;
        uint32_t P_OFFSET;
        uint32_t P_SLOT_BYTES;
        uint32_t S_OFFSET;
        uint32_t S_SLOT_BYTES;
        uint32_t TILE_DM_OFFSET;
        uint32_t TILE_G_OFFSET;
        uint32_t TILE_MAX_OFFSET;
    };
    Buffers layout;
    using Resource = Arch::Resource<Arch::AtlasA5>;

    __aicore__ inline explicit SoftmaxMxfp8Union(Resource& resource, uint32_t dim, uint32_t vecRows,
                                                 const Buffers& buffers, float pScale)
        : D(dim),
          R(vecRows),
          layout(buffers),
          pScale_(pScale)
    {
        for (uint32_t slot = 0; slot < 2; ++slot) {
            sUBTensor[slot] =
                resource.ubBuf.template GetBufferByByte<float>(layout.S_OFFSET + slot * layout.S_SLOT_BYTES);
            pUBTensor[slot] =
                resource.ubBuf.template GetBufferByByte<uint8_t>(layout.P_OFFSET + slot * layout.P_SLOT_BYTES);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(slot);
        }
        groupSumUBTensor = resource.ubBuf.template GetBufferByByte<float>(layout.LOCAL_ROW_SUM_OFFSET);
        tileMaxUBTensor = resource.ubBuf.template GetBufferByByte<float>(layout.TILE_G_OFFSET);
        initialMaxUBTensor = resource.ubBuf.template GetBufferByByte<float>(layout.TILE_MAX_OFFSET);
        // The Union seed occupies its own UB region and is shared read-only by all tasks.
        GbsaMxfp8UnionBaseVF::InitInitialMax(reinterpret_cast<__ubuf__ float*>(initialMaxUBTensor.GetPhyAddr()),
                                             RowCapacity, -__FLT_MAX__);
        AscendC::PipeBarrier<PIPE_V>();
    }
    __aicore__ inline ~SoftmaxMxfp8Union()
    {
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(1);
    }
    __aicore__ inline void CollectVisibleSlots(const AscendC::LocalTensor<uint32_t>& output,
                                               const AscendC::LocalTensor<int32_t>& mask, uint32_t firstSlot,
                                               uint32_t slotCount, uint16_t tiles)
    {
        GbsaMxfp8UnionFullVF::CollectUnionVisibleSlots(reinterpret_cast<__ubuf__ uint32_t*>(output.GetPhyAddr()),
                                                       reinterpret_cast<__ubuf__ int32_t*>(mask.GetPhyAddr()),
                                                       firstSlot, slotCount, tiles);
    }
    __aicore__ inline void InvalidatePadding() {}
    __aicore__ inline void InitTask(uint32_t validRows, float attentionScale)
    {
        validRows_ = validRows;
        attentionScale_ = attentionScale;
    }
    template <bool StageHead = false>
    __aicore__ inline void operator()(uint32_t sSlot, uint32_t pSlot, uint32_t statsSlot, uint32_t validKv,
                                      const AscendC::LocalTensor<uint8_t>& l1P, uint32_t rowOffset, uint32_t queryRows,
                                      bool firstTile, __ubuf__ int32_t* exactMask = nullptr, uint32_t firstSlot = 0U,
                                      uint32_t slotCount = 4U, uint32_t groupSize = 1U,
                                      uint32_t visibleSlots = 0xffffffffU, uint32_t previousVisibleSlots = 0xffffffffU,
                                      __ubuf__ float* scoreHead = nullptr)
    {
        (void)queryRows;
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(pSlot);
        if (validRows_ != 0) {
            const uint32_t bankRows = (validRows_ + 15U) / 16U * 16U;
            auto previous = firstTile ? initialMaxUBTensor : tileMaxUBTensor[previousStats_ * 64U];
            auto* scores = reinterpret_cast<__ubuf__ float*>(sUBTensor[sSlot].GetPhyAddr());
            auto* prob = reinterpret_cast<__ubuf__ float*>(pUBTensor[pSlot].GetPhyAddr());
            auto* maximum = reinterpret_cast<__ubuf__ float*>(tileMaxUBTensor[statsSlot * 64U].GetPhyAddr());
            auto* sum = reinterpret_cast<__ubuf__ float*>(groupSumUBTensor[statsSlot * 64U].GetPhyAddr());
            auto* old = reinterpret_cast<__ubuf__ float*>(previous.GetPhyAddr());
            if (visibleSlots == 0U) {
                GbsaMxfp8UnionFullVF::EmptyUnionDn(prob, maximum, sum, old, previousVisibleSlots != 0U);
            } else if (validKv == TileTokens) {
                GbsaMxfp8UnionFullVF::SoftmaxUnionDn<true>(
                    prob, scoreHead == nullptr ? scores : scoreHead, scores + 128U * RowCapacity, maximum, sum, old,
                    validRows_, validKv, attentionScale_, pScale_, exactMask, firstSlot, slotCount, groupSize);
            } else {
                GbsaMxfp8UnionFullVF::SoftmaxUnionDn<false>(prob, scores, scores + 128U * RowCapacity, maximum, sum,
                                                            old, validRows_, validKv, attentionScale_, pScale_,
                                                            exactMask, firstSlot, slotCount, groupSize);
            }
            previousStats_ = statsSlot;
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(pSlot);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(pSlot);
            const uint32_t bank = (bankRows + 31U) / 32U * 32U;
            const uint32_t offset = rowOffset == 0U ? 0U : bank * TileTokens;
            const AscendC::DataCopyParams copy{4U, 64U, 66U, 0U};
            AscendC::DataCopy(l1P[offset], pUBTensor[pSlot], copy);
            if (bank == 64U) {
                AscendC::DataCopy(l1P[offset + 32U * TileTokens], pUBTensor[pSlot][65U * 32U], copy);
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(pSlot);
    }

private:
    uint32_t previousStats_ = 0;
    AscendC::LocalTensor<float> sUBTensor[2], groupSumUBTensor;
    AscendC::LocalTensor<float> tileMaxUBTensor, initialMaxUBTensor;
    AscendC::LocalTensor<uint8_t> pUBTensor[2];
    uint32_t validRows_ = 0;
    float attentionScale_ = 1.0f;
    float pScale_;
};

} // namespace NpuArch::Epilogue::Block
#endif
