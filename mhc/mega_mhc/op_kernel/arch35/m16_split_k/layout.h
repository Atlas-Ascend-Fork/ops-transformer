/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef OPS_TRANSFORMER_MHC_MEGA_MHC_ARCH35_M16_SPLIT_K_LAYOUT_H
#define OPS_TRANSFORMER_MHC_MEGA_MHC_ARCH35_M16_SPLIT_K_LAYOUT_H

#include <cstddef>
#include <cstdint>
#include "kernel_operator.h"
#include "../mega_mhc_tiling_key.h"
#include "../fused256_tiles.h"

namespace MegaMhc::Schedule::M16SplitK {

using Fused256::FenceId;
using Fused256::CopyGmToUb;
using Fused256::CopyUbToGm;
using Fused256::CopyUbToL1;

constexpr uint32_t HEAD_COUNT = 4U;
constexpr uint32_t ALPHA_COUNT = 3U;
constexpr uint32_t AIV_PER_AIC = 2U;
static_assert(CoreCount == MaxFrontShards * HEAD_COUNT && AIV_PER_AIC == 2U);
constexpr uint32_t PARTIAL_GRAM_COL = kProjectionColumns;
constexpr uint32_t L1_SECTION_ALIGN = 512U;
constexpr uint32_t L1_COEF_GROUP_BYTES = 3U * Diagonal * Diagonal * sizeof(uint16_t);

constexpr uint16_t SYNC_MODE_ALL_AIV = 0U;
constexpr uint16_t SYNC_MODE_PAIR_1C2V = 4U;

// The compact route keeps 16 rows on one K shard.
constexpr uint32_t LocalCoef = 320U * 1024U;
constexpr uint32_t LocalResidual = 328U * 1024U;
constexpr uint32_t LocalX2 = 416U * 1024U;
constexpr uint32_t LocalOutUb = 80U * 1024U;
constexpr uint32_t LocalGramUb = 148U * 1024U;
constexpr uint32_t LocalRowUb = 152U * 1024U;
constexpr uint32_t LocalFixSlotBytes = 32U * 1024U;
static_assert(HEAD_COUNT * MaxColumnTile * PhiColumns3 * 2U <= LocalCoef);
static_assert(LocalCoef + 4U * L1_COEF_GROUP_BYTES <= LocalResidual);
static_assert(LocalResidual + PanelRows * HEAD_COUNT * MaxColumnTile * 2U <= LocalX2);
static_assert(LocalX2 + PanelRows * HEAD_COUNT * MaxColumnTile * 2U <= 512U * 1024U);
static_assert(LocalOutUb + HalfPanel * HEAD_COUNT * MaxColumnTile * 4U <= LocalGramUb);
static_assert(LocalRowUb + MaxCompactSpan * MaxFrontShards * 2U <= PreUbBase + PhiBytes);
static_assert(PanelRows * MaxColumnTile * HEAD_COUNT * 2U <= 64U * 1024U);
static_assert(PanelRows * 2U == CoreCount && HalfPanel == 2U * StageRows);

constexpr uint16_t RMS0_READY = 11U;
constexpr uint16_t PRE_PARTIAL_MTE3_TO_MTE2_FLAG = 9U;
constexpr uint16_t X2_GM_MTE3_TO_MTE2_FLAG = 10U;

constexpr uint16_t COEF_MTE3_TO_MTE1_FLAG_BASE = 0U;
constexpr uint16_t COEF_MTE1_TO_MTE3_FLAG_BASE = 2U;
constexpr uint16_t PHI_MTE3_TO_MTE1_FLAG = 4U;
constexpr uint16_t PRE_V_TO_FIX_FLAG = 5U;
constexpr uint16_t FRONT_FIX_TO_V_FLAG_BASE = 6U;
constexpr uint16_t FRONT_V_TO_FIX_FLAG_BASE = 8U;
constexpr uint16_t PRE_FIX_TO_V_FLAG = 14U;
constexpr uint16_t PANEL_LEAD_READY = PHI_MTE3_TO_MTE1_FLAG;
constexpr uint16_t PREFIX_PUBLICATION = 12U;
constexpr uint16_t PREFIX_TO_CUBE = 13U;
constexpr uint16_t X2_GM_READY_TO_AIC_FLAG = 15U;
constexpr uint16_t PANEL_SUFFIX_READY = X2_GM_READY_TO_AIC_FLAG;

constexpr AscendC::Reg::CastTrait CAST_EVEN_TO_F32 = {AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::UNKNOWN,
                                                      AscendC::Reg::MaskMergeMode::ZEROING,
                                                      AscendC::RoundMode::UNKNOWN};
constexpr AscendC::Reg::CastTrait CAST_ODD_TO_F32 = {AscendC::Reg::RegLayout::ONE, AscendC::Reg::SatMode::UNKNOWN,
                                                     AscendC::Reg::MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};
constexpr AscendC::Reg::CastTrait CAST_F32_TO_EVEN = {AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::NO_SAT,
                                                      AscendC::Reg::MaskMergeMode::ZEROING,
                                                      AscendC::RoundMode::CAST_RINT};
constexpr AscendC::Reg::CastTrait CAST_F32_TO_ODD = {AscendC::Reg::RegLayout::ONE, AscendC::Reg::SatMode::NO_SAT,
                                                     AscendC::Reg::MaskMergeMode::ZEROING,
                                                     AscendC::RoundMode::CAST_RINT};

__simd_callee__ inline void SumSquares(__ubuf__ bfloat16_t* x, AscendC::Reg::RegTensor<float>& even,
                                       AscendC::Reg::RegTensor<float>& odd, AscendC::Reg::MaskReg& full)
{
    using namespace AscendC;
    auto packed = Reg::CreateMask<bfloat16_t, Reg::MaskPattern::ALL>();
    Reg::RegTensor<bfloat16_t> samples;
    Reg::RegTensor<float> a, b;
    Reg::LoadAlign(samples, x);
    Reg::Cast<float, bfloat16_t, CAST_EVEN_TO_F32>(a, samples, packed);
    Reg::Cast<float, bfloat16_t, CAST_ODD_TO_F32>(b, samples, packed);
    Reg::MulAddDst(even, a, a, full);
    Reg::MulAddDst(odd, b, b, full);
}

template <AscendC::HardEvent Event>
struct EventPair {
    AscendC::TEventID first, second;

    __aicore__ inline void Init(AscendC::TPipe* pipe)
    {
        first = pipe->AllocEventID<Event>();
        second = pipe->AllocEventID<Event>();
    }

    __aicore__ inline void Release(AscendC::TPipe* pipe)
    {
        pipe->ReleaseEventID<Event>(second);
        pipe->ReleaseEventID<Event>(first);
    }

    __aicore__ inline AscendC::TEventID operator[](uint32_t bank) const
    {
        return bank == 0U ? first : second;
    }
};

struct VectorEvents {
    EventPair<AscendC::HardEvent::MTE2_V> mte2ToV;
    AscendC::TEventID eventIdMte2ToVAux;
    EventPair<AscendC::HardEvent::V_MTE2> vToMte2;
    EventPair<AscendC::HardEvent::V_MTE3> vToMte3;
    AscendC::TEventID eventIdVToMte3Aux;
    EventPair<AscendC::HardEvent::MTE3_V> mte3ToV;
    EventPair<AscendC::HardEvent::MTE3_V> mte3ToVAux;
    AscendC::TEventID packDone;

    __aicore__ inline VectorEvents()
    {
        if ASCEND_IS_AIV {
            auto* pipe = ::GetTPipePtr();
            packDone = pipe->AllocEventID<AscendC::HardEvent::MTE3_MTE2>();
            mte2ToV.Init(pipe);
            eventIdMte2ToVAux = pipe->AllocEventID<AscendC::HardEvent::MTE2_V>();
            vToMte2.Init(pipe);
            vToMte3.Init(pipe);
            eventIdVToMte3Aux = pipe->AllocEventID<AscendC::HardEvent::V_MTE3>();
            mte3ToV.Init(pipe);
            mte3ToVAux.Init(pipe);
        }
    }

    __aicore__ inline ~VectorEvents()
    {
        if ASCEND_IS_AIV {
            auto* pipe = ::GetTPipePtr();
            mte3ToVAux.Release(pipe);
            mte3ToV.Release(pipe);
            pipe->ReleaseEventID<AscendC::HardEvent::V_MTE3>(eventIdVToMte3Aux);
            vToMte3.Release(pipe);
            vToMte2.Release(pipe);
            pipe->ReleaseEventID<AscendC::HardEvent::MTE2_V>(eventIdMte2ToVAux);
            mte2ToV.Release(pipe);
            pipe->ReleaseEventID<AscendC::HardEvent::MTE3_MTE2>(packDone);
        }
    }
};

__aicore__ inline uint32_t AlignUpBytes(uint32_t value, uint32_t alignment)
{
    return (value + alignment - 1U) & ~(alignment - 1U);
}

__aicore__ inline uint32_t GetMixCoreIndex()
{
    if ASCEND_IS_AIV {
        return static_cast<uint32_t>(AscendC::GetBlockIdx()) >> 1U;
    }
    return static_cast<uint32_t>(AscendC::GetBlockIdx());
}

__aicore__ inline uint32_t ClampExtent(uint32_t startIndex, uint32_t maxExtent, uint32_t totalExtent)
{
    if (startIndex >= totalExtent) {
        return 0U;
    }
    const uint32_t remaining = totalExtent - startIndex;
    if (remaining < maxExtent) {
        return remaining;
    }
    return maxExtent;
}

__aicore__ inline uint32_t FixStageBytes(uint32_t dTile)
{
    return Diagonal * dTile * sizeof(float);
}

template <bool COMPACT>
__aicore__ inline uint64_t PartialOffset(__gm__ const MegaMhcTilingData* t)
{
    if constexpr (COMPACT) {
        const uint32_t panels = (t->totalRows + PanelRows - 1U) / PanelRows;
        return MaxFrontShards * panels * PanelRows * GramFloats * sizeof(float);
    }
    return t->m16SplitK.partialMmOffset;
}

// Post partitions D across pairs. Pre reassigns every pair a contiguous slice of flattened K.
struct CoreTile {
    uint32_t totalRows;
    uint32_t hiddenDim;
    uint32_t frontDGrid;
    uint32_t frontDSpan;
    uint32_t frontDTile;
    uint32_t frontStageCount;
    uint32_t dColStart;
    uint32_t validDCols;
    uint32_t preKFirst;
    uint32_t preKSpan;
    uint32_t preKSteps;
    uint32_t panels;
    uint32_t preShard;
    uint32_t mGroup;
    uint32_t dSplit;
    bool splitPostTail;
    uint32_t localTailTiles;
    uint32_t tailTilesPerShard;

    template <bool COMPACT>
    __aicore__ inline bool CanPublishPrefix() const
    {
        return !COMPACT && !splitPostTail && frontDSpan * frontDGrid == hiddenDim && frontDSpan == 4U * preKSpan &&
               frontDTile * frontStageCount == frontDSpan && frontStageCount > 3U && frontDTile / 2U >= 2U * PreBaseK;
    }

    __aicore__ inline uint32_t Stripe(uint32_t stage) const
    {
        const uint32_t mid = frontStageCount >> 1U;
        return (stage < 2U ? mid + stage : (stage < mid + 2U ? stage - 2U : stage)) * (frontDTile / 2U);
    }

    __aicore__ inline uint32_t LeadCols() const
    {
        return frontDTile <= 64U ? frontDTile : (frontDTile / 128U) * 64U;
    }

    __aicore__ inline void LocalPanel()
    {
        frontDGrid = PanelRows;
        frontDTile = hiddenDim / frontDGrid;
        frontDSpan = frontDTile;
        validDCols = frontDTile;
        frontStageCount = 1U;
        dSplit = GetMixCoreIndex() % frontDGrid;
        preShard = dSplit;
        mGroup = (GetMixCoreIndex() / frontDGrid) * (PanelRows / MixRows);
        dColStart = dSplit * frontDTile;
        preKSpan = HEAD_COUNT * frontDTile;
        preKSteps = (preKSpan + CompactBaseK - 1U) / CompactBaseK;
        splitPostTail = false;
        tailTilesPerShard = 0U;
        preKFirst = dColStart;
        panels = 1U;
    }

    template <bool COMPACT, bool LOCAL>
    __aicore__ inline void Init(__gm__ const MegaMhcTilingData* t)
    {
        totalRows = t->totalRows;
        hiddenDim = t->d;
        const uint32_t aicIdx = GetMixCoreIndex();
        localTailTiles = 0U;
        if constexpr (LOCAL) {
            LocalPanel();
            return;
        } else if constexpr (COMPACT) {
            splitPostTail = false;
            frontDGrid = MaxFrontShards;
            frontDSpan = hiddenDim / MaxFrontShards;
            frontStageCount = frontDSpan <= MaxColumnTile ? 1U : 2U;
            frontDTile = frontStageCount == 1U ? frontDSpan : AlignUpBytes(frontDSpan / 2U, ColumnAlignment);
            mGroup = aicIdx % (CoreCount / MaxFrontShards);
            dSplit = aicIdx / (CoreCount / MaxFrontShards);
            preShard = mGroup * MaxFrontShards + dSplit;
            tailTilesPerShard = 0U;
            dColStart = dSplit * frontDSpan;
            validDCols = frontDSpan;
            preKSpan = hiddenDim * HEAD_COUNT / CoreCount;
            preKSteps = (preKSpan + CompactBaseK - 1U) / CompactBaseK;
            panels = (totalRows + PanelRows - 1U) / PanelRows;
        } else {
            splitPostTail = t->m16SplitK.postMainCols != 0U;
            frontDGrid = t->m16SplitK.postGrid + static_cast<uint32_t>(splitPostTail);
            frontDSpan = t->m16SplitK.postSpan;
            frontDTile = t->m16SplitK.postTile;
            frontStageCount = t->m16SplitK.postSteps;
            preShard = aicIdx;
            mGroup = aicIdx / frontDGrid;
            dSplit = aicIdx - mGroup * frontDGrid;
            tailTilesPerShard = t->m16SplitK.postTailTiles;
            dColStart = dSplit * frontDSpan;
            validDCols = ClampExtent(dColStart, frontDSpan, hiddenDim);
            if (splitPostTail) {
                if ((mGroup + 1U) * MixRows < totalRows) {
                    if (dSplit + 1U == frontDGrid) {
                        localTailTiles = tailTilesPerShard;
                        frontStageCount = localTailTiles * dSplit;
                        dColStart = t->m16SplitK.postMainCols;
                        validDCols = frontDSpan - dColStart;
                    } else {
                        frontStageCount -= tailTilesPerShard;
                        validDCols = t->m16SplitK.postMainCols;
                    }
                } else if (dSplit + 1U == frontDGrid) {
                    ++mGroup;
                }
            }
            preKSpan = t->m16SplitK.preKSpan;
            preKSteps = t->m16SplitK.preKSteps;
            panels = t->m16SplitK.panels;
        }
        preKFirst = preShard * preKSpan;
    }
};

} // namespace MegaMhc::Schedule::M16SplitK

#endif // OPS_TRANSFORMER_MHC_MEGA_MHC_ARCH35_M16_SPLIT_K_LAYOUT_H
