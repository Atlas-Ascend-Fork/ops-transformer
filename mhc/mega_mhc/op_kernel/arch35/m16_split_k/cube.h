/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef OPS_TRANSFORMER_MHC_MEGA_MHC_ARCH35_M16_SPLIT_K_CUBE_H
#define OPS_TRANSFORMER_MHC_MEGA_MHC_ARCH35_M16_SPLIT_K_CUBE_H

#include "layout.h"

namespace MegaMhc::Schedule::M16SplitK {

using Compute::Fused256::RunMmadStep;
using Fused256::LoadL1ToL0;

constexpr AscendC::FixpipeConfig M16_SPLIT_K_ROW_MAJOR_UB_FIXPIPE_CFG = {AscendC::CO2Layout::ROW_MAJOR, true};

// Post computes the 4x4 residual maps. Pre reuses the weight tile for all live token panels.
template <bool TWO_PARTS, bool COMPACT, bool OFFLINE, bool WITH_MID>
class Cube {
public:
    static constexpr bool PACKED = OFFLINE || TWO_PARTS;
    static constexpr bool LOCAL = COMPACT && !WITH_MID;
    static constexpr uint32_t StepK = COMPACT ? CompactBaseK : PreBaseK;
    static constexpr uint32_t PHI_COLS = TWO_PARTS ? PhiColumns2 : PhiColumns3;
    static constexpr uint32_t PHI_FRACTALS = PHI_COLS >> 4U;
    static constexpr uint32_t PRE_FIX_ROW_FLOATS = TWO_PARTS ? 64U : 128U;

    __aicore__ inline Cube()
    {
        if ASCEND_IS_AIC {
            auto* pipe = ::GetTPipePtr();
            resMte2ToMte1_.Init(pipe);
            resMte1ToMte2_.Init(pipe);
            eventIdMte1ToMFront_ = pipe->AllocEventID<AscendC::HardEvent::MTE1_M>();
            eventIdMToMte1Front_ = pipe->AllocEventID<AscendC::HardEvent::M_MTE1>();
            eventIdMToFixFront_ = pipe->AllocEventID<AscendC::HardEvent::M_FIX>();
            eventIdFixToMFront_ = pipe->AllocEventID<AscendC::HardEvent::FIX_M>();
            preMte1ToM_.Init(pipe);
            preMToMte1_.Init(pipe);
            eventIdMToFixPre_ = pipe->AllocEventID<AscendC::HardEvent::M_FIX>();
            eventIdFixToMPre_ = pipe->AllocEventID<AscendC::HardEvent::FIX_M>();
        }
    }

    __aicore__ inline ~Cube()
    {
        if ASCEND_IS_AIC {
            auto* pipe = ::GetTPipePtr();
            pipe->ReleaseEventID<AscendC::HardEvent::FIX_M>(eventIdFixToMPre_);
            pipe->ReleaseEventID<AscendC::HardEvent::M_FIX>(eventIdMToFixPre_);
            preMToMte1_.Release(pipe);
            preMte1ToM_.Release(pipe);
            pipe->ReleaseEventID<AscendC::HardEvent::FIX_M>(eventIdFixToMFront_);
            pipe->ReleaseEventID<AscendC::HardEvent::M_FIX>(eventIdMToFixFront_);
            pipe->ReleaseEventID<AscendC::HardEvent::M_MTE1>(eventIdMToMte1Front_);
            pipe->ReleaseEventID<AscendC::HardEvent::MTE1_M>(eventIdMte1ToMFront_);
            resMte1ToMte2_.Release(pipe);
            resMte2ToMte1_.Release(pipe);
        }
    }

    __aicore__ inline void Run(GM_ADDR residual, GM_ADDR newResidual, GM_ADDR fn, __gm__ const MegaMhcTilingData* t)
    {
        state_.Init<COMPACT, LOCAL>(t);
        residualGm_ = reinterpret_cast<__gm__ bfloat16_t*>(residual);
        newResidualGm_ = reinterpret_cast<__gm__ bfloat16_t*>(newResidual);
        if constexpr (LOCAL) {
            RunPanelPost(fn);
            PanelProjection();
        } else {
            ExecuteFront();
            if (!EarlyX2()) {
                ReleasePost();
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            ExecutePre();
        }
    }

private:
    template <pipe_t PIPE>
    __aicore__ inline void NotifyAivPair(uint16_t flagId)
    {
        AscendC::CrossCoreSetFlag<SYNC_MODE_PAIR_1C2V, PIPE>(flagId);
        AscendC::CrossCoreSetFlag<SYNC_MODE_PAIR_1C2V, PIPE>(static_cast<uint16_t>(flagId + 16U));
    }

    template <pipe_t PIPE>
    __aicore__ inline void WaitAivPair(uint16_t flagId)
    {
        AscendC::CrossCoreWaitFlag<SYNC_MODE_PAIR_1C2V, PIPE>(flagId);
        AscendC::CrossCoreWaitFlag<SYNC_MODE_PAIR_1C2V, PIPE>(static_cast<uint16_t>(flagId + 16U));
    }

    __aicore__ inline void ZeroResidualStageL1(uint64_t stageL1Addr, uint32_t l1ResidualStageBytes)
    {
        AscendC::LocalTensor<bfloat16_t> zeroBuf(AscendC::TPosition::A1, stageL1Addr, l1ResidualStageBytes >> 1U);
        AscendC::InitConstValueParams<bfloat16_t> zeroParams{};
        zeroParams.repeatTimes = static_cast<uint16_t>(l1ResidualStageBytes >> 9U);
        zeroParams.blockNum = 16U;
        zeroParams.dstGap = 0U;
        zeroParams.initValue = static_cast<bfloat16_t>(0.0f);
        AscendC::InitConstValue(zeroBuf, zeroParams);
        AscendC::PipeBarrier<PIPE_MTE2>();
    }

    __aicore__ inline void CopyFrontL0cToDualUb(uint64_t dstUbAddr, uint64_t srcL0cAddr, uint32_t dTile)
    {
        const uint32_t subFloats = Diagonal * dTile;
        AscendC::LocalTensor<float> dst(AscendC::TPosition::VECCALC, dstUbAddr, Diagonal * state_.frontDTile);
        AscendC::LocalTensor<float> src(AscendC::TPosition::CO1, srcL0cAddr, 2U * subFloats);
        AscendC::FixpipeParamsC310<AscendC::CO2Layout::ROW_MAJOR> params(
            static_cast<uint16_t>(2U * dTile), static_cast<uint16_t>(Diagonal), static_cast<uint16_t>(Diagonal),
            state_.frontDTile);
        params.dualDstCtl = 2U;
        params.params.ndNum = 1U;
        params.params.srcNdStride = 0U;
        params.params.dstNdStride = 0U;
        AscendC::Fixpipe<float, float, M16_SPLIT_K_ROW_MAJOR_UB_FIXPIPE_CFG>(dst, src, params);
    }

    __aicore__ inline void CopyPrePanelsL0cToDualUb(uint32_t activePanels)
    {
        AscendC::LocalTensor<float> dstUb(AscendC::TPosition::VECCALC, PreUbBase,
                                          activePanels * HalfPanel * PRE_FIX_ROW_FLOATS);
        AscendC::LocalTensor<float> srcL0c(AscendC::TPosition::CO1, 0U, activePanels * PanelRows * PHI_COLS);
        AscendC::FixpipeParamsC310<AscendC::CO2Layout::ROW_MAJOR> params(
            static_cast<uint16_t>(PHI_COLS), static_cast<uint16_t>(PanelRows),
            static_cast<uint16_t>(PanelRows * activePanels), PRE_FIX_ROW_FLOATS);
        params.dualDstCtl = 1U;
        params.params.ndNum = static_cast<uint16_t>(activePanels);
        params.params.srcNdStride = PanelRows;
        params.params.dstNdStride = static_cast<uint16_t>(HalfPanel * PRE_FIX_ROW_FLOATS);
        AscendC::Fixpipe<float, float, M16_SPLIT_K_ROW_MAJOR_UB_FIXPIPE_CFG>(dstUb, srcL0c, params);
    }

    __aicore__ inline bool TrimPostColumns(uint32_t width) const
    {
        return COMPACT || (PACKED && state_.localTailTiles == 0U && width != 0U);
    }

    __aicore__ inline void CopyResidualTileGmToL1(uint64_t stageL1Addr, uint32_t mixTokenBase, uint32_t colOffset,
                                                  uint32_t l1FrontResStageBytes)
    {
        const uint32_t totalRows = state_.totalRows;
        const uint32_t hiddenDim = state_.hiddenDim;
        const uint32_t flattenedK = hiddenDim << 2U;
        const uint32_t frontDTile = state_.frontDTile;
        uint32_t dColStart = state_.dColStart;
        if (state_.localTailTiles != 0U) {
            const uint32_t tailCols = state_.localTailTiles * frontDTile;
            const uint32_t shard = colOffset / tailCols;
            dColStart += shard * state_.frontDSpan;
            colOffset -= shard * tailCols;
        }
        const uint32_t validDCols = state_.validDCols;
        const uint32_t validMixTokens = ClampExtent(mixTokenBase, MixRows, totalRows);
        const uint32_t validStageD = ClampExtent(colOffset, frontDTile, validDCols);
        if (validMixTokens != MixRows || (!TrimPostColumns(validStageD) && validStageD != frontDTile)) {
            ZeroResidualStageL1(stageL1Addr, l1FrontResStageBytes);
            if (validStageD == 0U) {
                return;
            }
        }

        AscendC::LocalTensor<bfloat16_t> dst(AscendC::TPosition::A1, stageL1Addr, l1FrontResStageBytes >> 1U);
        AscendC::GlobalTensor<bfloat16_t> src;
        src.SetGlobalBuffer(residualGm_ + static_cast<uint64_t>(mixTokenBase) * flattenedK + dColStart + colOffset);
        AscendC::Nd2NzParams nd2nz(1U, static_cast<uint16_t>(validMixTokens * HEAD_COUNT),
                                   static_cast<uint16_t>(validStageD), 0ULL, hiddenDim, MixRows * HEAD_COUNT, 1U, 0U);
        if (EarlyX2()) {
            src.SetGlobalBuffer(residualGm_ + static_cast<uint64_t>(mixTokenBase) * flattenedK + dColStart +
                                state_.Stripe(colOffset / frontDTile));
            nd2nz.ndNum = 2U;
            nd2nz.dValue = frontDTile / 2U;
            nd2nz.srcNdMatrixStride = state_.frontDSpan / 2U;
            nd2nz.dstNzMatrixStride = MixRows * HEAD_COUNT * (frontDTile / 2U);
        }
        AscendC::DataCopy(dst, src, nd2nz);
    }

    __aicore__ inline void LoadWaveCoefL1ToL0A(uint64_t coefBankL1Addr)
    {
        WaitAivPair<PIPE_MTE1>(static_cast<uint16_t>(COEF_MTE3_TO_MTE1_FLAG_BASE));
        for (uint32_t sub = 0U; sub < AIV_PER_AIC; ++sub) {
            const uint64_t offset = sub * L1_COEF_GROUP_BYTES;
            LoadL1ToL0<AscendC::TPosition::A2, bfloat16_t>(offset, coefBankL1Addr + offset, 1U, 3U, 1U, 1U, false);
        }
        NotifyAivPair<PIPE_MTE1>(static_cast<uint16_t>(COEF_MTE1_TO_MTE3_FLAG_BASE));
    }

    __aicore__ inline void FetchPanelPhi(GM_ADDR fn)
    {
        const uint32_t lead = state_.frontDTile;
        const uint32_t width = state_.frontDTile;
        for (uint32_t off = 0U; off < width; off += (off == 0U ? lead : width - off)) {
            const uint32_t cols = off == 0U ? lead : width - off;
            AscendC::GlobalTensor<bfloat16_t> src;
            src.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(fn) + state_.dColStart + off);
            AscendC::LocalTensor<bfloat16_t> dst(AscendC::TPosition::B1, HEAD_COUNT * off * PHI_COLS * 2U,
                                                 HEAD_COUNT * cols * PHI_COLS);
            AscendC::Nd2NzParams layout(HEAD_COUNT, (TWO_PARTS ? 2U : 3U) * kProjectionColumns, cols, state_.hiddenDim,
                                        HEAD_COUNT * state_.hiddenDim, PHI_COLS, 1U, PHI_COLS * cols);
            AscendC::DataCopy(dst, src, layout);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(resMte2ToMte1_[off == 0U ? 1U : 0U]);
        }
    }

    __aicore__ inline void PostMmad(uint64_t bBase, uint64_t cBase, uint32_t width, uint32_t group)
    {
        constexpr uint32_t part = L1_COEF_GROUP_BYTES / 3U;
        for (uint32_t sub = 0U; sub < AIV_PER_AIC; ++sub) {
            const uint32_t g = LOCAL ? sub * (HalfPanel / StageRows) + group : sub;
            const uint32_t a = g * L1_COEF_GROUP_BYTES;
            const uint64_t b = bBase + g * Diagonal * width * 2U;
            const uint64_t dst = cBase + sub * Diagonal * width * 4U;
            RunMmadStep<bfloat16_t, true>(dst, a + 2U * part, b, Diagonal, width, Diagonal);
            RunMmadStep<bfloat16_t, false>(dst, a + part, b, Diagonal, width, Diagonal);
            RunMmadStep<bfloat16_t, false>(dst, a, b, Diagonal, width, Diagonal);
        }
    }

    __aicore__ inline void RunPanelPost(GM_ADDR fn)
    {
        const uint32_t first = state_.mGroup * MixRows;
        const uint32_t live = ClampExtent(first, PanelRows, state_.totalRows);
        const uint32_t width = state_.frontDTile;
        constexpr uint32_t groups = PanelRows / StageRows;
        const uint32_t bytes = groups * Diagonal * width * 2U;
        if (live != PanelRows) {
            ZeroResidualStageL1(LocalResidual, bytes);
        }
        if (live != 0U) {
            AscendC::LocalTensor<bfloat16_t> dst(AscendC::TPosition::A1, LocalResidual, bytes / 2U);
            AscendC::GlobalTensor<bfloat16_t> src;
            src.SetGlobalBuffer(residualGm_ + first * HEAD_COUNT * state_.hiddenDim + state_.dColStart);
            AscendC::Nd2NzParams nd2nz(1U, live * HEAD_COUNT, width, 0ULL, state_.hiddenDim, groups * Diagonal, 1U, 0U);
            AscendC::DataCopy(dst, src, nd2nz);
        }
        FenceId<AscendC::HardEvent::MTE2_MTE1>(resMte2ToMte1_[0]);
        if constexpr (OFFLINE) {
            FetchPanelPhi(fn);
        }
        LoadL1ToL0<AscendC::TPosition::B2, bfloat16_t>(0U, LocalResidual, groups, width >> 4U, groups, width >> 4U,
                                                       true);
        WaitAivPair<PIPE_MTE1>(COEF_MTE3_TO_MTE1_FLAG_BASE);
        LoadL1ToL0<AscendC::TPosition::A2, bfloat16_t>(0U, LocalCoef, 1U, 3U * groups, 1U, 1U, false);
        FenceId<AscendC::HardEvent::MTE1_M>(eventIdMte1ToMFront_);
        for (uint32_t i = 0U; i < HalfPanel / StageRows; ++i) {
            const uint32_t dst = i * 2U * Diagonal * width * 4U;
            PostMmad(0U, dst, width, i);
            FenceId<AscendC::HardEvent::M_FIX>(eventIdMToFixFront_);
            CopyFrontL0cToDualUb(i * LocalFixSlotBytes, dst, width);
            NotifyAivPair<PIPE_FIX>(FRONT_FIX_TO_V_FLAG_BASE + i);
        }
        FenceId<AscendC::HardEvent::M_MTE1>(eventIdMToMte1Front_);
        FenceId<AscendC::HardEvent::FIX_M>(eventIdFixToMFront_);
    }

    __aicore__ inline void ExecuteFront()
    {
        const uint32_t totalRows = state_.totalRows;
        const uint32_t mGroup = state_.mGroup;
        const uint32_t frontDTile = state_.frontDTile;
        const uint32_t frontStageCount = state_.frontStageCount;
        const uint32_t l1MaxPhiStepBytes = StepK * PHI_COLS * 2U;
        const uint32_t l1FrontCoefBase = AlignUpBytes(state_.preKSteps * l1MaxPhiStepBytes, L1_SECTION_ALIGN);
        const uint32_t l1FrontResBase = AlignUpBytes(l1FrontCoefBase + 2U * L1_COEF_GROUP_BYTES, L1_SECTION_ALIGN);
        const uint32_t l1FrontResStageBytes = 2U * Diagonal * frontDTile * 2U;
        const uint32_t l0CFrontStageBytes = 2U * Diagonal * frontDTile * 4U;
        const uint32_t ubFrontFixStageBytes = FixStageBytes(frontDTile);

        const uint32_t mixTokenBase = mGroup * MixRows;
        if (mixTokenBase >= totalRows) {
            return;
        }
        const uint32_t prefetchCount = (frontStageCount < 2U) ? frontStageCount : 2U;
        for (uint32_t preIdx = 0U; preIdx < prefetchCount; ++preIdx) {
            const uint32_t preBank = preIdx;
            CopyResidualTileGmToL1(l1FrontResBase + preBank * l1FrontResStageBytes, mixTokenBase, preIdx * frontDTile,
                                   l1FrontResStageBytes);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(resMte2ToMte1_[preBank]);
        }

        LoadWaveCoefL1ToL0A(l1FrontCoefBase);

        for (uint32_t stageIdx = 0U; stageIdx < frontStageCount; ++stageIdx) {
            const uint32_t stagePingPongIndex = stageIdx & 1U;
            const AscendC::TEventID resMte2ToMte1 = resMte2ToMte1_[stagePingPongIndex];
            const AscendC::TEventID resMte1ToMte2 = resMte1ToMte2_[stagePingPongIndex];
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(resMte2ToMte1);

            const uint32_t colsLeft = ClampExtent(stageIdx * frontDTile, frontDTile, state_.validDCols);
            const uint32_t liveCols = TrimPostColumns(colsLeft) ? colsLeft : frontDTile;
            const uint64_t bStageAddr = static_cast<uint64_t>(stagePingPongIndex) * l1FrontResStageBytes;
            const uint64_t cStageAddr = static_cast<uint64_t>(stagePingPongIndex) * l0CFrontStageBytes;
            LoadL1ToL0<AscendC::TPosition::B2, bfloat16_t>(bStageAddr, l1FrontResBase + bStageAddr, 2U,
                                                           static_cast<uint8_t>(liveCols >> 4U), 2U,
                                                           static_cast<uint16_t>(liveCols >> 4U), true);
            FenceId<AscendC::HardEvent::MTE1_MTE2>(resMte1ToMte2);

            if (stageIdx + 2U < frontStageCount) {
                CopyResidualTileGmToL1(l1FrontResBase + bStageAddr, mixTokenBase, (stageIdx + 2U) * frontDTile,
                                       l1FrontResStageBytes);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(resMte2ToMte1);
            }

            FenceId<AscendC::HardEvent::MTE1_M>(eventIdMte1ToMFront_);
            PostMmad(bStageAddr, cStageAddr, liveCols, 0U);
            FenceId<AscendC::HardEvent::M_MTE1>(eventIdMToMte1Front_);
            FenceId<AscendC::HardEvent::M_FIX>(eventIdMToFixFront_);

            if (stageIdx >= 2U) {
                WaitAivPair<PIPE_FIX>(static_cast<uint16_t>(FRONT_V_TO_FIX_FLAG_BASE + stagePingPongIndex));
            }
            CopyFrontL0cToDualUb(static_cast<uint64_t>(stagePingPongIndex) * ubFrontFixStageBytes, cStageAddr,
                                 liveCols);
            NotifyAivPair<PIPE_FIX>(static_cast<uint16_t>(FRONT_FIX_TO_V_FLAG_BASE + stagePingPongIndex));
            FenceId<AscendC::HardEvent::FIX_M>(eventIdFixToMFront_);
        }
    }

    __aicore__ inline void ReleasePost()
    {
        if (state_.mGroup * MixRows >= state_.totalRows) {
            return;
        }
        const uint32_t frontStageCount = state_.frontStageCount;
        if (frontStageCount >= 1U) {
            WaitAivPair<PIPE_FIX>(FRONT_V_TO_FIX_FLAG_BASE);
        }
        if (frontStageCount >= 2U) {
            WaitAivPair<PIPE_FIX>(static_cast<uint16_t>(FRONT_V_TO_FIX_FLAG_BASE + 1U));
        }
    }

    static constexpr uint32_t PrefetchSteps = 2U;

    __aicore__ inline bool EarlyX2() const
    {
        return !WITH_MID && PACKED && state_.CanPublishPrefix<COMPACT>();
    }

    __aicore__ inline bool SplitX2Load() const
    {
        return EarlyX2() || (!COMPACT && state_.preKSteps > PrefetchSteps);
    }

    __aicore__ inline void CopyPreX2GroupGmToL1(uint32_t l1PreX2Base)
    {
        const uint32_t totalRows = state_.totalRows;
        const uint32_t flattenedK = state_.hiddenDim << 2U;
        const uint32_t preKFirst = state_.preKFirst;
        const uint32_t preKSpan = state_.preKSpan;
        const uint32_t padded = state_.panels * PanelRows;
        AscendC::LocalTensor<bfloat16_t> dst(AscendC::TPosition::A1, l1PreX2Base, padded * preKSpan);
        AscendC::GlobalTensor<bfloat16_t> src;
        src.SetGlobalBuffer(newResidualGm_ + preKFirst);
        AscendC::Nd2NzParams layout(1U, static_cast<uint16_t>(totalRows), static_cast<uint16_t>(preKSpan), 0ULL,
                                    flattenedK, static_cast<uint16_t>(padded), 1U, 0U);
        if (totalRows < padded) {
            constexpr uint32_t c0 = 16U;
            AscendC::InitConstValueParams<bfloat16_t> zero{};
            zero.repeatTimes = static_cast<uint16_t>(preKSpan / c0);
            zero.blockNum = static_cast<uint16_t>(padded - totalRows);
            zero.dstGap = static_cast<uint16_t>(totalRows);
            zero.initValue = static_cast<bfloat16_t>(0.0f);
            AscendC::InitConstValue(dst[totalRows * c0], zero);
        }
        if (SplitX2Load()) {
            const uint32_t firstK = PrefetchSteps * StepK;
            layout.dValue = firstK;
            AscendC::DataCopy(dst, src, layout);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(resMte2ToMte1_[1]);
            if (EarlyX2()) {
                WaitAivPair<PIPE_MTE2>(X2_GM_READY_TO_AIC_FLAG);
            }
            layout.dValue = static_cast<uint16_t>(preKSpan - firstK);
            AscendC::DataCopy(dst[padded * firstK], src[firstK], layout);
        } else {
            AscendC::DataCopy(dst, src, layout);
        }
    }

    __aicore__ inline void LoadPrePhiStepL1ToL0B(uint32_t step, uint32_t prePingPongIndex, uint32_t l1MaxPhiStepBytes)
    {
        const uint32_t stepKOffset = step * StepK;
        const uint32_t stepK = ClampExtent(stepKOffset, StepK, state_.preKSpan);
        const uint8_t stepKFractals = static_cast<uint8_t>(stepK >> 4U);
        const uint64_t phiStepL1Addr = static_cast<uint64_t>(step) * l1MaxPhiStepBytes;
        const uint64_t bBankAddr = static_cast<uint64_t>(prePingPongIndex) * l1MaxPhiStepBytes;
        LoadL1ToL0<AscendC::TPosition::B2, bfloat16_t>(bBankAddr, phiStepL1Addr, PHI_FRACTALS, stepKFractals,
                                                       PHI_FRACTALS, PHI_FRACTALS, false);
    }

    __aicore__ inline void LoadPreX2StepL1ToL0A(uint32_t step, uint32_t prePingPongIndex, uint32_t activePanels,
                                                uint32_t l1PreX2Base)
    {
        const uint32_t preKSpan = state_.preKSpan;
        const uint32_t stepKOffset = step * StepK;
        const uint32_t stepK = ClampExtent(stepKOffset, StepK, preKSpan);
        const uint8_t stepKFractals = static_cast<uint8_t>(stepK >> 4U);
        const uint32_t l0PanelBytes = PanelRows * StepK * sizeof(bfloat16_t);
        const uint64_t bank = static_cast<uint64_t>(prePingPongIndex) * activePanels * l0PanelBytes;
        const uint8_t blocks = static_cast<uint8_t>(activePanels);
        const uint32_t kOffset = blocks * PanelRows * stepKOffset * sizeof(bfloat16_t);
        LoadL1ToL0<AscendC::TPosition::A2, bfloat16_t>(bank, l1PreX2Base + kOffset, blocks, stepKFractals, blocks,
                                                       blocks, false);
    }

    __aicore__ inline void LoadPanelA(uint32_t k, uint32_t count)
    {
        const uint32_t offset = k * PanelRows * 2U;
        WaitAivPair<PIPE_MTE1>(k == 0U ? PANEL_LEAD_READY : PANEL_SUFFIX_READY);
        LoadL1ToL0<AscendC::TPosition::A2, bfloat16_t>(offset, LocalX2 + offset, 1U, count / 16U, 1U, 1U, false);
    }

    __aicore__ inline void AccumulatePre(uint32_t step, uint64_t a, uint64_t b, uint16_t rows, uint16_t k)
    {
        if (step == 0U) {
            RunMmadStep<bfloat16_t, true>(0U, a, b, rows, PHI_COLS, k);
        } else {
            RunMmadStep<bfloat16_t, false>(0U, a, b, rows, PHI_COLS, k);
        }
    }

    __aicore__ inline void PublishPre(uint32_t panels)
    {
        FenceId<AscendC::HardEvent::M_FIX>(eventIdMToFixPre_);
        WaitAivPair<PIPE_FIX>(PRE_V_TO_FIX_FLAG);
        CopyPrePanelsL0cToDualUb(panels);
        if constexpr (!LOCAL) {
            FenceId<AscendC::HardEvent::FIX_M>(eventIdFixToMPre_);
        }
        NotifyAivPair<PIPE_FIX>(PRE_FIX_TO_V_FLAG);
    }

    __aicore__ inline void PanelProjection()
    {
        const uint32_t span = state_.preKSpan;
        const uint32_t lead = HEAD_COUNT * state_.LeadCols();
        const uint32_t steps = state_.preKSteps;
        constexpr uint32_t bBytes = StepK * PHI_COLS * 2U;
        if constexpr (OFFLINE) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(resMte2ToMte1_[1]);
        }
        LoadPanelA(0U, lead);
        for (uint32_t s = 0U; s < steps; ++s) {
            const uint32_t ping = s & 1U;
            if (s >= 2U) {
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(preMToMte1_[ping]);
            }
            if (lead < span && s == lead / StepK) {
                LoadPanelA(lead, span - lead);
            }
            const uint32_t pos = s * StepK;
            uint32_t done = 0;
            const uint32_t cnt = ClampExtent(pos, StepK, span);
            while (done < cnt) {
                const uint32_t point = pos + done;
                const uint32_t cols = point < lead ? state_.LeadCols() : state_.frontDTile - state_.LeadCols();
                const uint32_t base = point < lead ? 0U : state_.LeadCols();
                const uint32_t index = point < lead ? point : point - lead;
                const uint32_t offset = index % cols;
                const uint32_t batch = ClampExtent(offset, cnt - done, cols);
                const uint32_t from = index / cols * state_.frontDTile + base + offset;
                LoadL1ToL0<AscendC::TPosition::B2, bfloat16_t>(ping * bBytes + done * PHI_COLS * 2U,
                                                               from * PHI_COLS * 2U, PHI_FRACTALS, batch >> 4U,
                                                               PHI_FRACTALS, PHI_FRACTALS, false);
                done += batch;
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(preMte1ToM_[ping]);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(preMte1ToM_[ping]);
            const uint32_t a = s * StepK * PanelRows * 2U;
            const uint32_t k = ClampExtent(s * StepK, StepK, span);
            AccumulatePre(s, a, ping * bBytes, PanelRows, k);
            if (s + 2U < steps) {
                AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(preMToMte1_[ping]);
            }
        }
        PublishPre(1U);
    }

    __aicore__ inline void ExecutePre()
    {
        WaitAivPair<PIPE_MTE2>(EarlyX2() ? PREFIX_TO_CUBE : X2_GM_READY_TO_AIC_FLAG);
        const uint32_t activePanels = state_.panels;
        const uint32_t preKSpan = state_.preKSpan;
        const uint32_t preKSteps = state_.preKSteps;
        const uint32_t l1MaxPhiStepBytes = StepK * PHI_COLS * 2U;
        const uint32_t l1PreX2Base = AlignUpBytes(preKSteps * l1MaxPhiStepBytes, L1_SECTION_ALIGN);
        const uint32_t l0APrePanelBytes = PanelRows * StepK * 2U;
        const uint32_t l0APreBankBytes = activePanels * l0APrePanelBytes;

        CopyPreX2GroupGmToL1(l1PreX2Base);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(resMte2ToMte1_[0]);
        if (EarlyX2()) {
            ReleasePost();
        }
        WaitAivPair<PIPE_MTE1>(PHI_MTE3_TO_MTE1_FLAG);
        LoadPrePhiStepL1ToL0B(0U, 0U, l1MaxPhiStepBytes);

        const auto ready = SplitX2Load() ? resMte2ToMte1_[1] : resMte2ToMte1_[0];
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(ready);

        LoadPreX2StepL1ToL0A(0U, 0U, activePanels, l1PreX2Base);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(preMte1ToM_[0]);

        for (uint32_t step = 0U; step < preKSteps; ++step) {
            const uint32_t prePingPongIndex = step & 1U;
            if (step + 1U < preKSteps) {
                const uint32_t nextPrePingPongIndex = (step + 1U) & 1U;
                if (step + 1U >= 2U) {
                    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(preMToMte1_[nextPrePingPongIndex]);
                }
                LoadPrePhiStepL1ToL0B(step + 1U, nextPrePingPongIndex, l1MaxPhiStepBytes);
                if (SplitX2Load() && step + 1U == PrefetchSteps) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(resMte2ToMte1_[0]);
                }
                LoadPreX2StepL1ToL0A(step + 1U, nextPrePingPongIndex, activePanels, l1PreX2Base);
                AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(preMte1ToM_[nextPrePingPongIndex]);
            }

            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(preMte1ToM_[prePingPongIndex]);
            const uint64_t bBankAddr = static_cast<uint64_t>(prePingPongIndex) * l1MaxPhiStepBytes;
            const uint64_t aBankAddr = static_cast<uint64_t>(prePingPongIndex) * l0APreBankBytes;
            const uint16_t stepK = static_cast<uint16_t>(ClampExtent(step * StepK, StepK, preKSpan));
            const uint16_t rows = static_cast<uint16_t>(PanelRows * activePanels);
            AccumulatePre(step, aBankAddr, bBankAddr, rows, stepK);
            if (step + 2U < preKSteps) {
                AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(preMToMte1_[prePingPongIndex]);
            }
        }

        PublishPre(activePanels);
    }

    __gm__ bfloat16_t* residualGm_;
    __gm__ bfloat16_t* newResidualGm_;
    CoreTile state_;

    EventPair<AscendC::HardEvent::MTE2_MTE1> resMte2ToMte1_;
    EventPair<AscendC::HardEvent::MTE1_MTE2> resMte1ToMte2_;
    AscendC::TEventID eventIdMte1ToMFront_;
    AscendC::TEventID eventIdMToMte1Front_;
    AscendC::TEventID eventIdMToFixFront_;
    AscendC::TEventID eventIdFixToMFront_;
    EventPair<AscendC::HardEvent::MTE1_M> preMte1ToM_;
    EventPair<AscendC::HardEvent::M_MTE1> preMToMte1_;
    AscendC::TEventID eventIdMToFixPre_;
    AscendC::TEventID eventIdFixToMPre_;
};

} // namespace MegaMhc::Schedule::M16SplitK

#endif // OPS_TRANSFORMER_MHC_MEGA_MHC_ARCH35_M16_SPLIT_K_CUBE_H
