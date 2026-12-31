/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GBSA_BLOCK_EPILOGUE_ONLINE_SOFTMAX_ARCH35_REG_HIGH_PREC_DN_UNION_FP8_HPP
#define GBSA_BLOCK_EPILOGUE_ONLINE_SOFTMAX_ARCH35_REG_HIGH_PREC_DN_UNION_FP8_HPP

#include "../../../attn_infra/gbsa_base_defs.hpp"
#include "../../../attn_infra/arch/gbsa_resource.hpp"
#include "../../../attn_infra/epilogue/gbsa_epilogue_dispatch_policy.hpp"
#include "../../../attn_infra/epilogue/block/gbsa_block_epilogue_arch35_utils.hpp"
#include "../../../attn_infra/gbsa_gemm_coord.hpp"
#include "../../../tla/gbsa_tla_tensor.hpp"
#include "../../../tla/gbsa_tla_layout.hpp"

namespace NpuArch::Epilogue::Block {

// Union DN Softmax emits FP8 directly using four KV-quarter stripes.
// Or/Gather packs the byte lanes; two strided copies produce PV's L1 nZ.
// P uses the existing GBSA scale 448; gl remains unscaled for output and LSE.
template <bool EnableUniformMasks, class LayoutP_, class LayoutS_>
class BlockEpilogue<EpilogueOnlineSoftmaxUnionFp8<EnableUniformMasks>, Gemm::GemmType<fp8_e4m3fn_t, LayoutP_>,
                    Gemm::GemmType<float, LayoutS_>> {
public:
    using DispatchPolicy = EpilogueOnlineSoftmaxUnionFp8<EnableUniformMasks>;
    using ArchTag = typename DispatchPolicy::ArchTag;
    using ElementOutput = fp8_e4m3fn_t;
    using LayoutOutput = LayoutP_;
    using ElementInput = float;
    using LayoutSType = LayoutS_;

    static constexpr uint32_t ELE_NUM_PER_C0 = 16;
    static constexpr uint32_t ELE_NUM_PER_C0_FP8 = 32;
    static constexpr uint32_t C0_NUM_PER_FRACTAL = 16;
    static constexpr uint32_t FLOAT_VECTOR_SIZE = 64;
    static constexpr uint32_t UB_S_P_BUF_STAGES = 2;
    static constexpr uint32_t UB_DM_BUF_MAX_STAGES = 3;
    static constexpr float MIN_VALUE = -3.402823466e+38F;
    static constexpr float MAX_VALUE_FP8 = 448.0f;
    __aicore__ inline BlockEpilogue(Arch::Resource<ArchTag>& resource, float scaleValue_,
                                    UBufTileHelper& uBufTileHelper)
        : scaleValue(scaleValue_)
    {
        subBlockIdx_ = AscendC::GetSubBlockIdx();
        sPitch_ = uBufTileHelper.qBaseTilePerSubCore;
        // Eight stripes, each a KV quarter plus one padding datablock.
        const uint32_t pStageBytes = (uBufTileHelper.kvBaseTilePerSubCore / 4U + 1U) * 256U;
        for (uint32_t i = 0; i < UB_S_P_BUF_STAGES; ++i) {
            lsUbTensor[i] = resource.ubBuf.template GetBufferByByte<float>(
                uBufTileHelper.sStartOffset +
                uBufTileHelper.qBaseTilePerSubCore * uBufTileHelper.kvBaseTilePerSubCore * sizeof(float) * i);
            lpUbTensor[i] =
                resource.ubBuf.template GetBufferByByte<ElementOutput>(uBufTileHelper.pStartOffset + pStageBytes * i);
        }
        // FP8 byte-lane gather table for the four KV-quarter stripes.
        gatherPIdxUbTensor = resource.ubBuf.template GetBufferByByte<uint8_t>(
            uBufTileHelper.partialMaxStartOffset + UBufTileHelper::STATS_ROW_NUM * sizeof(float));
        InitProbabilityGatherIndex((__ubuf__ uint8_t*)gatherPIdxUbTensor.GetPhyAddr());
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t i = 0; i < UB_DM_BUF_MAX_STAGES; ++i) {
            dmUbTensor[i] = resource.ubBuf.template GetBufferByByte<float>(
                uBufTileHelper.dmStartOffset + UBufTileHelper::STATS_ROW_NUM * sizeof(float) * i);
        }
        lmUbTensor = resource.ubBuf.template GetBufferByByte<float>(uBufTileHelper.lmStartOffset);
        gmUbTensor = resource.ubBuf.template GetBufferByByte<float>(uBufTileHelper.gmStartOffset);
        llUbTensor = resource.ubBuf.template GetBufferByByte<float>(uBufTileHelper.llStartOffset);
        glUbTensor = resource.ubBuf.template GetBufferByByte<float>(uBufTileHelper.glStartOffset);
        // UB is shared between the two vector sub-blocks, and both issue the
        // exact-mask copy for their row half. Give each sub-block a private
        // pair of stages: otherwise the faster sub-block's copy for the next
        // task (issued while its sibling still prescales the current task)
        // overwrites the mask the sibling is reading.
        for (uint32_t i = 0; i < 2U; ++i) {
            exactMaskUbTensor[i] = resource.ubBuf.template GetBufferByByte<int32_t>(
                uBufTileHelper.exactMaskStartOffset +
                (subBlockIdx_ * 2U + i) * uBufTileHelper.kvBaseTilePerSubCore * sizeof(int32_t));
        }
        partialMaxUbTensor = resource.ubBuf.template GetBufferByByte<float>(uBufTileHelper.partialMaxStartOffset);
    }

    // Union exact-mask mode: gExactMask holds one int32 bitmask per KV token
    // (bit `slot` = visibility of the slot-th query of the group). Query rows
    // are laid out [slot][head], so each slot owns groupSize consecutive lanes.
    __aicore__ inline void SetExactMask(AscendC::GlobalTensor<int32_t>& exactMask, uint32_t groupSize)
    {
        gExactMask_ = exactMask;
        // The full-vector entry guarantees groupSize * blockShapeX == 128.
        // Its group size is a power of two. Compute the shift once outside
        // the VF. Other entries need the actual group size for irregular groups.
        if constexpr (EnableUniformMasks) {
            slotParam_ = 0;
            for (uint32_t heads = groupSize; heads > 1U; heads >>= 1U) {
                ++slotParam_;
            }
        } else {
            slotParam_ = groupSize;
        }
        exactMaskEnabled_ = true;
        // Prime both stages' read-done events: neither stage has been read
        // yet, so the first refill of each must not block. From then on the
        // prescale of each tile re-arms the event of the stage it read.
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(ExactMaskReadDoneEventId(0U));
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(ExactMaskReadDoneEventId(1U));
    }

    // Fully-masked rows keep gm == MIN_VALUE after the last tile; give them
    // gl = 1 so RescaleO yields O = 0/1 = 0 and LSE = log(1) + MIN_VALUE
    // instead of 0/0 = NaN. Call after the last tile's softmax, before rescale.
    __aicore__ inline void FixEmptyRows(uint16_t totalRows)
    {
        if (!exactMaskEnabled_) {
            return;
        }
        uint32_t nCopyOffset = RoundUp(static_cast<uint32_t>(totalRows), 32U) / 2U;
        uint32_t m = totalRows < nCopyOffset ? totalRows : nCopyOffset;
        m = subBlockIdx_ == 0 ? m : totalRows - m;
        if (m == 0) {
            return;
        }
        __ubuf__ float* gmUbAddr = (__ubuf__ float*)gmUbTensor.GetPhyAddr();
        __ubuf__ float* glUbAddr = (__ubuf__ float*)glUbTensor.GetPhyAddr();
        FixEmptyRowsVf(gmUbAddr, glUbAddr, static_cast<uint16_t>(m), EmptyRowMax());
        AscendC::PipeBarrier<PIPE_V>();
    }

    // Row-max value of a row with no visible column: masked scores are
    // selected to MIN_VALUE after scaling, so the accumulated max of a
    // fully-masked row is exactly MIN_VALUE regardless of the scale.
    __aicore__ inline float EmptyRowMax() const
    {
        return MIN_VALUE;
    }

    __aicore__ inline ~BlockEpilogue() {}

    template <uint32_t MODE, pipe_t PIPE>
    __aicore__ inline void SetCrossCoreSync(Arch::CrossCoreFlag& crossCoreFlag)
    {
        if constexpr (MODE == 4U) {
            Arch::CrossCoreSetFlag<MODE, PIPE>(crossCoreFlag);
        }
    }

    template <uint32_t MODE, pipe_t PIPE>
    __aicore__ inline void WaitCrossCoreSync(Arch::CrossCoreFlag& crossCoreFlag)
    {
        if constexpr (MODE == 4U) {
            Arch::CrossCoreWaitFlag<MODE, PIPE>(crossCoreFlag);
        }
    }

    // Double-buffered exact-mask fetch: stage parity rotates per KV tile and
    // the next tile's segment is prefetched while this tile computes, so the
    // MTE2 copy overlaps the QK cross-core wait of the following tile.
    static __aicore__ inline event_t ExactMaskEventId(uint32_t stage)
    {
        return stage == 0U ? EVENT_ID7 : EVENT_ID5;
    }

    // Per-stage "V pipe finished reading this stage" event (V -> scalar):
    // a refill copy may only be issued once the prescale that last read the
    // stage has completed. EVENT_ID2/3 are unused elsewhere in this kernel
    // (init seeds V_MTE2 ID0/1; rescale-o uses ID6/7 on a non-union path).
    static __aicore__ inline event_t ExactMaskReadDoneEventId(uint32_t stage)
    {
        return stage == 0U ? EVENT_ID2 : EVENT_ID3;
    }

    __aicore__ inline void IssueExactMaskCopy(uint32_t stage, uint64_t gmOffset, uint32_t cols)
    {
        AscendC::DataCopyExtParams maskCopyParams{1U, static_cast<uint32_t>(cols * sizeof(int32_t)), 0U, 0U, 0U};
        AscendC::DataCopyPadExtParams<int32_t> maskPadParams{false, 0U, 0U, 0};
        AscendC::DataCopyPad(exactMaskUbTensor[stage], gExactMask_[gmOffset], maskCopyParams, maskPadParams);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(ExactMaskEventId(stage));
    }

    static __simd_vf__ inline void InitProbabilityGatherIndex(__ubuf__ uint8_t* indexUb)
    {
        using namespace AscendC::Reg;
        RegTensor<uint8_t> lane, query, quarter, index;
        auto full = CreateMask<uint8_t, MaskPattern::ALL>();
        // index[64 * quarter + query] = 4 * query + quarter.
        Arange(reinterpret_cast<RegTensor<int8_t>&>(lane), int8_t{0});
        ShiftLefts(query, lane, int16_t{2}, full);
        ShiftRights(quarter, lane, int16_t{6}, full);
        Or(index, query, quarter, full);
        StoreAlign<uint8_t, StoreDist::DIST_NORM_B8>(indexUb, index, full);
    }

    // Two 128-column pages, each with a separate visibility word. A final group
    // of up to eight token masks may narrow the second page's visibility.
    static constexpr uint32_t MASK_SUFFIX_COLS = 8U;
    static constexpr uint32_t PREFIX_SUMMARY_WORD = 8U; // next 32-byte UB block
    static_assert(PREFIX_SUMMARY_WORD + 8U <= UBufTileHelper::STATS_ROW_NUM);

    static __simd_vf__ inline void SummarizeBlockMasks(__ubuf__ uint32_t* out, __ubuf__ uint32_t* masks)
    {
        using namespace AscendC::Reg;
        RegTensor<uint32_t> word, first, second, any;
        auto full = CreateMask<uint32_t, MaskPattern::ALL>();
        uint32_t count = 1U;
        auto single = UpdateMask<uint32_t>(count);
        LoadAlign<uint32_t, LoadDist::DIST_BRC_B32>(word, masks);
        LoadAlign(first, masks);
        LoadAlign(second, masks + 64U);
        Xor(first, first, word, full);
        Xor(second, second, word, full);
        Or(any, first, second, full);
        LoadAlign<uint32_t, LoadDist::DIST_BRC_B32>(word, masks + 128U);
        LoadAlign(first, masks + 128U);
        LoadAlign(second, masks + 192U);
        Xor(first, first, word, full);
        Or(any, any, first, full);
        RegTensor<uint32_t> diff, newlyVisible, irregular;
        Xor(diff, second, word, full);
        Or(first, any, diff, full);
        // Outside the last MASK_SUFFIX_COLS columns every word must match its page.
        // Inside that suffix, allow slots to disappear but never introduce a new one.
        uint32_t prefix = 64U - MASK_SUFFIX_COLS;
        auto prefixMask = UpdateMask<uint32_t>(prefix);
        And(newlyVisible, diff, second, full);
        Select(irregular, diff, newlyVisible, prefixMask);
        Or(irregular, irregular, any, full);
        ReduceMax(word, first, full);
        ReduceMax(second, irregular, full);
        StoreAlign<uint32_t, StoreDist::DIST_NORM_B32>(out, word, single);
        StoreAlign<uint32_t, StoreDist::DIST_NORM_B32>(out + PREFIX_SUMMARY_WORD, second, single);
    }

    static __simd_callee__ inline void MakeFp8SlotBits(AscendC::Reg::RegTensor<int32_t>& bits, uint32_t rowBase,
                                                       uint32_t slotParam)
    {
        if constexpr (EnableUniformMasks) {
            using namespace AscendC::Reg;
            RegTensor<int32_t> lane, one;
            auto full = CreateMask<int32_t, MaskPattern::ALL>();
            Arange<int32_t>(lane, 0);
            Adds(lane, lane, static_cast<int32_t>(rowBase), full);
            ShiftRights(lane, lane, static_cast<int16_t>(slotParam), full);
            Duplicate(one, 1);
            ShiftLeft(bits, one, lane, full);
        } else {
            MakeUnionSlotBits<FLOAT_VECTOR_SIZE>(bits, rowBase, slotParam);
        }
    }

    static __simd_vf__ inline void MaskSuffix(__ubuf__ float* scores, __ubuf__ int32_t* mask, uint32_t rowBase,
                                              uint32_t slotParam)
    {
        using namespace AscendC::Reg;
        RegTensor<int32_t> bit, word;
        RegTensor<float> value, hidden;
        auto full = CreateMask<int32_t, MaskPattern::ALL>();
        MaskReg visible;
        MakeFp8SlotBits(bit, rowBase, slotParam);
        // Only used with a finite, positive scale. Invisible suffix scores
        // cannot win the reduction or contribute nonzero P after scaling.
        Duplicate(hidden, -__builtin_inff());
        for (uint32_t i = 256U - MASK_SUFFIX_COLS; i < 256U; ++i) {
            LoadAlign(value, scores + 64U * i);
            LoadAlign<int32_t, LoadDist::DIST_BRC_B32>(word, mask + i);
            And(word, word, bit, full);
            Compares<int32_t, AscendC::CMPMODE::NE>(visible, word, 0, full);
            Select(value, value, hidden, visible);
            StoreAlign(scores + 64U * i, value, full);
        }
    }

    template <class TensorP>
    __aicore__ inline void operator()(TensorP& l1PTensorTla, GemmCoord actualBlockShape, uint32_t isFirstKvSTile,
                                      uint32_t ubSBufId, uint32_t l1PBufId, Arch::CrossCoreFlag mm1ToSmFlag,
                                      Arch::CrossCoreFlag smToMm2Flag, uint64_t exactMaskTileOffset = 0,
                                      uint64_t exactMaskNextTileOffset = 0, uint32_t exactMaskNextCols = 0)
    {
        uint32_t nCopyOffset = RoundUp(actualBlockShape.m(), 32) / 2;
        uint32_t n = actualBlockShape.m() < nCopyOffset ? actualBlockShape.m() : nCopyOffset;
        n = subBlockIdx_ == 0 ? n : actualBlockShape.m() - n;
        if (n == 0) {
            WaitCrossCoreSync<4, PIPE_V>(mm1ToSmFlag);
            SetCrossCoreSync<4, PIPE_V>(mm1ToSmFlag);
            WaitCrossCoreSync<4, PIPE_MTE3>(smToMm2Flag);
            SetCrossCoreSync<4, PIPE_MTE3>(smToMm2Flag);
            return;
        }

        uint32_t m = actualBlockShape.n();
        uint16_t mRound = RoundUp(m, C0_NUM_PER_FRACTAL);
        // Pass 2 emits FP8 stripes directly.
        uint16_t nRound = RoundUp(n, ELE_NUM_PER_C0_FP8);
        constexpr uint32_t eleNumPerC0 = ELE_NUM_PER_C0_FP8;
        // Alter the nd2nz dst stride (typically 64 -> 65) to alleviate bank conflict.
        const uint32_t blockStride = mRound / 2 + 1;

        __ubuf__ float* sUbAddr = (__ubuf__ float*)lsUbTensor[ubSBufId].GetPhyAddr();
        __ubuf__ ElementOutput* pUbAddr = (__ubuf__ ElementOutput*)lpUbTensor[ubSBufId].GetPhyAddr();
        __ubuf__ float* gmUbAddr = (__ubuf__ float*)gmUbTensor.GetPhyAddr();
        __ubuf__ float* glUbAddr = (__ubuf__ float*)glUbTensor.GetPhyAddr();
        __ubuf__ float* dmUbAddr = (__ubuf__ float*)dmUbTensor[l1PBufId].GetPhyAddr();

        if constexpr (!EnableUniformMasks) {
            WaitCrossCoreSync<4, PIPE_V>(mm1ToSmFlag);
        }
        __ubuf__ int32_t* maskUbAddr = nullptr;
        uint32_t maskReadStage = 0;
        bool uniformBlocks = false;
        bool maskSuffix = false;
        if constexpr (EnableUniformMasks) {
            if (isFirstKvSTile) {
                // A mixed first tile says nothing about the next query group.
                checkMasksForTask_ = true;
            }
        }
        const bool checkUniform = EnableUniformMasks && checkMasksForTask_ && n == FLOAT_VECTOR_SIZE &&
                                  sPitch_ == FLOAT_VECTOR_SIZE && scaleValue > 0.0f && scaleValue <= 1.0e20f;
        if (exactMaskEnabled_) {
            // The mask copies below are issued by the scalar side, which the
            // V-pipe cross-core wait above does not stall: on long tile
            // streams it can lap the V pipe and overwrite a stage whose
            // prescale has not run yet. Gate every refill on the read-done
            // event the prescale raises after consuming a stage (primed in
            // SetExactMask, re-armed after each tile's prescale below).
            if (isFirstKvSTile) {
                // First tile of a task has nothing prefetched yet. Advance
                // the stage rotation instead of resetting to stage 0, so
                // the rotation runs continuously across tasks and, like the
                // intra-task prefetch below, a refill only ever targets the
                // stage read two tiles ago.
                exactMaskStage_ ^= 1U;
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(ExactMaskReadDoneEventId(exactMaskStage_));
                IssueExactMaskCopy(exactMaskStage_, exactMaskTileOffset, m);
            }
            maskReadStage = exactMaskStage_;
            if constexpr (!EnableUniformMasks) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(ExactMaskEventId(maskReadStage));
            }
            maskUbAddr = (__ubuf__ int32_t*)exactMaskUbTensor[maskReadStage].GetPhyAddr();
            // Issue the next copy before waiting for this tile's V -> S summary.
            // The read-done event still protects the destination mask stage.
            if (exactMaskNextCols != 0U) {
                const uint32_t nextStage = maskReadStage ^ 1U;
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(ExactMaskReadDoneEventId(nextStage));
                IssueExactMaskCopy(nextStage, exactMaskNextTileOffset, exactMaskNextCols);
                exactMaskStage_ = nextStage;
            }
            if constexpr (EnableUniformMasks) {
                auto summary = partialMaxUbTensor.template ReinterpretCast<uint32_t>();
                if (!maskSummaryPending_) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(ExactMaskEventId(maskReadStage));
                    if (checkUniform && m == 256U) {
                        SummarizeBlockMasks((__ubuf__ uint32_t*)summary.GetPhyAddr(), (__ubuf__ uint32_t*)maskUbAddr);
                        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
                        maskSummaryPending_ = true;
                    }
                }
                if (maskSummaryPending_) {
                    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
                    uniformBlocks = summary.GetValue(0U) == 0U;
                    if (!uniformBlocks && summary.GetValue(PREFIX_SUMMARY_WORD) == 0U) {
                        maskSuffix = true;
                        uniformBlocks = true;
                    }
                    maskSummaryPending_ = false;
                    // Repeatedly mixed masks use the general VF without polling every tile.
                    checkMasksForTask_ = uniformBlocks;
                }
            }
        }
        const uint32_t rowBase = subBlockIdx_ == 0 ? 0U : nCopyOffset;
        // S^T rows are pitched by the UB S layout's column count
        // (RoundUp(qBaseTile / 2, 16) floats of the tiling, not of this
        // task's actual row count), not by the vector width: GBSA tiles
        // can give each sub-block fewer than 64 query columns.
        const uint32_t sPitch = sPitch_;

        // The exactMask summary only depends on MTE2 completion. QK must be ready
        // before the first access to S, so wait after the mask work is issued.
        if constexpr (EnableUniformMasks) {
            WaitCrossCoreSync<4, PIPE_V>(mm1ToSmFlag);
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ubSBufId + 2);
        if constexpr (EnableUniformMasks) {
            if (maskSuffix) {
                MaskSuffix(sUbAddr, maskUbAddr, rowBase, slotParam_);
                AscendC::PipeBarrier<PIPE_V>();
            }
        }
        uint32_t mAlignedTile = mRound / 4;
        uint32_t mFirstTile = m % mAlignedTile;
        uint32_t mAlignedTileNum = m / mAlignedTile;
        if (mAlignedTileNum == 4U) {
            mFirstTile = mAlignedTile;
        }
        // Softmax DN emits FP8 stripes directly.
        if (exactMaskEnabled_) {
            if (isFirstKvSTile) {
                ComputeSoftmaxDnDispatch<true, true, ElementOutput>(
                    mAlignedTileNum, sUbAddr, maskUbAddr, pUbAddr, gmUbAddr, dmUbAddr, glUbAddr, m, n, mRound,
                    blockStride, rowBase, slotParam_, sPitch, uniformBlocks);
            } else {
                ComputeSoftmaxDnDispatch<false, true, ElementOutput>(
                    mAlignedTileNum, sUbAddr, maskUbAddr, pUbAddr, gmUbAddr, dmUbAddr, glUbAddr, m, n, mRound,
                    blockStride, rowBase, slotParam_, sPitch, uniformBlocks);
            }
        } else {
            if (isFirstKvSTile) {
                ComputeSoftmaxDnDispatch<true, false, ElementOutput>(mAlignedTileNum, sUbAddr, maskUbAddr, pUbAddr,
                                                                     gmUbAddr, dmUbAddr, glUbAddr, m, n, mRound,
                                                                     blockStride, rowBase, slotParam_, sPitch);
            } else {
                ComputeSoftmaxDnDispatch<false, false, ElementOutput>(mAlignedTileNum, sUbAddr, maskUbAddr, pUbAddr,
                                                                      gmUbAddr, dmUbAddr, glUbAddr, m, n, mRound,
                                                                      blockStride, rowBase, slotParam_, sPitch);
            }
        }
        if (exactMaskEnabled_) {
            // The prescale above was the last read of this tile's mask
            // stage; release it so its refill (next tile's prefetch, or the
            // next task's first-tile copy) may be issued.
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(ExactMaskReadDoneEventId(maskReadStage));
        }

        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ubSBufId);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ubSBufId);
        SetCrossCoreSync<4, PIPE_V>(mm1ToSmFlag);

        WaitCrossCoreSync<4, PIPE_MTE3>(smToMm2Flag);
        // FA stripe layout: alternate 32-query halves, four KV quarters.
        const uint32_t stripeBlocks = mRound / 4U;
        const uint32_t stripeStride = stripeBlocks + 1U;
        const uint32_t pRowsPerSubCore = RoundUp(nCopyOffset, 32U);
        const uint32_t subCoreOffset = subBlockIdx_ * mRound * pRowsPerSubCore;
        AscendC::DataCopyParams dataCopyParams;
        dataCopyParams.blockCount = 4U;
        dataCopyParams.blockLen = stripeBlocks;
        dataCopyParams.srcStride = 2U * stripeStride - stripeBlocks;
        dataCopyParams.dstStride = 0U;
        AscendC::DataCopy(l1PTensorTla.data()[subCoreOffset], lpUbTensor[ubSBufId], dataCopyParams);
        if (nRound > 32U) {
            AscendC::DataCopy(l1PTensorTla.data()[subCoreOffset + 32U * mRound],
                              lpUbTensor[ubSBufId][stripeStride * 32U], dataCopyParams);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ubSBufId + 2);
        SetCrossCoreSync<4, PIPE_MTE3>(smToMm2Flag);
        AscendC::PipeBarrier<PIPE_V>();
        if constexpr (EnableUniformMasks) {
            if (checkUniform && checkMasksForTask_ && exactMaskNextCols == 256U) {
                auto summary = partialMaxUbTensor.template ReinterpretCast<uint32_t>();
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(ExactMaskEventId(exactMaskStage_));
                SummarizeBlockMasks((__ubuf__ uint32_t*)summary.GetPhyAddr(),
                                    (__ubuf__ uint32_t*)exactMaskUbTensor[exactMaskStage_].GetPhyAddr());
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
                maskSummaryPending_ = true;
            }
        }
    }

private:
    template <bool IsFirstKvSTile, bool Masked, class StageT>
    __aicore__ inline void ComputeSoftmaxDnDispatch(uint32_t mAlignedTileNum, __ubuf__ float* sUb,
                                                    __ubuf__ int32_t* maskUb, __ubuf__ StageT* pUb,
                                                    __ubuf__ float* gmUb, __ubuf__ float* dmUb, __ubuf__ float* glUb,
                                                    uint32_t m, uint32_t n, uint16_t mRound, uint32_t blockStride,
                                                    uint32_t rowBase, uint32_t slotParam, uint32_t sPitch,
                                                    bool uniformBlocks = false)
    {
        // Keep the full KV256/Q64 geometry compile-time constant inside the VF.
        // Partial tiles and smaller query groups retain the generic path.
        if constexpr (Masked && EnableUniformMasks) {
            if (uniformBlocks) {
                ComputeSoftmaxDn<IsFirstKvSTile, true, 4U, StageT, true, true>(
                    sUb, maskUb, pUb, gmUb, dmUb, glUb, m, n, mRound, blockStride, rowBase, slotParam, scaleValue,
                    sPitch, (__ubuf__ uint8_t*)gatherPIdxUbTensor.GetPhyAddr());
                return;
            }
        }
        if (m == 256U && n == 64U && sPitch == 64U) {
            ComputeSoftmaxDn<IsFirstKvSTile, Masked, 4U, StageT, true>(
                sUb, maskUb, pUb, gmUb, dmUb, glUb, m, n, mRound, blockStride, rowBase, slotParam, scaleValue, sPitch,
                (__ubuf__ uint8_t*)gatherPIdxUbTensor.GetPhyAddr());
            return;
        }
        if (mAlignedTileNum == 0U) {
            ComputeSoftmaxDn<IsFirstKvSTile, Masked, 0U, StageT>(sUb, maskUb, pUb, gmUb, dmUb, glUb, m, n, mRound,
                                                                 blockStride, rowBase, slotParam, scaleValue, sPitch,
                                                                 (__ubuf__ uint8_t*)gatherPIdxUbTensor.GetPhyAddr());
        } else if (mAlignedTileNum == 1U) {
            ComputeSoftmaxDn<IsFirstKvSTile, Masked, 1U, StageT>(sUb, maskUb, pUb, gmUb, dmUb, glUb, m, n, mRound,
                                                                 blockStride, rowBase, slotParam, scaleValue, sPitch,
                                                                 (__ubuf__ uint8_t*)gatherPIdxUbTensor.GetPhyAddr());
        } else if (mAlignedTileNum == 2U) {
            ComputeSoftmaxDn<IsFirstKvSTile, Masked, 2U, StageT>(sUb, maskUb, pUb, gmUb, dmUb, glUb, m, n, mRound,
                                                                 blockStride, rowBase, slotParam, scaleValue, sPitch,
                                                                 (__ubuf__ uint8_t*)gatherPIdxUbTensor.GetPhyAddr());
        } else if (mAlignedTileNum == 3U) {
            ComputeSoftmaxDn<IsFirstKvSTile, Masked, 3U, StageT>(sUb, maskUb, pUb, gmUb, dmUb, glUb, m, n, mRound,
                                                                 blockStride, rowBase, slotParam, scaleValue, sPitch,
                                                                 (__ubuf__ uint8_t*)gatherPIdxUbTensor.GetPhyAddr());
        } else {
            ComputeSoftmaxDn<IsFirstKvSTile, Masked, 4U, StageT>(sUb, maskUb, pUb, gmUb, dmUb, glUb, m, n, mRound,
                                                                 blockStride, rowBase, slotParam, scaleValue, sPitch,
                                                                 (__ubuf__ uint8_t*)gatherPIdxUbTensor.GetPhyAddr());
        }
    }

    // Two-pass DN softmax over the S^T tile (m KV rows x 64 query lanes).
    // Pass 1 scales + masks each row, writes it back and accumulates the
    // per-query max into four independent accumulators. Pass 2 re-reads the
    // rows in quarter order, exponentiates against the merged row max and
    // stores P into the padded nZ staging via strided block stores. The
    // MTileNum dispatch tells pass 2 how many of the four quarter row
    // groups hold real tokens, so garbage rows never pollute the sum.
    // StageT is the FP8 output type; no half staging is used.
    template <AscendC::Reg::RegLayout Layout, bool UniformBlocks>
    static __simd_callee__ inline void CastProbabilityPair(
        AscendC::Reg::RegTensor<ElementOutput>& first, AscendC::Reg::RegTensor<ElementOutput>& second,
        __ubuf__ float*& scores, AscendC::Reg::RegTensor<float>& maximum, AscendC::Reg::RegTensor<float>& sum,
        AscendC::Reg::MaskReg& full, AscendC::Reg::MaskReg& visible, float scaleValue)
    {
        using namespace AscendC::Reg;
        static constexpr CastTrait trait = {Layout, SatMode::SAT, MaskMergeMode::ZEROING,
                                            AscendC::RoundMode::CAST_RINT};
        RegTensor<float> a, b;
        LoadAlign<float, PostLiteral::POST_MODE_UPDATE>(a, scores, 64U);
        LoadAlign<float, PostLiteral::POST_MODE_UPDATE>(b, scores, 64U);
        if constexpr (UniformBlocks) {
            Muls(a, a, scaleValue, full);
            Muls(b, b, scaleValue, full);
            // Center rounded FP32 logits before introducing ln(448), even for large scores.
            RegTensor<float> minusLogScale;
            Duplicate(minusLogScale, -6.1047932324f);
            Sub(a, a, maximum, full);
            Sub(b, b, maximum, full);
            FusedExpSub(a, a, minusLogScale, visible);
            FusedExpSub(b, b, minusLogScale, visible);
        } else {
            FusedExpSub(a, a, maximum, full);
            FusedExpSub(b, b, maximum, full);
        }
        Add(sum, a, sum, full);
        Add(sum, b, sum, full);
        if constexpr (!UniformBlocks) {
            Muls(a, a, MAX_VALUE_FP8, full);
            Muls(b, b, MAX_VALUE_FP8, full);
        }
        Cast<ElementOutput, float, trait>(first, a, full);
        Cast<ElementOutput, float, trait>(second, b, full);
    }

    static __simd_callee__ inline void StoreProbabilityHalves(__ubuf__ ElementOutput*& destination,
                                                              AscendC::Reg::RegTensor<ElementOutput>& probability,
                                                              AscendC::Reg::MaskReg& lower,
                                                              AscendC::Reg::MaskReg& upper)
    {
        using namespace AscendC::Reg;
        // VST keeps the lane offset of the masked upper 32 bytes.
        StoreAlign<ElementOutput, StoreDist::DIST_PACK4_B32>(destination + (65U - 1U) * 32U, probability, upper);
        StoreAlign<ElementOutput, PostLiteral::POST_MODE_UPDATE, StoreDist::DIST_PACK4_B32>(destination, probability,
                                                                                            32U, lower);
    }

    static __simd_callee__ inline void StoreProbabilityStripe(__ubuf__ ElementOutput*& destination,
                                                              AscendC::Reg::RegTensor<ElementOutput>& p0,
                                                              AscendC::Reg::RegTensor<ElementOutput>& p1,
                                                              AscendC::Reg::RegTensor<ElementOutput>& p2,
                                                              AscendC::Reg::RegTensor<ElementOutput>& p3,
                                                              AscendC::Reg::RegTensor<uint8_t>& gatherIndex,
                                                              AscendC::Reg::MaskReg& allBytes)
    {
        using namespace AscendC::Reg;
        RegTensor<ElementOutput> packed;
        Or((RegTensor<uint8_t>&)p0, (RegTensor<uint8_t>&)p0, (RegTensor<uint8_t>&)p1, allBytes);
        Or((RegTensor<uint8_t>&)p2, (RegTensor<uint8_t>&)p2, (RegTensor<uint8_t>&)p3, allBytes);
        Or((RegTensor<uint8_t>&)p0, (RegTensor<uint8_t>&)p0, (RegTensor<uint8_t>&)p2, allBytes);
        Gather(packed, p0, gatherIndex);
        StoreAlign<ElementOutput, DataCopyMode::DATA_BLOCK_COPY, PostLiteral::POST_MODE_UPDATE>(destination, packed,
                                                                                                65U, 1U, allBytes);
    }

    template <AscendC::Reg::RegLayout Layout>
    static __simd_callee__ inline void CastProbability(AscendC::Reg::RegTensor<ElementOutput>& quantized,
                                                       __ubuf__ float* score, AscendC::Reg::RegTensor<float>& maximum,
                                                       AscendC::Reg::RegTensor<float>& sum,
                                                       AscendC::Reg::MaskReg& validQueryLanes)
    {
        using namespace AscendC::Reg;
        static constexpr CastTrait trait = {Layout, SatMode::SAT, MaskMergeMode::ZEROING,
                                            AscendC::RoundMode::CAST_RINT};
        RegTensor<float> probability;
        LoadAlign(probability, score);
        FusedExpSub(probability, probability, maximum, validQueryLanes);
        Add(sum, probability, sum, validQueryLanes);
        Muls(probability, probability, MAX_VALUE_FP8, validQueryLanes);
        Cast<ElementOutput, float, trait>(quantized, probability, validQueryLanes);
    }

    template <uint32_t ValidQuarters>
    static __simd_callee__ inline void PackPartialProbability(
        __ubuf__ ElementOutput*& destination, __ubuf__ float* score, uint32_t stride, uint32_t stripeStride,
        AscendC::Reg::RegTensor<float>& maximum, AscendC::Reg::RegTensor<float>& sum0,
        AscendC::Reg::RegTensor<float>& sum1, AscendC::Reg::RegTensor<float>& sum2,
        AscendC::Reg::RegTensor<float>& sum3, AscendC::Reg::RegTensor<uint8_t>& gatherIndex,
        AscendC::Reg::MaskReg& validQueryLanes, AscendC::Reg::MaskReg& allBytes)
    {
        using namespace AscendC::Reg;
        RegTensor<ElementOutput> p0, p1, p2, p3, packed;
        if constexpr (ValidQuarters > 0U) {
            CastProbability<RegLayout::ZERO>(p0, score, maximum, sum0, validQueryLanes);
        } else {
            Duplicate((RegTensor<uint8_t>&)p0, static_cast<uint8_t>(0), allBytes);
        }
        if constexpr (ValidQuarters > 1U) {
            CastProbability<RegLayout::ONE>(p1, score + stride, maximum, sum1, validQueryLanes);
            Or((RegTensor<uint8_t>&)p0, (RegTensor<uint8_t>&)p0, (RegTensor<uint8_t>&)p1, allBytes);
        }
        if constexpr (ValidQuarters > 2U) {
            CastProbability<RegLayout::TWO>(p2, score + 2U * stride, maximum, sum2, validQueryLanes);
            if constexpr (ValidQuarters > 3U) {
                CastProbability<RegLayout::THREE>(p3, score + 3U * stride, maximum, sum3, validQueryLanes);
                Or((RegTensor<uint8_t>&)p2, (RegTensor<uint8_t>&)p2, (RegTensor<uint8_t>&)p3, allBytes);
            }
            Or((RegTensor<uint8_t>&)p0, (RegTensor<uint8_t>&)p0, (RegTensor<uint8_t>&)p2, allBytes);
        }
        Gather(packed, p0, gatherIndex);
        StoreAlign<ElementOutput, DataCopyMode::DATA_BLOCK_COPY, PostLiteral::POST_MODE_UPDATE>(
            destination, packed, stripeStride, 1, allBytes);
    }

    template <bool IsFirstKvSTile, bool Masked, uint32_t MTileNum, class StageT, bool FullTile = false,
              bool UniformBlocks = false>
    static __simd_vf__ inline void ComputeSoftmaxDn(__ubuf__ float* sUb, __ubuf__ int32_t* maskUb, __ubuf__ StageT* pUb,
                                                    __ubuf__ float* gmUb, __ubuf__ float* dmUb, __ubuf__ float* glUb,
                                                    uint32_t mArg, uint32_t nArg, uint16_t mRoundArg,
                                                    uint32_t blockStride, uint32_t rowBase, uint32_t slotParam,
                                                    float scaleValue, uint32_t sPitchArg, __ubuf__ uint8_t* gatherUb)
    {
        const uint32_t m = FullTile ? 256U : mArg;
        uint32_t n = FullTile ? 64U : nArg;
        const uint16_t mRound = FullTile ? 256U : mRoundArg;
        const uint32_t sPitch = FullTile ? 64U : sPitchArg;
        using namespace AscendC::Reg;
        RegTensor<float> src0Vreg, src1Vreg, src2Vreg, src3Vreg, src4Vreg;
        RegTensor<float> exp0Vreg, exp1Vreg, exp2Vreg, exp3Vreg;
        RegTensor<float> max0Vreg, max1Vreg, max2Vreg, max3Vreg;
        RegTensor<float> sum0Vreg, sum1Vreg, sum2Vreg, sum3Vreg;
        RegTensor<float> hmVreg, gmVreg, dmVreg, glVreg;
        RegTensor<float> minVreg, hugeVreg;
        RegTensor<int32_t> wordVreg, slotBitVreg;
        MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
        MaskReg pregTailN = UpdateMask<float>(n);
        MaskReg visPreg, pregEmpty, vis0, vis1, vis2, vis3;
        RegTensor<int32_t> mask0, mask1, mask2, mask3;
        MaskReg fullInt = CreateMask<int32_t, MaskPattern::ALL>();
        Duplicate(minVreg, MIN_VALUE);
        Duplicate(hugeVreg, 1.0e30F);
        if constexpr (Masked) {
            MakeFp8SlotBits(slotBitVreg, rowBase, slotParam);
        }
        MaskReg firstBlock, secondBlock;
        if constexpr (UniformBlocks) {
            // The two 128-row blocks may expose different query slots.
            LoadAlign<int32_t, LoadDist::DIST_BRC_B32>(wordVreg, maskUb);
            And(wordVreg, wordVreg, slotBitVreg, fullInt);
            Compares<int32_t, AscendC::CMPMODE::NE>(firstBlock, wordVreg, 0, fullInt);
            LoadAlign<int32_t, LoadDist::DIST_BRC_B32>(wordVreg, maskUb + 128U);
            And(wordVreg, wordVreg, slotBitVreg, fullInt);
            Compares<int32_t, AscendC::CMPMODE::NE>(secondBlock, wordVreg, 0, fullInt);

            // With positive scale, scale each block maximum after reducing raw S.
            RegTensor<float> blockMax0, blockMax1, blockMax2, blockMax3;
            Duplicate(max0Vreg, -__builtin_inff());
            Duplicate(max1Vreg, -__builtin_inff());
            Duplicate(max2Vreg, -__builtin_inff());
            Duplicate(max3Vreg, -__builtin_inff());
            Duplicate(blockMax0, -__builtin_inff());
            Duplicate(blockMax1, -__builtin_inff());
            Duplicate(blockMax2, -__builtin_inff());
            Duplicate(blockMax3, -__builtin_inff());
            auto* firstScore = sUb;
            auto* secondScore = sUb + 128U * sPitch;
            for (uint32_t i = 0; i < 32U; ++i) {
                LoadAlign<float, PostLiteral::POST_MODE_UPDATE>(src0Vreg, firstScore, sPitch);
                LoadAlign<float, PostLiteral::POST_MODE_UPDATE>(src1Vreg, firstScore, sPitch);
                LoadAlign<float, PostLiteral::POST_MODE_UPDATE>(src2Vreg, firstScore, sPitch);
                LoadAlign<float, PostLiteral::POST_MODE_UPDATE>(src3Vreg, firstScore, sPitch);
                Max(max0Vreg, max0Vreg, src0Vreg, pregTailN);
                Max(max1Vreg, max1Vreg, src1Vreg, pregTailN);
                Max(max2Vreg, max2Vreg, src2Vreg, pregTailN);
                Max(max3Vreg, max3Vreg, src3Vreg, pregTailN);
                LoadAlign<float, PostLiteral::POST_MODE_UPDATE>(src0Vreg, secondScore, sPitch);
                LoadAlign<float, PostLiteral::POST_MODE_UPDATE>(src1Vreg, secondScore, sPitch);
                LoadAlign<float, PostLiteral::POST_MODE_UPDATE>(src2Vreg, secondScore, sPitch);
                LoadAlign<float, PostLiteral::POST_MODE_UPDATE>(src3Vreg, secondScore, sPitch);
                Max(blockMax0, blockMax0, src0Vreg, pregTailN);
                Max(blockMax1, blockMax1, src1Vreg, pregTailN);
                Max(blockMax2, blockMax2, src2Vreg, pregTailN);
                Max(blockMax3, blockMax3, src3Vreg, pregTailN);
            }
            Max(max0Vreg, max0Vreg, max2Vreg, pregTailN);
            Max(max1Vreg, max1Vreg, max3Vreg, pregTailN);
            Max(max0Vreg, max0Vreg, max1Vreg, pregTailN);
            Max(blockMax0, blockMax0, blockMax2, pregTailN);
            Max(blockMax1, blockMax1, blockMax3, pregTailN);
            Max(blockMax0, blockMax0, blockMax1, pregTailN);
            Muls(max0Vreg, max0Vreg, scaleValue, pregTailN);
            Muls(blockMax0, blockMax0, scaleValue, pregTailN);
            Select(max0Vreg, max0Vreg, minVreg, firstBlock);
            Select(blockMax0, blockMax0, minVreg, secondBlock);
            Max(max0Vreg, max0Vreg, blockMax0, pregTailN);
            Max(max0Vreg, max0Vreg, minVreg, pregTailN);
        } else {
            // ---- Pass 1: scale, mask, store back, per-query max ----
            Duplicate(max0Vreg, MIN_VALUE);
            Duplicate(max1Vreg, MIN_VALUE);
            Duplicate(max2Vreg, MIN_VALUE);
            Duplicate(max3Vreg, MIN_VALUE);
            for (uint32_t i = 0; i < m / 4U; ++i) {
                __ubuf__ float* row0 = sUb + i * sPitch * 4U;
                LoadAlign(src0Vreg, row0);
                LoadAlign(src1Vreg, row0 + sPitch);
                LoadAlign(src2Vreg, row0 + 2U * sPitch);
                LoadAlign(src3Vreg, row0 + 3U * sPitch);
                if constexpr (Masked) {
                    // Keep four mask dependency chains independent so loads and
                    // predicate generation overlap across the four score vectors.
                    LoadAlign<int32_t, LoadDist::DIST_BRC_B32>(mask0, maskUb + i * 4U + 0U);
                    LoadAlign<int32_t, LoadDist::DIST_BRC_B32>(mask1, maskUb + i * 4U + 1U);
                    LoadAlign<int32_t, LoadDist::DIST_BRC_B32>(mask2, maskUb + i * 4U + 2U);
                    LoadAlign<int32_t, LoadDist::DIST_BRC_B32>(mask3, maskUb + i * 4U + 3U);
                    And(mask0, mask0, slotBitVreg, fullInt);
                    And(mask1, mask1, slotBitVreg, fullInt);
                    And(mask2, mask2, slotBitVreg, fullInt);
                    And(mask3, mask3, slotBitVreg, fullInt);
                    Compares<int32_t, AscendC::CMPMODE::NE>(vis0, mask0, 0, fullInt);
                    Compares<int32_t, AscendC::CMPMODE::NE>(vis1, mask1, 0, fullInt);
                    Compares<int32_t, AscendC::CMPMODE::NE>(vis2, mask2, 0, fullInt);
                    Compares<int32_t, AscendC::CMPMODE::NE>(vis3, mask3, 0, fullInt);
                    Muls(src0Vreg, src0Vreg, scaleValue, pregTailN);
                    Muls(src1Vreg, src1Vreg, scaleValue, pregTailN);
                    Muls(src2Vreg, src2Vreg, scaleValue, pregTailN);
                    Muls(src3Vreg, src3Vreg, scaleValue, pregTailN);
                    Select(src0Vreg, src0Vreg, minVreg, vis0);
                    Select(src1Vreg, src1Vreg, minVreg, vis1);
                    Select(src2Vreg, src2Vreg, minVreg, vis2);
                    Select(src3Vreg, src3Vreg, minVreg, vis3);
                } else {
                    Muls(src0Vreg, src0Vreg, scaleValue, pregTailN);
                    Muls(src1Vreg, src1Vreg, scaleValue, pregTailN);
                    Muls(src2Vreg, src2Vreg, scaleValue, pregTailN);
                    Muls(src3Vreg, src3Vreg, scaleValue, pregTailN);
                }
                StoreAlign(row0, src0Vreg, pregTailN);
                StoreAlign(row0 + sPitch, src1Vreg, pregTailN);
                StoreAlign(row0 + 2U * sPitch, src2Vreg, pregTailN);
                StoreAlign(row0 + 3U * sPitch, src3Vreg, pregTailN);
                Max(max0Vreg, max0Vreg, src0Vreg, pregTailN);
                Max(max1Vreg, max1Vreg, src1Vreg, pregTailN);
                Max(max2Vreg, max2Vreg, src2Vreg, pregTailN);
                Max(max3Vreg, max3Vreg, src3Vreg, pregTailN);
            }
            for (uint32_t i = 0; i < m % 4U; ++i) {
                __ubuf__ float* row = sUb + (m / 4U) * sPitch * 4U + i * sPitch;
                LoadAlign(src4Vreg, row);
                if constexpr (Masked) {
                    LoadAlign<int32_t, LoadDist::DIST_BRC_B32>(wordVreg, maskUb + (m / 4U) * 4U + i);
                    And(wordVreg, wordVreg, slotBitVreg, fullInt);
                    Compares<int32_t, AscendC::CMPMODE::NE>(visPreg, wordVreg, 0, fullInt);
                    Muls(src4Vreg, src4Vreg, scaleValue, pregTailN);
                    Select(src4Vreg, src4Vreg, minVreg, visPreg);
                } else {
                    Muls(src4Vreg, src4Vreg, scaleValue, pregTailN);
                }
                StoreAlign(row, src4Vreg, pregTailN);
                Max(max0Vreg, max0Vreg, src4Vreg, pregTailN);
            }
            // The probability pass reloads the scores stored by the max pass.
            LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
            Max(max0Vreg, max0Vreg, max2Vreg, pregTailN);
            Max(max1Vreg, max1Vreg, max3Vreg, pregTailN);
            Max(max0Vreg, max0Vreg, max1Vreg, pregTailN);
        }

        // ---- Merge with the running state; dm = exp(gm - hm) ----
        if constexpr (IsFirstKvSTile) {
            StoreAlign(gmUb, max0Vreg, pregFull);
            hmVreg = max0Vreg;
        } else {
            LoadAlign(gmVreg, gmUb);
            Max(hmVreg, max0Vreg, gmVreg, pregFull);
            FusedExpSub(dmVreg, gmVreg, hmVreg, pregFull);
            StoreAlign(gmUb, hmVreg, pregFull);
            StoreAlign(dmUb, dmVreg, pregFull);
        }
        // Rows with no visible token yet keep gm == MIN_VALUE; substituting a
        // huge finite max makes their exp underflow to 0 in pass 2 (gmUb
        // itself stays MIN_VALUE for FixEmptyRows).
        if constexpr (!UniformBlocks) {
            Compare<float, AscendC::CMPMODE::EQ>(pregEmpty, hmVreg, minVreg, pregFull);
            Select(hmVreg, hugeVreg, hmVreg, pregEmpty);
        }

        // Subtract the unshifted max before scaling P. Shifting a large max
        // by ln(448) loses FP32 bits and biases the P/gl normalization.
        Duplicate(sum0Vreg, 0.0f);
        Duplicate(sum1Vreg, 0.0f);
        Duplicate(sum2Vreg, 0.0f);
        Duplicate(sum3Vreg, 0.0f);
        RegTensor<ElementOutput> p0, p1, p2, p3;
        RegTensor<uint8_t> gatherIndex;
        MaskReg allBytes = CreateMask<uint8_t, MaskPattern::ALL>();
        LoadAlign(gatherIndex, gatherUb);
        const uint32_t quarterSize = mRound / 4U;
        const uint32_t stripeStride = quarterSize + 1U;
        __ubuf__ ElementOutput* pStore = pUb;
        uint32_t firstSize = m % quarterSize;
        if constexpr (MTileNum == 4U)
            firstSize = quarterSize;
        if constexpr (FullTile) {
            // Interleave two adjacent KV rows while keeping each stripe's sum in FP32 order.
            RegTensor<ElementOutput> q0, q1, q2, q3;
            auto* quarter0 = sUb;
            auto* quarter1 = sUb + 64U * 64U;
            auto* quarter2 = sUb + 128U * 64U;
            auto* quarter3 = sUb + 192U * 64U;
            if constexpr (EnableUniformMasks && UniformBlocks) {
                uint32_t half = 32;
                auto lower = UpdateMask<float>(half);
                MaskReg upper;
                Not(upper, lower, pregFull);
                auto* pQuarter0 = pUb;
                auto* pQuarter1 = pUb + 2U * 65U * 32U;
                auto* pQuarter2 = pUb + 4U * 65U * 32U;
                auto* pQuarter3 = pUb + 6U * 65U * 32U;
                for (uint32_t i = 0; i < 64U; i += 2U) {
                    CastProbabilityPair<RegLayout::ZERO, true>(p0, q0, quarter0, hmVreg, sum0Vreg, pregTailN,
                                                               firstBlock, scaleValue);
                    StoreProbabilityHalves(pQuarter0, p0, lower, upper);
                    StoreProbabilityHalves(pQuarter0, q0, lower, upper);
                    CastProbabilityPair<RegLayout::ZERO, true>(p1, q1, quarter1, hmVreg, sum1Vreg, pregTailN,
                                                               firstBlock, scaleValue);
                    StoreProbabilityHalves(pQuarter1, p1, lower, upper);
                    StoreProbabilityHalves(pQuarter1, q1, lower, upper);
                    CastProbabilityPair<RegLayout::ZERO, true>(p2, q2, quarter2, hmVreg, sum2Vreg, pregTailN,
                                                               secondBlock, scaleValue);
                    StoreProbabilityHalves(pQuarter2, p2, lower, upper);
                    StoreProbabilityHalves(pQuarter2, q2, lower, upper);
                    CastProbabilityPair<RegLayout::ZERO, true>(p3, q3, quarter3, hmVreg, sum3Vreg, pregTailN,
                                                               secondBlock, scaleValue);
                    StoreProbabilityHalves(pQuarter3, p3, lower, upper);
                    StoreProbabilityHalves(pQuarter3, q3, lower, upper);
                }
            } else {
                for (uint32_t i = 0; i < 64U; i += 2U) {
                    CastProbabilityPair<RegLayout::ZERO, UniformBlocks>(p0, q0, quarter0, hmVreg, sum0Vreg, pregTailN,
                                                                        firstBlock, scaleValue);
                    CastProbabilityPair<RegLayout::ONE, UniformBlocks>(p1, q1, quarter1, hmVreg, sum1Vreg, pregTailN,
                                                                       firstBlock, scaleValue);
                    CastProbabilityPair<RegLayout::TWO, UniformBlocks>(p2, q2, quarter2, hmVreg, sum2Vreg, pregTailN,
                                                                       secondBlock, scaleValue);
                    CastProbabilityPair<RegLayout::THREE, UniformBlocks>(p3, q3, quarter3, hmVreg, sum3Vreg, pregTailN,
                                                                         secondBlock, scaleValue);
                    StoreProbabilityStripe(pStore, p0, p1, p2, p3, gatherIndex, allBytes);
                    StoreProbabilityStripe(pStore, q0, q1, q2, q3, gatherIndex, allBytes);
                }
            }
        } else {
            constexpr uint32_t firstQuarters = MTileNum < 4U ? MTileNum + 1U : 4U;
            const uint32_t stripe = quarterSize * sPitch;
            for (uint32_t i = 0; i < firstSize; ++i) {
                PackPartialProbability<firstQuarters>(pStore, sUb + i * sPitch, stripe, stripeStride, hmVreg, sum0Vreg,
                                                      sum1Vreg, sum2Vreg, sum3Vreg, gatherIndex, pregTailN, allBytes);
            }
            if constexpr (MTileNum < 4U) {
                for (uint32_t i = firstSize; i < quarterSize; ++i) {
                    PackPartialProbability<MTileNum>(pStore, sUb + i * sPitch, stripe, stripeStride, hmVreg, sum0Vreg,
                                                     sum1Vreg, sum2Vreg, sum3Vreg, gatherIndex, pregTailN, allBytes);
                }
            }
        }
        Add(sum0Vreg, sum0Vreg, sum2Vreg, pregFull);
        Add(sum1Vreg, sum1Vreg, sum3Vreg, pregFull);
        Add(sum0Vreg, sum0Vreg, sum1Vreg, pregFull);
        if constexpr (UniformBlocks) {
            Muls(sum0Vreg, sum0Vreg, 1.0f / MAX_VALUE_FP8, pregFull);
        }
        // Merge the unscaled tile sum into the running denominator.
        if constexpr (IsFirstKvSTile) {
            StoreAlign(glUb, sum0Vreg, pregFull);
        } else {
            // RescaleO reads dmUb later. This VF still has the same FP32 dm in a register.
            LoadAlign(glVreg, glUb);
            Mul(glVreg, glVreg, dmVreg, pregFull);
            Add(glVreg, glVreg, sum0Vreg, pregFull);
            StoreAlign(glUb, glVreg, pregFull);
        }
    }

    static __simd_vf__ inline void FixEmptyRowsVf(__ubuf__ float* gmUb, __ubuf__ float* glUb, uint16_t m,
                                                  float emptyRowMax)
    {
        using namespace AscendC::Reg;
        RegTensor<float> gmVreg;
        RegTensor<float> glVreg;
        RegTensor<float> minVreg;
        RegTensor<float> emptyMaxVreg;
        RegTensor<float> oneVreg;
        MaskReg pregEmpty;
        uint32_t rowCount = m;
        MaskReg pregRows = UpdateMask<float>(rowCount);
        Duplicate(minVreg, MIN_VALUE);
        Duplicate(emptyMaxVreg, emptyRowMax);
        Duplicate(oneVreg, 1.0F);
        LoadAlign(gmVreg, gmUb);
        Compare<float, AscendC::CMPMODE::EQ>(pregEmpty, gmVreg, emptyMaxVreg, pregRows);
        LoadAlign(glVreg, glUb);
        Select(glVreg, oneVreg, glVreg, pregEmpty);
        StoreAlign(glUb, glVreg, pregRows);
        // Restore the plain MIN_VALUE row max so LSE matches the empty-row
        // convention (log(1) + MIN_VALUE) used by WriteEmptyOutput.
        Select(gmVreg, minVreg, gmVreg, pregEmpty);
        StoreAlign(gmUb, gmVreg, pregRows);
    }

private:
    float scaleValue;
    AscendC::LocalTensor<float> lsUbTensor[UB_S_P_BUF_STAGES];
    AscendC::LocalTensor<ElementOutput> lpUbTensor[UB_S_P_BUF_STAGES];
    AscendC::LocalTensor<uint8_t> gatherPIdxUbTensor;
    AscendC::LocalTensor<float> lmUbTensor;
    AscendC::LocalTensor<float> gmUbTensor;
    AscendC::LocalTensor<float> dmUbTensor[UB_DM_BUF_MAX_STAGES];
    AscendC::LocalTensor<float> llUbTensor;
    AscendC::LocalTensor<float> glUbTensor;
    AscendC::LocalTensor<int32_t> exactMaskUbTensor[2];
    AscendC::LocalTensor<float> partialMaxUbTensor;
    AscendC::GlobalTensor<int32_t> gExactMask_;
    uint32_t slotParam_ = 1;
    uint32_t exactMaskStage_ = 0;
    bool maskSummaryPending_ = false;
    bool checkMasksForTask_ = false;
    bool exactMaskEnabled_ = false;
    uint32_t subBlockIdx_;
    uint32_t sPitch_ = FLOAT_VECTOR_SIZE;
};

} // namespace NpuArch::Epilogue::Block

#endif // GBSA_BLOCK_EPILOGUE_ONLINE_SOFTMAX_ARCH35_REG_HIGH_PREC_DN_UNION_FP8_HPP
