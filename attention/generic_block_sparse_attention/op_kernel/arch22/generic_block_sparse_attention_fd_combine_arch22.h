/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GENERIC_BLOCK_SPARSE_ATTENTION_FD_COMBINE_ARCH22_H
#define GENERIC_BLOCK_SPARSE_ATTENTION_FD_COMBINE_ARCH22_H

#include <cstdint>
#include <limits>
#include <type_traits>
#include "kernel_operator.h"
#include "../generic_block_sparse_attention_fd_utils.h"
#include "gbsa_arch22_layout_utils.hpp"

namespace GbsaKernelArch22 {

template <class ElementO, class Resource, bool OUTPUT_LSE, bool IS_UNION = false>
class GenericBlockSparseAttentionFdCombineArch22 {
public:
    static constexpr uint32_t MAX_SPLIT_NUM = GbsaSchedule::LEGACY_MAX_AIC_CORES;
    static constexpr uint32_t MAX_ROW_TILE = 16U;
    static constexpr uint32_t FLOATS_PER_BLOCK = 8U;
    static constexpr uint32_t PARTIAL_O_ALIGN_ELEMS = 16U;
    static constexpr uint32_t CMP_ALIGN_FLOATS = 64U;
    static constexpr uint32_t MAX_HEAD_DIM = 256U;
    static constexpr uint32_t MAX_LSE_ELEMS = MAX_SPLIT_NUM * MAX_ROW_TILE;
    static constexpr uint32_t MAX_O_TILE_ELEMS = MAX_ROW_TILE * MAX_HEAD_DIM;
    static constexpr uint32_t PING_PONG_STAGES = 2U;
    static constexpr uint32_t STAGE_ELEMS = 16384U;
    static constexpr uint32_t STAGE_BYTES = STAGE_ELEMS * sizeof(float);
    static constexpr uint32_t BYTES_PER_KIB = 1024U;
    // Arch22 (dav_c220) has 192 KiB hardware UB; static layout below stays within 159 KiB.
    static constexpr uint32_t ARCH22_UB_BYTES = 192U * BYTES_PER_KIB;
    static constexpr uint32_t SUB_BLOCKS_PER_CORE = 2U;
    static constexpr uint32_t LAYOUT_TND = 0U;
    static constexpr uint32_t LAYOUT_BNSD = 2U;
    static constexpr uint8_t DEFAULT_REPEAT_STRIDE = 8U;
    static constexpr float EMPTY_LSE = -3.402823466e+38F;
    // EVENT_ID0/1 synchronize the two partial-O ping-pong stages; STATS_EVENT handles LSE, output, and tile reuse.
    static constexpr auto STATS_EVENT = EVENT_ID2;

    // Static 32B-aligned UB layout: ~30.5 KiB metadata/accumulators + 2 x 64 KiB ping-pong stages = 158.5 KiB.
    static constexpr uint32_t LSE_OFFSET = 0U;
    static constexpr uint32_t WEIGHT_OFFSET = LSE_OFFSET + MAX_LSE_ELEMS * sizeof(float);
    static constexpr uint32_t BROADCAST_OFFSET = WEIGHT_OFFSET + MAX_LSE_ELEMS * sizeof(float);
    static constexpr uint32_t LSE_MAX_OFFSET = BROADCAST_OFFSET + MAX_ROW_TILE * FLOATS_PER_BLOCK * sizeof(float);
    static constexpr uint32_t INV_SUM_OFFSET = LSE_MAX_OFFSET + CMP_ALIGN_FLOATS * sizeof(float);
    static constexpr uint32_t GLOBAL_LSE_OFFSET = INV_SUM_OFFSET + CMP_ALIGN_FLOATS * sizeof(float);
    static constexpr uint32_t ZERO_OFFSET = GLOBAL_LSE_OFFSET + CMP_ALIGN_FLOATS * sizeof(float);
    static constexpr uint32_t ONE_OFFSET = ZERO_OFFSET + CMP_ALIGN_FLOATS * sizeof(float);
    static constexpr uint32_t EMPTY_OFFSET = ONE_OFFSET + CMP_ALIGN_FLOATS * sizeof(float);
    static constexpr uint32_t O_ACC_OFFSET = EMPTY_OFFSET + CMP_ALIGN_FLOATS * sizeof(float);
    static constexpr uint32_t O_OUT_OFFSET = O_ACC_OFFSET + MAX_O_TILE_ELEMS * sizeof(float);
    static constexpr uint32_t STAGE0_OFFSET = O_OUT_OFFSET + MAX_O_TILE_ELEMS * sizeof(ElementO);

    __aicore__ inline explicit GenericBlockSparseAttentionFdCombineArch22(Resource&) {}

    // Unified per-section entry point consuming (records, combineTaskNum) directly from an L2Section.
    template <class CuSeqTensor, class SeqUsedTensor, class RecordPtr>
    __aicore__ inline void Run(RecordPtr records, uint32_t combineTaskNum,
                               const GenericBlockSparseAttn::GenericBlockSparseAttentionTilingData* tilingData,
                               AscendC::GlobalTensor<float>& gPartialLse, AscendC::GlobalTensor<float>& gPartialO,
                               AscendC::GlobalTensor<ElementO>& gO, AscendC::GlobalTensor<float>& gLse,
                               CuSeqTensor& gCuSeqLengths, SeqUsedTensor& gSeqUsedQ, bool hasSeqUsedQ)
    {
        const uint32_t subBlockNum = AscendC::GetSubBlockNum();
        const uint32_t blockNum = AscendC::GetBlockNum();
        const uint32_t groupSize = tilingData->groupSize;
        const uint32_t unitTokens = IS_UNION ? tilingData->blockShapeX : 1U;
        const uint32_t partialRows = IS_UNION ? groupSize * unitTokens : groupSize;
        const uint32_t aivIdx = AscendC::GetBlockIdx();
        const uint32_t aivNum = blockNum * subBlockNum;
        const uint32_t maxRowSplit = partialRows == 1U ? 0U : partialRows / subBlockNum;
        const uint32_t maxSub0Rows = maxRowSplit;
        const uint32_t maxSub1Rows = partialRows - maxRowSplit;
        const uint32_t totalRows = combineTaskNum * partialRows;
        const uint32_t rowTile = Min(MAX_ROW_TILE, Max(1U, CeilDiv(totalRows, aivNum)));
        const uint32_t sub0Tiles = CeilDiv(maxSub0Rows, rowTile);
        const uint32_t sub1Tiles = CeilDiv(maxSub1Rows, rowTile);
        const uint32_t tilesPerTask = sub0Tiles + sub1Tiles;
        const uint32_t workCount = combineTaskNum * tilesPerTask;
        if (aivIdx >= workCount) {
            return;
        }

        AscendC::SetAtomicNone();
        AscendC::SetMaskNorm();
        AscendC::SetVectorMask<int8_t>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));

        AscendC::Duplicate(Ub<float>(ZERO_OFFSET), 0.0f, CMP_ALIGN_FLOATS);
        AscendC::Duplicate(Ub<float>(ONE_OFFSET), 1.0f, CMP_ALIGN_FLOATS);
        AscendC::Duplicate(Ub<float>(EMPTY_OFFSET), EMPTY_LSE, CMP_ALIGN_FLOATS);
        AscendC::PipeBarrier<PIPE_V>();

        const uint32_t headDim = tilingData->embeddingSize;
        const uint32_t partialOStride = RoundUp(headDim, PARTIAL_O_ALIGN_ELEMS);
        const uint32_t lseSubStride = tilingData->fdLseSubStride;
        const uint32_t lsePartialStride = SUB_BLOCKS_PER_CORE * lseSubStride;
        const uint64_t outputHeadStride =
            tilingData->qLayout == LAYOUT_BNSD ? static_cast<uint64_t>(tilingData->qSeqCapacity) * headDim : headDim;
        const uint64_t lseHeadStride = tilingData->qLayout == LAYOUT_TND ? 1U : tilingData->qSeqCapacity;
        const bool unionContiguousTnd = IS_UNION && tilingData->qLayout == LAYOUT_TND && tilingData->kvHeads == 1U;

        for (uint32_t work = aivIdx; work < workCount; work += aivNum) {
            const bool hasNext = (work + aivNum) < workCount;
            const uint32_t combineTask = work / tilesPerTask;
            const uint32_t tileInTask = work % tilesPerTask;
            const uint32_t sourceSubBlock = tileInTask < sub0Tiles ? 0U : 1U;
            const uint32_t tileInSubBlock = sourceSubBlock == 0U ? tileInTask : tileInTask - sub0Tiles;
            const uint32_t sourceLocalRow = tileInSubBlock * rowTile;

            const auto& schedule = records[combineTask];
            const uint32_t baseTask = static_cast<uint32_t>(schedule.baseTask);
            const uint32_t splitCount = static_cast<uint32_t>(schedule.partialCount);
            const uint32_t firstPartialTask = static_cast<uint32_t>(schedule.partialStart);

            uint32_t qStorageToken = 0U;
            uint32_t qTokenInBatch = 0U;
            uint32_t batchIdx = 0U;
            uint32_t kvHead = 0U;
            uint32_t validRows = partialRows;
            if constexpr (IS_UNION) {
                DecodeUnionTaskStorage(baseTask, tilingData->kvHeads, tilingData->batch, unitTokens, groupSize,
                                       gCuSeqLengths, gSeqUsedQ, hasSeqUsedQ, qStorageToken, qTokenInBatch, batchIdx,
                                       kvHead, validRows);
            }
            const uint32_t rowSplit = validRows == 1U ? 0U : validRows / subBlockNum;
            const uint32_t sourceRows = sourceSubBlock == 0U ? rowSplit : validRows - rowSplit;
            if constexpr (IS_UNION) {
                // A short final Union Q-unit can leave upper tiles in either sub-block empty.
                if (sourceLocalRow >= sourceRows) {
                    continue;
                }
            }
            const uint32_t rowCount = Min(rowTile, sourceRows - sourceLocalRow);
            const uint32_t groupRowStart = (sourceSubBlock == 0U ? 0U : rowSplit) + sourceLocalRow;
            const uint32_t rowCountAlign = RoundUp(rowCount, FLOATS_PER_BLOCK);

            // Issue partial LSE load and prefetch partial-O stage 0 so MTE2 overlaps PrepareWeights and scalar decode.
            LoadLse(gPartialLse, firstPartialTask, splitCount, sourceSubBlock, sourceLocalRow, rowCount, rowCountAlign,
                    lseSubStride, lsePartialStride);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(STATS_EVENT);

            const uint32_t splitElems = rowCount * partialOStride;
            const uint32_t srcGapBytes = (partialRows - rowCount) * partialOStride * sizeof(float);
            const uint32_t stageSplits =
                splitCount * splitElems <= STAGE_ELEMS / PING_PONG_STAGES ?
                    splitCount :
                    Min(STAGE_ELEMS / splitElems, Max(PING_PONG_STAGES, CeilDiv(splitCount, PING_PONG_STAGES)));
            LoadPartialOGroup(0U, gPartialO, firstPartialTask, groupRowStart, rowCount, partialRows, partialOStride,
                              stageSplits, srcGapBytes);

            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(STATS_EVENT);
            PrepareWeights(splitCount, rowCountAlign);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(STATS_EVENT);

            uint64_t baseOutputOffset = 0U;
            uint64_t lseOutputOffset = 0U;
            bool decoded = true;
            if constexpr (!IS_UNION) {
                decoded =
                    GbsaFd::DecodeTaskStorage(baseTask, tilingData->kvHeads, tilingData->batch, gCuSeqLengths,
                                              gSeqUsedQ, hasSeqUsedQ, qStorageToken, qTokenInBatch, batchIdx, kvHead);
                const uint32_t outputHead = kvHead * groupSize + groupRowStart;
                baseOutputOffset = TensorOffset(tilingData->qLayout, batchIdx, qTokenInBatch, qStorageToken, outputHead,
                                                tilingData->numHeads, headDim, tilingData->qSeqCapacity);
                if constexpr (OUTPUT_LSE) {
                    lseOutputOffset = LseOffset(tilingData->qLayout, batchIdx, qTokenInBatch, qStorageToken, outputHead,
                                                tilingData->numHeads, tilingData->qSeqCapacity);
                }
            }
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(STATS_EVENT);
            if constexpr (!IS_UNION) {
                if (__builtin_expect(!decoded, 0)) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0U);
                    if (hasNext) {
                        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(STATS_EVENT);
                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(STATS_EVENT);
                    }
                    continue;
                }
            }

            // Zero full padded tile [0, partialOStride) so non-16-aligned tail columns stay 0.0f before Cast.
            const auto oAccUb = Ub<float>(O_ACC_OFFSET);
            const auto weightUb = Ub<float>(WEIGHT_OFFSET);
            AscendC::Duplicate(oAccUb, 0.0f, splitElems);
            AscendC::PipeBarrier<PIPE_V>();

            AscendC::SetMaskCount();
            AscendC::SetVectorMask<float, AscendC::MaskMode::COUNTER>(0U, headDim);
            const AscendC::UnaryRepeatParams unitParams(1U, 1U, DEFAULT_REPEAT_STRIDE, DEFAULT_REPEAT_STRIDE);

            // Accumulate weighted partial outputs across ping-pong stages.
            uint32_t slot = 0U;
            uint32_t batchEnd = stageSplits;
            uint32_t stageBase = 0U;
            for (uint32_t split = 0U; split < splitCount; ++split) {
                if (stageBase == 0U) {
                    if (batchEnd < splitCount) {
                        if (split != 0U) {
                            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(slot ^ 1U);
                        }
                        LoadPartialOGroup(slot ^ 1U, gPartialO, firstPartialTask + batchEnd, groupRowStart, rowCount,
                                          partialRows, partialOStride, Min(stageSplits, splitCount - batchEnd),
                                          srcGapBytes);
                    }
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(slot);
                }
                const auto stageBuf = Ub<float>(STAGE0_OFFSET + slot * STAGE_BYTES);
                const uint32_t weightBase = split * rowCountAlign;
                for (uint32_t row = 0U; row < rowCount; ++row) {
                    const float weight = weightUb.GetValue(weightBase + row);
                    const uint32_t rowOff = row * partialOStride;
                    AscendC::Axpy<float, float, false>(oAccUb[rowOff], stageBuf[stageBase + rowOff], weight,
                                                       uint64_t{0}, 1U, unitParams);
                }
                AscendC::PipeBarrier<PIPE_V>();
                stageBase += splitElems;
                if (split + 1U == batchEnd) {
                    if (batchEnd + stageSplits < splitCount) {
                        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(slot);
                    }
                    slot ^= 1U;
                    batchEnd = Min(splitCount, batchEnd + stageSplits);
                    stageBase = 0U;
                }
            }

            const auto invSumUb = Ub<float>(INV_SUM_OFFSET);
            for (uint32_t row = 0U; row < rowCount; ++row) {
                const float invSum = invSumUb.GetValue(row);
                const uint32_t rowOff = row * partialOStride;
                AscendC::Muls<float, false>(oAccUb[rowOff], oAccUb[rowOff], invSum, uint64_t{0}, 1U, unitParams);
            }
            AscendC::ResetMask();
            AscendC::SetMaskNorm();
            AscendC::PipeBarrier<PIPE_V>();

            const auto oOutUb = Ub<ElementO>(O_OUT_OFFSET);
            if constexpr (std::is_same<ElementO, bfloat16_t>::value) {
                AscendC::Cast(oOutUb, oAccUb, AscendC::RoundMode::CAST_RINT, splitElems);
            } else {
                AscendC::Cast(oOutUb, oAccUb, AscendC::RoundMode::CAST_NONE, splitElems);
            }
            if constexpr (OUTPUT_LSE) {
                const bool needBrcbLse = IS_UNION ? !unionContiguousTnd : (lseHeadStride != 1U);
                if (needBrcbLse) {
                    AscendC::Brcb(Ub<uint32_t>(BROADCAST_OFFSET), Ub<uint32_t>(GLOBAL_LSE_OFFSET),
                                  CeilDiv(rowCount, FLOATS_PER_BLOCK),
                                  AscendC::BrcbRepeatParams(1U, DEFAULT_REPEAT_STRIDE));
                }
            }
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(STATS_EVENT);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(STATS_EVENT);

            if constexpr (IS_UNION) {
                StoreUnionOutputs(gO, gLse, tilingData, batchIdx, qStorageToken, qTokenInBatch, kvHead, groupRowStart,
                                  rowCount, groupSize, headDim, partialOStride, outputHeadStride, lseHeadStride,
                                  unionContiguousTnd);
            } else {
                StoreOutputs(gO, gLse, baseOutputOffset, lseOutputOffset, rowCount, headDim, partialOStride,
                             outputHeadStride, lseHeadStride);
            }

            if (hasNext) {
                // Release lseUb/stages to next tile's MTE2 before draining MTE3, overlapping next MTE2 with this MTE3.
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(STATS_EVENT);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(STATS_EVENT);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(STATS_EVENT);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(STATS_EVENT);
            }
        }
        // Drain final tile MTE3 stores and all vector/DMA pipes before returning to kernel or next section.
        AscendC::PipeBarrier<PIPE_ALL>();
    }

private:
    // Both Arch::Resource<AtlasA2> and Int8StaticResource reserve UB from byte 0; slice UB directly by static offset.
    template <typename T>
    __aicore__ inline static AscendC::LocalTensor<T> Ub(uint32_t byteOffset)
    {
        return AscendC::LocalTensor<uint8_t>(AscendC::TPosition::VECCALC, byteOffset, ARCH22_UB_BYTES - byteOffset)
            .template ReinterpretCast<T>();
    }

    __aicore__ inline void LoadLse(AscendC::GlobalTensor<float>& gPartialLse, uint32_t firstPartialTask,
                                   uint32_t splitCount, uint32_t sourceSubBlock, uint32_t sourceLocalRow,
                                   uint32_t rowCount, uint32_t rowCountAlign, uint32_t lseSubStride,
                                   uint32_t lsePartialStride) const
    {
        const uint64_t lseOffset = static_cast<uint64_t>(firstPartialTask) * lsePartialStride +
                                   static_cast<uint64_t>(sourceSubBlock) * lseSubStride + sourceLocalRow;
        const uint32_t srcGapBytes = (lsePartialStride - rowCount) * sizeof(float);
        const bool needPad = rowCount < rowCountAlign;
        AscendC::DataCopyPad(Ub<float>(LSE_OFFSET), gPartialLse[lseOffset],
                             AscendC::DataCopyExtParams(static_cast<uint16_t>(splitCount), rowCount * sizeof(float),
                                                        srcGapBytes, 0U, 0U),
                             AscendC::DataCopyPadExtParams<float>(
                                 needPad, 0U, static_cast<uint8_t>(rowCountAlign - rowCount), EMPTY_LSE));
    }

    __aicore__ inline void LoadPartialOGroup(uint32_t slot, AscendC::GlobalTensor<float>& gPartialO,
                                             uint32_t firstPartialTask, uint32_t groupRowStart, uint32_t rowCount,
                                             uint32_t groupSize, uint32_t partialOStride, uint32_t splitBatchCount,
                                             uint32_t srcGapBytes) const
    {
        const uint64_t partialOOffset =
            (static_cast<uint64_t>(firstPartialTask) * groupSize + groupRowStart) * partialOStride;
        const uint32_t blockLenBytes = rowCount * partialOStride * sizeof(float);
        AscendC::DataCopyPad(
            Ub<float>(STAGE0_OFFSET + slot * STAGE_BYTES), gPartialO[partialOOffset],
            AscendC::DataCopyExtParams(static_cast<uint16_t>(splitBatchCount), blockLenBytes, srcGapBytes, 0U, 0U),
            AscendC::DataCopyPadExtParams<float>(false, 0U, 0U, 0.0f));
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(slot);
    }

    __aicore__ inline void PrepareWeights(uint32_t splitCount, uint32_t stride) const
    {
        const uint32_t totalElems = splitCount * stride;
        const auto lseUb = Ub<float>(LSE_OFFSET);
        const auto weightUb = Ub<float>(WEIGHT_OFFSET);
        const auto lseMaxUb = Ub<float>(LSE_MAX_OFFSET);
        const auto invSumUb = Ub<float>(INV_SUM_OFFSET);
        const auto zeroUb = Ub<float>(ZERO_OFFSET);
        const auto oneUb = Ub<float>(ONE_OFFSET);
        const auto emptyUb = Ub<float>(EMPTY_OFFSET);
        const AscendC::BinaryRepeatParams unitBinParams(1U, 1U, 1U, DEFAULT_REPEAT_STRIDE, DEFAULT_REPEAT_STRIDE,
                                                        DEFAULT_REPEAT_STRIDE);

        // Tree-reduce per-row max LSE across splits into weightUb[0..stride).
        AscendC::Adds(weightUb, lseUb, 0.0f, totalElems);
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t active = splitCount; active > 1U;) {
            const uint32_t half = active >> 1U;
            const uint32_t rem = active - half;
            AscendC::Max(weightUb, weightUb, weightUb[rem * stride], half * stride);
            AscendC::PipeBarrier<PIPE_V>();
            active = rem;
        }

        // Record row validity (lseMax > EMPTY_LSE) in CMPMASK SPR; all-empty rows use lseMax = 0 so exp(EMPTY_LSE) = 0.
        AscendC::Compare<float, false>(weightUb, emptyUb, AscendC::CMPMODE::GT, uint64_t{CMP_ALIGN_FLOATS},
                                       unitBinParams);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Select<float, AscendC::SELMODE::VSEL_CMPMASK_SPR>(lseMaxUb, weightUb, zeroUb, 1U, unitBinParams);
        AscendC::PipeBarrier<PIPE_V>();

        // Single-instruction broadcast subtract followed by single-pass Exp -> weightUb[0..totalElems).
        const uint8_t rowStrideBlocks = static_cast<uint8_t>(stride / FLOATS_PER_BLOCK);
        AscendC::Sub(weightUb, lseUb, lseMaxUb, stride, static_cast<uint8_t>(splitCount),
                     AscendC::BinaryRepeatParams(1U, 1U, 1U, rowStrideBlocks, rowStrideBlocks, 0U));
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Exp(weightUb, weightUb, totalElems);
        AscendC::PipeBarrier<PIPE_V>();

        // Tree-reduce weight sum reusing dead lseUb as scratch -> lseUb[0..stride).
        AscendC::Adds(lseUb, weightUb, 0.0f, totalElems);
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t active = splitCount; active > 1U;) {
            const uint32_t half = active >> 1U;
            const uint32_t rem = active - half;
            AscendC::Add(lseUb, lseUb, lseUb[rem * stride], half * stride);
            AscendC::PipeBarrier<PIPE_V>();
            active = rem;
        }

        // Guard all-empty rows (safeSum = rowValid ? lseSum : 1.0f) reusing CMPMASK SPR, then compute 1 / safeSum.
        AscendC::Select<float, AscendC::SELMODE::VSEL_CMPMASK_SPR>(lseUb, lseUb, oneUb, 1U, unitBinParams);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Div(invSumUb, oneUb, lseUb, stride);

        if constexpr (OUTPUT_LSE) {
            const auto globalLseUb = Ub<float>(GLOBAL_LSE_OFFSET);
            AscendC::Ln(globalLseUb, lseUb, stride);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(globalLseUb, globalLseUb, lseMaxUb, stride);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Select<float, AscendC::SELMODE::VSEL_CMPMASK_SPR>(globalLseUb, globalLseUb, emptyUb, 1U,
                                                                       unitBinParams);
        }
        AscendC::PipeBarrier<PIPE_V>();
    }

    template <class CuSeqTensor, class SeqUsedTensor>
    __aicore__ inline static void DecodeUnionTaskStorage(uint32_t baseTask, uint32_t kvHeads, uint32_t batch,
                                                         uint32_t unitTokens, uint32_t groupSize,
                                                         CuSeqTensor& gCuSeqLengths, SeqUsedTensor& gSeqUsedQ,
                                                         bool hasSeqUsedQ, uint32_t& qStorageToken,
                                                         uint32_t& qTokenInBatch, uint32_t& batchIdx,
                                                         uint32_t& kvHeadIdx, uint32_t& validRows)
    {
        const uint32_t qUnit = baseTask / kvHeads;
        kvHeadIdx = baseTask % kvHeads;
        uint32_t unitPrefix = 0U;
        for (uint32_t b = 0U; b < batch; ++b) {
            const uint32_t storageStart = static_cast<uint32_t>(gCuSeqLengths.GetValue(b));
            const uint32_t storageEnd = static_cast<uint32_t>(gCuSeqLengths.GetValue(b + 1U));
            const uint32_t storageLen = storageEnd - storageStart;
            const uint32_t actualLen = hasSeqUsedQ ? static_cast<uint32_t>(gSeqUsedQ.GetValue(b)) : storageLen;
            const uint32_t units = CeilDiv(actualLen, unitTokens);
            if (qUnit < unitPrefix + units) {
                batchIdx = b;
                qTokenInBatch = (qUnit - unitPrefix) * unitTokens;
                qStorageToken = storageStart + qTokenInBatch;
                const uint32_t rowsInUnit = Min(unitTokens, actualLen - qTokenInBatch);
                validRows = rowsInUnit * groupSize;
                return;
            }
            unitPrefix += units;
        }
    }

    __aicore__ inline void StoreOutputSpan(AscendC::GlobalTensor<ElementO>& gO, AscendC::GlobalTensor<float>& gLse,
                                           uint64_t baseOutputOffset, uint64_t lseOutputOffset, uint32_t ubRowStart,
                                           uint32_t rowCount, uint32_t headDim, uint32_t partialOStride,
                                           uint64_t outputHeadStride, uint64_t lseHeadStride, bool useBrcbForLse) const
    {
        const auto oOutUb = Ub<ElementO>(O_OUT_OFFSET);
        const uint64_t dstGapBytes64 = (outputHeadStride - headDim) * sizeof(ElementO);
        if (dstGapBytes64 <= static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
            AscendC::DataCopyPad(gO[baseOutputOffset], oOutUb[ubRowStart * partialOStride],
                                 AscendC::DataCopyExtParams(static_cast<uint16_t>(rowCount), headDim * sizeof(ElementO),
                                                            0U, static_cast<uint32_t>(dstGapBytes64), 0U));
        } else {
            for (uint32_t row = 0U; row < rowCount; ++row) {
                AscendC::DataCopyPad(gO[baseOutputOffset + static_cast<uint64_t>(row) * outputHeadStride],
                                     oOutUb[(ubRowStart + row) * partialOStride],
                                     AscendC::DataCopyExtParams(1U, headDim * sizeof(ElementO), 0U, 0U, 0U));
            }
        }

        if constexpr (OUTPUT_LSE) {
            if (!useBrcbForLse) {
                AscendC::DataCopyPad(gLse[lseOutputOffset], Ub<float>(GLOBAL_LSE_OFFSET),
                                     AscendC::DataCopyExtParams(1U, rowCount * sizeof(float), 0U, 0U, 0U));
            } else {
                const auto brcbUb = Ub<float>(BROADCAST_OFFSET);
                const uint64_t lseGapBytes64 = (lseHeadStride - 1U) * sizeof(float);
                if (lseGapBytes64 <= static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
                    AscendC::DataCopyPad(gLse[lseOutputOffset], brcbUb[ubRowStart * FLOATS_PER_BLOCK],
                                         AscendC::DataCopyExtParams(static_cast<uint16_t>(rowCount), sizeof(float), 0U,
                                                                    static_cast<uint32_t>(lseGapBytes64), 0U));
                } else {
                    for (uint32_t row = 0U; row < rowCount; ++row) {
                        AscendC::DataCopyPad(gLse[lseOutputOffset + static_cast<uint64_t>(row) * lseHeadStride],
                                             brcbUb[(ubRowStart + row) * FLOATS_PER_BLOCK],
                                             AscendC::DataCopyExtParams(1U, sizeof(float), 0U, 0U, 0U));
                    }
                }
            }
        }
    }

    __aicore__ inline void StoreUnionOutputs(AscendC::GlobalTensor<ElementO>& gO, AscendC::GlobalTensor<float>& gLse,
                                             const GenericBlockSparseAttn::GenericBlockSparseAttentionTilingData* td,
                                             uint32_t batchIdx, uint32_t qStorageToken, uint32_t qTokenInBatch,
                                             uint32_t kvHead, uint32_t groupRowStart, uint32_t rowCount,
                                             uint32_t groupSize, uint32_t headDim, uint32_t partialOStride,
                                             uint64_t outputHeadStride, uint64_t lseHeadStride,
                                             bool unionContiguousTnd) const
    {
        const uint32_t firstHead = kvHead * groupSize;
        if (unionContiguousTnd) {
            const uint32_t tokInUnit = groupRowStart / groupSize;
            const uint32_t headInGroup = groupRowStart % groupSize;
            const uint64_t baseO = TensorOffset(LAYOUT_TND, batchIdx, qTokenInBatch + tokInUnit,
                                                static_cast<uint64_t>(qStorageToken) + tokInUnit,
                                                firstHead + headInGroup, td->numHeads, headDim, td->qSeqCapacity);
            const uint64_t baseLse =
                LseOffset(LAYOUT_TND, batchIdx, qTokenInBatch + tokInUnit, qStorageToken + tokInUnit,
                          firstHead + headInGroup, td->numHeads, td->qSeqCapacity);
            StoreOutputSpan(gO, gLse, baseO, baseLse, 0U, rowCount, headDim, partialOStride, headDim, 1U, false);
            return;
        }
        // Scatter [tokenInUnit][headInGroup] rows back to target layout, batching contiguous head runs per token.
        for (uint32_t r = 0U; r < rowCount;) {
            const uint32_t globalRow = groupRowStart + r;
            const uint32_t tokInUnit = globalRow / groupSize;
            const uint32_t headInGroup = globalRow % groupSize;
            const uint32_t span = Min(rowCount - r, groupSize - headInGroup);
            const uint64_t baseO = TensorOffset(td->qLayout, batchIdx, qTokenInBatch + tokInUnit,
                                                static_cast<uint64_t>(qStorageToken) + tokInUnit,
                                                firstHead + headInGroup, td->numHeads, headDim, td->qSeqCapacity);
            const uint64_t baseLse =
                LseOffset(td->qLayout, batchIdx, qTokenInBatch + tokInUnit, qStorageToken + tokInUnit,
                          firstHead + headInGroup, td->numHeads, td->qSeqCapacity);
            StoreOutputSpan(gO, gLse, baseO, baseLse, r, span, headDim, partialOStride, outputHeadStride, lseHeadStride,
                            true);
            r += span;
        }
    }

    __aicore__ inline void StoreOutputs(AscendC::GlobalTensor<ElementO>& gO, AscendC::GlobalTensor<float>& gLse,
                                        uint64_t baseOutputOffset, uint64_t lseOutputOffset, uint32_t rowCount,
                                        uint32_t headDim, uint32_t partialOStride, uint64_t outputHeadStride,
                                        uint64_t lseHeadStride) const
    {
        StoreOutputSpan(gO, gLse, baseOutputOffset, lseOutputOffset, 0U, rowCount, headDim, partialOStride,
                        outputHeadStride, lseHeadStride, lseHeadStride != 1U);
    }

    __aicore__ inline static uint32_t RoundUp(uint32_t value, uint32_t alignment)
    {
        return (value + alignment - 1U) / alignment * alignment;
    }

    __aicore__ inline static uint32_t CeilDiv(uint32_t value, uint32_t divisor)
    {
        return (value + divisor - 1U) / divisor;
    }

    __aicore__ inline static uint32_t Min(uint32_t lhs, uint32_t rhs)
    {
        return lhs < rhs ? lhs : rhs;
    }

    __aicore__ inline static uint32_t Max(uint32_t lhs, uint32_t rhs)
    {
        return lhs > rhs ? lhs : rhs;
    }
};

} // namespace GbsaKernelArch22

#endif // GENERIC_BLOCK_SPARSE_ATTENTION_FD_COMBINE_ARCH22_H
