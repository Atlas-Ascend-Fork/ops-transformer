/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GENERIC_BLOCK_SPARSE_ATTENTION_KERNEL_ARCH92_UNION_H
#define GENERIC_BLOCK_SPARSE_ATTENTION_KERNEL_ARCH92_UNION_H

#include "gbsa_kernel_common_arch92.hpp"

namespace GbsaKernelArch92 {

template <class EpiloguePrepareKvOffsets, class BlockMmadQK, class EpilogueOnlineSoftmax, class BlockMmadPV,
          class EpilogueRescaleO, Format qFormat, Format kvFormat, bool isPaged>
class GbsaUnionKernelArch92 {
    using State =
        GbsaKernelState<BlockMmadQK, EpilogueOnlineSoftmax, BlockMmadPV, EpilogueRescaleO, qFormat, isPaged, true>;
    State state;
    using ElementQ = typename State::ElementQ;
    using ElementK = typename State::ElementK;
    using ElementS = typename State::ElementS;
    using ElementP = typename State::ElementP;
    using ElementV = typename State::ElementV;
    using ElementOTmp = typename State::ElementOTmp;
    using ElementO = typename State::ElementO;
    using ElementLse = typename State::ElementLse;
    using LayoutP = layout::nZ;

public:
    __aicore__ inline GbsaUnionKernelArch92() {}

    __aicore__ inline void operator()(RegularKernelParams const& params)
    {
        GET_TILING_DATA_WITH_STRUCT(GenericBlockSparseAttn::GenericBlockSparseAttentionTilingData, tilingDataLocal,
                                    params.tiling);
        const TilingData* tilingData = &tilingDataLocal;
        const auto* meta = reinterpret_cast<__gm__ const GbsaMetadata::Metadata*>(params.metaData);
        const uint32_t coreNum = AscendC::GetBlockNum();
        uint32_t metaFlags = 0U;
        if (!GbsaFd::ValidateArch92Metadata<false>(meta, tilingData, coreNum, &metaFlags)) {
            return;
        }
        if ((metaFlags & GbsaMetadata::FD_SCHEDULE_ENABLED) != 0U || params.exactMask == nullptr) {
            return;
        }

        ProcessTiles(params, tilingData, meta, AscendC::GetBlockIdx(), coreNum);
    }

private:
    __aicore__ __attribute__((always_inline)) void ProcessTiles(const RegularKernelParams& params,
                                                                const TilingData* tilingData,
                                                                const __gm__ GbsaMetadata::Metadata* meta,
                                                                uint32_t coreIdx, uint32_t coreNum)
    {
        TaskOutputs<ElementO, false> outputs;
        outputs.template Init<qFormat>(params);
        state.Init(tilingData);
#ifdef __DAV_CUBE__
        const auto fullStages = state.GetL0Stages(state.kvBaseTile);
#endif

        auto& gCuSeqLengths = outputs.cuSeqLengths;
        auto& gSequsedQ = outputs.seqUsedQ;
        const bool hasSequsedQ = outputs.hasSeqUsedQ;
#ifdef __DAV_VEC__
        auto& gO = outputs.output;
        auto& gLse = outputs.lse;
#endif
        KernelInputs<ElementQ, ElementK, kvFormat, isPaged> inputs;
        inputs.Init(params, tilingData, coreIdx);
        const uint32_t kvOffsetTileWords = tilingData->kvOffsetTileWords;

        AscendC::LocalTensor<ElementP> l1PTensor[MAX_CROSS_CORE_BUF_STAGES];
        AscendC::LocalTensor<ElementS> ubSTensor[UB_S_OTMP_BUF_STAGES];
        AscendC::LocalTensor<ElementOTmp> ubOTmpTensor[UB_S_OTMP_BUF_STAGES];
        state.InitCrossCoreDstBuf(l1PTensor, ubSTensor, ubOTmpTensor);

        const uint32_t kvOffsetGroupWords = CalcKvOffsetGroupWords<isPaged>(state.mm1L1TileN, state.blockShapeY);
        const uint64_t strideKVRow = GbsaLayoutHelper<kvFormat>::TokenStride(state.kvHeads, state.embed);

        uint32_t usedSlots = 0U;
        state.InitSyncFlags();
#ifdef __DAV_CUBE__
        BlockMmadQK blockMmadQK(state.resource, state.mm1L1TileHelper);
        BlockMmadPV blockMmadPV(state.resource, state.mm2L1AddrStart, state.mm2L1TileHelper);
#endif
#ifdef __DAV_VEC__
        EpiloguePrepareKvOffsets epiloguePrepareKvOffsets(state.resource, state.ubLayout, state.kvBaseTile,
                                                          state.mm1L1TileN, state.blockShapeY, state.blockSize,
                                                          strideKVRow, state.kStride0, state.vStride0);
        EpilogueOnlineSoftmax epilogueOnlineSoftmax(state.resource, state.scaleValue, state.ubLayout);
        AscendC::GlobalTensor<int32_t> exactMask;
        exactMask.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(params.exactMask));
        epilogueOnlineSoftmax.SetExactMask(exactMask);
        EpilogueRescaleO epilogueRescaleO(state.resource, state.ubLayout);
#endif

        const uint64_t strideQHead = GbsaLayoutHelper<qFormat>::HeadStride(tilingData->qSeqCapacity, state.embed);
        const uint32_t strideLseHead = qFormat == Format::TND ? 1U : tilingData->qSeqCapacity;
        const uint32_t embedRound = AlignUp(state.embed, 16U);

#ifdef __DAV_VEC__
        if (hasSequsedQ) {
            state.WritePadding(epilogueRescaleO, outputs, tilingData, coreIdx, coreNum, strideQHead, strideLseHead);
        }
#endif

        const uint32_t unionSize = tilingData->blockShapeX;
        const uint32_t tasks = static_cast<uint32_t>(meta->saTotalTaskNum);
        // A batched sequence cannot exceed its storage capacity. If the total reaches
        // this bound, every batch has the same group count, even with a short last group.
        const uint32_t groupsPerBatch = TileCount(tilingData->qSeqCapacity, unionSize);
        const bool uniformGroups = qFormat != Format::TND && groupsPerBatch != 0U &&
                                   static_cast<uint64_t>(state.batch) * groupsPerBatch * state.kvHeads == tasks;
        for (uint32_t taskIdx = coreIdx; taskIdx < tasks; taskIdx += coreNum) {
            const uint32_t groupIdx = taskIdx / state.kvHeads;
            const uint32_t kvHeadIdx = taskIdx % state.kvHeads;
            const uint32_t qHeadStart = kvHeadIdx * state.groupSize;
            uint32_t batchIdx = 0U;
            uint32_t groupInBatch = groupIdx;
            BatchSeqInfo qSeq{};
            if (uniformGroups) {
                batchIdx = groupIdx / groupsPerBatch;
                groupInBatch = groupIdx % groupsPerBatch;
                ReadBatchSeqInfo<qFormat>(gCuSeqLengths, gSequsedQ, hasSequsedQ, batchIdx, qSeq,
                                          tilingData->qSeqCapacity);
            } else {
                // TND and variable group counts use the packed order from Metadata.
                for (; batchIdx < state.batch; ++batchIdx) {
                    ReadBatchSeqInfo<qFormat>(gCuSeqLengths, gSequsedQ, hasSequsedQ, batchIdx, qSeq,
                                              tilingData->qSeqCapacity);
                    const uint32_t groups = TileCount(qSeq.actualLen, unionSize);
                    if (groupInBatch < groups) {
                        break;
                    }
                    groupInBatch -= groups;
                }
            }
            const uint32_t qTokenInBatch = groupInBatch * unionSize;
            if (batchIdx == state.batch || qTokenInBatch >= qSeq.actualLen) {
                continue;
            }
            const uint32_t queryTokenCount = min(unionSize, qSeq.actualLen - qTokenInBatch);
            BatchSeqInfo kvSeq{};
            if constexpr (isPaged) {
                kvSeq.actualLen = static_cast<uint32_t>(inputs.gSequsedKv.GetValue(batchIdx));
            } else {
                // The caller supplies valid cu storage prefixes and optional seqused visibility lengths.
                ReadBatchSeqInfo<kvFormat>(inputs.gCuSeqLengthsKv, inputs.gSequsedKv, inputs.hasSequsedKv, batchIdx,
                                           kvSeq, tilingData->kvSeqCapacity);
            }
            const uint32_t kvSeqlen = kvSeq.actualLen;
            if (kvSeqlen == 0U) {
#ifdef __DAV_VEC__
                for (uint32_t token = 0U; token < queryTokenCount; ++token) {
                    state.WriteEmptyHeadGroup(epilogueRescaleO, gO, gLse, qSeq, qTokenInBatch + token, qHeadStart,
                                              strideQHead, strideLseHead);
                }
#endif
                continue;
            }

            // Sparse indices and ExactMask share the packed group index.
            const int64_t countOffset = static_cast<int64_t>(kvHeadIdx) * state.qBlockNum + groupIdx;
            const int64_t sparseIdxBase = countOffset * state.topK;
            const uint32_t explicitBlockCount = static_cast<uint32_t>(inputs.gSparseBlockCount.GetValue(countOffset));
            uint32_t validKvTokens = 0;
            auto gSparseBlockIdxBase = inputs.gSparseBlockIdx[sparseIdxBase];
            AscendC::GlobalTensor<int32_t> gBatchBlockTable;
            if constexpr (isPaged) {
                gBatchBlockTable = inputs.gBlockTable[static_cast<uint64_t>(batchIdx) * state.maxBlocksPerBatch];
            }

            CalcSparseKvSize<false>(gSparseBlockIdxBase, explicitBlockCount, 0U, explicitBlockCount, state.blockShapeY,
                                    kvSeqlen, validKvTokens);
            const uint32_t kvTiles = TileCount(validKvTokens, state.kvBaseTile);
            if (kvTiles == 0U) {
#ifdef __DAV_VEC__
                for (uint32_t token = 0U; token < queryTokenCount; ++token) {
                    state.WriteEmptyHeadGroup(epilogueRescaleO, gO, gLse, qSeq, qTokenInBatch + token, qHeadStart,
                                              strideQHead, strideLseHead);
                }
#endif
                continue;
            }

#ifdef __DAV_CUBE__
            const uint32_t tail = validKvTokens - (kvTiles - 1U) * state.kvBaseTile;
            const auto tailStages = state.GetL0Stages(tail);
            // GM stays at batch/head (Dense) or cache/head (PA); the common loader
            // resolves each local tile through the selected sparse list range.
            // Under PA the head stride is page-local: D for BBND, pageSize*D for BNBD.
            const uint64_t gmOffsetKv = isPaged ?
                                            static_cast<uint64_t>(kvHeadIdx) *
                                                GbsaLayoutHelper<kvFormat>::HeadStride(state.blockSize, state.embed) :
                                            GetTensorOffset<kvFormat>(kvSeq, 0, kvHeadIdx, state.kvHeads, state.embed);
#endif

            // Union rows are token-major, then head-major within this KV head.
            const bool split = GbsaRegularA6::IsSplitUnion(state.qBaseTile, state.mm1L1TileM);
            const bool paired = split && queryTokenCount > GbsaRegularA6::UNION_HALF_TOKENS;
            const uint32_t issues = paired ? kvTiles * 2U : kvTiles;

            const uint32_t heads = min(state.qBaseTile, state.groupSize);
            const uint32_t residentRows = queryTokenCount * heads;
            const uint64_t tokenStride = GbsaLayoutHelper<qFormat>::TokenStride(state.qHeads, state.embed);
#ifdef __DAV_CUBE__
            const uint64_t gmOffsetQ =
                GetTensorOffset<qFormat>(qSeq, qTokenInBatch, qHeadStart, state.qHeads, state.embed);
            auto gmQLayoutTla = tla::MakeLayout<ElementQ, LayoutQ>(state.mm1L1TileM, strideQHead);
            auto gmQTensorTla = tla::MakeTensor(inputs.gQ[gmOffsetQ], gmQLayoutTla, Arch::PositionGM{});
            GemmCoord actualBlockShapeQ{residentRows, state.embed, 0};
            blockMmadQK.loadQGM(gmQTensorTla, actualBlockShapeQ, queryTokenCount, heads, tokenStride);
            uint32_t l0A = 0U;
            uint32_t l0B = 0U;
#endif
#ifdef __DAV_VEC__
            // Both Q halves share one descriptor and one resident K/V tile.
            uint32_t nextDescriptor = 0U;
#endif
            constexpr uint32_t delay = PRE_LAUNCH;
            for (uint32_t issue = 0; issue < issues + delay; ++issue) {
                if (issue < issues) {
                    const auto part = GbsaRegularA6::DecodeIssue(issue, queryTokenCount, paired);
                    const uint32_t kvTile = part.kv;
                    const uint32_t rowNum = part.tokens * heads;
                    const uint32_t tileTokens = min(state.kvBaseTile, validKvTokens - kvTile * state.kvBaseTile);
#ifdef __DAV_VEC__
                    const uint32_t end = GbsaRegularA6::DescriptorEnd(kvTile, kvTiles);
                    for (; nextDescriptor < end; ++nextDescriptor) {
                        epiloguePrepareKvOffsets.template Publish<false>(
                            inputs.gKvOffsetInfo, kvOffsetTileWords, gSparseBlockIdxBase.GetPhyAddr(),
                            isPaged ? gBatchBlockTable.GetPhyAddr() : nullptr, nextDescriptor, validKvTokens,
                            explicitBlockCount, 0U, usedSlots);
                    }
#endif

                    GemmCoord actualBlockShapeQK{rowNum, tileTokens, state.embed};
                    const uint32_t ubSBufId = issue % UB_S_OTMP_BUF_STAGES;
                    Arch::CrossCoreFlag mm1ToSmFlag(ubSBufId);
#ifdef __DAV_CUBE__
                    // Union stores K * Q^T directly, with all Q columns in one AIV's UB.
                    const uint32_t paddedKv = AlignUp(tileTokens, 16U);

                    auto ubSLayoutTla = tla::MakeLayout<ElementS, LayoutS>(paddedKv, state.ubLayout.qRows);
                    auto ubSTensorTla = tla::MakeTensor(ubSTensor[ubSBufId], ubSLayoutTla, Arch::PositionUB{});

                    const uint32_t sparseFlag =
                        KV_DESCRIPTOR_READY_FLAG_BASE + KV_DESCRIPTOR_FLAG_OFFSET[kvTile % KV_DESCRIPTOR_SLOTS];
                    auto gmKLayoutTla = tla::MakeLayout<ElementK, LayoutK>(strideKVRow, state.kvBaseTile);
                    auto gmKTensorTla = tla::MakeTensor(inputs.gK[gmOffsetKv], gmKLayoutTla, Arch::PositionGM{});

                    blockMmadQK.template operator()<false>(
                        gmKTensorTla, ubSTensorTla, actualBlockShapeQK, kvTile, state.kvBaseTile, l0B, l0A, mm1ToSmFlag,
                        inputs.gKvOffsetInfo[static_cast<uint64_t>(kvTile % KV_DESCRIPTOR_SLOTS) * kvOffsetTileWords],
                        kvOffsetGroupWords, sparseFlag, issue, residentRows, part.token * heads, part.lastHalf,
                        GbsaRegularA6::DirectKv{});
                    const auto& stages = kvTile + 1U == kvTiles ? tailStages : fullStages;
                    l0A += stages.keyStages;
                    l0B += stages.queryStages;
                    if (issue + 1U == issues) {
                        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
                    }
#endif
#ifdef __DAV_VEC__
                    const uint32_t l1PBufId = issue % state.pL1BufNum;
                    const uint32_t smToMm2FlagId = l1PBufId + UB_S_OTMP_BUF_STAGES;
                    Arch::CrossCoreFlag smToMm2Flag(smToMm2FlagId);
                    auto l1PLayoutTla = tla::MakeLayout<ElementP, LayoutP>(rowNum, tileTokens);
                    auto l1PTensorTla = tla::MakeTensor(l1PTensor[l1PBufId], l1PLayoutTla, Arch::PositionL1{});
                    const uint64_t exactMaskOffset = static_cast<uint64_t>(sparseIdxBase) * state.blockShapeY +
                                                     static_cast<uint64_t>(kvTile) * state.kvBaseTile;
                    epilogueOnlineSoftmax(l1PTensorTla, actualBlockShapeQK, kvTile == 0U, ubSBufId, l1PBufId,
                                          mm1ToSmFlag, smToMm2Flag, exactMaskOffset, heads, kvTile + 1U == kvTiles,
                                          part.token * heads, split ? (kvTile % 2U) * state.ubLayout.kvRows : 0U,
                                          paired, validKvTokens - kvTile * state.kvBaseTile - tileTokens);
#endif
                }
                if (issue >= delay) {
                    const uint32_t outputIssue = issue - delay;
                    const auto part = GbsaRegularA6::DecodeIssue(outputIssue, queryTokenCount, paired);
                    const uint32_t kvTile = part.kv;
                    const uint32_t rowNum = part.tokens * heads;
                    const uint32_t tileTokens = min(state.kvBaseTile, validKvTokens - kvTile * state.kvBaseTile);

                    GemmCoord actualBlockShapePV{rowNum, state.embed, tileTokens};
                    const uint32_t ubOTmpBufId = outputIssue % state.ubLayout.loBuffers;
                    const uint32_t outputFlagId = ubOTmpBufId + UB_S_OTMP_BUF_STAGES + state.pL1BufNum;

#ifdef __DAV_CUBE__
                    const uint32_t rowNumRound = AlignUp(rowNum, 16U);
                    const uint32_t l1PBufId = outputIssue % state.pL1BufNum;
                    auto ubOTmpLayoutTla = tla::MakeLayout<ElementOTmp, LayoutOTmp>(rowNumRound, embedRound);
                    auto ubOTmpTensorTla =
                        tla::MakeTensor(ubOTmpTensor[ubOTmpBufId], ubOTmpLayoutTla, Arch::PositionUB{});
                    const uint32_t smToMm2FlagId = l1PBufId + UB_S_OTMP_BUF_STAGES;
                    Arch::CrossCoreFlag smToMm2Flag(smToMm2FlagId);
                    Arch::CrossCoreFlag mm2ToReFlag(outputFlagId);

                    auto gmVLayoutTla = tla::MakeLayout<ElementV, LayoutV>(state.kvBaseTile, strideKVRow);
                    auto gmVTensorTla = tla::MakeTensor(inputs.gV[gmOffsetKv], gmVLayoutTla, Arch::PositionGM{});

                    blockMmadPV.template operator()<false>(
                        gmVTensorTla, ubOTmpTensorTla, actualBlockShapePV, kvTile, l0A, l0B, smToMm2Flag, mm2ToReFlag,
                        inputs.gKvOffsetInfo[static_cast<uint64_t>(kvTile % KV_DESCRIPTOR_SLOTS) * kvOffsetTileWords],
                        kvOffsetGroupWords, state.mm1L1TileN, outputIssue, part.token == 0U, part.lastHalf,
                        GbsaRegularA6::DirectKv{});
                    const auto& stages = kvTile + 1U == kvTiles ? tailStages : fullStages;
                    l0A += stages.probabilityStages;
                    l0B += stages.valueStages;
#endif
#ifdef __DAV_VEC__
                    Arch::CrossCoreFlag mm2ToReFlag(outputFlagId);
                    const uint32_t curTileMod = outputIssue % (PRE_LAUNCH + 1);
                    const uint32_t token = qTokenInBatch + part.token;
                    const auto oOffset = GetTensorOffset<qFormat>(qSeq, token, qHeadStart, state.qHeads, state.embed);
                    const auto lseOffset = GetLseOffset<qFormat>(qSeq, token, qHeadStart, state.qHeads);
                    auto oLayout = tla::MakeLayout<ElementO, LayoutO>(state.qBaseTile, strideQHead);
                    auto lseLayout = tla::MakeLayout<ElementLse, LayoutLse>(state.qBaseTile, strideLseHead);
                    auto gmOut = tla::MakeTensor(gO[oOffset], oLayout, Arch::PositionGM{});
                    auto gmLse = tla::MakeTensor(gLse[lseOffset], lseLayout, Arch::PositionGM{});
                    epilogueRescaleO.template operator()<false>(
                        gmOut, gmLse, actualBlockShapePV, curTileMod, outputIssue, kvTile == 0U, kvTile + 1U == kvTiles,
                        mm2ToReFlag, part.tokens, heads, tokenStride, qFormat == Format::TND ? state.qHeads : 1U,
                        part.token * heads);
#endif
                }
            }
        }
        state.ReleaseSyncFlags(usedSlots);
    }
};

} // namespace GbsaKernelArch92

#endif // GENERIC_BLOCK_SPARSE_ATTENTION_KERNEL_ARCH92_UNION_H
