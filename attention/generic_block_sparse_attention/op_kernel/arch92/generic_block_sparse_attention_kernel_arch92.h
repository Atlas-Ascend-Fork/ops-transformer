/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GENERIC_BLOCK_SPARSE_ATTENTION_KERNEL_ARCH92_H
#define GENERIC_BLOCK_SPARSE_ATTENTION_KERNEL_ARCH92_H

#include "gbsa_kernel_common_arch92.hpp"

namespace GbsaKernelArch92 {

template <class EpiloguePrepareKvOffsets, class BlockMmadQK, class EpilogueOnlineSoftmax, class BlockMmadPV,
          class EpilogueRescaleO, Format qFormat, Format kvFormat, bool isPaged, bool hasResidualBlock, bool isCausal>
class GbsaRegularKernelArch92 {
    using State =
        GbsaKernelState<BlockMmadQK, EpilogueOnlineSoftmax, BlockMmadPV, EpilogueRescaleO, qFormat, isPaged, false>;
    State state;
    using ElementQ = typename State::ElementQ;
    using ElementK = typename State::ElementK;
    using ElementS = typename State::ElementS;
    using ElementP = typename State::ElementP;
    using ElementV = typename State::ElementV;
    using ElementOTmp = typename State::ElementOTmp;
    using ElementO = typename State::ElementO;
    using ElementLse = typename State::ElementLse;
    using LayoutP = layout::zN;

public:
    __aicore__ inline GbsaRegularKernelArch92() {}

    __aicore__ inline void operator()(RegularKernelParams const& params)
    {
        GET_TILING_DATA_WITH_STRUCT(GenericBlockSparseAttn::GenericBlockSparseAttentionTilingData, tilingDataLocal,
                                    params.tiling);
        const TilingData* tilingData = &tilingDataLocal;
        const auto* meta = reinterpret_cast<__gm__ const GbsaMetadata::Metadata*>(params.metaData);
        const uint32_t coreNum = AscendC::GetBlockNum();
        uint32_t metaFlags = 0U;
        if (!GbsaFd::ValidateArch92Metadata<isCausal>(meta, tilingData, coreNum, &metaFlags)) {
            return;
        }
        // All core pairs, including idle producers, must agree on the FD barrier.
        const bool fd = (metaFlags & GbsaMetadata::FD_SCHEDULE_ENABLED) != 0U;
        if (fd && tilingData->fdStaticEnabled == 0U) {
            return;
        }
        if constexpr (qFormat != Format::TND) {
            if (GbsaRegularA6::IsShortQuery(tilingData->qSeqCapacity)) {
                Process<true, true>(params, tilingData, meta, fd);
                return;
            }
        }
        if (fd) {
            Process<true>(params, tilingData, meta);
        } else {
            Process<false>(params, tilingData, meta);
        }
    }

private:
#ifdef __DAV_VEC__
    __aicore__ __attribute__((always_inline)) void ResolvePartial(const __gm__ GbsaMetadata::Metadata* meta,
                                                                  uint32_t taskIdx, uint32_t coreIdx, bool fd,
                                                                  TaskOutputs<ElementO, true>& outputs,
                                                                  const FdWorkspace*& partialWorkspace,
                                                                  uint32_t& partialId)
    {
        if (!fd) {
            return;
        }
        uint32_t partialCount = 0U;
        const int32_t hint = meta->combineTaskNum == meta->saTotalTaskNum ? static_cast<int32_t>(taskIdx) : 0;
        if (GbsaFd::FindArch92PartialTask(meta, taskIdx, coreIdx, partialId, partialCount, hint)) {
            partialWorkspace = &outputs.fdWorkspace;
        }
    }
#endif

    // Short queries share the FD-capable code path. Metadata decides whether they actually split.
    // Keep the mixed-kernel entry inlined so AIC and AIV each use their own SyncAll sequence.
    template <bool SupportsFD, bool IsShort = false>
    __aicore__ __attribute__((always_inline)) void Process(const RegularKernelParams& params,
                                                           const TilingData* tilingData,
                                                           const __gm__ GbsaMetadata::Metadata* meta,
                                                           bool fd = SupportsFD)
    {
        const uint32_t coreIdx = AscendC::GetBlockIdx();
        const uint32_t coreNum = AscendC::GetBlockNum();
        TaskOutputs<ElementO, SupportsFD> outputs;
        outputs.template Init<qFormat>(params);
#ifdef __DAV_VEC__
        if constexpr (SupportsFD) {
            if (fd) {
                outputs.fdWorkspace.o.SetGlobalBuffer(
                    reinterpret_cast<__gm__ float*>(params.workSpace + tilingData->fdPartialOOffset));
                outputs.fdWorkspace.lse.SetGlobalBuffer(
                    reinterpret_cast<__gm__ float*>(params.workSpace + tilingData->fdPartialLseOffset));
                outputs.fdWorkspace.groupSize = tilingData->groupSize;
                outputs.fdWorkspace.oRowStride = AlignUp(tilingData->embeddingSize, 16U);
                outputs.fdWorkspace.lseTaskStride = tilingData->fdLseSubStride;
            }
        }
#endif

        // Short queries and ordinary prefill can decode full batches directly. Long FD keeps its original path.
        constexpr bool canDecodeFullBatch = qFormat != Format::TND && (IsShort || !SupportsFD);
        const bool fullBatch =
            canDecodeFullBatch && GbsaRegularA6::FullBatch(meta->saTotalTaskNum, tilingData->batch,
                                                           tilingData->qSeqCapacity, tilingData->kvHeads);
        bool runProducer = true;
        if constexpr (SupportsFD && IsShort) {
            // AIC and AIV share coreIdx. Exit together before flag setup only if no padding or FD work remains.
            if (!fd && fullBatch && coreIdx >= static_cast<uint32_t>(meta->saTotalTaskNum)) {
                return;
            }
            // Full short batches have no padding rows assigned outside the FD producers.
            runProducer = !fd || !fullBatch || coreIdx < static_cast<uint32_t>(meta->fdActiveCoreNum);
        }
        if (runProducer) {
            ProcessTiles<SupportsFD, IsShort>(params, tilingData, meta, fd, coreIdx, coreNum, fullBatch, outputs);
        }
        if constexpr (SupportsFD) {
            if (!fd || meta->combineTaskNum == 0) {
                return;
            }
            AscendC::SyncAll<false>();
#ifdef __DAV_VEC__
            using DispatchPolicy = typename EpilogueRescaleO::DispatchPolicy;
            constexpr bool outputLse = DispatchPolicy::LSE_MODE == NpuArch::Epilogue::LseMode::OUT_ONLY;
            GbsaFdCombineArch92<ElementO, outputLse, qFormat, IsShort> combine(state.resource);
            combine(meta, outputs.fdWorkspace, tilingData, outputs.output, outputs.lse, outputs.cuSeqLengths,
                    outputs.seqUsedQ, outputs.hasSeqUsedQ, coreIdx, coreNum);
#endif
        }
    }

    template <bool SupportsFD, bool IsShort>
    __aicore__ __attribute__((always_inline)) void ProcessTiles(const RegularKernelParams& params,
                                                                const TilingData* tilingData,
                                                                const __gm__ GbsaMetadata::Metadata* meta, bool fd,
                                                                uint32_t coreIdx, uint32_t coreNum, bool fullBatch,
                                                                TaskOutputs<ElementO, SupportsFD>& outputs)
    {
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

        // The core pair reuses its descriptor ring across query tasks and M tiles.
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
        EpilogueRescaleO epilogueRescaleO(state.resource, state.ubLayout);
#endif

        const uint64_t strideQHead = GbsaLayoutHelper<qFormat>::HeadStride(tilingData->qSeqCapacity, state.embed);
        const uint32_t strideLseHead = qFormat == Format::TND ? 1U : tilingData->qSeqCapacity;
        const uint32_t embedRound = AlignUp(state.embed, 16U);

#ifdef __DAV_VEC__
        if (hasSequsedQ && !fullBatch) {
            state.WritePadding(epilogueRescaleO, outputs, tilingData, coreIdx, coreNum, strideQHead, strideLseHead);
        }
#endif
        const int64_t maxBlocks = static_cast<int64_t>(state.topK) + (tilingData->residualBlockMode == 1U);
        const FdTaskRange taskRange = fd ? GetFdTaskRange<true>(meta, coreIdx, coreNum, maxBlocks) :
                                           GetFdTaskRange<false>(meta, coreIdx, coreNum, maxBlocks);
        for (uint32_t taskIdx = taskRange.begin; taskIdx < taskRange.end; taskIdx += taskRange.step) {
#ifdef __DAV_VEC__
            uint32_t partialId = 0U;
            const FdWorkspace* partialWorkspace = nullptr;
            if constexpr (SupportsFD && !IsShort) {
                ResolvePartial(meta, taskIdx, coreIdx, fd, outputs, partialWorkspace, partialId);
            }
#endif
            const uint32_t qToken = taskIdx / state.kvHeads;
            const uint32_t kvHeadIdx = taskIdx % state.kvHeads;
            const uint32_t groupHeadStart = kvHeadIdx * state.groupSize;
            uint32_t batchIdx = 0;
            uint32_t qTokenInBatch = qToken;
            BatchSeqInfo qSeq{};
            if constexpr (qFormat == Format::TND) {
                // Task IDs count visible tokens. Tensor offsets include storage padding.
                for (; batchIdx < state.batch; ++batchIdx) {
                    ReadBatchSeqInfo<qFormat>(gCuSeqLengths, gSequsedQ, hasSequsedQ, batchIdx, qSeq);
                    if (qTokenInBatch < qSeq.actualLen) {
                        break;
                    }
                    qTokenInBatch -= qSeq.actualLen;
                }
                if (batchIdx == state.batch) {
                    continue;
                }
            } else if (fullBatch) {
                GbsaRegularA6::DecodeFullBatch(qToken, tilingData->qSeqCapacity, batchIdx, qTokenInBatch, qSeq);
            } else {
                DecodeBatchedQToken(qToken, state.batch, tilingData->qSeqCapacity, gSequsedQ, batchIdx, qTokenInBatch,
                                    qSeq);
            }
            BatchSeqInfo kvSeq{};
            if constexpr (isPaged) {
                kvSeq.actualLen = static_cast<uint32_t>(inputs.gSequsedKv.GetValue(batchIdx));
            } else {
                // The caller supplies valid cu storage prefixes and optional seqused visibility lengths.
                ReadBatchSeqInfo<kvFormat>(inputs.gCuSeqLengthsKv, inputs.gSequsedKv, inputs.hasSequsedKv, batchIdx,
                                           kvSeq, tilingData->kvSeqCapacity);
            }
            const uint32_t kvSeqlen = kvSeq.actualLen;
            const uint32_t qSeqlen = qSeq.actualLen;
            if (qSeqlen == 0U || kvSeqlen == 0U || (isCausal && kvSeqlen < qSeqlen)) {
#ifdef __DAV_VEC__
                if constexpr (IsShort) {
                    ResolvePartial(meta, taskIdx, coreIdx, fd, outputs, partialWorkspace, partialId);
                }
                state.template WriteEmptyHeadGroup<SupportsFD>(epilogueRescaleO, gO, gLse, qSeq, qTokenInBatch,
                                                               groupHeadStart, strideQHead, strideLseHead,
                                                               partialWorkspace, partialId);
#endif
                continue;
            }

#ifdef __DAV_CUBE__
            if constexpr (IsShort) {
                // The first Q tile depends only on the query, not on the sparse KV range.
                const uint32_t firstHeads = min(state.qBaseTile, state.groupSize);
                const uint64_t offset =
                    GetTensorOffset<qFormat>(qSeq, qTokenInBatch, groupHeadStart, state.qHeads, state.embed);
                auto layout = tla::MakeLayout<ElementQ, LayoutQ>(state.mm1L1TileM, strideQHead);
                auto query = tla::MakeTensor(inputs.gQ[offset], layout, Arch::PositionGM{});
                blockMmadQK.loadQGM(query, GemmCoord{firstHeads, state.embed, 0}, 1U, firstHeads,
                                    GbsaLayoutHelper<qFormat>::TokenStride(state.qHeads, state.embed));
            }
#endif
            const uint64_t globalQBlock = qSeq.storageStart + qTokenInBatch;
            const int64_t countOffset =
                static_cast<int64_t>(kvHeadIdx) * state.qBlockNum + static_cast<int64_t>(globalQBlock);
            const int64_t sparseIdxBase = countOffset * state.topK;
            const uint32_t explicitBlockCount = static_cast<uint32_t>(inputs.gSparseBlockCount.GetValue(countOffset));
            uint32_t visibleKvEnd = kvSeqlen;
            if constexpr (isCausal) {
                visibleKvEnd = kvSeqlen - qSeqlen + qTokenInBatch + 1;
            }
            uint32_t virtualBlockCount = explicitBlockCount;
            uint32_t residualBlockId = 0U;
            if constexpr (hasResidualBlock) {
                const uint32_t residualSize = visibleKvEnd % state.blockShapeY;
                residualBlockId = visibleKvEnd / state.blockShapeY;
                virtualBlockCount += static_cast<uint32_t>(residualSize != 0U);
            }
            uint32_t validKvTokens = 0;
            auto gSparseBlockIdxBase = inputs.gSparseBlockIdx[sparseIdxBase];
            AscendC::GlobalTensor<int32_t> gBatchBlockTable;
            if constexpr (isPaged) {
                gBatchBlockTable = inputs.gBlockTable[static_cast<uint64_t>(batchIdx) * state.maxBlocksPerBatch];
            }

            // A decode schedule slices the compact sparse list, including an implicit residual block.
            const uint32_t sparseEnd =
                fd && taskIdx + 1U == taskRange.end ? min(virtualBlockCount, taskRange.lastBlock) : virtualBlockCount;
            const uint32_t sparseBegin = fd && taskIdx == taskRange.begin ? min(sparseEnd, taskRange.firstBlock) : 0U;
            // A block-aligned window cannot truncate the final explicit block. Neither core needs its index yet.
            if (IsShort && !hasResidualBlock && visibleKvEnd % state.blockShapeY == 0U) {
                validKvTokens = (sparseEnd - sparseBegin) * state.blockShapeY;
            } else {
                CalcSparseKvSize<hasResidualBlock>(gSparseBlockIdxBase, explicitBlockCount, sparseBegin, sparseEnd,
                                                   state.blockShapeY, visibleKvEnd, validKvTokens);
            }
#ifdef __DAV_VEC__
            const uint32_t explicitBegin = min(sparseBegin, explicitBlockCount);
            const uint32_t localExplicitCount = min(sparseEnd, explicitBlockCount) - explicitBegin;
            const auto gTaskSparseBlockIdx = gSparseBlockIdxBase[explicitBegin];
#endif
            const uint32_t kvTiles = TileCount(validKvTokens, state.kvBaseTile);
            if (kvTiles == 0U) {
#ifdef __DAV_CUBE__
                if constexpr (IsShort) {
                    // No QK consumer will return the Q slot acquired by loadQGM.
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
                }
#endif
#ifdef __DAV_VEC__
                if constexpr (IsShort) {
                    ResolvePartial(meta, taskIdx, coreIdx, fd, outputs, partialWorkspace, partialId);
                }
                state.template WriteEmptyHeadGroup<SupportsFD>(epilogueRescaleO, gO, gLse, qSeq, qTokenInBatch,
                                                               groupHeadStart, strideQHead, strideLseHead,
                                                               partialWorkspace, partialId);
#endif
                continue;
            }

            bool useDirect = false;
            if constexpr (IsShort && !isPaged && !hasResidualBlock && kvFormat != Format::TND) {
                useDirect = GbsaRegularA6::CanReadDirect(state.blockShapeY, state.mm1L1TileN, state.kvBaseTile,
                                                         sparseEnd - sparseBegin, validKvTokens);
            }
#ifdef __DAV_CUBE__
            // Each M tile drains PV before the next one starts. QK overwrites all live entries.
            GbsaRegularA6::DirectKvTile directTiles[GbsaRegularA6::DIRECT_KV_SLOTS];
            GbsaRegularA6::DirectKv direct{};
            if (useDirect) {
                direct = {gSparseBlockIdxBase.GetPhyAddr() + sparseBegin,
                          state.blockShapeY,
                          strideKVRow * state.blockShapeY,
                          state.kvBaseTile / state.blockShapeY,
                          state.mm1L1TileN == state.blockShapeY ? 1U : 2U,
                          directTiles};
            }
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

            const auto timing = GbsaRegularA6::GetPipelineTiming<IsShort>(tilingData->qSeqCapacity, kvTiles, fd);
            // Finish one Q M tile before reusing score, P and LO buffers.
            const uint32_t mTiles = TileCount(state.groupSize, state.qBaseTile);
            for (uint32_t mTile = 0U; mTile < mTiles; ++mTile) {
                const uint32_t headOffset = mTile * state.qBaseTile;
                const uint32_t qHeadStart = groupHeadStart + headOffset;
                const uint32_t heads = min(state.qBaseTile, state.groupSize - headOffset);
                const uint64_t tokenStride = GbsaLayoutHelper<qFormat>::TokenStride(state.qHeads, state.embed);
#ifdef __DAV_CUBE__
                const uint32_t rowNumRound = AlignUp(heads, 16U);
                if (!IsShort || mTile != 0U) {
                    const uint64_t gmOffsetQ =
                        GetTensorOffset<qFormat>(qSeq, qTokenInBatch, qHeadStart, state.qHeads, state.embed);
                    auto gmQLayoutTla = tla::MakeLayout<ElementQ, LayoutQ>(state.mm1L1TileM, strideQHead);
                    auto gmQTensorTla = tla::MakeTensor(inputs.gQ[gmOffsetQ], gmQLayoutTla, Arch::PositionGM{});
                    GemmCoord actualBlockShapeQ{heads, state.embed, 0};
                    blockMmadQK.loadQGM(gmQTensorTla, actualBlockShapeQ, 1U, heads, tokenStride);
                }
                // Count actual L0 slices in MTE1 issue order, including a short final tile.
                using Prefix = std::conditional_t<IsShort, uint64_t, uint32_t>;
                Prefix l0A = 0U;
                Prefix l0B = 0U;
#endif
#ifdef __DAV_VEC__
                // Restart the tile cursor per M tile, retaining slot ownership across tasks.
                uint32_t nextDescriptor = 0U;
#endif
                auto issueQk = [&](uint32_t tile) __aicore__ __attribute__((always_inline))
                {
                    const uint32_t tileTokens = min(state.kvBaseTile, validKvTokens - tile * state.kvBaseTile);
#ifdef __DAV_VEC__
                    const uint32_t end = useDirect ? 0U : timing.DescriptorEnd(tile, kvTiles);
                    if constexpr (IsShort) {
                        if (useDirect && mTile == 0U && tile == 0U) {
                            ResolvePartial(meta, taskIdx, coreIdx, fd, outputs, partialWorkspace, partialId);
                        }
                    }
                    for (; nextDescriptor < end; ++nextDescriptor) {
                        epiloguePrepareKvOffsets.template Publish<IsShort>(
                            inputs.gKvOffsetInfo, kvOffsetTileWords, gTaskSparseBlockIdx.GetPhyAddr(),
                            isPaged ? gBatchBlockTable.GetPhyAddr() : nullptr, nextDescriptor, validKvTokens,
                            localExplicitCount, residualBlockId, usedSlots);
                        // Let the AIC start loading K before looking up the FD output slot.
                        if constexpr (IsShort) {
                            if (mTile == 0U && nextDescriptor == 0U) {
                                ResolvePartial(meta, taskIdx, coreIdx, fd, outputs, partialWorkspace, partialId);
                            }
                        }
                    }
#endif

                    GemmCoord actualBlockShapeQK{heads, tileTokens, state.embed};
                    const uint32_t ubSBufId = tile % UB_S_OTMP_BUF_STAGES;
                    Arch::CrossCoreFlag mm1ToSmFlag(ubSBufId);
#ifdef __DAV_CUBE__
                    const uint32_t paddedKv = AlignUp(tileTokens, 16U);
                    auto ubSLayoutTla = tla::MakeLayout<ElementS, LayoutS>(rowNumRound, paddedKv);
                    auto ubSTensorTla = tla::MakeTensor(ubSTensor[ubSBufId], ubSLayoutTla, Arch::PositionUB{});

                    const uint32_t sparseFlag =
                        KV_DESCRIPTOR_READY_FLAG_BASE + KV_DESCRIPTOR_FLAG_OFFSET[tile % KV_DESCRIPTOR_SLOTS];
                    auto gmKLayoutTla = tla::MakeLayout<ElementK, LayoutK>(strideKVRow, state.kvBaseTile);
                    auto gmKTensorTla = tla::MakeTensor(inputs.gK[gmOffsetKv], gmKLayoutTla, Arch::PositionGM{});

                    blockMmadQK.template operator()<IsShort>(
                        gmKTensorTla, ubSTensorTla, actualBlockShapeQK, tile, state.kvBaseTile, l0A, l0B, mm1ToSmFlag,
                        inputs.gKvOffsetInfo[static_cast<uint64_t>(tile % KV_DESCRIPTOR_SLOTS) * kvOffsetTileWords],
                        kvOffsetGroupWords, sparseFlag, tile, heads, 0U, true, direct);
                    const auto& stages = tile + 1U == kvTiles ? tailStages : fullStages;
                    l0A += stages.queryStages;
                    l0B += stages.keyStages;
                    if (tile + 1U == kvTiles) {
                        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
                    }
#endif
#ifdef __DAV_VEC__
                    const uint32_t l1PBufId = tile % state.pL1BufNum;
                    const uint32_t smToMm2FlagId = l1PBufId + UB_S_OTMP_BUF_STAGES;
                    Arch::CrossCoreFlag smToMm2Flag(smToMm2FlagId);
                    auto l1PLayoutTla = tla::MakeLayout<ElementP, LayoutP>(heads, tileTokens);
                    auto l1PTensorTla = tla::MakeTensor(l1PTensor[l1PBufId], l1PLayoutTla, Arch::PositionL1{});
                    epilogueOnlineSoftmax(l1PTensorTla, actualBlockShapeQK, tile == 0U, ubSBufId, l1PBufId, mm1ToSmFlag,
                                          smToMm2Flag);
#endif
                };
                auto issuePv = [&](uint32_t tile) __aicore__ __attribute__((always_inline))
                {
                    const uint32_t tileTokens = min(state.kvBaseTile, validKvTokens - tile * state.kvBaseTile);

                    GemmCoord actualBlockShapePV{heads, state.embed, tileTokens};
                    const uint32_t ubOTmpBufId = tile % state.ubLayout.loBuffers;
                    const uint32_t outputFlagId = ubOTmpBufId + UB_S_OTMP_BUF_STAGES + state.pL1BufNum;

#ifdef __DAV_CUBE__
                    const uint32_t l1PBufId = tile % state.pL1BufNum;
                    auto ubOTmpLayoutTla = tla::MakeLayout<ElementOTmp, LayoutOTmp>(rowNumRound, embedRound);
                    auto ubOTmpTensorTla =
                        tla::MakeTensor(ubOTmpTensor[ubOTmpBufId], ubOTmpLayoutTla, Arch::PositionUB{});
                    const uint32_t smToMm2FlagId = l1PBufId + UB_S_OTMP_BUF_STAGES;
                    Arch::CrossCoreFlag smToMm2Flag(smToMm2FlagId);
                    Arch::CrossCoreFlag mm2ToReFlag(outputFlagId);

                    auto gmVLayoutTla = tla::MakeLayout<ElementV, LayoutV>(state.kvBaseTile, strideKVRow);
                    auto gmVTensorTla = tla::MakeTensor(inputs.gV[gmOffsetKv], gmVLayoutTla, Arch::PositionGM{});

                    blockMmadPV.template operator()<IsShort>(
                        gmVTensorTla, ubOTmpTensorTla, actualBlockShapePV, tile, l0A, l0B, smToMm2Flag, mm2ToReFlag,
                        inputs.gKvOffsetInfo[static_cast<uint64_t>(tile % KV_DESCRIPTOR_SLOTS) * kvOffsetTileWords],
                        kvOffsetGroupWords, state.mm1L1TileN, tile, true, true, direct);
                    const auto& stages = tile + 1U == kvTiles ? tailStages : fullStages;
                    l0A += stages.probabilityStages;
                    l0B += stages.valueStages;
#endif
#ifdef __DAV_VEC__
                    Arch::CrossCoreFlag mm2ToReFlag(outputFlagId);
                    const uint32_t curTileMod = tile % (PRE_LAUNCH + 1);
                    if constexpr (SupportsFD) {
                        if (partialWorkspace != nullptr) {
                            const auto partial = partialWorkspace->GetPartial(partialId, headOffset);
                            epilogueRescaleO.template ProcessPartial<IsShort>(
                                partial.o, partial.lse, actualBlockShapePV, curTileMod, tile, tile == 0U,
                                tile == kvTiles - 1U, mm2ToReFlag);
                            return;
                        }
                    }
                    const auto oOffset =
                        GetTensorOffset<qFormat>(qSeq, qTokenInBatch, qHeadStart, state.qHeads, state.embed);
                    const auto lseOffset = GetLseOffset<qFormat>(qSeq, qTokenInBatch, qHeadStart, state.qHeads);
                    auto oLayout = tla::MakeLayout<ElementO, LayoutO>(state.qBaseTile, strideQHead);
                    auto lseLayout = tla::MakeLayout<ElementLse, LayoutLse>(state.qBaseTile, strideLseHead);
                    auto gmOut = tla::MakeTensor(gO[oOffset], oLayout, Arch::PositionGM{});
                    auto gmLse = tla::MakeTensor(gLse[lseOffset], lseLayout, Arch::PositionGM{});
                    epilogueRescaleO.template operator()<IsShort>(
                        gmOut, gmLse, actualBlockShapePV, curTileMod, tile, tile == 0U, tile + 1U == kvTiles,
                        mm2ToReFlag, 1U, heads, tokenStride, qFormat == Format::TND ? state.qHeads : 1U, 0U);
#endif
                };

                // Short FD slices skip the loop, but keep the same flags and buffer ownership.
                if constexpr (IsShort) {
                    if (fd && kvTiles == 1U) {
                        issueQk(0U);
                        issuePv(0U);
                        continue;
                    }
                    if (fd && kvTiles == 2U) {
                        issueQk(0U);
                        issueQk(1U);
                        issuePv(0U);
                        issuePv(1U);
                        continue;
                    }
                }

                for (uint32_t step = 0U; step < kvTiles + timing.pvDelay; ++step) {
                    if (step < kvTiles) {
                        issueQk(step);
                    }
                    if (step >= timing.pvDelay) {
                        issuePv(step - timing.pvDelay);
                    }
                }
            }
        }
        state.ReleaseSyncFlags(usedSlots);
    }
};

} // namespace GbsaKernelArch92

#endif // GENERIC_BLOCK_SPARSE_ATTENTION_KERNEL_ARCH92_H
