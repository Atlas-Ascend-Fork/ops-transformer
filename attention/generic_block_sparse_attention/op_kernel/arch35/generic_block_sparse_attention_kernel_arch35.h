/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "../arch35/kernel_utils.hpp"
#include "../kernel_common.hpp"
#include "../generic_block_sparse_attention_metadata_kernel.h"
#include "../generic_block_sparse_attention_fd_utils.h"
#include "../gbsa_unified_section_utils.hpp"
#include "../gbsa_sparse_kv_geometry.hpp"
#include "gbsa_fd_combine_arch35.h"
#include "gbsa_span_pipeline.hpp"

using namespace NpuArch;
using namespace tla;

namespace GbsaKernelArch35 {

template <class EpiloguePrepareKvOffsets, class BlockMmadQK, class EpilogueOnlineSoftmax, class BlockMmadPV,
          class EpilogueRescaleO, Format qFormat, Format kvFormat, bool isPaged, bool hasResidualBlock,
          bool isCausal = true>
class GbsaRegularKernelArch35 {
public:
    using ArchTag = typename BlockMmadPV::ArchTag;

    using ElementQ = typename BlockMmadQK::ElementA;
    using ElementK = typename BlockMmadQK::ElementB;
    using ElementS = typename EpilogueOnlineSoftmax::ElementInput;
    using ElementP = typename BlockMmadPV::ElementA;
    using ElementV = typename BlockMmadPV::ElementB;
    using ElementOTmp = typename BlockMmadPV::ElementC;
    using ElementO = typename EpilogueRescaleO::ElementO;
    using ElementLse = typename EpilogueRescaleO::ElementLse;

    using LayoutQ = layout::RowMajor;
    using LayoutK = layout::ColumnMajor;
    using LayoutS = layout::RowMajor;
    using LayoutP = layout::RowMajor;
    using LayoutV = layout::RowMajor;
    using LayoutO = layout::RowMajor;
    using LayoutOTmp = layout::RowMajor;
    using LayoutLse = layout::RowMajor;

    using LayoutTagL1P = typename BlockMmadPV::LayoutTagL1A;

    static constexpr uint32_t PRE_LAUNCH = SPAN_PRE_LAUNCH;
    static constexpr uint32_t KV_OFFSET_PRE_LAUNCH = 2; // Task-local descriptor lookahead.
    static constexpr uint32_t MAX_CROSS_CORE_BUF_STAGES = PRE_LAUNCH + 1;
    static constexpr uint32_t UB_S_OTMP_BUF_STAGES = 2;
    static constexpr uint32_t QUANT_TYPE = AscendC::IsSameType<ElementK, fp8_e4m3fn_t>::value ?
                                               static_cast<uint32_t>(GbsaSchedule::QUANT_FP8) :
                                               static_cast<uint32_t>(GbsaSchedule::QUANT_NONE);

    // The rescale specialization selects non-quantized Regular with FP32 scores.
    static constexpr bool CROSS_TASK = EpilogueRescaleO::CROSS_TASK;
    static constexpr uint32_t TASK_STATS_STAGES = CROSS_TASK ? SPAN_STAGES : 1U;

    __aicore__ inline GbsaRegularKernelArch35() {}

    __aicore__ inline void operator()(GbsaKernelParamsArch35 const& params)
    {
        GET_TILING_DATA_WITH_STRUCT(GenericBlockSparseAttn::GenericBlockSparseAttentionTilingData, tilingDataLocal,
                                    params.tiling);
        const GenericBlockSparseAttn::GenericBlockSparseAttentionTilingData* tilingData = &tilingDataLocal;
        FetchBaseShapeInfo(tilingData);
        CalcOnChipBufTileInfo(tilingData);
        CalcUBufTileInfo();
        __gm__ const GbsaMetadata::Metadata* meta =
            reinterpret_cast<__gm__ const GbsaMetadata::Metadata*>(params.metaData);
        const uint32_t coreNum = AscendC::GetBlockNum();
        if (!GbsaFd::ValidateMetadata<isCausal, QUANT_TYPE>(meta, tilingData, coreNum)) {
            return;
        }
#ifdef __DAV_CUBE__
        const uint32_t coreIdx = AscendC::GetBlockIdx();
#endif
#ifdef __DAV_VEC__
        const uint32_t coreIdx = AscendC::GetBlockIdx() / AscendC::GetSubBlockNum();
#endif
        const bool hasSequsedQ = qFormat != Format::TND || params.sequsedQ != nullptr;
#ifdef __DAV_VEC__
        if (hasSequsedQ) {
            ClearStoragePadding(params, tilingData, coreIdx, coreNum);
        }
#endif
        if (meta->saTotalTaskNum == 0) {
            return;
        }
        RunUnifiedSections(params, tilingData, meta, coreIdx);
    }

private:
#ifdef __DAV_VEC__
    __aicore__ inline void ClearStoragePadding(
        GbsaKernelParamsArch35 const& params,
        const GenericBlockSparseAttn::GenericBlockSparseAttentionTilingData* tilingData, uint32_t coreIdx,
        uint32_t coreNum)
    {
        AscendC::GlobalTensor<int64_t> gCuSeqLengths;
        if constexpr (qFormat == Format::TND) {
            gCuSeqLengths.SetGlobalBuffer((__gm__ int64_t*)params.cuSeqLengths);
        }
        AscendC::GlobalTensor<int32_t> gSequsedQ;
        gSequsedQ.SetGlobalBuffer((__gm__ int32_t*)params.sequsedQ);
        AscendC::GlobalTensor<ElementO> gO;
        gO.SetGlobalBuffer((__gm__ ElementO*)params.o);
        gO.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        AscendC::GlobalTensor<ElementLse> gLse;
        gLse.SetGlobalBuffer((__gm__ ElementLse*)params.softmaxLse);
        gLse.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);

        const uint32_t groupSize = groupSize_;
        const uint64_t strideQHead = GbsaLayoutHelper<qFormat>::HeadStride(tilingData->qSeqCapacity, embed_);
        const uint32_t strideLseHead = qFormat == Format::TND ? 1U : tilingData->qSeqCapacity;
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);
        EpilogueRescaleO epilogueRescaleO(resource, uBufTileHelper_);
        uint32_t paddingTask = 0U;
        for (uint32_t batchIdx = 0U; batchIdx < batch_; ++batchIdx) {
            BatchSeqInfo qSeq;
            ReadBatchSeqInfo<qFormat>(gCuSeqLengths, gSequsedQ, true, batchIdx, qSeq, tilingData->qSeqCapacity);
            const uint32_t storageLen = qSeq.storageLen;
            const uint32_t actualLen = qSeq.actualLen;
            for (uint32_t token = actualLen; token < storageLen; ++token) {
                for (uint32_t kvHeadIdx = 0U; kvHeadIdx < kvHeads_; ++kvHeadIdx, ++paddingTask) {
                    if (paddingTask % coreNum != coreIdx) {
                        continue;
                    }
                    const uint32_t qHeadStart = kvHeadIdx * groupSize;
                    const uint64_t gmOffsetO = GetTensorOffset<qFormat>(qSeq, token, qHeadStart, qHeads_, embed_);
                    const uint64_t gmOffsetLse = GetLseOffset<qFormat>(qSeq, token, qHeadStart, qHeads_);
                    auto gmOLayout = tla::MakeLayout<ElementO, LayoutO>(qBaseTile_, strideQHead);
                    auto gmOTensor = tla::MakeTensor(gO[gmOffsetO], gmOLayout, Arch::PositionGM{});
                    auto gmLseLayout = tla::MakeLayout<ElementLse, LayoutLse>(qBaseTile_, strideLseHead);
                    auto gmLseTensor = tla::MakeTensor(gLse[gmOffsetLse], gmLseLayout, Arch::PositionGM{});
                    epilogueRescaleO.WriteEmptyOutput(gmOTensor, gmLseTensor, GemmCoord{groupSize, embed_, 0});
                }
            }
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
#endif

    __aicore__ inline void FinishCombine(
        GbsaKernelParamsArch35 const& params,
        const GenericBlockSparseAttn::GenericBlockSparseAttentionTilingData* tilingData,
        __gm__ const GbsaMetadata::CombineSchedule* records, uint32_t count, bool reuse)
    {
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::SyncAll<false>();
#ifdef __DAV_VEC__
        using RescaleDispatchPolicy = typename EpilogueRescaleO::DispatchPolicy;
        constexpr bool OUTPUT_LSE = RescaleDispatchPolicy::LSE_MODE == Epilogue::LseMode::OUT_ONLY;
        AscendC::GlobalTensor<float> gPartialLse, gPartialO;
        AscendC::GlobalTensor<ElementO> gO;
        AscendC::GlobalTensor<ElementLse> gLse;
        AscendC::GlobalTensor<int64_t> gCuSeqLengths;
        AscendC::GlobalTensor<int32_t> gSequsedQ;
        gPartialLse.SetGlobalBuffer((__gm__ float*)(params.workSpace + tilingData->fdPartialLseOffset));
        gPartialO.SetGlobalBuffer((__gm__ float*)(params.workSpace + tilingData->fdPartialOOffset));
        gO.SetGlobalBuffer((__gm__ ElementO*)params.o);
        gO.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        gLse.SetGlobalBuffer((__gm__ ElementLse*)params.softmaxLse);
        gLse.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        if constexpr (qFormat == Format::TND) {
            gCuSeqLengths.SetGlobalBuffer((__gm__ int64_t*)params.cuSeqLengths);
        }
        const bool hasSequsedQ = qFormat != Format::TND || params.sequsedQ != nullptr;
        if (hasSequsedQ) {
            gSequsedQ.SetGlobalBuffer((__gm__ int32_t*)params.sequsedQ);
        }
        GbsaFdCombineArch35<ElementO, Arch::Resource<ArchTag>, OUTPUT_LSE, qFormat> combine(resource, embed_);
        combine.Run(records, count, tilingData, gPartialLse, gPartialO, gO, gLse, gCuSeqLengths, gSequsedQ,
                    hasSequsedQ);
#endif
        if (reuse) {
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::SyncAll<false>();
        }
    }

    __aicore__ inline void RunUnifiedSections(
        GbsaKernelParamsArch35 const& params,
        const GenericBlockSparseAttn::GenericBlockSparseAttentionTilingData* tilingData,
        __gm__ const GbsaMetadata::Metadata* meta, uint32_t coreIdx)
    {
        const auto* raw = reinterpret_cast<__gm__ const int32_t*>(meta);
        const auto* cursor = raw + GbsaMetadata::METADATA_USED_SIZE;
        const auto* end = raw + meta->metadataUsedSize;
        while (cursor < end) {
            GbsaUnified::UnifiedSpan span{};
            span.data = cursor;
            const bool isL1 = *cursor == GbsaMetadata::LEVEL_L1;
            GbsaUnified::L2Section last{cursor};
            if (isL1) {
                if (!tilingData->fdStaticEnabled || end - cursor < GbsaMetadata::L1_HEADER_SIZE) {
                    return;
                }
                const GbsaUnified::L1Section sec{cursor};
                const uint32_t cores = sec.Cores();
                if (cores == 0U || cores > static_cast<uint32_t>(meta->fdActiveCoreNum) ||
                    GbsaMetadata::L1_HEADER_SIZE + cores - 1U > end - cursor) {
                    return;
                }
                cursor = sec.Next();
                span.end = cursor;
                span.l1RowStart = sec.RowStart();
                span.l1GBegin = sec.GBegin();
                span.l1GEnd = sec.GEnd();
                span.l1SplitIdx = sec.SplitIdx();
                span.l1SplitNum = sec.SplitNum();
                // Preserve the separate constant L1/L2 call sites for task-local scheduling.
                if constexpr (!CROSS_TASK) {
                    RunSpan(params, tilingData, span, coreIdx, true);
                }
            } else {
                if (*cursor != GbsaMetadata::LEVEL_L2 || end - cursor < GbsaMetadata::HS2_HEADER_SIZE) {
                    return;
                }
                last.data = cursor;
                const uint32_t cores = last.Cores();
                const uint32_t combines = last.Combines();
                if (cores == 0U || cores > static_cast<uint32_t>(meta->fdActiveCoreNum) || combines >= cores ||
                    (combines != 0U && !tilingData->fdStaticEnabled) ||
                    GbsaMetadata::HybridS2SectionSize(cores, combines) > end - cursor) {
                    return;
                }
#ifdef __DAV_VEC__
                const uint32_t index = AscendC::GetBlockIdx();
                if (index < combines && !last.ValidateRecord(index, meta->saTotalTaskNum, meta->fdPartialTaskNum)) {
                    AscendC::Trap();
                    return;
                }
#endif
                cursor = last.Next();
                span.end = cursor;
                if constexpr (!CROSS_TASK) {
                    RunSpan(params, tilingData, span, coreIdx, false);
                    if (combines != 0U) {
                        FinishCombine(params, tilingData, last.Records(), combines, cursor < end);
                        continue;
                    }
                }
            }
            // Emit only one copy of the larger span loop for both L1 and L2.
            if constexpr (CROSS_TASK) {
                RunSpan(params, tilingData, span, coreIdx, isL1);
                if (!isL1 && last.Combines() != 0U) {
                    FinishCombine(params, tilingData, last.Records(), last.Combines(), cursor < end);
                    continue;
                }
            }
            if (cursor < end) {
                AscendC::SyncAll<false>();
            }
        }
    }

    // Only state used two iterations later by PV or RescaleO crosses a task boundary.
    struct PendingTile {
        uint32_t tileCount; // Zero queues an empty output in order, without any cross-core flags.
        uint32_t tileSize;
        uint32_t tileId;
#ifdef __DAV_CUBE__
        uint64_t gmOffsetKv;
#endif
#ifdef __DAV_VEC__
        uint64_t gmOffsetO;
        uint64_t gmOffsetLse;
        uint32_t taskStatsSlot;
        uint32_t fdPartialTaskId;
        bool isFdPartial;
#endif
    };

    __aicore__ inline void RunSpan(GbsaKernelParamsArch35 const& params,
                                   const GenericBlockSparseAttn::GenericBlockSparseAttentionTilingData* tilingData,
                                   const GbsaUnified::UnifiedSpan& span, uint32_t coreIdx, bool isL1)
    {
        AscendC::GlobalTensor<ElementQ> gQ;
        gQ.SetGlobalBuffer((__gm__ ElementQ*)params.q);
        AscendC::GlobalTensor<ElementK> gK;
        gK.SetGlobalBuffer((__gm__ ElementK*)params.k);
        AscendC::GlobalTensor<ElementK> gV;
        gV.SetGlobalBuffer((__gm__ ElementK*)params.v);
        AscendC::GlobalTensor<int32_t> gSparseBlockIdx;
        gSparseBlockIdx.SetGlobalBuffer((__gm__ int32_t*)params.sparseBlockIdx);
        AscendC::GlobalTensor<int32_t> gBlockTable;
        if constexpr (isPaged) {
            gBlockTable.SetGlobalBuffer((__gm__ int32_t*)params.blockTable);
        }
        AscendC::GlobalTensor<int64_t> gCuSeqLengthsKv;
        if constexpr (!isPaged && kvFormat == Format::TND) {
            gCuSeqLengthsKv.SetGlobalBuffer((__gm__ int64_t*)params.cuSeqLengthsKv);
        }
        AscendC::GlobalTensor<int32_t> gSparseBlockCount;
        gSparseBlockCount.SetGlobalBuffer((__gm__ int32_t*)params.sparseBlockCount);
        AscendC::GlobalTensor<int64_t> gCuSeqLengths;
        if constexpr (qFormat == Format::TND) {
            gCuSeqLengths.SetGlobalBuffer((__gm__ int64_t*)params.cuSeqLengths);
        }
        AscendC::GlobalTensor<int32_t> gSequsedQ;
        const bool hasSequsedQ = qFormat != Format::TND || params.sequsedQ != nullptr;
        if (hasSequsedQ) {
            gSequsedQ.SetGlobalBuffer((__gm__ int32_t*)params.sequsedQ);
        }
        AscendC::GlobalTensor<int32_t> gSequsedKv;
        if (kvFormat != Format::TND || params.sequsedKv != nullptr) {
            gSequsedKv.SetGlobalBuffer((__gm__ int32_t*)params.sequsedKv);
        }
        const bool hasSequsedKv = kvFormat != Format::TND || params.sequsedKv != nullptr;
        AscendC::GlobalTensor<ElementO> gO;
        gO.SetGlobalBuffer((__gm__ ElementO*)params.o);
        gO.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        AscendC::GlobalTensor<ElementLse> gLse;
        gLse.SetGlobalBuffer((__gm__ ElementLse*)params.softmaxLse);
        gLse.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        AscendC::GlobalTensor<float> gPartialLse;
        gPartialLse.SetGlobalBuffer((__gm__ float*)(params.workSpace + tilingData->fdPartialLseOffset));
        AscendC::GlobalTensor<float> gPartialO;
        gPartialO.SetGlobalBuffer((__gm__ float*)(params.workSpace + tilingData->fdPartialOOffset));
        if (isL1) {
            gPartialLse.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            gPartialO.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        }
        AscendC::GlobalTensor<ElementOTmp> gLo;
        const uint64_t loTileElems = static_cast<uint64_t>(qBaseTile_) * RoundUp(embed_, 16U);
        gLo.SetGlobalBuffer(reinterpret_cast<__gm__ ElementOTmp*>(params.workSpace) +
                            coreIdx * UB_S_OTMP_BUF_STAGES * loTileElems);

        AscendC::GlobalTensor<uint64_t> gKvOffsetInfo;
        const uint32_t kvOffsetTileWords = tilingData->kvOffsetTileWords;
        gKvOffsetInfo.SetGlobalBuffer(
            reinterpret_cast<__gm__ uint64_t*>(params.workSpace + tilingData->kvOffsetInfoOffset) +
            static_cast<uint64_t>(coreIdx) * KV_OFFSET_STAGES * kvOffsetTileWords);

        AscendC::LocalTensor<ElementP> l1PTensor[MAX_CROSS_CORE_BUF_STAGES];
        AscendC::LocalTensor<ElementS> ubSTensor[UB_S_OTMP_BUF_STAGES];
        AscendC::LocalTensor<ElementOTmp> ubOTmpTensor[UB_S_OTMP_BUF_STAGES];
        InitCrossCoreDstBuf(l1PTensor, ubSTensor, ubOTmpTensor);

        const uint32_t kvOffsetGroupWords = CalcKvOffsetGroupWords<isPaged>(mm1L1TileN_, blockShapeY_);
        const uint64_t strideKVRow = GbsaLayoutHelper<kvFormat>::TokenStride(kvHeads_, embed_);

        InitSyncFlags<4, 4, 4>();

#ifdef __DAV_CUBE__
        BlockMmadQK blockMmadQK(resource, mm1L1TileHelper_);
        BlockMmadPV blockMmadPV(resource, mm2L1AddrStart_, mm2L1TileHelper_);
#endif
#ifdef __DAV_VEC__
        EpiloguePrepareKvOffsets epiloguePrepareKvOffsets(resource, uBufTileHelper_, kvBaseTile_, mm1L1TileN_,
                                                          blockShapeY_, blockSize_, strideKVRow, kStride0_, vStride0_);
        EpilogueOnlineSoftmax epilogueOnlineSoftmax(resource, scaleValue_, uBufTileHelper_);
        EpilogueRescaleO epilogueRescaleO(resource, uBufTileHelper_);
        if constexpr (CROSS_TASK) {
            if (isL1) {
                epilogueRescaleO.SetL1Buffers(resource, mergeOffset_, partialOOffset_);
            }
        }
        epilogueRescaleO.SetLoWorkspace(gLo, loTileElems);
#endif

        const uint32_t groupSize = groupSize_;
        const uint64_t strideQHead = GbsaLayoutHelper<qFormat>::HeadStride(tilingData->qSeqCapacity, embed_);
        const uint32_t strideLseHead = qFormat == Format::TND ? 1U : tilingData->qSeqCapacity;
        const uint32_t embedRound = RoundUp(embed_, 16);
        const uint32_t l1Phase =
            !isL1 ? 0U : (span.l1SplitIdx == 0U ? 1U : (span.l1SplitIdx + 1U == span.l1SplitNum ? 3U : 2U));

        if constexpr (CROSS_TASK) {
#ifdef __DAV_CUBE__
            const uint32_t rowNumRound = RoundUp(groupSize, 16U);
            const uint32_t qkKLoop = CeilDiv(embed_, static_cast<uint32_t>(BlockMmadQK::L0_TILE_K));
            const uint32_t pvNLoop = CeilDiv(embed_, static_cast<uint32_t>(BlockMmadPV::L0_TILE_N));
            // QK and PV share the L0A/B rings. Advance in issue order, including short tail tiles.
            uint32_t l0AStageCursor = 0U;
            uint32_t l0BStageCursor = 0U;
            auto gmQLayout = tla::MakeLayout<ElementQ, LayoutQ>(qBaseTile_, strideQHead);
            auto gmKLayout = tla::MakeLayout<ElementK, LayoutK>(strideKVRow, kvBaseTile_);
            auto gmVLayout = tla::MakeLayout<ElementV, LayoutV>(kvBaseTile_, strideKVRow);
            auto loLayout = tla::MakeLayout<ElementOTmp, LayoutOTmp>(rowNumRound, embedRound);
#endif
#ifdef __DAV_VEC__
            uint32_t taskSeq = 0U;
            auto gmOLayout = tla::MakeLayout<ElementO, LayoutO>(qBaseTile_, strideQHead);
            auto gmLseLayout = tla::MakeLayout<ElementLse, LayoutLse>(qBaseTile_, strideLseHead);
#endif
            auto consumeTile = [&](const PendingTile& item, uint32_t consumer) __aicore__ {
#ifdef __DAV_VEC__
                auto gmOTensor = tla::MakeTensor(gO[item.gmOffsetO], gmOLayout, Arch::PositionGM{});
                auto gmLseTensor = tla::MakeTensor(gLse[item.gmOffsetLse], gmLseLayout, Arch::PositionGM{});
#endif
                GemmCoord shapePV{groupSize, embed_, item.tileSize};
                if (item.tileCount == 0U) {
#ifdef __DAV_VEC__
                    // Empty outputs use GO and EVENT_ID4 too. Only write them in consumer order.
                    if (l1Phase == 1U) {
                        epilogueRescaleO.WriteNeutralL1Stats(gPartialLse, item.fdPartialTaskId, groupSize,
                                                             tilingData->fdLseSubStride);
                    } else if (l1Phase == 3U) {
                        epilogueRescaleO.StoreFromL1Partial(gmOTensor, gmLseTensor, shapePV, gPartialO, gPartialLse,
                                                            item.fdPartialTaskId, tilingData->fdLseSubStride);
                    } else if (item.isFdPartial) {
                        epilogueRescaleO.WriteNeutralPartial(gPartialO, gPartialLse, item.fdPartialTaskId, groupSize,
                                                             embed_, tilingData->fdLseSubStride);
                    } else {
                        epilogueRescaleO.WriteEmptyOutput(gmOTensor, gmLseTensor, shapePV);
                    }
#endif
                    return;
                }
                const uint32_t loSlot = consumer % uBufTileHelper_.loUbBufNum;
                Arch::CrossCoreFlag mm2ToReFlag(loSlot + UB_S_OTMP_BUF_STAGES + pL1BufNum_);
#ifdef __DAV_CUBE__
                Arch::CrossCoreFlag smToMm2Flag(consumer % pL1BufNum_ + UB_S_OTMP_BUF_STAGES);
                auto gmVTensor = tla::MakeTensor(gV[item.gmOffsetKv], gmVLayout, Arch::PositionGM{});
                auto descriptor = gKvOffsetInfo[static_cast<uint64_t>(consumer % KV_OFFSET_STAGES) * kvOffsetTileWords];
                // The queued descriptor owns the V page and residual offsets for this tile.
                if (uBufTileHelper_.loGmTransit) {
                    auto gmLoTensor = tla::MakeTensor(gLo[loSlot * loTileElems], loLayout, Arch::PositionGM{});
                    blockMmadPV(gmVTensor, gmLoTensor, gSparseBlockIdx, shapePV, consumer, kvBaseTile_, blockShapeY_,
                                l0AStageCursor, l0BStageCursor, smToMm2Flag, mm2ToReFlag, strideKVRow, gBlockTable,
                                blockSize_, vStride0_, 0U, 0U, descriptor, kvOffsetGroupWords, mm1L1TileN_);
                } else {
                    auto ubLoTensor = tla::MakeTensor(ubOTmpTensor[loSlot], loLayout, Arch::PositionUB{});
                    blockMmadPV(gmVTensor, ubLoTensor, gSparseBlockIdx, shapePV, consumer, kvBaseTile_, blockShapeY_,
                                l0AStageCursor, l0BStageCursor, smToMm2Flag, mm2ToReFlag, strideKVRow, gBlockTable,
                                blockSize_, vStride0_, 0U, 0U, descriptor, kvOffsetGroupWords, mm1L1TileN_);
                }
                const uint32_t pvKLoop = CeilDiv(item.tileSize, static_cast<uint32_t>(BlockMmadPV::L0_TILE_K));
                l0AStageCursor += pvKLoop;
                l0BStageCursor += pvKLoop * pvNLoop;
#endif
#ifdef __DAV_VEC__
                const bool isFirst = item.tileId == 0U;
                const bool isLast = item.tileId + 1U == item.tileCount;
                const uint32_t dmSlot = consumer % MAX_CROSS_CORE_BUF_STAGES;
                epilogueRescaleO.BindTaskStats(resource, uBufTileHelper_, item.taskStatsSlot);
                if (l1Phase >= 2U) {
                    epilogueRescaleO.ProcessL1(gmOTensor, gmLseTensor, shapePV, dmSlot, consumer, isFirst, isLast,
                                               mm2ToReFlag, gPartialO, gPartialLse, item.fdPartialTaskId,
                                               tilingData->fdLseSubStride, l1Phase == 3U);
                } else if (item.isFdPartial) {
                    epilogueRescaleO.ProcessPartial(gmOTensor, gmLseTensor, shapePV, dmSlot, consumer, isFirst, isLast,
                                                    mm2ToReFlag, gPartialO, gPartialLse, item.fdPartialTaskId,
                                                    tilingData->fdLseSubStride);
                } else {
                    epilogueRescaleO(gmOTensor, gmLseTensor, shapePV, dmSlot, consumer, isFirst, isLast, mm2ToReFlag);
                }
#endif
            };

            GbsaUnified::HeadCursor cursor{};
            GbsaUnified::SpanRowCursor spanRows{span.data};
            const auto& range = spanRows.range;
            PendingTile task{};
            uint32_t validKvTokens = 0U;
            uint64_t sparseIdxBase = 0U;
            uint32_t residualBlockId = 0U;
            uint32_t localExplicitBlockCount = 0U;
#ifdef __DAV_VEC__
            const __gm__ int32_t* blockTable = nullptr;
#endif
            auto beginTask = [&]() __aicore__ -> bool {
                uint32_t row;
                while (spanRows.Next(span, isL1, coreIdx, row)) {
                    if (!GbsaUnified::AdvanceHeadCursor<qFormat, kvFormat, isPaged>(
                            row, batch_, kvHeads_, tilingData->qSeqCapacity, tilingData->kvSeqCapacity,
                            maxBlocksPerBatch_, hasSequsedQ, hasSequsedKv, gCuSeqLengths, gCuSeqLengthsKv, gSequsedQ,
                            gSequsedKv, gBlockTable, cursor)) {
                        spanRows.nextRow = range.rowEnd;
                        continue;
                    }
                    const uint32_t kvHeadIdx = cursor.head;
                    const uint32_t qTokenInBatch = row - cursor.headStart;
                    const BatchSeqInfo& qSeq = cursor.qSeq;
                    const BatchSeqInfo& kvSeq = cursor.kvSeq;
                    const uint32_t qSeqlen = qSeq.actualLen;
                    const uint32_t kvSeqlen = kvSeq.actualLen;
                    const uint32_t qHeadStart = kvHeadIdx * groupSize;
                    const uint64_t gmOffsetQ =
                        GetTensorOffset<qFormat>(qSeq, qTokenInBatch, qHeadStart, qHeads_, embed_);
                    validKvTokens = 0U;
                    if (qSeqlen != 0U && kvSeqlen != 0U && (!isCausal || kvSeqlen >= qSeqlen)) {
                        const uint32_t globalQBlock = static_cast<uint32_t>(qSeq.storageStart) + qTokenInBatch;
                        const uint64_t countOffset = static_cast<uint64_t>(kvHeadIdx) * qBlockNum_ + globalQBlock;
                        sparseIdxBase = countOffset * topK_;
                        uint32_t explicitBlockCount = static_cast<uint32_t>(gSparseBlockCount.GetValue(countOffset));
                        uint32_t visibleKvEnd = kvSeqlen;
                        if constexpr (isCausal) {
                            visibleKvEnd = kvSeqlen - qSeqlen + qTokenInBatch + 1U;
                        }
                        auto gSparseBlockIdxBase = gSparseBlockIdx[sparseIdxBase];
                        if constexpr (!hasResidualBlock) {
                            explicitBlockCount = GbsaSparseGeometry::VisibleBlockCount(
                                gSparseBlockIdxBase.GetPhyAddr(), explicitBlockCount, blockShapeY_, visibleKvEnd);
                        } else {
                            residualBlockId = visibleKvEnd / blockShapeY_;
                        }
                        if (isL1) {
                            GbsaUnified::SliceL1ChunkRange<hasResidualBlock>(
                                gSparseBlockIdxBase, gSparseBlockIdxBase.GetPhyAddr(), explicitBlockCount,
                                residualBlockId, visibleKvEnd, blockShapeY_, span, sparseIdxBase,
                                localExplicitBlockCount, validKvTokens);
                        } else {
                            const bool hasBlockStart = (row == range.firstRow) && (range.firstBlock != 0U);
                            const bool hasBlockEnd = (row + 1U == range.rowEnd) && (range.lastBlock != 0U);
                            GbsaUnified::SliceL2RowRange<hasResidualBlock>(
                                gSparseBlockIdxBase, explicitBlockCount, visibleKvEnd, blockShapeY_, hasBlockStart,
                                hasBlockEnd, range.firstBlock, range.lastBlock, sparseIdxBase, localExplicitBlockCount,
                                validKvTokens);
                        }
                    }
                    task.tileCount = CeilDiv(validKvTokens, kvBaseTile_);
                    if (l1Phase == 2U && task.tileCount == 0U) {
                        // An empty middle chunk leaves the existing L1 partial untouched on both engines.
                        continue;
                    }
#ifdef __DAV_CUBE__
                    if (task.tileCount != 0U) {
                        task.gmOffsetKv = isPaged ? static_cast<uint64_t>(kvHeadIdx) *
                                                        GbsaLayoutHelper<kvFormat>::HeadStride(blockSize_, embed_) :
                                                    GetTensorOffset<kvFormat>(kvSeq, 0, kvHeadIdx, kvHeads_, embed_);
                        auto gmQTensor = tla::MakeTensor(gQ[gmOffsetQ], gmQLayout, Arch::PositionGM{});
                        blockMmadQK.loadQGM(gmQTensor, GemmCoord{groupSize, embed_, 0U});
                    }
#endif
#ifdef __DAV_VEC__
                    task.gmOffsetO = gmOffsetQ;
                    task.gmOffsetLse = GetLseOffset<qFormat>(qSeq, qTokenInBatch, qHeadStart, qHeads_);
                    task.fdPartialTaskId = 0U;
                    if (isL1) {
                        task.fdPartialTaskId = row - span.l1RowStart;
                        task.isFdPartial = l1Phase == 1U;
                    } else {
                        const uint32_t baseTask = cursor.rowStart + qTokenInBatch * kvHeads_ + kvHeadIdx;
                        task.isFdPartial = spanRows.FindPartial(baseTask, coreIdx, task.fdPartialTaskId);
                    }
                    if constexpr (isPaged) {
                        blockTable =
                            gBlockTable[static_cast<uint64_t>(cursor.nextBatch - 1U) * maxBlocksPerBatch_].GetPhyAddr();
                    }
                    // All tiles in a task share gm/gl. Only nonempty tasks can advance the stats ring.
                    task.taskStatsSlot = task.tileCount == 0U ? 0U : taskSeq++ % TASK_STATS_STAGES;
#endif
                    return true;
                }
                return false;
            };

            auto produceTile = [&](uint32_t sequence, uint32_t tileId) __aicore__ {
                GemmCoord shapeQK{groupSize, task.tileSize, embed_};
                const uint32_t sSlot = sequence % UB_S_OTMP_BUF_STAGES;
                Arch::CrossCoreFlag mm1ToSmFlag(sSlot);
#ifdef __DAV_CUBE__
                const uint32_t descSlot = sequence % KV_OFFSET_STAGES;
                auto gmKTensor = tla::MakeTensor(gK[task.gmOffsetKv], gmKLayout, Arch::PositionGM{});
                auto ubSLayout = tla::MakeLayout<ElementS, LayoutS>(rowNumRound, RoundUp(task.tileSize, 16U));
                auto ubS = tla::MakeTensor(ubSTensor[sSlot], ubSLayout, Arch::PositionUB{});
                blockMmadQK(gmKTensor, ubS, gSparseBlockIdx, shapeQK, sequence, kvBaseTile_, blockShapeY_,
                            l0AStageCursor, l0BStageCursor, mm1ToSmFlag, strideKVRow, gBlockTable, blockSize_,
                            kStride0_, localExplicitBlockCount, residualBlockId,
                            gKvOffsetInfo[static_cast<uint64_t>(descSlot) * kvOffsetTileWords], kvOffsetGroupWords,
                            KV_OFFSET_FLAG_BASE + descSlot);
                if (tileId + 1U == task.tileCount) {
                    // PV only needs P and V, so the next task can already overwrite the single Q buffer.
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
                }
                l0AStageCursor += qkKLoop;
                l0BStageCursor += CeilDiv(task.tileSize, static_cast<uint32_t>(BlockMmadQK::L0_TILE_N)) * qkKLoop;
#endif
#ifdef __DAV_VEC__
                epiloguePrepareKvOffsets.PrepareAhead(
                    gKvOffsetInfo, kvOffsetTileWords, gSparseBlockIdx[sparseIdxBase].GetPhyAddr(), blockTable, sequence,
                    tileId, task.tileCount, validKvTokens, localExplicitBlockCount, residualBlockId);
                const uint32_t pSlot = sequence % pL1BufNum_;
                Arch::CrossCoreFlag smToMm2Flag(pSlot + UB_S_OTMP_BUF_STAGES);
                auto l1PLayout = tla::MakeLayout<ElementP, LayoutTagL1P>(groupSize, task.tileSize);
                auto l1P = tla::MakeTensor(l1PTensor[pSlot], l1PLayout, Arch::PositionL1{});
                epilogueOnlineSoftmax(l1P, shapeQK, tileId == 0U, sSlot, pSlot, mm1ToSmFlag, smToMm2Flag,
                                      task.taskStatsSlot);
#endif
            };
            RunSpanPipeline(task, validKvTokens, kvBaseTile_, beginTask, produceTile, consumeTile);
            ReleaseSyncFlags<4, 4, 4>();
            return;
        }

        // Low precision and FP8 drain at each task and keep the original descriptor lookahead.
        GbsaUnified::HeadCursor cursor{};
        for (const __gm__ int32_t* secPtr = span.data; secPtr < span.end;) {
            GbsaUnified::CoreRange range{};
            uint32_t combines = 0U;
            const __gm__ GbsaMetadata::CombineSchedule* records = nullptr;
            if (isL1) {
                const GbsaUnified::L1Section sec{secPtr};
                secPtr = sec.Next();
                range = sec.ReadCoreRange(coreIdx);
            } else {
                const GbsaUnified::L2Section sec{secPtr};
                secPtr = sec.Next();
                range = sec.ReadCoreRange(coreIdx);
                combines = sec.Combines();
                records = combines != 0U ? sec.Records() : nullptr;
            }
            for (uint32_t row = range.firstRow; row < range.rowEnd; ++row) {
                if (!GbsaUnified::AdvanceHeadCursor<qFormat, kvFormat, isPaged>(
                        row, batch_, kvHeads_, tilingData->qSeqCapacity, tilingData->kvSeqCapacity, maxBlocksPerBatch_,
                        hasSequsedQ, hasSequsedKv, gCuSeqLengths, gCuSeqLengthsKv, gSequsedQ, gSequsedKv, gBlockTable,
                        cursor)) {
                    break;
                }
                const uint32_t batchIdx = cursor.nextBatch - 1U;
                const uint32_t kvHeadIdx = cursor.head;
                const uint32_t qTokenInBatch = row - cursor.headStart;
                const BatchSeqInfo& qSeq = cursor.qSeq;
                const BatchSeqInfo& kvSeq = cursor.kvSeq;
                const uint32_t qSeqlen = qSeq.actualLen;
                const uint32_t kvSeqlen = kvSeq.actualLen;
                const uint32_t qHeadStart = kvHeadIdx * groupSize;
                const uint32_t baseTask = cursor.rowStart + qTokenInBatch * kvHeads_ + kvHeadIdx;

                uint32_t fdPartialTaskId = 0U;
                uint32_t fdPartialCount = 0U;
                bool isFdPartial = false;
                if (isL1) {
                    fdPartialTaskId = row - span.l1RowStart;
                    isFdPartial = (l1Phase == 1U);
                } else if (combines != 0U && (range.HasBlockStart(row) || range.HasBlockEnd(row))) {
                    isFdPartial = GbsaFd::FindPartialTask(records, static_cast<int32_t>(combines), baseTask, coreIdx,
                                                          fdPartialTaskId, fdPartialCount);
                }

                const uint64_t gmOffsetQ = GetTensorOffset<qFormat>(qSeq, qTokenInBatch, qHeadStart, qHeads_, embed_);
                const uint64_t gmOffsetO = gmOffsetQ;
                const uint64_t gmOffsetLse = GetLseOffset<qFormat>(qSeq, qTokenInBatch, qHeadStart, qHeads_);

#ifdef __DAV_VEC__
                auto gmOLayoutTla = tla::MakeLayout<ElementO, LayoutO>(qBaseTile_, strideQHead);
                auto gmOTensorTla = tla::MakeTensor(gO[gmOffsetO], gmOLayoutTla, Arch::PositionGM{});
                auto gmLseLayoutTla = tla::MakeLayout<ElementLse, LayoutLse>(qBaseTile_, strideLseHead);
                auto gmLseTensorTla = tla::MakeTensor(gLse[gmOffsetLse], gmLseLayoutTla, Arch::PositionGM{});
                auto handleEmptyTask = [&]() __aicore__ {
                    if (l1Phase == 1U) {
                        epilogueRescaleO.WriteNeutralL1Stats(gPartialLse, fdPartialTaskId, groupSize,
                                                             tilingData->fdLseSubStride);
                    } else if (l1Phase == 2U) {
                        // Keep the partial accumulator from preceding L1 chunks untouched.
                    } else if (l1Phase == 3U) {
                        epilogueRescaleO.StoreFromL1Partial(gmOTensorTla, gmLseTensorTla,
                                                            GemmCoord{groupSize, embed_, 0}, gPartialO, gPartialLse,
                                                            fdPartialTaskId, tilingData->fdLseSubStride);
                    } else if (isFdPartial) {
                        epilogueRescaleO.WriteNeutralPartial(gPartialO, gPartialLse, fdPartialTaskId, groupSize, embed_,
                                                             tilingData->fdLseSubStride);
                    } else {
                        epilogueRescaleO.WriteEmptyOutput(gmOTensorTla, gmLseTensorTla,
                                                          GemmCoord{groupSize, embed_, 0});
                    }
                };
#endif
                if (qSeqlen == 0U || kvSeqlen == 0U || (isCausal && kvSeqlen < qSeqlen)) {
#ifdef __DAV_VEC__
                    handleEmptyTask();
#endif
                    continue;
                }

                const uint32_t globalQBlock = static_cast<uint32_t>(qSeq.storageStart) + qTokenInBatch;
                uint64_t sparseIdxBase =
                    static_cast<uint64_t>(kvHeadIdx) * qBlockNum_ * topK_ + static_cast<uint64_t>(globalQBlock) * topK_;
                const uint64_t countOffset = static_cast<uint64_t>(kvHeadIdx) * qBlockNum_ + globalQBlock;
                uint32_t explicitBlockCount = static_cast<uint32_t>(gSparseBlockCount.GetValue(countOffset));
                uint32_t visibleKvEnd = kvSeqlen;
                if constexpr (isCausal) {
                    visibleKvEnd = kvSeqlen - qSeqlen + qTokenInBatch + 1U;
                }
                auto gSparseBlockIdxBase = gSparseBlockIdx[sparseIdxBase];
                if constexpr (!hasResidualBlock) {
                    explicitBlockCount = GbsaSparseGeometry::VisibleBlockCount(
                        gSparseBlockIdxBase.GetPhyAddr(), explicitBlockCount, blockShapeY_, visibleKvEnd);
                }
                uint32_t residualBlockId = 0U;
                if constexpr (hasResidualBlock) {
                    residualBlockId = visibleKvEnd / blockShapeY_;
                }
                uint32_t localExplicitBlockCount = 0U;
                uint32_t validKvTokens = 0U;
                if (isL1) {
                    GbsaUnified::SliceL1ChunkRange<hasResidualBlock>(
                        gSparseBlockIdxBase, gSparseBlockIdxBase.GetPhyAddr(), explicitBlockCount, residualBlockId,
                        visibleKvEnd, blockShapeY_, span, sparseIdxBase, localExplicitBlockCount, validKvTokens);
                } else {
                    const bool hasBlockStart = range.HasBlockStart(row);
                    const bool hasBlockEnd = range.HasBlockEnd(row);
                    GbsaUnified::SliceL2RowRange<hasResidualBlock>(
                        gSparseBlockIdxBase, explicitBlockCount, visibleKvEnd, blockShapeY_, hasBlockStart, hasBlockEnd,
                        range.firstBlock, range.lastBlock, sparseIdxBase, localExplicitBlockCount, validKvTokens);
                }

                AscendC::GlobalTensor<int32_t> gBatchBlockTable;
                if constexpr (isPaged) {
                    gBatchBlockTable = gBlockTable[static_cast<uint64_t>(batchIdx) * maxBlocksPerBatch_];
                }
                auto gTaskSparseBlockIdx = gSparseBlockIdx[sparseIdxBase];
                const uint32_t kvSLoopNum = CeilDiv(validKvTokens, kvBaseTile_);
                const uint32_t rowNum = groupSize;
                const uint32_t rowNumRound = RoundUp(rowNum, 16);

                if (kvSLoopNum == 0U) {
#ifdef __DAV_VEC__
                    handleEmptyTask();
#endif
                    continue;
                }

                const uint32_t lastKvTileSize = validKvTokens - (kvSLoopNum - 1U) * kvBaseTile_;
                const uint32_t lastMm1L0AStages = mm1L0ATotalStages_;
                const uint32_t lastMm1L0BStages =
                    CeilDiv(lastKvTileSize, static_cast<uint32_t>(BlockMmadQK::L0_TILE_N)) *
                    CeilDiv(embed_, static_cast<uint32_t>(BlockMmadQK::L0_TILE_K));

#ifdef __DAV_CUBE__
                const uint64_t gmOffsetKv = isPaged ? static_cast<uint64_t>(kvHeadIdx) *
                                                          GbsaLayoutHelper<kvFormat>::HeadStride(blockSize_, embed_) :
                                                      GetTensorOffset<kvFormat>(kvSeq, 0, kvHeadIdx, kvHeads_, embed_);
                auto gmQLayoutTla = tla::MakeLayout<ElementQ, LayoutQ>(qBaseTile_, strideQHead);
                auto gmQTensorTla = tla::MakeTensor(gQ[gmOffsetQ], gmQLayoutTla, Arch::PositionGM{});
                GemmCoord actualBlockShapeQ{rowNum, embed_, 0};
                blockMmadQK.loadQGM(gmQTensorTla, actualBlockShapeQ);
#endif
#ifdef __DAV_VEC__
                for (uint32_t prepareIdx = 0; prepareIdx < min(kvSLoopNum, KV_OFFSET_PRE_LAUNCH); ++prepareIdx) {
                    const uint32_t flag = KV_OFFSET_FLAG_BASE + prepareIdx % KV_OFFSET_STAGES;
                    AscendC::CrossCoreWaitFlag<4, PIPE_S>(flag);
                    epiloguePrepareKvOffsets(
                        gKvOffsetInfo[static_cast<uint64_t>(prepareIdx % KV_OFFSET_STAGES) * kvOffsetTileWords],
                        gTaskSparseBlockIdx.GetPhyAddr(), isPaged ? gBatchBlockTable.GetPhyAddr() : nullptr, prepareIdx,
                        min(kvBaseTile_, validKvTokens - prepareIdx * kvBaseTile_), localExplicitBlockCount,
                        residualBlockId);
                    AscendC::CrossCoreSetFlag<4, PIPE_MTE3>(flag);
                }
#endif
                for (uint32_t kvBlockIdx = 0; kvBlockIdx < kvSLoopNum + PRE_LAUNCH; kvBlockIdx++) {
#ifdef __DAV_VEC__
                    if (kvBlockIdx + KV_OFFSET_PRE_LAUNCH < kvSLoopNum) {
                        const uint32_t prepareIdx = kvBlockIdx + KV_OFFSET_PRE_LAUNCH;
                        const uint32_t flag = KV_OFFSET_FLAG_BASE + prepareIdx % KV_OFFSET_STAGES;
                        AscendC::CrossCoreWaitFlag<4, PIPE_S>(flag);
                        epiloguePrepareKvOffsets(
                            gKvOffsetInfo[static_cast<uint64_t>(prepareIdx % KV_OFFSET_STAGES) * kvOffsetTileWords],
                            gTaskSparseBlockIdx.GetPhyAddr(), isPaged ? gBatchBlockTable.GetPhyAddr() : nullptr,
                            prepareIdx, min(kvBaseTile_, validKvTokens - prepareIdx * kvBaseTile_),
                            localExplicitBlockCount, residualBlockId);
                        AscendC::CrossCoreSetFlag<4, PIPE_MTE3>(flag);
                    }
#endif
                    if (kvBlockIdx < kvSLoopNum) {
                        uint32_t kvSTileSizeAct = min(kvBaseTile_, validKvTokens - kvBlockIdx * kvBaseTile_);

                        GemmCoord actualBlockShapeQK{rowNum, kvSTileSizeAct, embed_};
                        uint32_t ubSBufId = kvBlockIdx % UB_S_OTMP_BUF_STAGES;
                        auto ubSLayoutTla =
                            tla::MakeLayout<ElementS, LayoutS>(rowNumRound, RoundUp(kvSTileSizeAct, 16));
                        auto ubSTensorTla = tla::MakeTensor(ubSTensor[ubSBufId], ubSLayoutTla, Arch::PositionUB{});
                        uint32_t Mm1ToSmFlagId = ubSBufId;
                        Arch::CrossCoreFlag mm1ToSmFlag(Mm1ToSmFlagId);

#ifdef __DAV_CUBE__
                        const uint32_t sparseFlag = KV_OFFSET_FLAG_BASE + kvBlockIdx % KV_OFFSET_STAGES;
                        auto gmKLayoutTla = tla::MakeLayout<ElementK, LayoutK>(strideKVRow, kvBaseTile_);
                        auto gmKTensorTla = tla::MakeTensor(gK[gmOffsetKv], gmKLayoutTla, Arch::PositionGM{});

                        uint64_t prefixSumL0AStages = CalcCrossMm1Mm2PrefixSumL0ABStages(
                            kvBlockIdx, mm1L0ATotalStages_, lastMm1L0AStages, mm2L0ATotalStages_, kvSLoopNum, true);
                        uint64_t prefixSumL0BStages = CalcCrossMm1Mm2PrefixSumL0ABStages(
                            kvBlockIdx, mm1L0BTotalStages_, lastMm1L0BStages, mm2L0BTotalStages_, kvSLoopNum, true);
                        blockMmadQK(
                            gmKTensorTla, ubSTensorTla, gTaskSparseBlockIdx, actualBlockShapeQK, kvBlockIdx,
                            kvBaseTile_, blockShapeY_, prefixSumL0AStages, prefixSumL0BStages, mm1ToSmFlag, strideKVRow,
                            gBatchBlockTable, blockSize_, kStride0_, localExplicitBlockCount, residualBlockId,
                            gKvOffsetInfo[static_cast<uint64_t>(kvBlockIdx % KV_OFFSET_STAGES) * kvOffsetTileWords],
                            kvOffsetGroupWords, sparseFlag);
                        if (kvBlockIdx == kvSLoopNum - 1)
                            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
#endif
                        uint32_t l1PBufId = kvBlockIdx % pL1BufNum_;
                        uint32_t smToMm2FlagId = l1PBufId + UB_S_OTMP_BUF_STAGES;
                        Arch::CrossCoreFlag smToMm2Flag(smToMm2FlagId);
                        auto l1PLayoutTla = tla::MakeLayout<ElementP, NpuArch::layout::zN>(rowNum, kvSTileSizeAct);
                        auto l1PTensorTla = tla::MakeTensor(l1PTensor[l1PBufId], l1PLayoutTla, Arch::PositionL1{});

#ifdef __DAV_VEC__
                        epilogueOnlineSoftmax(l1PTensorTla, actualBlockShapeQK, (kvBlockIdx == 0), ubSBufId, l1PBufId,
                                              mm1ToSmFlag, smToMm2Flag);
#endif
                    }
                    if (kvBlockIdx >= PRE_LAUNCH) {
                        uint32_t kvBlockIdxDe = kvBlockIdx - PRE_LAUNCH;
                        uint32_t kvSTileSizeAct = min(kvBaseTile_, validKvTokens - kvBlockIdxDe * kvBaseTile_);

                        GemmCoord actualBlockShapePV{rowNum, embed_, kvSTileSizeAct};
                        uint32_t ubOTmpBufId = kvBlockIdxDe % uBufTileHelper_.loUbBufNum;
                        uint32_t Mm2ToReFlagId = ubOTmpBufId + UB_S_OTMP_BUF_STAGES + pL1BufNum_;

#ifdef __DAV_CUBE__
                        uint32_t l1PBufId = kvBlockIdxDe % pL1BufNum_;
                        auto ubOTmpLayoutTla = tla::MakeLayout<ElementOTmp, LayoutOTmp>(rowNumRound, embedRound);
                        auto ubOTmpTensorTla =
                            tla::MakeTensor(ubOTmpTensor[ubOTmpBufId], ubOTmpLayoutTla, Arch::PositionUB{});
                        uint32_t smToMm2FlagId = l1PBufId + UB_S_OTMP_BUF_STAGES;
                        Arch::CrossCoreFlag smToMm2Flag(smToMm2FlagId);
                        Arch::CrossCoreFlag mm2ToReFlag(Mm2ToReFlagId);

                        auto gmVLayoutTla = tla::MakeLayout<ElementV, LayoutV>(kvBaseTile_, strideKVRow);
                        auto gmVTensorTla = tla::MakeTensor(gV[gmOffsetKv], gmVLayoutTla, Arch::PositionGM{});

                        uint64_t prefixSumL0AStages = CalcCrossMm1Mm2PrefixSumL0ABStages(
                            kvBlockIdxDe, mm1L0ATotalStages_, lastMm1L0AStages, mm2L0ATotalStages_, kvSLoopNum, false);
                        uint64_t prefixSumL0BStages = CalcCrossMm1Mm2PrefixSumL0ABStages(
                            kvBlockIdxDe, mm1L0BTotalStages_, lastMm1L0BStages, mm2L0BTotalStages_, kvSLoopNum, false);
                        if (uBufTileHelper_.loGmTransit) {
                            auto gmLoLayout = tla::MakeLayout<ElementOTmp, LayoutOTmp>(rowNumRound, embedRound);
                            auto gmLoTensor =
                                tla::MakeTensor(gLo[ubOTmpBufId * loTileElems], gmLoLayout, Arch::PositionGM{});
                            blockMmadPV(gmVTensorTla, gmLoTensor, gTaskSparseBlockIdx, actualBlockShapePV, kvBlockIdxDe,
                                        kvBaseTile_, blockShapeY_, prefixSumL0AStages, prefixSumL0BStages, smToMm2Flag,
                                        mm2ToReFlag, strideKVRow, gBatchBlockTable, blockSize_, vStride0_,
                                        localExplicitBlockCount, residualBlockId,
                                        gKvOffsetInfo[static_cast<uint64_t>(kvBlockIdxDe % KV_OFFSET_STAGES) *
                                                      kvOffsetTileWords],
                                        kvOffsetGroupWords, mm1L1TileN_);
                        } else {
                            blockMmadPV(gmVTensorTla, ubOTmpTensorTla, gTaskSparseBlockIdx, actualBlockShapePV,
                                        kvBlockIdxDe, kvBaseTile_, blockShapeY_, prefixSumL0AStages, prefixSumL0BStages,
                                        smToMm2Flag, mm2ToReFlag, strideKVRow, gBatchBlockTable, blockSize_, vStride0_,
                                        localExplicitBlockCount, residualBlockId,
                                        gKvOffsetInfo[static_cast<uint64_t>(kvBlockIdxDe % KV_OFFSET_STAGES) *
                                                      kvOffsetTileWords],
                                        kvOffsetGroupWords, mm1L1TileN_);
                        }
#endif
#ifdef __DAV_VEC__
                        Arch::CrossCoreFlag mm2ToReFlag(Mm2ToReFlagId);
                        uint32_t curTileMod = kvBlockIdxDe % (PRE_LAUNCH + 1);
                        if (l1Phase >= 2U) {
                            epilogueRescaleO.ProcessL1(
                                gmOTensorTla, gmLseTensorTla, actualBlockShapePV, curTileMod, kvBlockIdxDe,
                                (kvBlockIdxDe == 0U), (kvBlockIdxDe == kvSLoopNum - 1U), mm2ToReFlag, gPartialO,
                                gPartialLse, fdPartialTaskId, tilingData->fdLseSubStride, l1Phase == 3U);
                        } else if (isFdPartial) {
                            epilogueRescaleO.ProcessPartial(gmOTensorTla, gmLseTensorTla, actualBlockShapePV,
                                                            curTileMod, kvBlockIdxDe, (kvBlockIdxDe == 0U),
                                                            (kvBlockIdxDe == kvSLoopNum - 1U), mm2ToReFlag, gPartialO,
                                                            gPartialLse, fdPartialTaskId, tilingData->fdLseSubStride);
                        } else {
                            epilogueRescaleO(gmOTensorTla, gmLseTensorTla, actualBlockShapePV, curTileMod, kvBlockIdxDe,
                                             (kvBlockIdxDe == 0U), (kvBlockIdxDe == kvSLoopNum - 1U), mm2ToReFlag);
                        }
#endif
                    }
                }
            }
        }
        ReleaseSyncFlags<4, 4, 4>();
    }
    __aicore__ inline void FetchBaseShapeInfo(
        const GenericBlockSparseAttn::GenericBlockSparseAttentionTilingData* tilingData)
    {
        batch_ = tilingData->batch;
        qHeads_ = tilingData->numHeads;
        kvHeads_ = tilingData->kvHeads;
        embed_ = tilingData->embeddingSize;
        blockShapeY_ = tilingData->blockShapeY;
        blockShapeX_ = tilingData->blockShapeX;
        blockSize_ = tilingData->blockSize;
        qBlockNum_ = tilingData->qBlockNum;
        topK_ = tilingData->topK;
        maxBlocksPerBatch_ = tilingData->maxBlocksPerBatch;
        scaleValue_ = tilingData->scaleValue;
        groupSize_ = tilingData->groupSize;
        qBaseTile_ = tilingData->baseTileInfo.qBaseTile;
        kvBaseTile_ = tilingData->baseTileInfo.kvBaseTile;
        kStride0_ = tilingData->kStride0;
        vStride0_ = tilingData->vStride0;
        isConsistentTopk_ = tilingData->isConsistentTopk;
    }

    __aicore__ inline void CalcOnChipBufTileInfo(
        const GenericBlockSparseAttn::GenericBlockSparseAttentionTilingData* tilingData)
    {
        mm1L1TileM_ = tilingData->mmPhaseL1TileInfo.mm1L1TileM;
        mm1L1TileN_ = tilingData->mmPhaseL1TileInfo.mm1L1TileN;
        mm1L1TileKLeft_ = tilingData->mmPhaseL1TileInfo.mm1L1TileKLeft;
        mm1L1TileKRight_ = tilingData->mmPhaseL1TileInfo.mm1L1TileKRight;
        mm2L1TileM_ = tilingData->mmPhaseL1TileInfo.mm2L1TileM;
        mm2L1TileN_ = tilingData->mmPhaseL1TileInfo.mm2L1TileN;
        mm2L1TileKLeft_ = tilingData->mmPhaseL1TileInfo.mm2L1TileKLeft;
        mm2L1TileKRight_ = tilingData->mmPhaseL1TileInfo.mm2L1TileKRight;
        qL1BufNum_ = tilingData->mmPhaseL1TileInfo.qL1BufNum;
        kL1BufNum_ = tilingData->mmPhaseL1TileInfo.kL1BufNum;
        vL1BufNum_ = tilingData->mmPhaseL1TileInfo.vL1BufNum;
        pL1BufNum_ = tilingData->mmPhaseL1TileInfo.pL1BufNum;
        Gemm::Block::Mm1L1TileHelper mm1L1TileHelper(mm1L1TileM_, mm1L1TileN_, mm1L1TileKLeft_, mm1L1TileKRight_,
                                                     qL1BufNum_, kL1BufNum_);
        mm1L1TileHelper_ = mm1L1TileHelper;
        Gemm::Block::Mm2L1TileHelper mm2L1TileHelper(mm2L1TileM_, mm2L1TileN_, mm2L1TileKLeft_, mm2L1TileKRight_,
                                                     pL1BufNum_, vL1BufNum_);
        mm2L1TileHelper_ = mm2L1TileHelper;
        mm2L1AddrStart_ = mm1L1TileM_ * mm1L1TileKLeft_ * qL1BufNum_ * sizeof(ElementQ) +
                          mm1L1TileKRight_ * mm1L1TileN_ * kL1BufNum_ * sizeof(ElementK);
        if constexpr (CROSS_TASK) {
            return; // Span scheduling advances the L0 rings in issue order.
        }
        uint32_t mL0LoopQK = CeilDiv(groupSize_, static_cast<uint32_t>(BlockMmadQK::L0_TILE_M));
        uint32_t mL0LoopPV = CeilDiv(groupSize_, static_cast<uint32_t>(BlockMmadPV::L0_TILE_M));
        const uint32_t qkKLoop = CeilDiv(embed_, static_cast<uint32_t>(BlockMmadQK::L0_TILE_K));
        const uint32_t pvKLoop = CeilDiv(kvBaseTile_, static_cast<uint32_t>(BlockMmadPV::L0_TILE_K));
        mm1L0ATotalStages_ = mL0LoopQK * qkKLoop;
        mm1L0BTotalStages_ = CeilDiv(kvBaseTile_, static_cast<uint32_t>(BlockMmadQK::L0_TILE_N)) * qkKLoop;
        mm2L0ATotalStages_ = mL0LoopPV * pvKLoop;
        mm2L0BTotalStages_ = pvKLoop * CeilDiv(embed_, static_cast<uint32_t>(BlockMmadPV::L0_TILE_N));
    }

    __aicore__ inline uint64_t CalcCrossMm1Mm2PrefixSumL0ABStages(uint32_t kvBlockIdx, uint32_t singleMm1L0Stages,
                                                                  uint32_t lastMm1L0Stages, uint32_t singleMm2L0Stages,
                                                                  uint32_t kvSLoopNum, bool isCurPhaseMm1)
    {
        uint64_t prefixSumStages;
        if (isCurPhaseMm1) {
            const uint32_t launchedMm2Num = kvBlockIdx > PRE_LAUNCH ? kvBlockIdx - PRE_LAUNCH : 0U;
            prefixSumStages = static_cast<uint64_t>(kvBlockIdx) * singleMm1L0Stages +
                              static_cast<uint64_t>(launchedMm2Num) * singleMm2L0Stages;
        } else {
            const uint32_t desiredMm1Num = kvBlockIdx + PRE_LAUNCH + 1U;
            const uint32_t launchedMm1Num = desiredMm1Num < kvSLoopNum ? desiredMm1Num : kvSLoopNum;
            uint64_t launchedMm1Stages = static_cast<uint64_t>(launchedMm1Num) * singleMm1L0Stages;
            if (launchedMm1Num == kvSLoopNum) {
                launchedMm1Stages = static_cast<uint64_t>(kvSLoopNum - 1U) * singleMm1L0Stages + lastMm1L0Stages;
            }
            prefixSumStages = launchedMm1Stages + static_cast<uint64_t>(kvBlockIdx) * singleMm2L0Stages;
        }
        return prefixSumStages;
    }

    __aicore__ inline void CalcUBufTileInfo()
    {
        constexpr uint32_t VECTOR_SUB_CORE_NUM = 2U;
        // P is stored in NZ format: even an 8-row sub-core tile occupies 16 rows.
        const uint32_t qBaseTilePerSubCore = RoundUp(qBaseTile_ / VECTOR_SUB_CORE_NUM, 16U);
        constexpr uint32_t statsRows = Epilogue::Block::UBufTileHelper::STATS_ROW_NUM;
        uint32_t kvBaseTilePerSubCore = RoundUp(kvBaseTile_, 32);
        uint32_t embedPerSubCore = RoundUp(embed_, 32);
        // D in (128, 256] with qBaseTile=128 cannot hold two complete LO
        // buffers in the 248-KB usable UB budget. In that case LO is single
        // buffered; the MM2/rescale cross-core flag serializes its reuse.
        const bool loGmTransit = embed_ > 256U && qBaseTile_ > 64U;
        const uint32_t loUbBufNum = !loGmTransit && embed_ > 128U && qBaseTile_ > 64U ? 1U : UB_S_OTMP_BUF_STAGES;
        uint32_t sStartOffset = 0;
        uint32_t pStartOffset =
            sStartOffset + qBaseTilePerSubCore * kvBaseTilePerSubCore * sizeof(ElementS) * UB_S_OTMP_BUF_STAGES;
        uint32_t loStartOffset =
            pStartOffset + qBaseTilePerSubCore * kvBaseTilePerSubCore * sizeof(ElementP) * UB_S_OTMP_BUF_STAGES;
        uint32_t goStartOffset;
        if constexpr (CROSS_TASK) {
            const uint32_t rowBytes = qBaseTilePerSubCore * embedPerSubCore * sizeof(ElementOTmp);
            goStartOffset = loStartOffset + (loGmTransit ? 0U : rowBytes * loUbBufNum);
        } else {
            goStartOffset = loStartOffset + qBaseTilePerSubCore * embedPerSubCore * sizeof(ElementOTmp) * loUbBufNum;
        }
        uint32_t lmStartOffset = goStartOffset + qBaseTilePerSubCore * embedPerSubCore * sizeof(ElementOTmp);
        uint32_t gmStartOffset = lmStartOffset + statsRows * sizeof(float);
        uint32_t dmStartOffset = gmStartOffset + statsRows * sizeof(float) * TASK_STATS_STAGES;
        uint32_t llStartOffset = dmStartOffset + statsRows * (PRE_LAUNCH + 1) * sizeof(float);
        uint32_t glStartOffset = llStartOffset + statsRows * sizeof(float);
        uint32_t lseStartOffset = glStartOffset + statsRows * sizeof(float) * TASK_STATS_STAGES;
        uint32_t maskStartOffset = lseStartOffset + statsRows * 32U;
        if constexpr (CROSS_TASK) {
            // The next task may already own gm/dm. Reserve previous LSE and both merge weights.
            maskStartOffset += 3U * statsRows * sizeof(float);
        }
        constexpr uint32_t usableUbBytes = 248U * 1024U;
        const uint32_t kvOffsetGroupBytes =
            CalcKvOffsetGroupWords<isPaged>(mm1L1TileN_, blockShapeY_) * sizeof(uint64_t);
        // Preserve the resident LO layout when a second descriptor group does not fit.
        const uint32_t kvOffsetUbBufNum =
            loGmTransit || maskStartOffset + 2U * kvOffsetGroupBytes <= usableUbBytes ? 2U : 1U;

        uint32_t loUbRowNum = qBaseTilePerSubCore;
        if (loGmTransit) {
            // Keep GO resident. Allocate all remaining usable UB to two row chunks of LO.
            const uint32_t statsBytes = maskStartOffset - lmStartOffset;
            const uint32_t maskBytes =
                max(qBaseTilePerSubCore * kvBaseTilePerSubCore, kvOffsetGroupBytes * kvOffsetUbBufNum);
            if constexpr (!CROSS_TASK) {
                goStartOffset = loStartOffset;
                lmStartOffset = goStartOffset + qBaseTilePerSubCore * embedPerSubCore * sizeof(ElementOTmp);
                gmStartOffset = lmStartOffset + statsRows * sizeof(float);
                dmStartOffset = gmStartOffset + statsRows * sizeof(float) * TASK_STATS_STAGES;
                llStartOffset = dmStartOffset + statsRows * (PRE_LAUNCH + 1) * sizeof(float);
                glStartOffset = llStartOffset + statsRows * sizeof(float);
                lseStartOffset = glStartOffset + statsRows * sizeof(float) * TASK_STATS_STAGES;
                maskStartOffset = lmStartOffset + statsBytes;
            }
            loStartOffset = maskStartOffset + maskBytes;
            loUbRowNum = min(qBaseTilePerSubCore,
                             (usableUbBytes - loStartOffset) / (embedPerSubCore * sizeof(ElementOTmp) * loUbBufNum));
        }

        uBufTileHelper_ = Epilogue::Block::UBufTileHelper(qBaseTilePerSubCore, kvBaseTilePerSubCore, embedPerSubCore,
                                                          sStartOffset, pStartOffset, loStartOffset, goStartOffset,
                                                          lmStartOffset, gmStartOffset, dmStartOffset, llStartOffset,
                                                          glStartOffset, lseStartOffset, maskStartOffset, loUbBufNum);
        uBufTileHelper_.loUbRowNum = loUbRowNum;
        uBufTileHelper_.loGmTransit = loGmTransit;
        uBufTileHelper_.kvOffsetUbBufNum = kvOffsetUbBufNum;
#ifdef __DAV_VEC__
        if constexpr (CROSS_TASK) {
            mergeOffset_ = maskStartOffset - 3U * statsRows * sizeof(float);
            const uint32_t partialStart = maskStartOffset + max(qBaseTilePerSubCore * kvBaseTilePerSubCore,
                                                                kvOffsetGroupBytes * kvOffsetUbBufNum);
            const uint32_t rowBufferBytes = qBaseTilePerSubCore * embedPerSubCore * sizeof(ElementOTmp);
            partialOOffset_ = !loGmTransit && partialStart + rowBufferBytes <= usableUbBytes ? partialStart : 0U;
        }
#endif
    }

    __aicore__ inline void InitCrossCoreDstBuf(AscendC::LocalTensor<ElementP> (&l1PTensor)[MAX_CROSS_CORE_BUF_STAGES],
                                               AscendC::LocalTensor<ElementS> (&ubSTensor)[UB_S_OTMP_BUF_STAGES],
                                               AscendC::LocalTensor<ElementOTmp> (&ubOTmpTensor)[UB_S_OTMP_BUF_STAGES])
    {
        for (uint32_t i = 0; i < pL1BufNum_; i++) {
            l1PTensor[i] = resource.l1Buf.template GetBufferByByte<ElementP>(
                mm2L1AddrStart_ + mm2L1TileM_ * mm2L1TileKLeft_ * sizeof(ElementP) * i);
        }
        for (uint32_t i = 0; i < UB_S_OTMP_BUF_STAGES; i++) {
            ubSTensor[i] = resource.ubBuf.template GetBufferByByte<ElementS>(
                uBufTileHelper_.sStartOffset +
                uBufTileHelper_.qBaseTilePerSubCore * uBufTileHelper_.kvBaseTilePerSubCore * sizeof(ElementS) * i);
            ubOTmpTensor[i] = resource.ubBuf.template GetBufferByByte<ElementOTmp>(
                uBufTileHelper_.loStartOffset + uBufTileHelper_.loUbRowNum * uBufTileHelper_.embedPerSubCore *
                                                    sizeof(ElementOTmp) * (i % uBufTileHelper_.loUbBufNum));
        }
    }

    template <uint32_t MM1_SM_MODE, uint32_t MM2_RE_MODE, uint32_t SM_MM2_MODE>
    __aicore__ inline void InitSyncFlags()
    {
#ifdef __DAV_CUBE__
        for (uint32_t i = 0; i < KV_OFFSET_STAGES; ++i) {
            AscendC::CrossCoreSetFlag<4, PIPE_S>(KV_OFFSET_FLAG_BASE + i);
            AscendC::CrossCoreSetFlag<4, PIPE_S>(KV_OFFSET_FLAG_BASE + i + 16U);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID2);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID3);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID4);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID2);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID3);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID2);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID3);
        if constexpr (SM_MM2_MODE == 4U) {
            AscendC::CrossCoreSetFlag<SM_MM2_MODE, PIPE_MTE1>(2);
            AscendC::CrossCoreSetFlag<SM_MM2_MODE, PIPE_MTE1>(18);
            AscendC::CrossCoreSetFlag<SM_MM2_MODE, PIPE_MTE1>(3);
            AscendC::CrossCoreSetFlag<SM_MM2_MODE, PIPE_MTE1>(19);
            AscendC::CrossCoreSetFlag<SM_MM2_MODE, PIPE_MTE1>(4);
            AscendC::CrossCoreSetFlag<SM_MM2_MODE, PIPE_MTE1>(20);
        }
#endif
#ifdef __DAV_VEC__
        // Seed the descriptor scratch buffer's first-use completion event.
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID5);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID6);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID1);
        if constexpr (MM1_SM_MODE == 4U) {
            AscendC::CrossCoreSetFlag<MM1_SM_MODE, PIPE_V>(0);
            AscendC::CrossCoreSetFlag<MM1_SM_MODE, PIPE_V>(1);
        }
        if constexpr (MM2_RE_MODE == 4U) {
            AscendC::CrossCoreSetFlag<MM2_RE_MODE, PIPE_V>(5);
            AscendC::CrossCoreSetFlag<MM2_RE_MODE, PIPE_V>(6);
        }
#endif
    }

    template <uint32_t MM1_SM_MODE, uint32_t MM2_RE_MODE, uint32_t SM_MM2_MODE>
    __aicore__ inline void ReleaseSyncFlags()
    {
#ifdef __DAV_CUBE__
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID4);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID3);
        if constexpr (MM1_SM_MODE == 4U) {
            AscendC::CrossCoreWaitFlag<MM1_SM_MODE, PIPE_FIX>(0);
            AscendC::CrossCoreWaitFlag<MM1_SM_MODE, PIPE_FIX>(1);
            AscendC::CrossCoreWaitFlag<MM1_SM_MODE, PIPE_FIX>(16);
            AscendC::CrossCoreWaitFlag<MM1_SM_MODE, PIPE_FIX>(17);
        }
        if constexpr (MM2_RE_MODE == 4U) {
            AscendC::CrossCoreWaitFlag<MM2_RE_MODE, PIPE_FIX>(5);
            AscendC::CrossCoreWaitFlag<MM2_RE_MODE, PIPE_FIX>(21);
            AscendC::CrossCoreWaitFlag<MM2_RE_MODE, PIPE_FIX>(6);
            AscendC::CrossCoreWaitFlag<MM2_RE_MODE, PIPE_FIX>(22);
        }
#endif
#ifdef __DAV_VEC__
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID5);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID6);
        for (uint32_t i = 0; i < KV_OFFSET_STAGES; ++i) {
            AscendC::CrossCoreWaitFlag<4, PIPE_S>(KV_OFFSET_FLAG_BASE + i);
        }
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID1);
        if constexpr (SM_MM2_MODE == 4U) {
            AscendC::CrossCoreWaitFlag<SM_MM2_MODE, PIPE_MTE3>(2);
            AscendC::CrossCoreWaitFlag<SM_MM2_MODE, PIPE_MTE3>(3);
            AscendC::CrossCoreWaitFlag<SM_MM2_MODE, PIPE_MTE3>(4);
        }
#endif
        AscendC::PipeBarrier<PIPE_ALL>();
    }

private:
    Arch::Resource<ArchTag> resource;
    // basic shape info
    uint32_t batch_;
    uint32_t qHeads_;
    uint32_t kvHeads_;
    uint32_t embed_;
    uint32_t blockShapeY_;
    uint32_t blockShapeX_;
    uint32_t blockSize_;
    uint32_t qBlockNum_;
    uint32_t topK_;
    uint32_t maxBlocksPerBatch_;
    float scaleValue_;
    uint32_t groupSize_;
    // PA_BBND page base strides (elements); may exceed blockSize*Nkv*D when dim0 is strided.
    uint64_t kStride0_;
    uint64_t vStride0_;
    uint32_t isConsistentTopk_;
    // base tile info
    uint32_t qBaseTile_;
    uint32_t kvBaseTile_;
    // L1 tile info
    uint32_t mm1L1TileM_;
    uint32_t mm1L1TileN_;
    uint32_t mm1L1TileKLeft_;
    uint32_t mm1L1TileKRight_;
    uint32_t mm2L1TileM_;
    uint32_t mm2L1TileN_;
    uint32_t mm2L1TileKLeft_;
    uint32_t mm2L1TileKRight_;
    uint32_t qL1BufNum_;
    uint32_t kL1BufNum_;
    uint32_t vL1BufNum_;
    uint32_t pL1BufNum_;
    uint32_t mm1L0ATotalStages_;
    uint32_t mm1L0BTotalStages_;
    uint32_t mm2L0ATotalStages_;
    uint32_t mm2L0BTotalStages_;
    uint32_t mm2L1AddrStart_ = 0;
    Gemm::Block::Mm1L1TileHelper mm1L1TileHelper_;
    Gemm::Block::Mm2L1TileHelper mm2L1TileHelper_;
    Epilogue::Block::UBufTileHelper uBufTileHelper_;
#ifdef __DAV_VEC__
    // Only the vector consumer needs the extra L1 merge buffers.
    uint32_t mergeOffset_;
    uint32_t partialOOffset_;
#endif
};

} // namespace GbsaKernelArch35
