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
#include "../generic_block_sparse_attention_fd_utils.h"
#include "../gbsa_unified_section_utils.hpp"
#include "gbsa_fd_combine_arch35.h"

using namespace NpuArch;
using namespace tla;

namespace GbsaKernelArch35 {

// Isolated path for maskType=3 (union exactMask / DN). ND stays in
// generic_block_sparse_attention_kernel_arch35.h (GbsaRegularKernelArch35).
// isFp8 selects FP8 QKV/P physical-row / UB budget paths; O always comes from Rescale.
template <class EpiloguePrepareKvOffsets, class BlockMmadQK, class EpilogueOnlineSoftmax, class BlockMmadPV,
          class EpilogueRescaleO, Format qFormat, Format kvFormat, bool isPaged, bool isFp8>
class GbsaUnionKernelArch35 {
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

    // DN: K * Q^T — Q as B, K as A.
    using LayoutQ = layout::ColumnMajor;
    using LayoutK = layout::RowMajor;
    using LayoutS = typename EpilogueOnlineSoftmax::LayoutSType;
    using LayoutP = layout::RowMajor;
    using LayoutV = layout::RowMajor;
    using LayoutO = layout::RowMajor;
    using LayoutOTmp = layout::RowMajor;
    using LayoutLse = layout::RowMajor;

    using LayoutTagL1P = typename BlockMmadPV::LayoutTagL1A;

    static constexpr uint32_t PRE_LAUNCH = 2;
    static constexpr uint32_t KV_OFFSET_PRE_LAUNCH = 2;
    static constexpr uint32_t MAX_UNION_SIZE = 16U;
    static constexpr uint32_t MAX_CROSS_CORE_BUF_STAGES = PRE_LAUNCH + 1;
    static constexpr uint32_t UB_S_OTMP_BUF_STAGES = 2;
    static constexpr uint32_t QUANT_TYPE =
        isFp8 ? static_cast<uint32_t>(GbsaSchedule::QUANT_FP8) : static_cast<uint32_t>(GbsaSchedule::QUANT_NONE);

    __aicore__ inline GbsaUnionKernelArch35() {}

    __aicore__ inline void operator()(GbsaKernelParamsArch35 const& params)
    {
        GET_TILING_DATA_WITH_STRUCT(GenericBlockSparseAttn::GenericBlockSparseAttentionTilingData, tilingDataLocal,
                                    params.tiling);
        const GenericBlockSparseAttn::GenericBlockSparseAttentionTilingData* tilingData = &tilingDataLocal;
        __gm__ const auto* meta = reinterpret_cast<__gm__ const GbsaMetadata::Metadata*>(params.metaData);
        const uint32_t coreNum = AscendC::GetBlockNum();
        if (!GbsaFd::ValidateMetadata<false, QUANT_TYPE, GbsaSchedule::MASK_UNION>(meta, tilingData, coreNum)) {
            return;
        }
        FetchBaseShapeInfo(tilingData);
        CalcOnChipBufTileInfo(tilingData);
        CalcUBufTileInfo();
#ifdef __DAV_CUBE__
        const uint32_t coreIdx = AscendC::GetBlockIdx();
#endif
#ifdef __DAV_VEC__
        const uint32_t coreIdx = AscendC::GetBlockIdx() / AscendC::GetSubBlockNum();
#endif
        const bool hasSequsedQ = (params.sequsedQ != nullptr);
#ifdef __DAV_VEC__
        if (hasSequsedQ) {
            ClearStoragePadding(params, coreIdx, coreNum);
        }
#endif
        if (meta->saTotalTaskNum == 0) {
            return;
        }
        RunUnifiedSections(params, tilingData, meta, coreIdx);
    }

private:
#ifdef __DAV_VEC__
    __aicore__ inline void ClearStoragePadding(GbsaKernelParamsArch35 const& params, uint32_t coreIdx, uint32_t coreNum)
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
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);
        uint32_t paddingTask = 0U;
        for (uint32_t batchIdx = 0U; batchIdx < batch_; ++batchIdx) {
            BatchSeqInfo qSeq{};
            ReadUnionBatch(gCuSeqLengths, gSequsedQ, true, batchIdx, qSeqCapacity_, qSeq);
            for (uint32_t token = qSeq.actualLen; token < qSeq.storageLen; ++token) {
                for (uint32_t kvHeadIdx = 0U; kvHeadIdx < kvHeads_; ++kvHeadIdx, ++paddingTask) {
                    if (paddingTask % coreNum != coreIdx) {
                        continue;
                    }
                    const uint32_t qHeadStart = kvHeadIdx * groupSize;
                    WriteEmptyScattered(gO, gLse, qSeq, token, qHeadStart, 1U, groupSize);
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
        GbsaFdCombineArch35<ElementO, Arch::Resource<ArchTag>, OUTPUT_LSE, qFormat, true> combine(resource, embed_);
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
            if (*cursor == GbsaMetadata::LEVEL_L1) {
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
                RunSpan(params, tilingData, span, coreIdx, true);
            } else {
                if (*cursor != GbsaMetadata::LEVEL_L2 || end - cursor < GbsaMetadata::HS2_HEADER_SIZE) {
                    return;
                }
                GbsaUnified::L2Section last{cursor};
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
                RunSpan(params, tilingData, span, coreIdx, false);
                if (combines != 0U) {
                    FinishCombine(params, tilingData, last.Records(), combines, cursor < end);
                    continue;
                }
            }
            if (cursor < end) {
                AscendC::SyncAll<false>();
            }
        }
    }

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
        if constexpr (!isPaged && qFormat == Format::TND) {
            gCuSeqLengthsKv.SetGlobalBuffer((__gm__ int64_t*)params.cuSeqLengthsKv);
        }
        AscendC::GlobalTensor<int32_t> gSparseBlockCount;
        gSparseBlockCount.SetGlobalBuffer((__gm__ int32_t*)params.sparseBlockCount);
        AscendC::GlobalTensor<int32_t> gExactMask;
        gExactMask.SetGlobalBuffer((__gm__ int32_t*)params.attenMask);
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
        const bool hasSequsedKv = kvFormat != Format::TND || params.sequsedKv != nullptr;
        if (hasSequsedKv) {
            gSequsedKv.SetGlobalBuffer((__gm__ int32_t*)params.sequsedKv);
        }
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
        const uint64_t strideKVRow = isPaged ?
                                         GbsaLayoutHelper<kvFormat>::TokenStride(kvHeads_, embed_) :
                                         (qFormat == Format::BNSD ? embed_ : static_cast<uint64_t>(kvHeads_) * embed_);

        InitSyncFlags<4, 4, 4>();

#ifdef __DAV_CUBE__
        BlockMmadQK blockMmadQK(resource, mm1L1TileHelper_);
        BlockMmadPV blockMmadPV(resource, mm2L1AddrStart_, mm2L1TileHelper_);
#endif
#ifdef __DAV_VEC__
        EpiloguePrepareKvOffsets epiloguePrepareKvOffsets(resource, uBufTileHelper_, kvBaseTile_, mm1L1TileN_,
                                                          blockShapeY_, blockSize_, strideKVRow, kStride0_, vStride0_);
        EpilogueOnlineSoftmax epilogueOnlineSoftmax(resource, scaleValue_, uBufTileHelper_);
        epilogueOnlineSoftmax.SetExactMask(gExactMask, groupSize_);
        epiloguePrepareKvOffsets.SetForbidReversePair();
        EpilogueRescaleO epilogueRescaleO(resource, uBufTileHelper_);
#endif

        const uint32_t groupSize = groupSize_;
        const uint32_t partialRowStride = groupSize * blockShapeX_;
        const uint64_t strideQHead =
            qFormat == Format::BNSD ? GbsaLayoutHelper<Format::BNSD>::HeadStride(qSeqCapacity_, embed_) : embed_;
        const uint32_t embedRound = RoundUp(embed_, 16);
        const uint32_t oPackRowStride = tilingData->unionIoPackORowStride;
        constexpr uint64_t PACK_CORE_ALIGN = 512ULL;
        const uint64_t packRawBytes = static_cast<uint64_t>(qBaseTile_) * oPackRowStride * sizeof(ElementO) +
                                      static_cast<uint64_t>(RoundUp(qBaseTile_, 8U)) * sizeof(ElementLse);
        const uint64_t packCoreBytes = (packRawBytes + PACK_CORE_ALIGN - 1ULL) & ~(PACK_CORE_ALIGN - 1ULL);
        const uint64_t packBase = reinterpret_cast<uint64_t>(params.workSpace) + tilingData->unionIoPackOffset +
                                  static_cast<uint64_t>(coreIdx) * packCoreBytes;
        AscendC::GlobalTensor<ElementO> gPackO;
        AscendC::GlobalTensor<ElementLse> gPackLse;
        gPackO.SetGlobalBuffer(reinterpret_cast<__gm__ ElementO*>(packBase));
        gPackLse.SetGlobalBuffer(reinterpret_cast<__gm__ ElementLse*>(
            packBase + static_cast<uint64_t>(qBaseTile_) * oPackRowStride * sizeof(ElementO)));

        const uint32_t l1Phase =
            !isL1 ? 0U : (span.l1SplitIdx == 0U ? 1U : (span.l1SplitIdx + 1U == span.l1SplitNum ? 3U : 2U));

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
                if (!GbsaUnified::AdvanceHeadCursor<qFormat, kvFormat, isPaged, false, true>(
                        row, batch_, kvHeads_, qSeqCapacity_, kvSeqCapacity_, maxBlocksPerBatch_, hasSequsedQ,
                        hasSequsedKv, gCuSeqLengths, gCuSeqLengthsKv, gSequsedQ, gSequsedKv, gBlockTable, cursor,
                        blockShapeX_)) {
                    break;
                }
                const uint32_t batchIdx = cursor.nextBatch - 1U;
                const uint32_t kvHeadIdx = cursor.head;
                const uint32_t unitInBatch = row - cursor.headStart;
                const uint32_t globalQBlock = cursor.groupBase + unitInBatch;
                const uint32_t baseTask = globalQBlock * kvHeads_ + kvHeadIdx;
                const BatchSeqInfo& qSeq = cursor.qSeq;
                const BatchSeqInfo& kvSeq = cursor.kvSeq;
                const uint32_t qSeqlen = qSeq.actualLen;
                const uint32_t kvSeqlen = kvSeq.actualLen;
                const uint32_t qHeadStart = kvHeadIdx * groupSize;
                const uint32_t qTokenInBatch = unitInBatch * blockShapeX_;
                const uint32_t rowsInUnit = min(blockShapeX_, qSeqlen - qTokenInBatch);
                const uint32_t taskRows = rowsInUnit * groupSize;
                const bool contiguousIo = qFormat == Format::TND && (kvHeads_ == 1U || rowsInUnit <= 1U);

                uint32_t fdPartialTaskId = 0U;
                uint32_t fdPartialCount = 0U;
                bool isFdPartial = false;
                if (isL1) {
                    fdPartialTaskId = row - span.l1RowStart;
                    isFdPartial = (l1Phase == 1U);
                } else if (combines != 0U) {
                    isFdPartial = GbsaFd::FindPartialTask(records, static_cast<int32_t>(combines), baseTask, coreIdx,
                                                          fdPartialTaskId, fdPartialCount);
                }

                const uint64_t gmOffsetQ = UnionTensorOffset(qSeq, qTokenInBatch, qHeadStart, qHeads_, embed_);
                const uint64_t gmOffsetO = gmOffsetQ;
                const uint64_t gmOffsetLse = UnionLseOffset(qSeq, qTokenInBatch, qHeadStart, qHeads_);

#ifdef __DAV_VEC__
                const uint64_t gmOffsetOWrite = contiguousIo ? gmOffsetO : 0ULL;
                const uint64_t gmOffsetLseWrite = contiguousIo ? gmOffsetLse : 0ULL;
                auto gmOLayoutTla =
                    tla::MakeLayout<ElementO, LayoutO>(qBaseTile_, contiguousIo ? strideQHead : oPackRowStride);
                auto gmOTensorTla = tla::MakeTensor(contiguousIo ? gO[gmOffsetOWrite] : gPackO[gmOffsetOWrite],
                                                    gmOLayoutTla, Arch::PositionGM{});
                auto gmLseLayoutTla = tla::MakeLayout<ElementLse, LayoutLse>(qBaseTile_, 1);
                auto gmLseTensorTla =
                    tla::MakeTensor(contiguousIo ? gLse[gmOffsetLseWrite] : gPackLse[gmOffsetLseWrite], gmLseLayoutTla,
                                    Arch::PositionGM{});
                auto handleEmptyTask = [&]() __aicore__ {
                    if (l1Phase == 1U) {
                        epilogueRescaleO.WriteNeutralL1Stats(gPartialLse, fdPartialTaskId, taskRows,
                                                             tilingData->fdLseSubStride);
                    } else if (l1Phase == 2U) {
                        // Keep the partial accumulator from preceding L1 chunks untouched.
                    } else if (l1Phase == 3U) {
                        epilogueRescaleO.StoreFromL1Partial(
                            gmOTensorTla, gmLseTensorTla, GemmCoord{taskRows, embed_, 0}, gPartialO, gPartialLse,
                            fdPartialTaskId, tilingData->fdLseSubStride, partialRowStride);
                        if (!contiguousIo) {
                            ScatterPackedOLSE(gO, gLse, gPackO, gPackLse, qSeq, qTokenInBatch, qHeadStart, rowsInUnit,
                                              groupSize, oPackRowStride);
                        }
                    } else if (isFdPartial) {
                        epilogueRescaleO.WriteNeutralPartial(gPartialO, gPartialLse, fdPartialTaskId, taskRows, embed_,
                                                             tilingData->fdLseSubStride, partialRowStride);
                    } else if (contiguousIo) {
                        epilogueRescaleO.WriteEmptyOutput(gmOTensorTla, gmLseTensorTla, GemmCoord{taskRows, embed_, 0});
                    } else {
                        WriteEmptyScattered(gO, gLse, qSeq, qTokenInBatch, qHeadStart, rowsInUnit, groupSize);
                    }
                };
#endif
                if (qSeqlen == 0U || kvSeqlen == 0U) {
#ifdef __DAV_VEC__
                    handleEmptyTask();
#endif
                    continue;
                }

                uint64_t sparseIdxBase =
                    static_cast<uint64_t>(kvHeadIdx) * qBlockNum_ * topK_ + static_cast<uint64_t>(globalQBlock) * topK_;
                const uint64_t countOffset = static_cast<uint64_t>(kvHeadIdx) * qBlockNum_ + globalQBlock;
                const uint32_t explicitBlockCount = static_cast<uint32_t>(gSparseBlockCount.GetValue(countOffset));
                auto gSparseBlockIdxBase = gSparseBlockIdx[sparseIdxBase];
                uint32_t localExplicitBlockCount = 0U;
                uint32_t validKvTokens = 0U;
                uint32_t explicitBegin = 0U;
                if (isL1) {
                    GbsaUnified::SliceL1ChunkRange<false, !(isFp8 && isPaged)>(
                        gSparseBlockIdxBase, gSparseBlockIdxBase.GetPhyAddr(), explicitBlockCount, 0U, kvSeqlen,
                        blockShapeY_, span, sparseIdxBase, localExplicitBlockCount, validKvTokens, &explicitBegin);
                } else {
                    const bool hasBlockStart = (row == range.firstRow) && (range.firstBlock != 0U);
                    const bool hasBlockEnd = (row + 1U == range.rowEnd) && (range.lastBlock != 0U);
                    GbsaUnified::SliceL2RowRange<false, !(isFp8 && isPaged)>(
                        gSparseBlockIdxBase, explicitBlockCount, kvSeqlen, blockShapeY_, hasBlockStart, hasBlockEnd,
                        range.firstBlock, range.lastBlock, sparseIdxBase, localExplicitBlockCount, validKvTokens,
                        &explicitBegin);
                }

                auto gTaskSparseBlockIdx = gSparseBlockIdx[sparseIdxBase];
                AscendC::GlobalTensor<int32_t> gBatchBlockTable;
                if constexpr (isPaged) {
                    gBatchBlockTable = gBlockTable[static_cast<uint64_t>(batchIdx) * maxBlocksPerBatch_];
                }
                const uint32_t kvSLoopNum = CeilDiv(validKvTokens, kvBaseTile_);
#ifdef __DAV_CUBE__
                uint32_t vTailPadding = 0U;
                if constexpr (isFp8 && isPaged) {
                    const uint32_t tailRows = kvSeqlen % blockShapeY_;
                    if (tailRows != 0U && localExplicitBlockCount != 0U &&
                        gTaskSparseBlockIdx.GetValue(localExplicitBlockCount - 1U) ==
                            static_cast<int32_t>(kvSeqlen / blockShapeY_)) {
                        vTailPadding = blockShapeY_ - tailRows;
                    }
                }
#endif
                const uint32_t rowNum = taskRows;
                const uint32_t rowNumRound = RoundUp(rowNum, 16);
                const uint32_t pvRowsPerSubCore =
                    isFp8 ? RoundUp(RoundUp(rowNum, 32U) / 2U, 32U) : RoundUp(rowNum, 16U) / 2U;
                const uint32_t pvPhysicalRows = isFp8 ? (2U * pvRowsPerSubCore) : rowNum;

                if (kvSLoopNum == 0U) {
#ifdef __DAV_VEC__
                    handleEmptyTask();
#endif
                    continue;
                }

                const uint32_t lastKvTileSize = validKvTokens - (kvSLoopNum - 1U) * kvBaseTile_;
                const uint32_t lastMm1L0AStages =
                    CeilDiv(lastKvTileSize, static_cast<uint32_t>(BlockMmadQK::L0_TILE_M)) *
                    CeilDiv(embed_, static_cast<uint32_t>(BlockMmadQK::L0_TILE_K));
                const uint32_t lastMm1L0BStages = mm1L0BTotalStages_;

#ifdef __DAV_CUBE__
                const uint64_t gmOffsetKv = isPaged ? static_cast<uint64_t>(kvHeadIdx) *
                                                          GbsaLayoutHelper<kvFormat>::HeadStride(blockSize_, embed_) :
                                                      UnionTensorOffset(kvSeq, 0, kvHeadIdx, kvHeads_, embed_);
                GemmCoord actualBlockShapeQ{rowNum, embed_, 0};

                if (contiguousIo) {
                    auto gmQTensorTla = tla::MakeTensor(
                        gQ[gmOffsetQ], tla::MakeLayout<ElementQ, LayoutQ>(strideQHead, qBaseTile_), Arch::PositionGM{});
                    blockMmadQK.loadQGM(gmQTensorTla, actualBlockShapeQ);
                } else {
                    uint64_t tokenOffsets[MAX_UNION_SIZE];
                    for (uint32_t t = 0; t < rowsInUnit; ++t) {
                        tokenOffsets[t] = UnionTensorOffset(qSeq, qTokenInBatch + t, qHeadStart, qHeads_, embed_);
                    }
                    blockMmadQK.loadQGMTokenGroups(gQ, tokenOffsets, rowsInUnit, groupSize, embed_, strideQHead);
                }
#endif
#ifdef __DAV_VEC__
                for (uint32_t prepareIdx = 0; prepareIdx < min(kvSLoopNum, KV_OFFSET_PRE_LAUNCH); ++prepareIdx) {
                    const uint32_t flag = KV_OFFSET_FLAG_BASE + prepareIdx % KV_OFFSET_STAGES;
                    AscendC::CrossCoreWaitFlag<4, PIPE_S>(flag);
                    epiloguePrepareKvOffsets(
                        gKvOffsetInfo[static_cast<uint64_t>(prepareIdx % KV_OFFSET_STAGES) * kvOffsetTileWords],
                        gTaskSparseBlockIdx.GetPhyAddr(), isPaged ? gBatchBlockTable.GetPhyAddr() : nullptr, prepareIdx,
                        min(kvBaseTile_, validKvTokens - prepareIdx * kvBaseTile_), localExplicitBlockCount, 0U);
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
                            localExplicitBlockCount, 0U);
                        AscendC::CrossCoreSetFlag<4, PIPE_MTE3>(flag);
                    }
#endif
                    if (kvBlockIdx < kvSLoopNum) {
                        uint32_t kvSTileSizeAct = min(kvBaseTile_, validKvTokens - kvBlockIdx * kvBaseTile_);

                        GemmCoord actualBlockShapeQK{rowNum, kvSTileSizeAct, embed_};
                        uint32_t ubSBufId = kvBlockIdx % UB_S_OTMP_BUF_STAGES;
                        auto ubSLayoutTla = tla::MakeLayout<ElementS, LayoutS>(RoundUp(kvSTileSizeAct, 16U),
                                                                               RoundUp(qBaseTile_ / 2U, 16U));
                        auto ubSTensorTla = tla::MakeTensor(ubSTensor[ubSBufId], ubSLayoutTla, Arch::PositionUB{});
                        uint32_t Mm1ToSmFlagId = ubSBufId;
                        Arch::CrossCoreFlag mm1ToSmFlag(Mm1ToSmFlagId);

#ifdef __DAV_CUBE__
                        const uint32_t sparseFlag = KV_OFFSET_FLAG_BASE + kvBlockIdx % KV_OFFSET_STAGES;
                        auto gmKLayoutTla = tla::MakeLayout<ElementK, LayoutK>(static_cast<uint64_t>(kvBaseTile_),
                                                                               static_cast<uint32_t>(strideKVRow));
                        auto gmKTensorTla = tla::MakeTensor(gK[gmOffsetKv], gmKLayoutTla, Arch::PositionGM{});

                        uint64_t prefixSumL0AStages = CalcCrossMm1Mm2PrefixSumL0ABStages(
                            kvBlockIdx, mm1L0ATotalStages_, lastMm1L0AStages, mm2L0ATotalStages_, kvSLoopNum, true);
                        uint64_t prefixSumL0BStages = CalcCrossMm1Mm2PrefixSumL0ABStages(
                            kvBlockIdx, mm1L0BTotalStages_, lastMm1L0BStages, mm2L0BTotalStages_, kvSLoopNum, true);
                        blockMmadQK(
                            gmKTensorTla, ubSTensorTla, gTaskSparseBlockIdx, actualBlockShapeQK, kvBlockIdx,
                            kvBaseTile_, blockShapeY_, prefixSumL0AStages, prefixSumL0BStages, mm1ToSmFlag, strideKVRow,
                            gBatchBlockTable, blockSize_, kStride0_, localExplicitBlockCount, 0U,
                            gKvOffsetInfo[static_cast<uint64_t>(kvBlockIdx % KV_OFFSET_STAGES) * kvOffsetTileWords],
                            kvOffsetGroupWords, sparseFlag);
                        if (kvBlockIdx == kvSLoopNum - 1)
                            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
#endif
                        uint32_t l1PBufId = kvBlockIdx % pL1BufNum_;
                        uint32_t smToMm2FlagId = l1PBufId + UB_S_OTMP_BUF_STAGES;
                        Arch::CrossCoreFlag smToMm2Flag(smToMm2FlagId);
                        auto l1PLayoutTla =
                            tla::MakeLayout<ElementP, NpuArch::layout::nZ>(pvPhysicalRows, kvSTileSizeAct);
                        auto l1PTensorTla = tla::MakeTensor(l1PTensor[l1PBufId], l1PLayoutTla, Arch::PositionL1{});

#ifdef __DAV_VEC__
                        const uint64_t exactMaskTileOffset =
                            (static_cast<uint64_t>(kvHeadIdx) * qBlockNum_ + globalQBlock) *
                                (static_cast<uint64_t>(topK_) * blockShapeY_) +
                            static_cast<uint64_t>(explicitBegin) * blockShapeY_ +
                            static_cast<uint64_t>(kvBlockIdx) * kvBaseTile_;
                        uint64_t exactMaskNextTileOffset = 0;
                        uint32_t exactMaskNextCols = 0;
                        if (kvBlockIdx + 1U < kvSLoopNum) {
                            exactMaskNextTileOffset = exactMaskTileOffset + kvBaseTile_;
                            exactMaskNextCols = min(kvBaseTile_, validKvTokens - (kvBlockIdx + 1U) * kvBaseTile_);
                        }
                        epilogueOnlineSoftmax(l1PTensorTla, actualBlockShapeQK, (kvBlockIdx == 0), ubSBufId, l1PBufId,
                                              mm1ToSmFlag, smToMm2Flag, exactMaskTileOffset, exactMaskNextTileOffset,
                                              exactMaskNextCols);

                        if (kvBlockIdx == kvSLoopNum - 1) {
                            epilogueOnlineSoftmax.FixEmptyRows(static_cast<uint16_t>(rowNum));
                        }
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
                        GemmCoord pvShape = actualBlockShapePV;
                        uint32_t oTmpRows = rowNumRound;
                        if constexpr (isFp8) {
                            pvShape = GemmCoord{pvPhysicalRows, embed_, kvSTileSizeAct};
                            oTmpRows = pvPhysicalRows;
                        }
                        auto ubOTmpLayoutTla = tla::MakeLayout<ElementOTmp, LayoutOTmp>(oTmpRows, embedRound);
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

                        const auto kvOffsets =
                            gKvOffsetInfo[static_cast<uint64_t>(kvBlockIdxDe % KV_OFFSET_STAGES) * kvOffsetTileWords];
                        const bool useVTailZero =
                            isFp8 && isPaged && vTailPadding != 0U && kvBlockIdxDe + 1U == kvSLoopNum;
                        if (useVTailZero) {
                            if constexpr (isFp8 && isPaged) {
                                blockMmadPV.RunWithVTailZero(gmVTensorTla, ubOTmpTensorTla, pvShape, kvBlockIdxDe,
                                                             prefixSumL0AStages, prefixSumL0BStages, smToMm2Flag,
                                                             mm2ToReFlag, kvOffsets, kvOffsetGroupWords, mm1L1TileN_,
                                                             vTailPadding);
                            }
                        } else {
                            blockMmadPV(gmVTensorTla, ubOTmpTensorTla, gTaskSparseBlockIdx, pvShape, kvBlockIdxDe,
                                        kvBaseTile_, blockShapeY_, prefixSumL0AStages, prefixSumL0BStages, smToMm2Flag,
                                        mm2ToReFlag, strideKVRow, gBatchBlockTable, blockSize_, vStride0_,
                                        localExplicitBlockCount, 0U, kvOffsets, kvOffsetGroupWords, mm1L1TileN_);
                        }
#endif
#ifdef __DAV_VEC__
                        Arch::CrossCoreFlag mm2ToReFlag(Mm2ToReFlagId);
                        uint32_t curTileMod = kvBlockIdxDe % (PRE_LAUNCH + 1);
                        const bool isLastTile = (kvBlockIdxDe == kvSLoopNum - 1U);
                        if (l1Phase >= 2U) {
                            epilogueRescaleO.ProcessL1(gmOTensorTla, gmLseTensorTla, actualBlockShapePV, curTileMod,
                                                       kvBlockIdxDe, (kvBlockIdxDe == 0U), isLastTile, mm2ToReFlag,
                                                       gPartialO, gPartialLse, fdPartialTaskId,
                                                       tilingData->fdLseSubStride, l1Phase == 3U, partialRowStride);
                            if (l1Phase == 3U && !contiguousIo && isLastTile) {
                                ScatterPackedOLSE(gO, gLse, gPackO, gPackLse, qSeq, qTokenInBatch, qHeadStart,
                                                  rowsInUnit, groupSize, oPackRowStride);
                            }
                        } else if (isFdPartial) {
                            epilogueRescaleO.ProcessPartial(gmOTensorTla, gmLseTensorTla, actualBlockShapePV,
                                                            curTileMod, kvBlockIdxDe, (kvBlockIdxDe == 0U), isLastTile,
                                                            mm2ToReFlag, gPartialO, gPartialLse, fdPartialTaskId,
                                                            tilingData->fdLseSubStride, partialRowStride);
                        } else {
                            epilogueRescaleO(gmOTensorTla, gmLseTensorTla, actualBlockShapePV, curTileMod, kvBlockIdxDe,
                                             (kvBlockIdxDe == 0U), isLastTile, mm2ToReFlag);
                            if (!contiguousIo && isLastTile) {
                                ScatterPackedOLSE(gO, gLse, gPackO, gPackLse, qSeq, qTokenInBatch, qHeadStart,
                                                  rowsInUnit, groupSize, oPackRowStride);
                            }
                        }
#endif
                    }
                }
            }
        }
#ifdef __DAV_VEC__
        // Drain the two read-done tokens primed by SetExactMask before combine or the next span.
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID3);
#endif
        ReleaseSyncFlags<4, 4, 4>();
    }
#ifdef __DAV_VEC__
    // Zero O (and LSE when present) for a non-contiguous multi-token GQA pack by
    // writing each token's groupSize heads through GetTensorOffset / GetLseOffset.
    __aicore__ inline void WriteEmptyScattered(AscendC::GlobalTensor<ElementO> gO,
                                               AscendC::GlobalTensor<ElementLse> gLse, const BatchSeqInfo& qSeq,
                                               uint32_t qTokenInBatch, uint32_t qHeadStart, uint32_t rowsInUnit,
                                               uint32_t groupSize)
    {
        const uint32_t taskRows = rowsInUnit * groupSize;
        const uint32_t subBlockIdx = AscendC::GetSubBlockIdx();
        // Must match Union RescaleO SPLIT32 row ownership; a half-split lets AIV1
        // scatter pack rows that only AIV0 wrote (no cross-AIV sync after Rescale).
        uint32_t rowNumSplit = EpilogueRescaleO::RowNumSplit(taskRows);
        rowNumSplit = taskRows < rowNumSplit ? taskRows : rowNumSplit;
        const uint32_t rowNum = subBlockIdx == 0 ? rowNumSplit : taskRows - rowNumSplit;
        const uint32_t rowOffset = rowNumSplit * subBlockIdx;
        if (rowNum == 0U) {
            return;
        }
        const uint32_t colStride = RoundUp(embed_, 16U);
        auto ubO = resource.ubBuf.template GetBufferByByte<ElementO>(uBufTileHelper_.goStartOffset);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);
        AscendC::Duplicate(ubO, static_cast<ElementO>(0), rowNum * colStride);
        AscendC::LocalTensor<ElementLse> ubLse;
        if constexpr (EpilogueRescaleO::DispatchPolicy::LSE_MODE == Epilogue::LseMode::OUT_ONLY) {
            ubLse = resource.ubBuf.template GetBufferByByte<ElementLse>(uBufTileHelper_.lseStartOffset);
            AscendC::Duplicate(ubLse, static_cast<ElementLse>(-3.402823466e+38F), 8U);
        }
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        for (uint32_t r = 0; r < rowNum; ++r) {
            const uint32_t globalRow = rowOffset + r;
            const uint32_t token = globalRow / groupSize;
            const uint32_t head = qHeadStart + globalRow % groupSize;
            const uint64_t dstO = UnionTensorOffset(qSeq, qTokenInBatch + token, head, qHeads_, embed_);
            AscendC::DataCopyPad(gO[dstO], ubO[r * colStride],
                                 AscendC::DataCopyExtParams(1, embed_ * sizeof(ElementO), 0, 0, 0));
            if constexpr (EpilogueRescaleO::DispatchPolicy::LSE_MODE == Epilogue::LseMode::OUT_ONLY) {
                const uint64_t dstLse = UnionLseOffset(qSeq, qTokenInBatch + token, head, qHeads_);
                AscendC::DataCopyPad(gLse[dstLse], ubLse,
                                     AscendC::DataCopyExtParams(1, static_cast<uint32_t>(sizeof(ElementLse)), 0, 0, 0));
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);
    }

    // Move packed Rescale O/LSE rows back to layout-correct GM addresses.
    __aicore__ inline void ScatterPackedOLSE(AscendC::GlobalTensor<ElementO> gO, AscendC::GlobalTensor<ElementLse> gLse,
                                             AscendC::GlobalTensor<ElementO> gPackO,
                                             AscendC::GlobalTensor<ElementLse> gPackLse, const BatchSeqInfo& qSeq,
                                             uint32_t qTokenInBatch, uint32_t qHeadStart, uint32_t rowsInUnit,
                                             uint32_t groupSize, uint32_t oPackRowStride)
    {
        const uint32_t taskRows = rowsInUnit * groupSize;
        const uint32_t subBlockIdx = AscendC::GetSubBlockIdx();
        // Same SPLIT32 ownership as Union RescaleO (see WriteEmptyScattered).
        uint32_t rowNumSplit = EpilogueRescaleO::RowNumSplit(taskRows);
        rowNumSplit = taskRows < rowNumSplit ? taskRows : rowNumSplit;
        const uint32_t rowNum = subBlockIdx == 0 ? rowNumSplit : taskRows - rowNumSplit;
        const uint32_t rowOffset = rowNumSplit * subBlockIdx;
        if (rowNum == 0U) {
            return;
        }
        auto ubO = resource.ubBuf.template GetBufferByByte<ElementO>(uBufTileHelper_.goStartOffset);
        AscendC::LocalTensor<ElementLse> ubLse;
        if constexpr (EpilogueRescaleO::DispatchPolicy::LSE_MODE == Epilogue::LseMode::OUT_ONLY) {
            ubLse = resource.ubBuf.template GetBufferByByte<ElementLse>(uBufTileHelper_.lseStartOffset);
        }
        for (uint32_t r = 0; r < rowNum; ++r) {
            const uint32_t globalRow = rowOffset + r;
            const uint32_t token = globalRow / groupSize;
            const uint32_t head = qHeadStart + globalRow % groupSize;
            const uint64_t srcO = static_cast<uint64_t>(globalRow) * oPackRowStride;
            const uint64_t dstO = UnionTensorOffset(qSeq, qTokenInBatch + token, head, qHeads_, embed_);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);
            // Rescale still reads GO/LSE UB on MTE3. A wait on PIPE_V
            // alone cannot hold back MTE2, whose V_MTE2 token is pre-armed.
            // Order the scratch overwrite directly after those GM stores.
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::DataCopy(ubO, gPackO[srcO], oPackRowStride);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::DataCopyPad(gO[dstO], ubO, AscendC::DataCopyExtParams(1, embed_ * sizeof(ElementO), 0, 0, 0));
            if constexpr (EpilogueRescaleO::DispatchPolicy::LSE_MODE == Epilogue::LseMode::OUT_ONLY) {
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
                // LSE rows are individual FP32 scalars at possibly unaligned
                // GM addresses. Ordinary DataCopy truncates a sub-32B count.
                AscendC::DataCopyPad(ubLse, gPackLse[globalRow],
                                     AscendC::DataCopyExtParams(1, sizeof(ElementLse), 0, 0, 0),
                                     AscendC::DataCopyPadExtParams<ElementLse>{false, 0, 0, 0});
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
                const uint64_t dstLse = UnionLseOffset(qSeq, qTokenInBatch + token, head, qHeads_);
                AscendC::DataCopyPad(gLse[dstLse], ubLse,
                                     AscendC::DataCopyExtParams(1, static_cast<uint32_t>(sizeof(ElementLse)), 0, 0, 0));
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        }
    }
#endif

    template <class CuTensor, class UsedTensor>
    __aicore__ inline void ReadUnionBatch(CuTensor& cu, UsedTensor& used, bool hasUsed, uint32_t batch,
                                          uint32_t capacity, BatchSeqInfo& seq) const
    {
        if constexpr (qFormat == Format::TND) {
            ReadBatchSeqInfo<Format::TND>(cu, used, hasUsed, batch, seq);
        } else {
            // Dense Q and KV share the layout, and both batched lengths are required.
            ReadBatchSeqInfo<Format::BSND>(cu, used, hasUsed, batch, seq, capacity);
        }
    }

    __aicore__ inline uint64_t UnionTensorOffset(const BatchSeqInfo& seq, uint32_t token, uint32_t head, uint32_t heads,
                                                 uint32_t dim) const
    {
        return qFormat == Format::BNSD ? GetTensorOffset<Format::BNSD>(seq, token, head, heads, dim) :
                                         GetTensorOffset<Format::TND>(seq, token, head, heads, dim);
    }

    __aicore__ inline uint64_t UnionLseOffset(const BatchSeqInfo& seq, uint32_t token, uint32_t head,
                                              uint32_t heads) const
    {
        return qFormat == Format::TND ? GetLseOffset<Format::TND>(seq, token, head, heads) :
                                        GetLseOffset<Format::BNSD>(seq, token, head, heads);
    }

    __aicore__ inline void FetchBaseShapeInfo(
        const GenericBlockSparseAttn::GenericBlockSparseAttentionTilingData* tilingData)
    {
        batch_ = tilingData->batch;
        qSeqCapacity_ = tilingData->qSeqCapacity;
        kvSeqCapacity_ = tilingData->kvSeqCapacity;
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
        uint32_t mL0LoopQK = CeilDiv(groupSize_, static_cast<uint32_t>(BlockMmadQK::L0_TILE_M));
        uint32_t mL0LoopPV = CeilDiv(groupSize_, static_cast<uint32_t>(BlockMmadPV::L0_TILE_M));
        const uint32_t qkKLoop = CeilDiv(embed_, static_cast<uint32_t>(BlockMmadQK::L0_TILE_K));
        const uint32_t pvKLoop = CeilDiv(kvBaseTile_, static_cast<uint32_t>(BlockMmadPV::L0_TILE_K));
        // DN mode: A tiles KV and B tiles Q, so the per-tile L0 stage counts swap.
        mm1L0ATotalStages_ = CeilDiv(kvBaseTile_, static_cast<uint32_t>(BlockMmadQK::L0_TILE_M)) * qkKLoop;
        mm1L0BTotalStages_ = CeilDiv(qBaseTile_, static_cast<uint32_t>(BlockMmadQK::L0_TILE_N)) * qkKLoop;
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
        static_assert(Epilogue::Block::UBufTileHelper::STATS_ROW_NUM == STATS_ROWS);
        // Host tiling checks the complete end address, including mask stages.
        const auto b = MakeUbLayout(qBaseTile_, kvBaseTile_, embed_, mm1L1TileN_, blockShapeY_, isPaged, isFp8);
        uBufTileHelper_ = Epilogue::Block::UBufTileHelper(b.qRows, b.kvRows, b.dimRows, b.s, b.p, b.lo, b.go, b.lm,
                                                          b.gm, b.dm, b.ll, b.gl, b.lse, b.descriptors, b.loBuffers);
        uBufTileHelper_.loUbRowNum = b.qRows;
        uBufTileHelper_.loGmTransit = false;
        uBufTileHelper_.kvOffsetUbBufNum = b.descriptorBuffers;
        uBufTileHelper_.exactMaskStartOffset = b.exactMask;
        uBufTileHelper_.partialMaxStartOffset = b.partialMax;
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
    uint32_t qSeqCapacity_;
    uint32_t kvSeqCapacity_;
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
};

} // namespace GbsaKernelArch35
