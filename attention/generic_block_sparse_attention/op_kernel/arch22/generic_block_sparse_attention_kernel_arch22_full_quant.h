/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef GENERIC_BLOCK_SPARSE_ATTENTION_KERNEL_ARCH22_FULL_QUANT_H
#define GENERIC_BLOCK_SPARSE_ATTENTION_KERNEL_ARCH22_FULL_QUANT_H

#include "../attn_infra/gemm/block/block_mmad_qk_full_quant.hpp"
#include "../attn_infra/gemm/block/block_mmad_pv_full_quant.hpp"
#include "../attn_infra/epilogue/block/block_epilogue_online_softmax_full_quant.hpp"
#include "../attn_infra/epilogue/block/block_epilogue_rescale_o_full_quant.hpp"
#include "../generic_block_sparse_attention_fd_utils.h"
#include "../gbsa_unified_section_protocol.hpp"
#include "gbsa_arch22_layout_utils.hpp"
#include "generic_block_sparse_attention_fd_combine_arch22.h"

namespace GbsaKernelArch22::Int8 {

constexpr uint32_t LAYOUT_BNSD = 2U;
constexpr uint32_t LAYOUT_PA_BNBD = 3U;

struct FullQuantScales {
    GM_ADDR query;
    GM_ADDR key;
    GM_ADDR value;
    GM_ADDR probability;
};

template <class ElementO, bool outputLse = false>
class GbsaFullQuantKernelArch22 {
    using Tiling = GenericBlockSparseAttn::GenericBlockSparseAttentionTilingData;
    static constexpr uint16_t QK_READY = 1;
    static constexpr uint16_t P_READY = 2;
    static constexpr uint16_t PV_READY = 3;
    static constexpr uint16_t TASK_DONE = 4;

public:
    __aicore__ inline void operator()(const GbsaKernelParamsArch22& params, const FullQuantScales& scales,
                                      const Tiling& tiling)
    {
        const bool hasResidual = tiling.residualBlockMode == 1U;
        if (params.blockTable != nullptr) {
            if (hasResidual) {
                DispatchRows<true, true>(params, scales, tiling);
            } else {
                DispatchRows<true, false>(params, scales, tiling);
            }
        } else if (hasResidual) {
            DispatchRows<false, true>(params, scales, tiling);
        } else {
            DispatchRows<false, false>(params, scales, tiling);
        }
    }

private:
    __aicore__ inline static bool FindSplitRow(__gm__ const GbsaMetadata::CombineSchedule* records, uint32_t combines,
                                               uint32_t baseTask, uint32_t coreIdx, uint32_t& partialTaskId,
                                               bool& isFirstCore)
    {
        partialTaskId = 0U;
        isFirstCore = false;
        for (uint32_t i = 0U; i < combines; ++i) {
            const __gm__ GbsaMetadata::CombineSchedule& rec = records[i];
            if (rec.baseTask != static_cast<int32_t>(baseTask)) {
                continue;
            }
            const uint32_t firstCore = static_cast<uint32_t>(rec.firstCore);
            const uint32_t partialCount = static_cast<uint32_t>(rec.partialCount);
            if (coreIdx < firstCore || coreIdx >= firstCore + partialCount) {
                return false;
            }
            partialTaskId = static_cast<uint32_t>(rec.partialStart) + coreIdx - firstCore;
            isFirstCore = (coreIdx == firstCore);
            return true;
        }
        return false;
    }

    template <bool isPaged, bool hasResidualBlock>
    __aicore__ inline void DispatchRows(const GbsaKernelParamsArch22& params, const FullQuantScales& scales,
                                        const Tiling& tiling)
    {
        // A single Cube row-fractal has constant strides; larger groups share
        // the same implementation with capacity-driven row/column tiling.
        if (tiling.groupSize <= 16U) {
            if (tiling.blockShapeY == FullQuantLayout::PAGE_TOKENS) {
                Run<isPaged, hasResidualBlock, true, true, true>(params, scales, tiling);
            } else if (tiling.blockShapeY >= 4U) {
                Run<isPaged, hasResidualBlock, true, true, false>(params, scales, tiling);
            } else {
                Run<isPaged, hasResidualBlock, true, false, false>(params, scales, tiling);
            }
        } else {
            Run<isPaged, hasResidualBlock, false, false, false>(params, scales, tiling);
        }
    }

    template <bool singleRowTile, bool compactUb, bool fullPage>
    __aicore__ inline void ClearStoragePadding(const GbsaKernelParamsArch22& params, const Tiling& tiling,
                                               uint32_t core, uint32_t coreNum)
    {
        if (params.sequsedQ == nullptr) {
            return;
        }
#ifdef __DAV_C220_VEC__
        const bool batchedQ = tiling.qLayout != 0U;
        const uint32_t qCapacity = tiling.qSeqCapacity;
        const uint64_t oHeadStride = tiling.qLayout == LAYOUT_BNSD ?
                                         static_cast<uint64_t>(qCapacity) * tiling.embeddingSize :
                                         tiling.embeddingSize;
        const uint32_t lseHeadStride = batchedQ ? qCapacity : 1U;
        StoragePrefix cuQ;
        cuQ.Init(batchedQ ? nullptr : params.cuSeqLengths, qCapacity);
        AscendC::GlobalTensor<float> lse;
        lse.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(params.softmaxLse));
        GbsaFullQuantVectorArch22<ElementO, singleRowTile, compactUb, fullPage> vector(resource_);
        typename decltype(vector)::EpilogueRescaleO rescaleO{vector};
        uint64_t paddingTask = 0U;
        for (uint32_t batchIdx = 0U; batchIdx < tiling.batch; ++batchIdx) {
            const int64_t storageStart = cuQ.GetValue(batchIdx);
            const int64_t storageEnd = cuQ.GetValue(batchIdx + 1U);
            const int64_t storageLen = storageEnd - storageStart;
            const int64_t actualLen = static_cast<int64_t>(sequsedQ_.GetValue(batchIdx));
            for (int64_t token = actualLen; token < storageLen; ++token) {
                for (uint32_t kvHeadIdx = 0U; kvHeadIdx < tiling.kvHeads; ++kvHeadIdx, ++paddingTask) {
                    if (paddingTask % coreNum != core) {
                        continue;
                    }
                    const uint64_t qStorageToken = static_cast<uint64_t>(storageStart + token);
                    const uint32_t qHeadStart = kvHeadIdx * tiling.groupSize;
                    const uint64_t gmOffsetO =
                        TensorOffset(tiling.qLayout, batchIdx, static_cast<uint32_t>(token), qStorageToken, qHeadStart,
                                     tiling.numHeads, tiling.embeddingSize, qCapacity);
                    const uint64_t gmOffsetLse =
                        LseOffset(tiling.qLayout, batchIdx, static_cast<uint32_t>(token),
                                  static_cast<uint32_t>(qStorageToken), qHeadStart, tiling.numHeads, qCapacity);
                    rescaleO.template WriteEmptyOutput<outputLse>(output_[gmOffsetO], lse[gmOffsetLse],
                                                                  tiling.groupSize, tiling.embeddingSize, oHeadStride,
                                                                  lseHeadStride);
                }
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();
#endif
    }

    __aicore__ inline void FinishCombine(const GbsaKernelParamsArch22& params, const Tiling& tiling,
                                         __gm__ const GbsaMetadata::CombineSchedule* records, uint32_t count,
                                         bool reuse)
    {
        AscendC::SyncAll<false>();
#ifdef __DAV_C220_VEC__
        AscendC::GlobalTensor<float> partialLse, partialO, lse;
        partialLse.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(params.workSpace + tiling.fdPartialLseOffset));
        partialO.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(params.workSpace + tiling.fdPartialOOffset));
        lse.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(params.softmaxLse));
        const bool batchedQ = tiling.qLayout != 0U;
        StoragePrefix cuQ;
        cuQ.Init(batchedQ ? nullptr : params.cuSeqLengths, tiling.qSeqCapacity);
        const bool hasSequsedQ = (params.sequsedQ != nullptr);
        GenericBlockSparseAttentionFdCombineArch22<ElementO, NpuArch::Arch::Int8StaticResource, outputLse> combine(
            resource_);
        combine.Run(records, count, &tiling, partialLse, partialO, output_, lse, cuQ, sequsedQ_, hasSequsedQ);
#endif
        if (reuse) {
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::SyncAll<false>();
        }
    }

    template <bool isPaged, bool hasResidualBlock, bool singleRowTile, bool compactUb, bool fullPage>
    __aicore__ inline void Run(const GbsaKernelParamsArch22& params, const FullQuantScales& scales,
                               const Tiling& tiling)
    {
        const auto* meta = reinterpret_cast<__gm__ const GbsaMetadata::Metadata*>(params.metaData);
        const uint32_t physicalAicNum = AscendC::GetBlockNum();
        if (!GbsaFd::ValidateMetadata<true, GbsaSchedule::QUANT_INT8, 0U>(meta, &tiling, physicalAicNum)) {
            return;
        }
        Bind(params, scales, tiling);
        uint32_t core = AscendC::GetBlockIdx();
#ifdef __DAV_C220_VEC__
        core /= AscendC::GetSubBlockNum();
#endif
        ClearStoragePadding<singleRowTile, compactUb, fullPage>(params, tiling, core, physicalAicNum);
        if (meta->saTotalTaskNum == 0) {
            return;
        }

        // Above 127, saturation depends on the partial max; retain whole-KV
        // quantization order rather than merging saturated partials.
        const bool allowSplit = (tiling.fdStaticEnabled != 0U) && (pScale_.GetValue(0) <= 127.0f);
        RunUnifiedSections<isPaged, hasResidualBlock, singleRowTile, compactUb, fullPage>(params, tiling, meta, core,
                                                                                          allowSplit);
    }

    template <bool isPaged, bool hasResidualBlock, bool singleRowTile, bool compactUb, bool fullPage>
    __aicore__ inline void RunUnifiedSections(const GbsaKernelParamsArch22& params, const Tiling& tiling,
                                              __gm__ const GbsaMetadata::Metadata* meta, uint32_t core, bool allowSplit)
    {
        constexpr uint32_t syncMinRows =
            GbsaSchedule::GetScheduleProfile(GbsaSchedule::QUANT_INT8, 1U, 128U, 0, GbsaFd::CURRENT_ARCH).l2SyncMinRows;
        const auto* raw = reinterpret_cast<__gm__ const int32_t*>(meta);
        const auto* cursor = raw + GbsaMetadata::METADATA_USED_SIZE;
        const auto* end = raw + meta->metadataUsedSize;
        while (cursor < end) {
            GbsaUnified::UnifiedSpan span{};
            span.data = cursor;
            GbsaUnified::L2Section last{cursor};
            do {
                last.data = cursor;
                cursor = last.Next();
            } while (last.Combines() == 0U && (last.RowEnd() - last.RowStart()) < syncMinRows && cursor < end &&
                     *cursor == GbsaMetadata::LEVEL_L2);
            span.end = cursor;
            const uint32_t combines = last.Combines();
            RunSpan<isPaged, hasResidualBlock, singleRowTile, compactUb, fullPage>(params, tiling, span, core,
                                                                                   allowSplit);
            if (combines != 0U && allowSplit) {
                FinishCombine(params, tiling, last.Records(), combines, cursor < end);
                continue;
            }
            if (cursor < end) {
                AscendC::SyncAll<false>();
            }
        }
    }

    template <bool isPaged, bool hasResidualBlock, bool singleRowTile, bool compactUb, bool fullPage>
    __aicore__ inline void RunSpan(const GbsaKernelParamsArch22& params, const Tiling& tiling,
                                   const GbsaUnified::UnifiedSpan& span, uint32_t core, bool allowSplit)
    {
        AscendC::GlobalTensor<float> partialO, partialLse, lse;
        partialO.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(params.workSpace + tiling.fdPartialOOffset));
        partialLse.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(params.workSpace + tiling.fdPartialLseOffset));
        lse.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(params.softmaxLse));
        const uint32_t rows = singleRowTile ? 16U : (tiling.groupSize + 15U) / 16U * 16U;
        const uint32_t sBytes = rows * FullQuantLayout::KV_TILE * sizeof(int32_t);
        const uint32_t pBytes = rows * FullQuantLayout::KV_TILE;
        const uint32_t oBytes = rows * FullQuantLayout::HEAD_DIM * sizeof(int32_t);
        const bool batchedQ = tiling.qLayout != 0U;
        const bool headMajorQ = tiling.qLayout == LAYOUT_BNSD;
        const bool headMajorKv = tiling.kvLayout == LAYOUT_BNSD || tiling.kvLayout == LAYOUT_PA_BNBD;
        const uint64_t qHeadStride =
            headMajorQ ? static_cast<uint64_t>(tiling.qSeqCapacity) * tiling.embeddingSize : tiling.embeddingSize;
        const uint32_t scaleHeadStride = headMajorQ ? tiling.qSeqCapacity : 1U;
        const uint64_t kvTokenStride =
            headMajorKv ? tiling.embeddingSize : static_cast<uint64_t>(tiling.kvHeads) * tiling.embeddingSize;
        const uint64_t kvHeadStride =
            headMajorKv ?
                static_cast<uint64_t>(isPaged ? tiling.blockSize : tiling.kvSeqCapacity) * tiling.embeddingSize :
                tiling.embeddingSize;
        StoragePrefix cuQ;
        cuQ.Init(batchedQ ? nullptr : params.cuSeqLengths, tiling.qSeqCapacity);
        StoragePrefix cuKv;
        cuKv.Init(batchedQ ? nullptr : params.cuSeqLengthsKv, tiling.kvSeqCapacity);
        const bool hasSequsedQ = (params.sequsedQ != nullptr);
        const bool hasSequsedKv = (params.sequsedKv != nullptr);
        const uint32_t sparseOrigin = batchedQ ? 0U : static_cast<uint32_t>(cuQ.GetValue(0U));
        const uint32_t localRows = tiling.groupSize;

#ifdef __DAV_C220_VEC__
        GbsaFullQuantVectorArch22<ElementO, singleRowTile, compactUb, fullPage> vector(resource_);
        typename decltype(vector)::EpilogueOnlineSoftmax softmax{vector};
        if constexpr (fullPage) {
            vector.InitPageBufferEvents();
        }
        typename decltype(vector)::EpilogueRescaleO rescaleO{vector};
#else
        GbsaFullQuantCubeArch22<singleRowTile> cube(resource_, tiling.embeddingSize, tiling.kvHeads, headMajorKv);
        typename decltype(cube)::BlockMmadQK qk{cube};
        typename decltype(cube)::BlockMmadPV pv{cube};
        cube.Init();
        bool taskDonePending = false;
#endif

        HeadCursorArch22 cursor{};
        for (const __gm__ int32_t* secPtr = span.data; secPtr < span.end;) {
            const GbsaUnified::L2Section sec{secPtr};
            secPtr = sec.Next();
            const GbsaUnified::CoreRange range = sec.ReadCoreRange(core);
            const uint32_t combines = sec.Combines();
            const __gm__ GbsaMetadata::CombineSchedule* records = combines != 0U ? sec.Records() : nullptr;

            for (uint32_t row = range.firstRow; row < range.rowEnd; ++row) {
                AdvanceHeadCursorArch22<isPaged, false>(row, tiling.kvHeads, hasSequsedQ, hasSequsedKv, cuQ, cuKv,
                                                        sequsedQ_, sequsedKv_, cursor);
                const uint32_t batch = cursor.nextBatch - 1U;
                const uint32_t head = cursor.head;
                const uint32_t tokenInBatch = row - cursor.headStart;
                const uint32_t token = static_cast<uint32_t>(cursor.qStorageStart) + tokenInBatch;
                const uint32_t queryLength = cursor.qActualLen;
                const uint32_t kvLength = cursor.kvActualLen;
                const uint64_t kvStart = static_cast<uint64_t>(cursor.kvStorageStart);
                const uint32_t baseTask = cursor.rowStart + tokenInBatch * tiling.kvHeads + head;

                uint32_t partialTask = 0U;
                bool isFirstCore = false;
                const bool inCombine =
                    combines != 0U && FindSplitRow(records, combines, baseTask, core, partialTask, isFirstCore);
                if (inCombine && !allowSplit) {
                    if (!isFirstCore) {
                        // Saturated pScale (> 127): owning firstCore computes the whole row; sibling cores skip it.
                        continue;
                    }
                }
                const bool isPartial = inCombine && allowSplit;

                const uint64_t queryOffset =
                    headMajorQ ? (static_cast<uint64_t>(batch) * tiling.numHeads * tiling.qSeqCapacity + tokenInBatch) *
                                         tiling.embeddingSize +
                                     head * tiling.groupSize * qHeadStride :
                                 (static_cast<uint64_t>(token) * tiling.numHeads + head * tiling.groupSize) *
                                     tiling.embeddingSize;
                const uint64_t scaleOffset = queryOffset / tiling.embeddingSize;
                const int64_t causalEnd = static_cast<int64_t>(kvLength) - queryLength + tokenInBatch + 1;
                const uint32_t visibleEnd =
                    tiling.maskType == 0U ?
                        kvLength :
                        ((kvLength < queryLength || causalEnd <= 0) ? 0U : static_cast<uint32_t>(causalEnd));
                const uint32_t queryBlock = token - sparseOrigin;
                const uint64_t sparseRow = static_cast<uint64_t>(head) * tiling.qBlockNum + queryBlock;
                const int32_t count = counts_.GetValue(sparseRow);
                const uint32_t selected =
                    count <= 0 ?
                        0U :
                        (static_cast<uint32_t>(count) < tiling.topK ? static_cast<uint32_t>(count) : tiling.topK);
                const uint32_t virtualCount =
                    selected + static_cast<uint32_t>(hasResidualBlock && visibleEnd % tiling.blockShapeY != 0U);

                const bool hasBlockStart = allowSplit && (row == range.firstRow) && (range.firstBlock != 0U);
                const bool hasBlockEnd = allowSplit && (row + 1U == range.rowEnd) && (range.lastBlock != 0U);
                const uint32_t rawBegin =
                    hasBlockStart ? (range.firstBlock < virtualCount ? range.firstBlock : virtualCount) : 0U;
                const uint32_t rawEnd =
                    hasBlockEnd ? (range.lastBlock < virtualCount ? range.lastBlock : virtualCount) : virtualCount;
                const uint32_t explicitBegin = rawBegin < selected ? rawBegin : selected;
                const uint32_t explicitEnd = rawEnd < selected ? rawEnd : selected;
                const uint32_t localSelected = explicitEnd > explicitBegin ? explicitEnd - explicitBegin : 0U;
                const bool includeResidualBlock = hasResidualBlock && rawBegin <= selected && rawEnd > selected;

                auto indices = indices_[sparseRow * tiling.topK + explicitBegin];
                SparseSource<isPaged, hasResidualBlock, AscendC::GlobalTensor<int32_t>> source(
                    indices, table_[static_cast<uint64_t>(batch) * tiling.maxBlocksPerBatch], tiling.blockShapeY,
                    visibleEnd, tiling.maxBlocksPerBatch, localSelected, tiling.embeddingSize, kvTokenStride,
                    kvHeadStride, includeResidualBlock);
                const uint32_t validBlocks = source.CountValid(localSelected);
                const uint32_t blocksPerTile = FullQuantLayout::KV_TILE / tiling.blockShapeY;
                const uint32_t rounds = (validBlocks + blocksPerTile - 1U) / blocksPerTile;
                auto gS = scores_[static_cast<uint64_t>(core) * FullQuantLayout::STAGES * sBytes / sizeof(int32_t)];
                auto gP = probability_[static_cast<uint64_t>(core) * FullQuantLayout::STAGES * pBytes];
                auto gOTmp =
                    temporary_[static_cast<uint64_t>(core) * FullQuantLayout::STAGES * oBytes / sizeof(int32_t)];

#ifdef __DAV_C220_VEC__
                // For an empty task, QK_READY tells Vector it can write back.
                // Cube sends it after consuming any pending TASK_DONE.
                if (rounds == 0U) {
                    AscendC::CrossCoreWaitFlag(QK_READY);
                }
                vector.Init(localRows, qScale_[scaleOffset], vScale_[head * tiling.vScaleStride0], pScale_,
                            tiling.embeddingSize, scaleHeadStride, head);
                auto taskKScale = kScale_;
                uint64_t scaleKvStart = kvStart;
                uint64_t scaleKvTokens = tiling.totalKvTokens;
                if (batchedQ && !isPaged) {
                    taskKScale = kScale_[static_cast<uint64_t>(batch) * tiling.kvHeads * tiling.kvSeqCapacity];
                    scaleKvStart = 0U;
                    scaleKvTokens = tiling.kvSeqCapacity;
                }
                // Reuse head K-scale cache in UB whenever this core visits >=2 contiguous tokens of the same head.
                constexpr uint32_t SINGLE_QUERY_KSCALE_CACHE_MAX_KV_LENGTH = 4096U;
                const bool cacheSingleQueryKScale =
                    isPaged && queryLength == 1U && kvLength <= SINGLE_QUERY_KSCALE_CACHE_MAX_KV_LENGTH;
                const uint32_t headEndInCore = cursor.headEnd < range.rowEnd ? cursor.headEnd : range.rowEnd;
                const uint32_t headStartInCore = cursor.headStart > range.firstRow ? cursor.headStart : range.firstRow;
                const bool multipleTokensInHead = headEndInCore > headStartInCore + 1U;
                const bool reuseKScale =
                    !fullPage && !isPartial && (multipleTokensInHead || cacheSingleQueryKScale) && rounds > 0U;
                const bool useKScaleCache =
                    !fullPage && softmax.template PrepareHeadKScaleCache<isPaged>(
                                     taskKScale, source, batch, tiling.kScaleStride0, head, kvLength, scaleKvStart,
                                     scaleKvTokens, tiling.blockShapeY, reuseKScale);
#else
                if (rounds == 0U) {
                    if (taskDonePending) {
                        AscendC::CrossCoreWaitFlag(TASK_DONE);
                    }
                    AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(QK_READY);
                    taskDonePending = true;
                    continue;
                }
                qk.LoadQuery(query_[queryOffset], localRows, head, qHeadStride);
#endif
                Tile tiles[FullQuantLayout::STAGES];
#ifdef __DAV_C220_VEC__
                CopyPlan spanPlan;
#else
                // compactUb dispatch guarantees Y>=4, hence at most 32 sparse records per 128-token chunk.
                using CubePlan = std::conditional_t<fullPage, VCopyPlanStorage<1U>,
                                                    std::conditional_t<compactUb, CompactVCopyPlan, VCopyPlan>>;
                CubePlan kvPlans[FullQuantLayout::STAGES];
#endif
                uint32_t selectionCursor = 0U;
                const uint32_t lead = rounds < FullQuantLayout::PRE_LAUNCH ? rounds : FullQuantLayout::PRE_LAUNCH;
                for (uint32_t step = 0U; step < rounds + lead; ++step) {
                    if (step < rounds) {
                        const uint32_t stage = step % FullQuantLayout::STAGES;
#ifdef __DAV_C220_VEC__
                        if (vector.HasRows()) {
                            if constexpr (fullPage) {
                                tiles[stage] = source.PageTile(selectionCursor, validBlocks);
                                softmax.template PrefetchPageKScale<isPaged>(taskKScale, tiles[stage],
                                                                             tiling.kScaleStride0, head, step,
                                                                             scaleKvStart, scaleKvTokens);
                            } else if (useKScaleCache) {
                                tiles[stage] = softmax.PrefetchCachedKScale(source, selectionCursor, validBlocks, step,
                                                                            tiling.blockShapeY);
                            } else {
                                if (tiling.blockShapeY * sizeof(float) < 32U) {
                                    auto ubPlan = vector.GetCopyPlan();
                                    vector.BeginCopyPlan();
                                    tiles[stage] = source.NextTile(selectionCursor, validBlocks, &ubPlan);
                                    softmax.template PrefetchKScale<isPaged>(
                                        taskKScale, tiles[stage], tiling.kScaleStride0, head, step, scaleKvStart,
                                        scaleKvTokens, tiling.blockShapeY, ubPlan);
                                    vector.EndCopyPlan();
                                } else {
                                    tiles[stage] = source.NextTile(selectionCursor, validBlocks, &spanPlan);
                                    softmax.template PrefetchKScale<isPaged>(
                                        taskKScale, tiles[stage], tiling.kScaleStride0, head, step, scaleKvStart,
                                        scaleKvTokens, tiling.blockShapeY, spanPlan);
                                }
                            }
                        }
                        softmax.PrepareQScale(tiling.scaleValue);
                        AscendC::CrossCoreWaitFlag(QK_READY);
                        softmax.Softmax(gS[stage * sBytes / sizeof(int32_t)], gP[stage * pBytes], tiles[stage], step,
                                        tiling.scaleValue);
                        AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(P_READY);
#else
                        tiles[stage] = fullPage ? source.PageTile(selectionCursor, validBlocks) :
                                                  source.DescribeTile(selectionCursor, validBlocks);
                        qk.template Qk<isPaged>(key_, gS[stage * sBytes / sizeof(int32_t)], tiles[stage],
                                                tiling.kStride0, tiling.vStride0, tiling.kvHeads, head, kvStart, source,
                                                kvPlans[stage]);
                        AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(QK_READY);
#endif
                    }
                    if (step >= lead) {
                        const uint32_t round = step - lead;
                        const uint32_t stage = round % FullQuantLayout::STAGES;
#ifdef __DAV_C220_VEC__
                        AscendC::CrossCoreWaitFlag(PV_READY);
                        rescaleO.Update(gOTmp[stage * oBytes / sizeof(int32_t)], round);
#else
                        pv.PrefetchV(value_, tiles[stage], tiling.kvHeads, kvPlans[stage], 0);
                        if (taskDonePending) {
                            AscendC::CrossCoreWaitFlag(TASK_DONE);
                            taskDonePending = false;
                        }
                        AscendC::CrossCoreWaitFlag(P_READY);
                        pv.PrefetchP(gP[stage * pBytes], stage, tiles[stage]);
                        pv.Pv(value_, gOTmp[stage * oBytes / sizeof(int32_t)], tiles[stage], tiling.kvHeads, stage,
                              kvPlans[stage]);
                        AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(PV_READY);
#endif
                    }
                }
#ifdef __DAV_C220_VEC__
                if (isPartial) {
                    rescaleO.StorePartial(partialO, partialLse, partialTask, tiling.groupSize, tiling.fdLseSubStride);
                } else {
                    rescaleO.Store(output_[queryOffset], qHeadStride);
                    if constexpr (outputLse) {
                        const uint64_t lseOffset =
                            batchedQ ? (static_cast<uint64_t>(batch) * tiling.numHeads + head * tiling.groupSize) *
                                               tiling.qSeqCapacity +
                                           tokenInBatch :
                                       scaleOffset;
                        rescaleO.StoreLse(lse[lseOffset], batchedQ ? tiling.qSeqCapacity : 1U);
                    }
                }
                vector.Finish();
                AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(TASK_DONE);
#else
                qk.ReleaseQuery();
                taskDonePending = true;
#endif
            }
        }
#ifdef __DAV_C220_VEC__
        if constexpr (fullPage) {
            vector.DrainPageBufferEvents();
        }
#else
        if (taskDonePending) {
            AscendC::CrossCoreWaitFlag(TASK_DONE);
        }
        cube.Finish();
#endif
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void Bind(const GbsaKernelParamsArch22& params, const FullQuantScales& scales,
                                const Tiling& tiling)
    {
        query_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(params.q));
        key_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(params.k));
        value_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(params.v));
        output_.SetGlobalBuffer(reinterpret_cast<__gm__ ElementO*>(params.o));
        indices_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(params.sparseBlockIdx));
        counts_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(params.sparseBlockCount));
        table_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(params.blockTable));
        cuSeqLengthsQ_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(params.cuSeqLengths));
        cuSeqLengthsKv_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(params.cuSeqLengthsKv));
        sequsedQ_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(params.sequsedQ));
        sequsedKv_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(params.sequsedKv));
        qScale_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scales.query));
        kScale_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scales.key));
        vScale_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scales.value));
        pScale_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scales.probability));
        scores_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(params.workSpace));
        probability_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(params.workSpace + tiling.mm1OutSize));
        temporary_.SetGlobalBuffer(
            reinterpret_cast<__gm__ int32_t*>(params.workSpace + tiling.mm1OutSize + tiling.smOnlineOutSize));
    }

    NpuArch::Arch::Int8StaticResource resource_;
    AscendC::GlobalTensor<int8_t> query_, key_, value_, probability_;
    AscendC::GlobalTensor<int32_t> indices_, counts_, table_, sequsedQ_, sequsedKv_, scores_, temporary_;
    AscendC::GlobalTensor<int64_t> cuSeqLengthsQ_, cuSeqLengthsKv_;
    AscendC::GlobalTensor<float> qScale_, kScale_, vScale_, pScale_;
    AscendC::GlobalTensor<ElementO> output_;
};

} // namespace GbsaKernelArch22::Int8
#endif
