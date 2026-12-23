/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GENERIC_BLOCK_SPARSE_ATTENTION_KERNEL_ARCH22_UNION_H
#define GENERIC_BLOCK_SPARSE_ATTENTION_KERNEL_ARCH22_UNION_H

#include "../kernel_common.hpp"
#include "../generic_block_sparse_attention_metadata_kernel.h"
#include "../generic_block_sparse_attention_fd_utils.h"
#include "../gbsa_unified_section_protocol.hpp"
#include "../gbsa_sparse_kv_geometry.hpp"
#include "kernel_utils.hpp"
#include "gbsa_arch22_layout_utils.hpp"
#include "generic_block_sparse_attention_fd_combine_arch22.h"

using namespace NpuArch;

namespace GbsaKernelArch22 {

// maskType=3 (union exactMask): ND GM-workspace pipeline with unified contiguous L2/L3 sections.
// One task = one union group of <= blockShapeX (even in [2, 16]) Q tokens x groupSize heads (<= 128 rows).
template <class BlockMmadQK, class EpilogueOnlineSoftmax, class BlockMmadPV, class EpilogueRescaleO, bool isPaged,
          uint32_t qLayout, uint32_t kvLayout>
class GbsaUnionKernelArch22 {
public:
    using ArchTag = typename BlockMmadPV::ArchTag;

    using ElementQ = typename BlockMmadQK::ElementA;
    using ElementK = typename BlockMmadQK::ElementB;
    using ElementS = typename EpilogueOnlineSoftmax::ElementInput;
    using ElementP = typename BlockMmadPV::ElementA;
    using ElementV = typename BlockMmadPV::ElementB;
    using ElementOTmp = typename BlockMmadPV::ElementC;
    using ElementO = typename BlockMmadQK::ElementA;

    using LayoutQ = layout::RowMajor;
    using LayoutK = layout::ColumnMajor;
    using LayoutS = layout::RowMajor;
    using LayoutP = layout::RowMajor;
    using LayoutV = layout::RowMajor;
    using LayoutO = layout::RowMajor;
    using LayoutOTmp = layout::RowMajor;
    using LayoutLse = layout::RowMajor;
    using LayoutUpdate = layout::RowMajor;

    static constexpr uint32_t PRE_LAUNCH = 2;
    static constexpr uint32_t MAX_CROSS_CORE_BUF_STAGES = PRE_LAUNCH + 1;
    static constexpr uint64_t WORKSPACE_BLOCK_SIZE_DB = 131072;
    static constexpr uint32_t QK_READY_ID = 1;
    static constexpr uint32_t SOFTMAX_READY_ID = 2;
    static constexpr uint32_t PV_READY_ID = 3;

    __aicore__ inline GbsaUnionKernelArch22() {}

    __aicore__ inline void operator()(GbsaKernelParamsArch22 const& params)
    {
        GET_TILING_DATA_WITH_STRUCT(GenericBlockSparseAttn::GenericBlockSparseAttentionTilingData, tilingDataLocal,
                                    params.tiling);
        const GenericBlockSparseAttn::GenericBlockSparseAttentionTilingData* tilingData = &tilingDataLocal;
        __gm__ const auto* meta = reinterpret_cast<__gm__ const GbsaMetadata::Metadata*>(params.metaData);
        const uint32_t physicalAicNum = AscendC::GetBlockNum();
        if (!GbsaFd::ValidateMetadata<false, GbsaSchedule::QUANT_NONE, GbsaSchedule::MASK_UNION>(meta, tilingData,
                                                                                                 physicalAicNum)) {
            return;
        }
        totalTaskNum_ = static_cast<uint32_t>(meta->saTotalTaskNum);
        FetchTilingData(tilingData);

        uint32_t coreIdx = 0U;
#ifdef __DAV_C220_VEC__
        coreIdx = AscendC::GetBlockIdx() / AscendC::GetSubBlockNum();
#endif
#ifdef __DAV_C220_CUBE__
        coreIdx = AscendC::GetBlockIdx();
#endif

        ClearStoragePadding(params, tilingData, coreIdx, physicalAicNum);
        if (totalTaskNum_ == 0U) {
            return;
        }
        RunUnifiedSections(params, tilingData, meta, coreIdx);
    }

private:
    __aicore__ inline void InitPipeFlags()
    {
#ifdef __DAV_C220_CUBE__
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID2);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID3);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID4);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID5);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID6);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID7);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID2);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID3);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID4);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID5);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID6);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID7);
#endif
#ifdef __DAV_C220_VEC__
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID2);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID3);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID4);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID5);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID6);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID3);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
#endif
    }

    __aicore__ inline void ReleasePipeFlags()
    {
#ifdef __DAV_C220_CUBE__
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID4);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID5);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID6);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID7);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID4);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID5);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID6);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID7);
#endif
#ifdef __DAV_C220_VEC__
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID4);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID5);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID6);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID3);
#endif
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void ClearStoragePadding(
        GbsaKernelParamsArch22 const& params,
        const GenericBlockSparseAttn::GenericBlockSparseAttentionTilingData* tilingData, uint32_t coreIdx,
        uint32_t coreNum)
    {
        if (params.sequsedQ == nullptr) {
            return;
        }
#ifdef __DAV_C220_VEC__
        const uint32_t qCapacity = tilingData->qSeqCapacity;
        const uint64_t qHeadStride = qLayout == 2U ? static_cast<uint64_t>(qCapacity) * embed_ : embed_;
        StoragePrefix gCuSeqLengths;
        gCuSeqLengths.Init(params.cuSeqLengths, qCapacity);
        AscendC::GlobalTensor<int32_t> gSequsedQ;
        gSequsedQ.SetGlobalBuffer((__gm__ int32_t*)params.sequsedQ);
        AscendC::GlobalTensor<ElementO> gO;
        gO.SetGlobalBuffer((__gm__ ElementO*)params.o);
        AscendC::GlobalTensor<float> gLse;
        gLse.SetGlobalBuffer((__gm__ float*)params.softmaxLse);

        EpilogueRescaleO epilogueRescaleO(resource);
        epilogueRescaleO.SetHeadStrides(qHeadStride, qLayout == 0U ? 1U : qCapacity);
        uint64_t paddingTask = 0U;
        for (uint32_t batchIdx = 0U; batchIdx < batch_; ++batchIdx) {
            const int64_t storageStart = gCuSeqLengths.GetValue(batchIdx);
            const int64_t storageEnd = gCuSeqLengths.GetValue(batchIdx + 1U);
            const int64_t storageLen = storageEnd - storageStart;
            const int64_t actualLen = static_cast<int64_t>(gSequsedQ.GetValue(batchIdx));
            for (int64_t token = actualLen; token < storageLen; ++token) {
                for (uint32_t kvHeadIdx = 0U; kvHeadIdx < kvHeads_; ++kvHeadIdx, ++paddingTask) {
                    if (paddingTask % coreNum != coreIdx) {
                        continue;
                    }
                    const uint64_t qStorageToken = static_cast<uint64_t>(storageStart + token);
                    const uint32_t qHeadStart = kvHeadIdx * groupSize_;
                    const uint64_t gmOffsetO = TensorOffset(qLayout, batchIdx, static_cast<uint32_t>(token),
                                                            qStorageToken, qHeadStart, qHeads_, embed_, qCapacity);
                    const uint64_t gmOffsetLse =
                        LseOffset(qLayout, batchIdx, static_cast<uint32_t>(token), static_cast<uint32_t>(qStorageToken),
                                  qHeadStart, qHeads_, qCapacity);
                    epilogueRescaleO.WriteEmptyOutput(gO[gmOffsetO], gLse[gmOffsetLse], groupSize_, embed_);
                }
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();
#endif
    }

    __aicore__ inline void FinishCombine(
        GbsaKernelParamsArch22 const& params,
        const GenericBlockSparseAttn::GenericBlockSparseAttentionTilingData* tilingData,
        __gm__ const GbsaMetadata::CombineSchedule* records, uint32_t count, bool reuse)
    {
        AscendC::SyncAll<false>();
#ifdef __DAV_C220_VEC__
        AscendC::GlobalTensor<float> gPartialLse;
        gPartialLse.SetGlobalBuffer((__gm__ float*)(params.workSpace + tilingData->fdPartialLseOffset));
        AscendC::GlobalTensor<float> gPartialO;
        gPartialO.SetGlobalBuffer((__gm__ float*)(params.workSpace + tilingData->fdPartialOOffset));
        AscendC::GlobalTensor<ElementO> gO;
        gO.SetGlobalBuffer((__gm__ ElementO*)params.o);
        AscendC::GlobalTensor<float> gLse;
        gLse.SetGlobalBuffer((__gm__ float*)params.softmaxLse);
        StoragePrefix gCuSeqLengths;
        gCuSeqLengths.Init(params.cuSeqLengths, tilingData->qSeqCapacity);
        AscendC::GlobalTensor<int32_t> gSequsedQ;
        const bool hasSequsedQ = (params.sequsedQ != nullptr);
        if (hasSequsedQ) {
            gSequsedQ.SetGlobalBuffer((__gm__ int32_t*)params.sequsedQ);
        }
        using RescaleDispatchPolicy = typename EpilogueRescaleO::DispatchPolicy;
        constexpr bool OUTPUT_LSE = RescaleDispatchPolicy::LSE_MODE == Epilogue::LseMode::OUT_ONLY;
        GenericBlockSparseAttentionFdCombineArch22<ElementO, Arch::Resource<ArchTag>, OUTPUT_LSE, true> combine(
            resource);
        combine.Run(records, count, tilingData, gPartialLse, gPartialO, gO, gLse, gCuSeqLengths, gSequsedQ,
                    hasSequsedQ);
#endif
        if (reuse) {
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::SyncAll<false>();
        }
    }

    __aicore__ inline void RunUnifiedSections(
        GbsaKernelParamsArch22 const& params,
        const GenericBlockSparseAttn::GenericBlockSparseAttentionTilingData* tilingData,
        __gm__ const GbsaMetadata::Metadata* meta, uint32_t coreIdx)
    {
        const uint32_t syncMinRows =
            GbsaSchedule::GetScheduleProfile(GbsaSchedule::QUANT_NONE, 1U, 128U, GbsaSchedule::MASK_UNION,
                                             GbsaFd::CURRENT_ARCH, 0U, blockShapeX_)
                .l2SyncMinRows /
            blockShapeX_;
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
            RunSpan(params, tilingData, span, coreIdx);
            if (combines != 0U) {
                FinishCombine(params, tilingData, last.Records(), combines, cursor < end);
                continue;
            }
            if (cursor < end) {
                AscendC::SyncAll<false>();
            }
        }
    }

    __aicore__ inline void RunSpan(GbsaKernelParamsArch22 const& params,
                                   const GenericBlockSparseAttn::GenericBlockSparseAttentionTilingData* tilingData,
                                   const GbsaUnified::UnifiedSpan& span, uint32_t coreIdx)
    {
        const uint32_t qCapacity = tilingData->qSeqCapacity;
        const uint32_t kvCapacity = tilingData->kvSeqCapacity;
        const uint64_t qHeadStride = qLayout == 2U ? static_cast<uint64_t>(qCapacity) * embed_ : embed_;
        const uint64_t qTokenStride = qLayout == 2U ? embed_ : static_cast<uint64_t>(qHeads_) * embed_;

        AscendC::GlobalTensor<ElementQ> gQ;
        gQ.SetGlobalBuffer((__gm__ ElementQ*)params.q);
        AscendC::GlobalTensor<ElementK> gK;
        gK.SetGlobalBuffer((__gm__ ElementK*)params.k);
        AscendC::GlobalTensor<ElementV> gV;
        gV.SetGlobalBuffer((__gm__ ElementV*)params.v);
        AscendC::GlobalTensor<int32_t> gSparseBlockIdx;
        gSparseBlockIdx.SetGlobalBuffer((__gm__ int32_t*)params.sparseBlockIdx);
        AscendC::GlobalTensor<int32_t> gBlockTable;
        if constexpr (isPaged) {
            gBlockTable.SetGlobalBuffer((__gm__ int32_t*)params.blockTable);
        }
        StoragePrefix gCuSeqLengthsKv;
        gCuSeqLengthsKv.Init(params.cuSeqLengthsKv, kvCapacity);
        AscendC::GlobalTensor<int32_t> gSparseBlockCount;
        gSparseBlockCount.SetGlobalBuffer((__gm__ int32_t*)params.sparseBlockCount);
        AscendC::GlobalTensor<int32_t> gExactMask;
        gExactMask.SetGlobalBuffer((__gm__ int32_t*)params.attenMask);
        StoragePrefix gCuSeqLengths;
        gCuSeqLengths.Init(params.cuSeqLengths, qCapacity);
        AscendC::GlobalTensor<int32_t> gSequsedQ;
        const bool hasSequsedQ = (params.sequsedQ != nullptr);
        if (hasSequsedQ) {
            gSequsedQ.SetGlobalBuffer((__gm__ int32_t*)params.sequsedQ);
        }
        AscendC::GlobalTensor<int32_t> gSequsedKv;
        const bool hasSequsedKv = (params.sequsedKv != nullptr);
        if (hasSequsedKv) {
            gSequsedKv.SetGlobalBuffer((__gm__ int32_t*)params.sequsedKv);
        }
        AscendC::GlobalTensor<ElementO> gO;
        gO.SetGlobalBuffer((__gm__ ElementO*)params.o);
        AscendC::GlobalTensor<float> gLse;
        gLse.SetGlobalBuffer((__gm__ float*)params.softmaxLse);
        AscendC::GlobalTensor<float> gPartialLse;
        gPartialLse.SetGlobalBuffer((__gm__ float*)(params.workSpace + tilingData->fdPartialLseOffset));
        AscendC::GlobalTensor<float> gPartialO;
        gPartialO.SetGlobalBuffer((__gm__ float*)(params.workSpace + tilingData->fdPartialOOffset));

        // Workspace: [S][P][OTmp][OUpdate].
        AscendC::GlobalTensor<ElementS> gS;
        gS.SetGlobalBuffer((__gm__ ElementS*)params.workSpace);
        AscendC::GlobalTensor<ElementP> gP;
        gP.SetGlobalBuffer((__gm__ ElementP*)(params.workSpace + mm1OutSize_));
        AscendC::GlobalTensor<ElementOTmp> gOTmp;
        gOTmp.SetGlobalBuffer((__gm__ ElementOTmp*)(params.workSpace + mm1OutSize_ + smOnlineOutSize_));
        AscendC::GlobalTensor<ElementOTmp> gOUpdate;
        gOUpdate.SetGlobalBuffer(
            (__gm__ ElementOTmp*)(params.workSpace + mm1OutSize_ + smOnlineOutSize_ + mm2OutSize_));

        InitPipeFlags();

#ifdef __DAV_C220_CUBE__
        uint32_t embedRoundQk = RoundUp(embed_, 16);
        const uint32_t l1KSize = BlockMmadQK::L1TileShape::N * embedRoundQk * sizeof(ElementK);
        const uint32_t l1QkSize = BlockMmadQK::L1TileShape::M * embedRoundQk * sizeof(ElementQ) + 2U * l1KSize;
        // For D=256 and 512 KV columns, place P at K1 and V after P.
        // Q stays resident. The shared K1/P event serializes L1 reuse.
        const bool shareK1WithQk = embed_ == 256U && kvBaseTile_ == 512U;
        const uint32_t l1PvStart = shareK1WithQk ? l1QkSize - l1KSize : l1QkSize;
        BlockMmadQK blockMmadQK(resource, 0, embedRoundQk);
        BlockMmadPV blockMmadPV(resource, l1PvStart, kvBaseTile_, shareK1WithQk);
        constexpr uint32_t copySubTiles =
            GbsaSparsePairCopy::KV_COPY_MAX_TILE_TOKENS / GbsaSparsePairCopy::KV_COPY_SUB_TILE_TOKENS;
        GbsaSparsePairCopy::KvCopySegment kvCopyRecords[MAX_CROSS_CORE_BUF_STAGES *
                                                        GbsaSparsePairCopy::KV_COPY_MAX_TILE_TOKENS /
                                                        GbsaSparsePairCopy::KV_COPY_MIN_BLOCK_Y];
        GbsaSparsePairCopy::KvCopyInfo kvCopyInfos[MAX_CROSS_CORE_BUF_STAGES][copySubTiles];
        const bool saveKvCopyInfo = isPaged && kvBaseTile_ <= GbsaSparsePairCopy::KV_COPY_MAX_TILE_TOKENS &&
                                    blockShapeY_ != 0U &&
                                    (GbsaSparsePairCopy::KV_COPY_SUB_TILE_TOKENS % blockShapeY_) == 0U;
        const uint32_t tileRecordCount = saveKvCopyInfo ? kvBaseTile_ / blockShapeY_ : 0U;
        const uint32_t subTileRecordCount =
            saveKvCopyInfo ? GbsaSparsePairCopy::KV_COPY_SUB_TILE_TOKENS / blockShapeY_ : 0U;
        for (uint32_t slot = 0; slot < MAX_CROSS_CORE_BUF_STAGES; ++slot) {
            for (uint32_t sub = 0; sub < copySubTiles; ++sub) {
                kvCopyInfos[slot][sub].records = kvCopyRecords + slot * tileRecordCount + sub * subTileRecordCount;
            }
        }
#endif

#ifdef __DAV_C220_VEC__
        EpilogueOnlineSoftmax epilogueOnlineSoftmax(resource, scaleValue_);
        EpilogueRescaleO epilogueRescaleO(resource);
        epilogueRescaleO.SetHeadStrides(qHeadStride, qLayout == 0U ? 1U : qCapacity);
        if (qLayout != 0U || kvHeads_ != 1U) {
            epilogueRescaleO.SetUnionRowStrides(groupSize_, qTokenStride, qLayout == 0U ? qHeads_ : 1U);
        }
        epilogueOnlineSoftmax.SetExactMask(gExactMask, groupSize_);
#endif

        const uint32_t groupSize = groupSize_;
        const uint32_t partialRowStride = groupSize * blockShapeX_;
        const int64_t strideKVRow =
            (kvLayout == 2U || kvLayout == 3U) ? embed_ : static_cast<int64_t>(kvHeads_) * embed_;
        const uint32_t embedRound = RoundUp(embed_, 16);

        HeadCursorArch22 cursor{};
        for (const __gm__ int32_t* secPtr = span.data; secPtr < span.end;) {
            const GbsaUnified::L2Section sec{secPtr};
            secPtr = sec.Next();
            const GbsaUnified::CoreRange range = sec.ReadCoreRange(coreIdx);
            const uint32_t combines = sec.Combines();
            const __gm__ GbsaMetadata::CombineSchedule* records = combines != 0U ? sec.Records() : nullptr;

            for (uint32_t row = range.firstRow; row < range.rowEnd; ++row) {
                AdvanceHeadCursorArch22<isPaged, true>(row, kvHeads_, hasSequsedQ, hasSequsedKv, gCuSeqLengths,
                                                       gCuSeqLengthsKv, gSequsedQ, gSequsedKv, cursor, blockShapeX_);
                const uint32_t batchIdx = cursor.nextBatch - 1U;
                const uint32_t kvHeadIdx = cursor.head;
                const uint32_t unitInBatch = row - cursor.headStart;
                const uint32_t globalQBlock = cursor.groupBase + unitInBatch;
                const uint32_t baseTask = cursor.rowStart + unitInBatch * kvHeads_ + kvHeadIdx;
                const uint32_t qSeqlen = cursor.qActualLen;
                const uint32_t kvSeqlen = cursor.kvActualLen;
                const int64_t kvStorageStart = cursor.kvStorageStart;
                const uint32_t qHeadStart = kvHeadIdx * groupSize;
                const uint32_t qTokenInBatch = unitInBatch * blockShapeX_;
                const uint32_t rowsInUnit = min(blockShapeX_, qSeqlen - qTokenInBatch);
                const uint32_t taskRows = rowsInUnit * groupSize;
                const uint64_t qStorageToken = static_cast<uint64_t>(cursor.qStorageStart) + qTokenInBatch;

                uint32_t fdPartialTaskId = 0U;
                uint32_t fdPartialCount = 0U;
                const bool isFdPartial =
                    combines != 0U && GbsaFd::FindPartialTask(records, static_cast<int32_t>(combines), baseTask,
                                                              coreIdx, fdPartialTaskId, fdPartialCount);

                const int64_t gmOffsetQ = TensorOffset(qLayout, batchIdx, qTokenInBatch, qStorageToken, qHeadStart,
                                                       qHeads_, embed_, qCapacity);
                const int64_t gmOffsetO = gmOffsetQ;
                const int64_t gmOffsetLse =
                    LseOffset(qLayout, batchIdx, qTokenInBatch, static_cast<uint32_t>(qStorageToken), qHeadStart,
                              qHeads_, qCapacity);

                if (kvSeqlen == 0U) {
#ifdef __DAV_C220_VEC__
                    if (isFdPartial) {
                        epilogueRescaleO.WriteNeutralPartial(gPartialO, gPartialLse, fdPartialTaskId, taskRows, embed_,
                                                             tilingData->fdLseSubStride, partialRowStride);
                    } else {
                        epilogueRescaleO.WriteEmptyOutput(gO[gmOffsetO], gLse[gmOffsetLse], taskRows, embed_);
                    }
#endif
                    continue;
                }

                // Union index is [kvHeads, G, U]; packed task unit index is the global group index.
                const int64_t sparseIdxBase =
                    static_cast<int64_t>(kvHeadIdx) * qBlockNum_ * topK_ + static_cast<int64_t>(globalQBlock) * topK_;
                const int64_t countOffset =
                    static_cast<int64_t>(kvHeadIdx) * qBlockNum_ + static_cast<int64_t>(globalQBlock);
                const int32_t rawCount = gSparseBlockCount.GetValue(countOffset);
                uint32_t explicitBlockCount = rawCount > 0 ? static_cast<uint32_t>(rawCount) : 0U;
                explicitBlockCount = explicitBlockCount < topK_ ? explicitBlockCount : topK_;

                const bool hasBlockStart = (row == range.firstRow) && (range.firstBlock != 0U);
                const bool hasBlockEnd = (row + 1U == range.rowEnd) && (range.lastBlock != 0U);
                const uint32_t explicitBegin =
                    hasBlockStart ? (range.firstBlock < explicitBlockCount ? range.firstBlock : explicitBlockCount) :
                                    0U;
                const uint32_t explicitEnd =
                    hasBlockEnd ? (range.lastBlock < explicitBlockCount ? range.lastBlock : explicitBlockCount) :
                                  explicitBlockCount;
                const uint32_t localExplicitBlockCount = explicitEnd > explicitBegin ? explicitEnd - explicitBegin : 0U;
                const uint32_t selectNum = localExplicitBlockCount;
                auto gSparseBlockIdxBase = gSparseBlockIdx[sparseIdxBase];
                auto gTaskSparseBlockIdx = gSparseBlockIdxBase[explicitBegin];

                // No causal visible-prefix clip; residual is disabled for union.
                // Non-const: BlockMmadQK/PV take uint32_t& for kvSeqlen.
                uint32_t visibleKvEnd = kvSeqlen;
                uint32_t validKvTokens = 0U;
                if (localExplicitBlockCount > 0U) {
                    GbsaSparseGeometry::CalcSparseKvSize(gTaskSparseBlockIdx, localExplicitBlockCount, blockShapeY_,
                                                         visibleKvEnd, validKvTokens);
                }
                const uint32_t kvSLoopNum = (validKvTokens + kvBaseTile_ - 1U) / kvBaseTile_;
                const uint32_t yBlockNum = (visibleKvEnd + blockShapeY_ - 1U) / blockShapeY_;
                constexpr uint32_t residualBlockId = 0U;
                const int64_t gmOffsetKvBase = kvLayout == 3U ? static_cast<int64_t>(kvHeadIdx) * blockSize_ * embed_ :
                                                                TensorOffset(kvLayout, batchIdx, 0U, kvStorageStart,
                                                                             kvHeadIdx, kvHeads_, embed_, kvCapacity);
                if (kvSLoopNum == 0U) {
#ifdef __DAV_C220_VEC__
                    if (isFdPartial) {
                        epilogueRescaleO.WriteNeutralPartial(gPartialO, gPartialLse, fdPartialTaskId, taskRows, embed_,
                                                             tilingData->fdLseSubStride, partialRowStride);
                    } else {
                        epilogueRescaleO.WriteEmptyOutput(gO[gmOffsetO], gLse[gmOffsetLse], taskRows, embed_);
                    }
#endif
                    continue;
                }
                const uint32_t preLaunch = (kvSLoopNum > PRE_LAUNCH) ? PRE_LAUNCH : 0U;

                const uint32_t rowNum = taskRows;
                const uint32_t rowNumRound = RoundUp(rowNum, 16);
                const int64_t blockTOffset = static_cast<int64_t>(batchIdx) * maxBlocksPerBatch_;
                // Contiguous TND [tok][head] rows: split rows across subcores.
                const uint32_t qSBlockSize = taskRows;
                constexpr uint32_t qNBlockSize = 1U;
                const uint32_t kvTileWidth = kvBaseTile_;
                AscendC::GlobalTensor<int32_t> gBatchBlockTable;
                if constexpr (isPaged) {
                    gBatchBlockTable = gBlockTable[blockTOffset];
                }

#ifdef __DAV_C220_CUBE__
                LayoutQ gmQLayout(rowNum, embed_, qHeadStride);
                if (qLayout == 2U || kvHeads_ != 1U) {
                    blockMmadQK.LoadUnionQ(gQ[gmOffsetQ], rowsInUnit, groupSize, embed_, qTokenStride, qHeadStride);
                } else {
                    uint32_t qLoadGroup = rowNum;
                    blockMmadQK.loadQGM(gQ[gmOffsetQ], gmQLayout, rowNum, qLoadGroup, embed_);
                }
#endif

#ifdef __DAV_C220_VEC__
                LayoutO gmOLayout(qSBlockSize, embed_);
                LayoutLse gmLseLayout(qSBlockSize, qLayout == 0U ? 1U : qHeads_);
#endif
                for (uint32_t kvBlockIdx = 0; kvBlockIdx < kvSLoopNum + preLaunch; kvBlockIdx++) {
                    if (kvBlockIdx < kvSLoopNum) {
                        const uint32_t tileStart = kvBlockIdx * kvBaseTile_;
                        const uint32_t kvSTileSizeAct = min(kvBaseTile_, validKvTokens - tileStart);
                        const int64_t gmOffsetK = gmOffsetKvBase;

                        const uint32_t stageId = kvBlockIdx % MAX_CROSS_CORE_BUF_STAGES;
                        const uint64_t gmOffsetS =
                            static_cast<uint64_t>(coreIdx) * WORKSPACE_BLOCK_SIZE_DB * MAX_CROSS_CORE_BUF_STAGES +
                            static_cast<uint64_t>(stageId) * WORKSPACE_BLOCK_SIZE_DB;

#ifdef __DAV_C220_CUBE__
                        auto* kvCopyInfo = kvCopyInfos[stageId];
                        for (uint32_t pi = 0; pi < copySubTiles; ++pi) {
                            kvCopyInfo[pi].count = GbsaSparsePairCopy::KV_COPY_INVALID_COUNT;
                        }
                        LayoutK gmKLayout(strideKVRow, kvTileWidth);
                        LayoutS ubSLayout(rowNumRound, RoundUp(kvSTileSizeAct, 16));
                        GemmCoord actualBlockShapeQK{rowNum, kvSTileSizeAct, embed_};

                        blockMmadQK(gQ[gmOffsetQ], gK[gmOffsetK], gS[gmOffsetS], gBatchBlockTable, gTaskSparseBlockIdx,
                                    gmQLayout, gmKLayout, ubSLayout, actualBlockShapeQK, kvBlockIdx, kvSLoopNum,
                                    kvBaseTile_, strideKVRow, blockShapeY_, selectNum, yBlockNum, visibleKvEnd,
                                    blockSize_, kStride0_, localExplicitBlockCount, residualBlockId, vStride0_,
                                    saveKvCopyInfo ? kvCopyInfo : nullptr);

                        NpuArch::Arch::CrossCoreSetFlag<0x2, PIPE_FIX>(qkReady_);
#endif

#ifdef __DAV_C220_VEC__
                        const uint64_t gmOffsetP = gmOffsetS;
                        LayoutS ubSLayout(rowNumRound, RoundUp(kvSTileSizeAct, 16));
                        LayoutP ubPLayout(rowNumRound, RoundUp(kvSTileSizeAct, 16));
                        GemmCoord actualBlockShapeQK{rowNum, kvSTileSizeAct, embed_};
                        // exactMask [kvHeads, G, U * blockShapeY]; offset by split start explicitBegin * blockShapeY_.
                        const uint64_t exactMaskTileOffset =
                            (static_cast<uint64_t>(kvHeadIdx) * qBlockNum_ + globalQBlock) *
                                (static_cast<uint64_t>(topK_) * blockShapeY_) +
                            static_cast<uint64_t>(explicitBegin) * blockShapeY_ +
                            static_cast<uint64_t>(kvBlockIdx) * kvBaseTile_;

                        NpuArch::Arch::CrossCoreWaitFlag(qkReady_);

                        epilogueOnlineSoftmax(gP[gmOffsetP], gS[gmOffsetS], ubPLayout, ubSLayout, actualBlockShapeQK,
                                              (kvBlockIdx == 0), 0, qSBlockSize, qNBlockSize, stageId, softmaxReady_,
                                              exactMaskTileOffset);
                        if (kvBlockIdx + 1U == kvSLoopNum) {
                            epilogueOnlineSoftmax.FixEmptyRows(static_cast<uint16_t>(rowNum));
                        }
#endif
                    }

                    if (kvBlockIdx >= preLaunch) {
                        const uint32_t kvBlockIdxDe = kvBlockIdx - preLaunch;
                        const uint32_t tileStart = kvBlockIdxDe * kvBaseTile_;
                        const uint32_t kvSTileSizeAct = min(kvBaseTile_, validKvTokens - tileStart);
                        const int64_t gmOffsetV = gmOffsetKvBase;

                        const uint32_t stageId = kvBlockIdxDe % MAX_CROSS_CORE_BUF_STAGES;
                        const uint64_t gmOffsetP =
                            static_cast<uint64_t>(coreIdx) * WORKSPACE_BLOCK_SIZE_DB * MAX_CROSS_CORE_BUF_STAGES +
                            static_cast<uint64_t>(stageId) * WORKSPACE_BLOCK_SIZE_DB;
                        const uint64_t gmOffsetOTmp =
                            static_cast<uint64_t>(coreIdx) * WORKSPACE_BLOCK_SIZE_DB * MAX_CROSS_CORE_BUF_STAGES +
                            static_cast<uint64_t>(stageId) * WORKSPACE_BLOCK_SIZE_DB;

#ifdef __DAV_C220_CUBE__
                        LayoutP ubPLayout(rowNumRound, RoundUp(kvSTileSizeAct, 16));
                        LayoutV gmVLayout(kvTileWidth, strideKVRow);
                        LayoutOTmp ubOTmpLayout(rowNumRound, embedRound);
                        GemmCoord actualBlockShapePV{rowNum, embed_, kvSTileSizeAct};

                        blockMmadPV(gP[gmOffsetP], gV[gmOffsetV], gOTmp[gmOffsetOTmp], gBatchBlockTable,
                                    gTaskSparseBlockIdx, ubPLayout, gmVLayout, ubOTmpLayout, actualBlockShapePV,
                                    kvBlockIdxDe, kvSLoopNum, kvBaseTile_, visibleKvEnd, strideKVRow, 1, softmaxReady_,
                                    blockShapeY_, selectNum, yBlockNum, blockSize_, vStride0_, localExplicitBlockCount,
                                    residualBlockId, kStride0_, saveKvCopyInfo ? kvCopyInfos[stageId] : nullptr);
                        NpuArch::Arch::CrossCoreSetFlag<0x2, PIPE_FIX>(pvReady_);
#endif

#ifdef __DAV_C220_VEC__
                        const uint64_t gmOffsetUpdate = static_cast<uint64_t>(coreIdx) * WORKSPACE_BLOCK_SIZE_DB;
                        LayoutOTmp ubOTmpLayout(rowNumRound, embedRound);
                        LayoutUpdate ubUpdateLayout(rowNumRound, embedRound);
                        GemmCoord actualBlockShapePV{rowNum, embed_, kvSTileSizeAct};

                        NpuArch::Arch::CrossCoreWaitFlag(pvReady_);

                        if (isFdPartial) {
                            epilogueRescaleO.ProcessPartial(
                                gO[gmOffsetO], gOTmp[gmOffsetOTmp], gOUpdate[gmOffsetUpdate], gLse[gmOffsetLse],
                                gmOLayout, ubOTmpLayout, ubUpdateLayout, gmLseLayout, actualBlockShapePV, qSBlockSize,
                                qNBlockSize, (kvBlockIdxDe == 0), (kvBlockIdxDe == kvSLoopNum - 1), stageId, gPartialO,
                                gPartialLse, fdPartialTaskId, tilingData->fdLseSubStride, partialRowStride);
                        } else {
                            epilogueRescaleO(gO[gmOffsetO], gOTmp[gmOffsetOTmp], gOUpdate[gmOffsetUpdate],
                                             gLse[gmOffsetLse], gmOLayout, ubOTmpLayout, ubUpdateLayout, gmLseLayout,
                                             actualBlockShapePV, qSBlockSize, qNBlockSize, (kvBlockIdxDe == 0),
                                             (kvBlockIdxDe == kvSLoopNum - 1), stageId);
                        }
#endif
                    }
                }
            }
        }

        ReleasePipeFlags();
    }

    __aicore__ inline void FetchTilingData(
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
        mm1OutSize_ = tilingData->mm1OutSize;
        smOnlineOutSize_ = tilingData->smOnlineOutSize;
        mm2OutSize_ = tilingData->mm2OutSize;
        updateSize_ = tilingData->updateSize;
        kStride0_ = tilingData->kStride0;
        vStride0_ = tilingData->vStride0;
        residualBlockMode_ = tilingData->residualBlockMode;
        isConsistentTopk_ = tilingData->isConsistentTopk;
    }

    Arch::Resource<ArchTag> resource;
    Arch::CrossCoreFlag qkReady_{QK_READY_ID};
    Arch::CrossCoreFlag softmaxReady_{SOFTMAX_READY_ID};
    Arch::CrossCoreFlag pvReady_{PV_READY_ID};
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
    uint32_t totalTaskNum_;
    float scaleValue_;
    uint32_t groupSize_;
    uint64_t kStride0_;
    uint64_t vStride0_;
    uint32_t residualBlockMode_;
    uint32_t isConsistentTopk_;
    uint32_t qBaseTile_;
    uint32_t kvBaseTile_;
    uint64_t mm1OutSize_;
    uint64_t smOnlineOutSize_;
    uint64_t mm2OutSize_;
    uint64_t updateSize_;
};

} // namespace GbsaKernelArch22

#endif // GENERIC_BLOCK_SPARSE_ATTENTION_KERNEL_ARCH22_UNION_H
