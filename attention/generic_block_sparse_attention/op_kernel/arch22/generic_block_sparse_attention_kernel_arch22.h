/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GENERIC_BLOCK_SPARSE_ATTENTION_KERNEL_ARCH22_H
#define GENERIC_BLOCK_SPARSE_ATTENTION_KERNEL_ARCH22_H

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

template <class BlockMmadQK, class EpilogueOnlineSoftmax, class BlockMmadPV, class EpilogueRescaleO,
          bool isPaged = true, bool hasResidualBlock = false>
class GbsaRegularKernelArch22 {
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

    __aicore__ inline GbsaRegularKernelArch22() {}

    __aicore__ inline void operator()(GbsaKernelParamsArch22 const& params)
    {
        GET_TILING_DATA_WITH_STRUCT(GenericBlockSparseAttn::GenericBlockSparseAttentionTilingData, tilingDataLocal,
                                    params.tiling);
        const GenericBlockSparseAttn::GenericBlockSparseAttentionTilingData* tilingData = &tilingDataLocal;
        FetchTilingData(tilingData, params.metaData);
        __gm__ const GbsaMetadata::Metadata* meta =
            reinterpret_cast<__gm__ const GbsaMetadata::Metadata*>(params.metaData);
        const uint32_t physicalAicNum = AscendC::GetBlockNum();
        if (!GbsaFd::ValidateMetadata<true, GbsaSchedule::QUANT_NONE, 0U>(meta, tilingData, physicalAicNum)) {
            return;
        }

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
        const uint32_t qLayout = tilingData->qLayout;
        const uint32_t qCapacity = tilingData->qSeqCapacity;
        StoragePrefix gCuSeqLengths;
        gCuSeqLengths.Init(params.cuSeqLengths, qCapacity);
        AscendC::GlobalTensor<int32_t> gSequsedQ;
        gSequsedQ.SetGlobalBuffer((__gm__ int32_t*)params.sequsedQ);
        AscendC::GlobalTensor<ElementO> gO;
        gO.SetGlobalBuffer((__gm__ ElementO*)params.o);
        AscendC::GlobalTensor<float> gLse;
        gLse.SetGlobalBuffer((__gm__ float*)params.softmaxLse);

        EpilogueRescaleO epilogueRescaleO(resource);
        epilogueRescaleO.SetHeadStrides(qLayout == 2U ? static_cast<uint64_t>(qCapacity) * embed_ : embed_,
                                        qLayout == 0U ? 1U : qCapacity);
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
        GenericBlockSparseAttentionFdCombineArch22<ElementO, Arch::Resource<ArchTag>, OUTPUT_LSE> combine(resource);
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
        constexpr uint32_t syncMinRows =
            GbsaSchedule::GetScheduleProfile(GbsaSchedule::QUANT_NONE, 1U, 128U, 0, GbsaFd::CURRENT_ARCH).l2SyncMinRows;
        const auto* raw = reinterpret_cast<__gm__ const int32_t*>(meta);
        const auto* cursor = raw + GbsaMetadata::METADATA_USED_SIZE;
        const auto* end = raw + meta->metadataUsedSize;
        while (cursor < end) {
            GbsaUnified::UnifiedSpan span{};
            span.data = cursor;
            if (*cursor == GbsaMetadata::LEVEL_L1) {
                const GbsaUnified::L1Section sec{cursor};
                cursor = sec.Next();
                span.end = cursor;
                span.l1RowStart = sec.RowStart();
                span.l1GBegin = sec.GBegin();
                span.l1GEnd = sec.GEnd();
                span.l1SplitIdx = sec.SplitIdx();
                span.l1SplitNum = sec.SplitNum();
                RunSpan(params, tilingData, span, coreIdx, true);
            } else {
                GbsaUnified::L2Section last{cursor};
                do {
                    last.data = cursor;
                    cursor = last.Next();
                } while (last.Combines() == 0U && (last.RowEnd() - last.RowStart()) < syncMinRows && cursor < end &&
                         *cursor == GbsaMetadata::LEVEL_L2);
                span.end = cursor;
                const uint32_t combines = last.Combines();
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

    __aicore__ inline void RunSpan(GbsaKernelParamsArch22 const& params,
                                   const GenericBlockSparseAttn::GenericBlockSparseAttentionTilingData* tilingData,
                                   const GbsaUnified::UnifiedSpan& span, uint32_t coreIdx, bool isL1)
    {
        const uint32_t qLayout = tilingData->qLayout;
        const uint32_t kvLayout = tilingData->kvLayout;
        const uint32_t qCapacity = tilingData->qSeqCapacity;
        const uint32_t kvCapacity = tilingData->kvSeqCapacity;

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
        uint32_t l1QkSize = BlockMmadQK::L1TileShape::M * embedRoundQk * sizeof(ElementQ) +
                            BlockMmadQK::L1TileShape::N * embedRoundQk * sizeof(ElementK) * 2;
        BlockMmadQK blockMmadQK(resource, 0, embedRoundQk);
        BlockMmadPV blockMmadPV(resource, l1QkSize);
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
        epilogueRescaleO.SetHeadStrides(qLayout == 2U ? static_cast<uint64_t>(qCapacity) * embed_ : embed_,
                                        qLayout == 0U ? 1U : qCapacity);
#endif

        uint32_t groupSize = groupSize_;
        int64_t strideQO = static_cast<int64_t>(qHeads_) * embed_;
        int64_t strideKVRow = (kvLayout == 2U || kvLayout == 3U) ? embed_ : static_cast<int64_t>(kvHeads_) * embed_;
        uint32_t embedRound = RoundUp(embed_, 16);
        uint32_t rowNumRound = RoundUp(groupSize, 16);
        const bool isCausalMask = (tilingData->maskType == 1U);
        const uint32_t qStorageOrigin = static_cast<uint32_t>(gCuSeqLengths.GetValue(0U));

        const uint32_t l1Phase =
            !isL1 ? 0U : (span.l1SplitIdx == 0U ? 1U : (span.l1SplitIdx + 1U == span.l1SplitNum ? 3U : 2U));

        HeadCursorArch22 cursor{};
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
                AdvanceHeadCursorArch22<isPaged>(row, kvHeads_, hasSequsedQ, hasSequsedKv, gCuSeqLengths,
                                                 gCuSeqLengthsKv, gSequsedQ, gSequsedKv, cursor);
                const uint32_t batchIdx = cursor.nextBatch - 1U;
                const uint32_t kvHeadIdx = cursor.head;
                const uint32_t qTokenInBatch = row - cursor.headStart;
                const uint32_t qStorageToken = static_cast<uint32_t>(cursor.qStorageStart) + qTokenInBatch;
                const uint32_t qSeqlen = cursor.qActualLen;
                const uint32_t kvSeqlen = cursor.kvActualLen;
                const int64_t kvStorageStart = cursor.kvStorageStart;
                const uint32_t qHeadStart = kvHeadIdx * groupSize;
                const uint32_t baseTask = cursor.rowStart + qTokenInBatch * kvHeads_ + kvHeadIdx;

                const bool hasBlockStart = range.HasBlockStart(row);
                const bool hasBlockEnd = range.HasBlockEnd(row);
                uint32_t fdPartialTaskId = 0U;
                uint32_t fdPartialCount = 0U;
                bool isFdPartial = false;
                if (isL1) {
                    fdPartialTaskId = row - span.l1RowStart;
                    isFdPartial = (l1Phase == 1U);
                } else if (combines != 0U && (hasBlockStart || hasBlockEnd)) {
                    isFdPartial = GbsaFd::FindPartialTask(records, static_cast<int32_t>(combines), baseTask, coreIdx,
                                                          fdPartialTaskId, fdPartialCount);
                }

                const int64_t gmOffsetQ = TensorOffset(qLayout, batchIdx, qTokenInBatch, qStorageToken, qHeadStart,
                                                       qHeads_, embed_, qCapacity);
                const int64_t gmOffsetO = gmOffsetQ;
                const int64_t gmOffsetLse =
                    LseOffset(qLayout, batchIdx, qTokenInBatch, qStorageToken, qHeadStart, qHeads_, qCapacity);

#ifdef __DAV_C220_VEC__
                auto handleEmptyTask = [&]() __aicore__ {
                    if (l1Phase == 1U) {
                        epilogueRescaleO.WriteNeutralL1Stats(gPartialLse, fdPartialTaskId, groupSize,
                                                             tilingData->fdLseSubStride);
                    } else if (l1Phase == 2U) {
                        // Keep the partial accumulator from preceding L1 chunks untouched.
                    } else if (l1Phase == 3U) {
                        epilogueRescaleO.StoreFromL1Partial(gO[gmOffsetO], gLse[gmOffsetLse], groupSize, embed_,
                                                            gPartialO, gPartialLse, fdPartialTaskId,
                                                            tilingData->fdLseSubStride);
                    } else if (isFdPartial) {
                        epilogueRescaleO.WriteNeutralPartial(gPartialO, gPartialLse, fdPartialTaskId, groupSize, embed_,
                                                             tilingData->fdLseSubStride);
                    } else {
                        epilogueRescaleO.WriteEmptyOutput(gO[gmOffsetO], gLse[gmOffsetLse], groupSize, embed_);
                    }
                };
#endif

                if (kvSeqlen == 0U || (isCausalMask && kvSeqlen < qSeqlen)) {
#ifdef __DAV_C220_VEC__
                    handleEmptyTask();
#endif
                    continue;
                }

                // layout_sparse_pattern=KVN_TotalQB_KB: sparseBlockIdx 3D [N_kv, totalQBlocks, topK]
                const uint32_t globalQBlock = qStorageToken - qStorageOrigin;
                const int64_t sparseIdxBase =
                    static_cast<int64_t>(kvHeadIdx) * qBlockNum_ * topK_ + static_cast<int64_t>(globalQBlock) * topK_;
                uint32_t explicitBlockCount = topK_;
                if (params.sparseBlockCount != nullptr) {
                    const int64_t countOffset =
                        static_cast<int64_t>(kvHeadIdx) * qBlockNum_ + static_cast<int64_t>(globalQBlock);
                    const int32_t count = gSparseBlockCount.GetValue(countOffset);
                    explicitBlockCount = count > 0 ? static_cast<uint32_t>(count) : 0U;
                    explicitBlockCount = explicitBlockCount < topK_ ? explicitBlockCount : topK_;
                }
                uint32_t visibleKvEnd = isCausalMask ? (kvSeqlen - qSeqlen + qTokenInBatch + 1U) : kvSeqlen;
                uint32_t residualBlockId = 0U;
                if constexpr (hasResidualBlock) {
                    residualBlockId = visibleKvEnd / blockShapeY_;
                }

                auto gSparseBlockIdxBase = gSparseBlockIdx[sparseIdxBase];
                uint32_t validKvTokens = 0U;
                uint32_t selectNum = 0U;
                uint32_t localExplicitBlockCount = 0U;
                uint32_t explicitBegin = 0U;
                if (isL1) {
                    const __gm__ int32_t* ids = gSparseBlockIdxBase.GetPhyAddr();
                    if constexpr (!hasResidualBlock) {
                        explicitBlockCount =
                            GbsaSparseGeometry::VisibleBlockCount(ids, explicitBlockCount, blockShapeY_, visibleKvEnd);
                    }
                    const uint64_t chunkStartToken = static_cast<uint64_t>(span.l1GBegin) * blockShapeY_;
                    if (visibleKvEnd > chunkStartToken) {
                        const uint32_t rawBegin =
                            span.l1GBegin == 0U ? 0U :
                                                  GbsaUnified::LowerBoundU32(ids, explicitBlockCount, span.l1GBegin);
                        const uint32_t rawEnd =
                            (span.l1SplitIdx + 1U == span.l1SplitNum) ?
                                explicitBlockCount :
                                GbsaUnified::LowerBoundU32(ids + rawBegin, explicitBlockCount - rawBegin, span.l1GEnd) +
                                    rawBegin;
                        explicitBegin = rawBegin;
                        localExplicitBlockCount = rawEnd - rawBegin;
                        if constexpr (hasResidualBlock) {
                            const uint32_t residualSize = visibleKvEnd % blockShapeY_;
                            const bool residualInChunk =
                                residualSize != 0U && residualBlockId >= span.l1GBegin && residualBlockId < span.l1GEnd;
                            selectNum = localExplicitBlockCount + static_cast<uint32_t>(residualInChunk);
                            validKvTokens =
                                localExplicitBlockCount * blockShapeY_ + (residualInChunk ? residualSize : 0U);
                        } else {
                            selectNum = localExplicitBlockCount;
                            if (selectNum > 0U) {
                                if ((visibleKvEnd % blockShapeY_) == 0U) {
                                    validKvTokens = selectNum * blockShapeY_;
                                } else {
                                    GbsaSparseGeometry::CalcSparseKvSize<false>(gSparseBlockIdxBase, explicitBlockCount,
                                                                                rawBegin, rawEnd, blockShapeY_,
                                                                                visibleKvEnd, validKvTokens);
                                }
                            }
                        }
                    }
                } else {
                    uint32_t virtualBlockCount = explicitBlockCount;
                    if constexpr (hasResidualBlock) {
                        virtualBlockCount += static_cast<uint32_t>((visibleKvEnd % blockShapeY_) != 0U);
                    }
                    const uint32_t rawBegin =
                        hasBlockStart ? (range.firstBlock < virtualBlockCount ? range.firstBlock : virtualBlockCount) :
                                        0U;
                    const uint32_t rawEnd =
                        hasBlockEnd ? (range.lastBlock < virtualBlockCount ? range.lastBlock : virtualBlockCount) :
                                      virtualBlockCount;
                    selectNum = rawEnd > rawBegin ? rawEnd - rawBegin : 0U;
                    if (selectNum > 0U) {
                        GbsaSparseGeometry::CalcSparseKvSize<hasResidualBlock>(gSparseBlockIdxBase, explicitBlockCount,
                                                                               rawBegin, rawEnd, blockShapeY_,
                                                                               visibleKvEnd, validKvTokens);
                    }
                    explicitBegin = rawBegin < explicitBlockCount ? rawBegin : explicitBlockCount;
                    const uint32_t explicitEnd = rawEnd < explicitBlockCount ? rawEnd : explicitBlockCount;
                    localExplicitBlockCount = explicitEnd > explicitBegin ? explicitEnd - explicitBegin : 0U;
                }
                auto gTaskSparseBlockIdx = gSparseBlockIdxBase[explicitBegin];
                uint32_t kvSLoopNum = (validKvTokens + kvBaseTile_ - 1U) / kvBaseTile_;
                uint32_t yBlockNum = (visibleKvEnd + blockShapeY_ - 1U) / blockShapeY_;
                int64_t gmOffsetKvBase = kvLayout == 3U ? static_cast<int64_t>(kvHeadIdx) * blockSize_ * embed_ :
                                                          TensorOffset(kvLayout, batchIdx, 0U, kvStorageStart,
                                                                       kvHeadIdx, kvHeads_, embed_, kvCapacity);
                if (kvSLoopNum == 0U) {
#ifdef __DAV_C220_VEC__
                    handleEmptyTask();
#endif
                    continue;
                }

                // One 512-token tile has the same lookahead depth as two 256-token tiles.
                const uint32_t preLaunchLimit =
                    kvBaseTile_ == GbsaSparsePairCopy::KV_COPY_MAX_TILE_TOKENS ? 1U : PRE_LAUNCH;
                const uint32_t preLaunch = kvSLoopNum > preLaunchLimit ? preLaunchLimit : 0U;

                uint32_t rowNum = groupSize;
                int64_t blockTOffset = static_cast<int64_t>(batchIdx) * maxBlocksPerBatch_;
                uint32_t qSBlockSize = blockShapeX_;
                const uint32_t kvTileWidth = kvBaseTile_;
                AscendC::GlobalTensor<int32_t> gBatchBlockTable;
                if constexpr (isPaged) {
                    gBatchBlockTable = gBlockTable[blockTOffset];
                }

#ifdef __DAV_C220_CUBE__
                LayoutQ gmQLayout(rowNum, embed_, qLayout == 2U ? static_cast<uint64_t>(qCapacity) * embed_ : embed_);
                blockMmadQK.loadQGM(gQ[gmOffsetQ], gmQLayout, rowNum, groupSize, embed_);
#endif

#ifdef __DAV_C220_VEC__
                LayoutO gmOLayout(qSBlockSize, strideQO);
                LayoutLse gmLseLayout(qSBlockSize, qHeads_);
#endif
                for (uint32_t kvBlockIdx = 0; kvBlockIdx < kvSLoopNum + preLaunch; kvBlockIdx++) {
                    // === Stage 1+2: QK Matmul & Online Softmax ===
                    if (kvBlockIdx < kvSLoopNum) {
                        const uint32_t tileStart = kvBlockIdx * kvBaseTile_;
                        uint32_t kvSTileSizeAct = min(kvBaseTile_, validKvTokens - tileStart);
                        int64_t gmOffsetK = gmOffsetKvBase;

                        uint32_t stageId = kvBlockIdx % MAX_CROSS_CORE_BUF_STAGES;
                        const uint64_t gmOffsetS =
                            static_cast<uint64_t>(coreIdx) * WORKSPACE_BLOCK_SIZE_DB * MAX_CROSS_CORE_BUF_STAGES +
                            static_cast<uint64_t>(stageId) * WORKSPACE_BLOCK_SIZE_DB;

#ifdef __DAV_C220_CUBE__
                        auto* kvCopyInfo = saveKvCopyInfo ? kvCopyInfos[stageId] : nullptr;
                        if (kvCopyInfo != nullptr) {
                            const uint32_t activeCopyGroups =
                                CeilDiv<GbsaSparsePairCopy::KV_COPY_SUB_TILE_TOKENS>(kvSTileSizeAct);
                            for (uint32_t pi = 0; pi < activeCopyGroups; ++pi) {
                                kvCopyInfo[pi].count = GbsaSparsePairCopy::KV_COPY_INVALID_COUNT;
                            }
                        }
                        LayoutK gmKLayout(strideKVRow, kvTileWidth);
                        LayoutS ubSLayout(rowNumRound, RoundUp(kvSTileSizeAct, 16));
                        GemmCoord actualBlockShapeQK{rowNum, kvSTileSizeAct, embed_};

                        blockMmadQK(gQ[gmOffsetQ], gK[gmOffsetK], gS[gmOffsetS], gBatchBlockTable, gTaskSparseBlockIdx,
                                    gmQLayout, gmKLayout, ubSLayout, actualBlockShapeQK, kvBlockIdx, kvSLoopNum,
                                    kvBaseTile_, strideKVRow, blockShapeY_, selectNum, yBlockNum, visibleKvEnd,
                                    blockSize_, kStride0_, localExplicitBlockCount, residualBlockId, vStride0_,
                                    kvCopyInfo);

                        NpuArch::Arch::CrossCoreSetFlag<0x2, PIPE_FIX>(qkReady_);
#endif

#ifdef __DAV_C220_VEC__
                        const uint64_t gmOffsetP = gmOffsetS;
                        LayoutS ubSLayout(rowNumRound, RoundUp(kvSTileSizeAct, 16));
                        LayoutP ubPLayout(rowNumRound, RoundUp(kvSTileSizeAct, 16));
                        GemmCoord actualBlockShapeQK{rowNum, kvSTileSizeAct, embed_};

                        NpuArch::Arch::CrossCoreWaitFlag(qkReady_);

                        epilogueOnlineSoftmax(gP[gmOffsetP], gS[gmOffsetS], ubPLayout, ubSLayout, actualBlockShapeQK,
                                              (kvBlockIdx == 0), 0, qSBlockSize, groupSize, stageId, softmaxReady_);
#endif
                    }

                    // === Stage 3+4: PV Matmul & RescaleO ===
                    if (kvBlockIdx >= preLaunch) {
                        uint32_t kvBlockIdxDe = kvBlockIdx - preLaunch;
                        const uint32_t tileStart = kvBlockIdxDe * kvBaseTile_;
                        uint32_t kvSTileSizeAct = min(kvBaseTile_, validKvTokens - tileStart);
                        int64_t gmOffsetV = gmOffsetKvBase;

                        uint32_t stageId = kvBlockIdxDe % MAX_CROSS_CORE_BUF_STAGES;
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

                        if (l1Phase >= 2U) {
                            epilogueRescaleO.ProcessL1(
                                gO[gmOffsetO], gOTmp[gmOffsetOTmp], gOUpdate[gmOffsetUpdate], gLse[gmOffsetLse],
                                gmOLayout, ubOTmpLayout, ubUpdateLayout, gmLseLayout, actualBlockShapePV, qSBlockSize,
                                groupSize, (kvBlockIdxDe == 0), (kvBlockIdxDe == kvSLoopNum - 1), stageId, gPartialO,
                                gPartialLse, fdPartialTaskId, tilingData->fdLseSubStride, (l1Phase == 3U));
                        } else if (isFdPartial) {
                            epilogueRescaleO.ProcessPartial(
                                gO[gmOffsetO], gOTmp[gmOffsetOTmp], gOUpdate[gmOffsetUpdate], gLse[gmOffsetLse],
                                gmOLayout, ubOTmpLayout, ubUpdateLayout, gmLseLayout, actualBlockShapePV, qSBlockSize,
                                groupSize, (kvBlockIdxDe == 0), (kvBlockIdxDe == kvSLoopNum - 1), stageId, gPartialO,
                                gPartialLse, fdPartialTaskId, tilingData->fdLseSubStride);
                        } else {
                            epilogueRescaleO(gO[gmOffsetO], gOTmp[gmOffsetOTmp], gOUpdate[gmOffsetUpdate],
                                             gLse[gmOffsetLse], gmOLayout, ubOTmpLayout, ubUpdateLayout, gmLseLayout,
                                             actualBlockShapePV, qSBlockSize, groupSize, (kvBlockIdxDe == 0),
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
        const GenericBlockSparseAttn::GenericBlockSparseAttentionTilingData* tilingData, GM_ADDR metaData)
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
        // Full AICPU metadata protocol overlay (no tiling fallback for task schedule).
        __gm__ GbsaMetadata::Metadata* meta = reinterpret_cast<__gm__ GbsaMetadata::Metadata*>(metaData);
        totalTaskNum_ = static_cast<uint32_t>(meta->saTotalTaskNum);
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
    uint32_t totalTaskNum_;
    float scaleValue_;
    uint32_t groupSize_;
    // Paged KV base strides (elements); may exceed blockSize*Nkv*D when dim0 is strided.
    uint64_t kStride0_;
    uint64_t vStride0_;
    uint32_t residualBlockMode_;
    uint32_t isConsistentTopk_;
    // base tile info
    uint32_t qBaseTile_;
    uint32_t kvBaseTile_;
    // workspace partition sizes
    uint64_t mm1OutSize_;
    uint64_t smOnlineOutSize_;
    uint64_t mm2OutSize_;
    uint64_t updateSize_;
};

} // namespace GbsaKernelArch22

#endif // GENERIC_BLOCK_SPARSE_ATTENTION_KERNEL_ARCH22_H
