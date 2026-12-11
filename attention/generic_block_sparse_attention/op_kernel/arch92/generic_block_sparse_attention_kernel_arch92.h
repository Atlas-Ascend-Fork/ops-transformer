/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GENERIC_BLOCK_SPARSE_ATTENTION_KERNEL_ARCH92_H
#define GENERIC_BLOCK_SPARSE_ATTENTION_KERNEL_ARCH92_H

#include "kernel_tiling/kernel_tiling.h"
#include "../arch35/gbsa_layout_utils.hpp"
#include "gbsa_fd_combine_arch92.h"
#include "gbsa_layout_utils_arch92.hpp"
#include "../attn_infra/gemm/block/gbsa_block_mmad_pv_arch92.hpp"
#include "../attn_infra/gemm/block/gbsa_block_mmad_qk_arch92.hpp"
#include "../attn_infra/gemm/tile_common/gbsa_tile_copy_arch92.hpp"

namespace GbsaKernelArch92 {

using namespace NpuArch;
using GbsaKernelArch35::BatchSeqInfo;
using GbsaKernelArch35::AlignUp;
using GbsaKernelArch35::CalcKvOffsetGroupWords;
using GbsaKernelArch35::CalcSparseKvSize;
using GbsaKernelArch35::DecodeBatchedQToken;
using GbsaKernelArch35::Format;
using GbsaKernelArch35::GbsaLayoutHelper;
using GbsaKernelArch35::GetLseOffset;
using GbsaKernelArch35::GetTensorOffset;
using GbsaRegularA6::KV_DESCRIPTOR_SLOTS;
using GbsaRegularA6::KV_DESCRIPTOR_READY_FLAG_BASE;
using GbsaRegularA6::KV_DESCRIPTOR_FREE_FLAG_BASE;
using GbsaRegularA6::KV_DESCRIPTOR_FLAG_OFFSET;
using GbsaKernelArch35::ReadBatchSeqInfo;

__aicore__ inline uint32_t TileCount(uint32_t size, uint32_t tile)
{
    return size / tile + static_cast<uint32_t>(size % tile != 0U);
}

struct RegularKernelParams {
    GM_ADDR q;
    GM_ADDR k;
    GM_ADDR v;
    GM_ADDR sparseBlockIdx;
    GM_ADDR sparseBlockCount;
    GM_ADDR metaData;
    GM_ADDR cuSeqLengths;
    GM_ADDR cuSeqLengthsKv;
    GM_ADDR sequsedQ;
    GM_ADDR sequsedKv;
    GM_ADDR blockTable;
    GM_ADDR o;
    GM_ADDR softmaxLse;
    GM_ADDR workSpace;
    GM_ADDR tiling;
    GM_ADDR exactMask = nullptr;
};

template <class EpiloguePrepareKvOffsets, class BlockMmadQK, class EpilogueOnlineSoftmax, class BlockMmadPV,
          class EpilogueRescaleO, Format qFormat, Format kvFormat, bool isPaged, bool hasResidualBlock,
          bool isCausal = true, bool IsUnion = false>
class GbsaRegularKernelArch92 {
public:
    using ArchTag = Arch::Ascend960DT;

    using ElementQ = typename BlockMmadQK::ElementA;
    using ElementK = typename BlockMmadQK::ElementB;
    using ElementS = typename EpilogueOnlineSoftmax::ElementInput;
    using ElementP = typename BlockMmadPV::ElementA;
    using ElementV = typename BlockMmadPV::ElementB;
    using ElementOTmp = typename BlockMmadPV::ElementC;
    using ElementO = typename EpilogueRescaleO::ElementOutput;
    using ElementLse = float;

    using LayoutQ = layout::RowMajor;
    using LayoutK = layout::ColumnMajor;
    using LayoutS = layout::RowMajor;
    using LayoutP = std::conditional_t<IsUnion, layout::nZ, layout::zN>;
    using LayoutV = layout::RowMajor;
    using LayoutO = layout::RowMajor;
    using LayoutOTmp = layout::RowMajor;
    using LayoutLse = layout::RowMajor;

    static constexpr uint32_t PRE_LAUNCH = 2;
    static_assert(KV_DESCRIPTOR_SLOTS > PRE_LAUNCH && KV_DESCRIPTOR_SLOTS <= GbsaKernelArch35::KV_OFFSET_STAGES);
    static constexpr uint32_t MAX_CROSS_CORE_BUF_STAGES = PRE_LAUNCH + 1;
    static constexpr uint32_t UB_S_OTMP_BUF_STAGES = 2;

    __aicore__ inline GbsaRegularKernelArch92() {}

    __aicore__ inline void operator()(RegularKernelParams const& params)
    {
        GET_TILING_DATA_WITH_STRUCT(GenericBlockSparseAttn::GenericBlockSparseAttentionTilingData, tilingDataLocal,
                                    params.tiling);
        const GenericBlockSparseAttn::GenericBlockSparseAttentionTilingData* tilingData = &tilingDataLocal;
        const auto* meta = reinterpret_cast<__gm__ const GbsaMetadata::Metadata*>(params.metaData);
        const uint32_t coreIdx = AscendC::GetBlockIdx();
        const uint32_t coreNum = AscendC::GetBlockNum();
        uint32_t metaFlags = 0U;
        if (!GsaFd::ValidateMetadata<isCausal>(meta, tilingData, coreNum, &metaFlags)) {
            return;
        }
        if constexpr (IsUnion) {
            if ((metaFlags & GbsaMetadata::FD_SCHEDULE_ENABLED) != 0U || params.exactMask == nullptr) {
                return;
            }
        }
        const bool fdEnabled = !IsUnion && (metaFlags & GbsaMetadata::FD_SCHEDULE_ENABLED) != 0U;
        if (fdEnabled && tilingData->fdStaticEnabled == 0U) {
            return;
        }
        FetchBaseShapeInfo(tilingData);
        CalcOnChipBufTileInfo(tilingData);
        CalcUBufTileInfo();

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
        AscendC::GlobalTensor<ElementLse> gLse;
        gLse.SetGlobalBuffer((__gm__ ElementLse*)params.softmaxLse);
        AscendC::GlobalTensor<uint64_t> gKvOffsetInfo;
        const uint32_t kvOffsetTileWords = tilingData->kvOffsetTileWords;
        gKvOffsetInfo.SetGlobalBuffer(
            reinterpret_cast<__gm__ uint64_t*>(params.workSpace + tilingData->kvOffsetInfoOffset) +
            static_cast<uint64_t>(coreIdx) * GbsaKernelArch35::KV_OFFSET_STAGES * kvOffsetTileWords);

        AscendC::LocalTensor<ElementP> l1PTensor[MAX_CROSS_CORE_BUF_STAGES];
        AscendC::LocalTensor<ElementS> ubSTensor[UB_S_OTMP_BUF_STAGES];
        AscendC::LocalTensor<ElementOTmp> ubOTmpTensor[UB_S_OTMP_BUF_STAGES];
        InitCrossCoreDstBuf(l1PTensor, ubSTensor, ubOTmpTensor);

        const uint32_t kvOffsetGroupWords = CalcKvOffsetGroupWords<isPaged>(mm1L1TileN_, blockShapeY_);
        const uint64_t strideKVRow = GbsaLayoutHelper<kvFormat>::TokenStride(kvHeads_, embed_);

        // The core pair reuses its descriptor ring across query tasks and M tiles.
        uint32_t usedSlots = 0U;
        InitSyncFlags();
        AscendC::SyncAll<false>();
#ifdef __DAV_CUBE__
        BlockMmadQK blockMmadQK(resource, mm1L1TileHelper_);
        BlockMmadPV blockMmadPV(resource, mm2L1AddrStart_, mm2L1TileHelper_);
#endif
#ifdef __DAV_VEC__
        EpiloguePrepareKvOffsets epiloguePrepareKvOffsets(resource, ubLayout_, kvBaseTile_, mm1L1TileN_, blockShapeY_,
                                                          blockSize_, strideKVRow, kStride0_, vStride0_);
        EpilogueOnlineSoftmax epilogueOnlineSoftmax(resource, scaleValue_, ubLayout_);
        if constexpr (IsUnion) {
            AscendC::GlobalTensor<int32_t> exactMask;
            exactMask.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(params.exactMask));
            epilogueOnlineSoftmax.SetExactMask(exactMask);
        }
        EpilogueRescaleO epilogueRescaleO(resource, ubLayout_);
        FdWorkspace fdWorkspace;
        if (fdEnabled) {
            fdWorkspace.o.SetGlobalBuffer(
                reinterpret_cast<__gm__ float*>(params.workSpace + tilingData->fdPartialOOffset));
            fdWorkspace.lse.SetGlobalBuffer(
                reinterpret_cast<__gm__ float*>(params.workSpace + tilingData->fdPartialLseOffset));
            fdWorkspace.groupSize = groupSize_;
            fdWorkspace.oRowStride = AlignUp(embed_, 16U);
            fdWorkspace.lseTaskStride = tilingData->fdLseSubStride;
        }
#endif

        const uint64_t strideQHead = GbsaLayoutHelper<qFormat>::HeadStride(tilingData->qSeqCapacity, embed_);
        const uint32_t strideLseHead = qFormat == Format::TND ? 1U : tilingData->qSeqCapacity;
        const uint32_t embedRound = AlignUp(embed_, 16U);

#ifdef __DAV_VEC__
        if (hasSequsedQ) {
            uint32_t paddingTask = 0U;
            for (uint32_t batchIdx = 0U; batchIdx < batch_; ++batchIdx) {
                BatchSeqInfo qSeq;
                ReadBatchSeqInfo<qFormat>(gCuSeqLengths, gSequsedQ, hasSequsedQ, batchIdx, qSeq,
                                          tilingData->qSeqCapacity);
                const uint32_t storageLen = qSeq.storageLen;
                const uint32_t actualLen = qSeq.actualLen;
                for (uint32_t token = actualLen; token < storageLen; ++token) {
                    for (uint32_t kvHeadIdx = 0U; kvHeadIdx < kvHeads_; ++kvHeadIdx, ++paddingTask) {
                        if (paddingTask % coreNum != coreIdx) {
                            continue;
                        }
                        WriteEmptyHeadGroup(epilogueRescaleO, gO, gLse, qSeq, token, kvHeadIdx * groupSize_,
                                            strideQHead, strideLseHead);
                    }
                }
            }
        }
#endif

        const FdTaskRange taskRange = GetFdTaskRange(meta, coreIdx, coreNum, fdEnabled);
        for (uint32_t taskIdx = taskRange.begin; taskIdx < taskRange.end; taskIdx += taskRange.step) {
#ifdef __DAV_VEC__
            uint32_t partialId = 0U;
            uint32_t partialCount = 0U;
            const bool isFdPartial =
                fdEnabled && GsaFd::FindPartialTask(meta, taskIdx, coreIdx, partialId, partialCount);
#endif
            uint32_t qToken = taskIdx / kvHeads_;
            uint32_t kvHeadIdx = taskIdx % kvHeads_;
            const uint32_t groupHeadStart = kvHeadIdx * groupSize_;
            uint32_t batchIdx = 0;
            uint32_t qTokenInBatch = qToken;
            BatchSeqInfo qSeq{};
            uint32_t queryTokenCount = 1U;
            if constexpr (IsUnion) {
                // Metadata numbers Union groups by actual batch lengths.
                uint32_t qUnit = qToken;
                queryTokenCount = 0U;
                for (uint32_t batch = 0U; batch < batch_; ++batch) {
                    ReadBatchSeqInfo<qFormat>(gCuSeqLengths, gSequsedQ, hasSequsedQ, batch, qSeq,
                                              tilingData->qSeqCapacity);
                    const uint32_t units = TileCount(qSeq.actualLen, GbsaRegularA6::UNION_SIZE);
                    if (qUnit < units) {
                        batchIdx = batch;
                        qTokenInBatch = qUnit * GbsaRegularA6::UNION_SIZE;
                        queryTokenCount = min(GbsaRegularA6::UNION_SIZE, qSeq.actualLen - qTokenInBatch);
                        break;
                    }
                    qUnit -= units;
                }
                if (queryTokenCount == 0U) {
                    continue;
                }
            } else if constexpr (qFormat == Format::TND) {
                // Task space = packed actual Q tokens (seqused if present, else cu storage).
                // GM / sparse index use cu storage offsets (pad at end of each batch segment).
                uint32_t accum = 0;
                for (uint32_t b = 0; b < batch_; ++b) {
                    uint32_t storageLen = static_cast<uint32_t>(gCuSeqLengths.GetValue(static_cast<int64_t>(b + 1)) -
                                                                gCuSeqLengths.GetValue(static_cast<int64_t>(b)));
                    uint32_t batchLen =
                        hasSequsedQ ? static_cast<uint32_t>(gSequsedQ.GetValue(static_cast<int64_t>(b))) : storageLen;
                    if (qToken < accum + batchLen) {
                        batchIdx = b;
                        qTokenInBatch = qToken - accum;
                        break;
                    }
                    accum += batchLen;
                }

                uint32_t qStorageLen =
                    static_cast<uint32_t>(gCuSeqLengths.GetValue(static_cast<int64_t>(batchIdx + 1)) -
                                          gCuSeqLengths.GetValue(static_cast<int64_t>(batchIdx)));
                const uint32_t qSeqlen =
                    hasSequsedQ ? static_cast<uint32_t>(gSequsedQ.GetValue(batchIdx)) : qStorageLen;
                qSeq = {static_cast<uint64_t>(gCuSeqLengths.GetValue(batchIdx)), qStorageLen, qSeqlen};
            } else {
                DecodeBatchedQToken(qToken, batch_, tilingData->qSeqCapacity, gSequsedQ, batchIdx, qTokenInBatch, qSeq);
            }
            BatchSeqInfo kvSeq{};
            if constexpr (isPaged) {
                kvSeq.actualLen = static_cast<uint32_t>(gSequsedKv.GetValue(batchIdx));
            } else {
                // The caller supplies valid cu storage prefixes and optional seqused visibility lengths.
                ReadBatchSeqInfo<kvFormat>(gCuSeqLengthsKv, gSequsedKv, hasSequsedKv, batchIdx, kvSeq,
                                           tilingData->kvSeqCapacity);
            }
            const uint32_t kvSeqlen = kvSeq.actualLen;
            const uint32_t qSeqlen = qSeq.actualLen;
            if (qSeqlen == 0U || kvSeqlen == 0U || (isCausal && kvSeqlen < qSeqlen)) {
#ifdef __DAV_VEC__
                for (uint32_t token = 0U; token < queryTokenCount; ++token) {
                    WriteEmptyHeadGroup(epilogueRescaleO, gO, gLse, qSeq, qTokenInBatch + token, groupHeadStart,
                                        strideQHead, strideLseHead, isFdPartial ? &fdWorkspace : nullptr, partialId);
                }
#endif
                continue;
            }

            // Ordinary tasks index token storage; Union tasks index the packed actual Q groups.
            const uint64_t globalQBlock = IsUnion ? qToken : qSeq.storageStart + qTokenInBatch;
            int64_t sparseIdxBase =
                static_cast<int64_t>(kvHeadIdx) * qBlockNum_ * topK_ + static_cast<int64_t>(globalQBlock) * topK_;
            // sparseBlockCount 2D: [N_kv, totalQBlocks]
            const int64_t countOffset =
                static_cast<int64_t>(kvHeadIdx) * qBlockNum_ + static_cast<int64_t>(globalQBlock);
            // The caller supplies a valid count and sorted, valid sparse indices.
            const uint32_t explicitBlockCount = static_cast<uint32_t>(gSparseBlockCount.GetValue(countOffset));
            uint32_t visibleKvEnd = kvSeqlen;
            if constexpr (isCausal) {
                visibleKvEnd = kvSeqlen - qSeqlen + qTokenInBatch + 1;
            }
            uint32_t virtualBlockCount = explicitBlockCount;
            uint32_t residualBlockId = 0U;
            if constexpr (hasResidualBlock) {
                const uint32_t residualSize = visibleKvEnd % blockShapeY_;
                residualBlockId = visibleKvEnd / blockShapeY_;
                virtualBlockCount += static_cast<uint32_t>(residualSize != 0U);
            }
            uint32_t validKvTokens = 0;
            auto gSparseBlockIdxBase = gSparseBlockIdx[sparseIdxBase];
            AscendC::GlobalTensor<int32_t> gBatchBlockTable;
            if constexpr (isPaged) {
                gBatchBlockTable = gBlockTable[static_cast<uint64_t>(batchIdx) * maxBlocksPerBatch_];
            }

            // A decode schedule slices the compact sparse list, including an implicit residual block.
            const uint32_t sparseEnd = fdEnabled && taskIdx + 1U == taskRange.end ?
                                           min(virtualBlockCount, taskRange.lastBlock) :
                                           virtualBlockCount;
            const uint32_t sparseBegin =
                fdEnabled && taskIdx == taskRange.begin ? min(sparseEnd, taskRange.firstBlock) : 0U;
            CalcSparseKvSize<hasResidualBlock>(gSparseBlockIdxBase, explicitBlockCount, sparseBegin, sparseEnd,
                                               blockShapeY_, visibleKvEnd, validKvTokens);
#ifdef __DAV_VEC__
            const uint32_t explicitBegin = min(sparseBegin, explicitBlockCount);
            const uint32_t localExplicitCount = min(sparseEnd, explicitBlockCount) - explicitBegin;
            const auto gTaskSparseBlockIdx = gSparseBlockIdxBase[explicitBegin];
#endif
            const uint32_t kvSLoopNum = TileCount(validKvTokens, kvBaseTile_);
            if (kvSLoopNum == 0U) {
#ifdef __DAV_VEC__
                for (uint32_t token = 0U; token < queryTokenCount; ++token) {
                    WriteEmptyHeadGroup(epilogueRescaleO, gO, gLse, qSeq, qTokenInBatch + token, groupHeadStart,
                                        strideQHead, strideLseHead, isFdPartial ? &fdWorkspace : nullptr, partialId);
                }
#endif
                continue;
            }

            const uint32_t lastKvTileSize = validKvTokens - (kvSLoopNum - 1U) * kvBaseTile_;
            const uint32_t lastMm1KvStages =
                TileCount(lastKvTileSize, BlockMmadQK::L0_TILE_KV) * TileCount(embed_, BlockMmadQK::L0_TILE_K);
            const uint32_t lastMm1L0AStages = IsUnion ? lastMm1KvStages : mm1L0ATotalStages_;
            const uint32_t lastMm1L0BStages = IsUnion ? mm1L0BTotalStages_ : lastMm1KvStages;

#ifdef __DAV_CUBE__
            // GM stays at batch/head (Dense) or cache/head (PA); the common loader
            // resolves each local tile through the selected sparse list range.
            // Under PA the head stride is page-local: D for BBND, pageSize*D for BNBD.
            const uint64_t gmOffsetKv = isPaged ? static_cast<uint64_t>(kvHeadIdx) *
                                                      GbsaLayoutHelper<kvFormat>::HeadStride(blockSize_, embed_) :
                                                  GetTensorOffset<kvFormat>(kvSeq, 0, kvHeadIdx, kvHeads_, embed_);
#endif

            // Finish one Q M tile before reusing score, P and LO buffers.
            // Union rows are token-major, then head-major within this KV head.
            const uint32_t mTiles = IsUnion ? 1U : TileCount(groupSize_, qBaseTile_);
            for (uint32_t mTile = 0U; mTile < mTiles; ++mTile) {
                const uint32_t tokens = queryTokenCount;
                const uint32_t headOffset = IsUnion ? 0U : mTile * qBaseTile_;
                const uint32_t qHeadStart = groupHeadStart + headOffset;
                const uint32_t heads = min(qBaseTile_, groupSize_ - headOffset);
                const uint32_t rowNum = tokens * heads;
                const uint64_t tokenStride = GbsaLayoutHelper<qFormat>::TokenStride(qHeads_, embed_);
                const uint32_t rowNumRound = AlignUp(rowNum, 16U);
                const uint64_t gmOffsetQ = GetTensorOffset<qFormat>(qSeq, qTokenInBatch, qHeadStart, qHeads_, embed_);
#ifdef __DAV_VEC__
                const uint64_t gmOffsetLse = GetLseOffset<qFormat>(qSeq, qTokenInBatch, qHeadStart, qHeads_);
                auto gmOLayoutTla = tla::MakeLayout<ElementO, LayoutO>(qBaseTile_, strideQHead);
                auto gmOTensorTla = tla::MakeTensor(gO[gmOffsetQ], gmOLayoutTla, Arch::PositionGM{});
                auto gmLseLayoutTla = tla::MakeLayout<ElementLse, LayoutLse>(qBaseTile_, strideLseHead);
                auto gmLseTensorTla = tla::MakeTensor(gLse[gmOffsetLse], gmLseLayoutTla, Arch::PositionGM{});
#endif
#ifdef __DAV_CUBE__
                auto gmQLayoutTla = tla::MakeLayout<ElementQ, LayoutQ>(qBaseTile_, strideQHead);
                auto gmQTensorTla = tla::MakeTensor(gQ[gmOffsetQ], gmQLayoutTla, Arch::PositionGM{});
                GemmCoord actualBlockShapeQ{rowNum, embed_, 0};
                blockMmadQK.loadQGM(gmQTensorTla, actualBlockShapeQ, tokens, heads, tokenStride);
#endif
                for (uint32_t kvBlockIdx = 0; kvBlockIdx < kvSLoopNum + PRE_LAUNCH; ++kvBlockIdx) {
                    if (kvBlockIdx < kvSLoopNum) {
#ifdef __DAV_VEC__
                        const uint32_t descriptorSlot = kvBlockIdx % KV_DESCRIPTOR_SLOTS;
                        const uint32_t slotBit = 1U << descriptorSlot;
                        const uint32_t flagOffset = KV_DESCRIPTOR_FLAG_OFFSET[descriptorSlot];
                        if ((usedSlots & slotBit) != 0U) {
                            AscendC::CrossCoreWaitFlag<4, PIPE_S>(KV_DESCRIPTOR_FREE_FLAG_BASE + flagOffset);
                        }
                        epiloguePrepareKvOffsets(
                            gKvOffsetInfo[static_cast<uint64_t>(descriptorSlot) * kvOffsetTileWords],
                            gTaskSparseBlockIdx.GetPhyAddr(), isPaged ? gBatchBlockTable.GetPhyAddr() : nullptr,
                            kvBlockIdx, min(kvBaseTile_, validKvTokens - kvBlockIdx * kvBaseTile_), localExplicitCount,
                            residualBlockId);
                        // Publish one token for the complete tile after the last descriptor copy.
                        AscendC::CrossCoreSetFlag<4, PIPE_MTE3>(KV_DESCRIPTOR_READY_FLAG_BASE + flagOffset);
                        usedSlots |= slotBit;
#endif
                        uint32_t kvSTileSizeAct = min(kvBaseTile_, validKvTokens - kvBlockIdx * kvBaseTile_);

                        GemmCoord actualBlockShapeQK{rowNum, kvSTileSizeAct, embed_};
                        uint32_t ubSBufId = kvBlockIdx % UB_S_OTMP_BUF_STAGES;
                        // Union stores K * Q^T directly, with all Q columns in one AIV's UB.
                        const uint32_t paddedKv = AlignUp(kvSTileSizeAct, 16U);
                        auto ubSLayoutTla = tla::MakeLayout<ElementS, LayoutS>(IsUnion ? paddedKv : rowNumRound,
                                                                               IsUnion ? ubLayout_.qRows : paddedKv);
                        auto ubSTensorTla = tla::MakeTensor(ubSTensor[ubSBufId], ubSLayoutTla, Arch::PositionUB{});
                        uint32_t Mm1ToSmFlagId = ubSBufId;
                        Arch::CrossCoreFlag mm1ToSmFlag(Mm1ToSmFlagId);

#ifdef __DAV_CUBE__
                        const uint32_t sparseFlag =
                            KV_DESCRIPTOR_READY_FLAG_BASE + KV_DESCRIPTOR_FLAG_OFFSET[kvBlockIdx % KV_DESCRIPTOR_SLOTS];
                        auto gmKLayoutTla = tla::MakeLayout<ElementK, LayoutK>(strideKVRow, kvBaseTile_);
                        auto gmKTensorTla = tla::MakeTensor(gK[gmOffsetKv], gmKLayoutTla, Arch::PositionGM{});

                        uint64_t prefixSumL0AStages = CalcCrossMm1Mm2PrefixSumL0ABStages(
                            kvBlockIdx, mm1L0ATotalStages_, lastMm1L0AStages, mm2L0ATotalStages_, kvSLoopNum, true);
                        uint64_t prefixSumL0BStages = CalcCrossMm1Mm2PrefixSumL0ABStages(
                            kvBlockIdx, mm1L0BTotalStages_, lastMm1L0BStages, mm2L0BTotalStages_, kvSLoopNum, true);
                        blockMmadQK(
                            gmKTensorTla, ubSTensorTla, actualBlockShapeQK, kvBlockIdx, kvBaseTile_,
                            IsUnion ? prefixSumL0BStages : prefixSumL0AStages,
                            IsUnion ? prefixSumL0AStages : prefixSumL0BStages, mm1ToSmFlag,
                            gKvOffsetInfo[static_cast<uint64_t>(kvBlockIdx % KV_DESCRIPTOR_SLOTS) * kvOffsetTileWords],
                            kvOffsetGroupWords, sparseFlag);
                        if (kvBlockIdx == kvSLoopNum - 1)
                            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
#endif
                        uint32_t l1PBufId = kvBlockIdx % pL1BufNum_;
                        uint32_t smToMm2FlagId = l1PBufId + UB_S_OTMP_BUF_STAGES;
                        Arch::CrossCoreFlag smToMm2Flag(smToMm2FlagId);
                        auto l1PLayoutTla = tla::MakeLayout<ElementP, LayoutP>(rowNum, kvSTileSizeAct);
                        auto l1PTensorTla = tla::MakeTensor(l1PTensor[l1PBufId], l1PLayoutTla, Arch::PositionL1{});

#ifdef __DAV_VEC__
                        if constexpr (IsUnion) {
                            const uint64_t exactMaskOffset = static_cast<uint64_t>(countOffset) * topK_ * blockShapeY_ +
                                                             static_cast<uint64_t>(kvBlockIdx) * kvBaseTile_;
                            epilogueOnlineSoftmax(l1PTensorTla, actualBlockShapeQK, kvBlockIdx == 0U, ubSBufId,
                                                  l1PBufId, mm1ToSmFlag, smToMm2Flag, exactMaskOffset, heads,
                                                  kvBlockIdx + 1U == kvSLoopNum);
                        } else {
                            epilogueOnlineSoftmax(l1PTensorTla, actualBlockShapeQK, kvBlockIdx == 0U, ubSBufId,
                                                  l1PBufId, mm1ToSmFlag, smToMm2Flag);
                        }
#endif
                    }
                    if (kvBlockIdx >= PRE_LAUNCH) {
                        uint32_t kvBlockIdxDe = kvBlockIdx - PRE_LAUNCH;
                        uint32_t kvSTileSizeAct = min(kvBaseTile_, validKvTokens - kvBlockIdxDe * kvBaseTile_);

                        GemmCoord actualBlockShapePV{rowNum, embed_, kvSTileSizeAct};
                        uint32_t ubOTmpBufId = kvBlockIdxDe % ubLayout_.loBuffers;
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
                        blockMmadPV(gmVTensorTla, ubOTmpTensorTla, actualBlockShapePV, kvBlockIdxDe, prefixSumL0AStages,
                                    prefixSumL0BStages, smToMm2Flag, mm2ToReFlag,
                                    gKvOffsetInfo[static_cast<uint64_t>(kvBlockIdxDe % KV_DESCRIPTOR_SLOTS) *
                                                  kvOffsetTileWords],
                                    kvOffsetGroupWords, mm1L1TileN_);
#endif
#ifdef __DAV_VEC__
                        Arch::CrossCoreFlag mm2ToReFlag(Mm2ToReFlagId);
                        uint32_t curTileMod = kvBlockIdxDe % (PRE_LAUNCH + 1);
                        if (isFdPartial) {
                            const auto partial = fdWorkspace.GetPartial(partialId, headOffset);
                            epilogueRescaleO.ProcessPartial(partial.o, partial.lse, actualBlockShapePV, curTileMod,
                                                            kvBlockIdxDe, kvBlockIdxDe == 0U,
                                                            kvBlockIdxDe == kvSLoopNum - 1U, mm2ToReFlag);
                        } else {
                            epilogueRescaleO(gmOTensorTla, gmLseTensorTla, actualBlockShapePV, curTileMod, kvBlockIdxDe,
                                             kvBlockIdxDe == 0U, kvBlockIdxDe == kvSLoopNum - 1U, mm2ToReFlag, tokens,
                                             heads, tokenStride, qFormat == Format::TND ? qHeads_ : 1U);
                        }
#endif
                    }
                }
            }
        }
        ReleaseSyncFlags(usedSlots);
        if (fdEnabled && meta->combineTaskNum > 0) {
            AscendC::SyncAll<false>();
#ifdef __DAV_VEC__
            using DispatchPolicy = typename EpilogueRescaleO::DispatchPolicy;
            constexpr bool outputLse = DispatchPolicy::LSE_MODE == NpuArch::Epilogue::LseMode::OUT_ONLY;
            GbsaFdCombineArch92<ElementO, outputLse, qFormat> combine(resource);
            combine(meta, fdWorkspace, tilingData, gO, gLse, gCuSeqLengths, gSequsedQ, hasSequsedQ, coreIdx, coreNum);
#endif
        }
    }

private:
#ifdef __DAV_VEC__
    __aicore__ inline void WriteEmptyHeadGroup(EpilogueRescaleO& rescale, AscendC::GlobalTensor<ElementO>& output,
                                               AscendC::GlobalTensor<ElementLse>& lse, const BatchSeqInfo& seq,
                                               uint32_t token, uint32_t groupHeadStart, uint64_t strideQHead,
                                               uint32_t strideLseHead, const FdWorkspace* fdWorkspace = nullptr,
                                               uint32_t partialId = 0U)
    {
        auto outputLayout = tla::MakeLayout<ElementO, LayoutO>(qBaseTile_, strideQHead);
        auto lseLayout = tla::MakeLayout<ElementLse, LayoutLse>(qBaseTile_, strideLseHead);
        for (uint32_t headOffset = 0; headOffset < groupSize_; headOffset += qBaseTile_) {
            const uint32_t qHeadStart = groupHeadStart + headOffset;
            const uint32_t rows = min(qBaseTile_, groupSize_ - headOffset);
            if (fdWorkspace != nullptr) {
                const auto partial = fdWorkspace->GetPartial(partialId, headOffset);
                rescale.WriteNeutralPartial(partial.o, partial.lse, GemmCoord{rows, embed_, 0});
                continue;
            }
            const uint64_t outputOffset = GetTensorOffset<qFormat>(seq, token, qHeadStart, qHeads_, embed_);
            const uint64_t lseOffset = GetLseOffset<qFormat>(seq, token, qHeadStart, qHeads_);
            auto outputTile = tla::MakeTensor(output[outputOffset], outputLayout, Arch::PositionGM{});
            auto lseTile = tla::MakeTensor(lse[lseOffset], lseLayout, Arch::PositionGM{});
            rescale.WriteEmptyOutput(outputTile, lseTile, GemmCoord{rows, embed_, 0});
        }
    }
#endif

    __aicore__ inline void FetchBaseShapeInfo(
        const GenericBlockSparseAttn::GenericBlockSparseAttentionTilingData* tilingData)
    {
        batch_ = tilingData->batch;
        qHeads_ = tilingData->numHeads;
        kvHeads_ = tilingData->kvHeads;
        embed_ = tilingData->embeddingSize;
        blockShapeY_ = tilingData->blockShapeY;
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
        Mm1L1TileHelper mm1L1TileHelper(mm1L1TileM_, mm1L1TileN_, mm1L1TileKLeft_, mm1L1TileKRight_, qL1BufNum_,
                                        kL1BufNum_);
        mm1L1TileHelper_ = mm1L1TileHelper;
        Mm2L1TileHelper mm2L1TileHelper(mm2L1TileM_, mm2L1TileN_, mm2L1TileKLeft_, mm2L1TileKRight_, pL1BufNum_,
                                        vL1BufNum_);
        mm2L1TileHelper_ = mm2L1TileHelper;
        mm2L1AddrStart_ = mm1L1TileM_ * mm1L1TileKLeft_ * qL1BufNum_ * sizeof(ElementQ) +
                          mm1L1TileKRight_ * mm1L1TileN_ * kL1BufNum_ * sizeof(ElementK);
        const uint32_t headTileRows = IsUnion ? qBaseTile_ : min(groupSize_, qBaseTile_);
        const uint32_t qL0LoopQK = TileCount(headTileRows, BlockMmadQK::L0_TILE_Q);
        const uint32_t kvL0LoopQK = TileCount(kvBaseTile_, BlockMmadQK::L0_TILE_KV);
        const uint32_t mL0LoopPV = TileCount(headTileRows, BlockMmadPV::L0_TILE_M);
        const uint32_t qkKLoop = TileCount(embed_, BlockMmadQK::L0_TILE_K);
        const uint32_t pvKLoop = TileCount(kvBaseTile_, BlockMmadPV::L0_TILE_K);
        mm1L0ATotalStages_ = (IsUnion ? kvL0LoopQK : qL0LoopQK) * qkKLoop;
        mm1L0BTotalStages_ = (IsUnion ? qL0LoopQK : kvL0LoopQK) * qkKLoop;
        mm2L0ATotalStages_ = mL0LoopPV * pvKLoop;
        mm2L0BTotalStages_ = pvKLoop * TileCount(embed_, BlockMmadPV::L0_TILE_N);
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
        static_assert(sizeof(ElementS) == sizeof(float) &&
                      (sizeof(ElementP) == sizeof(uint16_t) || AscendC::IsSameType<ElementP, fp8_e4m3fn_t>::value) &&
                      sizeof(ElementOTmp) == sizeof(float));
        static_assert(MAX_CROSS_CORE_BUF_STAGES == GbsaRegularA6::P_L1_STAGES);
        ubLayout_ = GbsaRegularA6::MakeUbLayout(qBaseTile_, kvBaseTile_, embed_, mm1L1TileN_, blockShapeY_, isPaged);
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
            ubSTensor[i] = resource.ubBuf.template GetBufferByByte<ElementS>(ubLayout_.qRows * ubLayout_.kvRows *
                                                                             sizeof(ElementS) * i);
            ubOTmpTensor[i] = resource.ubBuf.template GetBufferByByte<ElementOTmp>(
                ubLayout_.lo + ubLayout_.qRows * ubLayout_.dim * sizeof(ElementOTmp) * (i % ubLayout_.loBuffers));
        }
    }

    __aicore__ inline void InitSyncFlags()
    {
#ifdef __DAV_CUBE__
        for (uint32_t i = 0; i < 5U; ++i) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(static_cast<event_t>(i));
        }
        for (uint32_t i = 0; i < 4U; ++i) {
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(static_cast<event_t>(i));
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(static_cast<event_t>(i));
        }
        for (uint32_t i = 0; i < pL1BufNum_; ++i) {
            AscendC::CrossCoreSetFlag<4, PIPE_MTE1>(UB_S_OTMP_BUF_STAGES + i);
        }
#endif
#ifdef __DAV_VEC__
        for (uint32_t i = 0; i < ubLayout_.descriptorBuffers; ++i) {
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(static_cast<event_t>(EVENT_ID5 + i));
        }
        for (uint32_t i = 0; i < UB_S_OTMP_BUF_STAGES; ++i) {
            AscendC::CrossCoreSetFlag<4, PIPE_V>(i);
        }
        for (uint32_t i = 0; i < ubLayout_.loBuffers; ++i) {
            AscendC::CrossCoreSetFlag<4, PIPE_V>(UB_S_OTMP_BUF_STAGES + pL1BufNum_ + i);
        }
        for (uint32_t i = 2U; i < 5U; ++i) {
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(static_cast<event_t>(i));
        }
#endif
    }

    __aicore__ inline void ReleaseSyncFlags([[maybe_unused]] uint32_t usedSlots)
    {
#ifdef __DAV_CUBE__
        for (uint32_t i = 0; i < 5U; ++i) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(static_cast<event_t>(i));
        }
        for (uint32_t i = 0; i < 4U; ++i) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(static_cast<event_t>(i));
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(static_cast<event_t>(i));
        }
        for (uint32_t i = 0; i < UB_S_OTMP_BUF_STAGES; ++i) {
            AscendC::CrossCoreWaitFlag<4, PIPE_FIX>(i);
        }
        for (uint32_t i = 0; i < ubLayout_.loBuffers; ++i) {
            AscendC::CrossCoreWaitFlag<4, PIPE_FIX>(UB_S_OTMP_BUF_STAGES + pL1BufNum_ + i);
        }
#endif
#ifdef __DAV_VEC__
        for (uint32_t i = 0; i < ubLayout_.descriptorBuffers; ++i) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(static_cast<event_t>(EVENT_ID5 + i));
        }
        // Each used slot has one final PV return after its last publication.
        for (uint32_t i = 0; i < KV_DESCRIPTOR_SLOTS; ++i) {
            if ((usedSlots & (1U << i)) != 0U) {
                AscendC::CrossCoreWaitFlag<4, PIPE_S>(KV_DESCRIPTOR_FREE_FLAG_BASE + KV_DESCRIPTOR_FLAG_OFFSET[i]);
            }
        }
        for (uint32_t i = 2U; i < 5U; ++i) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(static_cast<event_t>(i));
        }
        for (uint32_t i = 0; i < pL1BufNum_; ++i) {
            AscendC::CrossCoreWaitFlag<4, PIPE_MTE3>(UB_S_OTMP_BUF_STAGES + i);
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
    uint32_t blockSize_;
    uint32_t qBlockNum_;
    uint32_t topK_;
    uint32_t maxBlocksPerBatch_;
    float scaleValue_;
    uint32_t groupSize_;
    // PA_BBND page base strides (elements); may exceed blockSize*Nkv*D when dim0 is strided.
    uint64_t kStride0_;
    uint64_t vStride0_;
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
    Mm1L1TileHelper mm1L1TileHelper_;
    Mm2L1TileHelper mm2L1TileHelper_;
    GbsaRegularA6::UbLayout ubLayout_;
};

} // namespace GbsaKernelArch92

#endif // GENERIC_BLOCK_SPARSE_ATTENTION_KERNEL_ARCH92_H
