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

using namespace NpuArch;
using namespace tla;

namespace GbsaKernelArch35 {

// Isolated path for maskType=3 (union exactMask / DN). ND stays in
// generic_block_sparse_attention_kernel_arch35.h (GbsaRegularKernelArch35).
// isFp8 selects FP8 QKV/P physical-row / UB budget paths; O always comes from Rescale.
template <class EpiloguePrepareKvOffsets, class BlockMmadQK, class EpilogueOnlineSoftmax, class BlockMmadPV,
          class EpilogueRescaleO, Format qFormat, Format kvFormat, bool isPaged, bool isFp8,
          bool COMPACT_OFFSETS_ = false, bool PIPELINE_OPT_ = false, bool PAGE_RING_ = false>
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
    static constexpr bool COMPACT_OFFSETS = COMPACT_OFFSETS_;
    static constexpr bool PIPELINE_OPT = PIPELINE_OPT_;
    static constexpr bool PAGE_RING = PAGE_RING_;
    static constexpr uint32_t MAX_UNION_SIZE = 16U;
    static constexpr uint32_t MAX_CROSS_CORE_BUF_STAGES = PRE_LAUNCH + 1;
    static constexpr uint32_t UB_S_OTMP_BUF_STAGES = 2;

    __aicore__ inline GbsaUnionKernelArch35() {}

    __aicore__ inline void operator()(GbsaKernelParamsArch35 const& params)
    {
        GET_TILING_DATA_WITH_STRUCT(GenericBlockSparseAttn::GenericBlockSparseAttentionTilingData, tilingDataLocal,
                                    params.tiling);
        const GenericBlockSparseAttn::GenericBlockSparseAttentionTilingData* tilingData = &tilingDataLocal;
        __gm__ const auto* meta = reinterpret_cast<__gm__ const GbsaMetadata::Metadata*>(params.metaData);
        if (!ValidateMetadata(meta, tilingData)) {
            return;
        }
        totalTaskNum_ = static_cast<uint32_t>(meta->saTotalTaskNum);
        FetchBaseShapeInfo(tilingData);
        CalcOnChipBufTileInfo(tilingData);
        CalcUBufTileInfo();
        uint32_t coreIdx = AscendC::GetBlockIdx();
        const uint32_t coreNum = AscendC::GetBlockNum();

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
        if constexpr (!isPaged) {
            if constexpr (qFormat == Format::TND) {
                gCuSeqLengthsKv.SetGlobalBuffer((__gm__ int64_t*)params.cuSeqLengthsKv);
            }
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
        const bool hasSequsedQ = (params.sequsedQ != nullptr);
        if (hasSequsedQ) {
            gSequsedQ.SetGlobalBuffer((__gm__ int32_t*)params.sequsedQ);
        }
        AscendC::GlobalTensor<int32_t> gSequsedKv;
        if (params.sequsedKv != nullptr) {
            gSequsedKv.SetGlobalBuffer((__gm__ int32_t*)params.sequsedKv);
        }
        const bool hasSequsedKv = params.sequsedKv != nullptr;
        AscendC::GlobalTensor<ElementO> gO;
        gO.SetGlobalBuffer((__gm__ ElementO*)params.o);
        AscendC::GlobalTensor<ElementLse> gLse;
        gLse.SetGlobalBuffer((__gm__ ElementLse*)params.softmaxLse);
        // Both AIVs share their physical AIC's two full LO tiles.
        uint32_t loCoreIdx = AscendC::GetBlockIdx();
#ifdef __DAV_VEC__
        loCoreIdx /= AscendC::GetSubBlockNum();
#endif

        AscendC::GlobalTensor<uint64_t> gKvOffsetInfo;
        const uint32_t kvOffsetTileWords = tilingData->kvOffsetTileWords;
        gKvOffsetInfo.SetGlobalBuffer(
            reinterpret_cast<__gm__ uint64_t*>(params.workSpace + tilingData->kvOffsetInfoOffset) +
            static_cast<uint64_t>(loCoreIdx) * KV_OFFSET_STAGES * kvOffsetTileWords);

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
        coreIdx = AscendC::GetBlockIdx();
#endif
#ifdef __DAV_CUBE__
        BlockMmadQK blockMmadQK(resource, mm1L1TileHelper_);
        BlockMmadPV blockMmadPV(resource, mm2L1AddrStart_, mm2L1TileHelper_);
#endif
#ifdef __DAV_VEC__
        coreIdx = AscendC::GetBlockIdx() / AscendC::GetSubBlockNum();
        EpiloguePrepareKvOffsets epiloguePrepareKvOffsets(resource, uBufTileHelper_, kvBaseTile_, mm1L1TileN_,
                                                          blockShapeY_, blockSize_, strideKVRow, kStride0_, vStride0_);
        EpilogueOnlineSoftmax epilogueOnlineSoftmax(resource, scaleValue_, uBufTileHelper_);

        epilogueOnlineSoftmax.SetExactMask(gExactMask, groupSize_);
        // Gathered columns must stay in logical union order for the
        // exactMask; forbid the reversed-pair gather reordering.
        epiloguePrepareKvOffsets.SetForbidReversePair();
        EpilogueRescaleO epilogueRescaleO(resource, uBufTileHelper_);
#endif

        uint32_t groupSize = groupSize_;
        const uint64_t strideQHead =
            qFormat == Format::BNSD ? GbsaLayoutHelper<Format::BNSD>::HeadStride(qSeqCapacity_, embed_) : embed_;
        uint32_t embedRound = RoundUp(embed_, 16);
        if constexpr (PAGE_RING && !isFp8 && isPaged && (qFormat == Format::TND || qFormat == Format::BSND)) {
            if (CanUsePageRing()) {
                uint32_t qLen;
                bool fullQStorage;
                if constexpr (qFormat == Format::TND) {
                    qLen = static_cast<uint32_t>(gCuSeqLengths.GetValue(1U));
                    fullQStorage = gCuSeqLengths.GetValue(0U) == 0U && (!hasSequsedQ || gSequsedQ.GetValue(0U) == qLen);
                } else {
                    // A single, fully used BSND batch starts at row zero.
                    qLen = qSeqCapacity_;
                    fullQStorage = hasSequsedQ && gSequsedQ.GetValue(0U) == qLen;
                }
                const uint32_t kvLen = static_cast<uint32_t>(gSequsedKv.GetValue(0U));
                const bool canKeepRing =
                    fullQStorage && qLen != 0U && qLen % blockShapeX_ == 0U && kvLen != 0U && kvLen % blockSize_ == 0U;
                if (canKeepRing && coreIdx < totalTaskNum_) {
                    RunNonquantRing(gQ, gK, gV, gO, gLse, gBlockTable, gSparseBlockIdx, gSparseBlockCount,
                                    gKvOffsetInfo, l1PTensor, ubSTensor, ubOTmpTensor, kvOffsetGroupWords,
                                    kvOffsetTileWords, coreIdx, coreNum,
#ifdef __DAV_CUBE__
                                    blockMmadQK, blockMmadPV
#else
                                    epilogueOnlineSoftmax, epilogueRescaleO
#endif
                    );
                    ReleaseSyncFlags<4, 4, 4>();
                    return;
                }
            }
        }

#ifdef __DAV_VEC__
        constexpr bool outputLse = EpilogueRescaleO::DispatchPolicy::LSE_MODE == Epilogue::LseMode::OUT_ONLY;
        // One KV head in TND, or in BSND without LSE, keeps O and LSE contiguous.
        const bool contiguousOutput =
            kvHeads_ == 1U && (qFormat == Format::TND || (qFormat == Format::BSND && !outputLse));
        if (!contiguousOutput) {
            epilogueRescaleO.SetUnionOutputLayout(groupSize, GbsaLayoutHelper<qFormat>::TokenStride(qHeads_, embed_),
                                                  strideQHead, qFormat == Format::TND ? qHeads_ : 1U,
                                                  qFormat == Format::TND ? 1U : qSeqCapacity_);
        }

        if (hasSequsedQ) {
            uint32_t paddingTask = 0U;
            for (uint32_t batchIdx = 0U; batchIdx < batch_; ++batchIdx) {
                BatchSeqInfo qSeq{};
                ReadUnionBatch(gCuSeqLengths, gSequsedQ, hasSequsedQ, batchIdx, qSeqCapacity_, qSeq);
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
        }
#endif

#ifdef __DAV_VEC__
        uint32_t carriedTask = totalTaskNum_;
        uint32_t carriedTiles = 0U;
#endif

        // Both AIVs and the AIC advance by the actual number of KV tiles.
        // The last PV reads and next Q group's prefetch occupy disjoint slots.
        static_assert(PRE_LAUNCH + KV_OFFSET_PRE_LAUNCH <= KV_OFFSET_STAGES,
                      "Pending PV reads must not overlap descriptor prefetch");
        uint32_t descriptorCursor = 0U;
        for (uint32_t taskIdx = coreIdx; taskIdx < totalTaskNum_; taskIdx += coreNum) {
            // In union mode one task covers a group of blockShapeX_ Q tokens and
            // qBlockNum_/topK_ carry G (total groups) / U (union capacity).
            uint32_t qUnit = taskIdx / kvHeads_;
            uint32_t kvHeadIdx = taskIdx % kvHeads_;
            uint32_t qHeadStart = kvHeadIdx * groupSize;
            uint32_t batchIdx = 0;
            uint32_t unitInBatch = qUnit;
            // The sparse group axis concatenates actual groups in batch order.
            BatchSeqInfo qSeq{};
            uint32_t accum = 0;
            for (uint32_t b = 0; b < batch_; ++b) {
                ReadUnionBatch(gCuSeqLengths, gSequsedQ, hasSequsedQ, b, qSeqCapacity_, qSeq);
                const uint32_t unitLen = CeilDiv(qSeq.actualLen, blockShapeX_);
                if (qUnit < accum + unitLen) {
                    batchIdx = b;
                    unitInBatch = qUnit - accum;
                    break;
                }
                accum += unitLen;
            }

            BatchSeqInfo kvSeq{};
            if constexpr (isPaged) {
                kvSeq.actualLen = static_cast<uint32_t>(gSequsedKv.GetValue(batchIdx));
            } else {
                ReadUnionBatch(gCuSeqLengthsKv, gSequsedKv, hasSequsedKv, batchIdx, kvSeqCapacity_, kvSeq);
            }
            const uint32_t kvSeqlen = kvSeq.actualLen;
            const uint32_t qSeqlen = qSeq.actualLen;
            const uint32_t qTokenInBatch = unitInBatch * blockShapeX_;
            const uint32_t rowsInUnit = min(blockShapeX_, qSeqlen - qTokenInBatch);
            const uint32_t taskRows = rowsInUnit * groupSize;
            uint64_t gmOffsetQ = UnionTensorOffset(qSeq, qTokenInBatch, qHeadStart, qHeads_, embed_);
            uint64_t gmOffsetO = gmOffsetQ;
            uint64_t gmOffsetLse = UnionLseOffset(qSeq, qTokenInBatch, qHeadStart, qHeads_);
#ifdef __DAV_VEC__
            auto gmOLayoutTla = tla::MakeLayout<ElementO, LayoutO>(qBaseTile_, strideQHead);
            auto gmOTensorTla = tla::MakeTensor(gO[gmOffsetO], gmOLayoutTla, Arch::PositionGM{});
            auto gmLseLayoutTla = tla::MakeLayout<ElementLse, LayoutLse>(qBaseTile_, 1);
            auto gmLseTensorTla = tla::MakeTensor(gLse[gmOffsetLse], gmLseLayoutTla, Arch::PositionGM{});
#endif
            if (qSeqlen == 0U || kvSeqlen == 0U) {
#ifdef __DAV_VEC__
                if (contiguousOutput) {
                    epilogueRescaleO.WriteEmptyOutput(gmOTensorTla, gmLseTensorTla, GemmCoord{taskRows, embed_, 0});
                } else {
                    WriteEmptyScattered(gO, gLse, qSeq, qTokenInBatch, qHeadStart, rowsInUnit, groupSize);
                }
#endif
                continue;
            }

            // layout_sparse_pattern=KVN_TotalQB_KB: sparseBlockIdx 3D [N_kv, totalQBlocks, topK]
            // totalQBlocks spans storage (cu) blocks; align with metadata qStorageBlockStarts.
            // Union mode: the index is [kvHeads, G, U] and the packed task unit
            // index already is the global group index.
            uint32_t globalQBlock = qUnit;
            int64_t sparseIdxBase =
                static_cast<int64_t>(kvHeadIdx) * qBlockNum_ * topK_ + static_cast<int64_t>(globalQBlock) * topK_;
            // sparseBlockCount 2D: [N_kv, totalQBlocks]
            const int64_t countOffset =
                static_cast<int64_t>(kvHeadIdx) * qBlockNum_ + static_cast<int64_t>(globalQBlock);
            // The caller supplies a valid count and sorted, valid sparse indices.
            const uint32_t explicitBlockCount = static_cast<uint32_t>(gSparseBlockCount.GetValue(countOffset));
            // Union consumes the complete sorted list. ExactMask alone
            // controls visibility; clip dense GM reads to the real KV length.
            auto gTaskSparseBlockIdx = gSparseBlockIdx[sparseIdxBase];
            const uint32_t localExplicitBlockCount = explicitBlockCount;
            // ExactMask alone controls visibility. Clip dense GM reads to the
            // real KV length. FP8 paged keeps the full explicit*blockY allocation
            // so m stays a multiple of 128 — that alignment is load-bearing for
            // the SoftmaxUnion FP8 epilogue (avoids the FP16/BF16 mRound tail path).
            uint32_t validKvTokens = explicitBlockCount * blockShapeY_;
            if constexpr (!(isFp8 && isPaged)) {
                CalcSparseKvSize<false>(gTaskSparseBlockIdx, explicitBlockCount, 0U, explicitBlockCount, blockShapeY_,
                                        kvSeqlen, validKvTokens);
            }
            AscendC::GlobalTensor<int32_t> gBatchBlockTable;
            if constexpr (isPaged) {
                gBatchBlockTable = gBlockTable[static_cast<uint64_t>(batchIdx) * maxBlocksPerBatch_];
            }
            const uint32_t kvSLoopNum = CeilDiv(validKvTokens, kvBaseTile_);
#ifdef __DAV_CUBE__
            uint32_t vTailPadding = 0U;
            if constexpr (isFp8 && isPaged) {
                const uint32_t tailRows = kvSeqlen % blockShapeY_;
                // The valid sparse list is sorted, so only its last entry can
                // reference the incomplete logical block.
                if (tailRows != 0U && explicitBlockCount != 0U &&
                    gTaskSparseBlockIdx.GetValue(explicitBlockCount - 1U) ==
                        static_cast<int32_t>(kvSeqlen / blockShapeY_)) {
                    vTailPadding = blockShapeY_ - tailRows;
                }
            }
#endif
            uint32_t rowNum = taskRows;
            uint32_t rowNumRound = RoundUp(rowNum, 16);
            // FP8 nZ C0 groups are 32 rows; keep AIV half-ranges physically disjoint.
            const uint32_t pvRowsPerSubCore =
                isFp8 ? RoundUp(RoundUp(rowNum, 32U) / 2U, 32U) : RoundUp(rowNum, 16U) / 2U;
            const uint32_t pvPhysicalRows = isFp8 ? (2U * pvRowsPerSubCore) : rowNum;

            if (kvSLoopNum == 0U) {
#ifdef __DAV_VEC__
                if (contiguousOutput) {
                    epilogueRescaleO.WriteEmptyOutput(gmOTensorTla, gmLseTensorTla, GemmCoord{taskRows, embed_, 0});
                } else {
                    WriteEmptyScattered(gO, gLse, qSeq, qTokenInBatch, qHeadStart, rowsInUnit, groupSize);
                }
#endif
                continue;
            }

            uint32_t firstSlot = 0U;
            if constexpr (COMPACT_OFFSETS) {
                firstSlot = descriptorCursor;
                descriptorCursor = (firstSlot + kvSLoopNum) % KV_OFFSET_STAGES;
            }
            const uint32_t lastKvTileSize = validKvTokens - (kvSLoopNum - 1U) * kvBaseTile_;
            // In DN mode the KV-sized operand is A (not B), so the tail shrink
            // moves to the A stage count and B keeps the full count.
            const uint32_t lastMm1L0AStages = CeilDiv(lastKvTileSize, static_cast<uint32_t>(BlockMmadQK::L0_TILE_M)) *
                                              CeilDiv(embed_, static_cast<uint32_t>(BlockMmadQK::L0_TILE_K));
            const uint32_t lastMm1L0BStages = mm1L0BTotalStages_;

#ifdef __DAV_CUBE__
            // GM stays at batch/head (Dense) or cache/head (PA); the common loader
            // resolves each local tile through the selected sparse list range.
            // Under PA the head stride is page-local: D for BBND, pageSize*D for BNBD
            // (must match the non-union kernel / GbsaLayoutHelper).
            const uint64_t gmOffsetKv = isPaged ? static_cast<uint64_t>(kvHeadIdx) *
                                                      GbsaLayoutHelper<kvFormat>::HeadStride(blockSize_, embed_) :
                                                  UnionTensorOffset(kvSeq, 0, kvHeadIdx, kvHeads_, embed_);
            GemmCoord actualBlockShapeQ{rowNum, embed_, 0};

            // With one KV head, the task covers every Q head at each BSND token.
            constexpr bool directBsnd =
                qFormat == Format::BSND && EpilogueRescaleO::DispatchPolicy::LSE_MODE == Epilogue::LseMode::NONE;
            const bool contiguousIo =
                (qFormat == Format::TND && (kvHeads_ == 1U || rowsInUnit <= 1U)) || (directBsnd && kvHeads_ == 1U);
            if (contiguousIo) {
                // DN: Q is the mmad B operand, laid out [embed, rowNum].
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
            // Prepare ahead of QK without waiting for softmax of the previous tile.
            const uint32_t alreadyPrepared = carriedTask == taskIdx ? carriedTiles : 0U;
            carriedTask = totalTaskNum_;
            carriedTiles = 0U;
            for (uint32_t prepareIdx = alreadyPrepared; prepareIdx < min(kvSLoopNum, KV_OFFSET_PRE_LAUNCH);
                 ++prepareIdx) {
                const uint32_t descriptorSlot = (firstSlot + prepareIdx) % KV_OFFSET_STAGES;
                const uint32_t flag = KV_OFFSET_FLAG_BASE + descriptorSlot;
                AscendC::CrossCoreWaitFlag<4, PIPE_S>(flag);
                epiloguePrepareKvOffsets.template PrepareUnion<COMPACT_OFFSETS>(
                    gKvOffsetInfo[static_cast<uint64_t>(descriptorSlot) * kvOffsetTileWords],
                    gTaskSparseBlockIdx.GetPhyAddr(), isPaged ? gBatchBlockTable.GetPhyAddr() : nullptr, prepareIdx,
                    min(kvBaseTile_, validKvTokens - prepareIdx * kvBaseTile_), localExplicitBlockCount, 0U);
                AscendC::CrossCoreSetFlag<4, PIPE_MTE3>(flag);
            }
#endif
            for (uint32_t kvBlockIdx = 0; kvBlockIdx < kvSLoopNum + PRE_LAUNCH; kvBlockIdx++) {
#ifdef __DAV_VEC__
                if (kvBlockIdx + KV_OFFSET_PRE_LAUNCH < kvSLoopNum) {
                    const uint32_t prepareIdx = kvBlockIdx + KV_OFFSET_PRE_LAUNCH;
                    const uint32_t descriptorSlot = (firstSlot + prepareIdx) % KV_OFFSET_STAGES;
                    const uint32_t flag = KV_OFFSET_FLAG_BASE + descriptorSlot;
                    AscendC::CrossCoreWaitFlag<4, PIPE_S>(flag);
                    epiloguePrepareKvOffsets.template PrepareUnion<COMPACT_OFFSETS>(
                        gKvOffsetInfo[static_cast<uint64_t>(descriptorSlot) * kvOffsetTileWords],
                        gTaskSparseBlockIdx.GetPhyAddr(), isPaged ? gBatchBlockTable.GetPhyAddr() : nullptr, prepareIdx,
                        min(kvBaseTile_, validKvTokens - prepareIdx * kvBaseTile_), localExplicitBlockCount, 0U);
                    AscendC::CrossCoreSetFlag<4, PIPE_MTE3>(flag);
                }
#endif
                if (kvBlockIdx < kvSLoopNum) {
                    uint32_t kvSTileSizeAct = min(kvBaseTile_, validKvTokens - kvBlockIdx * kvBaseTile_);

                    GemmCoord actualBlockShapeQK{rowNum, kvSTileSizeAct, embed_};
                    const uint32_t ubSBufId = kvBlockIdx % UB_S_OTMP_BUF_STAGES;
                    // Reuse the S0 cross-core token. P staging selects its slot separately.
                    const uint32_t qkSBufId = PIPELINE_OPT && uBufTileHelper_.sUbBufNum == 1U ? 0U : ubSBufId;
                    // DN: S^T is [kvTile, qPerSubCore] row-major per sub-block.
                    auto ubSLayoutTla =
                        tla::MakeLayout<ElementS, LayoutS>(RoundUp(kvSTileSizeAct, 16U), RoundUp(qBaseTile_ / 2U, 16U));
                    auto ubSTensorTla = tla::MakeTensor(ubSTensor[qkSBufId], ubSLayoutTla, Arch::PositionUB{});
                    uint32_t Mm1ToSmFlagId = qkSBufId;
                    Arch::CrossCoreFlag mm1ToSmFlag(Mm1ToSmFlagId);

#ifdef __DAV_CUBE__
                    const uint32_t descriptorSlot = (firstSlot + kvBlockIdx) % KV_OFFSET_STAGES;
                    const uint32_t sparseFlag = KV_OFFSET_FLAG_BASE + descriptorSlot;
                    auto gmKLayoutTla = tla::MakeLayout<ElementK, LayoutK>(strideKVRow, kvBaseTile_);

                    // DN: K is the mmad A operand, laid out [kvTile, embed];
                    // keep the ND layout's shape types so the tensor type
                    // (and the shared call site below) stays unchanged.
                    gmKLayoutTla = tla::MakeLayout<ElementK, LayoutK>(static_cast<uint64_t>(kvBaseTile_),
                                                                      static_cast<uint32_t>(strideKVRow));
                    auto gmKTensorTla = tla::MakeTensor(gK[gmOffsetKv], gmKLayoutTla, Arch::PositionGM{});

                    uint64_t prefixSumL0AStages = CalcCrossMm1Mm2PrefixSumL0ABStages(
                        kvBlockIdx, mm1L0ATotalStages_, lastMm1L0AStages, mm2L0ATotalStages_, kvSLoopNum, true);
                    uint64_t prefixSumL0BStages = CalcCrossMm1Mm2PrefixSumL0ABStages(
                        kvBlockIdx, mm1L0BTotalStages_, lastMm1L0BStages, mm2L0BTotalStages_, kvSLoopNum, true);
                    blockMmadQK(gmKTensorTla, ubSTensorTla, gTaskSparseBlockIdx, actualBlockShapeQK, kvBlockIdx,
                                kvBaseTile_, blockShapeY_, prefixSumL0AStages, prefixSumL0BStages, mm1ToSmFlag,
                                strideKVRow, gBatchBlockTable, blockSize_, kStride0_, localExplicitBlockCount, 0U,
                                gKvOffsetInfo[static_cast<uint64_t>(descriptorSlot) * kvOffsetTileWords],
                                kvOffsetGroupWords, sparseFlag);
                    if (kvBlockIdx == kvSLoopNum - 1)
                        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
#endif
                    uint32_t l1PBufId = kvBlockIdx % pL1BufNum_;
                    uint32_t smToMm2FlagId = l1PBufId + UB_S_OTMP_BUF_STAGES;
                    Arch::CrossCoreFlag smToMm2Flag(smToMm2FlagId);
                    // SoftmaxUnion CopyP writes nZ (same as interface LayoutPDummy / PV L1A).
                    auto l1PLayoutTla = tla::MakeLayout<ElementP, NpuArch::layout::nZ>(pvPhysicalRows, kvSTileSizeAct);
                    auto l1PTensorTla = tla::MakeTensor(l1PTensor[l1PBufId], l1PLayoutTla, Arch::PositionL1{});

#ifdef __DAV_VEC__
                    uint64_t exactMaskTileOffset = 0;

                    // exactMask layout [kvHeads, G, U * blockShapeY_]; this
                    // tile covers columns [kvBlockIdx * kvBaseTile, ...).
                    exactMaskTileOffset = (static_cast<uint64_t>(kvHeadIdx) * qBlockNum_ + globalQBlock) *
                                              (static_cast<uint64_t>(topK_) * blockShapeY_) +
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
#ifdef __DAV_VEC__
                // The continuous descriptor ring can prefetch both tiles while PV drains.
                // With per-task indexing, stop before overwriting a pending PV slot.
                if (kvBlockIdx == kvSLoopNum && taskIdx + coreNum < totalTaskNum_) {
                    const uint32_t nextTask = taskIdx + coreNum;
                    const UnionTaskPlan nextPlan =
                        ResolveUnionTask(nextTask, gCuSeqLengths, gSequsedQ, hasSequsedQ, gCuSeqLengthsKv, gSequsedKv,
                                         hasSequsedKv, gSparseBlockCount, gSparseBlockIdx);
                    carriedTask = nextTask;
                    const uint32_t warmTiles = min(CeilDiv(nextPlan.kvTokens, kvBaseTile_), KV_OFFSET_PRE_LAUNCH);
                    uint32_t pending = 0U;
                    uint32_t firstPendingSlot = 0U;
                    if constexpr (!COMPACT_OFFSETS) {
                        pending = min(kvSLoopNum, PRE_LAUNCH);
                        firstPendingSlot = (kvSLoopNum - pending) % KV_OFFSET_STAGES;
                    }
                    const uint32_t nextGroup = nextTask / kvHeads_;
                    const uint32_t nextKvHead = nextTask % kvHeads_;
                    const auto nextSparse =
                        gSparseBlockIdx[(static_cast<uint64_t>(nextKvHead) * qBlockNum_ + nextGroup) * topK_];
                    AscendC::GlobalTensor<int32_t> nextTable;
                    if constexpr (isPaged) {
                        nextTable = gBlockTable[static_cast<uint64_t>(nextPlan.batch) * maxBlocksPerBatch_];
                    }
                    for (uint32_t tile = 0; tile < warmTiles; ++tile) {
                        uint32_t slot = tile;
                        if constexpr (COMPACT_OFFSETS) {
                            slot = (descriptorCursor + tile) % KV_OFFSET_STAGES;
                        } else {
                            const uint32_t ringDistance =
                                (tile + KV_OFFSET_STAGES - firstPendingSlot) % KV_OFFSET_STAGES;
                            if (ringDistance < pending) {
                                break;
                            }
                        }
                        const uint32_t flag = KV_OFFSET_FLAG_BASE + slot;
                        AscendC::CrossCoreWaitFlag<4, PIPE_S>(flag);
                        epiloguePrepareKvOffsets.template PrepareUnion<COMPACT_OFFSETS>(
                            gKvOffsetInfo[static_cast<uint64_t>(slot) * kvOffsetTileWords], nextSparse.GetPhyAddr(),
                            isPaged ? nextTable.GetPhyAddr() : nullptr, tile,
                            min(kvBaseTile_, nextPlan.kvTokens - tile * kvBaseTile_), nextPlan.explicitCount, 0U);
                        AscendC::CrossCoreSetFlag<4, PIPE_MTE3>(flag);
                        ++carriedTiles;
                    }
                }
#endif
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
                    // The same local tile index controls sparse addressing and P/L0 rotation.

                    const uint32_t descriptorSlot = (firstSlot + kvBlockIdxDe) % KV_OFFSET_STAGES;
                    const auto kvOffsets = gKvOffsetInfo[static_cast<uint64_t>(descriptorSlot) * kvOffsetTileWords];
                    const bool useVTailZero = isFp8 && isPaged && vTailPadding != 0U && kvBlockIdxDe + 1U == kvSLoopNum;
                    if (useVTailZero) {
                        if constexpr (isFp8 && isPaged) {
                            blockMmadPV.RunWithVTailZero(gmVTensorTla, ubOTmpTensorTla, pvShape, kvBlockIdxDe,
                                                         prefixSumL0AStages, prefixSumL0BStages, smToMm2Flag,
                                                         mm2ToReFlag, kvOffsets, kvOffsetGroupWords, mm1L1TileN_,
                                                         vTailPadding);
                        }
                    } else {
                        blockMmadPV.template RunUnion<COMPACT_OFFSETS, PIPELINE_OPT, PAGE_RING>(
                            gmVTensorTla, ubOTmpTensorTla, pvShape, kvBlockIdxDe, prefixSumL0AStages,
                            prefixSumL0BStages, smToMm2Flag, mm2ToReFlag, strideKVRow, kvOffsets, kvOffsetGroupWords,
                            mm1L1TileN_, COMPACT_OFFSETS ? descriptorSlot : 0xffffffffU);
                    }

#endif
#ifdef __DAV_VEC__
                    Arch::CrossCoreFlag mm2ToReFlag(Mm2ToReFlagId);
                    uint32_t curTileMod = kvBlockIdxDe % (PRE_LAUNCH + 1);

                    epilogueRescaleO.template RunUnion<PIPELINE_OPT>(gmOTensorTla, gmLseTensorTla, actualBlockShapePV,
                                                                     curTileMod, kvBlockIdxDe, (kvBlockIdxDe == 0),
                                                                     (kvBlockIdxDe == kvSLoopNum - 1), mm2ToReFlag);

#endif
                }
            }
        }
        ReleaseSyncFlags<4, 4, 4>();
    }

private:
    // A ring task owns one contiguous Q group and consumes one whole KV page
    // per step. Other batches, strides or tile geometries use the descriptor loop.
    __aicore__ inline bool CanUsePageRing() const
    {
        const uint32_t rows = groupSize_ * blockShapeX_;
        return batch_ == 1U && kvHeads_ == 1U && blockShapeY_ == blockSize_ && blockSize_ == kvBaseTile_ &&
               kvBaseTile_ == mm1L1TileN_ && kvBaseTile_ == BlockMmadQK::L0_TILE_M &&
               qBaseTile_ == BlockMmadQK::L0_TILE_N && rows <= qBaseTile_ && rows % 32U == 0U &&
               embed_ <= mm1L1TileKRight_ && embed_ % 64U == 0U && mm2L1TileN_ == BlockMmadPV::L0_TILE_N &&
               pL1BufNum_ == MAX_CROSS_CORE_BUF_STAGES && ringStatisticsOffset_ != 0U;
    }

    struct RingTile {
        uint32_t task;
        uint32_t tile;
        uint32_t count;
        uint32_t statsSlot;
#ifdef __DAV_CUBE__
        uint32_t physicalPage;
#endif
    };

    __aicore__ inline void RunNonquantRing(AscendC::GlobalTensor<ElementQ> q, AscendC::GlobalTensor<ElementK> k,
                                           AscendC::GlobalTensor<ElementV> v, AscendC::GlobalTensor<ElementO> out,
                                           AscendC::GlobalTensor<ElementLse> lse, AscendC::GlobalTensor<int32_t> table,
                                           AscendC::GlobalTensor<int32_t> sparse, AscendC::GlobalTensor<int32_t> counts,
                                           AscendC::GlobalTensor<uint64_t> records,
                                           AscendC::LocalTensor<ElementP> (&pL1)[MAX_CROSS_CORE_BUF_STAGES],
                                           AscendC::LocalTensor<ElementS> (&scores)[UB_S_OTMP_BUF_STAGES],
                                           AscendC::LocalTensor<ElementOTmp> (&outputs)[UB_S_OTMP_BUF_STAGES],
                                           uint32_t groupWords, uint32_t tileWords, uint32_t core, uint32_t stride,
#ifdef __DAV_CUBE__
                                           BlockMmadQK& qk, BlockMmadPV& pv
#else
                                           EpilogueOnlineSoftmax& softmax, EpilogueRescaleO& rescale
#endif
    )
    {
        constexpr uint32_t cols = BlockMmadQK::L0_TILE_M;
        const uint32_t rows = blockShapeX_ * groupSize_;
        const uint32_t dim = embed_;
        constexpr uint32_t statsBytes = STATS_ROWS * sizeof(float);
        constexpr uint32_t slots = MAX_CROSS_CORE_BUF_STAGES;
        uint32_t step = 0U;
        uint32_t lastDrain = 0U;
        uint32_t statsSlot = 0U;
        RingTile pending[slots]{};
#ifdef __DAV_CUBE__
        uint64_t aCursor = 0;
        uint64_t bCursor = 0;
        auto gmK = tla::MakeTensor(k, tla::MakeLayout<ElementK, LayoutK>(static_cast<uint64_t>(cols), dim),
                                   Arch::PositionGM{});
        auto gmV = tla::MakeTensor(v, tla::MakeLayout<ElementV, LayoutV>(cols, static_cast<uint64_t>(dim)),
                                   Arch::PositionGM{});
#endif
        auto consume = [&](uint32_t index) __aicore__ {
            const RingTile& w = pending[index % slots];
            const uint32_t ps = index % slots;
            const uint32_t os = index % uBufTileHelper_.loUbBufNum;
            Arch::CrossCoreFlag oReady(UB_S_OTMP_BUF_STAGES + slots + os);
            GemmCoord shape{rows, dim, cols};
#ifdef __DAV_CUBE__
            auto output =
                tla::MakeTensor(outputs[os], tla::MakeLayout<ElementOTmp, LayoutOTmp>(rows, dim), Arch::PositionUB{});
            Arch::CrossCoreFlag pReady(UB_S_OTMP_BUF_STAGES + ps);
            auto pageV =
                tla::MakeTensor(v[static_cast<uint64_t>(w.physicalPage) * vStride0_], gmV.layout(), Arch::PositionGM{});
            pv.template RunUnion<COMPACT_OFFSETS, PIPELINE_OPT, PAGE_RING>(
                pageV, output, shape, w.tile, aCursor, bCursor, pReady, oReady, dim,
                records[static_cast<uint64_t>(index % KV_OFFSET_STAGES) * tileWords], groupWords, mm1L1TileN_, index,
                true);
            aCursor += mm2L0ATotalStages_;
            bCursor += mm2L0BTotalStages_;
#else
            const uint64_t row = static_cast<uint64_t>(w.task) * rows;
            auto gmO =
                tla::MakeTensor(out[row * dim], tla::MakeLayout<ElementO, LayoutO>(rows, dim), Arch::PositionGM{});
            auto gmLse =
                tla::MakeTensor(lse[row], tla::MakeLayout<ElementLse, LayoutLse>(rows, 1U), Arch::PositionGM{});
            const uint32_t gm = w.statsSlot == 0U ? uBufTileHelper_.gmStartOffset : ringStatisticsOffset_;
            const uint32_t gl = w.statsSlot == 0U ? uBufTileHelper_.glStartOffset : ringStatisticsOffset_ + statsBytes;
            rescale.BindUnionStatistics(resource, gm, gl);
            rescale.template RunUnion<PIPELINE_OPT>(gmO, gmLse, shape, ps, os, w.tile == 0U, w.tile + 1U == w.count,
                                                    oReady);
#endif
        };
        auto drain = [&]() __aicore__ {
            const uint32_t outstanding = min(step - lastDrain, PRE_LAUNCH);
            for (uint32_t serial = step - outstanding; serial < step; ++serial) {
                consume(serial);
            }
            lastDrain = step;
        };
        for (uint32_t task = core; task < totalTaskNum_; task += stride, statsSlot ^= 1U) {
            const uint32_t count = static_cast<uint32_t>(counts.GetValue(task));
            if (count <= 1U) {
                drain();
                if (count == 0U) {
#ifdef __DAV_VEC__
                    const uint64_t row = static_cast<uint64_t>(task) * rows;
                    auto gmO = tla::MakeTensor(out[row * dim], tla::MakeLayout<ElementO, LayoutO>(rows, dim),
                                               Arch::PositionGM{});
                    auto gmLse =
                        tla::MakeTensor(lse[row], tla::MakeLayout<ElementLse, LayoutLse>(rows, 1U), Arch::PositionGM{});
                    rescale.WriteEmptyOutput(gmO, gmLse, GemmCoord{rows, dim, 0U});
#endif
                    continue;
                }
            }
#ifdef __DAV_CUBE__
            auto gmQ =
                tla::MakeTensor(q[static_cast<uint64_t>(task) * rows * dim],
                                tla::MakeLayout<ElementQ, LayoutQ>(dim, BlockMmadQK::L0_TILE_N), Arch::PositionGM{});
            qk.loadQGM(gmQ, GemmCoord{rows, dim, 0U});
#else
            const uint32_t gm = statsSlot == 0U ? uBufTileHelper_.gmStartOffset : ringStatisticsOffset_;
            const uint32_t gl = statsSlot == 0U ? uBufTileHelper_.glStartOffset : ringStatisticsOffset_ + statsBytes;
            softmax.BindUnionStatistics(resource, gm, gl);
#endif
            for (uint32_t tile = 0U; tile < count; ++tile, ++step) {
                pending[step % slots] = {task, tile, count, statsSlot};
                const uint32_t ss = step % uBufTileHelper_.sUbBufNum;
                const uint32_t ds = step % KV_OFFSET_STAGES;
                Arch::CrossCoreFlag sReady(ss);
                GemmCoord shape{rows, cols, dim};
#ifdef __DAV_CUBE__
                auto score =
                    tla::MakeTensor(scores[ss], tla::MakeLayout<ElementS, LayoutS>(cols, BlockMmadQK::L0_TILE_N / 2U),
                                    Arch::PositionUB{});
                auto pageIndices = sparse[static_cast<uint64_t>(task) * topK_];
                const uint32_t page = table.GetValue(static_cast<uint32_t>(pageIndices.GetValue(tile)));
                pending[step % slots].physicalPage = page;
                auto pageK =
                    tla::MakeTensor(k[static_cast<uint64_t>(page) * kStride0_], gmK.layout(), Arch::PositionGM{});
                qk(pageK, score, pageIndices, shape, tile, cols, cols, aCursor, bCursor, sReady, dim, table, cols,
                   kStride0_, count, 0U, records[static_cast<uint64_t>(ds) * tileWords], groupWords,
                   KV_OFFSET_FLAG_BASE + ds, true);
                aCursor += mm1L0ATotalStages_;
                bCursor += mm1L0BTotalStages_;
                if (tile + 1U == count) {
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
                }
#else
                const uint32_t ps = step % slots;
                Arch::CrossCoreFlag pReady(UB_S_OTMP_BUF_STAGES + ps);
                auto p = tla::MakeTensor(pL1[ps], tla::MakeLayout<ElementP, NpuArch::layout::nZ>(rows, cols),
                                         Arch::PositionL1{});
                const uint32_t next = tile + 1U < count ? cols : 0U;
                const uint64_t maskColumn = (static_cast<uint64_t>(task) * topK_ + tile) * cols;
                softmax(p, shape, tile == 0U, step % UB_S_OTMP_BUF_STAGES, ps, sReady, pReady, maskColumn,
                        maskColumn + cols, next);
                if (next == 0U) {
                    softmax.FixEmptyRows(rows);
                }
#endif
                if (step - lastDrain >= PRE_LAUNCH) {
                    consume(step - PRE_LAUNCH);
                }
            }
            if (count == 1U) {
                drain();
            }
        }
        drain();
    }

#ifdef __DAV_VEC__
    struct UnionTaskPlan {
        BatchSeqInfo qSeq{};
        BatchSeqInfo kvSeq{};
        uint32_t batch = 0U;
        uint32_t unitInBatch = 0U;
        uint32_t explicitCount = 0U;
        uint32_t kvTokens = 0U;
    };

    __aicore__ inline UnionTaskPlan ResolveUnionTask(uint32_t task, const AscendC::GlobalTensor<int64_t>& cuQ,
                                                     const AscendC::GlobalTensor<int32_t>& usedQ, bool hasUsedQ,
                                                     const AscendC::GlobalTensor<int64_t>& cuKv,
                                                     const AscendC::GlobalTensor<int32_t>& usedKv, bool hasUsedKv,
                                                     const AscendC::GlobalTensor<int32_t>& sparseCount,
                                                     const AscendC::GlobalTensor<int32_t>& sparseIdx) const
    {
        UnionTaskPlan plan;
        const uint32_t group = task / kvHeads_;
        const uint32_t head = task % kvHeads_;
        uint32_t groupBegin = 0U;
        for (uint32_t b = 0; b < batch_; ++b) {
            ReadUnionBatch(cuQ, usedQ, hasUsedQ, b, qSeqCapacity_, plan.qSeq);
            const uint32_t groups = CeilDiv(plan.qSeq.actualLen, blockShapeX_);
            if (group < groupBegin + groups) {
                plan.batch = b;
                plan.unitInBatch = group - groupBegin;
                break;
            }
            groupBegin += groups;
        }
        if constexpr (isPaged) {
            plan.kvSeq.actualLen = static_cast<uint32_t>(usedKv.GetValue(plan.batch));
        } else {
            ReadBatchSeqInfo<kvFormat>(cuKv, usedKv, hasUsedKv, plan.batch, plan.kvSeq, kvSeqCapacity_);
        }
        if (plan.qSeq.actualLen == 0U || plan.kvSeq.actualLen == 0U) {
            return plan;
        }
        const uint64_t countOffset = static_cast<uint64_t>(head) * qBlockNum_ + group;
        plan.explicitCount = static_cast<uint32_t>(sparseCount.GetValue(countOffset));
        plan.kvTokens = plan.explicitCount * blockShapeY_;
        if constexpr (!(isFp8 && isPaged)) {
            auto taskSparse = sparseIdx[countOffset * topK_];
            CalcSparseKvSize<false>(taskSparse, plan.explicitCount, 0U, plan.explicitCount, blockShapeY_,
                                    plan.kvSeq.actualLen, plan.kvTokens);
        }
        return plan;
    }

    // Zero O (and LSE when present) for a non-contiguous multi-token GQA pack by
    // writing each token's groupSize heads through GetTensorOffset / GetLseOffset.
    __aicore__ inline void WriteEmptyScattered(AscendC::GlobalTensor<ElementO> gO,
                                               AscendC::GlobalTensor<ElementLse> gLse, const BatchSeqInfo& qSeq,
                                               uint32_t qTokenInBatch, uint32_t qHeadStart, uint32_t rowsInUnit,
                                               uint32_t groupSize)
    {
        const uint32_t taskRows = rowsInUnit * groupSize;
        const uint32_t subBlockIdx = AscendC::GetSubBlockIdx();
        // Match Union RescaleO SPLIT32 row ownership.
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

    // Union uses an unsplit Metadata schedule.
    __aicore__ inline bool ValidateMetadata(
        __gm__ const GbsaMetadata::Metadata* meta,
        const GenericBlockSparseAttn::GenericBlockSparseAttentionTilingData* tiling) const
    {
        const uint32_t config[] = {tiling->batch,
                                   tiling->numHeads,
                                   tiling->kvHeads,
                                   tiling->embeddingSize,
                                   tiling->blockShapeX,
                                   tiling->blockShapeY,
                                   tiling->topK,
                                   tiling->qBlockNum,
                                   1U,
                                   0U,
                                   0U,
                                   0U};
        uint32_t signature = 2166136261U;
        for (uint32_t value : config) {
            signature = GbsaFd::HashConfigValue(signature, value);
        }
        return meta != nullptr && meta->magic == GbsaMetadata::METADATA_MAGIC &&
               meta->version == GbsaMetadata::METADATA_VERSION &&
               meta->metadataUsedSize == static_cast<int32_t>(GbsaMetadata::METADATA_USED_SIZE) &&
               meta->configSignature == static_cast<int32_t>(signature) && meta->saTotalTaskNum >= 0 &&
               meta->fdScheduleFlags == GbsaMetadata::FD_ACTUAL_BLOCK_PREFIX && meta->fdActiveCoreNum == 0 &&
               meta->combineTaskNum == 0 && meta->fdPartialTaskNum == 0;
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
        // Small Q tiles can also span multiple L1 groups. Only a widened
        // full Q tile has the single-S lifetime selected by TryWidenUnionTile950.
        const bool wideTile = PIPELINE_OPT && qBaseTile_ == BlockMmadQK::L0_TILE_N && vL1BufNum_ == 1U;
        const auto b =
            MakeUnionUbLayout(qBaseTile_, kvBaseTile_, embed_, mm1L1TileN_, blockShapeY_, isPaged, isFp8, wideTile);
        static_cast<Epilogue::Block::UBufTileHelper&>(uBufTileHelper_) =
            Epilogue::Block::UBufTileHelper(b.qRows, b.kvRows, b.dimRows, b.s, b.p, b.lo, b.go, b.lm, b.gm, b.dm, b.ll,
                                            b.gl, b.lse, b.descriptors, b.loBuffers);
        uBufTileHelper_.sUbBufNum = b.sBuffers;
        uBufTileHelper_.pUbBufNum = b.pBuffers;
        uBufTileHelper_.loUbRowNum = b.qRows;
        uBufTileHelper_.loGmTransit = false;
        uBufTileHelper_.kvOffsetUbBufNum = b.descriptorBuffers;
        uBufTileHelper_.exactMaskStartOffset = b.exactMask;
        uBufTileHelper_.partialMaxStartOffset = b.partialMax;
        if constexpr (PAGE_RING && !isFp8 && isPaged) {
            constexpr uint32_t statisticsBytes = 2U * STATS_ROWS * sizeof(float);
            if (b.end <= USABLE_UB_BYTES) {
                if (USABLE_UB_BYTES - b.end >= statisticsBytes) {
                    ringStatisticsOffset_ = b.end;
                } else if (b.exactMask - b.descriptors >= statisticsBytes) {
                    // The direct path does not use the descriptor staging area.
                    ringStatisticsOffset_ = b.descriptors;
                }
            }
        }
    }

    uint32_t ringStatisticsOffset_ = 0U;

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
                uBufTileHelper_.sStartOffset + uBufTileHelper_.qBaseTilePerSubCore *
                                                   uBufTileHelper_.kvBaseTilePerSubCore * sizeof(ElementS) *
                                                   (PIPELINE_OPT && uBufTileHelper_.sUbBufNum == 1U ? 0U : i));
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
    uint32_t totalTaskNum_;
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
    Epilogue::Block::UnionUBufTileHelper uBufTileHelper_;
};

} // namespace GbsaKernelArch35
