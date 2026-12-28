/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GENERIC_BLOCK_SPARSE_ATTENTION_KERNEL_ARCH35_MXFP8_UNION_H
#define GENERIC_BLOCK_SPARSE_ATTENTION_KERNEL_ARCH35_MXFP8_UNION_H

#include "kernel_utils.hpp"
#include "gbsa_layout_utils.hpp"
#include "../generic_block_sparse_attention_fd_utils.h"
#include "../tla/gbsa_tla_tensor.hpp"

namespace GbsaKernelArch35 {

template <class Qk, class Pv, class Softmax, class Rescale, class Offsets, class KScale>
class GbsaMxfp8UnionKernelArch35 {
private:
    static constexpr uint32_t Q = 128U;
    static constexpr uint32_t R = Q / 2U;
    static constexpr uint32_t KV = 256U;
    static constexpr uint32_t D_CAPACITY = 256U;
    static constexpr uint32_t GROUP_ROWS = 128U;
    static constexpr uint32_t RAW_STAGES = 2U;
    static constexpr uint32_t SCALE_SLOTS = 3U;

    static constexpr uint32_t DESC_SLOTS = 2U;
    static constexpr uint32_t DESC = 2U, DESC_FREE = 4U, SCORE = 0U, PROB = 7U, PV_OUT = 10U, SCALE = 12U,
                              SCALE_FREE = 14U;
    static constexpr uint32_t Q_SCALE_READY = 6U;
    static constexpr uint32_t SCORE_CONSUMED = 1U;
    static constexpr uint32_t MASK_EVENT = 7U;

    static constexpr uint32_t K_START = Q * D_CAPACITY;
    static constexpr uint32_t P_L1_START = K_START + KV * D_CAPACITY;
    static constexpr uint32_t V_START = P_L1_START + 2U * Q * KV;
    static constexpr uint32_t Q_SCALE_START = V_START + 2U * KV * D_CAPACITY;
    static constexpr uint32_t K_SCALE_START = Q_SCALE_START + Q * D_CAPACITY / 32U;
    static constexpr uint32_t K_SCALE_BYTES = KV * D_CAPACITY / 32U;
    // L1 capacity budget: K_SCALE_START + SCALE_SLOTS * K_SCALE_BYTES <= 512 KiB.

    static constexpr uint32_t S_BYTES = R * KV * sizeof(float);
    static constexpr uint32_t O_BYTES = R * D_CAPACITY * sizeof(float);
    static constexpr uint32_t PV_START = S_BYTES;
    static constexpr uint32_t O_START = PV_START + O_BYTES;
    static constexpr uint32_t P_START = O_START + O_BYTES;
    static constexpr uint32_t P_BYTES = R * KV;
    static constexpr uint32_t VEC_BYTES = R * sizeof(float);
    static constexpr uint32_t MASK_TILES = 4U;
    static constexpr uint32_t MASK_TOKENS = MASK_TILES * KV;
    static constexpr uint32_t TILE_MAX = P_START + P_BYTES + 8U * 32U;
    static constexpr uint32_t TILE_DM = TILE_MAX + DESC_SLOTS * VEC_BYTES;
    static constexpr uint32_t TILE_SUM = TILE_DM + DESC_SLOTS * VEC_BYTES;
    static constexpr uint32_t OUT_MAX = TILE_SUM + DESC_SLOTS * VEC_BYTES;
    static constexpr uint32_t OUT_SUM = OUT_MAX + VEC_BYTES;
    static constexpr uint32_t SEED_MAX = OUT_SUM + VEC_BYTES;
    static constexpr uint32_t V_SCALE = SEED_MAX + VEC_BYTES;
    static constexpr uint32_t LSE = V_SCALE + D_CAPACITY * 2U;
    static constexpr uint32_t RAW_START = LSE + VEC_BYTES;
    static constexpr uint32_t SCALE_NZ = RAW_START + RAW_STAGES * 11776U;
    static constexpr uint32_t LOCAL_DESC = SCALE_NZ + K_SCALE_BYTES;
    static constexpr uint32_t MASK =
        LOCAL_DESC + DESC_SLOTS * Mxfp8Descriptor::GroupWords(GROUP_ROWS, 4U, true) * sizeof(uint64_t);
    static constexpr uint32_t VISIBLE_SLOTS = MASK + MASK_TOKENS * sizeof(int32_t);
    static constexpr uint32_t Q_SCALE_RAW = VISIBLE_SLOTS + MASK_TILES * 32U;
    static constexpr uint32_t Q_SCALE_PACKED = Q_SCALE_RAW + 16U * 32U;
    // Strided LSE writeback uses one 32-byte DMA block per head. Keep
    // its staging separate from both contiguous LSE and the next K-scale DMA.
    // UB capacity budget: LSE_PACKED + R * 32B <= 248 KiB.
    static constexpr uint32_t LSE_PACKED = Q_SCALE_PACKED + R * D_CAPACITY / 32U;

    // DN: K alternates between two 32 KiB A slots. The second shares P's credit.
    // Q remains in L1 and is loaded once per KV tile into the first V slot in B.
    inline static constexpr typename Qk::Buffers qkBuffers{K_SCALE_START,
                                                           SCALE_SLOTS,
                                                           K_SCALE_BYTES,
                                                           KV,
                                                           K_START,
                                                           KV,
                                                           1U,
                                                           KV* D_CAPACITY,
                                                           0U,
                                                           32U * 1024U,
                                                           0U,
                                                           32U * 1024U,
                                                           0U,
                                                           64U * 1024U,
                                                           Q_SCALE_START,
                                                           0U,
                                                           2U,
                                                           SCALE,
                                                           SCALE_FREE};
    inline static constexpr typename Pv::Buffers pvBuffers{
        KV,         32U * 1024U, 32U * 1024U, 0U,      32U * 1024U, 128U,           128U * 1024U, 64U * 1024U, KV,
        P_L1_START, 2U,          Q* KV,       V_START, 2U,          KV* D_CAPACITY, 2U,           1U};

    using BoundQk = typename Qk::template WithBuffers<&qkBuffers>;
    using BoundPv = typename Pv::template WithBuffers<&pvBuffers>;
    using Resource = NpuArch::Arch::Resource<typename Qk::ArchTag>;
    using Output = typename Rescale::ElementO;
    using Tiling = GenericBlockSparseAttn::GenericBlockSparseAttentionTilingData;

    template <class T>
    __aicore__ inline static AscendC::GlobalTensor<T> Global(GM_ADDR address)
    {
        AscendC::GlobalTensor<T> tensor;
        tensor.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(address));
        return tensor;
    }

    __aicore__ inline static bool ValidMetadata(__gm__ const GbsaMetadata::Metadata* meta, const Tiling& t)
    {
        // MXFP8 Union stays on the post-20657 fixed-section metadata path. Match the
        // scheduler signature, including residualBlockMode, isConsistentTopk, the
        // non-causal Union tag, and the quantType=6 hash.
        const uint32_t signature = GbsaFd::CalculateConfigSignature<false, 6U>(&t);
        return meta != nullptr && meta->magic == GbsaMetadata::METADATA_MAGIC &&
               meta->version == GbsaMetadata::METADATA_VERSION &&
               meta->metadataUsedSize == static_cast<int32_t>(GbsaMetadata::METADATA_USED_SIZE) &&
               meta->configSignature == static_cast<int32_t>(signature) && meta->saTotalTaskNum >= 0 &&
               meta->fdScheduleFlags == GbsaMetadata::FD_ACTUAL_BLOCK_PREFIX && meta->fdActiveCoreNum == 0 &&
               meta->combineTaskNum == 0 && meta->fdPartialTaskNum == 0;
    }

public:
    __aicore__ inline void operator()(const Mxfp8Full::KernelParams& params, GM_ADDR exactMask)
    {
        GET_TILING_DATA_WITH_STRUCT(GenericBlockSparseAttn::GenericBlockSparseAttentionTilingData, t, params.tiling);
        const auto* meta = reinterpret_cast<__gm__ const GbsaMetadata::Metadata*>(params.metaData);
        if (!ValidMetadata(meta, t)) {
            return;
        }
        if (t.embeddingSize == 192U) {
            Run<192U>(params, exactMask, t, meta);
        } else {
            Run<256U>(params, exactMask, t, meta);
        }
    }

private:
    static constexpr uint32_t ALL_SLOTS_ACTIVE = 0xffffffffU;

    struct UnionTask {
        uint32_t tokens, heads, kvLength, batch, kvHead, slotStart, tileSpan, halfSlots;
        uint64_t qRow, oHeadStride, oTokenStride, lseRow, lseHeadStride, lseTokenStride;
        uint64_t kvOffset, vScaleOffset;
    };

    __aicore__ inline void ReadSequence(bool tnd, GM_ADDR cu, GM_ADDR used, uint32_t batch, uint32_t capacity,
                                        BatchSeqInfo& seq)
    {
        auto boundaries = Global<int64_t>(cu);
        auto lengths = Global<int32_t>(used);
        if (tnd) {
            ReadBatchSeqInfo<Format::TND>(boundaries, lengths, used != nullptr, batch, seq);
        } else {
            ReadBatchSeqInfo<Format::BSND>(boundaries, lengths, used != nullptr, batch, seq, capacity);
        }
    }

    template <uint32_t Dim>
    __aicore__ inline bool DecodeGroup(const Mxfp8Full::KernelParams& params, const Tiling& t, uint32_t group,
                                       uint32_t kvHead, uint32_t tokenTile, uint32_t headTile, UnionTask& task)
    {
        const uint32_t blockX = t.blockShapeX;
        BatchSeqInfo q{};
        uint32_t batch = 0U;
        for (; batch < t.batch; ++batch) {
            ReadSequence(t.qLayout == 0U, params.cuSeqLengths, params.sequsedQ, batch, t.qSeqCapacity, q);
            const uint32_t groups = (q.actualLen + blockX - 1U) / blockX;
            if (group < groups) {
                break;
            }
            group -= groups;
        }
        if (batch == t.batch) {
            return false;
        }
        const uint32_t slotStart = tokenTile * 8U;
        const uint32_t tileSpan = min(8U, blockX - slotStart);
        const uint32_t token = group * blockX + slotStart;
        if (token >= q.actualLen) {
            return false;
        }
        const uint32_t head = kvHead * t.groupSize + headTile * 16U;
        task.batch = batch;
        task.kvHead = kvHead;
        task.slotStart = slotStart;
        task.tileSpan = tileSpan;
        task.halfSlots = tileSpan / 2U;
        task.tokens = min(tileSpan, q.actualLen - token);
        task.heads = min(16U, t.groupSize - 16U * headTile);
        task.oHeadStride = t.qLayout == 2U ? q.storageLen : 1U;
        task.oTokenStride = t.qLayout == 2U ? 1U : t.numHeads;
        task.lseHeadStride = t.qLayout == 0U ? 1U : q.storageLen;
        task.lseTokenStride = t.qLayout == 0U ? t.numHeads : 1U;
        task.qRow = q.storageStart * t.numHeads + token * task.oTokenStride + head * task.oHeadStride;
        task.lseRow = q.storageStart * t.numHeads + token * task.lseTokenStride + head * task.lseHeadStride;
        if constexpr (Qk::DispatchPolicy::PAGED_CACHE_FLAG) {
            task.kvLength = Global<int32_t>(params.sequsedKv).GetValue(batch);
            task.kvOffset = static_cast<uint64_t>(kvHead) * (t.kvLayout == 3U ? t.blockSize : 1U) * Dim;
            task.vScaleOffset = static_cast<uint64_t>(kvHead) * (t.kvLayout == 3U ? t.blockSize / 64U : 1U) * Dim * 2U;
        } else {
            BatchSeqInfo kv{};
            ReadSequence(t.qLayout == 0U, params.cuSeqLengthsKv, params.sequsedKv, batch, t.kvSeqCapacity, kv);
            task.kvLength = kv.actualLen;
            task.kvOffset = t.kvLayout == 2U ? GetTensorOffset<Format::BNSD>(kv, 0U, kvHead, t.kvHeads, Dim) :
                                               GetTensorOffset<Format::TND>(kv, 0U, kvHead, t.kvHeads, Dim);
            task.vScaleOffset = (static_cast<uint64_t>(batch) * t.kvHeads + kvHead) * Dim * 2U;
        }
        return true;
    }

    template <uint32_t dim>
    __aicore__ inline void Run(const Mxfp8Full::KernelParams& params, GM_ADDR exactMask, const Tiling& t,
                               const __gm__ GbsaMetadata::Metadata* meta)
    {
        using namespace AscendC;
        using NpuArch::Arch::CubePublishBoth;
        using NpuArch::Arch::CubeWaitBoth;
        constexpr bool paged = Qk::DispatchPolicy::PAGED_CACHE_FLAG;
        // The first half of S can alternate only when both outputs and the extra stripe fit in UB.
        constexpr uint32_t outputBytes = R * dim * sizeof(float);
        constexpr uint32_t stagedHead = PV_START + 2U * outputBytes;
        constexpr bool canStageHead = stagedHead + R * (KV / 2U) * sizeof(float) <= P_START;
        const uint32_t blockY = t.blockShapeY;
        const uint32_t groupWords = Mxfp8Descriptor::GroupWords(GROUP_ROWS, blockY, paged);
        constexpr uint32_t pageSize = 128U;
        const uint32_t tokenTiles = (t.blockShapeX + 7U) / 8U;
        const uint32_t headTiles = (t.groupSize + 15U) / 16U;
        const uint32_t subTiles = tokenTiles * headTiles;
        const uint64_t numTasks = static_cast<uint64_t>(meta->saTotalTaskNum) * subTiles;
        const uint64_t kvStride = t.kvLayout != 2U && t.kvLayout != 3U ? static_cast<uint64_t>(t.kvHeads) * dim : dim;
        auto sparseCounts = Global<int32_t>(params.sparseBlockCount);
        auto sparseIndices = Global<int32_t>(params.sparseBlockIdx);
        auto blockTable = Global<int32_t>(params.blockTable);
        auto kScales = Global<uint8_t>(params.kDequantScale);
        uint32_t core = GetBlockIdx();
#ifdef __DAV_VEC__
        core /= GetSubBlockNum();
#endif
        auto desc = Global<uint64_t>(
            params.workspace +
            t.kvOffsetInfoOffset)[static_cast<uint64_t>(core) * Mxfp8Descriptor::WORKSPACE_SLOTS * t.kvOffsetTileWords];
        uint32_t sequence = 0U;
        Resource resource;
        auto p = resource.l1Buf.template GetBufferByByte<uint8_t>(P_L1_START);
#ifdef __DAV_CUBE__
        BoundQk qk(resource, dim, Q, R, GROUP_ROWS);
        BoundPv pv(resource, dim, Q, R, GROUP_ROWS);
        for (uint32_t slot = 0; slot < DESC_SLOTS; ++slot) {
            CubePublishBoth<PIPE_MTE1>(DESC_FREE + slot);
        }
        auto query = Global<uint8_t>(params.q);
        // Token-major Q tiles are streamed into L1; BNSD gathers separate head planes.
        if (t.qLayout != 2U) {
            query.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        }
        auto qScale = Global<uint8_t>(params.qDequantScale);
        auto k = Global<uint8_t>(params.k);
        auto v = Global<uint8_t>(params.v);
        auto matrixLayout = tla::MakeLayout(tla::MakeShape(KV, dim), tla::MakeStride(kvStride, tla::Int<1>{}));
        auto s = tla::MakeTensor(resource.ubBuf.template GetBufferByByte<float>(0U),
                                 tla::MakeLayout<float, NpuArch::layout::RowMajor>(KV, R), NpuArch::Arch::PositionUB{});
        auto lo =
            tla::MakeTensor(resource.ubBuf.template GetBufferByByte<float>(PV_START),
                            tla::MakeLayout<float, NpuArch::layout::RowMajor>(R, dim), NpuArch::Arch::PositionUB{});
#endif
#ifdef __DAV_VEC__
        const float pScale = params.pQuantScale == nullptr ? 16.0f : Global<float>(params.pQuantScale).GetValue(0U);
        // Only the first staging slot is used. The second event is retained for
        // the common output epilogue, which waits for both P credits.
        constexpr typename Softmax::Buffers sb{KV, TILE_SUM, P_START, 0U, 0U, 0U, TILE_DM, TILE_MAX, SEED_MAX};
        constexpr typename Rescale::Buffers rb{
            TILE_SUM, LSE, LSE_PACKED,  P_BYTES, P_START,  OUT_MAX, OUT_SUM, PV_START + outputBytes,
            PV_START, 1U,  outputBytes, TILE_DM, TILE_MAX, V_SCALE};
        using DimKScale = typename KScale::template WithDim<dim>;
        constexpr typename DimKScale::Buffers kb{RAW_START,     SCALE_NZ,       RAW_STAGES,    K_SCALE_START,
                                                 K_SCALE_BYTES, SCALE_SLOTS,    SCALE,         SCALE_FREE,
                                                 Q_SCALE_RAW,   Q_SCALE_PACKED, Q_SCALE_START, Q_SCALE_READY};
        Softmax softmax(resource, dim, R, sb, pScale);
        Rescale rescale(resource, dim, R, rb, pScale);
        DimKScale prepareScale(resource, dim, GROUP_ROWS, kb);
        NpuArch::Epilogue::Block::UBufTileHelper ob{};
        ob.maskStartOffset = LOCAL_DESC;
        ob.kvOffsetUbBufNum = DESC_SLOTS;
        Offsets offsets(resource, ob, KV, GROUP_ROWS, blockY, pageSize, kvStride, t.kStride0, t.vStride0,
                        t.kScaleStride0, dim);
        auto gMask = Global<int32_t>(exactMask);
        auto ubMask = resource.ubBuf.template GetBufferByByte<int32_t>(MASK);
        auto ubVisible = resource.ubBuf.template GetBufferByByte<uint32_t>(VISIBLE_SLOTS);
        auto output = Global<Output>(params.o);
        auto lse = Global<float>(params.softmaxLse);
        const bool outputLse = t.returnSoftmaxLse != 0U;
        SetFlag<HardEvent::MTE3_S>(EVENT_ID5);
        SetFlag<HardEvent::MTE3_S>(EVENT_ID6);
        SetFlag<HardEvent::V_MTE2>(MASK_EVENT);
        CrossCoreSetFlag<4, PIPE_V>(PV_OUT);
        // sequsedQ leaves storage padding outside the metadata Union group space.
        if (params.sequsedQ != nullptr) {
            const uint32_t vecCore = GetBlockIdx();
            const uint32_t vecCoreNum = GetBlockNum() * GetSubBlockNum();
            uint32_t paddingTask = 0U;
            for (uint32_t batch = 0U; batch < t.batch; ++batch) {
                BatchSeqInfo q{};
                ReadSequence(t.qLayout == 0U, params.cuSeqLengths, params.sequsedQ, batch, t.qSeqCapacity, q);
                const uint64_t oHeadStride = t.qLayout == 2U ? q.storageLen : 1U;
                const uint64_t oTokenStride = t.qLayout == 2U ? 1U : t.numHeads;
                const uint64_t lseHeadStride = t.qLayout == 0U ? 1U : q.storageLen;
                const uint64_t lseTokenStride = t.qLayout == 0U ? t.numHeads : 1U;
                for (uint32_t token = q.actualLen; token < q.storageLen; ++token) {
                    for (uint32_t kvHead = 0U; kvHead < t.kvHeads; ++kvHead) {
                        for (uint32_t headTile = 0U; headTile < headTiles; ++headTile, ++paddingTask) {
                            if (paddingTask % vecCoreNum != vecCore) {
                                continue;
                            }
                            const uint32_t head = kvHead * t.groupSize + headTile * 16U;
                            const uint32_t heads = min(16U, t.groupSize - 16U * headTile);
                            const uint64_t qRow =
                                q.storageStart * t.numHeads + token * oTokenStride + head * oHeadStride;
                            const uint64_t lseRow =
                                q.storageStart * t.numHeads + token * lseTokenStride + head * lseHeadStride;
                            rescale.StoreEmpty(output[qRow * dim], outputLse ? lse[lseRow] : lse, heads, outputLse,
                                               static_cast<uint32_t>(oHeadStride),
                                               static_cast<uint32_t>(lseHeadStride));
                        }
                    }
                }
            }
        }
#endif
#ifdef __DAV_VEC__
        uint64_t prefetchedId = numTasks;
        UnionTask nextTask{};
        uint32_t nextCount = 0U, nextTokens = 0U;
        const auto prepareFrom = [&](const GlobalTensor<uint8_t>& source, const GlobalTensor<int32_t>& ids,
                                     const GlobalTensor<int32_t>& pages, uint32_t length, uint32_t count,
                                     uint32_t begin, uint32_t tokens, uint32_t seq) __aicore__ {
            const uint32_t slot = seq % DESC_SLOTS;
            // Only the descriptor DMA overwrites the Cube-owned GM slot.
            // Keep its credit on MTE3 so Scalar can prepare local records concurrently.
            CrossCoreWaitFlag<4, PIPE_MTE3>(DESC_FREE + slot);
            prepareScale.BeginTile(source, seq, blockY, paged ? pageSize : length, kvStride);
            offsets(desc[static_cast<uint64_t>(slot) * t.kvOffsetTileWords], ids.GetPhyAddr(), pages.GetPhyAddr(),
                    begin / KV, tokens, count, length / blockY, prepareScale);
            CrossCoreSetFlag<4, PIPE_MTE3>(DESC + slot);
        };
#endif
        for (uint64_t id = core; id < numTasks; id += GetBlockNum()) {
            const uint32_t groupTask = id / subTiles;
            const uint32_t subTile = id % subTiles;
            const uint32_t group = groupTask / t.kvHeads;
            UnionTask task{};
#ifdef __DAV_VEC__
            if (prefetchedId == id) {
                task = nextTask;
            } else
#endif
                if (!DecodeGroup<dim>(params, t, group, groupTask % t.kvHeads, subTile / headTiles, subTile % headTiles,
                                      task)) {
                continue;
            }
            // Half the token tile belongs to each AIV. Their rows must start and end on a Cube N block.
            // A strided LSE store normalizes one token at a time from aligned UB statistics.
            const bool contiguousLse =
                !t.returnSoftmaxLse || (task.lseHeadStride == 1U && task.lseTokenStride == task.heads);
            const bool contiguousRows = contiguousLse && task.tokens == task.tileSpan && task.oHeadStride == 1U &&
                                        task.oTokenStride == task.heads && (task.halfSlots * task.heads) % 16U == 0U;
            const uint32_t groupSize = contiguousRows ? task.heads : 16U;
            const uint32_t rows = task.tileSpan * groupSize;
            const uint64_t sparseRow = static_cast<uint64_t>(task.kvHead) * t.qBlockNum + group;
            const uint32_t kvLen = task.kvLength;
            auto indices = sparseIndices[sparseRow * t.topK];
            const uint32_t count =
#ifdef __DAV_VEC__
                prefetchedId == id ? nextCount :
#endif
                                     sparseCounts.GetValue(sparseRow);
            auto pageTable = blockTable[static_cast<uint64_t>(task.batch) * t.maxBlocksPerBatch];
            auto gKScale = kScales[task.kvOffset / 32U];
#ifdef __DAV_CUBE__
            auto key = tla::MakeTensor(k[task.kvOffset], matrixLayout, NpuArch::Arch::PositionGM{});
            auto value = tla::MakeTensor(v[task.kvOffset], matrixLayout, NpuArch::Arch::PositionGM{});
#endif
#ifdef __DAV_CUBE__
            const auto score = [&](const GlobalTensor<uint64_t>& descriptor, uint32_t tokens, uint32_t seq,
                                   bool protect) __aicore__ {
                if constexpr (canStageHead) {
                    if (tokens == KV) {
                        qk.template ComputeSplitScore<SCORE_CONSUMED>(key, gKScale, descriptor, groupWords, s, seq,
                                                                      stagedHead / sizeof(float), protect);
                        return;
                    }
                }
                if (protect) {
                    CubeWaitBoth<PIPE_FIX>(SCORE_CONSUMED);
                }
                qk(key, gKScale, descriptor, groupWords, tokens, s, seq);
            };
#endif
            uint32_t kvTokens = 0U;
#ifdef __DAV_VEC__
            if (prefetchedId == id) {
                kvTokens = nextTokens;
            } else
#endif
                if (kvLen != 0U) {
                CalcSparseKvSize<false>(indices, count, 0U, count, blockY, kvLen, kvTokens);
            }
#ifdef __DAV_VEC__
            const uint32_t localFirstSlot = GetSubBlockIdx() * task.halfSlots;
            const uint32_t maskFirstSlot = task.slotStart + localFirstSlot;
            const uint32_t localSlots = ((1U << task.halfSlots) - 1U) << maskFirstSlot;
            const uint32_t rowBase = localFirstSlot * groupSize;
            const uint32_t slotCount =
                task.tokens > localFirstSlot ? min(task.halfSlots, task.tokens - localFirstSlot) : 0U;
            auto dst = output[task.qRow * dim];
            auto dstLse = outputLse ? lse[task.lseRow] : lse;
#endif
            if (kvTokens == 0U) {
#ifdef __DAV_VEC__
                for (uint32_t slot = 0U; slot < slotCount; ++slot) {
                    const uint32_t tokenInTile = localFirstSlot + slot;
                    rescale.StoreEmpty(dst[tokenInTile * task.oTokenStride * dim],
                                       outputLse ? dstLse[tokenInTile * task.lseTokenStride] : dstLse, task.heads,
                                       outputLse, task.oHeadStride, task.lseHeadStride);
                }
                softmax.InvalidatePadding();
#endif
                continue;
            }
#ifdef __DAV_CUBE__
            if (contiguousRows) {
                auto qLayout = tla::MakeLayout(tla::MakeShape(rows, dim), tla::MakeStride(dim, tla::Int<1>{}));
                auto q = tla::MakeTensor(query[task.qRow * dim], qLayout, NpuArch::Arch::PositionGM{});
                qk.LoadQuery(q, qScale[task.qRow * dim / 32U], rows);
            } else {
                CubeWaitBoth<PIPE_MTE1>(Q_SCALE_READY);
                qk.LoadUnionQueryStrided(query[task.qRow * dim], task.tokens, task.heads, task.oTokenStride,
                                         task.oHeadStride, rows);
            }
#endif
#ifdef __DAV_VEC__
            if (!contiguousRows) {
                prepareScale.PrepareQueryScale(params.qDequantScale, task.qRow, task.oTokenStride, task.oHeadStride,
                                               task.tokens, task.heads, task.halfSlots, GetSubBlockIdx());
            }
            softmax.InitTask(rows / 2U, t.scaleValue);
            rescale.BeginTask(rows / 2U, false);
            const uint32_t firstPage = paged ? pageTable.GetValue(0U) : 0U;
            rescale.SetValueScale(Global<uint8_t>(
                params.vDequantScale)[static_cast<uint64_t>(firstPage) * t.vScaleStride0 + task.vScaleOffset]);

            const auto prepare = [&](uint32_t begin, uint32_t seq) __aicore__ {
                prepareFrom(gKScale, indices, pageTable, kvLen, count, begin, min(KV, kvTokens - begin), seq);
            };
            if (prefetchedId != id) {
                prepare(0U, sequence);
            }
            if (kvTokens > KV) {
                prepare(KV, sequence + 1U);
            }
            const uint64_t groupMaskOffset = sparseRow * t.topK * blockY;
            const auto prefetchMask = [&](uint32_t begin, uint32_t tokens, bool classify) __aicore__ {
                WaitFlag<HardEvent::V_MTE2>(MASK_EVENT);
                DataCopyExtParams copy{1U, tokens * static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U};
                DataCopyPadExtParams<int32_t> pad{};
                DataCopyPad(ubMask, gMask[groupMaskOffset + begin], copy, pad);
                SetFlag<HardEvent::MTE2_V>(MASK_EVENT);
                WaitFlag<HardEvent::MTE2_V>(MASK_EVENT);
                if (classify) {
                    softmax.CollectVisibleSlots(ubVisible, ubMask, maskFirstSlot, task.halfSlots, tokens / KV);
                    SetFlag<HardEvent::V_S>(MASK_EVENT);
                }
            };
            // An all-present first tile keeps the normal path for this query group.
            bool classify = kvTokens >= KV;
            bool trackEmpty = false;
            prefetchMask(0U, min(MASK_TOKENS, kvTokens), classify);
            uint32_t previousVisibleSlots = ALL_SLOTS_ACTIVE;
            const auto consume = [&](uint32_t tileSequence, uint32_t tileVisibleSlots) __aicore__ {
                CrossCoreWaitFlag<4, PIPE_V>(PV_OUT);
                rescale.ConsumeActiveUnionTile(tileSequence % DESC_SLOTS, rows / 2U, tileVisibleSlots, maskFirstSlot,
                                               task.halfSlots, groupSize);
                CrossCoreSetFlag<4, PIPE_V>(PV_OUT);
            };
#endif
            for (uint32_t begin = 0U; begin < kvTokens; begin += KV, ++sequence) {
                const uint32_t tokens = min(KV, kvTokens - begin);
                const uint32_t slot = sequence % DESC_SLOTS;
#ifdef __DAV_CUBE__
                auto tileDesc = desc[static_cast<uint64_t>(slot) * t.kvOffsetTileWords];
                if (begin == 0U) {
                    CubeWaitBoth<PIPE_S>(DESC + slot);
                    qk.LoadKey(key, gKScale, tileDesc, groupWords, tokens, sequence);
                    score(tileDesc, tokens, sequence, false);
                    CubePublishBoth<PIPE_FIX>(slot == 0U ? SCORE : 9U);
                }
                if (begin == 0U) {
                    pv.LoadValue(value, tileDesc, groupWords, tokens, sequence);
                    // The V gather is the last reader of this descriptor.
                    CubePublishBoth<PIPE_MTE2>(DESC_FREE + slot);
                }
                if (begin + KV < kvTokens) {
                    const uint32_t next = sequence + 1U;
                    const uint32_t nextTokens = min(KV, kvTokens - begin - KV);
                    const uint32_t nextSlot = next % DESC_SLOTS;
                    auto nextDesc = desc[static_cast<uint64_t>(nextSlot) * t.kvOffsetTileWords];
                    CubeWaitBoth<PIPE_S>(DESC + nextSlot);
                    qk.LoadKey(key, gKScale, nextDesc, groupWords, nextTokens, next);
                    // Protect the single S region on FIX. Matrix results can wait in L0C.
                    score(nextDesc, nextTokens, next, true);
                    CubePublishBoth<PIPE_FIX>(nextSlot == 0U ? SCORE : 9U);
                    pv.LoadValue(value, nextDesc, groupWords, nextTokens, next);
                    CubePublishBoth<PIPE_MTE2>(DESC_FREE + nextSlot);
                }
                CubeWaitBoth<PIPE_MTE1>(PROB + slot);
                // Transposed FP8 P in L1 is grouped by 32 queries on each AIV.
                const uint32_t pvRows = (rows + 63U) / 64U * 64U;
                pv(value, tileDesc, groupWords, tokens, sequence, pvRows, lo, PV_OUT);
                CubePublishBoth<PIPE_FIX>(PV_OUT);
#endif
#ifdef __DAV_VEC__
                // Gather the next KScale in its own raw slot while the current
                // tile consumes its packed L1 scale.
                if (begin == 0U) {
                    prepareScale.PrepareTile(tokens, GetSubBlockIdx(), blockY, sequence);
                }
                if (begin + KV < kvTokens) {
                    prepareScale.PrepareTile(min(KV, kvTokens - begin - KV), GetSubBlockIdx(), blockY, sequence + 1U);
                }
                const uint32_t statsSlot = slot;

                const uint32_t maskOffset = begin % MASK_TOKENS;
                const bool lastMask = maskOffset + KV == MASK_TOKENS;
                uint32_t visibleSlots = ALL_SLOTS_ACTIVE;
                if (classify) {
                    if (maskOffset == 0U)
                        WaitFlag<HardEvent::V_S>(MASK_EVENT);
                    const uint32_t active = ubVisible.GetValue(maskOffset / KV * 8U);
                    if (active != localSlots) {
                        visibleSlots = active;
                    }
                    if (begin == 0U) {
                        trackEmpty = active != localSlots;
                    }
                }
                CrossCoreWaitFlag<4, PIPE_V>(slot == 0U ? SCORE : 9U);
                __ubuf__ float* scoreHead = nullptr;
                if constexpr (canStageHead) {
                    if (tokens == KV && (sequence & 1U)) {
                        auto head = resource.ubBuf.template GetBufferByByte<float>(stagedHead);
                        scoreHead = reinterpret_cast<__ubuf__ float*>(head.GetPhyAddr());
                    }
                }
                softmax.template operator()<canStageHead>(
                    0U, 0U, statsSlot, tokens, p[slot * Q * KV], rowBase, rows, begin == 0U,
                    reinterpret_cast<__ubuf__ int32_t*>(ubMask.GetPhyAddr()) + maskOffset, maskFirstSlot,
                    task.halfSlots, groupSize, visibleSlots, previousVisibleSlots, scoreHead);
                if (begin + KV < kvTokens) {
                    CrossCoreSetFlag<4, PIPE_V>(SCORE_CONSUMED);
                }
                if (lastMask || begin + KV >= kvTokens)
                    SetFlag<HardEvent::V_MTE2>(MASK_EVENT);
                CrossCoreSetFlag<4, PIPE_MTE3>(PROB + slot);
                if (begin + KV < kvTokens) {
                    if (begin + 2U * KV < kvTokens) {
                        prepare(begin + 2U * KV, sequence + 2U);
                    }
                    const uint32_t nextTokens = min(KV, kvTokens - begin - KV);
                    classify = trackEmpty && nextTokens == KV;
                    if (lastMask)
                        prefetchMask(begin + KV, min(MASK_TOKENS, kvTokens - begin - KV), classify);
                }
                // Start this tile's PV before consuming the preceding LO.
                // Fixpipe waits for us to return the shared LO credit.
                if (begin != 0U) {
                    consume(sequence - 1U, previousVisibleSlots);
                }
                previousVisibleSlots = visibleSlots;
#endif
            }
#ifdef __DAV_VEC__
            // The current PV no longer reads this descriptor slot. Prepare the next group's
            // first tile before draining PV and storing O. Empty groups publish no credits.
            const uint64_t nextId = id + GetBlockNum();
            if (nextId < numTasks) {
                const uint32_t nextGroupTask = nextId / subTiles;
                const uint32_t nextSubTile = nextId % subTiles;
                const uint32_t nextGroup = nextGroupTask / t.kvHeads;
                if (DecodeGroup<dim>(params, t, nextGroup, nextGroupTask % t.kvHeads, nextSubTile / headTiles,
                                     nextSubTile % headTiles, nextTask)) {
                    const uint64_t row = static_cast<uint64_t>(nextTask.kvHead) * t.qBlockNum + nextGroup;
                    nextCount = sparseCounts.GetValue(row);
                    auto nextIds = sparseIndices[row * t.topK];
                    nextTokens = 0U;
                    if (nextTask.kvLength != 0U) {
                        CalcSparseKvSize<false>(nextIds, nextCount, 0U, nextCount, blockY, nextTask.kvLength,
                                                nextTokens);
                    }
                    if (nextTokens != 0U) {
                        prepareFrom(kScales[nextTask.kvOffset / 32U], nextIds,
                                    blockTable[static_cast<uint64_t>(nextTask.batch) * t.maxBlocksPerBatch],
                                    nextTask.kvLength, nextCount, 0U, min(KV, nextTokens), sequence);
                        prefetchedId = nextId;
                    }
                }
            }
            consume(sequence - 1U, previousVisibleSlots);
            if (contiguousRows) {
                rescale.Store(dst[rowBase * dim], outputLse ? dstLse[rowBase] : dstLse, rows / 2U, outputLse, 1U, 1U);
            } else {
                for (uint32_t slot = 0U; slot < slotCount; ++slot) {
                    const uint32_t tokenInTile = localFirstSlot + slot;
                    rescale.StoreUnionToken(dst[tokenInTile * task.oTokenStride * dim],
                                            outputLse ? dstLse[tokenInTile * task.lseTokenStride] : dstLse,
                                            slot * groupSize, task.heads, outputLse, task.oHeadStride,
                                            task.lseHeadStride);
                }
            }
#endif
        }
#ifdef __DAV_CUBE__
        CubeWaitBoth<PIPE_FIX>(PV_OUT);
        qk.FreeEventID();
        pv.FreeEventID();
#endif
#ifdef __DAV_VEC__
        for (uint32_t slot = 0; slot < DESC_SLOTS; ++slot) {
            CrossCoreWaitFlag<4, PIPE_MTE3>(DESC_FREE + slot);
        }
        WaitFlag<HardEvent::V_MTE2>(MASK_EVENT);
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID5);
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID6);
#endif
        PipeBarrier<PIPE_ALL>();
    }
};

} // namespace GbsaKernelArch35
#endif
