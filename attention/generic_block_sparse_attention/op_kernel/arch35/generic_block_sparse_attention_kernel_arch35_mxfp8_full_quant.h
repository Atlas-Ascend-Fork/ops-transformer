/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GENERIC_BLOCK_SPARSE_ATTENTION_KERNEL_ARCH35_MXFP8_FULL_QUANT_H
#define GENERIC_BLOCK_SPARSE_ATTENTION_KERNEL_ARCH35_MXFP8_FULL_QUANT_H

#include "kernel_utils.hpp"
#include "../generic_block_sparse_attention_fd_utils.h"
#include "../gbsa_unified_section_utils.hpp"
#include "gbsa_layout_utils.hpp"
#include "../gbsa_sparse_kv_geometry.hpp"
#include "gbsa_fd_combine_arch35.h"

#include "../tla/gbsa_tla_tensor.hpp"

namespace GbsaKernelArch35 {

template <class BlockMmadQK, class BlockMmadPV, class EpilogueOnlineSoftmax, class EpilogueRescaleO,
          class EpiloguePrepareOffsets, class EpiloguePrepareKScale, Format QFormat, Format KvFormat,
          bool HasResidualBlock, bool OutputLse, uint32_t HeadDim, uint32_t QueryCapacity = 32U,
          bool StridedPages = false>
class GbsaMxfp8FullTileKernelArch35 {
private:
    // Overall allocation and cross-component aliasing belong to the Kernel.
    static constexpr uint32_t SHARED_L0B_EVENT_BASE = 2U;
    static constexpr uint32_t QUANT_TYPE = 6U;
    static constexpr uint32_t PRE_LAUNCH = 2U;
    static constexpr uint32_t DESCRIPTOR_PRE_LAUNCH = 2U;
    static constexpr uint32_t KSCALE_STAGES = 2U;
    static constexpr uint32_t P_STAGES = PRE_LAUNCH + 1U;
    static constexpr uint32_t STATS_STAGES = PRE_LAUNCH + 2U;
    static constexpr uint32_t DESCRIPTOR_STAGES = PRE_LAUNCH + DESCRIPTOR_PRE_LAUNCH + 1U;
    // Keep the host workspace contract; only DESCRIPTOR_STAGES slots are active.
    static constexpr uint32_t DESCRIPTOR_WORKSPACE_SLOTS = Mxfp8Descriptor::WORKSPACE_SLOTS;

    // Mode 4 maps each AIV's local flag to id / id+16 on the paired AIC.
    // S and PV flags are bidirectional mailboxes: AIV seeds free, AIC publishes
    // ready after FIX, AIV returns free after V. Descriptor and P mailboxes start
    // free on AIV; AIV publishes ready and PV returns free after its L1 loads.
    // KScale ready/free mailboxes identify two descriptor pairs in a full KV tile.
    enum class Flag : uint32_t {
        S0 = 0U,
        S1 = 1U,
        DESCRIPTOR_BASE = 2U,  // 2..6
        P_BASE = 7U,           // 7..9
        PV = 10U,              // 10..11
        KSCALE_BASE = 12U,     // 12..13
        KSCALE_FREE_BASE = 14U // 14..15
    };

    struct TaskInfo {
        uint32_t batch;
        uint32_t kvHead;
        uint32_t qStorageToken;
        uint32_t baseTask;
        uint32_t qTokenInBatch;
        uint32_t explicitBlocks;
        uint32_t residualBlock;
        uint32_t kvTokens;
        uint32_t tileCount;
        uint64_t vScaleOffset;
        uint32_t vScalePairs;
        uint64_t qByteOffset;
        uint64_t kvByteOffset;
        uint64_t outputOffset;
        uint64_t lseOffset;
        uint64_t sparseOffset;
    };

    struct CubeLayout {
        static constexpr uint32_t QUERY_TILE = QueryCapacity, R = QueryCapacity / 2U, QUERY_ROWS = QueryCapacity;
        static constexpr uint32_t HEAD_CAPACITY = 256, KV_ROWS = QueryCapacity == 64U ? 256U : 512U, K_ROWS = KV_ROWS;
        static constexpr uint32_t Q_SLOTS = 1, K_SLOTS = 1, V_SLOTS = 2, P_SLOTS = 3, KSCALE_SLOTS = 3;
        static constexpr uint32_t Q_OFFSET = 0, Q_SLOT_BYTES = QUERY_TILE * HEAD_CAPACITY;
        static constexpr uint32_t K_OFFSET = Q_OFFSET + Q_SLOT_BYTES, K_SLOT_BYTES = KV_ROWS * HEAD_CAPACITY;
        static constexpr uint32_t P_OFFSET = K_OFFSET + K_SLOTS * K_SLOT_BYTES, P_SLOT_BYTES = QUERY_ROWS * KV_ROWS;
        static constexpr uint32_t V_OFFSET = P_OFFSET + P_SLOTS * P_SLOT_BYTES, V_SLOT_BYTES = KV_ROWS * HEAD_CAPACITY;
        static constexpr uint32_t QSCALE_OFFSET = V_OFFSET + V_SLOTS * V_SLOT_BYTES,
                                  QSCALE_SLOT_BYTES = QUERY_TILE * HEAD_CAPACITY / 32U;
        static constexpr uint32_t KSCALE_OFFSET = QSCALE_OFFSET + QSCALE_SLOT_BYTES,
                                  KSCALE_SLOT_BYTES = KV_ROWS * (HEAD_CAPACITY / 32U);
        static constexpr uint32_t TOTAL_BYTES = KSCALE_OFFSET + KSCALE_SLOTS * KSCALE_SLOT_BYTES;
        static constexpr uint32_t QK_A_OFFSET = 0, QK_A_SLOT_BYTES = 16 * 1024;
        static constexpr uint32_t PV_A_OFFSET = 32 * 1024, PV_A_SLOT_BYTES = 16 * 1024;
        // QK and PV share the physical B slots and M_MTE1 events 2/3.
        static constexpr uint32_t QK_B_OFFSET = 0, QK_B_SLOT_BYTES = 32 * 1024;
        static constexpr uint32_t PV_B_OFFSET = 0, PV_B_SLOT_BYTES = 32 * 1024;
        static constexpr uint32_t QK_C_OFFSET = 0, QK_C_SLOT_BYTES = 64 * 1024;
        static constexpr uint32_t PV_C_OFFSET = 128 * 1024, PV_C_SLOT_BYTES = 64 * 1024;
        static constexpr uint32_t QK_COLUMNS = 128, PV_REDUCTION = 256, PV_COLUMNS = 128;
    };
    using L1Rescale = typename EpilogueRescaleO::template ForSections<true>;
    struct Ub {
        static constexpr uint32_t R = QueryCapacity / 2U, KV = CubeLayout::KV_ROWS;
        static constexpr uint32_t STATS_SLOTS = 4, VECTOR_BYTES = 256, RAW_STAGES = 3;
        static constexpr uint32_t S_OFFSET = 0, S_SLOT_BYTES = R * KV * sizeof(float);
        static constexpr uint32_t PV_OFFSET = S_OFFSET + 2 * S_SLOT_BYTES, PV_SLOTS = 2;
        static constexpr uint32_t PV_SLOT_BYTES = R * 256 * sizeof(float);
        static constexpr uint32_t O_OFFSET = PV_OFFSET + PV_SLOTS * PV_SLOT_BYTES;
        static constexpr uint32_t P_OFFSET = O_OFFSET + R * 256 * sizeof(float), P_SLOT_BYTES = R * KV;
        static constexpr uint32_t TILE_G_OFFSET = P_OFFSET + 2 * P_SLOT_BYTES;
        static constexpr uint32_t TILE_DM_OFFSET = TILE_G_OFFSET + STATS_SLOTS * VECTOR_BYTES;
        static constexpr uint32_t LOCAL_ROW_SUM_OFFSET = TILE_DM_OFFSET + STATS_SLOTS * VECTOR_BYTES;
        static constexpr uint32_t OUT_G_OFFSET = LOCAL_ROW_SUM_OFFSET + STATS_SLOTS * VECTOR_BYTES;
        static constexpr uint32_t OUT_L_OFFSET = OUT_G_OFFSET + VECTOR_BYTES;
        static constexpr uint32_t TILE_MAX_OFFSET = OUT_L_OFFSET + VECTOR_BYTES;
        static constexpr uint32_t VSCALE_OFFSET = TILE_MAX_OFFSET + VECTOR_BYTES, VSCALE_BYTES = 512;
        static constexpr uint32_t LSE_OFFSET = VSCALE_OFFSET + VSCALE_BYTES;
        static constexpr uint32_t LSE_PACKED_OFFSET = LSE_OFFSET + VECTOR_BYTES;
        static constexpr uint32_t DESC_OFFSET = LSE_PACKED_OFFSET + R * 32;
        static constexpr uint32_t KSCALE_OUTPUT_OFFSET = DESC_OFFSET + RAW_STAGES * 256 * 32;
        static constexpr uint32_t KSCALE_OUTPUT_BYTES = 256 * 8;
        static constexpr uint32_t LOCAL_DESC_OFFSET = KSCALE_OUTPUT_OFFSET + KSCALE_OUTPUT_BYTES;
        static constexpr uint32_t PARTIAL_STAGES = L1Rescale::PARTIAL_STAGES;
        static constexpr uint32_t PARTIAL_O_OFFSET = LOCAL_DESC_OFFSET + 2U * 4160U;
        static constexpr uint32_t PARTIAL_O_SLOT_BYTES = R * CubeLayout::HEAD_CAPACITY * sizeof(float);
        static constexpr uint32_t PARTIAL_STATS_OFFSET = PARTIAL_O_OFFSET + PARTIAL_STAGES * PARTIAL_O_SLOT_BYTES;
        static constexpr uint32_t PARTIAL_STATS_SLOT_BYTES = VECTOR_BYTES;
        static constexpr uint32_t PARTIAL_LSE_EXTRA_OFFSET =
            PARTIAL_STATS_OFFSET + PARTIAL_STAGES * PARTIAL_STATS_SLOT_BYTES;
        static constexpr uint32_t PARTIAL_LSE_PACKED_EXTRA_OFFSET =
            PARTIAL_LSE_EXTRA_OFFSET + (PARTIAL_STAGES - 1U) * VECTOR_BYTES;
        static constexpr uint32_t TOTAL_BYTES = PARTIAL_LSE_PACKED_EXTRA_OFFSET + (PARTIAL_STAGES - 1U) * R * 32U;
        // Output conversion borrows P only after both MTE3 readers release it.
        static constexpr uint32_t OUTPUT_SCRATCH_OFFSET = P_OFFSET, OUTPUT_SCRATCH_BYTES = 2 * P_SLOT_BYTES;
    };

    inline static constexpr typename BlockMmadQK::Buffers qkBuffers{CubeLayout::KSCALE_OFFSET,
                                                                    CubeLayout::KSCALE_SLOTS,
                                                                    CubeLayout::KSCALE_SLOT_BYTES,
                                                                    CubeLayout::KV_ROWS,
                                                                    CubeLayout::K_OFFSET,
                                                                    CubeLayout::K_ROWS,
                                                                    CubeLayout::K_SLOTS,
                                                                    CubeLayout::K_SLOT_BYTES,
                                                                    CubeLayout::QK_A_OFFSET,
                                                                    CubeLayout::QK_A_SLOT_BYTES,
                                                                    CubeLayout::QK_B_OFFSET,
                                                                    CubeLayout::QK_B_SLOT_BYTES,
                                                                    CubeLayout::QK_C_OFFSET,
                                                                    CubeLayout::QK_C_SLOT_BYTES,
                                                                    CubeLayout::QSCALE_OFFSET,
                                                                    CubeLayout::Q_OFFSET,
                                                                    SHARED_L0B_EVENT_BASE,
                                                                    static_cast<uint32_t>(Flag::KSCALE_BASE),
                                                                    static_cast<uint32_t>(Flag::KSCALE_FREE_BASE)};
    inline static constexpr typename BlockMmadPV::Buffers pvBuffers{
        CubeLayout::KV_ROWS,         CubeLayout::PV_A_OFFSET, CubeLayout::PV_A_SLOT_BYTES, CubeLayout::PV_B_OFFSET,
        CubeLayout::PV_B_SLOT_BYTES, CubeLayout::PV_COLUMNS,  CubeLayout::PV_C_OFFSET,     CubeLayout::PV_C_SLOT_BYTES,
        CubeLayout::PV_REDUCTION,    CubeLayout::P_OFFSET,    CubeLayout::P_SLOTS,         CubeLayout::P_SLOT_BYTES,
        CubeLayout::V_OFFSET,        CubeLayout::V_SLOTS,     CubeLayout::V_SLOT_BYTES,    SHARED_L0B_EVENT_BASE};
    using BoundQK = typename BlockMmadQK::template WithBuffers<&qkBuffers>;
    using BoundPV = typename BlockMmadPV::template WithBuffers<&pvBuffers>;

    struct Descriptor {
        uint32_t ROWS, GROUPS, LOCAL_DESC_SLOTS;
        __aicore__ explicit Descriptor(uint32_t d)
            : ROWS(Mxfp8Descriptor::Rows(d, BlockMmadQK::DispatchPolicy::PAGED_CACHE_FLAG, CubeLayout::KV_ROWS)),
              GROUPS(CubeLayout::KV_ROWS / ROWS),
              LOCAL_DESC_SLOTS(GROUPS / 2U)
        {}
    };

public:
    using ArchTag = typename BlockMmadQK::ArchTag;
    using Resource = NpuArch::Arch::Resource<ArchTag>;
    // FP8 storage and descriptor offsets use one byte per logical element.
    using ElementStorage = typename BlockMmadQK::ElementStorage;
    using ElementQ = typename BlockMmadQK::ElementA;
    using ElementK = typename BlockMmadQK::ElementB;
    using ElementS = typename BlockMmadQK::ElementC;
    using ElementP = typename BlockMmadPV::ElementA;
    using ElementV = typename BlockMmadPV::ElementB;
    using ElementOTmp = typename BlockMmadPV::ElementC;
    using ElementO = typename EpilogueRescaleO::ElementO;
    using ElementLse = typename EpilogueRescaleO::ElementLse;
    uint32_t VecRows, QueryTile, KV;
    static constexpr bool IsPaged = BlockMmadQK::DispatchPolicy::PAGED_CACHE_FLAG;
    static constexpr uint32_t QUERY_TILE = CubeLayout::QUERY_TILE;
    Ub ub;
    CubeLayout l1;
    Descriptor descriptor;
    __aicore__ GbsaMxfp8FullTileKernelArch35()
        : VecRows(Ub::R),
          QueryTile(QUERY_TILE),
          KV(CubeLayout::KV_ROWS),
          descriptor(HeadDim)
    {}

    __aicore__ inline void operator()(const Mxfp8Full::KernelParams& params)
    {
        GET_TILING_DATA_WITH_STRUCT(GenericBlockSparseAttn::GenericBlockSparseAttentionTilingData, tiling,
                                    params.tiling);
        const auto* meta = reinterpret_cast<__gm__ const GbsaMetadata::Metadata*>(params.metaData);
        isCausal_ = tiling.maskType != 0U;
        const bool validMetadata =
            isCausal_ ? GbsaFd::ValidateMetadata<true, QUANT_TYPE>(meta, &tiling, AscendC::GetBlockNum()) :
                        GbsaFd::ValidateMetadata<false, QUANT_TYPE>(meta, &tiling, AscendC::GetBlockNum());
        if (!validMetadata || tiling.embeddingSize != HeadDim || tiling.groupSize == 0U ||
            QueryTile != CubeLayout::QUERY_TILE || tiling.blockShapeX != 1U || tiling.baseTileInfo.kvBaseTile != KV ||
            tiling.groupSize > QueryTile || tiling.baseTileInfo.qBaseTile != QueryTile) {
            return;
        }
        if constexpr (!HasResidualBlock) {
            // This metadata range covers all actual queries. With no implicit
            // residual block, an empty range makes every output (including
            // seqused storage padding) zero, independently of either layout.
            if (meta->maxSparseCount == 0 && meta->packedCountRangeTag == GbsaMetadata::PACKED_COUNT_RANGE_TAG) {
#ifdef __DAV_VEC__
                StoreEmptyTensor(params, tiling);
#endif
                return;
            }
        }
#ifdef __DAV_VEC__
        if (params.sequsedQ != nullptr &&
            static_cast<uint64_t>(meta->saTotalTaskNum) < tiling.totalQTokens * tiling.kvHeads) {
            ClearStoragePadding(params, tiling);
        }
#endif
        if (meta->saTotalTaskNum != 0) {
            RunUnifiedSections(params, tiling, meta);
        }
    }

private:
    using Tiling = GenericBlockSparseAttn::GenericBlockSparseAttentionTilingData;
#ifdef __DAV_VEC__
    static constexpr uint32_t CLEAR_BYTES = 16384U;

    template <class T>
    __aicore__ inline void ClearSlices(AscendC::GlobalTensor<T> dst, AscendC::LocalTensor<T> fill, uint64_t length,
                                       uint64_t stride, uint32_t slices)
    {
        constexpr uint32_t perCopy = CLEAR_BYTES / sizeof(T);
        const uint64_t copies = (length + perCopy - 1U) / perCopy;
        const uint32_t cores = AscendC::GetBlockNum() * AscendC::GetSubBlockNum();
        for (uint64_t i = AscendC::GetBlockIdx(); i < copies * slices; i += cores) {
            const uint64_t offset = (i % copies) * perCopy;
            const uint32_t count = static_cast<uint32_t>(min(length - offset, static_cast<uint64_t>(perCopy)));
            AscendC::DataCopyExtParams copy{1U, count * static_cast<uint32_t>(sizeof(T)), 0, 0, 0};
            AscendC::DataCopyPad(dst[(i / copies) * stride + offset], fill, copy);
        }
    }

    __aicore__ inline void InitEmptyBuffers(AscendC::LocalTensor<ElementO> zeros, AscendC::LocalTensor<float> emptyLse)
    {
        AscendC::Duplicate(zeros, static_cast<ElementO>(0), CLEAR_BYTES / sizeof(ElementO));
        if constexpr (OutputLse) {
            AscendC::Duplicate(emptyLse, -3.402823466e+38F, CLEAR_BYTES / sizeof(float));
        }
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
    }

    __aicore__ inline void StoreEmptyTensor(const Mxfp8Full::KernelParams& params, const Tiling& tiling)
    {
        const uint64_t rows = tiling.totalQTokens * tiling.numHeads;
        auto zeros = resource.ubBuf.template GetBufferByByte<ElementO>(0U);
        auto emptyLse = resource.ubBuf.template GetBufferByByte<float>(CLEAR_BYTES);
        InitEmptyBuffers(zeros, emptyLse);
        AscendC::GlobalTensor<ElementO> output;
        output.SetGlobalBuffer(reinterpret_cast<__gm__ ElementO*>(params.o));
        output.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        ClearSlices(output, zeros, rows * HeadDim, 0U, 1U);
        if constexpr (OutputLse) {
            AscendC::GlobalTensor<float> lse;
            lse.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(params.softmaxLse));
            lse.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            ClearSlices(lse, emptyLse, rows, 0U, 1U);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void ClearStoragePadding(const Mxfp8Full::KernelParams& params, const Tiling& tiling)
    {
        AscendC::GlobalTensor<int64_t> cu;
        AscendC::GlobalTensor<int32_t> used;
        AscendC::GlobalTensor<ElementO> output;
        AscendC::GlobalTensor<float> lse;
        cu.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(params.cuSeqLengths));
        used.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(params.sequsedQ));
        output.SetGlobalBuffer(reinterpret_cast<__gm__ ElementO*>(params.o));
        output.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        if constexpr (OutputLse) {
            lse.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(params.softmaxLse));
            lse.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        }
        auto zeros = resource.ubBuf.template GetBufferByByte<ElementO>(0U);
        auto emptyLse = resource.ubBuf.template GetBufferByByte<float>(CLEAR_BYTES);
        InitEmptyBuffers(zeros, emptyLse);
        for (uint32_t b = 0U; b < tiling.batch; ++b) {
            BatchSeqInfo seq{};
            ReadBatchSeqInfo<QFormat>(cu, used, true, b, seq, tiling.qSeqCapacity);
            if (seq.actualLen >= seq.storageLen) {
                continue;
            }
            const uint64_t pad = seq.storageLen - seq.actualLen;
            const uint64_t offset = GetTensorOffset<QFormat>(seq, seq.actualLen, 0, tiling.numHeads, HeadDim);
            if constexpr (QFormat == Format::BNSD) {
                ClearSlices(output[offset], zeros, pad * HeadDim, static_cast<uint64_t>(seq.storageLen) * HeadDim,
                            tiling.numHeads);
            } else {
                ClearSlices(output[offset], zeros, pad * tiling.numHeads * HeadDim, 0U, 1U);
            }
            if constexpr (OutputLse) {
                const uint64_t base = GetLseOffset<QFormat>(seq, seq.actualLen, 0, tiling.numHeads);
                if constexpr (QFormat == Format::TND) {
                    ClearSlices(lse[base], emptyLse, pad * tiling.numHeads, 0U, 1U);
                } else {
                    ClearSlices(lse[base], emptyLse, pad, seq.storageLen, tiling.numHeads);
                }
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }
#endif

    struct FdPipelineTile {
#ifdef __DAV_CUBE__
        uint64_t kvByteOffset;
        uint32_t kvTokens;
#endif
#ifdef __DAV_VEC__
        uint64_t vScaleOffset;
        uint64_t outputOffset;
        uint64_t lseOffset;
        int32_t partialId;
#endif
        uint32_t tileCount;
        uint32_t tileId;
    };

    using HeadCursor = GbsaUnified::HeadCursor;
    using CoreRange = GbsaUnified::CoreRange;
    using L1Section = GbsaUnified::L1Section;
    using L2Section = GbsaUnified::L2Section;
    using UnifiedSpan = GbsaUnified::UnifiedSpan;

    __aicore__ inline void FinishCombine(const Mxfp8Full::KernelParams& params, const Tiling& tiling,
                                         __gm__ const GbsaMetadata::CombineSchedule* records, uint32_t count,
                                         bool reuse)
    {
        // Run has drained PV, returned all pipeline flags and completed MTE3 stores.
        AscendC::SyncAll<false>();
#ifdef __DAV_VEC__
        GbsaFdCombineArch35<ElementO, Resource, OutputLse, QFormat, false, HeadDim> combine(resource);
        AscendC::GlobalTensor<float> partialO, partialLse, lse;
        AscendC::GlobalTensor<ElementO> output;
        AscendC::GlobalTensor<int64_t> cuQ;
        AscendC::GlobalTensor<int32_t> usedQ;
        partialO.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(params.workspace + tiling.fdPartialOOffset));
        partialLse.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(params.workspace + tiling.fdPartialLseOffset));
        output.SetGlobalBuffer(reinterpret_cast<__gm__ ElementO*>(params.o));
        output.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        lse.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(params.softmaxLse));
        lse.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        cuQ.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(params.cuSeqLengths));
        usedQ.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(params.sequsedQ));
        combine.Run(records, count, &tiling, partialLse, partialO, output, lse, cuQ, usedQ, params.sequsedQ != nullptr);
#endif
        if (reuse) {
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::SyncAll<false>();
        }
    }

    __aicore__ inline void RunUnifiedSections(const Mxfp8Full::KernelParams& params, const Tiling& tiling,
                                              __gm__ const GbsaMetadata::Metadata* meta)
    {
        const auto* raw = reinterpret_cast<__gm__ const int32_t*>(meta);
        const auto* cursor = raw + GbsaMetadata::METADATA_USED_SIZE;
        const auto* end = raw + meta->metadataUsedSize;
        while (cursor < end) {
            UnifiedSpan span{};
            span.data = cursor;
            if (*cursor == GbsaMetadata::LEVEL_L1) {
                if (!tiling.fdStaticEnabled || end - cursor < GbsaMetadata::L1_HEADER_SIZE) {
                    return;
                }
                const L1Section sec{cursor};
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
                Run<true>(params, tiling, span, true);
            } else {
                if (*cursor != GbsaMetadata::LEVEL_L2 || end - cursor < GbsaMetadata::HS2_HEADER_SIZE) {
                    return;
                }
                L2Section last{cursor};
                const uint32_t cores = last.Cores(), combines = last.Combines();
                if (cores == 0U || cores > static_cast<uint32_t>(meta->fdActiveCoreNum) || combines >= cores ||
                    (combines != 0U && !tiling.fdStaticEnabled) ||
                    GbsaMetadata::HybridS2SectionSize(cores, combines) > end - cursor) {
                    return;
                }
#ifdef __DAV_VEC__
                // There are fewer records than AIVs. Validate one per AIV; FinishCombine synchronizes
                // all producers before any AIV consumes these records to read partials.
                const uint32_t index = AscendC::GetBlockIdx();
                if (index < combines && !last.ValidateRecord(index, meta->saTotalTaskNum, meta->fdPartialTaskNum)) {
                    AscendC::Trap();
                    return;
                }
#endif
                cursor = last.Next();
                span.end = cursor;
                Run<false>(params, tiling, span, combines != 0U);
                if (combines != 0U) {
                    FinishCombine(params, tiling, last.Records(), combines, cursor < end);
                    continue;
                }
            }
            if (cursor < end) {
                // Synchronize all engines between consecutive sections (L1 chunks, L2 sections, and FD reuse).
                AscendC::SyncAll<false>();
            }
        }
    }

    template <bool IsL1>
    static __aicore__ constexpr auto RescaleBuffers()
    {
        constexpr typename EpilogueRescaleO::Buffers shared{Ub::LOCAL_ROW_SUM_OFFSET,
                                                            Ub::LSE_OFFSET,
                                                            Ub::LSE_PACKED_OFFSET,
                                                            Ub::OUTPUT_SCRATCH_BYTES,
                                                            Ub::OUTPUT_SCRATCH_OFFSET,
                                                            Ub::OUT_G_OFFSET,
                                                            Ub::OUT_L_OFFSET,
                                                            Ub::O_OFFSET,
                                                            Ub::PV_OFFSET,
                                                            Ub::PV_SLOTS,
                                                            Ub::PV_SLOT_BYTES,
                                                            Ub::TILE_DM_OFFSET,
                                                            Ub::TILE_G_OFFSET,
                                                            Ub::VSCALE_OFFSET};
        if constexpr (IsL1) {
            return typename L1Rescale::Buffers{shared,
                                               Ub::PARTIAL_O_OFFSET,
                                               Ub::PARTIAL_O_SLOT_BYTES,
                                               Ub::PARTIAL_STATS_OFFSET,
                                               Ub::PARTIAL_STATS_SLOT_BYTES,
                                               Ub::PARTIAL_LSE_EXTRA_OFFSET,
                                               Ub::PARTIAL_LSE_PACKED_EXTRA_OFFSET};
        } else {
            return shared;
        }
    }

    template <bool IsL1>
    __aicore__ inline void Run(const Mxfp8Full::KernelParams& params, const Tiling& tiling, const UnifiedSpan& sections,
                               bool flashDecode)
    {
        const uint8_t l1Phase =
            !IsL1 ? 0U : (sections.l1SplitIdx == 0U ? 1U : (sections.l1SplitIdx + 1U == sections.l1SplitNum ? 3U : 2U));
        InitCrossCoreDstBuf();
        uint32_t core = AscendC::GetBlockIdx();
        uint32_t bank = 0U;
#ifdef __DAV_VEC__
        bank = AscendC::GetSubBlockIdx();
        core /= AscendC::GetSubBlockNum();
#endif
        int32_t visibleBlocks = -1;
        if constexpr (!IsL1 && !HasResidualBlock) {
            const auto* header = reinterpret_cast<__gm__ const GbsaMetadata::Metadata*>(params.metaData);
            // The producer's extrema count the visible sparse prefix (including causal clipping).
            if (header->packedCountRangeTag == GbsaMetadata::PACKED_COUNT_RANGE_TAG &&
                header->minSparseCount == header->maxSparseCount && header->minSparseCount >= 0 &&
                static_cast<uint32_t>(header->maxSparseCount) <= tiling.topK) {
                visibleBlocks = header->maxSparseCount;
            }
        }
        CoreRange range{};
        if constexpr (IsL1) {
            range = L1Section{sections.data}.ReadCoreRange(core);
        }
#ifdef __DAV_VEC__
        const uint32_t scaleLookahead = HeadDim == 192U ? 1U : 0U;
#endif
        const uint32_t rows0 = (tiling.groupSize + 1U) / 2U;
        const uint32_t validRows = bank == 0U ? rows0 : tiling.groupSize - rows0;
        const uint32_t rowOffset = bank * rows0;
        const uint32_t groupWords = Mxfp8Descriptor::GroupWords(descriptor.ROWS, tiling.blockShapeY, IsPaged);
        const uint64_t tokenStrideBytes = GbsaLayoutHelper<KvFormat>::TokenStride(tiling.kvHeads, HeadDim);
        const uint32_t qHeadStride = QFormat == Format::BNSD ? tiling.qSeqCapacity : 1U;
        AscendC::GlobalTensor<ElementStorage> gQ, gK, gV;
        AscendC::GlobalTensor<uint8_t> gQScale, gKScale, gVScale;
        gQ.SetGlobalBuffer(reinterpret_cast<__gm__ ElementStorage*>(params.q));
        gK.SetGlobalBuffer(reinterpret_cast<__gm__ ElementStorage*>(params.k));
        gV.SetGlobalBuffer(reinterpret_cast<__gm__ ElementStorage*>(params.v));
        gQScale.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(params.qDequantScale));
        gKScale.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(params.kDequantScale));
        AscendC::GlobalTensor<ElementLse> gLse;
        gVScale.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(params.vDequantScale));
        gLse.SetGlobalBuffer(reinterpret_cast<__gm__ ElementLse*>(params.softmaxLse));
        gLse.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        AscendC::GlobalTensor<ElementO> gO;
        gO.SetGlobalBuffer(reinterpret_cast<__gm__ ElementO*>(params.o));
        gO.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        AscendC::GlobalTensor<int64_t> cuQ, cuKv;
        cuQ.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(params.cuSeqLengths));
        cuKv.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(params.cuSeqLengthsKv));
        AscendC::GlobalTensor<int32_t> gSequsedQ, gSequsedKv, gSparseIdx, gSparseCount, gBlockTable;
        gSequsedQ.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(params.sequsedQ));
        gSequsedKv.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(params.sequsedKv));
        gSparseIdx.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(params.sparseBlockIdx));
        gSparseCount.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(params.sparseBlockCount));
        gBlockTable.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(params.blockTable));
        AscendC::GlobalTensor<float> gPartialN, gPartialStats;
        if (flashDecode) {
            gPartialN.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(params.workspace + tiling.fdPartialOOffset));
            gPartialStats.SetGlobalBuffer(
                reinterpret_cast<__gm__ float*>(params.workspace + tiling.fdPartialLseOffset));
            if constexpr (IsL1) {
                gPartialN.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
                gPartialStats.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            }
        }
        AscendC::GlobalTensor<uint64_t> gKvOffsets;
        gKvOffsets.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(params.workspace + tiling.kvOffsetInfoOffset) +
                                   static_cast<uint64_t>(core) * DESCRIPTOR_WORKSPACE_SLOTS * tiling.kvOffsetTileWords);
        auto ubSLayout = tla::MakeLayout<float, NpuArch::layout::RowMajor>(VecRows, KV);
        auto ubPVLayout = tla::MakeLayout<float, NpuArch::layout::RowMajor>(VecRows, HeadDim);
        auto gQLayout = tla::MakeLayout(tla::MakeShape(tiling.groupSize, HeadDim),
                                        tla::MakeStride(qHeadStride * HeadDim, tla::Int<1>{}));
        auto gKVLayout = MakeKvLayout(tiling);
#ifdef __DAV_CUBE__
        BoundQK blockMmadQK(resource, HeadDim, QueryTile, VecRows, descriptor.ROWS);
        BoundPV blockMmadPV(resource, HeadDim, QueryTile, VecRows, descriptor.ROWS);
        for (uint32_t slot = 0; slot < DESCRIPTOR_STAGES; ++slot) {
            NpuArch::Arch::CubePublishBoth<PIPE_MTE1>(static_cast<uint32_t>(Flag::DESCRIPTOR_BASE) + slot);
        }
        for (uint32_t slot = 0; slot < P_STAGES; ++slot) {
            NpuArch::Arch::CubePublishBoth<PIPE_MTE1>(static_cast<uint32_t>(Flag::P_BASE) + slot);
        }
#endif
#ifdef __DAV_VEC__
        float pScale = 16.0f;
        if (params.pQuantScale != nullptr) {
            AscendC::GlobalTensor<float> pScaleGm;
            pScaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(params.pQuantScale));
            pScale = pScaleGm.GetValue(0);
        }
        constexpr typename EpilogueOnlineSoftmax::Buffers softmaxBuffers{
            Ub::KV,           Ub::LOCAL_ROW_SUM_OFFSET, Ub::P_OFFSET,      Ub::P_SLOT_BYTES,   Ub::S_OFFSET,
            Ub::S_SLOT_BYTES, Ub::TILE_DM_OFFSET,       Ub::TILE_G_OFFSET, Ub::TILE_MAX_OFFSET};
        EpilogueOnlineSoftmax epilogueOnlineSoftmax(resource, HeadDim, VecRows, softmaxBuffers, pScale);
        using Rescale = typename EpilogueRescaleO::template ForSections<IsL1>;
        constexpr auto rescaleBuffers = RescaleBuffers<IsL1>();
        Rescale epilogueRescaleO(resource, HeadDim, VecRows, rescaleBuffers, pScale);
        constexpr typename EpiloguePrepareKScale::Buffers scaleBuffers{Ub::DESC_OFFSET,
                                                                       Ub::KSCALE_OUTPUT_OFFSET,
                                                                       Ub::RAW_STAGES,
                                                                       CubeLayout::KSCALE_OFFSET,
                                                                       CubeLayout::KSCALE_SLOT_BYTES,
                                                                       CubeLayout::KSCALE_SLOTS,
                                                                       static_cast<uint32_t>(Flag::KSCALE_BASE),
                                                                       static_cast<uint32_t>(Flag::KSCALE_FREE_BASE)};
        EpiloguePrepareKScale prepareKScale(resource, HeadDim, descriptor.ROWS, scaleBuffers);
        NpuArch::Epilogue::Block::UBufTileHelper offsetsLayout{};
        offsetsLayout.maskStartOffset = ub.LOCAL_DESC_OFFSET;
        // EndGroup consumes local records before publication. A single group
        // per bank can reuse one buffer: MTE3_S event 5 protects its DMA source.
        // QK and delayed PV retain the separately protected GM descriptor slots.
        offsetsLayout.kvOffsetUbBufNum = descriptor.LOCAL_DESC_SLOTS;
        EpiloguePrepareOffsets prepareOffsets(resource, offsetsLayout, KV, descriptor.ROWS, tiling.blockShapeY,
                                              tiling.blockSize, tokenStrideBytes, tiling.kStride0, tiling.vStride0,
                                              tiling.kScaleStride0, HeadDim);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID5);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID6);
        InitializeVectorMailboxes();
        epilogueOnlineSoftmax.InitTask(validRows, tiling.scaleValue);
#endif
        using Tile = FdPipelineTile;
        Tile pending[P_STAGES];
        // Task IDs increase within each core, including FlashDecode schedules.
        HeadCursor headCursor{};
        uint32_t sequence = 0U;
        L2Section next{sections.data};
#ifdef __DAV_VEC__
        __gm__ const GbsaMetadata::CombineSchedule* records = nullptr;
        uint32_t recordCount = 0;
#endif
        for (uint32_t taskId = range.firstRow;; ++taskId) {
            if (taskId >= range.rowEnd) {
                if constexpr (IsL1) {
                    break;
                } else {
                    range = {};
                    while (next.data < sections.end) {
                        const L2Section sec = next;
                        next.data = sec.Next();
                        range = sec.ReadCoreRange(core);
                        if (range.firstRow < range.rowEnd) {
#ifdef __DAV_VEC__
                            recordCount = sec.Combines();
                            records = recordCount == 0U ? nullptr : sec.Records();
#endif
                            break;
                        }
                    }
                    if (range.firstRow >= range.rowEnd) {
                        // A core can have no rows in the remaining sections.
                        break;
                    }
                    taskId = range.firstRow;
                }
            }
            TaskInfo task{};
            uint32_t visible = 0U;
            if (!DecodeTask(taskId, params, tiling, cuQ, cuKv, gSequsedQ, gSequsedKv, gSparseCount, gBlockTable,
                            headCursor, task, visible, visibleBlocks)) {
                break; // No valid Q row remains; drain any tiles already in flight.
            }
            int32_t partialId = -1;
            const uint32_t explicitBlocks = task.explicitBlocks;
            auto indices = gSparseIdx[task.sparseOffset];
            if constexpr (IsL1) {
#ifdef __DAV_VEC__
                partialId = static_cast<int32_t>(taskId - sections.l1RowStart);
#endif
                const auto* ids = reinterpret_cast<__gm__ const int32_t*>(params.sparseBlockIdx) + task.sparseOffset;
                GbsaUnified::SliceL1ChunkRange<HasResidualBlock>(indices, ids, explicitBlocks, task.residualBlock,
                                                                 visible, tiling.blockShapeY, sections,
                                                                 task.sparseOffset, task.explicitBlocks, task.kvTokens);
            } else {
                const bool firstRow = taskId == range.firstRow;
                const bool lastRow = taskId + 1U == range.rowEnd;
                const bool hasBlockStart = firstRow && range.firstBlock != 0U;
                const bool hasBlockEnd = lastRow && range.lastBlock != 0U;
                const bool splitS2Row = hasBlockStart || hasBlockEnd;
#ifdef __DAV_VEC__
                if (flashDecode && splitS2Row) {
                    uint32_t id = 0U, count = 0U;
                    if (GbsaFd::FindPartialTask(records, recordCount, task.baseTask, core, id, count)) {
                        // Another AIV can still be validating this record when the producer starts.
                        if (id >= tiling.fdPartialCapacity) {
                            AscendC::Trap();
                            return;
                        }
                        partialId = static_cast<int32_t>(id);
                    }
                }
#endif
                GbsaUnified::SliceL2RowRange<HasResidualBlock>(
                    indices, explicitBlocks, visible, tiling.blockShapeY, hasBlockStart, hasBlockEnd, range.firstBlock,
                    range.lastBlock, task.sparseOffset, task.explicitBlocks, task.kvTokens);
            }
            task.tileCount = (task.kvTokens + KV - 1U) / KV;
            if constexpr (IsL1) {
                if (l1Phase == 2U && task.tileCount == 0U) {
                    continue; // Both engines omit an empty middle chunk from their tile sequence.
                }
            }
            const uint32_t taskBegin = sequence;
            if (task.tileCount != 0U) {
#ifdef __DAV_CUBE__
                auto query = tla::MakeTensor(gQ[task.qByteOffset], gQLayout, NpuArch::Arch::PositionGM{});
                blockMmadQK.LoadQuery(query, gQScale[task.qByteOffset / 32U], tiling.groupSize);
#endif
#ifdef __DAV_VEC__
                for (uint32_t tile = 0; tile < min(task.tileCount, DESCRIPTOR_PRE_LAUNCH); ++tile) {
                    PrepareTile(prepareOffsets, prepareKScale, gKScale, gKvOffsets, gSparseIdx, gBlockTable, tiling,
                                task, tile, taskBegin);
                }
#endif
            }
            // Empty tasks occupy one queue position so their output is cleared
            // only after all preceding PV consumers have finished.
            for (uint32_t tileId = 0; tileId < max(task.tileCount, 1U); ++tileId, ++sequence) {
                auto& item = pending[sequence % P_STAGES];
                // Keep only the fields needed by the delayed PV consumer.
                // Query addresses, sparse-list cursors and batch decoding
                // state belong to the producer and need no queue copy.
#ifdef __DAV_CUBE__
                item.kvByteOffset = task.kvByteOffset;
                item.kvTokens = task.kvTokens;
#endif
#ifdef __DAV_VEC__
                item.vScaleOffset = task.vScaleOffset;
                item.outputOffset = task.outputOffset;
                item.lseOffset = task.lseOffset;
                item.partialId = partialId;
#endif
                item.tileCount = task.tileCount;
                item.tileId = tileId;
                if (task.tileCount != 0U) {
                    const uint32_t sSlot = sequence % 2U;
                    const uint32_t pSlot = sequence % P_STAGES;
                    const uint32_t descriptorSlot = sequence % DESCRIPTOR_STAGES;
                    const uint32_t tokens = min(KV, task.kvTokens - tileId * KV);
#ifdef __DAV_CUBE__
                    auto key = tla::MakeTensor(gK[task.kvByteOffset], gKVLayout, NpuArch::Arch::PositionGM{});
                    auto descriptor = gKvOffsets[static_cast<uint64_t>(descriptorSlot) * tiling.kvOffsetTileWords];
                    if (tileId == 0U) {
                        NpuArch::Arch::CubeWaitBoth<PIPE_S>(static_cast<uint32_t>(Flag::DESCRIPTOR_BASE) +
                                                            descriptorSlot);
                        blockMmadQK.LoadKey(key, gKScale[task.kvByteOffset / 32U], descriptor, groupWords, tokens,
                                            sequence);
                    }
                    NpuArch::Arch::CubeWaitBoth<PIPE_FIX>(sSlot);
                    auto score = tla::MakeTensor(ubSTensor[sSlot], ubSLayout, NpuArch::Arch::PositionUB{});
                    blockMmadQK(key, gKScale[task.kvByteOffset / 32U], descriptor, groupWords, tokens, score, sequence);
                    NpuArch::Arch::CubePublishBoth<PIPE_FIX>(sSlot);
                    if (tileId + 1U < task.tileCount) {
                        const uint32_t nextSlot = (sequence + 1U) % DESCRIPTOR_STAGES;
                        NpuArch::Arch::CubeWaitBoth<PIPE_S>(static_cast<uint32_t>(Flag::DESCRIPTOR_BASE) + nextSlot);
                        blockMmadQK.LoadKey(key, gKScale[task.kvByteOffset / 32U],
                                            gKvOffsets[static_cast<uint64_t>(nextSlot) * tiling.kvOffsetTileWords],
                                            groupWords, min(KV, task.kvTokens - (tileId + 1U) * KV), sequence + 1U);
                    }
#endif
#ifdef __DAV_VEC__
                    if (HeadDim == 192U) {
                        // Keep the first softmax on the critical path for a single
                        // task. A stream of tasks can prepare the next tile's scale
                        // before softmax and overlap it with Cube consumption.
                        if (scaleLookahead != 0U && tileId == 0U) {
                            prepareKScale.PrepareTile(tokens, bank, tiling.blockShapeY, sequence);
                        }
                        const uint32_t scaleTile = tileId + scaleLookahead;
                        if (scaleTile < task.tileCount) {
                            prepareKScale.PrepareTile(min(KV, task.kvTokens - scaleTile * KV), bank, tiling.blockShapeY,
                                                      sequence + scaleLookahead);
                        }
                    } else {
                        prepareKScale.PrepareTile(tokens, bank, tiling.blockShapeY, sequence);
                    }
                    if (tileId + DESCRIPTOR_PRE_LAUNCH < task.tileCount) {
                        PrepareTile(prepareOffsets, prepareKScale, gKScale, gKvOffsets, gSparseIdx, gBlockTable, tiling,
                                    task, tileId + DESCRIPTOR_PRE_LAUNCH, taskBegin);
                    }
                    AscendC::CrossCoreWaitFlag<4, PIPE_V>(sSlot);
                    AscendC::CrossCoreWaitFlag<4, PIPE_V>(static_cast<uint32_t>(Flag::P_BASE) + pSlot);
                    const uint32_t statsSlot = sequence % STATS_STAGES;
                    const uint32_t pRowOffset = bank * ((rows0 + 15U) / 16U * 16U);
                    epilogueOnlineSoftmax(sSlot, sSlot, statsSlot, tokens, l1PTensor[pSlot], pRowOffset,
                                          tiling.groupSize, tileId == 0U);
                    AscendC::CrossCoreSetFlag<4, PIPE_V>(sSlot);
                    AscendC::CrossCoreSetFlag<4, PIPE_MTE3>(static_cast<uint32_t>(Flag::P_BASE) + pSlot);
#endif
                }
#ifdef __DAV_CUBE__
                // The first PV only needs V0. Queue its L0/MMAD before
                // parsing and issuing the future V1/V2 descriptor lists.
                if (sequence == PRE_LAUNCH) {
                    PrefetchValue(pending[0], 0U, blockMmadPV, gV, gKvOffsets, tiling, groupWords);
                }
#endif
                if (sequence >= PRE_LAUNCH) {
                    const uint32_t consumer = sequence - PRE_LAUNCH;
#ifdef __DAV_CUBE__
                    ConsumeTile(pending[consumer % P_STAGES], consumer, blockMmadPV, gV, gKvOffsets, tiling, groupWords,
                                ubPVLayout);
#endif
#ifdef __DAV_VEC__
                    ConsumeTile<IsL1>(pending[consumer % P_STAGES], consumer, epilogueRescaleO, epilogueOnlineSoftmax,
                                      prepareKScale, gO, gLse, gVScale, gPartialN, gPartialStats, tiling, validRows,
                                      rowOffset, flashDecode, l1Phase);
#endif
                }
#ifdef __DAV_CUBE__
                if (sequence == PRE_LAUNCH) {
                    PrefetchValue(pending[1], 1U, blockMmadPV, gV, gKvOffsets, tiling, groupWords);
                }
                if (sequence >= PRE_LAUNCH) {
                    PrefetchValue(pending[sequence % P_STAGES], sequence, blockMmadPV, gV, gKvOffsets, tiling,
                                  groupWords);
                }
#endif
                // UB reuse is protected at each consumer; future descriptor
                // work need not wait for this iteration's entire Vector queue.
            }
        }
        // Only the end of the whole core stream drains the remaining tiles.
        for (uint32_t consumer = sequence > PRE_LAUNCH ? sequence - PRE_LAUNCH : 0U; consumer < sequence; ++consumer) {
#ifdef __DAV_CUBE__
            if (sequence <= PRE_LAUNCH) {
                PrefetchValue(pending[consumer % P_STAGES], consumer, blockMmadPV, gV, gKvOffsets, tiling, groupWords);
            }
            ConsumeTile(pending[consumer % P_STAGES], consumer, blockMmadPV, gV, gKvOffsets, tiling, groupWords,
                        ubPVLayout);
#endif
#ifdef __DAV_VEC__
            ConsumeTile<IsL1>(pending[consumer % P_STAGES], consumer, epilogueRescaleO, epilogueOnlineSoftmax,
                              prepareKScale, gO, gLse, gVScale, gPartialN, gPartialStats, tiling, validRows, rowOffset,
                              flashDecode, l1Phase);
#endif
        }
#ifdef __DAV_CUBE__
        NpuArch::Arch::CubeWaitBoth<PIPE_FIX>(0U);
        NpuArch::Arch::CubeWaitBoth<PIPE_FIX>(1U);
        for (uint32_t slot = 0; slot < ub.PV_SLOTS; ++slot) {
            NpuArch::Arch::CubeWaitBoth<PIPE_FIX>(static_cast<uint32_t>(Flag::PV) + slot);
        }
        blockMmadQK.FreeEventID();
        blockMmadPV.FreeEventID();
#endif
#ifdef __DAV_VEC__
        for (uint32_t slot = 0; slot < DESCRIPTOR_STAGES; ++slot) {
            AscendC::CrossCoreWaitFlag<4, PIPE_S>(static_cast<uint32_t>(Flag::DESCRIPTOR_BASE) + slot);
        }
        for (uint32_t slot = 0; slot < P_STAGES; ++slot) {
            AscendC::CrossCoreWaitFlag<4, PIPE_V>(static_cast<uint32_t>(Flag::P_BASE) + slot);
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID5);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID6);
#endif
        AscendC::PipeBarrier<PIPE_ALL>();
    }

#ifdef __DAV_CUBE__
    template <class Tile>
    __aicore__ inline void PrefetchValue(const Tile& item, uint32_t sequence, BoundPV& block,
                                         const AscendC::GlobalTensor<ElementStorage>& value,
                                         const AscendC::GlobalTensor<uint64_t>& descriptors,
                                         const GenericBlockSparseAttn::GenericBlockSparseAttentionTilingData& tiling,
                                         uint32_t groupWords)
    {
        if (item.tileCount == 0U) {
            return;
        }
        const uint32_t slot = sequence % DESCRIPTOR_STAGES;
        auto layout = MakeKvLayout(tiling);
        auto tensor = tla::MakeTensor(value[item.kvByteOffset], layout, NpuArch::Arch::PositionGM{});
        block.LoadValue(tensor, descriptors[static_cast<uint64_t>(slot) * tiling.kvOffsetTileWords], groupWords,
                        min(KV, item.kvTokens - item.tileId * KV), sequence);
    }

    template <class PVLayout, class Tile>
    __aicore__ inline void ConsumeTile(const Tile& item, uint32_t sequence, BoundPV& block,
                                       const AscendC::GlobalTensor<ElementStorage>& value,
                                       const AscendC::GlobalTensor<uint64_t>& descriptors,
                                       const GenericBlockSparseAttn::GenericBlockSparseAttentionTilingData& tiling,
                                       uint32_t groupWords, const PVLayout& pvLayout)
    {
        const auto& task = item;
        if (task.tileCount == 0U) {
            return;
        }
        const uint32_t pSlot = sequence % P_STAGES;
        const uint32_t descriptorSlot = sequence % DESCRIPTOR_STAGES;
        const uint32_t pvSlot = sequence % ub.PV_SLOTS;
        const uint32_t pvFlag = static_cast<uint32_t>(Flag::PV) + pvSlot;
        NpuArch::Arch::CubeWaitBoth<PIPE_MTE1>(static_cast<uint32_t>(Flag::P_BASE) + pSlot);
        auto valueLayout = MakeKvLayout(tiling);
        auto tensor = tla::MakeTensor(value[task.kvByteOffset], valueLayout, NpuArch::Arch::PositionGM{});
        auto output = tla::MakeTensor(ubOTmpTensor[pvSlot], pvLayout, NpuArch::Arch::PositionUB{});
        block(tensor, descriptors[static_cast<uint64_t>(descriptorSlot) * tiling.kvOffsetTileWords], groupWords,
              min(KV, task.kvTokens - item.tileId * KV), sequence, tiling.groupSize, output, pvFlag);
        NpuArch::Arch::CubePublishBoth<PIPE_MTE1>(static_cast<uint32_t>(Flag::DESCRIPTOR_BASE) + descriptorSlot);
        NpuArch::Arch::CubePublishBoth<PIPE_MTE1>(static_cast<uint32_t>(Flag::P_BASE) + pSlot);
        NpuArch::Arch::CubePublishBoth<PIPE_FIX>(pvFlag);
    }
#endif
#ifdef __DAV_VEC__
    template <bool IsL1, class Tile>
    __aicore__ inline void ConsumeTile(const Tile& item, uint32_t sequence,
                                       typename EpilogueRescaleO::template ForSections<IsL1>& epilogue,
                                       EpilogueOnlineSoftmax& frontend, EpiloguePrepareKScale& prepareScale,
                                       const AscendC::GlobalTensor<ElementO>& output,
                                       const AscendC::GlobalTensor<ElementLse>& lse,
                                       const AscendC::GlobalTensor<uint8_t>& valueScale,
                                       const AscendC::GlobalTensor<float>& partialN,
                                       const AscendC::GlobalTensor<float>& partialStats,
                                       const GenericBlockSparseAttn::GenericBlockSparseAttentionTilingData& tiling,
                                       uint32_t rows, uint32_t rowOffset, bool flashDecode, uint8_t l1Phase)
    {
        const auto& task = item;
        if (item.tileId == 0U && task.tileCount != 0U) {
            epilogue.SetValueScale(valueScale[item.vScaleOffset]);
        }
        if constexpr (IsL1) {
            const uint64_t partial = static_cast<uint32_t>(item.partialId);
            const uint32_t bank = AscendC::GetSubBlockIdx();
            auto pNum = partialN[(partial * tiling.groupSize + rowOffset) * HeadDim];
            auto pStats = partialStats[(partial * 2U + bank) * tiling.fdLseSubStride];
            const uint32_t headStride = QFormat == Format::BNSD ? tiling.qSeqCapacity : 1U;
            const uint32_t lseStride = QFormat == Format::TND ? 1U : tiling.qSeqCapacity;
            auto taskOutput = output[task.outputOffset + static_cast<uint64_t>(rowOffset) * headStride * HeadDim];
            auto taskLse = lse;
            if constexpr (OutputLse) {
                taskLse = lse[task.lseOffset + static_cast<uint64_t>(rowOffset) * lseStride];
            }
            if (task.tileCount == 0U) {
                if (l1Phase == 1U) {
                    epilogue.StoreNeutralStats(pStats, rows);
                } else if (l1Phase == 3U) {
                    epilogue.PrefetchPartial(pNum, pStats, rows);
                    epilogue.template StoreFromPartial<OutputLse>(taskOutput, taskLse, rows, headStride, lseStride);
                }
                return;
            }
            if (task.tileCount == 1U) {
                const uint32_t pvSlot = sequence % ub.PV_SLOTS;
                const uint32_t flag = static_cast<uint32_t>(Flag::PV) + pvSlot;
                const uint32_t statsSlot = sequence % STATS_STAGES;
                if (l1Phase != 1U) {
                    epilogue.PrefetchPartial(pNum, pStats, rows);
                }
                AscendC::CrossCoreWaitFlag<4, PIPE_V>(flag);
                if (l1Phase == 1U) {
                    epilogue.StorePartialTile(pNum, pStats, rows, statsSlot, pvSlot, flag);
                } else if (l1Phase == 2U) {
                    epilogue.MergePrefetchedPartialTile(pNum, pStats, rows, statsSlot, pvSlot, flag);
                } else {
                    epilogue.template MergePrefetchedAndStoreTile<OutputLse>(taskOutput, taskLse, rows, headStride,
                                                                             lseStride, statsSlot, pvSlot, flag);
                }
                return;
            }
            if (item.tileId == 0U) {
                epilogue.BeginTask(rows, false);
                if (l1Phase != 1U) {
                    epilogue.PrefetchPartial(pNum, pStats, rows);
                }
            }
            const uint32_t pvSlot = sequence % ub.PV_SLOTS;
            const uint32_t flag = static_cast<uint32_t>(Flag::PV) + pvSlot;
            AscendC::CrossCoreWaitFlag<4, PIPE_V>(flag);
            epilogue.ConsumeTile(sequence % STATS_STAGES, pvSlot, rows, item.tileId + 1U == task.tileCount);
            AscendC::CrossCoreSetFlag<4, PIPE_V>(flag);
            if (item.tileId + 1U == task.tileCount) {
                if (l1Phase == 1U) {
                    epilogue.StorePartial(pNum, pStats, rows);
                } else if (l1Phase == 2U) {
                    epilogue.MergePrefetchedPartial(pNum, pStats, rows);
                } else {
                    epilogue.template MergePrefetchedAndStore<OutputLse>(taskOutput, taskLse, rows, headStride,
                                                                         lseStride);
                }
            }
        } else {
            if (task.tileCount <= 1U && (!flashDecode || item.partialId < 0)) {
                const uint32_t headStride = QFormat == Format::BNSD ? tiling.qSeqCapacity : 1U;
                const uint32_t lseStride = QFormat == Format::TND ? 1U : tiling.qSeqCapacity;
                auto taskOutput = output[task.outputOffset + static_cast<uint64_t>(rowOffset) * headStride * HeadDim];
                auto taskLse = lse;
                if constexpr (OutputLse) {
                    taskLse = lse[task.lseOffset + static_cast<uint64_t>(rowOffset) * lseStride];
                }
                if (task.tileCount == 0U) {
                    epilogue.StoreEmpty(taskOutput, taskLse, rows, OutputLse, headStride, lseStride);
                } else {
                    const uint32_t pvSlot = sequence % ub.PV_SLOTS;
                    const uint32_t flag = static_cast<uint32_t>(Flag::PV) + pvSlot;
                    AscendC::CrossCoreWaitFlag<4, PIPE_V>(flag);
                    epilogue.StoreTile(taskOutput, taskLse, rows, OutputLse, headStride, lseStride,
                                       sequence % STATS_STAGES, pvSlot);
                    AscendC::CrossCoreSetFlag<4, PIPE_V>(flag);
                }
                frontend.InvalidatePadding();
                return;
            }
            if (item.tileId == 0U) {
                epilogue.BeginTask(rows, flashDecode);
            }
            if (task.tileCount != 0U) {
                const uint32_t pvSlot = sequence % ub.PV_SLOTS;
                const uint32_t flag = static_cast<uint32_t>(Flag::PV) + pvSlot;
                AscendC::CrossCoreWaitFlag<4, PIPE_V>(flag);
                const bool saveMax =
                    item.tileId + 1U == task.tileCount && (OutputLse || (flashDecode && item.partialId >= 0));
                epilogue.ConsumeTile(sequence % STATS_STAGES, pvSlot, rows, saveMax);
                AscendC::CrossCoreSetFlag<4, PIPE_V>(flag);
            }
            if (item.tileId + 1U >= task.tileCount) {
                if (flashDecode) {
                    if (item.partialId >= 0) {
                        const uint64_t partial = static_cast<uint32_t>(item.partialId);
                        const uint32_t bank = AscendC::GetSubBlockIdx();
                        epilogue.StorePartial(partialN[(partial * tiling.groupSize + rowOffset) * HeadDim],
                                              partialStats[(partial * 2U + bank) * tiling.fdLseSubStride], rows,
                                              tiling.fdLseSubStride);
                        frontend.InvalidatePadding();
                        return;
                    }
                }
                // LSE has its own source buffer; output conversion retains the
                // frontend's MTE3->V credits while reusing P storage.
                auto taskLse = lse;
                if constexpr (OutputLse) {
                    taskLse = lse[task.lseOffset + static_cast<uint64_t>(rowOffset) *
                                                       (QFormat == Format::TND ? 1U : tiling.qSeqCapacity)];
                }
                const uint32_t headStride = QFormat == Format::BNSD ? tiling.qSeqCapacity : 1U;
                epilogue.Store(output[task.outputOffset + static_cast<uint64_t>(rowOffset) * headStride * HeadDim],
                               taskLse, rows, OutputLse, headStride, QFormat == Format::TND ? 1U : tiling.qSeqCapacity);
                // NormalizeCallVF has overwritten P storage, including padding.
                frontend.InvalidatePadding();
            }
        }
    }
#endif

    __aicore__ inline bool DecodeTask(uint32_t taskId, const Mxfp8Full::KernelParams& params,
                                      const GenericBlockSparseAttn::GenericBlockSparseAttentionTilingData& tiling,
                                      AscendC::GlobalTensor<int64_t>& cuQ, AscendC::GlobalTensor<int64_t>& cuKv,
                                      AscendC::GlobalTensor<int32_t>& gSequsedQ,
                                      AscendC::GlobalTensor<int32_t>& gSequsedKv,
                                      AscendC::GlobalTensor<int32_t>& gSparseCount,
                                      AscendC::GlobalTensor<int32_t>& blockTable, HeadCursor& cursor, TaskInfo& task,
                                      uint32_t& visible, int32_t visibleBlocks)
    {
        if (!GbsaUnified::AdvanceHeadCursor<QFormat, KvFormat, IsPaged>(
                taskId, tiling.batch, tiling.kvHeads, tiling.qSeqCapacity, tiling.kvSeqCapacity,
                tiling.maxBlocksPerBatch, params.sequsedQ != nullptr, params.sequsedKv != nullptr, cuQ, cuKv, gSequsedQ,
                gSequsedKv, blockTable, cursor)) {
            return false;
        }
        const auto& qSeq = cursor.qSeq;
        const auto& kvSeq = cursor.kvSeq;
        task.batch = cursor.nextBatch - 1U;
        task.kvHead = cursor.head;
        task.qTokenInBatch = taskId - cursor.headStart;
        task.baseTask = cursor.rowStart + task.qTokenInBatch * tiling.kvHeads + task.kvHead;
        task.qStorageToken = qSeq.storageStart + task.qTokenInBatch;
        const uint32_t qHead = task.kvHead * tiling.groupSize;
        task.qByteOffset = GetTensorOffset<QFormat>(qSeq, task.qTokenInBatch, qHead, tiling.numHeads, HeadDim);
        task.outputOffset = task.qByteOffset;
        task.lseOffset = GetLseOffset<QFormat>(qSeq, task.qTokenInBatch, qHead, tiling.numHeads);
        if constexpr (IsPaged) {
            task.kvByteOffset = task.kvHead * GbsaLayoutHelper<KvFormat>::HeadStride(tiling.blockSize, HeadDim);
            task.vScalePairs = tiling.blockSize / 64U;
            if (kvSeq.actualLen != 0U) {
                const uint64_t page = cursor.firstPage;
                const uint32_t head = task.kvHead * (KvFormat == Format::BNSD ? task.vScalePairs : 1U);
                task.vScaleOffset = page * tiling.vScaleStride0 + static_cast<uint64_t>(head) * HeadDim * 2U;
            }
        } else {
            task.kvByteOffset = GetTensorOffset<KvFormat>(kvSeq, 0, task.kvHead, tiling.kvHeads, HeadDim);
            task.vScaleOffset = (static_cast<uint64_t>(task.batch) * tiling.kvHeads + task.kvHead) * HeadDim * 2U;
        }
        task.sparseOffset = (static_cast<uint64_t>(task.kvHead) * tiling.qBlockNum + task.qStorageToken) * tiling.topK;
        visible = kvSeq.actualLen;
        if (visible == 0U || (isCausal_ && visible < qSeq.actualLen)) {
            visible = 0U;
            task.explicitBlocks = 0U;
            return true;
        }
        if (isCausal_) {
            visible = visible - qSeq.actualLen + task.qTokenInBatch + 1U;
        }
        task.residualBlock = visible / tiling.blockShapeY;
        if (visibleBlocks >= 0) {
            task.explicitBlocks = static_cast<uint32_t>(visibleBlocks);
            return true;
        }
        task.explicitBlocks = static_cast<uint32_t>(
            gSparseCount.GetValue(static_cast<uint64_t>(task.kvHead) * tiling.qBlockNum + task.qStorageToken));
        if constexpr (!HasResidualBlock) {
            const auto* ids = reinterpret_cast<__gm__ const int32_t*>(params.sparseBlockIdx) + task.sparseOffset;
            task.explicitBlocks =
                GbsaSparseGeometry::VisibleBlockCount(ids, task.explicitBlocks, tiling.blockShapeY, visible);
        }
        return true;
    }

    __aicore__ inline auto MakeKvLayout(const GenericBlockSparseAttn::GenericBlockSparseAttentionTilingData& tiling)
    {
        return tla::MakeLayout(
            tla::MakeShape(tiling.kvSeqCapacity, HeadDim),
            tla::MakeStride(GbsaLayoutHelper<KvFormat>::TokenStride(tiling.kvHeads, HeadDim), tla::Int<1>{}));
    }

    __aicore__ inline void InitCrossCoreDstBuf()
    {
        for (uint32_t i = 0; i < 2; ++i) {
            ubSTensor[i] = resource.ubBuf.template GetBufferByByte<float>(Ub::S_OFFSET + i * ub.S_SLOT_BYTES);
        }
        for (uint32_t i = 0; i < P_STAGES; ++i) {
            l1PTensor[i] = resource.l1Buf.template GetBufferByByte<uint8_t>(l1.P_OFFSET + i * l1.P_SLOT_BYTES);
        }
        for (uint32_t slot = 0; slot < ub.PV_SLOTS; ++slot) {
            ubOTmpTensor[slot] = resource.ubBuf.template GetBufferByByte<float>(ub.PV_OFFSET + slot * ub.PV_SLOT_BYTES);
        }
    }

#ifdef __DAV_VEC__
    __aicore__ inline void PrepareTile(EpiloguePrepareOffsets& prepareOffsets, EpiloguePrepareKScale& prepareScale,
                                       const AscendC::GlobalTensor<uint8_t>& keyScale,
                                       const AscendC::GlobalTensor<uint64_t>& descriptors,
                                       const AscendC::GlobalTensor<int32_t>& sparseIndices,
                                       const AscendC::GlobalTensor<int32_t>& blockTable,
                                       const GenericBlockSparseAttn::GenericBlockSparseAttentionTilingData& tiling,
                                       const TaskInfo& task, uint32_t tileId, uint32_t taskBegin)
    {
        const uint32_t slot = (taskBegin + tileId) % DESCRIPTOR_STAGES;
        // The delayed PV also reads these records. A scalar wait protects GM
        // writes even when Vector instructions have not reached their waits.
        AscendC::CrossCoreWaitFlag<4, PIPE_S>(static_cast<uint32_t>(Flag::DESCRIPTOR_BASE) + slot);
        const uint32_t tokens = min(KV, task.kvTokens - tileId * KV);
        prepareScale.BeginTile(keyScale[task.kvByteOffset / 32U], taskBegin + tileId, tiling.blockShapeY,
                               IsPaged ? tiling.blockSize : tiling.kvSeqCapacity,
                               GbsaLayoutHelper<KvFormat>::TokenStride(tiling.kvHeads, HeadDim));
        prepareOffsets.template operator()<StridedPages>(
            descriptors[static_cast<uint64_t>(slot) * tiling.kvOffsetTileWords],
            sparseIndices[task.sparseOffset].GetPhyAddr(),
            IsPaged ? blockTable[static_cast<uint64_t>(task.batch) * tiling.maxBlocksPerBatch].GetPhyAddr() : nullptr,
            tileId, tokens, task.explicitBlocks, task.residualBlock, prepareScale);
        AscendC::CrossCoreSetFlag<4, PIPE_MTE3>(static_cast<uint32_t>(Flag::DESCRIPTOR_BASE) + slot);
    }

    __aicore__ inline void InitializeVectorMailboxes()
    {
        AscendC::CrossCoreSetFlag<4, PIPE_V>(0U);
        AscendC::CrossCoreSetFlag<4, PIPE_V>(1U);
        for (uint32_t slot = 0; slot < ub.PV_SLOTS; ++slot) {
            AscendC::CrossCoreSetFlag<4, PIPE_V>(static_cast<uint32_t>(Flag::PV) + slot);
        }
    }

#endif
    bool isCausal_ = false;
    Resource resource;
    AscendC::LocalTensor<float> ubSTensor[2], ubOTmpTensor[2];
    AscendC::LocalTensor<uint8_t> l1PTensor[P_STAGES];
};

} // namespace GbsaKernelArch35
#endif // GENERIC_BLOCK_SPARSE_ATTENTION_KERNEL_ARCH35_MXFP8_FULL_QUANT_H
