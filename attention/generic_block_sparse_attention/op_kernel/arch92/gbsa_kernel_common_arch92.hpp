/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GBSA_KERNEL_COMMON_ARCH92_HPP
#define GBSA_KERNEL_COMMON_ARCH92_HPP

#include "kernel_tiling/kernel_tiling.h"
#include "gbsa_tensor_layout_arch92.hpp"
#include "gbsa_fd_combine_arch92.h"
#include "gbsa_decode_pipeline_arch92.hpp"
#include "../attn_infra/gemm/block/gbsa_block_mmad_pv_arch92.hpp"
#include "../attn_infra/gemm/block/gbsa_block_mmad_qk_arch92.hpp"
#include "../attn_infra/gemm/tile_common/gbsa_tile_copy_arch92.hpp"

namespace GbsaKernelArch92 {

using namespace NpuArch;
using GbsaRegularA6::KV_DESCRIPTOR_SLOTS;
using GbsaRegularA6::KV_DESCRIPTOR_READY_FLAG_BASE;
using GbsaRegularA6::KV_DESCRIPTOR_FREE_FLAG_BASE;
using GbsaRegularA6::KV_DESCRIPTOR_FLAG_OFFSET;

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

using LayoutQ = layout::RowMajor;
using LayoutK = layout::ColumnMajor;
using LayoutS = layout::RowMajor;
using LayoutV = layout::RowMajor;
using LayoutO = layout::RowMajor;
using LayoutOTmp = layout::RowMajor;
using LayoutLse = layout::RowMajor;

using GbsaRegularA6::PRE_LAUNCH;
// At QK(i), PV(i - PRE_LAUNCH) has not returned its slot yet.
static_assert(KV_DESCRIPTOR_SLOTS > PRE_LAUNCH + GbsaRegularA6::KV_DESCRIPTOR_LOOKAHEAD);
static_assert(KV_DESCRIPTOR_SLOTS == 4U, "Descriptor stride must match the per-core Host workspace allocation");
constexpr uint32_t MAX_CROSS_CORE_BUF_STAGES = PRE_LAUNCH + 1;
constexpr uint32_t UB_S_OTMP_BUF_STAGES = 2;

using TilingData = GenericBlockSparseAttn::GenericBlockSparseAttentionTilingData;

template <class ElementO, bool EnableFD>
struct TaskOutputs {
    AscendC::GlobalTensor<ElementO> output;
    AscendC::GlobalTensor<float> lse;
    AscendC::GlobalTensor<int64_t> cuSeqLengths;
    AscendC::GlobalTensor<int32_t> seqUsedQ;
    bool hasSeqUsedQ;
#ifdef __DAV_VEC__
    struct NoWorkspace {};
    std::conditional_t<EnableFD, FdWorkspace, NoWorkspace> fdWorkspace;
#endif

    template <Format qFormat>
    __aicore__ inline void Init(const RegularKernelParams& params)
    {
        if constexpr (qFormat == Format::TND) {
            cuSeqLengths.SetGlobalBuffer((__gm__ int64_t*)params.cuSeqLengths);
        }
        hasSeqUsedQ = qFormat != Format::TND || params.sequsedQ != nullptr;
        if (hasSeqUsedQ) {
            seqUsedQ.SetGlobalBuffer((__gm__ int32_t*)params.sequsedQ);
        }
        output.SetGlobalBuffer((__gm__ ElementO*)params.o);
        lse.SetGlobalBuffer((__gm__ float*)params.softmaxLse);
    }
};

template <class ElementQ, class ElementK, Format kvFormat, bool isPaged>
struct KernelInputs {
    AscendC::GlobalTensor<ElementQ> gQ;
    AscendC::GlobalTensor<ElementK> gK;
    AscendC::GlobalTensor<ElementK> gV;
    AscendC::GlobalTensor<int32_t> gSparseBlockIdx;
    AscendC::GlobalTensor<int32_t> gBlockTable;
    AscendC::GlobalTensor<int64_t> gCuSeqLengthsKv;
    AscendC::GlobalTensor<int32_t> gSparseBlockCount;
    AscendC::GlobalTensor<int32_t> gSequsedKv;
    AscendC::GlobalTensor<uint64_t> gKvOffsetInfo;
    bool hasSequsedKv;
    __aicore__ inline void Init(const RegularKernelParams& params, const TilingData* tilingData, uint32_t coreIdx)
    {
        gQ.SetGlobalBuffer((__gm__ ElementQ*)params.q);
        gK.SetGlobalBuffer((__gm__ ElementK*)params.k);
        gV.SetGlobalBuffer((__gm__ ElementK*)params.v);
        gSparseBlockIdx.SetGlobalBuffer((__gm__ int32_t*)params.sparseBlockIdx);
        if constexpr (isPaged) {
            gBlockTable.SetGlobalBuffer((__gm__ int32_t*)params.blockTable);
        }
        if constexpr (!isPaged && kvFormat == Format::TND) {
            gCuSeqLengthsKv.SetGlobalBuffer((__gm__ int64_t*)params.cuSeqLengthsKv);
        }
        gSparseBlockCount.SetGlobalBuffer((__gm__ int32_t*)params.sparseBlockCount);
        hasSequsedKv = kvFormat != Format::TND || params.sequsedKv != nullptr;
        if (hasSequsedKv) {
            gSequsedKv.SetGlobalBuffer((__gm__ int32_t*)params.sequsedKv);
        }
        const uint32_t kvOffsetTileWords = tilingData->kvOffsetTileWords;
        gKvOffsetInfo.SetGlobalBuffer(
            reinterpret_cast<__gm__ uint64_t*>(params.workSpace + tilingData->kvOffsetInfoOffset) +
            static_cast<uint64_t>(coreIdx) * KV_DESCRIPTOR_SLOTS * kvOffsetTileWords);
    }
};

// Both pipelines use the same on-chip allocation and paired AIC/AIV flag protocol.
template <class BlockMmadQK, class EpilogueOnlineSoftmax, class BlockMmadPV, class EpilogueRescaleO, Format qFormat,
          bool isPaged, bool IsUnion>
struct GbsaKernelState {
    using ArchTag = Arch::Ascend960DT;

    using ElementQ = typename BlockMmadQK::ElementA;
    using ElementK = typename BlockMmadQK::ElementB;
    using ElementS = typename EpilogueOnlineSoftmax::ElementInput;
    using ElementP = typename BlockMmadPV::ElementA;
    using ElementV = typename BlockMmadPV::ElementB;
    using ElementOTmp = typename BlockMmadPV::ElementC;
    using ElementO = typename EpilogueRescaleO::ElementOutput;
    using ElementLse = float;

    __aicore__ inline void Init(const TilingData* tilingData)
    {
        FetchBaseShapeInfo(tilingData);
        CalcOnChipBufTileInfo(tilingData);
        CalcUBufTileInfo();
    }

#ifdef __DAV_VEC__
    template <bool EnableFD>
    __aicore__ inline void WritePadding(EpilogueRescaleO& epilogueRescaleO, TaskOutputs<ElementO, EnableFD>& outputs,
                                        const TilingData* tilingData, uint32_t coreIdx, uint32_t coreNum,
                                        uint64_t strideQHead, uint32_t strideLseHead)
    {
        uint32_t paddingTask = 0U;
        for (uint32_t batchIdx = 0U; batchIdx < batch; ++batchIdx) {
            BatchSeqInfo qSeq;
            ReadBatchSeqInfo<qFormat>(outputs.cuSeqLengths, outputs.seqUsedQ, true, batchIdx, qSeq,
                                      tilingData->qSeqCapacity);
            const uint32_t storageLen = qSeq.storageLen;
            const uint32_t actualLen = qSeq.actualLen;
            for (uint32_t token = actualLen; token < storageLen; ++token) {
                for (uint32_t kvHeadIdx = 0U; kvHeadIdx < kvHeads; ++kvHeadIdx, ++paddingTask) {
                    if (paddingTask % coreNum != coreIdx) {
                        continue;
                    }
                    WriteEmptyHeadGroup(epilogueRescaleO, outputs.output, outputs.lse, qSeq, token,
                                        kvHeadIdx * groupSize, strideQHead, strideLseHead);
                }
            }
        }
    }

    template <bool AllowPartial = false>
    __aicore__ inline void WriteEmptyHeadGroup(EpilogueRescaleO& rescale, AscendC::GlobalTensor<ElementO>& output,
                                               AscendC::GlobalTensor<ElementLse>& lse, const BatchSeqInfo& seq,
                                               uint32_t token, uint32_t groupHeadStart, uint64_t strideQHead,
                                               uint32_t strideLseHead, const FdWorkspace* fdWorkspace = nullptr,
                                               uint32_t partialId = 0U)
    {
        auto outputLayout = tla::MakeLayout<ElementO, LayoutO>(qBaseTile, strideQHead);
        auto lseLayout = tla::MakeLayout<ElementLse, LayoutLse>(qBaseTile, strideLseHead);
        for (uint32_t headOffset = 0; headOffset < groupSize; headOffset += qBaseTile) {
            const uint32_t qHeadStart = groupHeadStart + headOffset;
            const uint32_t rows = min(qBaseTile, groupSize - headOffset);
            if (AllowPartial && fdWorkspace != nullptr) {
                const auto partial = fdWorkspace->GetPartial(partialId, headOffset);
                rescale.WriteNeutralPartial(partial.o, partial.lse, GemmCoord{rows, embed, 0});
                continue;
            }
            const uint64_t outputOffset = GetTensorOffset<qFormat>(seq, token, qHeadStart, qHeads, embed);
            const uint64_t lseOffset = GetLseOffset<qFormat>(seq, token, qHeadStart, qHeads);
            auto outputTile = tla::MakeTensor(output[outputOffset], outputLayout, Arch::PositionGM{});
            auto lseTile = tla::MakeTensor(lse[lseOffset], lseLayout, Arch::PositionGM{});
            rescale.WriteEmptyOutput(outputTile, lseTile, GemmCoord{rows, embed, 0});
        }
    }
#endif

    __aicore__ inline void FetchBaseShapeInfo(
        const GenericBlockSparseAttn::GenericBlockSparseAttentionTilingData* tilingData)
    {
        batch = tilingData->batch;
        qHeads = tilingData->numHeads;
        kvHeads = tilingData->kvHeads;
        embed = tilingData->embeddingSize;
        blockShapeY = tilingData->blockShapeY;
        blockSize = tilingData->blockSize;
        qBlockNum = tilingData->qBlockNum;
        topK = tilingData->topK;
        maxBlocksPerBatch = tilingData->maxBlocksPerBatch;
        scaleValue = tilingData->scaleValue;
        groupSize = tilingData->groupSize;
        qBaseTile = tilingData->baseTileInfo.qBaseTile;
        kvBaseTile = tilingData->baseTileInfo.kvBaseTile;
        kStride0 = tilingData->kStride0;
        vStride0 = tilingData->vStride0;
    }

    __aicore__ inline void CalcOnChipBufTileInfo(
        const GenericBlockSparseAttn::GenericBlockSparseAttentionTilingData* tilingData)
    {
        mm1L1TileM = tilingData->mmPhaseL1TileInfo.mm1L1TileM;
        mm1L1TileN = tilingData->mmPhaseL1TileInfo.mm1L1TileN;
        mm1L1TileKLeft = tilingData->mmPhaseL1TileInfo.mm1L1TileKLeft;
        mm1L1TileKRight = tilingData->mmPhaseL1TileInfo.mm1L1TileKRight;
        mm2L1TileM = tilingData->mmPhaseL1TileInfo.mm2L1TileM;
        mm2L1TileN = tilingData->mmPhaseL1TileInfo.mm2L1TileN;
        mm2L1TileKLeft = tilingData->mmPhaseL1TileInfo.mm2L1TileKLeft;
        mm2L1TileKRight = tilingData->mmPhaseL1TileInfo.mm2L1TileKRight;
        qL1BufNum = tilingData->mmPhaseL1TileInfo.qL1BufNum;
        kL1BufNum = tilingData->mmPhaseL1TileInfo.kL1BufNum;
        vL1BufNum = tilingData->mmPhaseL1TileInfo.vL1BufNum;
        pL1BufNum = tilingData->mmPhaseL1TileInfo.pL1BufNum;
        mm1L1TileHelper =
            Mm1L1TileHelper(mm1L1TileM, mm1L1TileN, mm1L1TileKLeft, mm1L1TileKRight, qL1BufNum, kL1BufNum);

        mm2L1TileHelper =
            Mm2L1TileHelper(mm2L1TileM, mm2L1TileN, mm2L1TileKLeft, mm2L1TileKRight, pL1BufNum, vL1BufNum);

        mm2L1AddrStart = mm1L1TileM * mm1L1TileKLeft * qL1BufNum * sizeof(ElementQ) +
                         mm1L1TileKRight * mm1L1TileN * kL1BufNum * sizeof(ElementK);
        // A single Q slice is reused across K slices, and one P slice across V columns.
        static_assert(BlockMmadQK::L0_TILE_Q >= 128U && BlockMmadPV::L0_TILE_M >= 128U);
        qkDepth = TileCount(embed, BlockMmadQK::L0_TILE_K);
        pvColumns = TileCount(embed, BlockMmadPV::L0_TILE_N);
    }

    struct L0Stages {
        uint32_t queryStages;
        uint32_t keyStages;
        uint32_t probabilityStages;
        uint32_t valueStages;
    };

    __aicore__ inline L0Stages GetL0Stages(uint32_t tokens) const
    {
        const uint32_t probabilityStages = TileCount(tokens, BlockMmadPV::L0_TILE_K);
        return {qkDepth, qkDepth * TileCount(tokens, BlockMmadQK::L0_TILE_KV), probabilityStages,
                probabilityStages * pvColumns};
    }

    __aicore__ inline void CalcUBufTileInfo()
    {
        static_assert(sizeof(ElementS) == sizeof(float) &&
                      (sizeof(ElementP) == sizeof(uint16_t) || AscendC::IsSameType<ElementP, fp8_e4m3fn_t>::value) &&
                      sizeof(ElementOTmp) == sizeof(float));
        static_assert(MAX_CROSS_CORE_BUF_STAGES == GbsaRegularA6::P_L1_STAGES);
        ubLayout = GbsaRegularA6::MakeUbLayout(qBaseTile, kvBaseTile, embed, mm1L1TileN, blockShapeY, isPaged,
                                               IsUnion && sizeof(ElementP) == sizeof(uint16_t),
                                               IsUnion && GbsaRegularA6::IsSplitUnion(qBaseTile, mm1L1TileM),
                                               IsUnion && AscendC::IsSameType<ElementP, fp8_e4m3fn_t>::value);
    }

    __aicore__ inline void InitCrossCoreDstBuf(AscendC::LocalTensor<ElementP> (&l1PTensor)[MAX_CROSS_CORE_BUF_STAGES],
                                               AscendC::LocalTensor<ElementS> (&ubSTensor)[UB_S_OTMP_BUF_STAGES],
                                               AscendC::LocalTensor<ElementOTmp> (&ubOTmpTensor)[UB_S_OTMP_BUF_STAGES])
    {
        for (uint32_t i = 0; i < pL1BufNum; i++) {
            l1PTensor[i] = resource.l1Buf.template GetBufferByByte<ElementP>(
                mm2L1AddrStart + mm2L1TileM * mm2L1TileKLeft * sizeof(ElementP) * i);
        }
        for (uint32_t i = 0; i < UB_S_OTMP_BUF_STAGES; i++) {
            ubSTensor[i] = resource.ubBuf.template GetBufferByByte<ElementS>(ubLayout.qRows * ubLayout.kvRows *
                                                                             sizeof(ElementS) * i);
            ubOTmpTensor[i] = resource.ubBuf.template GetBufferByByte<ElementOTmp>(
                ubLayout.lo + ubLayout.qRows * ubLayout.dim * sizeof(ElementOTmp) * (i % ubLayout.loBuffers));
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
        for (uint32_t i = 0; i < pL1BufNum; ++i) {
            AscendC::CrossCoreSetFlag<4, PIPE_MTE1>(UB_S_OTMP_BUF_STAGES + i);
        }
#endif
#ifdef __DAV_VEC__
        for (uint32_t i = 0; i < ubLayout.descriptorBuffers; ++i) {
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(static_cast<event_t>(EVENT_ID5 + i));
        }
        for (uint32_t i = 0; i < UB_S_OTMP_BUF_STAGES; ++i) {
            AscendC::CrossCoreSetFlag<4, PIPE_V>(i);
        }
        for (uint32_t i = 0; i < ubLayout.loBuffers; ++i) {
            AscendC::CrossCoreSetFlag<4, PIPE_V>(UB_S_OTMP_BUF_STAGES + pL1BufNum + i);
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
        for (uint32_t i = 0; i < ubLayout.loBuffers; ++i) {
            AscendC::CrossCoreWaitFlag<4, PIPE_FIX>(UB_S_OTMP_BUF_STAGES + pL1BufNum + i);
        }
#endif
#ifdef __DAV_VEC__
        for (uint32_t i = 0; i < ubLayout.descriptorBuffers; ++i) {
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
        for (uint32_t i = 0; i < pL1BufNum; ++i) {
            AscendC::CrossCoreWaitFlag<4, PIPE_MTE3>(UB_S_OTMP_BUF_STAGES + i);
        }
#endif
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    Arch::Resource<ArchTag> resource;
    // basic shape info
    uint32_t batch;
    uint32_t qHeads;
    uint32_t kvHeads;
    uint32_t embed;
    uint32_t blockShapeY;
    uint32_t blockSize;
    uint32_t qBlockNum;
    uint32_t topK;
    uint32_t maxBlocksPerBatch;
    float scaleValue;
    uint32_t groupSize;
    // PA_BBND page base strides (elements); may exceed blockSize*Nkv*D when dim0 is strided.
    uint64_t kStride0;
    uint64_t vStride0;
    // base tile info
    uint32_t qBaseTile;
    uint32_t kvBaseTile;
    // L1 tile info
    uint32_t mm1L1TileM;
    uint32_t mm1L1TileN;
    uint32_t mm1L1TileKLeft;
    uint32_t mm1L1TileKRight;
    uint32_t mm2L1TileM;
    uint32_t mm2L1TileN;
    uint32_t mm2L1TileKLeft;
    uint32_t mm2L1TileKRight;
    uint32_t qL1BufNum;
    uint32_t kL1BufNum;
    uint32_t vL1BufNum;
    uint32_t pL1BufNum;
    uint32_t qkDepth;
    uint32_t pvColumns;
    uint32_t mm2L1AddrStart = 0;
    Mm1L1TileHelper mm1L1TileHelper;
    Mm2L1TileHelper mm2L1TileHelper;
    GbsaRegularA6::UbLayout ubLayout;
};

} // namespace GbsaKernelArch92

#endif // GBSA_KERNEL_COMMON_ARCH92_HPP
