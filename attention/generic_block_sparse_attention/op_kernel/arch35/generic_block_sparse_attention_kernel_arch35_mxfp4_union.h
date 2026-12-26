/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GENERIC_BLOCK_SPARSE_ATTENTION_KERNEL_ARCH35_MXFP4_UNION_H
#define GENERIC_BLOCK_SPARSE_ATTENTION_KERNEL_ARCH35_MXFP4_UNION_H

#include "kernel_utils.hpp"
#include "../attn_infra/gemm/block/gbsa_block_mmad_qk_arch35_mxfp4.hpp"
#include "../attn_infra/gemm/block/gbsa_block_mmad_pv_arch35_mxfp4.hpp"
#include "../attn_infra/epilogue/block/gbsa_block_epilogue_softmax_arch35_high_prec_mxfp4.hpp"
#include "../attn_infra/epilogue/block/gbsa_block_epilogue_compute_pscale_arch35_mxfp4.hpp"
#include "../attn_infra/epilogue/block/gbsa_block_epilogue_rescale_o_arch35_mxfp4.hpp"
#include "../attn_infra/epilogue/block/gbsa_block_epilogue_prepare_kv_scale_arch35_mxfp4.hpp"
#include "../attn_infra/epilogue/block/gbsa_block_epilogue_prepare_kv_offsets_arch35_mxfp4.hpp"
#include "gbsa_mxfp4_kernel_utils.hpp"
#include "gbsa_layout_utils.hpp"
#include "../attn_infra/gemm/block/gbsa_block_mmad_arch35_mxfp4_utils.hpp"
#include "../attn_infra/epilogue/block/gbsa_block_epilogue_arch35_mxfp4_utils.hpp"
#include "../tla/gbsa_tla_tensor.hpp"

namespace GbsaKernelArch35 {

namespace Mxfp4 {
constexpr uint32_t UNION_Q_SCALE_BUFFER_BYTES = 2048U;
constexpr uint32_t SCALE_GROUP_BYTES = NpuArch::MX_SCALE_GROUP_NUM / 2U;
constexpr uint32_t LAYOUT_TND = 0U;
constexpr uint32_t LAYOUT_BNSD = 2U;
constexpr uint32_t LAYOUT_PA_BNBD = 3U;

struct UnionKernelParams {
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
    GM_ADDR qDequantScale;
    GM_ADDR kDequantScale;
    GM_ADDR vDequantScale;
    GM_ADDR pQuantScale;
    GM_ADDR o;
    GM_ADDR softmaxLse;
    GM_ADDR workspace;
    GM_ADDR tiling;
    GM_ADDR exactMask;
};

struct UnionBatchCursor {
    BatchSeqInfo qSeq{};
    BatchSeqInfo kvSeq{};
    uint32_t nextBatch = 0U;
    uint32_t groupBase = 0U;
    uint32_t groupEnd = 0U;
    uint64_t firstPage = 0U;
    uint64_t kvPairBase = 0U;
};

struct UnionTaskInfo {
    uint32_t batch;
    uint32_t kvHead;
    uint32_t qStorageToken;
    uint32_t qTokenInBatch;
    uint32_t explicitBlocks;
    uint32_t residualBlock;
    uint32_t kvTokens;
    uint32_t tileCount;
    uint64_t vScaleOffset;
    uint32_t vScalePairs;
    uint32_t queryTokens;
    uint64_t qByteOffset;
    uint64_t kvByteOffset;
    uint64_t outputOffset;
    uint64_t lseOffset;
    uint64_t sparseOffset;
};

} // namespace Mxfp4

template <class BlockMmadQK, class BlockMmadPV, class EpilogueOnlineSoftmax, class EpilogueComputePScale,
          class EpilogueRescaleO, class EpiloguePrepareOffsets, class EpiloguePrepareKvScale, uint32_t HeadDim,
          bool StridedQuery, bool StridedPages, bool FixedKvStride>
class GbsaMxfp4UnionKernelArch35 {
public:
    using ArchTag = typename BlockMmadQK::ArchTag;
    using Resource = NpuArch::Arch::Resource<ArchTag>;
    // GM offsets and zN copies use packed bytes; L0/MMAD operands use logical FP4 elements.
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
    uint32_t headsPerToken = 0U, bankTokens = 0U;
    static constexpr bool IsPaged = BlockMmadQK::DispatchPolicy::PAGED_CACHE_FLAG;
    using Ub = Mxfp4::UBufTileHelper;
    using Descriptor = Mxfp4::DescriptorTileHelper<IsPaged>;
    using L1 = typename BlockMmadQK::Layout;

    Ub ub;
    L1 l1;
    Descriptor descriptor;
    __aicore__ GbsaMxfp4UnionKernelArch35(uint32_t q, uint32_t kv)
        : VecRows(AlignUp(q / 2U, NpuArch::C0_NUM_PER_FRACTAL)),
          QueryTile(q),
          KV(kv)
    {
        CalcOnChipBufTileInfo();
        CalcUBufTileInfo();
        CalcDescriptorTileInfo();
    }

    __aicore__ inline void operator()(const Mxfp4::UnionKernelParams& params)
    {
        GET_TILING_DATA_WITH_STRUCT(GenericBlockSparseAttn::GenericBlockSparseAttentionTilingData, tiling,
                                    params.tiling);
        const auto* meta = reinterpret_cast<__gm__ const GbsaMetadata::Metadata*>(params.metaData);
        if (!Mxfp4::ValidateMetadata<false>(meta, tiling)) {
            return;
        }
        headsPerToken = tiling.groupSize;
        bankTokens = tiling.blockShapeX / 2U;
        tiling.groupSize = QueryTile;
        qTnd = tiling.qLayout == Mxfp4::LAYOUT_TND;
        qHeadMajor = tiling.qLayout == Mxfp4::LAYOUT_BNSD;
        kvHeadMajor = IsPaged ? tiling.kvLayout == Mxfp4::LAYOUT_PA_BNBD : tiling.kvLayout == Mxfp4::LAYOUT_BNSD;
        writeLse = tiling.returnSoftmaxLse != 0U;
        // This metadata range covers all actual queries. With no implicit
        // residual block, an empty range makes every output (including
        // seqused storage padding) zero, independently of either layout.
        if (meta->saTotalTaskNum == 0 ||
            (meta->maxSparseCount == 0 && meta->packedCountRangeTag == GbsaMetadata::PACKED_COUNT_RANGE_TAG)) {
#ifdef __DAV_VEC__
            StoreEmptyTensor(params, tiling);
#endif
            return;
        }
        Run(params, tiling, meta);
    }

private:
#ifdef __DAV_VEC__
    // Reuse mask scratch for Q scale. Each bank packs its own 16-row fragments.
    __aicore__ inline void PackQueryScale(const AscendC::GlobalTensor<uint8_t>& gQScale, uint32_t bank, uint32_t tokens,
                                          uint32_t tokenStride, uint32_t headStride)
    {
        constexpr uint32_t scaleBytesPerHead = HeadDim / NpuArch::MX_SCALE_GROUP_NUM;
        const uint32_t qScaleOffset = RoundUp(ub.TOTAL_BYTES, NpuArch::BYTE_PER_BLK);
        auto qScaleUBTensor = resource.ubBuf.template GetBufferByByte<uint8_t>(qScaleOffset);
        auto packedQScaleUBTensor =
            resource.ubBuf.template GetBufferByByte<uint8_t>(qScaleOffset + Mxfp4::UNION_Q_SCALE_BUFFER_BYTES);
        auto l1QScaleTensor = resource.l1Buf.template GetBufferByByte<uint8_t>(l1.QSCALE_OFFSET);
        AscendC::DataCopyPadExtParams<uint8_t> pad{false, 0, 0, 0};
        const uint32_t rowBytes = headsPerToken * scaleBytesPerHead;
        const uint32_t headPitch = qHeadMajor ? NpuArch::BYTE_PER_BLK : scaleBytesPerHead;
        const uint32_t pitch = RoundUp(headPitch * headsPerToken, NpuArch::BYTE_PER_BLK);
        if (tokens != 0U) {
            const uint64_t qScaleGmOffset = static_cast<uint64_t>(bank * bankTokens) * tokenStride * scaleBytesPerHead;
            if (qHeadMajor) {
                AscendC::DataCopyExtParams copy{static_cast<uint16_t>(headsPerToken), scaleBytesPerHead,
                                                static_cast<int64_t>(headStride - 1U) * scaleBytesPerHead, 0, 0};
                for (uint32_t q = 0; q < tokens; ++q) {
                    AscendC::DataCopyPad(qScaleUBTensor[q * pitch], gQScale[qScaleGmOffset + q * scaleBytesPerHead],
                                         copy, pad);
                }
            } else {
                AscendC::DataCopyExtParams copy{static_cast<uint16_t>(tokens), rowBytes,
                                                static_cast<int64_t>(tokenStride - headsPerToken) * scaleBytesPerHead,
                                                0, 0};
                AscendC::DataCopyPad(qScaleUBTensor, gQScale[qScaleGmOffset], copy, pad);
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            auto src = reinterpret_cast<__ubuf__ uint16_t*>(qScaleUBTensor.GetPhyAddr());
            auto dst = reinterpret_cast<__ubuf__ uint16_t*>(packedQScaleUBTensor.GetPhyAddr());
            if (pitch == rowBytes && tokens * headsPerToken == VecRows) {
                NpuArch::Epilogue::Block::GbsaMxfp4VF::PackUnionScale<HeadDim / NpuArch::MX_BASEK_FACTOR, true>(
                    dst, src, VecRows, headsPerToken, tokens, headPitch / 2, pitch / 2);
            } else {
                NpuArch::Epilogue::Block::GbsaMxfp4VF::PackUnionScale<HeadDim / NpuArch::MX_BASEK_FACTOR, false>(
                    dst, src, VecRows, headsPerToken, tokens, headPitch / 2, pitch / 2);
            }
            AscendC::PipeBarrier<PIPE_ALL>();
        }
        // An empty bank still participates in the Q scale handshake.
        AscendC::CrossCoreWaitFlag<4, PIPE_MTE3>(1U);
        if (tokens != 0U) {
            AscendC::DataCopy(l1QScaleTensor[bank * VecRows * scaleBytesPerHead], packedQScaleUBTensor,
                              VecRows * scaleBytesPerHead);
        }
        AscendC::CrossCoreSetFlag<4, PIPE_MTE3>(1U);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
#endif

    __aicore__ static constexpr bool PreferScaleLookahead(uint32_t dimension, uint32_t blockRows)
    {
        const uint32_t pairs = dimension / NpuArch::MX_BASEK_FACTOR;
        return (pairs & (pairs - 1U)) != 0U ||
               static_cast<uint64_t>(blockRows) * (dimension / NpuArch::MX_SCALE_GROUP_NUM) >= 256U;
    }

    __aicore__ inline void CalcOnChipBufTileInfo()
    {
        constexpr uint32_t SCALE_ALIGN_BYTES = 256U;
        l1.D = HeadDim;
        l1.Q = QueryTile;
        l1.QUERY_TILE = l1.Q;
        l1.R = VecRows;
        l1.QUERY_ROWS = 2 * l1.R;
        l1.HEAD_CAPACITY = l1.D <= 128 ? 128 : 256;
        l1.KV_ROWS = KV;
        l1.K_ROWS = KV;
        l1.Q_SLOT_BYTES = l1.Q * l1.HEAD_CAPACITY / 2;
        l1.K_OFFSET = l1.Q_OFFSET + l1.Q_SLOTS * l1.Q_SLOT_BYTES;
        l1.K_SLOT_BYTES = l1.K_ROWS * l1.HEAD_CAPACITY / 2;
        l1.P_OFFSET = l1.K_OFFSET + l1.K_SLOTS * l1.K_SLOT_BYTES;
        l1.P_SLOT_BYTES = l1.QUERY_ROWS * l1.KV_ROWS / 2;
        l1.V_OFFSET = l1.P_OFFSET + l1.P_SLOTS * l1.P_SLOT_BYTES;
        l1.V_SLOT_BYTES = l1.KV_ROWS * l1.HEAD_CAPACITY / 2;
        l1.QSCALE_OFFSET = l1.V_OFFSET + l1.V_SLOTS * l1.V_SLOT_BYTES;
        l1.QSCALE_SLOT_BYTES = RoundUp(l1.Q * l1.HEAD_CAPACITY / NpuArch::MX_SCALE_GROUP_NUM, SCALE_ALIGN_BYTES);
        l1.KSCALE_OFFSET = l1.QSCALE_OFFSET + l1.Q_SLOTS * l1.QSCALE_SLOT_BYTES;
        l1.KSCALE_SLOT_BYTES = RoundUp(l1.K_ROWS * l1.HEAD_CAPACITY / NpuArch::MX_SCALE_GROUP_NUM, SCALE_ALIGN_BYTES);
        l1.PSCALE_OFFSET = l1.KSCALE_OFFSET + l1.K_SLOTS * l1.KSCALE_SLOT_BYTES;
        l1.PSCALE_SLOT_BYTES = RoundUp(l1.QUERY_ROWS * l1.KV_ROWS / NpuArch::MX_SCALE_GROUP_NUM, SCALE_ALIGN_BYTES);
        l1.VSCALE_OFFSET = l1.PSCALE_OFFSET + l1.P_SLOTS * l1.PSCALE_SLOT_BYTES;
        l1.VSCALE_SLOT_BYTES = RoundUp(l1.KV_ROWS * l1.HEAD_CAPACITY / NpuArch::MX_SCALE_GROUP_NUM, SCALE_ALIGN_BYTES);
        l1.TOTAL_BYTES = l1.VSCALE_OFFSET + l1.VSCALE_SLOT_BYTES;
        l1.PV_COLUMNS = l1.D < 128 ? l1.D : 128;
    }

    __aicore__ inline void CalcUBufTileInfo()
    {
        ub.D = HeadDim;
        ub.Q = QueryTile;
        ub.R = VecRows;
        ub.KV = KV;
        // DN stores 64 FP32 lanes per KV and one vector of maxima per group.
        ub.S_SLOT_BYTES = (ub.KV + ub.KV / NpuArch::MX_SCALE_GROUP_NUM) * ub.VECTOR_BYTES;
        ub.PV_OFFSET = ub.S_OFFSET + ub.S_SLOT_BYTES;
        ub.PV_SLOTS = 1U;
        ub.PV_SLOT_BYTES = ub.R * ub.D * sizeof(float);
        ub.O_OFFSET = ub.PV_OFFSET + ub.PV_SLOTS * ub.PV_SLOT_BYTES;
        ub.P_OFFSET = ub.O_OFFSET + ub.R * ub.D * sizeof(float);
        ub.P_SLOT_BYTES = ub.R * ub.KV / 2;
        ub.PSCALE_SLOT_BYTES = ub.R * ub.KV / NpuArch::MX_SCALE_GROUP_NUM;
        ub.LOCAL_MAX_OFFSET = ub.P_OFFSET + 2 * ub.P_SLOT_BYTES;
        ub.LOCAL_MAX_SLOT_BYTES = ub.R * (ub.KV / NpuArch::MX_SCALE_GROUP_NUM) * sizeof(float);
        ub.GROUP_SUM_OFFSET = ub.LOCAL_MAX_OFFSET + ub.LOCAL_MAX_SLOT_BYTES;
        ub.TILE_G_OFFSET = ub.GROUP_SUM_OFFSET + ub.LOCAL_MAX_SLOT_BYTES;
        ub.OUT_G_OFFSET = ub.TILE_G_OFFSET + ub.STATS_SLOTS * ub.VECTOR_BYTES;
        ub.TILE_DM_OFFSET = ub.OUT_G_OFFSET + ub.VECTOR_BYTES;
        ub.LOCAL_ROW_SUM_OFFSET = ub.TILE_DM_OFFSET + ub.STATS_SLOTS * ub.VECTOR_BYTES;
        ub.OUT_L_OFFSET = ub.LOCAL_ROW_SUM_OFFSET + ub.LOCAL_ROW_SUM_BYTES;
        ub.TILE_MAX_OFFSET = ub.OUT_L_OFFSET + ub.VECTOR_BYTES;
        ub.DESC_OFFSET = ub.TILE_MAX_OFFSET + ub.VECTOR_BYTES;
        ub.KSCALE_GROUPS = (ub.KV + 255) / 256;
        ub.KSCALE_INPUT_SLOTS = 3 * ub.KSCALE_GROUPS;
        ub.KSCALE_OUTPUT_BYTES =
            (ub.D == 192U || ub.D == 256U) && ub.Q <= 32U ? 256U * (ub.D / NpuArch::MX_SCALE_GROUP_NUM) : 1024U;
        ub.KSCALE_OUTPUT_OFFSET = ub.DESC_OFFSET + ub.KSCALE_INPUT_SLOTS * ub.KSCALE_INPUT_BYTES;
        ub.LOCAL_DESC_OFFSET = ub.KSCALE_OUTPUT_OFFSET + ub.KSCALE_OUTPUT_BYTES;
        ub.LSE_PACKED_OFFSET = ub.LOCAL_DESC_OFFSET + (ub.KV > 256 ? 2 : 1) * 4160;
        ub.DESC_BYTES = ub.LSE_PACKED_OFFSET - ub.DESC_OFFSET;
        ub.OUTPUT_SCRATCH_OFFSET = ub.P_OFFSET;
        ub.OUTPUT_SCRATCH_BYTES = 2 * ub.P_SLOT_BYTES;
        ub.LSE_OFFSET = ub.LSE_PACKED_OFFSET + ub.R * NpuArch::BYTE_PER_BLK;
        ub.PSCALE_OFFSET = ub.LSE_OFFSET + ub.VECTOR_BYTES;
        ub.TOTAL_BYTES = ub.PSCALE_OFFSET + ub.PSCALE_SLOT_BYTES;
    }

    __aicore__ inline void CalcDescriptorTileInfo()
    {
        descriptor.D = HeadDim;
        descriptor.Q = QueryTile;
        descriptor.KV = KV;
        descriptor.ROWS = Mxfp4::DESCRIPTOR_TOKENS;
        descriptor.GROUPS = (descriptor.KV + descriptor.ROWS - 1U) / descriptor.ROWS;
        descriptor.GROUPS_PER_BANK = (descriptor.GROUPS + 1U) / 2U;
        descriptor.INPUT_BYTES = descriptor.ROWS * 32U;
        descriptor.INPUT_SLOTS = 3U * descriptor.GROUPS_PER_BANK;
        descriptor.LOCAL_DESC_SLOTS = descriptor.GROUPS_PER_BANK;
        descriptor.LOCAL_DESC_SLOT_BYTES = (8U + descriptor.ROWS * 4U) * sizeof(uint64_t);
    }

#ifdef __DAV_VEC__
    __aicore__ inline void StoreEmptyTensor(const Mxfp4::UnionKernelParams& params,
                                            const GenericBlockSparseAttn::GenericBlockSparseAttentionTilingData& tiling)
    {
        constexpr uint32_t chunkBytes = 16384U;
        constexpr uint32_t outputElements = chunkBytes / sizeof(ElementO);
        constexpr uint32_t lseElements = chunkBytes / sizeof(float);
        const uint32_t core = AscendC::GetBlockIdx();
        const uint32_t cores = AscendC::GetBlockNum() * AscendC::GetSubBlockNum();
        const uint64_t rows = tiling.totalQTokens * tiling.numHeads;
        const uint64_t elements = rows * HeadDim;
        auto zeros = resource.ubBuf.template GetBufferByByte<ElementO>(0U);
        auto emptyLse = resource.ubBuf.template GetBufferByByte<float>(chunkBytes);
        AscendC::Duplicate(zeros, static_cast<ElementO>(0), outputElements);
        if (writeLse) {
            AscendC::Duplicate(emptyLse, -3.402823466e+38F, lseElements);
        }
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::GlobalTensor<ElementO> output;
        output.SetGlobalBuffer(reinterpret_cast<__gm__ ElementO*>(params.o));
        for (uint64_t offset = static_cast<uint64_t>(core) * outputElements; offset < elements;
             offset += static_cast<uint64_t>(cores) * outputElements) {
            const uint32_t count = static_cast<uint32_t>(min(static_cast<uint64_t>(outputElements), elements - offset));
            AscendC::DataCopyExtParams copy = {1U, count * static_cast<uint32_t>(sizeof(ElementO)), 0, 0, 0};
            AscendC::DataCopyPad(output[offset], zeros, copy);
        }
        if (writeLse) {
            AscendC::GlobalTensor<float> lse;
            lse.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(params.softmaxLse));
            for (uint64_t offset = static_cast<uint64_t>(core) * lseElements; offset < rows;
                 offset += static_cast<uint64_t>(cores) * lseElements) {
                const uint32_t count = static_cast<uint32_t>(min(static_cast<uint64_t>(lseElements), rows - offset));
                AscendC::DataCopyExtParams copy = {1U, count * static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
                AscendC::DataCopyPad(lse[offset], emptyLse, copy);
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }
#endif

    struct PipelineTile {
#ifdef __DAV_CUBE__
        uint64_t kvByteOffset;
        uint64_t vScaleOffset;
        uint32_t kvTokens;
        uint32_t vScalePairs;
#endif
#ifdef __DAV_VEC__
        uint64_t outputOffset;
        uint64_t lseOffset;
        uint32_t outputRows;
#endif
        uint32_t tileCount;
        uint32_t tileId;
    };

    __aicore__ inline void Run(const Mxfp4::UnionKernelParams& params,
                               const GenericBlockSparseAttn::GenericBlockSparseAttentionTilingData& tiling,
                               __gm__ const GbsaMetadata::Metadata* meta)
    {
        const uint32_t taskCount = meta->saTotalTaskNum;
        InitCrossCoreDstBuf();
        uint32_t core = AscendC::GetBlockIdx();
        const uint32_t coreNum = AscendC::GetBlockNum();
        uint32_t bank = 0U;
#ifdef __DAV_VEC__
        bank = AscendC::GetSubBlockIdx();
        core /= AscendC::GetSubBlockNum();
        const uint32_t scaleLookahead =
            PreferScaleLookahead(HeadDim, tiling.blockShapeY) && core + coreNum < taskCount ? 1U : 0U;
#endif
        const uint32_t rows0 = (tiling.groupSize + 1U) / 2U;
        const uint32_t validRows = bank == 0U ? rows0 : tiling.groupSize - rows0;
        constexpr bool stridedQuery = StridedQuery;
        const uint32_t rowOffset = 0U;
        const uint32_t tokenStride = qHeadMajor ? 1U : tiling.numHeads;
        const uint32_t lseTokenStride = qTnd ? tiling.numHeads : 1U;
#ifdef __DAV_CUBE__
        if (stridedQuery) {
            Mxfp4::CubePublishBoth<PIPE_MTE1>(1U);
        }
#endif
        const uint32_t groupWords = CalcKvOffsetGroupWords<IsPaged>(descriptor.ROWS, tiling.blockShapeY);
        const uint32_t tokenStrideBytes = KvTokenStride(tiling.kvHeads);
        const uint32_t qHeadStride = qHeadMajor ? tiling.qSeqCapacity : 1U;
        const uint32_t lseHeadStride = qTnd ? 1U : tiling.qSeqCapacity;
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
        AscendC::GlobalTensor<ElementO> gO;
        gO.SetGlobalBuffer(reinterpret_cast<__gm__ ElementO*>(params.o));
        AscendC::GlobalTensor<int64_t> cuQ, cuKv;
        cuQ.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(params.cuSeqLengths));
        cuKv.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(params.cuSeqLengthsKv));
        AscendC::GlobalTensor<int32_t> gSequsedQ, gSequsedKv, gSparseIdx, gSparseCount, gBlockTable;
        gSequsedQ.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(params.sequsedQ));
        gSequsedKv.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(params.sequsedKv));
        gSparseIdx.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(params.sparseBlockIdx));
        gSparseCount.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(params.sparseBlockCount));
        gBlockTable.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(params.blockTable));
        AscendC::GlobalTensor<uint64_t> gKvOffsets;
        gKvOffsets.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(params.workspace + tiling.kvOffsetInfoOffset) +
                                   static_cast<uint64_t>(core) * Mxfp4::DESCRIPTOR_WORKSPACE_SLOTS *
                                       tiling.kvOffsetTileWords);
        auto ubSLayout = tla::MakeLayout<float, NpuArch::layout::RowMajor>(VecRows, KV);
        auto ubPVLayout = tla::MakeLayout<float, NpuArch::layout::RowMajor>(VecRows, HeadDim);
        auto gQLayout = tla::MakeLayout(tla::MakeShape(tiling.groupSize, HeadDim / 2),
                                        tla::MakeStride(qHeadStride * HeadDim / 2, tla::Int<1>{}));
        auto gKVLayout = MakeKvLayout(tiling);
#ifdef __DAV_CUBE__
        BlockMmadQK blockMmadQK(resource, l1, descriptor);
        BlockMmadPV blockMmadPV(resource, l1, descriptor);
        for (uint32_t slot = 0; slot < Mxfp4::DESCRIPTOR_STAGES; ++slot) {
            Mxfp4::CubePublishBoth<PIPE_MTE1>(static_cast<uint32_t>(Mxfp4::Flag::DESCRIPTOR_BASE) + slot);
        }
        for (uint32_t slot = 0; slot < Mxfp4::P_STAGES; ++slot) {
            Mxfp4::CubePublishBoth<PIPE_MTE1>(static_cast<uint32_t>(Mxfp4::Flag::P_BASE) + slot);
        }
#endif
#ifdef __DAV_VEC__
        EpilogueOnlineSoftmax epilogueOnlineSoftmax(resource, ub, tiling.log2Cx);
        EpilogueComputePScale epilogueComputePScale(resource, ub, tiling.log2CxCeil);
        EpilogueRescaleO epilogueRescaleO(resource, ub, tiling.log2CxCeil);
        EpiloguePrepareKvScale prepareKvScale(resource, l1, ub, descriptor);
        NpuArch::Epilogue::Block::UBufTileHelper offsetsLayout{};
        offsetsLayout.maskStartOffset = ub.LOCAL_DESC_OFFSET;
        // EndGroup consumes local records before publication. A single group
        // per bank can reuse one buffer: MTE3_S event 5 protects its DMA source.
        // QK and delayed PV retain the separately protected GM descriptor slots.
        offsetsLayout.kvOffsetUbBufNum = descriptor.LOCAL_DESC_SLOTS;
        EpiloguePrepareOffsets prepareOffsets(resource, offsetsLayout, KV, descriptor.ROWS, tiling.blockShapeY,
                                              tiling.blockSize, tokenStrideBytes, tiling.kStride0 / 2U,
                                              tiling.vStride0 / 2U, tiling.kScaleStride0, HeadDim / 2U);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID5);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID6);
        InitializeVectorMailboxes(stridedQuery);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID7);
        // Contiguous groups require a null sequsedQ. Only strided groups can have storage padding.
        if (stridedQuery && params.sequsedQ != nullptr) {
            uint32_t paddingTask = 0U;
            for (uint32_t batch = 0U; batch < tiling.batch; ++batch) {
                BatchSeqInfo qSeq{};
                ReadSeq(cuQ, gSequsedQ, true, batch, qSeq, tiling.qSeqCapacity);
                const uint32_t length = qSeq.storageLen;
                const uint32_t actual = qSeq.actualLen;
                for (uint32_t token = actual; token < length; ++token) {
                    for (uint32_t head = 0U; head < tiling.kvHeads; ++head, ++paddingTask) {
                        if (paddingTask % coreNum != core) {
                            continue;
                        }
                        const uint32_t padRows = (headsPerToken + 1U) / 2U;
                        const uint32_t qHead = head * headsPerToken + bank * padRows;
                        const uint32_t emptyRows = bank == 0U ? padRows : headsPerToken - padRows;
                        if (emptyRows == 0U) {
                            continue;
                        }
                        const uint64_t outputOffset = TensorOffset(qSeq, token, qHead, tiling.numHeads, HeadDim);
                        const uint64_t lseOffset = LseOffset(qSeq, token, qHead, tiling.numHeads);
                        auto taskLse = gLse;
                        if (writeLse) {
                            taskLse = gLse[lseOffset];
                        }
                        epilogueRescaleO.StoreEmpty(gO[outputOffset], taskLse, emptyRows, writeLse, qHeadStride,
                                                    lseHeadStride);
                    }
                }
            }
        }
#endif
#ifdef __DAV_VEC__
        if (!qTnd || tokenStride != headsPerToken) {
            epilogueRescaleO.SetUnionOutput(headsPerToken, tokenStride, lseTokenStride);
        }
        epilogueOnlineSoftmax.InitTask(validRows, 1.0f);
#endif
        using Tile = PipelineTile;
        Tile pending[Mxfp4::P_STAGES];
        uint32_t sequence = 0U;
        Mxfp4::UnionBatchCursor cursor{};
        for (uint32_t taskId = core; taskId < taskCount; taskId += coreNum) {
            Mxfp4::UnionTaskInfo task{};
            uint32_t visible = 0U;
            if (!DecodeTask(taskId, params, tiling, cuQ, cuKv, gSequsedQ, gSequsedKv, gSparseIdx, gSparseCount,
                            gBlockTable, cursor, task, visible)) {
                continue;
            }
            // One resident Q layout per task. Group membership is local to each batch.
            const uint32_t firstQuery = bank * bankTokens;
            const uint32_t tokensInBank =
                task.queryTokens > firstQuery ? min(bankTokens, task.queryTokens - firstQuery) : 0U;
            const uint32_t taskBegin = sequence;
            if (task.tileCount != 0U) {
#ifdef __DAV_CUBE__
                auto query = tla::MakeTensor(gQ[task.qByteOffset], gQLayout, NpuArch::Arch::PositionGM{});
                if (stridedQuery) {
                    blockMmadQK.LoadUnionQuery(gQ[task.qByteOffset], task.queryTokens, bankTokens, headsPerToken,
                                               tokenStride, qHeadStride);
                    Mxfp4::CubeWaitBoth<PIPE_MTE1>(1U);
                    blockMmadQK.LoadResidentUnionQuery();
                    Mxfp4::CubePublishBoth<PIPE_MTE1>(1U);
                } else {
                    blockMmadQK.LoadQuery(query, gQScale[task.qByteOffset / Mxfp4::SCALE_GROUP_BYTES],
                                          tiling.groupSize);
                }
                blockMmadPV.InitializeValueScale(gVScale, task.vScaleOffset, task.vScalePairs,
                                                 kvHeadMajor ? HeadDim * 2U : tiling.kvHeads * HeadDim * 2U);
#endif
#ifdef __DAV_VEC__
                if (stridedQuery) {
                    // Query scale packing and the exact mask share one UB scratch area.
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID7);
                    PackQueryScale(gQScale[task.qByteOffset / Mxfp4::SCALE_GROUP_BYTES], bank, tokensInBank,
                                   tokenStride, qHeadStride);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID7);
                }
                for (uint32_t tile = 0; tile < (min(task.tileCount, Mxfp4::DESCRIPTOR_PRE_LAUNCH)); ++tile) {
                    PrepareTile(prepareOffsets, prepareKvScale, gKScale, gKvOffsets, gSparseIdx, gBlockTable, tiling,
                                task, tile, taskBegin);
                }
#endif
            }
            // Empty tasks occupy one queue position so their output is cleared
            // only after all preceding PV consumers have finished.
            for (uint32_t tileId = 0; tileId < (max(task.tileCount, 1U)); ++tileId, ++sequence) {
                auto& item = pending[sequence % Mxfp4::P_STAGES];
                // Keep only the fields needed by the delayed PV consumer.
                // Query addresses, sparse-list cursors and batch decoding
                // state belong to the producer and need no queue copy.
#ifdef __DAV_CUBE__
                item.kvByteOffset = task.kvByteOffset;
                item.vScaleOffset = task.vScaleOffset;
                item.kvTokens = task.kvTokens;
                item.vScalePairs = task.vScalePairs;
#endif
#ifdef __DAV_VEC__
                item.outputOffset = task.outputOffset;
                item.lseOffset = task.lseOffset;
                const uint64_t first = tokensInBank == 0U ? 0U : firstQuery;
                item.outputOffset += first * tokenStride * HeadDim;
                item.lseOffset += first * lseTokenStride;
                item.outputRows = tokensInBank * headsPerToken;
#endif
                item.tileCount = task.tileCount;
                item.tileId = tileId;
                if (task.tileCount != 0U) {
                    const uint32_t sSlot = 0U;
                    const uint32_t pSlot = sequence % Mxfp4::P_STAGES;
                    const uint32_t descriptorSlot = sequence % Mxfp4::DESCRIPTOR_STAGES;
                    const uint32_t tokens = min(KV, task.kvTokens - tileId * KV);
#ifdef __DAV_CUBE__
                    auto key = tla::MakeTensor(gK[task.kvByteOffset], gKVLayout, NpuArch::Arch::PositionGM{});
                    auto descriptor = gKvOffsets[static_cast<uint64_t>(descriptorSlot) * tiling.kvOffsetTileWords];
                    if (tileId == 0U) {
                        Mxfp4::CubeWaitBoth<PIPE_S>(static_cast<uint32_t>(Mxfp4::Flag::DESCRIPTOR_BASE) +
                                                    descriptorSlot);
                        blockMmadQK.LoadKey(key, gKScale[task.kvByteOffset / Mxfp4::SCALE_GROUP_BYTES], descriptor,
                                            groupWords, tokens, sequence);
                    }
                    Mxfp4::CubeWaitBoth<PIPE_FIX>(sSlot);
                    auto score = tla::MakeTensor(ubSTensor[sSlot], ubSLayout, NpuArch::Arch::PositionUB{});
                    blockMmadQK(key, gKScale[task.kvByteOffset / Mxfp4::SCALE_GROUP_BYTES], descriptor, groupWords,
                                tokens, score, sequence);
                    Mxfp4::CubePublishBoth<PIPE_FIX>(sSlot);
                    if (tileId + 1U < task.tileCount) {
                        const uint32_t nextSlot = (sequence + 1U) % Mxfp4::DESCRIPTOR_STAGES;
                        Mxfp4::CubeWaitBoth<PIPE_S>(static_cast<uint32_t>(Mxfp4::Flag::DESCRIPTOR_BASE) + nextSlot);
                        blockMmadQK.LoadKey(key, gKScale[task.kvByteOffset / Mxfp4::SCALE_GROUP_BYTES],
                                            gKvOffsets[static_cast<uint64_t>(nextSlot) * tiling.kvOffsetTileWords],
                                            groupWords, min(KV, task.kvTokens - (tileId + 1U) * KV), sequence + 1U);
                    }
#endif
#ifdef __DAV_VEC__
                    // Prefetch the mask before scale preparation. V returns this UB slot after masking S.
                    __ubuf__ int32_t* mask = nullptr;
                    // Match the compact PScale statistics stride for tiles with at most 128 KV columns.
                    const uint32_t dnColumns = tokens <= 128U ? 128U : KV;
                    AscendC::GlobalTensor<int32_t> gExactMask;
                    gExactMask.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(params.exactMask));
                    auto exactMaskUBTensor = resource.ubBuf.template GetBufferByByte<int32_t>(
                        RoundUp(ub.TOTAL_BYTES, NpuArch::BYTE_PER_BLK));
                    const uint64_t exactMaskTileOffset = task.sparseOffset * tiling.blockShapeY + tileId * KV;
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID7);
                    AscendC::DataCopyPad(exactMaskUBTensor, gExactMask[exactMaskTileOffset],
                                         AscendC::DataCopyExtParams{1U, tokens * 4U, 0, 0, 0},
                                         AscendC::DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
                    // Wait only for the mask DMA. Later KScale and descriptor
                    // transfers use separate storage and their own events.
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID7);
                    mask = reinterpret_cast<__ubuf__ int32_t*>(exactMaskUBTensor.GetPhyAddr());
                    if (PreferScaleLookahead(HeadDim, tiling.blockShapeY)) {
                        // Keep the first softmax on the critical path for a single
                        // task. A stream of tasks can prepare the next tile's scale
                        // before softmax and overlap it with Cube consumption.
                        if (scaleLookahead != 0U && tileId == 0U) {
                            prepareKvScale.PrepareTile(tokens, bank, tiling.blockShapeY, sequence);
                        }
                        const uint32_t scaleTile = tileId + scaleLookahead;
                        if (scaleTile < task.tileCount) {
                            prepareKvScale.PrepareTile(min(KV, task.kvTokens - scaleTile * KV), bank,
                                                       tiling.blockShapeY, sequence + scaleLookahead);
                        }
                    } else {
                        prepareKvScale.PrepareTile(tokens, bank, tiling.blockShapeY, sequence);
                    }
                    if (tileId + Mxfp4::DESCRIPTOR_PRE_LAUNCH < task.tileCount) {
                        PrepareTile(prepareOffsets, prepareKvScale, gKScale, gKvOffsets, gSparseIdx, gBlockTable,
                                    tiling, task, tileId + Mxfp4::DESCRIPTOR_PRE_LAUNCH, taskBegin);
                    }
                    AscendC::CrossCoreWaitFlag<4, PIPE_V>(sSlot);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID7);
                    auto scores = reinterpret_cast<__ubuf__ float*>(ubSTensor[sSlot].GetPhyAddr());
                    NpuArch::Epilogue::Block::GbsaMxfp4VF::MaskMaxDn(scores, mask, headsPerToken, dnColumns, tokens,
                                                                     firstQuery, tokensInBank, tiling.scaleValue);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID7);
                    AscendC::CrossCoreWaitFlag<4, PIPE_V>(static_cast<uint32_t>(Mxfp4::Flag::P_BASE) + pSlot);
                    const uint32_t statsSlot = sequence % Mxfp4::STATS_STAGES;
                    const auto& previousMax = epilogueComputePScale.BeginTile(statsSlot, tileId == 0U);
                    const uint32_t pRowOffset = bank * AlignUp(rows0, NpuArch::C0_NUM_PER_FRACTAL);
                    epilogueOnlineSoftmax(sSlot, sequence % 2U, statsSlot, tokens, l1PTensor[pSlot], pRowOffset,
                                          tiling.groupSize, previousMax, dnColumns);
                    AscendC::CrossCoreSetFlag<4, PIPE_V>(sSlot);
                    epilogueComputePScale(statsSlot, l1PScaleTensor[pSlot], bank, validRows, tiling.groupSize, tokens);
                    AscendC::CrossCoreSetFlag<4, PIPE_MTE3>(static_cast<uint32_t>(Mxfp4::Flag::P_BASE) + pSlot);
#endif
                }
#ifdef __DAV_CUBE__
                // The first PV only needs V0. Queue its L0/MMAD before
                // parsing and issuing the future V1/V2 descriptor lists.
                if (sequence == Mxfp4::PRE_LAUNCH) {
                    PrefetchValue(pending[0], 0U, blockMmadPV, gV, gKvOffsets, tiling, groupWords);
                }
#endif
                if (sequence >= Mxfp4::PRE_LAUNCH) {
                    const uint32_t consumer = sequence - Mxfp4::PRE_LAUNCH;
#ifdef __DAV_CUBE__
                    ConsumeTile(pending[consumer % Mxfp4::P_STAGES], consumer, blockMmadPV, gV, gVScale, gKvOffsets,
                                tiling, groupWords, ubPVLayout);
#endif
#ifdef __DAV_VEC__
                    ConsumeTile(pending[consumer % Mxfp4::P_STAGES], consumer, epilogueRescaleO, epilogueOnlineSoftmax,
                                prepareKvScale, gO, gLse, tiling, validRows, rowOffset);
#endif
                }
#ifdef __DAV_CUBE__
                if (sequence == Mxfp4::PRE_LAUNCH) {
                    PrefetchValue(pending[1], 1U, blockMmadPV, gV, gKvOffsets, tiling, groupWords);
                }
                if (sequence >= Mxfp4::PRE_LAUNCH) {
                    PrefetchValue(pending[sequence % Mxfp4::P_STAGES], sequence, blockMmadPV, gV, gKvOffsets, tiling,
                                  groupWords);
                }
#endif
                // UB reuse is protected at each consumer; future descriptor
                // work need not wait for this iteration's entire Vector queue.
            }
        }
        // Only the end of the whole core stream drains the remaining tiles.
        for (uint32_t consumer = sequence > Mxfp4::PRE_LAUNCH ? sequence - Mxfp4::PRE_LAUNCH : 0U; consumer < sequence;
             ++consumer) {
#ifdef __DAV_CUBE__
            if (sequence <= Mxfp4::PRE_LAUNCH) {
                PrefetchValue(pending[consumer % Mxfp4::P_STAGES], consumer, blockMmadPV, gV, gKvOffsets, tiling,
                              groupWords);
            }
            ConsumeTile(pending[consumer % Mxfp4::P_STAGES], consumer, blockMmadPV, gV, gVScale, gKvOffsets, tiling,
                        groupWords, ubPVLayout);
#endif
#ifdef __DAV_VEC__
            ConsumeTile(pending[consumer % Mxfp4::P_STAGES], consumer, epilogueRescaleO, epilogueOnlineSoftmax,
                        prepareKvScale, gO, gLse, tiling, validRows, rowOffset);
#endif
        }
#ifdef __DAV_CUBE__
        Mxfp4::CubeWaitBoth<PIPE_FIX>(0U);
        if (!stridedQuery) {
            Mxfp4::CubeWaitBoth<PIPE_FIX>(1U);
        }
        for (uint32_t slot = 0; slot < ub.PV_SLOTS; ++slot) {
            Mxfp4::CubeWaitBoth<PIPE_FIX>(static_cast<uint32_t>(Mxfp4::Flag::PV) + slot);
        }
        blockMmadQK.FreeEventID();
        blockMmadPV.FreeEventID();
#endif
#ifdef __DAV_VEC__
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID7);
        if (stridedQuery) {
            AscendC::CrossCoreWaitFlag<4, PIPE_MTE3>(1U);
        }
        for (uint32_t slot = 0; slot < Mxfp4::DESCRIPTOR_STAGES; ++slot) {
            AscendC::CrossCoreWaitFlag<4, PIPE_S>(static_cast<uint32_t>(Mxfp4::Flag::DESCRIPTOR_BASE) + slot);
        }
        for (uint32_t slot = 0; slot < Mxfp4::P_STAGES; ++slot) {
            AscendC::CrossCoreWaitFlag<4, PIPE_V>(static_cast<uint32_t>(Mxfp4::Flag::P_BASE) + slot);
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID5);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID6);
#endif
        AscendC::PipeBarrier<PIPE_ALL>();
    }

#ifdef __DAV_CUBE__
    template <class Tile>
    __aicore__ inline void PrefetchValue(const Tile& item, uint32_t sequence, BlockMmadPV& block,
                                         const AscendC::GlobalTensor<ElementStorage>& value,
                                         const AscendC::GlobalTensor<uint64_t>& descriptors,
                                         const GenericBlockSparseAttn::GenericBlockSparseAttentionTilingData& tiling,
                                         uint32_t groupWords)
    {
        if (item.tileCount == 0U) {
            return;
        }
        const uint32_t slot = sequence % Mxfp4::DESCRIPTOR_STAGES;
        auto layout = MakeKvLayout(tiling);
        auto tensor = tla::MakeTensor(value[item.kvByteOffset], layout, NpuArch::Arch::PositionGM{});
        block.LoadValue(tensor, descriptors[static_cast<uint64_t>(slot) * tiling.kvOffsetTileWords], groupWords,
                        min(KV, item.kvTokens - item.tileId * KV), sequence);
    }

    template <class PVLayout, class Tile>
    __aicore__ inline void ConsumeTile(const Tile& item, uint32_t sequence, BlockMmadPV& block,
                                       const AscendC::GlobalTensor<ElementStorage>& value,
                                       const AscendC::GlobalTensor<uint8_t>& scale,
                                       const AscendC::GlobalTensor<uint64_t>& descriptors,
                                       const GenericBlockSparseAttn::GenericBlockSparseAttentionTilingData& tiling,
                                       uint32_t groupWords, const PVLayout& pvLayout)
    {
        const auto& task = item;
        if (task.tileCount == 0U) {
            return;
        }
        const uint32_t pSlot = sequence % Mxfp4::P_STAGES;
        const uint32_t descriptorSlot = sequence % Mxfp4::DESCRIPTOR_STAGES;
        const uint32_t pvSlot = sequence % ub.PV_SLOTS;
        const uint32_t pvFlag = static_cast<uint32_t>(Mxfp4::Flag::PV) + pvSlot;
        if (item.tileId == 0U) {
            block.LoadValueScale(scale, task.vScaleOffset, task.vScalePairs,
                                 kvHeadMajor ? HeadDim * 2U : tiling.kvHeads * HeadDim * 2U);
        }
        Mxfp4::CubeWaitBoth<PIPE_MTE1>(static_cast<uint32_t>(Mxfp4::Flag::P_BASE) + pSlot);
        auto valueLayout = MakeKvLayout(tiling);
        auto tensor = tla::MakeTensor(value[task.kvByteOffset], valueLayout, NpuArch::Arch::PositionGM{});
        auto output = tla::MakeTensor(ubOTmpTensor[pvSlot], pvLayout, NpuArch::Arch::PositionUB{});
        block(tensor, descriptors[static_cast<uint64_t>(descriptorSlot) * tiling.kvOffsetTileWords], groupWords,
              min(KV, task.kvTokens - item.tileId * KV), sequence, tiling.groupSize, output, pvFlag);
        Mxfp4::CubePublishBoth<PIPE_MTE1>(static_cast<uint32_t>(Mxfp4::Flag::DESCRIPTOR_BASE) + descriptorSlot);
        Mxfp4::CubePublishBoth<PIPE_MTE1>(static_cast<uint32_t>(Mxfp4::Flag::P_BASE) + pSlot);
        Mxfp4::CubePublishBoth<PIPE_FIX>(pvFlag);
    }
#endif
#ifdef __DAV_VEC__
    template <class Tile>
    __aicore__ inline void ConsumeTile(const Tile& item, uint32_t sequence, EpilogueRescaleO& epilogue,
                                       EpilogueOnlineSoftmax& frontend, EpiloguePrepareKvScale& prepareScale,
                                       const AscendC::GlobalTensor<ElementO>& output,
                                       const AscendC::GlobalTensor<ElementLse>& lse,
                                       const GenericBlockSparseAttn::GenericBlockSparseAttentionTilingData& tiling,
                                       uint32_t rows, uint32_t rowOffset)
    {
        const auto& task = item;
        const uint32_t outputRows = item.outputRows;
        if (task.tileCount <= 1U) {
            const uint32_t headStride = qHeadMajor ? tiling.qSeqCapacity : 1U;
            const uint32_t lseStride = qTnd ? 1U : tiling.qSeqCapacity;
            auto taskOutput = output[task.outputOffset + static_cast<uint64_t>(rowOffset) * headStride * HeadDim];
            auto taskLse = lse;
            if (writeLse) {
                taskLse = lse[task.lseOffset + static_cast<uint64_t>(rowOffset) * lseStride];
            }
            if (task.tileCount == 0U) {
                epilogue.StoreEmpty(taskOutput, taskLse, outputRows, writeLse, headStride, lseStride);
            } else {
                const uint32_t pvSlot = sequence % ub.PV_SLOTS;
                const uint32_t flag = static_cast<uint32_t>(Mxfp4::Flag::PV) + pvSlot;
                AscendC::CrossCoreWaitFlag<4, PIPE_V>(flag);
                epilogue.StoreTile(taskOutput, taskLse, outputRows, writeLse, headStride, lseStride,
                                   sequence % Mxfp4::STATS_STAGES, pvSlot);
                AscendC::CrossCoreSetFlag<4, PIPE_V>(flag);
            }
            frontend.InvalidatePadding();
            return;
        }
        if (item.tileId == 0U) {
            epilogue.BeginTask(rows, false);
        }
        if (task.tileCount != 0U) {
            const uint32_t pvSlot = sequence % ub.PV_SLOTS;
            const uint32_t flag = static_cast<uint32_t>(Mxfp4::Flag::PV) + pvSlot;
            AscendC::CrossCoreWaitFlag<4, PIPE_V>(flag);
            const bool saveMax = item.tileId + 1U == task.tileCount && writeLse;
            epilogue.ConsumeTile(sequence % Mxfp4::STATS_STAGES, pvSlot, rows, saveMax);
            AscendC::CrossCoreSetFlag<4, PIPE_V>(flag);
        }
        if (item.tileId + 1U >= task.tileCount) {
            // LSE has its own source buffer; output conversion retains the
            // frontend's MTE3->V credits while reusing P storage.
            auto taskLse = lse;
            if (writeLse) {
                taskLse = lse[task.lseOffset + static_cast<uint64_t>(rowOffset) * (qTnd ? 1U : tiling.qSeqCapacity)];
            }
            const uint32_t headStride = qHeadMajor ? tiling.qSeqCapacity : 1U;
            epilogue.Store(output[task.outputOffset + static_cast<uint64_t>(rowOffset) * headStride * HeadDim], taskLse,
                           outputRows, writeLse, headStride, qTnd ? 1U : tiling.qSeqCapacity);
            // NormalizeCallVF has overwritten P storage, including padding.
            frontend.InvalidatePadding();
        }
    }
#endif

    bool qTnd = false;
    bool qHeadMajor = false;
    bool kvHeadMajor = false;

    template <typename CuTensor, typename UsedTensor>
    __aicore__ inline void ReadSeq(CuTensor& cu, UsedTensor& used, bool hasUsed, uint32_t batch, BatchSeqInfo& seq,
                                   uint32_t capacity)
    {
        // Dense Q and KV always have the same layout.
        if (qTnd) {
            ReadBatchSeqInfo<Format::TND>(cu, used, hasUsed, batch, seq, capacity);
        } else {
            ReadBatchSeqInfo<Format::BSND>(cu, used, hasUsed, batch, seq, capacity);
        }
    }

    __aicore__ inline uint64_t TensorOffset(const BatchSeqInfo& seq, uint32_t token, uint32_t head, uint32_t heads,
                                            uint32_t dim)
    {
        return qHeadMajor ? GetTensorOffset<Format::BNSD>(seq, token, head, heads, dim) :
                            GetTensorOffset<Format::BSND>(seq, token, head, heads, dim);
    }

    __aicore__ inline uint64_t LseOffset(const BatchSeqInfo& seq, uint32_t token, uint32_t head, uint32_t heads)
    {
        return qTnd ? GetLseOffset<Format::TND>(seq, token, head, heads) :
                      GetLseOffset<Format::BSND>(seq, token, head, heads);
    }

    __aicore__ inline uint64_t KvTokenStride(uint32_t heads)
    {
        return static_cast<uint64_t>(FixedKvStride || kvHeadMajor ? 1U : heads) * (HeadDim / 2U);
    }

    bool writeLse = false;
    __aicore__ inline bool DecodeTask(uint32_t taskId, const Mxfp4::UnionKernelParams& params,
                                      const GenericBlockSparseAttn::GenericBlockSparseAttentionTilingData& tiling,
                                      AscendC::GlobalTensor<int64_t>& cuQ, AscendC::GlobalTensor<int64_t>& cuKv,
                                      AscendC::GlobalTensor<int32_t>& gSequsedQ,
                                      AscendC::GlobalTensor<int32_t>& gSequsedKv,
                                      AscendC::GlobalTensor<int32_t>& gSparseIdx,
                                      AscendC::GlobalTensor<int32_t>& gSparseCount,
                                      AscendC::GlobalTensor<int32_t>& blockTable, Mxfp4::UnionBatchCursor& cursor,
                                      Mxfp4::UnionTaskInfo& task, uint32_t& visible)
    {
        // Round-robin tasks enumerate all KV heads of a query group before the next group.
        task.kvHead = taskId % tiling.kvHeads;
        const uint32_t globalGroup = taskId / tiling.kvHeads;
        auto& qSeq = cursor.qSeq;
        auto& kvSeq = cursor.kvSeq;
        while (globalGroup >= cursor.groupEnd) {
            if (cursor.nextBatch >= tiling.batch) {
                return false;
            }
            const uint32_t batch = cursor.nextBatch++;
            ReadSeq(cuQ, gSequsedQ, params.sequsedQ != nullptr, batch, qSeq, tiling.qSeqCapacity);
            if (qSeq.actualLen > qSeq.storageLen) {
                return false;
            }
            cursor.groupBase = cursor.groupEnd;
            cursor.groupEnd += (qSeq.actualLen + tiling.blockShapeX - 1U) / tiling.blockShapeX;
            if constexpr (IsPaged) {
                kvSeq.actualLen = static_cast<uint32_t>(gSequsedKv.GetValue(batch));
                if (kvSeq.actualLen != 0U && globalGroup < cursor.groupEnd) {
                    cursor.firstPage = blockTable.GetValue(static_cast<uint64_t>(batch) * tiling.maxBlocksPerBatch);
                }
            } else {
                // VScale pairs are padded separately for every TND sequence, including skipped batches.
                if (qTnd) {
                    cursor.kvPairBase += (kvSeq.storageLen + NpuArch::MX_BASEK_FACTOR - 1U) / NpuArch::MX_BASEK_FACTOR;
                }
                ReadSeq(cuKv, gSequsedKv, params.sequsedKv != nullptr, batch, kvSeq, tiling.kvSeqCapacity);
            }
        }
        task.batch = cursor.nextBatch - 1U;
        const uint32_t group = globalGroup - cursor.groupBase;
        task.qTokenInBatch = group * tiling.blockShapeX;
        task.queryTokens = min(tiling.blockShapeX, qSeq.actualLen - task.qTokenInBatch);
        task.qStorageToken = qSeq.storageStart + task.qTokenInBatch;
        const uint32_t qHead = task.kvHead * headsPerToken;
        task.qByteOffset = TensorOffset(qSeq, task.qTokenInBatch, qHead, tiling.numHeads, HeadDim) / 2;
        task.outputOffset = task.qByteOffset * 2;
        task.lseOffset = LseOffset(qSeq, task.qTokenInBatch, qHead, tiling.numHeads);
        if constexpr (IsPaged) {
            task.kvByteOffset =
                static_cast<uint64_t>(task.kvHead) * (kvHeadMajor ? tiling.blockSize : 1U) * (HeadDim / 2U);
            task.vScalePairs = tiling.blockSize / NpuArch::MX_BASEK_FACTOR;
            if (kvSeq.actualLen != 0U) {
                const uint64_t page = cursor.firstPage;
                task.vScaleOffset =
                    page * tiling.vScaleStride0 + task.kvHead * (kvHeadMajor ? task.vScalePairs : 1U) * HeadDim * 2U;
            }
        } else {
            task.kvByteOffset = TensorOffset(kvSeq, 0, task.kvHead, tiling.kvHeads, HeadDim) / 2;
            task.vScalePairs = (kvSeq.storageLen + NpuArch::MX_BASEK_FACTOR - 1U) / NpuArch::MX_BASEK_FACTOR;
            const uint64_t pairBase = qTnd ? cursor.kvPairBase : static_cast<uint64_t>(task.batch) * task.vScalePairs;
            task.vScaleOffset =
                (pairBase * tiling.kvHeads + task.kvHead * (kvHeadMajor ? task.vScalePairs : 1U)) * HeadDim * 2U;
        }
        task.sparseOffset = (static_cast<uint64_t>(task.kvHead) * tiling.qBlockNum + globalGroup) * tiling.topK;
        task.explicitBlocks = static_cast<uint32_t>(
            gSparseCount.GetValue(static_cast<uint64_t>(task.kvHead) * tiling.qBlockNum + globalGroup));
        visible = kvSeq.actualLen;
        if (visible == 0U) {
            visible = 0U;
            task.explicitBlocks = 0U;
            return true;
        }
        uint32_t blocks = task.explicitBlocks;
        auto indices = gSparseIdx[task.sparseOffset];
        CalcSparseKvSize<false>(indices, task.explicitBlocks, 0U, blocks, tiling.blockShapeY, visible, task.kvTokens);
        task.tileCount = (task.kvTokens + KV - 1U) / KV;
        return true;
    }

    __aicore__ inline auto MakeKvLayout(const GenericBlockSparseAttn::GenericBlockSparseAttentionTilingData& tiling)
    {
        return tla::MakeLayout(tla::MakeShape(tiling.kvSeqCapacity, HeadDim / 2),
                               tla::MakeStride(KvTokenStride(tiling.kvHeads), tla::Int<1>{}));
    }

    __aicore__ inline void InitCrossCoreDstBuf()
    {
        for (uint32_t i = 0; i < 2; ++i) {
            ubSTensor[i] = resource.ubBuf.template GetBufferByByte<float>(Ub::S_OFFSET + i * ub.S_SLOT_BYTES);
        }
        for (uint32_t i = 0; i < Mxfp4::P_STAGES; ++i) {
            l1PTensor[i] = resource.l1Buf.template GetBufferByByte<uint8_t>(l1.P_OFFSET + i * l1.P_SLOT_BYTES);
            l1PScaleTensor[i] =
                resource.l1Buf.template GetBufferByByte<uint8_t>(l1.PSCALE_OFFSET + i * l1.PSCALE_SLOT_BYTES);
        }
        for (uint32_t slot = 0; slot < ub.PV_SLOTS; ++slot) {
            ubOTmpTensor[slot] = resource.ubBuf.template GetBufferByByte<float>(ub.PV_OFFSET + slot * ub.PV_SLOT_BYTES);
        }
    }

#ifdef __DAV_VEC__
    __aicore__ inline void PrepareTile(EpiloguePrepareOffsets& prepareOffsets, EpiloguePrepareKvScale& prepareScale,
                                       const AscendC::GlobalTensor<uint8_t>& keyScale,
                                       const AscendC::GlobalTensor<uint64_t>& descriptors,
                                       const AscendC::GlobalTensor<int32_t>& sparseIndices,
                                       const AscendC::GlobalTensor<int32_t>& blockTable,
                                       const GenericBlockSparseAttn::GenericBlockSparseAttentionTilingData& tiling,
                                       const Mxfp4::UnionTaskInfo& task, uint32_t tileId, uint32_t taskBegin)
    {
        const uint32_t slot = (taskBegin + tileId) % Mxfp4::DESCRIPTOR_STAGES;
        // The delayed PV also reads these records. A scalar wait protects GM
        // writes even when Vector instructions have not reached their waits.
        AscendC::CrossCoreWaitFlag<4, PIPE_S>(static_cast<uint32_t>(Mxfp4::Flag::DESCRIPTOR_BASE) + slot);
        const uint32_t tokens = min(KV, task.kvTokens - tileId * KV);
        prepareScale.BeginTile(keyScale[task.kvByteOffset / Mxfp4::SCALE_GROUP_BYTES], taskBegin + tileId,
                               tiling.blockShapeY, IsPaged ? tiling.blockSize : tiling.kvSeqCapacity,
                               KvTokenStride(tiling.kvHeads));
        // Contiguous Q implies a single KV head. Keep its direct KScale copy path.
        prepareOffsets.template operator()<StridedPages, true, StridedQuery>(
            descriptors[static_cast<uint64_t>(slot) * tiling.kvOffsetTileWords],
            sparseIndices[task.sparseOffset].GetPhyAddr(),
            IsPaged ? blockTable[static_cast<uint64_t>(task.batch) * tiling.maxBlocksPerBatch].GetPhyAddr() : nullptr,
            tileId, tokens, task.explicitBlocks, task.residualBlock, prepareScale);
        AscendC::CrossCoreSetFlag<4, PIPE_MTE3>(static_cast<uint32_t>(Mxfp4::Flag::DESCRIPTOR_BASE) + slot);
    }

    __aicore__ inline void InitializeVectorMailboxes(bool stridedQuery)
    {
        AscendC::CrossCoreSetFlag<4, PIPE_V>(0U);
        if (!stridedQuery) {
            AscendC::CrossCoreSetFlag<4, PIPE_V>(1U);
        }
        for (uint32_t slot = 0; slot < ub.PV_SLOTS; ++slot) {
            AscendC::CrossCoreSetFlag<4, PIPE_V>(static_cast<uint32_t>(Mxfp4::Flag::PV) + slot);
        }
    }

#endif
    Resource resource;
    AscendC::LocalTensor<float> ubSTensor[2], ubOTmpTensor[2];
    AscendC::LocalTensor<uint8_t> l1PTensor[Mxfp4::P_STAGES], l1PScaleTensor[Mxfp4::P_STAGES];
};

// Keep Union entry alignment independent of the preceding specialization's code size.
template <uint32_t D, class OutputT, bool IsPaged, bool StridedQuery, bool StridedPages = false,
          bool FixedKvStride = false>
__aicore__ __attribute__((noinline, aligned(128))) static void GbsaInferMxfp4UnionHead(
    const Mxfp4::UnionKernelParams& params)
{
    using namespace NpuArch;
    GET_TILING_DATA_WITH_STRUCT(GenericBlockSparseAttn::GenericBlockSparseAttentionTilingData, data, params.tiling);
    const uint32_t Q = data.baseTileInfo.qBaseTile;
    const uint32_t KV = data.baseTileInfo.kvBaseTile;
    static_assert(D == 192U || D == 256U, "Unsupported MXFP4 head size");
    if (data.groupSize == 0U || data.groupSize > 16U || KV != (Q == 128U ? 128U : 256U)) {
        return;
    }
    using ArchTag = Arch::AtlasA5;
    using ElementQ = fp4x2_e2m1_t;
    using ElementK = fp4x2_e2m1_t;
    using ElementP = fp4x2_e2m1_t;
    using ElementV = fp4x2_e2m1_t;
    using ElementS = float;
    using ElementOTmp = float;
    using ElementO = OutputT;
    using LayoutP = layout::zN;

    // MXFP4 storage and compute extents use the host-selected runtime tiles.
    // Keep the BlockMmad interface, with dynamic dimension carrier types.
    using L1TileShapeQK = tla::Shape<uint32_t, uint32_t, uint32_t>;
    using L0TileShapeQK = tla::Shape<uint32_t, uint32_t, uint32_t>;
    using L1TileShapePV = tla::Shape<uint32_t, uint32_t, uint32_t>;
    using L0TileShapePV = tla::Shape<uint32_t, uint32_t, uint32_t>;
    using DispatchPolicyQK = Gemm::MmadAtlasA5GbsaQKMxfp4<IsPaged, true>;
    using DispatchPolicyPV = Gemm::MmadAtlasA5GbsaPVMxfp4<IsPaged>;
    using TileCopyQK = Gemm::Tile::PackedTileCopyMxfp4<IsPaged, false>;
    using TileCopyPV = Gemm::Tile::PackedTileCopyMxfp4<IsPaged, true>;
    using TileMmadQK = Gemm::Tile::TileMmadTla<ArchTag, ElementQ, typename TileCopyQK::LayoutTagL1A>;
    using TileMmadPV = Gemm::Tile::TileMmadTla<ArchTag, ElementP, LayoutP>;
    using BlockMmadQK = Gemm::Block::BlockMmadTla<DispatchPolicyQK, L1TileShapeQK, L0TileShapeQK, ElementQ, ElementK,
                                                  ElementS, void, TileCopyQK, TileMmadQK>;
    using BlockMmadPV = Gemm::Block::BlockMmadTla<DispatchPolicyPV, L1TileShapePV, L0TileShapePV, ElementP, ElementV,
                                                  ElementOTmp, void, TileCopyPV, TileMmadPV>;
    using DispatchPolicySoftmax = Epilogue::EpilogueAtlasA5Mxfp4Softmax;
    using EpilogueOnlineSoftmax = Epilogue::Block::BlockEpilogue<DispatchPolicySoftmax>;
    using DispatchPolicyPScale = Epilogue::EpilogueAtlasA5Mxfp4PScale;
    using EpilogueComputePScale = Epilogue::Block::BlockEpilogue<DispatchPolicyPScale>;
    using DispatchPolicyRescaleO = Epilogue::EpilogueAtlasA5Mxfp4RescaleO;
    using EpilogueRescaleO =
        Epilogue::Block::BlockEpilogue<DispatchPolicyRescaleO, ElementO, Epilogue::Block::Mxfp4UnionOutput>;
    using DispatchPolicyPrepareKvScale = Epilogue::EpilogueAtlasA5Mxfp4KvScale<IsPaged>;
    using EpiloguePrepareKvScale = Epilogue::Block::BlockEpilogue<DispatchPolicyPrepareKvScale>;
    using DispatchPolicyPrepareOffsets = Epilogue::EpilogueAtlasA5PrepareKvOffsetsMxfp4<IsPaged, false>;
    using EpiloguePrepareOffsets = Epilogue::Block::BlockEpilogue<DispatchPolicyPrepareOffsets>;
    using Kernel = GbsaMxfp4UnionKernelArch35<BlockMmadQK, BlockMmadPV, EpilogueOnlineSoftmax, EpilogueComputePScale,
                                              EpilogueRescaleO, EpiloguePrepareOffsets, EpiloguePrepareKvScale, D,
                                              StridedQuery, StridedPages, FixedKvStride>;
    Kernel kernel(Q, KV);
    kernel(params);
}

template <uint32_t D, class OutputT, bool IsPaged, bool StridedQuery>
__aicore__ inline void GbsaDispatchMxfp4UnionHead(
    const Mxfp4::UnionKernelParams& params, const GenericBlockSparseAttn::GenericBlockSparseAttentionTilingData& data)
{
#ifdef __DAV_VEC__
    if constexpr (IsPaged) {
        if (data.kStride0 != data.vStride0 || data.kStride0 / NpuArch::MX_SCALE_GROUP_NUM != data.kScaleStride0) {
            // PA_BNBD and single-head KV store adjacent tokens contiguously within a page.
            if (data.kvLayout == Mxfp4::LAYOUT_PA_BNBD || data.kvHeads == 1U) {
                GbsaInferMxfp4UnionHead<D, OutputT, IsPaged, StridedQuery, true, true>(params);
                return;
            }
            GbsaInferMxfp4UnionHead<D, OutputT, IsPaged, StridedQuery, true>(params);
            return;
        }
    }
#endif
    GbsaInferMxfp4UnionHead<D, OutputT, IsPaged, StridedQuery>(params);
}

template <class OutputT, bool IsPaged>
__aicore__ inline void GbsaInferInterfaceMxfp4Union(const Mxfp4::UnionKernelParams& params)
{
    GET_TILING_DATA_WITH_STRUCT(GenericBlockSparseAttn::GenericBlockSparseAttentionTilingData, data, params.tiling);
    // Both cores select the same Q transfer and mailbox protocol once per launch.
    const uint32_t vecRows = AlignUp(data.baseTileInfo.qBaseTile / 2U, NpuArch::C0_NUM_PER_FRACTAL);
    const bool contiguous =
        data.qLayout != Mxfp4::LAYOUT_BNSD && data.numHeads == data.groupSize &&
        data.groupSize * (data.blockShapeX / 2U) == vecRows && params.sequsedQ == nullptr &&
        (data.qLayout == Mxfp4::LAYOUT_TND ? (data.batch == 1U && data.totalQTokens % data.blockShapeX == 0U) :
                                             data.qSeqCapacity % data.blockShapeX == 0U);
    if (data.embeddingSize == 192U) {
        if (contiguous) {
            GbsaDispatchMxfp4UnionHead<192U, OutputT, IsPaged, false>(params, data);
        } else {
            GbsaDispatchMxfp4UnionHead<192U, OutputT, IsPaged, true>(params, data);
        }
    } else {
        if (contiguous) {
            GbsaDispatchMxfp4UnionHead<256U, OutputT, IsPaged, false>(params, data);
        } else {
            GbsaDispatchMxfp4UnionHead<256U, OutputT, IsPaged, true>(params, data);
        }
    }
}

} // namespace GbsaKernelArch35
#endif // GENERIC_BLOCK_SPARSE_ATTENTION_KERNEL_ARCH35_MXFP4_UNION_H
