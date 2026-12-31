/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file generic_block_sparse_attention_kernel_interface.cpp
 * \brief Generic Sparse Attention Kernel Interface
 */
// The including entry file has already included the tiling-key definitions.

#include "kernel_operator.h"
#include "generic_block_sparse_attention_tilingkey.h"
#if (__CCE_AICORE__ == 220)
#include "arch22/generic_block_sparse_attention_kernel_arch22.h"
#include "arch22/generic_block_sparse_attention_kernel_arch22_union.h"
#include "arch22/generic_block_sparse_attention_kernel_arch22_full_quant_union.h"
#endif
#if (__CCE_AICORE__ == 310)
#include "arch35/generic_block_sparse_attention_kernel_arch35.h"
#include "arch35/generic_block_sparse_attention_kernel_arch35_union.h"
#if (!defined(ORIG_DTYPE_QUERY) || ORIG_DTYPE_QUERY == -1 || ORIG_DTYPE_QUERY == DT_FLOAT8_E4M3FN) && \
    (!defined(ORIG_DTYPE_KEY) || ORIG_DTYPE_KEY == -1 || ORIG_DTYPE_KEY == DT_FLOAT8_E4M3FN)
#if !defined(TILING_KEY_VAR) || GBSA_IS_MXFP8_UNION_KEY
#include "arch35/generic_block_sparse_attention_kernel_arch35_mxfp8_union.h"
#include "attn_infra/epilogue/block/gbsa_block_epilogue_prepare_k_scale_arch35_mxfp8_union.hpp"
#include "attn_infra/epilogue/block/gbsa_block_epilogue_rescale_o_arch35_mxfp8_union.hpp"
#include "attn_infra/epilogue/block/gbsa_block_epilogue_online_softmax_arch35_mxfp8_union.hpp"
#include "attn_infra/gemm/block/gbsa_block_mmad_pv_arch35_mxfp8.hpp"
#include "attn_infra/gemm/block/gbsa_block_mmad_qk_arch35_mxfp8_union.hpp"
#include "attn_infra/epilogue/block/gbsa_block_epilogue_prepare_kv_mxfp8_union_arch35.hpp"
#endif // MXFP8 Union components
#if !defined(TILING_KEY_VAR) || \
    (GBSA_MXFP8_LAYOUT_KEY >= 9250002900000020ULL && GBSA_MXFP8_LAYOUT_KEY <= 9250002900000021ULL) || \
    (GBSA_MXFP8_LAYOUT_KEY >= 9250002900000032ULL && GBSA_MXFP8_LAYOUT_KEY <= 9250002900000033ULL) || \
    (GBSA_MXFP8_LAYOUT_KEY >= 9250002900000040ULL && GBSA_MXFP8_LAYOUT_KEY <= 9250002900000047ULL) || \
    (GBSA_MXFP8_LAYOUT_KEY >= 9250002900000050ULL && GBSA_MXFP8_LAYOUT_KEY <= 9250002900000055ULL)
#include "arch35/generic_block_sparse_attention_kernel_arch35_mxfp8_full_quant.h"
#include "attn_infra/epilogue/block/gbsa_block_epilogue_prepare_k_scale_arch35_mxfp8.hpp"
#include "attn_infra/epilogue/block/gbsa_block_epilogue_rescale_o_arch35_mxfp8.hpp"
#include "attn_infra/epilogue/block/gbsa_block_epilogue_online_softmax_arch35_mxfp8.hpp"
#include "attn_infra/gemm/block/gbsa_block_mmad_pv_arch35_mxfp8.hpp"
#include "attn_infra/gemm/block/gbsa_block_mmad_qk_arch35_mxfp8.hpp"
#include "attn_infra/epilogue/block/gbsa_block_epilogue_prepare_kv_mxfp8_arch35.hpp"

#endif // Full KV512 MXFP8 components
#endif // MXFP8 input dtypes

#if defined(ORIG_DTYPE_QUERY) && defined(ORIG_DTYPE_KEY) && (ORIG_DTYPE_QUERY == DT_FLOAT8_E4M3FN) && \
    (ORIG_DTYPE_KEY == DT_FLOAT4_E2M1)
#include "arch35/generic_block_sparse_attention_kernel_arch35_a8c4.h"
#endif
#if defined(ORIG_DTYPE_QUERY) && defined(ORIG_DTYPE_KEY) && (ORIG_DTYPE_QUERY == DT_FLOAT4_E2M1) && \
    (ORIG_DTYPE_KEY == DT_FLOAT4_E2M1)
#if GBSA_IS_MXFP4_UNION_KEY
#include "arch35/generic_block_sparse_attention_kernel_arch35_mxfp4_union.h"
#else
#include "arch35/generic_block_sparse_attention_kernel_arch35_mxfp4_full_quant.h"
#endif
#endif // MXFP4-only headers
#endif

using namespace NpuArch;

#if (__CCE_AICORE__ == 220)

using namespace GbsaKernelArch22;

template <class InDtype, class SMDtype, class REDtype, Epilogue::LseMode lseMode, bool isPaged, bool hasResidualBlock,
          bool useKvTile512>
__aicore__ inline void GbsaInferIntfRegularArch22Impl(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR sparseBlockIdx,
                                                      GM_ADDR sparseBlockCount, GM_ADDR metaData, GM_ADDR cuSeqLengths,
                                                      GM_ADDR cuSeqLengthsKv, GM_ADDR sequsedQ, GM_ADDR sequsedKv,
                                                      GM_ADDR blockTable, GM_ADDR o, GM_ADDR softmaxLse,
                                                      GM_ADDR workspace, GM_ADDR tiling)
{
    using ArchTag = Arch::AtlasA2;
    using ElementQ = InDtype;
    using ElementK = InDtype;
    using ElementV = InDtype;
    using ElementS = SMDtype;
    using ElementP = InDtype;
    using ElementO = InDtype;
    using ElementOTmp = REDtype;

    using LayoutQ = layout::RowMajor;
    using LayoutK = layout::ColumnMajor;
    using LayoutS = layout::RowMajor;
    using LayoutP = layout::RowMajor;
    using LayoutV = layout::RowMajor;
    using LayoutO = layout::RowMajor;
    using LayoutOTmp = layout::RowMajor;

    // QK matmul
    // Like A5 for D=256, ping-pong K in 128-token chunks so a full P and V tile fit in L1.
    using L1TileShapeQK = std::conditional_t<useKvTile512, GemmShape<16, 128, 128>, GemmShape<128, 128, 128>>;
    using L0TileShapeQK = L1TileShapeQK;
    using DispatchPolicyQK = Gemm::MmadAtlasA2SFAIQK<isPaged, false, hasResidualBlock>;
    using QType = Gemm::GemmType<ElementQ, LayoutQ>;
    using KType = Gemm::GemmType<ElementK, LayoutK>;
    using SType = Gemm::GemmType<ElementS, LayoutS>;
    using BlockMmadQK = Gemm::Block::BlockMmad<DispatchPolicyQK, L1TileShapeQK, L0TileShapeQK, QType, KType, SType>;

    // Online softmax
    using PType = Gemm::GemmType<ElementP, LayoutP>;
    using DispatchPolicyOnlineSoftmax = Epilogue::EpilogueAtlasA2OnlineSoftmax<lseMode, SMDtype>;
    using MaskType = Gemm::GemmType<int8_t, layout::RowMajor>;
    using EpilogueOnlineSoftmax = Epilogue::Block::BlockEpilogue<DispatchPolicyOnlineSoftmax, PType, SType, MaskType>;

    // PV matmul
    using L1TileShapePV =
        std::conditional_t<useKvTile512, GemmShape<16, 128, GbsaSparsePairCopy::KV_COPY_MAX_TILE_TOKENS>,
                           GemmShape<128, 128, 256>>;
    using L0TileShapePV = std::conditional_t<useKvTile512, GemmShape<16, 128, 128>, GemmShape<128, 128, 128>>;
    using DispatchPolicyPV = Gemm::MmadAtlasA2SFAIPV<isPaged, false, hasResidualBlock>;
    using VType = Gemm::GemmType<ElementV, LayoutV>;
    using OTmpType = Gemm::GemmType<ElementOTmp, LayoutOTmp>;
    using BlockMmadPV = Gemm::Block::BlockMmad<DispatchPolicyPV, L1TileShapePV, L0TileShapePV, PType, VType, OTmpType>;

    // Rescale O (REDtype=float → high-prec rescale; Softmax online gm/dm/gl are float)
    using DispatchPolicyRescaleO = Epilogue::EpilogueAtlasA2RescaleO<lseMode, REDtype>;
    using OType = Gemm::GemmType<ElementO, LayoutO>;
    using OTmpUpdateType = Gemm::GemmType<ElementOTmp, LayoutOTmp>;
    using LseType = Gemm::GemmType<float, layout::RowMajor>;
    using EpilogueRescaleO =
        Epilogue::Block::BlockEpilogue<DispatchPolicyRescaleO, OType, OTmpType, OTmpUpdateType, LseType>;

    using GbsaKernel = GbsaRegularKernelArch22<BlockMmadQK, EpilogueOnlineSoftmax, BlockMmadPV, EpilogueRescaleO,
                                               isPaged, hasResidualBlock>;

    GbsaKernelParamsArch22 params{
        q,         k,          v, sparseBlockIdx, sparseBlockCount, metaData, cuSeqLengths, cuSeqLengthsKv, sequsedQ,
        sequsedKv, blockTable, o, softmaxLse,     workspace,        tiling};
    GbsaKernel gbsaKernel;
    gbsaKernel(params);
}

template <class InDtype, class SMDtype, class REDtype = SMDtype, Epilogue::LseMode lseMode = Epilogue::LseMode::NONE,
          bool isPaged = true, bool hasResidualBlock = false>
__global__ __aicore__ void GbsaInferIntfRegularArch22(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR sparseBlockIdx,
                                                      GM_ADDR sparseBlockCount, GM_ADDR metaData, GM_ADDR cuSeqLengths,
                                                      GM_ADDR cuSeqLengthsKv, GM_ADDR sequsedQ, GM_ADDR sequsedKv,
                                                      GM_ADDR blockTable, GM_ADDR o, GM_ADDR softmaxLse,
                                                      GM_ADDR workspace, GM_ADDR tiling)
{
    // Static kernels embed tiling data and pass nullptr for the GM tiling argument.
    GET_TILING_DATA_WITH_STRUCT(GenericBlockSparseAttn::GenericBlockSparseAttentionTilingData, tilingDataLocal, tiling);
    const auto* data = &tilingDataLocal;
    const bool smallM = data->embeddingSize > 0U && data->embeddingSize <= 256U && data->groupSize > 0U &&
                        data->groupSize <= 16U && data->blockShapeX == 1U;
    if (smallM && data->baseTileInfo.kvBaseTile == GbsaSparsePairCopy::KV_COPY_MAX_TILE_TOKENS) {
        GbsaInferIntfRegularArch22Impl<InDtype, SMDtype, REDtype, lseMode, isPaged, hasResidualBlock, true>(
            q, k, v, sparseBlockIdx, sparseBlockCount, metaData, cuSeqLengths, cuSeqLengthsKv, sequsedQ, sequsedKv,
            blockTable, o, softmaxLse, workspace, tiling);
    } else {
        GbsaInferIntfRegularArch22Impl<InDtype, SMDtype, REDtype, lseMode, isPaged, hasResidualBlock, false>(
            q, k, v, sparseBlockIdx, sparseBlockCount, metaData, cuSeqLengths, cuSeqLengthsKv, sequsedQ, sequsedKv,
            blockTable, o, softmaxLse, workspace, tiling);
    }
}

// maskType=3 only — Union ND / exactMask on Arch22 (FP32 softmax).
template <class InDtype, class SMDtype, class REDtype, Epilogue::LseMode lseMode, bool isPaged, uint32_t qLayout,
          uint32_t kvLayout>
__global__ __aicore__ void GbsaInferIntfUnionArch22(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR sparseBlockIdx,
                                                    GM_ADDR sparseBlockCount, GM_ADDR metaData, GM_ADDR cuSeqLengths,
                                                    GM_ADDR cuSeqLengthsKv, GM_ADDR sequsedQ, GM_ADDR sequsedKv,
                                                    GM_ADDR blockTable, GM_ADDR o, GM_ADDR softmaxLse,
                                                    GM_ADDR workspace, GM_ADDR tiling, GM_ADDR attenMask)
{
    using ArchTag = Arch::AtlasA2;
    using ElementQ = InDtype;
    using ElementK = InDtype;
    using ElementV = InDtype;
    using ElementS = SMDtype;
    using ElementP = InDtype;
    using ElementO = InDtype;
    using ElementOTmp = REDtype;

    using LayoutQ = layout::RowMajor;
    using LayoutK = layout::ColumnMajor;
    using LayoutS = layout::RowMajor;
    using LayoutP = layout::RowMajor;
    using LayoutV = layout::RowMajor;
    using LayoutO = layout::RowMajor;
    using LayoutOTmp = layout::RowMajor;

    using L1TileShapeQK = GemmShape<128, 128, 128>;
    using L0TileShapeQK = GemmShape<128, 128, 128>;
    using DispatchPolicyQK = Gemm::MmadAtlasA2SFAIQK<isPaged, false, false, true>;
    using QType = Gemm::GemmType<ElementQ, LayoutQ>;
    using KType = Gemm::GemmType<ElementK, LayoutK>;
    using SType = Gemm::GemmType<ElementS, LayoutS>;
    using BlockMmadQK = Gemm::Block::BlockMmad<DispatchPolicyQK, L1TileShapeQK, L0TileShapeQK, QType, KType, SType>;

    using PType = Gemm::GemmType<ElementP, LayoutP>;
    using DispatchPolicyOnlineSoftmax = Epilogue::EpilogueAtlasA2OnlineSoftmax<lseMode, SMDtype>;
    using MaskType = Gemm::GemmType<int8_t, layout::RowMajor>;
    using EpilogueOnlineSoftmax = Epilogue::Block::BlockEpilogue<DispatchPolicyOnlineSoftmax, PType, SType, MaskType>;

    using L1TileShapePV = GemmShape<128, 128, 256>;
    using L0TileShapePV = GemmShape<128, 128, 128>;
    using DispatchPolicyPV = Gemm::MmadAtlasA2SFAIPV<isPaged, false, false, true>;
    using VType = Gemm::GemmType<ElementV, LayoutV>;
    using OTmpType = Gemm::GemmType<ElementOTmp, LayoutOTmp>;
    using BlockMmadPV = Gemm::Block::BlockMmad<DispatchPolicyPV, L1TileShapePV, L0TileShapePV, PType, VType, OTmpType>;

    using DispatchPolicyRescaleO = Epilogue::EpilogueAtlasA2RescaleO<lseMode, REDtype>;
    using OType = Gemm::GemmType<ElementO, LayoutO>;
    using OTmpUpdateType = Gemm::GemmType<ElementOTmp, LayoutOTmp>;
    using LseType = Gemm::GemmType<float, layout::RowMajor>;
    using EpilogueRescaleO =
        Epilogue::Block::BlockEpilogue<DispatchPolicyRescaleO, OType, OTmpType, OTmpUpdateType, LseType>;

    using GbsaKernel = GbsaUnionKernelArch22<BlockMmadQK, EpilogueOnlineSoftmax, BlockMmadPV, EpilogueRescaleO, isPaged,
                                             qLayout, kvLayout>;

    GbsaKernelParamsArch22 params{
        q,         k,          v, sparseBlockIdx, sparseBlockCount, metaData, cuSeqLengths, cuSeqLengthsKv, sequsedQ,
        sequsedKv, blockTable, o, softmaxLse,     workspace,        tiling,   attenMask};
    GbsaKernel gbsaKernel;
    gbsaKernel(params);
}

template <class ElementO, bool outputLse, bool isPaged, uint32_t qLayout, uint32_t kvLayout>
__global__ __aicore__ void GbsaInferIntfInt8UnionArch22(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR sparseBlockIdx,
                                                        GM_ADDR sparseBlockCount, GM_ADDR metaData,
                                                        GM_ADDR cuSeqLengths, GM_ADDR cuSeqLengthsKv, GM_ADDR sequsedQ,
                                                        GM_ADDR sequsedKv, GM_ADDR blockTable, GM_ADDR o,
                                                        GM_ADDR softmaxLse, GM_ADDR workspace, GM_ADDR tiling,
                                                        GM_ADDR attenMask, GM_ADDR qDequantScale, GM_ADDR kDequantScale,
                                                        GM_ADDR vDequantScale, GM_ADDR pQuantScale)
{
    GbsaKernelParamsArch22 params{
        q,         k,          v, sparseBlockIdx, sparseBlockCount, metaData, cuSeqLengths, cuSeqLengthsKv, sequsedQ,
        sequsedKv, blockTable, o, softmaxLse,     workspace,        tiling,   attenMask};
    const GbsaKernelArch22::Int8::FullQuantScales scales{qDequantScale, kDequantScale, vDequantScale, pQuantScale};
    GET_TILING_DATA_WITH_STRUCT(GenericBlockSparseAttn::GenericBlockSparseAttentionTilingData, int8Tiling, tiling);
    GbsaKernelArch22::Int8::GbsaFullQuantUnionKernelArch22<ElementO, outputLse, isPaged, qLayout, kvLayout> kernel(
        params, int8Tiling);
    kernel(params, scales);
}

#endif
#if (__CCE_AICORE__ == 310)

using namespace GbsaKernelArch35;

#if defined(ORIG_DTYPE_QUERY) && defined(ORIG_DTYPE_KEY) && (ORIG_DTYPE_QUERY == DT_FLOAT4_E2M1) && \
    (ORIG_DTYPE_KEY == DT_FLOAT4_E2M1)
#if !GBSA_IS_MXFP4_UNION_KEY
template <uint32_t D, class OutputT, Format QFormat, Format KvFormat, bool IsPaged, bool IsCausal, bool HasResidual,
          bool StridedPages = false>
__aicore__ __attribute__((noinline)) static void GbsaInferMxfp4Head(const GbsaKernelArch35::Mxfp4::KernelParams& params)
{
    GET_TILING_DATA_WITH_STRUCT(GenericBlockSparseAttn::GenericBlockSparseAttentionTilingData, data, params.tiling);
    constexpr uint32_t Q = 16U;
    const uint32_t KV = data.baseTileInfo.kvBaseTile;
    static_assert(D == 192U || D == 256U, "Unsupported MXFP4 head size");
    // Host validation guarantees groupSize in [1, 16], Q=16, KV=512.
    if (data.groupSize == 0U || data.groupSize > 16U || KV != 512U) {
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
    using DispatchPolicyQK = Gemm::MmadAtlasA5GbsaQKMxfp4<IsPaged>;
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
    using EpilogueRescaleO = Epilogue::Block::BlockEpilogue<DispatchPolicyRescaleO, ElementO>;
    using DispatchPolicyPrepareKvScale = Epilogue::EpilogueAtlasA5Mxfp4KvScale<IsPaged>;
    using EpiloguePrepareKvScale = Epilogue::Block::BlockEpilogue<DispatchPolicyPrepareKvScale>;
    using DispatchPolicyPrepareOffsets = Epilogue::EpilogueAtlasA5PrepareKvOffsetsMxfp4<IsPaged, HasResidual>;
    using EpiloguePrepareOffsets = Epilogue::Block::BlockEpilogue<DispatchPolicyPrepareOffsets>;
    using Kernel =
        GbsaMxfp4FullQuantKernelArch35<BlockMmadQK, BlockMmadPV, EpilogueOnlineSoftmax, EpilogueComputePScale,
                                       EpilogueRescaleO, EpiloguePrepareOffsets, EpiloguePrepareKvScale, QFormat,
                                       KvFormat, IsCausal, HasResidual, D, StridedPages>;
    Kernel kernel(Q, KV);
    kernel(params, true);
}

template <uint32_t D, class OutputT, Format QFormat, Format KvFormat, bool IsPaged, bool IsCausal, bool HasResidual>
__aicore__ inline void GbsaDispatchMxfp4Head(const Mxfp4::KernelParams& params,
                                             const GenericBlockSparseAttn::GenericBlockSparseAttentionTilingData& data)
{
#ifdef __DAV_VEC__
    if constexpr (IsPaged) {
        // Dispatch once per launch on AIV so compact/shared PA and independent-stride PA keep separate
        // noinline bodies (full SROA, constant propagation, and I-cache locality) under one PA tiling key.
        if (data.kStride0 != data.vStride0 || data.kStride0 / 32U != data.kScaleStride0) {
            GbsaInferMxfp4Head<D, OutputT, QFormat, KvFormat, IsPaged, IsCausal, HasResidual, true>(params);
            return;
        }
    }
#endif
    GbsaInferMxfp4Head<D, OutputT, QFormat, KvFormat, IsPaged, IsCausal, HasResidual, false>(params);
}

template <class OutputT, Format QFormat, Format KvFormat, bool IsPaged, bool IsCausal, bool HasResidual>
__aicore__ inline void GbsaInferInterfaceMxfp4(const Mxfp4::KernelParams& params)
{
    GET_TILING_DATA_WITH_STRUCT(GenericBlockSparseAttn::GenericBlockSparseAttentionTilingData, data, params.tiling);
    if (data.embeddingSize == 192U) {
        GbsaDispatchMxfp4Head<192U, OutputT, QFormat, KvFormat, IsPaged, IsCausal, HasResidual>(params, data);
    } else {
        GbsaDispatchMxfp4Head<256U, OutputT, QFormat, KvFormat, IsPaged, IsCausal, HasResidual>(params, data);
    }
}

#endif
#endif // MXFP4-only entry helpers

#if (!defined(ORIG_DTYPE_QUERY) || ORIG_DTYPE_QUERY == -1 || ORIG_DTYPE_QUERY == DT_FLOAT8_E4M3FN) && \
    (!defined(ORIG_DTYPE_KEY) || ORIG_DTYPE_KEY == -1 || ORIG_DTYPE_KEY == DT_FLOAT8_E4M3FN)
#if !defined(TILING_KEY_VAR) || GBSA_IS_MXFP8_UNION_KEY
template <class Output, Format QFormat, Format KvFormat, bool Paged, bool OutputLse>
__aicore__ inline void GbsaInferInterfaceMxfp8Union(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR idx, GM_ADDR count,
                                                    GM_ADDR metadata, GM_ADDR cuQ, GM_ADDR cuKv, GM_ADDR usedQ,
                                                    GM_ADDR usedKv, GM_ADDR pages, GM_ADDR qScale, GM_ADDR kScale,
                                                    GM_ADDR vScale, GM_ADDR pScale, GM_ADDR o, GM_ADDR lse,
                                                    GM_ADDR workspace, GM_ADDR tiling, GM_ADDR exactMask)
{
    using Qk = Gemm::Block::BlockQKMxfp8Union<Paged, nullptr, true, true>;
    using Pv = Gemm::Block::BlockPVMxfp8Full<Paged, nullptr, true, true>;
    using Softmax = Epilogue::Block::SoftmaxMxfp8Union<64U, 256U, true, true>;
    using Rescale = Epilogue::Block::RescaleOMxfp8Union<Output, 128U>;
    // Keep K, V and KScale in the same column order as the Union exactMask.
    constexpr bool preserveSparseOrder = true;
    using Offsets = Epilogue::Block::PrepareMxfp8UnionOffsets<Paged, false, preserveSparseOrder>;
    using Scale = Epilogue::Block::PrepareKScaleMxfp8Union<Paged, 256U>;
    Mxfp8Full::KernelParams params{q,     k,      v,      idx,    count,  metadata, cuQ, cuKv,      usedQ, usedKv,
                                   pages, qScale, kScale, vScale, pScale, o,        lse, workspace, tiling};
    GbsaMxfp8UnionKernelArch35<Qk, Pv, Softmax, Rescale, Offsets, Scale, QFormat, KvFormat, OutputLse> kernel;
    kernel(params, exactMask);
}
#endif
#if !defined(TILING_KEY_VAR) || \
    (GBSA_MXFP8_LAYOUT_KEY >= 9250002900000020ULL && GBSA_MXFP8_LAYOUT_KEY <= 9250002900000021ULL) || \
    (GBSA_MXFP8_LAYOUT_KEY >= 9250002900000032ULL && GBSA_MXFP8_LAYOUT_KEY <= 9250002900000033ULL) || \
    (GBSA_MXFP8_LAYOUT_KEY >= 9250002900000040ULL && GBSA_MXFP8_LAYOUT_KEY <= 9250002900000047ULL) || \
    (GBSA_MXFP8_LAYOUT_KEY >= 9250002900000050ULL && GBSA_MXFP8_LAYOUT_KEY <= 9250002900000055ULL)
template <uint32_t D, class OutputT, Format QFormat, Format KvFormat, bool Paged, bool Residual, uint32_t Q,
          bool OutputLse, bool StridedPages = false>
__aicore__ __attribute__((noinline)) static void GbsaInferMxfp8FullTile(const Mxfp8Full::KernelParams& params)
{
    using QK = Gemm::Block::BlockQKMxfp8Full<Paged>;
    using PV = Gemm::Block::BlockPVMxfp8Full<Paged>;
    using Softmax = Epilogue::Block::SoftmaxMxfp8Full<Q / 2U, Q == 64U ? 256U : 512U>;
    using Rescale = Epilogue::Block::RescaleOMxfp8Full<OutputT, Q>;
    using Scale = Epilogue::Block::PrepareKScaleMxfp8Full<Paged, Q == 64U ? 256U : 512U>;
    using Offsets = Epilogue::Block::PrepareMxfp8FullOffsets<Paged, Residual>;
    GbsaMxfp8FullTileKernelArch35<QK, PV, Softmax, Rescale, Offsets, Scale, QFormat, KvFormat, Residual, OutputLse, D,
                                  Q, StridedPages>
        kernel;
    kernel(params);
}

template <uint32_t D, class OutputT, Format QFormat, Format KvFormat, bool Paged, bool Residual, uint32_t Q,
          bool OutputLse>
__aicore__ inline void GbsaDispatchMxfp8FullTile(
    const Mxfp8Full::KernelParams& params, const GenericBlockSparseAttn::GenericBlockSparseAttentionTilingData& data)
{
#ifdef __DAV_VEC__
    if constexpr (Paged) {
        // Dispatch once per launch on AIV so compact/shared PA and independent-stride PA keep separate
        // noinline bodies (full SROA, constant propagation, and I-cache locality) without adding tiling keys.
        if (data.kStride0 != data.vStride0 || data.kStride0 / 32U != data.kScaleStride0) {
            GbsaInferMxfp8FullTile<D, OutputT, QFormat, KvFormat, Paged, Residual, Q, OutputLse, true>(params);
            return;
        }
    }
#endif
    GbsaInferMxfp8FullTile<D, OutputT, QFormat, KvFormat, Paged, Residual, Q, OutputLse, false>(params);
}

template <class OutputT, Format QFormat, Format KvFormat, bool Paged, bool Residual, uint32_t Q, bool OutputLse>
__aicore__ inline void GbsaInferMxfp8FullHead(const Mxfp8Full::KernelParams& params,
                                              const GenericBlockSparseAttn::GenericBlockSparseAttentionTilingData& data)
{
    if (data.embeddingSize == 192U) {
        GbsaDispatchMxfp8FullTile<192U, OutputT, QFormat, KvFormat, Paged, Residual, Q, OutputLse>(params, data);
    } else if (data.embeddingSize == 256U) {
        GbsaDispatchMxfp8FullTile<256U, OutputT, QFormat, KvFormat, Paged, Residual, Q, OutputLse>(params, data);
    }
}

template <class OutDtype, Format QFormat = Format::BSND, Format KvFormat = QFormat, bool IsPaged = false>
__aicore__ inline void GbsaInferInterfaceMxfp8Full(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR sparseBlockIdx,
                                                   GM_ADDR sparseBlockCount, GM_ADDR metaData, GM_ADDR cuSeqLengths,
                                                   GM_ADDR cuSeqLengthsKv, GM_ADDR sequsedQ, GM_ADDR sequsedKv,
                                                   GM_ADDR blockTable, GM_ADDR qDequantScale, GM_ADDR kDequantScale,
                                                   GM_ADDR vDequantScale, GM_ADDR o, GM_ADDR softmaxLse,
                                                   GM_ADDR workspace, GM_ADDR tiling, GM_ADDR pQuantScale = nullptr)
{
    GET_TILING_DATA_WITH_STRUCT(GenericBlockSparseAttn::GenericBlockSparseAttentionTilingData, data, tiling);
    Mxfp8Full::KernelParams params{q,
                                   k,
                                   v,
                                   sparseBlockIdx,
                                   sparseBlockCount,
                                   metaData,
                                   cuSeqLengths,
                                   cuSeqLengthsKv,
                                   sequsedQ,
                                   sequsedKv,
                                   blockTable,
                                   qDequantScale,
                                   kDequantScale,
                                   vDequantScale,
                                   pQuantScale,
                                   o,
                                   softmaxLse,
                                   workspace,
                                   tiling};
    constexpr uint32_t queryCapacity = GBSA_MXFP8_QUERY_CAPACITY;
#ifdef __DAV_CUBE__
    // LSE is written by the paired vector cores. Sharing the cube body avoids
    // compiling duplicate QK/PV pipelines for the same physical tiling key.
    GbsaInferMxfp8FullHead<OutDtype, QFormat, KvFormat, IsPaged, GBSA_MXFP8_HAS_RESIDUAL, queryCapacity, false>(params,
                                                                                                                data);
#else
    // The physical key is shared by both outputs. Decode the logical LSE field
    // without runtime division: the arch/MXFP8/residual prefix is fixed for this
    // specialization, and all remaining layout/mask/dtype fields are below LSE.
    constexpr uint64_t lseField = 100000000ULL;
    constexpr uint64_t mxfp8Field = 2000000000ULL;
    constexpr uint64_t logicalPrefix =
        GBSA_OP_ARCH35_BASE + mxfp8Field + (GBSA_MXFP8_HAS_RESIDUAL ? GBSA_RESIDUAL_BLOCK_MODE_OFFSET : 0ULL);
    if (data.tilingKey < logicalPrefix + lseField) {
        GbsaInferMxfp8FullHead<OutDtype, QFormat, KvFormat, IsPaged, GBSA_MXFP8_HAS_RESIDUAL, queryCapacity, false>(
            params, data);
    } else {
        GbsaInferMxfp8FullHead<OutDtype, QFormat, KvFormat, IsPaged, GBSA_MXFP8_HAS_RESIDUAL, queryCapacity, true>(
            params, data);
    }
#endif
}
#endif // Full KV512 MXFP8 dispatch
#endif // MXFP8 input dtypes

template <class InDtype, class SMDtype, class REDtype, Format qFormat, Format kvFormat, bool isPaged,
          bool isCausal = true, bool hasResidualBlock = false, Epilogue::LseMode lseMode = Epilogue::LseMode::NONE,
          Epilogue::LseFormat lseFormat = Epilogue::LseFormat::TN1, class OutDtype = InDtype>
__aicore__ inline void GbsaInferIntfRegularImpl(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR sparseBlockIdx,
                                                GM_ADDR sparseBlockCount, GM_ADDR metaData, GM_ADDR cuSeqLengths,
                                                GM_ADDR cuSeqLengthsKv, GM_ADDR sequsedQ, GM_ADDR sequsedKv,
                                                GM_ADDR blockTable, GM_ADDR o, GM_ADDR softmaxLse, GM_ADDR workspace,
                                                GM_ADDR tiling)
{
    using ArchTag = Arch::AtlasA5;
    using ElementQ = InDtype;
    using ElementK = InDtype;
    using ElementV = InDtype;
    using ElementS = SMDtype;
    using ElementP = InDtype;
    using ElementO = OutDtype;
    using ElementOTmp = REDtype;

    using LayoutQ = layout::RowMajor;
    using LayoutK = layout::ColumnMajor;
    using LayoutS = layout::RowMajor;
    using LayoutPDummy = layout::zN;
    using LayoutV = layout::RowMajor;
    using LayoutO = layout::RowMajor;
    using LayoutOTmp = layout::RowMajor;

    // Sparse KV offset preparation
    using DispatchPolicyPrepareKvOffsets =
        Epilogue::EpilogueAtlasA5PrepareKvOffsets<isPaged, hasResidualBlock, sizeof(ElementK)>;
    using EpiloguePrepareKvOffsets = Epilogue::Block::BlockEpilogue<DispatchPolicyPrepareKvOffsets>;

    // QK matmul
    using L1TileShapeQK = Shape<Int<128>, Int<128>, Int<128>>;
    using L0TileShapeQK = Shape<Int<128>, Int<128>, Int<128>>;
    using DispatchPolicyQK = Gemm::MmadAtlasA5BsaQK<isPaged, hasResidualBlock, true>;
    static constexpr auto MM1_COPY_MODE = AscendC::IsSameType<ElementS, float>::value ?
                                              Gemm::Tile::CopyL0CToUBMode::SPLIT_M :
                                              Gemm::Tile::CopyL0CToUBMode::NO_SPLIT;
    using TileCopyQK = Gemm::Tile::PackedTileCopyTlaToUB<ArchTag, ElementQ, LayoutQ, ElementK, LayoutK, ElementS,
                                                         LayoutS, void, MM1_COPY_MODE>;
    using BlockMmadQK = Gemm::Block::BlockMmadTla<DispatchPolicyQK, L1TileShapeQK, L0TileShapeQK, ElementQ, ElementK,
                                                  ElementS, void, TileCopyQK>;

    // Online softmax
    using PType = Gemm::GemmType<ElementP, LayoutPDummy>;
    using SType = Gemm::GemmType<ElementS, LayoutS>;
    using DispatchPolicyOnlineSoftmax = Epilogue::EpilogueOnlineSoftmaxBsa;
    using EpilogueOnlineSoftmax = Epilogue::Block::BlockEpilogue<DispatchPolicyOnlineSoftmax, PType, SType>;

    // PV matmul
    using L1TileShapePV = Shape<Int<128>, Int<128>, Int<128>>;
    using L0TileShapePV = Shape<Int<128>, Int<128>, Int<128>>;
    using DispatchPolicyPV = Gemm::MmadAtlasA5BsaPV<isPaged, hasResidualBlock, true>;
    using TileCopyPV =
        Gemm::Tile::PackedTileCopyTlaToUB<ArchTag, ElementP, LayoutPDummy, ElementV, LayoutV, ElementOTmp, LayoutOTmp,
                                          void, Gemm::Tile::CopyL0CToUBMode::SPLIT_M>;
    using BlockMmadPV = Gemm::Block::BlockMmadTla<DispatchPolicyPV, L1TileShapePV, L0TileShapePV, ElementP, ElementV,
                                                  ElementOTmp, void, TileCopyPV>;

    // Rescale O
    using DispatchPolicyRescaleO = Epilogue::EpilogueAtlasA5BsaRescaleO<lseMode, lseFormat>;
    using TileCopyRescaleO = Epilogue::Tile::TileCopyRescaleO<ArchTag, ElementO, LayoutO, LayoutOTmp>;
    using EpilogueRescaleO = Epilogue::Block::BlockEpilogue<DispatchPolicyRescaleO, ElementO, ElementOTmp, ElementS,
                                                            ElementK, TileCopyRescaleO, Arch::PositionL0C>;

    using GbsaKernel =
        GbsaRegularKernelArch35<EpiloguePrepareKvOffsets, BlockMmadQK, EpilogueOnlineSoftmax, BlockMmadPV,
                                EpilogueRescaleO, qFormat, kvFormat, isPaged, hasResidualBlock, isCausal>;

    GbsaKernelParamsArch35 params{
        q,         k,          v, sparseBlockIdx, sparseBlockCount, metaData, cuSeqLengths, cuSeqLengthsKv, sequsedQ,
        sequsedKv, blockTable, o, softmaxLse,     workspace,        tiling};
    GbsaKernel gbsaKernel;
    gbsaKernel(params);
}

template <class InDtype, class SMDtype, class REDtype, Format qFormat, Format kvFormat, bool isPaged,
          bool isCausal = true, bool hasResidualBlock = false, Epilogue::LseMode lseMode = Epilogue::LseMode::NONE,
          Epilogue::LseFormat lseFormat = Epilogue::LseFormat::TN1, class OutDtype = InDtype>
__global__ __aicore__ void GbsaInferIntfRegular(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR sparseBlockIdx,
                                                GM_ADDR sparseBlockCount, GM_ADDR metaData, GM_ADDR cuSeqLengths,
                                                GM_ADDR cuSeqLengthsKv, GM_ADDR sequsedQ, GM_ADDR sequsedKv,
                                                GM_ADDR blockTable, GM_ADDR o, GM_ADDR softmaxLse, GM_ADDR workspace,
                                                GM_ADDR tiling)
{
    GbsaInferIntfRegularImpl<InDtype, SMDtype, REDtype, qFormat, kvFormat, isPaged, isCausal, hasResidualBlock, lseMode,
                             lseFormat, OutDtype>(q, k, v, sparseBlockIdx, sparseBlockCount, metaData, cuSeqLengths,
                                                  cuSeqLengthsKv, sequsedQ, sequsedKv, blockTable, o, softmaxLse,
                                                  workspace, tiling);
}

// maskType=3 only — Union* templates + GbsaUnionKernelArch35 (DN / exactMask).
template <class InDtype, class SMDtype, class REDtype, Format qFormat, Format kvFormat, bool isPaged,
          Epilogue::LseMode lseMode = Epilogue::LseMode::NONE, Epilogue::LseFormat lseFormat = Epilogue::LseFormat::TN1>
__global__ __aicore__ void GbsaInferIntfUnion(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR sparseBlockIdx,
                                              GM_ADDR sparseBlockCount, GM_ADDR metaData, GM_ADDR cuSeqLengths,
                                              GM_ADDR cuSeqLengthsKv, GM_ADDR sequsedQ, GM_ADDR sequsedKv,
                                              GM_ADDR blockTable, GM_ADDR o, GM_ADDR softmaxLse, GM_ADDR workspace,
                                              GM_ADDR tiling, GM_ADDR attenMask)
{
    using ArchTag = Arch::AtlasA5;
    using ElementQ = InDtype;
    using ElementK = InDtype;
    using ElementV = InDtype;
    using ElementS = SMDtype;
    using ElementP = InDtype;
    using ElementO = InDtype;
    using ElementOTmp = REDtype;

    using LayoutQ = layout::RowMajor;
    using LayoutK = layout::ColumnMajor;
    using LayoutS = layout::RowMajor;
    using LayoutPDummy = layout::nZ;
    using LayoutV = layout::RowMajor;
    using LayoutO = layout::RowMajor;
    using LayoutOTmp = layout::RowMajor;

    // Non-quant TND/BSND PA_BBND Union keys select compact offsets and/or
    // pipeline+page-ring through template flags. Regular bindings keep defaults.
    constexpr bool kHalfOrBf16 =
        AscendC::IsSameType<InDtype, half>::value || AscendC::IsSameType<InDtype, bfloat16_t>::value;
    constexpr bool kPaBbnd = isPaged && kvFormat == Format::BSND;
    constexpr bool kCompactOffsets =
        kHalfOrBf16 && kPaBbnd && qFormat == Format::TND && lseMode == Epilogue::LseMode::NONE;
    constexpr bool kPipelineOpt =
        kHalfOrBf16 && kPaBbnd &&
        (qFormat == Format::TND || (qFormat == Format::BSND && lseMode == Epilogue::LseMode::NONE));

    using DispatchPolicyPrepareKvOffsets = Epilogue::EpilogueAtlasA5PrepareKvOffsets<isPaged, false, sizeof(ElementK)>;
    using EpiloguePrepareKvOffsets = Epilogue::Block::BlockEpilogue<DispatchPolicyPrepareKvOffsets>;

    using L1TileShapeQK = Shape<Int<128>, Int<128>, Int<128>>;
    using L0TileShapeQK = Shape<Int<128>, Int<128>, Int<128>>;
    using DispatchPolicyQK = Gemm::MmadAtlasA5UnionQK<isPaged, false, true, kCompactOffsets, kPipelineOpt>;
    using TileCopyQK = Gemm::Tile::PackedTileCopyTlaToUB<ArchTag, ElementQ, LayoutQ, ElementK, LayoutK, ElementS,
                                                         LayoutS, void, Gemm::Tile::CopyL0CToUBMode::SPLIT_N>;
    using BlockMmadQK = Gemm::Block::BlockMmadTla<DispatchPolicyQK, L1TileShapeQK, L0TileShapeQK, ElementQ, ElementK,
                                                  ElementS, void, TileCopyQK>;

    using PType = Gemm::GemmType<ElementP, LayoutPDummy>;
    using SType = Gemm::GemmType<ElementS, LayoutS>;
    using DispatchPolicyOnlineSoftmax =
        Epilogue::EpilogueOnlineSoftmaxUnion<kCompactOffsets, kPipelineOpt, kPipelineOpt>;
    using EpilogueOnlineSoftmax = Epilogue::Block::BlockEpilogue<DispatchPolicyOnlineSoftmax, PType, SType>;

    using L1TileShapePV = Shape<Int<128>, Int<128>, Int<128>>;
    using L0TileShapePV = Shape<Int<128>, Int<128>, Int<128>>;
    using DispatchPolicyPV = Gemm::MmadAtlasA5BsaPV<isPaged, false, true>;
    using TileCopyPV =
        Gemm::Tile::PackedTileCopyTlaToUB<ArchTag, ElementP, LayoutPDummy, ElementV, LayoutV, ElementOTmp, LayoutOTmp,
                                          void, Gemm::Tile::CopyL0CToUBMode::SPLIT_M32>;
    using BlockMmadPV = Gemm::Block::BlockMmadTla<DispatchPolicyPV, L1TileShapePV, L0TileShapePV, ElementP, ElementV,
                                                  ElementOTmp, void, TileCopyPV>;

    using DispatchPolicyRescaleO = Epilogue::EpilogueAtlasA5UnionRescaleO<lseMode, lseFormat>;
    using OutputCopy = Epilogue::Tile::TileCopyRescaleO<ArchTag, ElementO, LayoutO, LayoutOTmp>;
    using TileCopyRescaleO = Epilogue::Tile::TileCopyUnionRescaleO<OutputCopy>;
    using EpilogueRescaleO = Epilogue::Block::BlockEpilogue<DispatchPolicyRescaleO, ElementO, ElementOTmp, ElementS,
                                                            ElementK, TileCopyRescaleO, Arch::PositionL0C>;

    using GbsaKernel = GbsaUnionKernelArch35<EpiloguePrepareKvOffsets, BlockMmadQK, EpilogueOnlineSoftmax, BlockMmadPV,
                                             EpilogueRescaleO, qFormat, kvFormat, isPaged, false, kCompactOffsets,
                                             kPipelineOpt, kPipelineOpt>;

    GbsaKernelParamsArch35 params{
        q,         k,          v, sparseBlockIdx, sparseBlockCount, metaData, cuSeqLengths, cuSeqLengthsKv, sequsedQ,
        sequsedKv, blockTable, o, softmaxLse,     workspace,        tiling,   attenMask};
    GbsaKernel gbsaKernel;
    gbsaKernel(params);
}

// maskType=3 + quantType=5: same Union DN / exactMask path as IntfUnion, but FP8
// QKV/P with SoftmaxUnion ×448 and Rescale ÷448. O is SMDtype (fp16/bf16).
template <bool EnableUniformMasks, class InDtype, class SMDtype, class REDtype, Format qFormat, Format kvFormat,
          bool isPaged, Epilogue::LseMode lseMode, Epilogue::LseFormat lseFormat>
__aicore__ inline void RunGbsaUnionFp8(GbsaKernelParamsArch35 const& params)
{
    using ArchTag = Arch::AtlasA5;
    using ElementQ = InDtype;
    using ElementK = InDtype;
    using ElementV = InDtype;
    using ElementS = float;
    using ElementP = InDtype;
    using ElementO = SMDtype;
    using ElementOTmp = REDtype;

    using LayoutQ = layout::RowMajor;
    using LayoutK = layout::ColumnMajor;
    using LayoutS = layout::RowMajor;
    // SoftmaxUnion FP8 Step1 SoftmaxUnion-half baseline: nZ P (SoftmaxUnion CopyP + MergeHalfNz).
    using LayoutPDummy = layout::nZ;
    using LayoutV = layout::RowMajor;
    using LayoutO = layout::RowMajor;
    using LayoutOTmp = layout::RowMajor;

    using DispatchPolicyPrepareKvOffsets = Epilogue::EpilogueAtlasA5PrepareKvOffsets<isPaged, false, sizeof(ElementK)>;
    using EpiloguePrepareKvOffsets = Epilogue::Block::BlockEpilogue<DispatchPolicyPrepareKvOffsets>;

    using L1TileShapeQK = Shape<Int<128>, Int<128>, Int<128>>;
    using L0TileShapeQK = Shape<Int<128>, Int<128>, Int<128>>;
    using DispatchPolicyQK = Gemm::MmadAtlasA5UnionQK<isPaged, false, true>;
    using TileCopyQK = Gemm::Tile::PackedTileCopyTlaToUB<ArchTag, ElementQ, LayoutQ, ElementK, LayoutK, ElementS,
                                                         LayoutS, void, Gemm::Tile::CopyL0CToUBMode::SPLIT_N>;
    using BlockMmadQK = Gemm::Block::BlockMmadTla<DispatchPolicyQK, L1TileShapeQK, L0TileShapeQK, ElementQ, ElementK,
                                                  ElementS, void, TileCopyQK>;

    using PType = Gemm::GemmType<ElementP, LayoutPDummy>;
    using SType = Gemm::GemmType<ElementS, LayoutS>;
    using DispatchPolicyOnlineSoftmax = Epilogue::EpilogueOnlineSoftmaxUnionFp8<EnableUniformMasks>;
    using EpilogueOnlineSoftmax = Epilogue::Block::BlockEpilogue<DispatchPolicyOnlineSoftmax, PType, SType>;

    using L1TileShapePV = Shape<Int<128>, Int<128>, Int<128>>;
    using L0TileShapePV = Shape<Int<128>, Int<128>, Int<128>>;
    using DispatchPolicyPV = Gemm::MmadAtlasA5BsaPV<isPaged, false, true>;
    using TileCopyPV =
        Gemm::Tile::PackedTileCopyTlaToUB<ArchTag, ElementP, LayoutPDummy, ElementV, LayoutV, ElementOTmp, LayoutOTmp,
                                          void, Gemm::Tile::CopyL0CToUBMode::SPLIT_M32>;
    using BlockMmadPV = Gemm::Block::BlockMmadTla<DispatchPolicyPV, L1TileShapePV, L0TileShapePV, ElementP, ElementV,
                                                  ElementOTmp, void, TileCopyPV>;

    using DispatchPolicyRescaleO = Epilogue::EpilogueAtlasA5UnionRescaleO<lseMode, lseFormat>;
    using OutputCopy = Epilogue::Tile::TileCopyRescaleO<ArchTag, ElementO, LayoutO, LayoutOTmp>;
    using TileCopyRescaleO = Epilogue::Tile::TileCopyUnionRescaleO<OutputCopy>;
    using EpilogueRescaleO =
        Epilogue::Block::BlockEpilogue<DispatchPolicyRescaleO, ElementO, ElementOTmp, ElementS, ElementK,
                                       Epilogue::Tile::Fp8UnionOutputCopy<TileCopyRescaleO>, Arch::PositionL0C>;

    using GbsaKernel = GbsaUnionKernelArch35<EpiloguePrepareKvOffsets, BlockMmadQK, EpilogueOnlineSoftmax, BlockMmadPV,
                                             EpilogueRescaleO, qFormat, kvFormat, isPaged, true>;

    GbsaKernel gbsaKernel;
    gbsaKernel(params);
}

template <class InDtype, class SMDtype, class REDtype, Format qFormat, Format kvFormat, bool isPaged,
          Epilogue::LseMode lseMode = Epilogue::LseMode::NONE, Epilogue::LseFormat lseFormat = Epilogue::LseFormat::TN1>
__global__ __aicore__ void GbsaInferIntfUnionFp8(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR sparseBlockIdx,
                                                 GM_ADDR sparseBlockCount, GM_ADDR metaData, GM_ADDR cuSeqLengths,
                                                 GM_ADDR cuSeqLengthsKv, GM_ADDR sequsedQ, GM_ADDR sequsedKv,
                                                 GM_ADDR blockTable, GM_ADDR o, GM_ADDR softmaxLse, GM_ADDR workspace,
                                                 GM_ADDR tiling, GM_ADDR attenMask)
{
    GbsaKernelParamsArch35 params{
        q,         k,          v, sparseBlockIdx, sparseBlockCount, metaData, cuSeqLengths, cuSeqLengthsKv, sequsedQ,
        sequsedKv, blockTable, o, softmaxLse,     workspace,        tiling,   attenMask};
#ifdef __DAV_VEC__
    // The VF checks active lanes and actual mask values. Physical KV layout
    // and the number of KV heads do not affect the logical mask stripes.
    if constexpr (isPaged) {
        GET_TILING_DATA_WITH_STRUCT(GenericBlockSparseAttn::GenericBlockSparseAttentionTilingData, data, tiling);
        // One 64-lane vector per AIV. Partial rows cannot use this VF.
        constexpr uint32_t fullRows = 2U * 64U;
        constexpr uint32_t stripe = 128U;
        if (data.blockShapeY == stripe && data.baseTileInfo.kvBaseTile == 2U * stripe &&
            data.groupSize * data.blockShapeX == fullRows) {
            RunGbsaUnionFp8<true, InDtype, SMDtype, REDtype, qFormat, kvFormat, isPaged, lseMode, lseFormat>(params);
            return;
        }
    }
#endif
    RunGbsaUnionFp8<false, InDtype, SMDtype, REDtype, qFormat, kvFormat, isPaged, lseMode, lseFormat>(params);
}

template <class InDtype, class SMDtype, class REDtype, Format qFormat, Format kvFormat, bool isPaged,
          Epilogue::LseMode lseMode = Epilogue::LseMode::NONE, Epilogue::LseFormat lseFormat = Epilogue::LseFormat::TN1,
          class OutDtype = SMDtype>
__global__ __aicore__ void GbsaInferInterfaceFullQuant(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR sparseBlockIdx,
                                                       GM_ADDR sparseBlockCount, GM_ADDR metaData, GM_ADDR cuSeqLengths,
                                                       GM_ADDR cuSeqLengthsKv, GM_ADDR sequsedQ, GM_ADDR sequsedKv,
                                                       GM_ADDR blockTable, GM_ADDR qDequantScale, GM_ADDR kDequantScale,
                                                       GM_ADDR vDequantScale, GM_ADDR o, GM_ADDR softmaxLse,
                                                       GM_ADDR workspace, GM_ADDR tiling)
{
    // Per-tensor dequantization scales are not used by this FP8 path.
    // FP8 full-quant is causal and does not use an implicit residual block.
    GbsaInferIntfRegularImpl<InDtype, SMDtype, REDtype, qFormat, kvFormat, isPaged, true, false, lseMode, lseFormat,
                             OutDtype>(q, k, v, sparseBlockIdx, sparseBlockCount, metaData, cuSeqLengths,
                                       cuSeqLengthsKv, sequsedQ, sequsedKv, blockTable, o, softmaxLse, workspace,
                                       tiling);
}
#if defined(ORIG_DTYPE_QUERY) && defined(ORIG_DTYPE_KEY) && (ORIG_DTYPE_QUERY == DT_FLOAT8_E4M3FN) && \
    (ORIG_DTYPE_KEY == DT_FLOAT4_E2M1)
template <class BaseCopy>
struct A8C4PreloadedKvTileCopy : BaseCopy {
    template <class TensorB>
    struct CopyGmToL1B {
        template <class Dst, class Src>
        __aicore__ inline void operator()(const Dst&, const Src&)
        {}
    };
};

template <class OutDtype, Format qFormat, Format kvFormat, bool isPaged, bool isCausal, Epilogue::LseMode lseMode,
          Epilogue::LseFormat lseFormat>
__global__ __aicore__ void GbsaInferInterfaceA8C4(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR sparseIdx,
                                                  GM_ADDR sparseCount, GM_ADDR metadata, GM_ADDR cuQ, GM_ADDR cuKv,
                                                  GM_ADDR usedQ, GM_ADDR usedKv, GM_ADDR pages, GM_ADDR kScale,
                                                  GM_ADDR vScale, GM_ADDR out, GM_ADDR lse, GM_ADDR workspace,
                                                  GM_ADDR tiling)
{
    using ArchTag = Arch::AtlasA5;
    using Fp8 = fp8_e4m3fn_t;
    using QKCopy = A8C4PreloadedKvTileCopy<
        Gemm::Tile::PackedTileCopyTlaToUB<ArchTag, Fp8, layout::RowMajor, Fp8, layout::ColumnMajor, float,
                                          layout::RowMajor, void, Gemm::Tile::CopyL0CToUBMode::SPLIT_M>>;
    using PVBaseCopy = A8C4PreloadedKvTileCopy<
        Gemm::Tile::PackedTileCopyTlaToUB<ArchTag, Fp8, layout::zN, Fp8, layout::RowMajor, float, layout::RowMajor,
                                          void, Gemm::Tile::CopyL0CToUBMode::SPLIT_M>>;
    using Tile = Shape<Int<128>, Int<128>, Int<128>>;
    using QK = Gemm::Block::BlockMmadTla<Gemm::MmadAtlasA5BsaQK<isPaged>, Tile, Tile, Fp8, Fp8, float, void, QKCopy>;
    using PV =
        Gemm::Block::BlockMmadTla<Gemm::MmadAtlasA5BsaPV<isPaged>, Tile, Tile, Fp8, Fp8, float, void, PVBaseCopy>;
    using RescaleCopy = Epilogue::Tile::TileCopyRescaleO<ArchTag, OutDtype, layout::RowMajor, layout::RowMajor>;
    // FP4 storage tag disables the legacy A8C8 P*448 output compensation.
    using Rescale = Epilogue::Block::BlockEpilogue<Epilogue::EpilogueAtlasA5BsaRescaleO<lseMode, lseFormat>, OutDtype,
                                                   float, float, fp4x2_e2m1_t, RescaleCopy, Arch::PositionL0C>;
    GbsaFullQuantKernelParamsArch35 params{q,      k,      v,     sparseIdx, sparseCount, metadata,
                                           cuQ,    cuKv,   usedQ, usedKv,    pages,       nullptr,
                                           kScale, vScale, out,   lse,       workspace,   tiling};
    GET_TILING_DATA_WITH_STRUCT(GenericBlockSparseAttn::GenericBlockSparseAttentionTilingData, tilingData, tiling);
    using Kernel = GbsaA8C4KernelArch35<QK, Epilogue::Block::A8C4OnlineSoftmax, PV, Rescale, qFormat, kvFormat, isPaged,
                                        false, isCausal>;
    Kernel kernel;
    kernel(params, &tilingData);
}
#endif
#endif // Ascend 950
