/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef TEXT_GATED_RESIDUAL_GRAD_CATLASS_CHUNK_H
#define TEXT_GATED_RESIDUAL_GRAD_CATLASS_CHUNK_H

#include "text_gated_residual_grad_pipeline_arch35.h"
#include "../text_gated_residual_grad_catlass_gemm.h"
#include "catlass/arch/cross_core_sync.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/gemm/block/block_mmad.hpp"

namespace TextGatedResidualGrad {

// Keep the chunk-specific GEMMs and their credit signals visible to msSanitizer.
#if defined(__MSTX_DFX_REPORT__)
#define HC_GRAD_CUBE_CHUNK_STAGE CATLASS_DEVICE
#else
#define HC_GRAD_CUBE_CHUNK_STAGE __aicore__ __attribute__((noinline))
#endif

// AIV publishes whole channels at half and three quarters of D, rounding
// up when C is odd. Wait before the first L1 tile that could cross each
// boundary. Multiple credits may belong to the same tile for small K.
template <class BaseCopy, uint32_t TileK>
struct V1FeatureReadyTileCopy : BaseCopy {
    template <class TensorA>
    struct CopyGmToL1A {
        template <class Dst, class Src>
        CATLASS_DEVICE void operator()(Dst& dst, Src& src)
        {
            const uint32_t features = static_cast<uint32_t>(tla::get<0>(src.stride()));
            const uint32_t middle = (features / HC_GRAD_A5_V1_PREFIX_DIVISOR) / TileK * TileK;
            const uint32_t suffix = (features - features / HC_GRAD_TUNED_CHANNELS) / TileK * TileK;
            const uint32_t feature = tla::get<1>(src.coord());
            if (feature == 0U) {
                WaitForSlice(HC_GRAD_A5_V1_PREFIX_READY);
            }
            if (feature == middle) {
                WaitForSlice(HC_GRAD_A5_V1_MIDDLE_READY);
            }
            if (feature == suffix) {
                WaitForSlice(HC_GRAD_A5_V1_SUFFIX_READY);
            }
            typename BaseCopy::template CopyGmToL1A<TensorA> copy;
            copy(dst, src);
        }

        CATLASS_DEVICE static void WaitForSlice(uint16_t flag)
        {
            AscendC::CrossCoreWaitFlag<HC_GRAD_A5_EDGE_MODE, PIPE_MTE2>(flag);
            AscendC::CrossCoreWaitFlag<HC_GRAD_A5_EDGE_MODE, PIPE_MTE2>(flag + HC_GRAD_A5_PAIRED_AIV_FLAG_OFFSET);
        }
    };
};

template <class Element, uint32_t TileM, uint32_t TileN>
HC_GRAD_CUBE_CHUNK_STAGE void RunChunkC1aToUb(GradientResource& resource, GM_ADDR dup, GM_ADDR wUp, C1aRowRange range,
                                              uint32_t d, uint32_t r, bool needsUbCredit)
{
    using namespace Catlass;
    using ArchTag = Arch::Ascend950;
    using Row = layout::RowMajor;
    using BaseCopy = Gemm::Tile::PackedTileCopyTlaToUB<ArchTag, Element, Row, Element, Row, float, Row, void,
                                                       Gemm::Tile::CopyL0CToUBMode::SPLIT_M>;
    constexpr bool wide = TileN > HC_GRAD_C1A_UB_TILE_N;
    // Halve K for the wider B tile to keep both L1 and L0B within the same budget.
    constexpr uint32_t kDivisor = wide ? HC_GRAD_A5_WIDE_TILE_FACTOR : 1U;
    constexpr uint32_t l1K = HC_GRAD_PROJECTION_L1_TILE_K / kDivisor;
    constexpr uint32_t l0K = HC_GRAD_A5_C1A_L0_K / kDivisor;
    static_assert(HC_GRAD_C1A_UB_OFFSET + TileM / HC_GRAD_AIV_PER_AIC * TileN * sizeof(float) <= HC_GRAD_C1A_UB_LIMIT);
    using Copy = V1FeatureReadyTileCopy<BaseCopy, l1K>;
    using L1 = tla::Shape<tla::Int<TileM>, tla::Int<TileN>, tla::Int<l1K>>;
    using L0 = tla::Shape<tla::Int<TileM>, tla::Int<TileN>, tla::Int<l0K>>;
    using Block =
        Gemm::Block::BlockMmadTla<Gemm::MmadPingpong<ArchTag, true>, L1, L0, Element, Element, float, void, Copy>;
    const uint32_t rows = range.size;
    AscendC::GlobalTensor<Element> input, weights;
    input.SetGlobalBuffer(reinterpret_cast<__gm__ Element*>(dup) + static_cast<uint64_t>(range.start) * d);
    input.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    weights.SetGlobalBuffer(reinterpret_cast<__gm__ Element*>(wUp));
    auto dst = resource.ubBuf.template GetBufferByByte<float>(HC_GRAD_C1A_UB_OFFSET);
    auto a = tla::MakeTensor(input, tla::MakeLayout<Element, Row>(rows, d), Arch::PositionGM{});
    auto b = tla::MakeTensor(weights, tla::MakeLayout<Element, Row>(d, r), Arch::PositionGM{});
    auto out = tla::MakeTensor(dst, tla::MakeLayout<float, Row>(rows, r), Arch::PositionUB{});
    if (needsUbCredit) {
        AscendC::CrossCoreWaitFlag<HC_GRAD_A5_EDGE_MODE, PIPE_FIX>(HC_GRAD_C1A_UB_FREE);
        AscendC::CrossCoreWaitFlag<HC_GRAD_A5_EDGE_MODE, PIPE_FIX>(HC_GRAD_C1A_UB_FREE +
                                                                   HC_GRAD_A5_PAIRED_AIV_FLAG_OFFSET);
    }
    {
        Block block(resource);
        block(a, b, out, GemmCoord{rows, r, d});
    }
    Catlass::Arch::CrossCoreFlag ready{HC_GRAD_C1A_UB_READY};
    Catlass::Arch::CrossCoreSetFlag<HC_GRAD_A5_EDGE_MODE, PIPE_FIX>(ready);
    ready.id += HC_GRAD_A5_PAIRED_AIV_FLAG_OFFSET;
    Catlass::Arch::CrossCoreSetFlag<HC_GRAD_A5_EDGE_MODE, PIPE_FIX>(ready);
}

// V3 writes the projection once. G56 reads its nZ view and DX reads the
// same bytes as zN. Only the final gate block has padded columns.
template <class Element>
HC_GRAD_CUBE_CHUNK_STAGE void RunChunkWeightPanels(GradientResource& resource, GM_ADDR projection, GM_ADDR xn,
                                                   GM_ADDR dw, uint32_t rows, uint32_t d, uint32_t weightRows,
                                                   uint32_t pitch, bool accumulate)
{
    using namespace Catlass;
    using Row = layout::RowMajor;
    using LayoutA = layout::nZ;
    using ArchTag = Arch::Ascend950;
    constexpr uint32_t tileM = HC_GRAD_TUNED_PROJECTION_SIZE + HC_GRAD_GATE_ALIGN;
    constexpr uint32_t panel = HC_GRAD_G56_BLOCKED_XN_N;
    using L1 = tla::Shape<tla::Int<tileM>, tla::Int<panel>, tla::Int<HC_GRAD_A5_WEIGHT_L1_K>>;
    using L0 = tla::Shape<tla::Int<tileM>, tla::Int<panel>, tla::Int<HC_GRAD_A5_WEIGHT_TILE_K>>;
    using Copy = Gemm::Tile::PackedTileCopyTla<ArchTag, Element, LayoutA, Element, Row, float, Row>;
    using Block =
        Gemm::Block::BlockMmadTla<Gemm::MmadPingpong<ArchTag, true>, L1, L0, Element, Element, float, void, Copy>;
    AscendC::GlobalTensor<Element> gmA, gmB;
    AscendC::GlobalTensor<float> gmC;
    gmA.SetGlobalBuffer(reinterpret_cast<__gm__ Element*>(projection));
    gmB.SetGlobalBuffer(reinterpret_cast<__gm__ Element*>(xn));
    gmB.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    gmC.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dw));
    auto a = tla::MakeTensor(gmA, tla::MakeLayout<Element, LayoutA>(weightRows, pitch), Arch::PositionGM{});
    if (accumulate) {
        AscendC::SetAtomicAdd<float>();
    }
    const uint32_t cores = AscendC::GetBlockNum();
    const uint32_t core = AscendC::GetBlockIdx();
    // Reverse ownership to balance the extra G56 panels against C1b.
    const uint32_t owner = cores - 1U - core;
    const uint32_t panels = ::CeilDiv<panel>(d);
    const uint32_t tiles = panels * ::CeilDiv<tileM>(weightRows);
    {
        Block block(resource);
        for (uint32_t index = owner; index < tiles; index += cores) {
            const uint32_t row = index / panels * tileM;
            const uint32_t col = index % panels * panel;
            const uint32_t height = ::Min(tileM, weightRows - row);
            const uint32_t width = ::Min(panel, d - col);
            auto tileA = tla::GetTile(a, tla::MakeCoord(row, 0U), tla::MakeShape(height, rows));
            auto b = tla::MakeTensor(gmB[static_cast<uint64_t>(col) * pitch],
                                     tla::MakeLayout<Element, Row>(rows, width), Arch::PositionGM{});
            auto c = tla::MakeTensor(gmC[static_cast<uint64_t>(row) * d + col],
                                     tla::MakeLayoutFromTag(Row(height, width, d)), Arch::PositionGM{});
            block(tileA, b, c, GemmCoord{height, width, rows});
        }
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    if (accumulate) {
        AscendC::SetAtomicNone();
    }
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
}

// Consecutive DX column tiles share the projection in the CATLASS L1 slots.
// The opening chunk waits for all WConcat writers. Later chunks consume
// only the projection rows of the two locally paired Vector cores.
template <class Element, bool PairedRows>
HC_GRAD_CUBE_CHUNK_STAGE void RunChunkDx(GradientResource& resource, GM_ADDR projection, GM_ADDR weights, GM_ADDR dx,
                                         uint32_t pitch, uint32_t k, uint32_t d, C1aRowRange pairedRange,
                                         bool waitForPair)
{
    using namespace Catlass;
    using ArchTag = Arch::Ascend950;
    using Row = layout::RowMajor;
    using Policy = Gemm::MmadPingpong<ArchTag, true, false, 1, true>;
    constexpr uint32_t width = HC_GRAD_CUBE_TILE_N_A5;
    static_assert(HC_GRAD_CUBE_TILE_M_A5 == width);
    using L1 = tla::Shape<tla::Int<width>, tla::Int<width>, tla::Int<HC_GRAD_PROJECTION_L1_TILE_K>>;
    using L0 = tla::Shape<tla::Int<width>, tla::Int<width>, tla::Int<HC_GRAD_CUBE_TILE_K>>;
    using LayoutA = layout::zN;
    using Copy = Gemm::Tile::PackedTileCopyTla<ArchTag, Element, LayoutA, Element, Row, float, Row>;
    using Block = Gemm::Block::BlockMmadTla<Policy, L1, L0, Element, Element, float, void, Copy>;
    const uint32_t columns = (d + width - 1U) / width;
    const uint32_t rows = pairedRange.size;
    const uint32_t tiles = ((rows + width - 1U) / width) * columns;
    const uint32_t core = AscendC::GetBlockIdx();
    const uint32_t cores = AscendC::GetBlockNum();
    uint32_t start = tiles * core / cores;
    uint32_t end = tiles * (core + 1U) / cores;
    if constexpr (PairedRows) {
        // The first chunk has already waited for the global V3 and WConcat fence.
        if (waitForPair) {
            if (pairedRange.size != 0U) {
                AscendC::CrossCoreWaitFlag<HC_GRAD_A5_EDGE_MODE, PIPE_MTE2>(HC_GRAD_A5_PAIRED_DX_READY);
                AscendC::CrossCoreWaitFlag<HC_GRAD_A5_EDGE_MODE, PIPE_MTE2>(HC_GRAD_A5_PAIRED_DX_READY +
                                                                            HC_GRAD_A5_PAIRED_AIV_FLAG_OFFSET);
            }
            // Each Cube has acquired its own V3 rows. Count all Cube cores,
            // including empty pairs, while DX consumes only the local rows.
            Catlass::Arch::CrossCoreFlag readable{HC_GRAD_A5_PROJECTION_READABLE};
            Catlass::Arch::CrossCoreSetFlag<HC_GRAD_A5_SAME_KIND_MODE, PIPE_MTE2>(readable);
        }
        if (pairedRange.size == 0U) {
            return;
        }
        start = 0U;
        end = columns;
    }
    AscendC::GlobalTensor<Element> gmA, gmB;
    AscendC::GlobalTensor<float> gmC;
    gmA.SetGlobalBuffer(reinterpret_cast<__gm__ Element*>(projection));
    gmB.SetGlobalBuffer(reinterpret_cast<__gm__ Element*>(weights));
    gmC.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dx));
    gmC.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    auto a = tla::MakeTensor(gmA, tla::MakeLayout<Element, LayoutA>(pitch, k), Arch::PositionGM{});
    auto b = tla::MakeTensor(gmB, tla::MakeLayout<Element, Row>(k, d), Arch::PositionGM{});
    auto c = tla::MakeTensor(gmC, tla::MakeLayout<float, Row>(pitch, d), Arch::PositionGM{});
    {
        Block block(resource);
        for (uint32_t index = start; index < end; ++index) {
            const uint32_t row = PairedRows ? pairedRange.start : index / columns * width;
            // Paired cores own disjoint rows. Rotate the first column to avoid
            // simultaneous strided Fixpipe stores into the same memory banks.
            const uint32_t col = (PairedRows ? index + core : index) % columns * width;
            const uint32_t m = PairedRows ? pairedRange.size : ::Min(width, rows - row);
            const uint32_t n = ::Min(width, d - col);
            auto tileA = tla::GetTile(a, tla::MakeCoord(row, 0U), tla::MakeShape(m, k));
            auto tileB = tla::GetTile(b, tla::MakeCoord(0U, col), tla::MakeShape(k, n));
            auto tileC = tla::GetTile(c, tla::MakeCoord(row, col), tla::MakeShape(m, n));
            block(tileA, tileB, tileC, GemmCoord{m, n, k});
        }
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
}
#undef HC_GRAD_CUBE_CHUNK_STAGE
} // namespace TextGatedResidualGrad
#endif
