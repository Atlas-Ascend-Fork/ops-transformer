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
#include "catlass/arch/resource.hpp"
#include "catlass/gemm/block/block_mmad.hpp"

namespace TextGatedResidualGrad {

// Keep the chunk-specific GEMMs and their credit signals visible to msSanitizer.
#if defined(__MSTX_DFX_REPORT__)
#define HC_GRAD_CUBE_CHUNK_STAGE CATLASS_DEVICE
#else
#define HC_GRAD_CUBE_CHUNK_STAGE __aicore__ __attribute__((noinline))
#endif

// One Cube tile spans all projection columns. Fixpipe splits its rows across
// the two paired Vector UBs, which release the buffers before every transfer.
struct C1aRowRange {
    uint32_t start, size;
};

CATLASS_DEVICE C1aRowRange ChunkC1aRange(uint32_t rows, uint32_t core)
{
    if (rows == HC_GRAD_CHUNK_ROWS) {
        const uint32_t start = core * HC_GRAD_C1A_UB_TILE_M;
        return {start, start < rows ? AscendC::Std::min(HC_GRAD_C1A_UB_TILE_M, rows - start) : 0U};
    }
    // A 32-row group gives each paired AIV a complete 16-row fragment.
    constexpr uint32_t group = 32U;
    const uint32_t groups = rows / group;
    const uint32_t cores = HC_GRAD_A5_TUNED_AIC_COUNT;
    const uint32_t start = (groups * core / cores) * group;
    const uint32_t end = (groups * (core + 1U) / cores) * group;
    return {start, end - start};
}

template <class Element>
HC_GRAD_CUBE_CHUNK_STAGE void RunChunkC1aToUb(GradientResource& resource, GM_ADDR dup, GM_ADDR wUp, uint32_t chunkRows)
{
    using namespace Catlass;
    using ArchTag = Arch::Ascend950;
    using Row = layout::RowMajor;
    using Copy = Gemm::Tile::PackedTileCopyTlaToUB<ArchTag, Element, Row, Element, Row, float, Row, void,
                                                   Gemm::Tile::CopyL0CToUBMode::SPLIT_M>;
    using L1 = tla::Shape<tla::Int<192>, tla::Int<320>, tla::Int<256>>;
    using L0 = tla::Shape<tla::Int<192>, tla::Int<320>, tla::Int<32>>;
    using Block =
        Gemm::Block::BlockMmadTla<Gemm::MmadPingpong<ArchTag, true>, L1, L0, Element, Element, float, void, Copy>;
    const auto range = ChunkC1aRange(chunkRows, AscendC::GetBlockIdx());
    if (range.size == 0U) {
        return;
    }
    const uint32_t rows = range.size;
    constexpr uint32_t d = HC_GRAD_TUNED_FEATURES;
    constexpr uint32_t r = HC_GRAD_TUNED_PROJECTION_SIZE;
    AscendC::GlobalTensor<Element> input, weights;
    input.SetGlobalBuffer(reinterpret_cast<__gm__ Element*>(dup) + static_cast<uint64_t>(range.start) * d);
    input.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    weights.SetGlobalBuffer(reinterpret_cast<__gm__ Element*>(wUp));
    auto dst = resource.ubBuf.template GetBufferByByte<float>(HC_GRAD_C1A_UB_OFFSET);
    auto a = tla::MakeTensor(input, tla::MakeLayout<Element, Row>(rows, d), Arch::PositionGM{});
    auto b = tla::MakeTensor(weights, tla::MakeLayout<Element, Row>(d, r), Arch::PositionGM{});
    auto out = tla::MakeTensor(dst, tla::MakeLayout<float, Row>(rows, r), Arch::PositionUB{});
    constexpr uint16_t secondVectorFlag = 16U;
    AscendC::CrossCoreWaitFlag<4, PIPE_FIX>(HC_GRAD_C1A_UB_FREE);
    AscendC::CrossCoreWaitFlag<4, PIPE_FIX>(HC_GRAD_C1A_UB_FREE + secondVectorFlag);
    {
        Block block(resource);
        block(a, b, out, GemmCoord{rows, r, d});
    }
    AscendC::CrossCoreSetFlag<4, PIPE_FIX>(HC_GRAD_C1A_UB_READY);
    AscendC::CrossCoreSetFlag<4, PIPE_FIX>(HC_GRAD_C1A_UB_READY + secondVectorFlag);
}

// V1 stores contiguous [tokens, panelWidth] panels. V3 can prepare
// [weightRows, tokens] directly in CATLASS nZ when all token groups are complete.
template <class Element, bool Prepared>
HC_GRAD_CUBE_CHUNK_STAGE void RunChunkWeightPanels(GradientResource& resource, GM_ADDR packed, GM_ADDR xn, GM_ADDR dw,
                                                   uint32_t rows, bool accumulate)
{
    using namespace Catlass;
    using Row = layout::RowMajor;
    using LayoutA = typename AscendC::Std::conditional_t<Prepared, layout::nZ, layout::ColumnMajor>;
    using ArchTag = Arch::Ascend950;
    constexpr uint32_t m = 336U;
    constexpr uint32_t d = HC_GRAD_TUNED_FEATURES;
    constexpr uint32_t panel = HC_GRAD_G56_BLOCKED_XN_N;
    using L1 = tla::Shape<tla::Int<m>, tla::Int<panel>, tla::Int<192>>;
    using L0 = tla::Shape<tla::Int<m>, tla::Int<panel>, tla::Int<48>>;
    using Copy = Gemm::Tile::PackedTileCopyTla<ArchTag, Element, LayoutA, Element, Row, float, Row>;
    using Block =
        Gemm::Block::BlockMmadTla<Gemm::MmadPingpong<ArchTag, true>, L1, L0, Element, Element, float, void, Copy>;
    AscendC::GlobalTensor<Element> gmA, gmB;
    AscendC::GlobalTensor<float> gmC;
    gmA.SetGlobalBuffer(reinterpret_cast<__gm__ Element*>(packed));
    gmB.SetGlobalBuffer(reinterpret_cast<__gm__ Element*>(xn));
    gmB.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    gmC.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dw));
    auto a = tla::MakeTensor(gmA, tla::MakeLayout<Element, LayoutA>(m, rows), Arch::PositionGM{});
    if (accumulate) {
        AscendC::SetAtomicAdd<float>();
    }
    {
        Block block(resource);
        for (uint32_t col = AscendC::GetBlockIdx() * panel; col < d; col += AscendC::GetBlockNum() * panel) {
            const uint32_t width = AscendC::Std::min(panel, d - col);
            auto b = tla::MakeTensor(gmB[static_cast<uint64_t>(col) * HC_GRAD_CHUNK_ROWS],
                                     tla::MakeLayout<Element, Row>(rows, width), Arch::PositionGM{});
            auto c = tla::MakeTensor(gmC[col], tla::MakeLayoutFromTag(Row(m, width, d)), Arch::PositionGM{});
            block(a, b, c, GemmCoord{m, width, rows});
        }
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    if (accumulate) {
        AscendC::SetAtomicNone();
    }
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
}
// Consecutive DX column tiles share both K panels of the left operand. Keep
// them in the two CATLASS L1 slots until this core changes token row.
template <class Element>
HC_GRAD_CUBE_CHUNK_STAGE void RunChunkDx(GradientResource& resource, GM_ADDR packed, GM_ADDR weights, GM_ADDR dx,
                                         uint32_t rows, uint32_t stride)
{
    using namespace Catlass;
    using ArchTag = Arch::Ascend950;
    using Row = layout::RowMajor;
    using Policy = Gemm::MmadPingpong<ArchTag, true, false, 1, true>;
    using L1 = tla::Shape<tla::Int<256>, tla::Int<256>, tla::Int<256>>;
    using L0 = tla::Shape<tla::Int<256>, tla::Int<256>, tla::Int<64>>;
    using Copy = Gemm::Tile::PackedTileCopyTla<ArchTag, Element, Row, Element, Row, float, Row>;
    using Block = Gemm::Block::BlockMmadTla<Policy, L1, L0, Element, Element, float, void, Copy>;
    constexpr uint32_t width = 256U;
    constexpr uint32_t d = HC_GRAD_TUNED_FEATURES;
    constexpr uint32_t k = HC_GRAD_TUNED_PROJECTION_SIZE + HC_GRAD_TUNED_CHANNELS;
    constexpr uint32_t columns = d / width;
    const uint32_t tiles = ((rows + width - 1U) / width) * columns;
    const uint32_t core = AscendC::GetBlockIdx();
    const uint32_t cores = AscendC::GetBlockNum();
    const uint32_t start = tiles * core / cores;
    const uint32_t end = tiles * (core + 1U) / cores;
    AscendC::GlobalTensor<Element> gmA, gmB;
    AscendC::GlobalTensor<float> gmC;
    gmA.SetGlobalBuffer(reinterpret_cast<__gm__ Element*>(packed));
    gmB.SetGlobalBuffer(reinterpret_cast<__gm__ Element*>(weights));
    gmC.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dx));
    gmC.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    auto a = tla::MakeTensor(gmA, tla::MakeLayoutFromTag(Row(rows, k, stride)), Arch::PositionGM{});
    auto b = tla::MakeTensor(gmB, tla::MakeLayout<Element, Row>(k, d), Arch::PositionGM{});
    auto c = tla::MakeTensor(gmC, tla::MakeLayout<float, Row>(rows, d), Arch::PositionGM{});
    {
        Block block(resource);
        for (uint32_t index = start; index < end; ++index) {
            const uint32_t row = index / columns * width;
            const uint32_t col = index % columns * width;
            const uint32_t m = AscendC::Std::min(width, rows - row);
            auto tileA = tla::GetTile(a, tla::MakeCoord(row, 0U), tla::MakeShape(m, k));
            auto tileB = tla::GetTile(b, tla::MakeCoord(0U, col), tla::MakeShape(k, width));
            auto tileC = tla::GetTile(c, tla::MakeCoord(row, col), tla::MakeShape(m, width));
            block(tileA, tileB, tileC, GemmCoord{m, width, k});
        }
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
}
#undef HC_GRAD_CUBE_CHUNK_STAGE
} // namespace TextGatedResidualGrad
#endif
