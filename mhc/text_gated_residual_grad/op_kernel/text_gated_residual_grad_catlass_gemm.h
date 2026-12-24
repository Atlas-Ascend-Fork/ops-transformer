/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef TEXT_GATED_RESIDUAL_GRAD_CATLASS_GEMM_H
#define TEXT_GATED_RESIDUAL_GRAD_CATLASS_GEMM_H

#include "text_gated_residual_grad_constants.h"
#include "catlass/catlass.hpp"
#include "catlass/arch/local_tensor_buffer.hpp"
#if CATLASS_ARCH == HC_GRAD_ARCH_A2
namespace Catlass::Arch {
// On A2/A3 the Cube must leave room for Fixpipe. Vector uses the full UB.
struct HcGradA2UnifiedBuffer {
    static constexpr uint32_t UB_SIZE =
        g_coreType == AscendC::AIC ? TextGatedResidualGrad::HC_GRAD_A2_CUBE_UB_BYTES : AtlasA2::UB_SIZE;
};
template <>
struct LocalTensorBuffer<AtlasA2, PositionUB::value> : LocalTensorBuffer<HcGradA2UnifiedBuffer, PositionUB::value> {};
} // namespace Catlass::Arch

#endif
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/layout/layout.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/block/block_swizzle.hpp"
#if CATLASS_ARCH == HC_GRAD_ARCH_A2
#include "arch22/text_gated_residual_grad_catlass_block_order.h"
#if defined(__CCE_ENABLE_ASAN__)
// A2 static probes only cover the kernel body. Include the panel loads,
// releases and stores in the trace even when the compiler would outline them.
#pragma clang attribute push(__attribute__((always_inline)), apply_to = function)
#endif
#include "arch22/text_gated_residual_grad_c1a_pipeline_arch22.h"
#include "arch22/text_gated_residual_grad_dw_panel_arch22.h"
#include "arch22/text_gated_residual_grad_dx_pipeline_arch22.h"
#if defined(__CCE_ENABLE_ASAN__)
#pragma clang attribute pop
#endif
#endif

namespace TextGatedResidualGrad {
#if CATLASS_ARCH == HC_GRAD_ARCH_A5
using GradientCubeArch = Catlass::Arch::Ascend950;
#else
using GradientCubeArch = Catlass::Arch::AtlasA2;
#endif
using GradientResource = Catlass::Arch::Resource<GradientCubeArch>;

struct GradientVectorResource {
    AscendC::TPipe pipe;
    Catlass::Arch::LocalTensorBuffer<GradientCubeArch, Catlass::Arch::PositionUB::value> ubBuf;

    CATLASS_DEVICE GradientVectorResource()
    {
        // Match CATLASS Resource's pipe lifetime after allocating the Vector UB.
        pipe.Destroy();
    }
};

using GradientCoreResource = std::conditional_t<g_coreType == AscendC::AIV, GradientVectorResource, GradientResource>;
static_assert(Catlass::Arch::AtlasA2::UB_SIZE == HC_GRAD_VECTOR_UB_A2);
static_assert(Catlass::Arch::Ascend950::UB_SIZE == HC_GRAD_VECTOR_UB_FALLBACK);

// Each tile owns its complete K range. Only a later token chunk adds to an
// existing FP32 weight gradient; the first chunk always overwrites it.
template <class Element, class Layout>
CATLASS_DEVICE Layout ProjectionLayout(uint32_t rows, uint32_t cols, uint32_t stride)
{
    if constexpr (std::is_same_v<Layout, Catlass::layout::RowMajor> ||
                  std::is_same_v<Layout, Catlass::layout::ColumnMajor>) {
        return Layout(rows, cols, stride);
    } else {
        return Layout::template MakeLayout<Element>(rows, cols);
    }
}

using ProjectionSchedule =
    Catlass::Gemm::Block::GemmIdentityBlockSwizzle<HC_GRAD_SWIZZLE_OFFSET, HC_GRAD_SWIZZLE_M_FIRST>;

struct ProjectionWorkRange {
    uint32_t begin;
    uint32_t end;
    uint32_t step;
};

CATLASS_DEVICE ProjectionWorkRange ProjectionWaves(uint32_t total, uint32_t core, uint32_t cores, uint32_t firstWave,
                                                   uint32_t waveCount)
{
    const uint32_t begin = firstWave * cores + core;
    const uint32_t end = waveCount == UINT32_MAX ? total : ::Min(total, (firstWave + waveCount) * cores);
    return {begin, end, cores};
}

template <uint32_t TileM, uint32_t TileN, bool BalanceRows>
CATLASS_DEVICE uint32_t ProjectionTileRows(Catlass::GemmCoord shape, uint32_t cores)
{
    if constexpr (BalanceRows) {
        const uint32_t columnTiles = ::CeilDiv<TileN>(shape.n());
        const uint32_t rowTiles = ::Max(cores / columnTiles, 1U);
        const uint32_t target = ::CeilDiv(shape.m(), rowTiles);
        return ::Min(TileM, ::RoundUp<HC_GRAD_CUBE_TAIL_TILE>(target));
    } else {
        return TileM;
    }
}

#if CATLASS_ARCH == HC_GRAD_ARCH_A5
template <class Element, class LayoutA, class LayoutB, uint32_t TileM, uint32_t TileN, uint32_t TileK, uint32_t L1K,
          bool BalanceRows>
CATLASS_DEVICE void RunProjectionTilesA5(GradientResource& resource, AscendC::GlobalTensor<Element>& gmA,
                                         const LayoutA& layoutA, AscendC::GlobalTensor<Element>& gmB,
                                         const LayoutB& layoutB, AscendC::GlobalTensor<float>& gmC,
                                         const Catlass::layout::RowMajor& layoutC, Catlass::GemmCoord shape,
                                         bool accumulate, uint32_t firstWave, uint32_t waveCount)
{
    using namespace Catlass;
    // A single column tile streams the transposed input once per weight row.
    if constexpr (std::is_same_v<LayoutA, layout::ColumnMajor>) {
        if (shape.n() <= TileN) {
            gmA.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        }
    }
    using ArchTag = Arch::Ascend950;
    using RowMajor = layout::RowMajor;
    using Policy = Gemm::MmadPingpong<ArchTag, true>;
    using L1 = tla::Shape<tla::Int<TileM>, tla::Int<TileN>, tla::Int<L1K>>;
    using L0 = tla::Shape<tla::Int<TileM>, tla::Int<TileN>, tla::Int<TileK>>;
    using Copy = Gemm::Tile::PackedTileCopyTla<ArchTag, Element, LayoutA, Element, RowMajor, float, RowMajor>;
    using Block = Gemm::Block::BlockMmadTla<Policy, L1, L0, Element, Element, float, void, Copy>;
    auto tensorA = tla::MakeTensor(gmA, tla::MakeLayoutFromTag(layoutA), Arch::PositionGM{});
    auto tensorB = tla::MakeTensor(gmB, tla::MakeLayoutFromTag(layoutB), Arch::PositionGM{});
    auto tensorC = tla::MakeTensor(gmC, tla::MakeLayoutFromTag(layoutC), Arch::PositionGM{});
    const uint32_t core = AscendC::GetBlockIdx();
    const uint32_t cores = AscendC::GetBlockNum();
    const uint32_t tileRows = ProjectionTileRows<TileM, TileN, BalanceRows>(shape, cores);
    ProjectionSchedule schedule(shape, MakeCoord(tileRows, TileN));
    if (accumulate) {
        AscendC::SetAtomicAdd<float>();
    }
    Block block(resource);
    const auto range = ProjectionWaves(schedule.GetCoreLoops(), core, cores, firstWave, waveCount);
    for (uint32_t index = range.begin; index < range.end; index += range.step) {
        const auto coord = schedule.GetBlockCoord(index);
        const auto extent = schedule.GetActualBlockShape(coord);
        const uint32_t row = coord.m() * tileRows;
        const uint32_t col = coord.n() * TileN;
        auto tileA = tla::GetTile(tensorA, tla::MakeCoord(row, 0U), tla::MakeShape(extent.m(), extent.k()));
        auto tileB = tla::GetTile(tensorB, tla::MakeCoord(0U, col), tla::MakeShape(extent.k(), extent.n()));
        auto tileC = tla::GetTile(tensorC, tla::MakeCoord(row, col), tla::MakeShape(extent.m(), extent.n()));
        block(tileA, tileB, tileC, extent);
    }
}
#else
template <class LayoutA, class LayoutB>
CATLASS_DEVICE GradientBlockOrderA2 MakeA2ProjectionBlockOrder(Catlass::GemmCoord shape, uint32_t gridM, uint32_t gridN,
                                                               bool accumulate)
{
    using namespace Catlass;
    constexpr uint32_t FULL_CHUNK_ZN_ROW_GROUPS = 10U;
    constexpr uint32_t HALF_CHUNK_ZN_ROW_GROUPS = 5U;
    constexpr uint32_t FULL_CHUNK_NZ_COLUMN_GROUPS = 8U;
    constexpr uint32_t DX_TILE_GROUPS = 2U;
    constexpr uint32_t DX_MIN_COLUMN_GROUP_ROWS = 3072U;
    uint32_t groupsM = 1U;
    uint32_t groupsN = 1U;
    // Packed weight gradients accumulate into the first chunk's output tiles even on a short K tail.
    if constexpr (std::is_same_v<LayoutB, layout::zN>) {
        if (accumulate || shape.m() == HC_GRAD_CHUNK_ROWS || shape.k() == HC_GRAD_CHUNK_ROWS) {
            groupsM = FULL_CHUNK_ZN_ROW_GROUPS;
        } else if (shape.m() * 2U == HC_GRAD_CHUNK_ROWS) {
            groupsM = HALF_CHUNK_ZN_ROW_GROUPS;
        }
    } else if constexpr (std::is_same_v<LayoutA, layout::nZ>) {
        groupsN = accumulate || shape.k() == HC_GRAD_CHUNK_ROWS ? FULL_CHUNK_NZ_COLUMN_GROUPS : 1U;
    } else if constexpr (std::is_same_v<LayoutA, layout::zN>) {
        groupsM = shape.m() == HC_GRAD_CHUNK_ROWS ? DX_TILE_GROUPS : 1U;
        groupsN = shape.m() >= DX_MIN_COLUMN_GROUP_ROWS ? DX_TILE_GROUPS : 1U;
    }
    return GradientBlockOrderA2(gridM, gridN, gridM % groupsM == 0U ? groupsM : 1U,
                                gridN % groupsN == 0U ? groupsN : 1U);
}

template <class Element, class LayoutA, class LayoutB, uint32_t TileM, uint32_t TileN, uint32_t TileK, uint32_t L1K,
          class CustomBlock>
struct A2ProjectionBlock {
    using ArchTag = Catlass::Arch::AtlasA2;
    using A = Catlass::Gemm::GemmType<Element, LayoutA>;
    using B = Catlass::Gemm::GemmType<Element, LayoutB>;
    using C = Catlass::Gemm::GemmType<float, Catlass::layout::RowMajor>;
    static constexpr uint32_t PRELOAD_STAGES = 1U;
    static constexpr uint32_t L1_STAGES = 2U;
    static constexpr uint32_t L0C_PING_PONG_STAGES = 2U;
    static constexpr uint32_t L0C_STAGES =
        TileM * TileN * sizeof(float) <= ArchTag::L0C_SIZE / L0C_PING_PONG_STAGES ? L0C_PING_PONG_STAGES : 1U;
    using Policy = Catlass::Gemm::MmadAtlasA2PreloadAsync<PRELOAD_STAGES, L1_STAGES, HC_GRAD_L0_STAGES,
                                                          HC_GRAD_L0_STAGES, L0C_STAGES, false, false>;
    // The packed input and its dense partner have complete 16-row fractals.
    static constexpr bool PACKED_CHUNK =
        std::is_same_v<LayoutB, Catlass::layout::zN> || std::is_same_v<LayoutA, Catlass::layout::nZ>;
    using Copy =
        std::conditional_t<PACKED_CHUNK, Catlass::Gemm::Tile::TileCopy<ArchTag, A, B, C>, HcGradA2TileCopy<A, B, C>>;
    using DefaultBlock = Catlass::Gemm::Block::BlockMmad<Policy, Catlass::GemmShape<TileM, TileN, L1K>,
                                                         Catlass::GemmShape<TileM, TileN, TileK>, A, B, C, void, Copy>;
    using Type = std::conditional_t<std::is_void_v<CustomBlock>, DefaultBlock, CustomBlock>;
};

template <class Element, class LayoutA, class LayoutB, uint32_t TileM, uint32_t TileN, uint32_t TileK, uint32_t L1K,
          bool BalanceRows, class CustomBlock>
CATLASS_DEVICE void RunProjectionTilesA2(GradientResource& resource, AscendC::GlobalTensor<Element>& gmA,
                                         const LayoutA& layoutA, AscendC::GlobalTensor<Element>& gmB,
                                         const LayoutB& layoutB, AscendC::GlobalTensor<float>& gmC,
                                         const Catlass::layout::RowMajor& layoutC, Catlass::GemmCoord shape,
                                         uint32_t ldc, bool accumulate, uint32_t firstWave, uint32_t waveCount,
                                         uint32_t xnPanelRows, uint32_t dxTailRows)
{
    using namespace Catlass;
    using Block = typename A2ProjectionBlock<Element, LayoutA, LayoutB, TileM, TileN, TileK, L1K, CustomBlock>::Type;
    const uint32_t core = AscendC::GetBlockIdx();
    const uint32_t cores = AscendC::GetBlockNum();
    const uint32_t tileRows = ProjectionTileRows<TileM, TileN, BalanceRows>(shape, cores);
    ProjectionSchedule schedule(shape, MakeCoord(tileRows, TileN));
    const uint32_t gridM = (shape.m() + tileRows - 1U) / tileRows;
    const uint32_t gridN = (shape.n() + TileN - 1U) / TileN;
    const auto order = MakeA2ProjectionBlockOrder<LayoutA, LayoutB>(shape, gridM, gridN, accumulate);
    if (accumulate) {
        AscendC::SetAtomicAdd<float>();
    }
    Block block(resource);
    const uint32_t total = schedule.GetCoreLoops();
    // C1b starts its last partial wave on the lowest core IDs. Give
    // the extra G56 tiles to the other end of the core range.
    constexpr bool isG56 = std::is_same_v<LayoutA, layout::nZ>;
    const uint32_t lane = isG56 && total % cores != 0U ? cores - 1U - core : core;
    auto range = ProjectionWaves(total, lane, cores, firstWave, waveCount);
    const bool keepDxRow = std::is_same_v<CustomBlock, HcGradDxPipeline<Element, LayoutA>> || dxTailRows != 0U;
    DxTileRangeA2 dxTiles{};
    if (keepDxRow) {
        const uint32_t prefix = ::CeilDiv(dxTailRows, tileRows) * gridN;
        dxTiles = DxTileRangeA2::Make(total, prefix, core, cores);
        range = {0U, dxTiles.count, 1U};
        gmC.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    }
    for (uint32_t index = range.begin; index < range.end; index += range.step) {
        const uint32_t tile = keepDxRow ? dxTiles.Tile(index) : index;
        const auto coord = keepDxRow ? GemmCoord{tile / gridN, tile % gridN, 0} : order.GetBlockCoord(tile);
        const auto extent = schedule.GetActualBlockShape(coord);
        const uint32_t row = coord.m() * tileRows;
        const uint32_t col = coord.n() * TileN;
        const uint64_t bOffset =
            xnPanelRows == 0U ? layoutB.GetOffset({0U, col}) :
                                static_cast<uint64_t>(col / HC_GRAD_A2_XN_PANEL) * HC_GRAD_A2_XN_PANEL * xnPanelRows +
                                    col % HC_GRAD_A2_XN_PANEL;
        block(gmA[layoutA.GetOffset({row, 0U})], layoutA, gmB[bOffset], layoutB,
              gmC[static_cast<uint64_t>(row) * ldc + col], layoutC, extent);
    }
}
#endif

template <class Element, class LayoutA, uint32_t TileM, uint32_t TileN, uint32_t TileK = HC_GRAD_CUBE_TILE_K,
          class LayoutB = Catlass::layout::RowMajor, uint32_t L1K = HC_GRAD_PROJECTION_L1_TILE_K,
          bool BalanceRows = false, class CustomBlock = void>
#if (CATLASS_ARCH == HC_GRAD_ARCH_A2 && defined(__CCE_ENABLE_ASAN__)) || \
    (CATLASS_ARCH == HC_GRAD_ARCH_A5 && defined(__MSTX_DFX_REPORT__))
// Inline the Cube loop in sanitizer builds so the trace includes the L1 loads,
// MMAD and Fixpipe stores alongside Vector accesses.
CATLASS_DEVICE
#else
// The release kernel shares the block loop between both gamma variants.
__aicore__
    __attribute__((noinline))
#endif
    void
    RunCatlassGemm(GradientResource& resource, GM_ADDR a, GM_ADDR b, GM_ADDR c, Catlass::GemmCoord shape, uint32_t lda,
                   uint32_t ldb, uint32_t ldc, bool accumulate = false, uint32_t firstWave = 0U,
                   uint32_t waveCount = UINT32_MAX, uint32_t xnPanelRows = 0U, uint32_t dxTailRows = 0U)
{
    const auto layoutA = ProjectionLayout<Element, LayoutA>(shape.m(), shape.k(), lda);
    const auto layoutB = ProjectionLayout<Element, LayoutB>(shape.k(), shape.n(), ldb);
    const Catlass::layout::RowMajor layoutC(shape.m(), shape.n(), ldc);
    AscendC::GlobalTensor<Element> gmA, gmB;
    AscendC::GlobalTensor<float> gmC;
    gmA.SetGlobalBuffer(reinterpret_cast<__gm__ Element*>(a));
    gmB.SetGlobalBuffer(reinterpret_cast<__gm__ Element*>(b));
    gmC.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(c));

#if CATLASS_ARCH == HC_GRAD_ARCH_A5
    RunProjectionTilesA5<Element, LayoutA, LayoutB, TileM, TileN, TileK, L1K, BalanceRows>(
        resource, gmA, layoutA, gmB, layoutB, gmC, layoutC, shape, accumulate, firstWave, waveCount);
#else
    RunProjectionTilesA2<Element, LayoutA, LayoutB, TileM, TileN, TileK, L1K, BalanceRows, CustomBlock>(
        resource, gmA, layoutA, gmB, layoutB, gmC, layoutC, shape, ldc, accumulate, firstWave, waveCount, xnPanelRows,
        dxTailRows);
#endif
    AscendC::PipeBarrier<PIPE_ALL>();
    if (accumulate) {
        AscendC::SetAtomicNone();
    }
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
}
// Input and activation gradients are row-major projections. Both weight
// gradients consume token-major Vector output through a column-major A view.
template <typename Element>
struct CatlassGradProjections {
    GradientResource* resource{nullptr};
    using Rows = Catlass::layout::RowMajor;
    using Transpose = Catlass::layout::ColumnMajor;

    CATLASS_DEVICE void RunC1a(GM_ADDR dup, GM_ADDR wUp, GM_ADDR dAct, uint32_t rows, uint32_t r, uint32_t d)
    {
#if CATLASS_ARCH == HC_GRAD_ARCH_A2
        // A one-row token tail still reads the whole weight matrix. Spread its
        // projection columns over Cube cores instead of assigning two large tiles.
        constexpr uint32_t minTunedInputCols = 1024U;
        if (rows <= HC_GRAD_CUBE_TAIL_TILE && d >= minTunedInputCols) {
            constexpr uint32_t tailL1K = 512U;
            RunCatlassGemm<Element, Rows, HC_GRAD_CUBE_TAIL_TILE, HC_GRAD_CUBE_TAIL_TILE, HC_GRAD_CUBE_TILE_K, Rows,
                           tailL1K>(*resource, dup, wUp, dAct, {rows, r, d}, d, r, r);
            return;
        }
        if (rows >= HC_GRAD_PROJECTION_TILE_M && rows % HC_GRAD_CUBE_TAIL_TILE == 0U && d >= minTunedInputCols &&
            d % HC_GRAD_PROJECTION_L1_TILE_K == 0U) {
            RunCatlassGemm<Element, Rows, HC_GRAD_PROJECTION_TILE_M, HC_GRAD_PROJECTION_TILE_N, HC_GRAD_CUBE_TILE_K,
                           Rows, HC_GRAD_PROJECTION_L1_TILE_K, false, HcGradC1aPipeline<Element>>(
                *resource, dup, wUp, dAct, {rows, r, d}, d, r, r);
            return;
        }
#endif
        RunCatlassGemm<Element, Rows, HC_GRAD_PROJECTION_TILE_M, HC_GRAD_PROJECTION_TILE_N>(*resource, dup, wUp, dAct,
                                                                                            {rows, r, d}, d, r, r);
    }

    CATLASS_DEVICE void RunC1b(GM_ADDR dup, GM_ADDR act, GM_ADDR dwUp, uint32_t rows, uint32_t r, uint32_t d,
                               uint32_t firstChunkRows, bool accumulate = false, uint32_t firstWave = 0U,
                               uint32_t waveCount = UINT32_MAX)
    {
#if CATLASS_ARCH == HC_GRAD_ARCH_A2
        using Panel = HcGradDwPanel<Element, HC_GRAD_C1B_TILE_M_A2, HC_GRAD_WEIGHT_GRAD_TILE_N>;
        const bool panelGrid = (accumulate ? firstChunkRows : rows) % Panel::PANEL_K == 0U &&
                               d % HC_GRAD_CUBE_TAIL_TILE == 0U && r % HC_GRAD_CUBE_TAIL_TILE == 0U;
        if (rows <= HC_GRAD_CUBE_TAIL_TILE) {
            if (accumulate && !panelGrid) {
                RunCatlassGemm<Element, Transpose, HC_GRAD_WEIGHT_GRAD_TILE_M, HC_GRAD_WEIGHT_GRAD_TILE_N,
                               HC_GRAD_CUBE_TAIL_TILE, Rows, HC_GRAD_CUBE_TAIL_TILE>(
                    *resource, dup, act, dwUp, {d, r, rows}, d, r, r, accumulate, firstWave, waveCount);
                return;
            }
            RunCatlassGemm<Element, Transpose, HC_GRAD_C1B_TILE_M_A2, HC_GRAD_WEIGHT_GRAD_TILE_N,
                           HC_GRAD_CUBE_TAIL_TILE, Rows, HC_GRAD_CUBE_TAIL_TILE>(
                *resource, dup, act, dwUp, {d, r, rows}, d, r, r, accumulate, firstWave, waveCount);
            return;
        }
        if (panelGrid && accumulate) {
            RunCatlassGemm<Element, Transpose, HC_GRAD_C1B_TILE_M_A2, HC_GRAD_WEIGHT_GRAD_TILE_N>(
                *resource, dup, act, dwUp, {d, r, rows}, d, r, r, accumulate, firstWave, waveCount);
            return;
        }
        if (panelGrid) {
            RunCatlassGemm<Element, Transpose, HC_GRAD_C1B_TILE_M_A2, HC_GRAD_WEIGHT_GRAD_TILE_N, HC_GRAD_CUBE_TILE_K,
                           Rows, Panel::PANEL_K, false, Panel>(*resource, dup, act, dwUp, {d, r, rows}, d, r, r,
                                                               accumulate, firstWave, waveCount);
            return;
        }
#endif
        RunCatlassGemm<Element, Transpose, HC_GRAD_WEIGHT_GRAD_TILE_M, HC_GRAD_WEIGHT_GRAD_TILE_N>(
            *resource, dup, act, dwUp, {d, r, rows}, d, r, r, accumulate, firstWave, waveCount);
    }

    CATLASS_DEVICE void RunG56MergedPacked(GM_ADDR packed, GM_ADDR xn, GM_ADDR weights, uint32_t rows, uint32_t r,
                                           uint32_t d, uint32_t stride, uint32_t gateRows, bool gate,
                                           uint32_t firstChunkRows, bool accumulate = false, uint32_t xnPanelRows = 0U)
    {
        const uint32_t xnStride = xnPanelRows == 0U ? d : HC_GRAD_A2_XN_PANEL;
        const uint32_t weightRows = r + (gate ? gateRows : 0U);
#if CATLASS_ARCH == HC_GRAD_ARCH_A2
        using Panel = HcGradDwPanel<Element, HC_GRAD_WEIGHT_GRAD_TILE_M, HC_GRAD_PROJECTION_TILE_N>;
        const bool panelGrid = (accumulate ? firstChunkRows : rows) % Panel::PANEL_K == 0U &&
                               d % HC_GRAD_CUBE_TAIL_TILE == 0U && weightRows % HC_GRAD_CUBE_TAIL_TILE == 0U &&
                               stride % HC_GRAD_CUBE_TAIL_TILE == 0U;
        if (rows <= HC_GRAD_CUBE_TAIL_TILE) {
            if (accumulate && !panelGrid) {
                RunCatlassGemm<Element, Transpose, HC_GRAD_WEIGHT_GRAD_TILE_M, HC_GRAD_WEIGHT_GRAD_TILE_N,
                               HC_GRAD_CUBE_TAIL_TILE, Rows, HC_GRAD_CUBE_TAIL_TILE>(
                    *resource, packed, xn, weights, {weightRows, d, rows}, stride, xnStride, d, accumulate, 0U,
                    UINT32_MAX, xnPanelRows);
                return;
            }
            RunCatlassGemm<Element, Transpose, HC_GRAD_WEIGHT_GRAD_TILE_M, HC_GRAD_PROJECTION_TILE_N,
                           HC_GRAD_CUBE_TAIL_TILE, Rows, HC_GRAD_CUBE_TAIL_TILE>(
                *resource, packed, xn, weights, {weightRows, d, rows}, stride, xnStride, d, accumulate, 0U, UINT32_MAX,
                xnPanelRows);
            return;
        }
        if (panelGrid && accumulate) {
            RunCatlassGemm<Element, Transpose, HC_GRAD_WEIGHT_GRAD_TILE_M, HC_GRAD_PROJECTION_TILE_N>(
                *resource, packed, xn, weights, {weightRows, d, rows}, stride, xnStride, d, accumulate, 0U, UINT32_MAX,
                xnPanelRows);
            return;
        }
        if (panelGrid) {
            RunCatlassGemm<Element, Transpose, HC_GRAD_WEIGHT_GRAD_TILE_M, HC_GRAD_PROJECTION_TILE_N,
                           HC_GRAD_CUBE_TILE_K, Rows, Panel::PANEL_K, false, Panel>(
                *resource, packed, xn, weights, {weightRows, d, rows}, stride, xnStride, d, accumulate, 0U, UINT32_MAX,
                xnPanelRows);
            return;
        }
#endif
        RunCatlassGemm<Element, Transpose, HC_GRAD_WEIGHT_GRAD_TILE_M, HC_GRAD_WEIGHT_GRAD_TILE_N>(
            *resource, packed, xn, weights, {weightRows, d, rows}, stride, xnStride, d, accumulate, 0U, UINT32_MAX,
            xnPanelRows);
    }

    CATLASS_DEVICE void RunG56DirectPacked(GM_ADDR packed, GM_ADDR xn, GM_ADDR dwDown, GM_ADDR dwGate, uint32_t rows,
                                           uint32_t r, uint32_t d, uint32_t stride, uint32_t gateRows, bool gate)
    {
        RunCatlassGemm<Element, Transpose, HC_GRAD_WEIGHT_GRAD_TILE_M, HC_GRAD_WEIGHT_GRAD_TILE_N>(
            *resource, packed, xn, dwDown, {r, d, rows}, stride, d, d);
        if (gate) {
            // dwGate is the padded FP32 accumulator. The epilogue writes C real rows.
            RunCatlassGemm<Element, Transpose, HC_GRAD_WEIGHT_GRAD_TILE_M, HC_GRAD_WEIGHT_GRAD_TILE_N>(
                *resource, packed + r * sizeof(Element), xn, dwGate, {gateRows, d, rows}, stride, d, d);
        }
    }

    CATLASS_DEVICE void RunDx(GM_ADDR packed, GM_ADDR wDown, GM_ADDR, GM_ADDR concat, GM_ADDR dx, uint32_t rows,
                              uint32_t d, uint32_t r, uint32_t c, uint32_t stride, bool gate, uint32_t tailRows)
    {
        const uint32_t k = r + (gate ? c : 0U);
#if CATLASS_ARCH == HC_GRAD_ARCH_A2
        constexpr uint32_t tailL1K = 384U;
        if (rows <= HC_GRAD_CUBE_TAIL_TILE) {
            RunCatlassGemm<Element, Rows, HC_GRAD_CUBE_TAIL_TILE, HC_GRAD_PROJECTION_TILE_N, HC_GRAD_CUBE_TILE_K, Rows,
                           tailL1K>(*resource, packed, gate ? concat : wDown, dx, {rows, d, k}, stride, d, d, false, 0U,
                                    UINT32_MAX, 0U, tailRows);
            return;
        }
        if (rows % HC_GRAD_CUBE_TAIL_TILE == 0U && d % HC_GRAD_CUBE_TAIL_TILE == 0U &&
            stride % HC_GRAD_CUBE_TAIL_TILE == 0U) {
            RunCatlassGemm<Element, Rows, HC_GRAD_PROJECTION_TILE_M, HC_GRAD_PROJECTION_TILE_N, HC_GRAD_CUBE_TILE_K,
                           Rows, HC_GRAD_PROJECTION_L1_TILE_K, false, HcGradDxPipeline<Element>>(
                *resource, packed, gate ? concat : wDown, dx, {rows, d, k}, stride, d, d, false, 0U, UINT32_MAX, 0U,
                tailRows);
            return;
        }
#endif
        RunCatlassGemm<Element, Rows, HC_GRAD_PROJECTION_TILE_M, HC_GRAD_PROJECTION_TILE_N>(
            *resource, packed, gate ? concat : wDown, dx, {rows, d, k}, stride, d, d, false, 0U, UINT32_MAX, 0U,
            tailRows);
    }
};
} // namespace TextGatedResidualGrad
#endif
