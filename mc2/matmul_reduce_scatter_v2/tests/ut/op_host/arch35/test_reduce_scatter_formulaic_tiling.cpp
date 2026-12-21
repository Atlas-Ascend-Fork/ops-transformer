/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include "graph/types.h"

// common 拟合符号见 agmm op_host/test_mc2_formulaic_common_symbols_tiling.cpp；此处只拉声明 + 算子实现。
#include "../../../../../common/op_host/op_tiling/hccl_performance.h"
#include "../../../../../common/op_host/op_tiling/matmul_performance.h"
#include "../../../../../common/matmul/op_host/op_tiling/hccl_performance_arch35.h"
#include "../../../../../common/matmul/op_host/op_tiling/hccl_formulaic_tiling.h"
#include "../../../../../common/op_host/op_tiling/mc2_fit_based_balance_tiling.h"
#include "../../../../op_host/op_tiling/reduce_scatter_formulaic_tiling.cpp"
// fit_balance.cpp 与 formulaic 同名静态常量冲突，宏重命名后编入同一 TU
#define AICPU_M_TILE_CAP AICPU_M_TILE_CAP_FIT_BALANCE
#include "../../../../op_host/op_tiling/arch35/reduce_scatter_fit_balance_tiling.cpp"
#undef AICPU_M_TILE_CAP

namespace {

mc2tiling::TilingArgs MakeRsFormulaicArgs(uint64_t m, uint64_t k, uint64_t n, uint32_t rankDim,
                                          uint64_t aicCoreNum = 32, ge::DataType dtype = ge::DT_FLOAT16)
{
    mc2tiling::TilingArgs args{};
    args.cmdType = mc2tiling::AicpuComType::HCCL_CMD_REDUCE_SCATTER;
    args.rankDim = rankDim;
    args.mValue = m;
    args.kValue = k;
    args.nValue = n;
    args.orgMValue = m;
    args.orgKValue = k;
    args.orgNValue = n;
    args.inputDtypeSize = ge::GetSizeByDataType(dtype);
    args.outputDtypeSize = args.inputDtypeSize;
    args.aicCoreNum = aicCoreNum;
    args.geAType = dtype;
    args.geBType = dtype;
    args.geCType = dtype;
    args.aType = matmul_tiling::DataType::DT_FLOAT16;
    args.bType = matmul_tiling::DataType::DT_FLOAT16;
    args.cType = matmul_tiling::DataType::DT_FLOAT16;
    if (dtype == ge::DT_FLOAT8_E4M3FN) {
        args.aType = matmul_tiling::DataType::DT_FLOAT8_E4M3FN;
        args.bType = matmul_tiling::DataType::DT_FLOAT8_E4M3FN;
    }
    return args;
}

CutResult RunRsFormulaic(const mc2tiling::TilingArgs& args, uint32_t rankDim, NpuArch npuArch = Ops::Base::DAV_2201,
                         bool isAicpu = false, SocVersion_2201 soc = SocVersion_2201::SOC910_B,
                         bool keepAligned = false, bool alignMin = false)
{
    MMPlusReduceScatter tile(args, rankDim, KernelType::REDUCE_SCATTER, npuArch, false, isAicpu, soc);
    if (keepAligned) {
        tile.SetTileAlignment(true, alignMin);
    }
    tile.GetTiling();
    return tile.tilingM_.cutRes;
}

TEST(ReduceScatterFormulaicTilingTest, Dav3510A5Basic)
{
    auto args = MakeRsFormulaicArgs(4096, 1536, 8192, 8);
    auto cut = RunRsFormulaic(args, 8, Ops::Base::DAV_3510);
    EXPECT_GT(cut.totalTileCnt, 0U);
}

TEST(ReduceScatterFormulaicTilingTest, Dav9201AicpuBasic)
{
    auto args = MakeRsFormulaicArgs(4096, 1536, 8192, 8);
    auto cut = RunRsFormulaic(args, 8, Ops::Base::DAV_9201, true);
    EXPECT_GT(cut.totalTileCnt, 0U);
}

TEST(ReduceScatterFormulaicTilingTest, Dav9201AicpuApaceAligned)
{
    auto args = MakeRsFormulaicArgs(8192, 1536, 12288, 8);
    auto cut = RunRsFormulaic(args, 8, Ops::Base::DAV_9201, true, SocVersion_2201::SOC910_B, true, true);
    EXPECT_GT(cut.totalTileCnt, 0U);
}

TEST(ReduceScatterFormulaicTilingTest, Dav9201AicpuApaceAlignedRank2)
{
    auto args = MakeRsFormulaicArgs(8192, 1536, 8192, 2);
    auto cut = RunRsFormulaic(args, 2, Ops::Base::DAV_9201, true, SocVersion_2201::SOC910_B, true, false);
    EXPECT_GT(cut.totalTileCnt, 0U);
}

TEST(ReduceScatterFormulaicTilingTest, Dav9201AicpuRank16EvenSplit)
{
    // AICPU 16P + 小 M + shortTileAtBack → evenSplitTwo
    auto args = MakeRsFormulaicArgs(1024, 1536, 8192, 16);
    auto cut = RunRsFormulaic(args, 16, Ops::Base::DAV_9201, true);
    EXPECT_GT(cut.totalTileCnt, 0U);
}

TEST(ReduceScatterFormulaicTilingTest, Dav9201AicpuRank16LargeMCap)
{
    auto args = MakeRsFormulaicArgs(16384, 1536, 8192, 16);
    auto cut = RunRsFormulaic(args, 16, Ops::Base::DAV_9201, true, SocVersion_2201::SOC910_B, true, true);
    EXPECT_GT(cut.totalTileCnt, 0U);
}

TEST(ReduceScatterFormulaicTilingTest, Soc910BComputeBound)
{
    auto args = MakeRsFormulaicArgs(4096, 8192, 1280, 8);
    auto cut = RunRsFormulaic(args, 8, Ops::Base::DAV_2201, false, SocVersion_2201::SOC910_B);
    EXPECT_GT(cut.totalTileCnt, 0U);
}

TEST(ReduceScatterFormulaicTilingTest, Soc91093CommFactor)
{
    auto args = MakeRsFormulaicArgs(512, 8192, 1280, 8);
    auto cut = RunRsFormulaic(args, 8, Ops::Base::DAV_2201, false, SocVersion_2201::SOC910_93);
    EXPECT_GT(cut.totalTileCnt, 0U);
}

TEST(ReduceScatterFormulaicTilingTest, Soc910BBwGrowthByShapeLargeNK)
{
    auto args = MakeRsFormulaicArgs(512, 10000, 6000, 8);
    auto cut = RunRsFormulaic(args, 8, Ops::Base::DAV_2201, false, SocVersion_2201::SOC910_B);
    EXPECT_GT(cut.totalTileCnt, 0U);
}

TEST(ReduceScatterFormulaicTilingTest, Soc910BBwGrowthByUtil)
{
    auto args = MakeRsFormulaicArgs(8192, 8192, 8192, 8);
    auto cut = RunRsFormulaic(args, 8, Ops::Base::DAV_2201, false, SocVersion_2201::SOC910_B);
    EXPECT_GT(cut.totalTileCnt, 0U);
}

TEST(ReduceScatterFormulaicTilingTest, Soc910BRank2ComputeBound)
{
    auto args = MakeRsFormulaicArgs(8192, 4096, 4096, 2);
    auto cut = RunRsFormulaic(args, 2, Ops::Base::DAV_2201, false, SocVersion_2201::SOC910_B);
    EXPECT_GT(cut.totalTileCnt, 0U);
}

TEST(ReduceScatterFormulaicTilingTest, Soc910BRank2SmallDimAlignUp)
{
    auto args = MakeRsFormulaicArgs(8192, 1024, 1024, 2);
    auto cut = RunRsFormulaic(args, 2, Ops::Base::DAV_2201, false, SocVersion_2201::SOC910_B);
    EXPECT_GT(cut.totalTileCnt, 0U);
}

TEST(ReduceScatterFormulaicTilingTest, Soc910BCommBoundStrongTp)
{
    auto args = MakeRsFormulaicArgs(256, 16384, 6144, 8);
    auto cut = RunRsFormulaic(args, 8, Ops::Base::DAV_2201, false, SocVersion_2201::SOC910_B);
    EXPECT_GT(cut.totalTileCnt, 0U);
}

TEST(ReduceScatterFormulaicTilingTest, Soc910BNoCutSmallShape)
{
    auto args = MakeRsFormulaicArgs(64, 512, 512, 8);
    auto cut = RunRsFormulaic(args, 8, Ops::Base::DAV_2201, false, SocVersion_2201::SOC910_B);
    EXPECT_EQ(cut.numLongTile, 1U);
}

TEST(ReduceScatterFormulaicTilingTest, ConfigureApaceAndComputes)
{
    auto args = MakeRsFormulaicArgs(4096, 1024, 8192, 4);
    MMPlusReduceScatter tile(args, 4, KernelType::REDUCE_SCATTER, Ops::Base::DAV_9201, false, true);
    tile.SetComputesPerCycle(MatmulPerformance::COMPUTES_PER_CYCLE);
    tile.ConfigureApaceFormulaModel(true);
    tile.SetTileAlignment(true, true);
    tile.GetTiling();
    EXPECT_GT(tile.tilingM_.cutRes.totalTileCnt, 0U);
}

TEST(ReduceScatterFormulaicTilingTest, ConfigureApaceNonLegacy)
{
    auto args = MakeRsFormulaicArgs(4096, 1024, 8192, 2);
    MMPlusReduceScatter tile(args, 2, KernelType::REDUCE_SCATTER, Ops::Base::DAV_9201, false, true);
    tile.ConfigureApaceFormulaModel(false);
    tile.SetTileAlignment(true, false);
    tile.GetTiling();
    EXPECT_GT(tile.tilingM_.cutRes.totalTileCnt, 0U);
}

TEST(ReduceScatterFormulaicTilingTest, DeterministicSoc910B)
{
    auto args = MakeRsFormulaicArgs(4096, 1536, 4096, 8);
    MMPlusReduceScatter tile(args, 8, KernelType::REDUCE_SCATTER, Ops::Base::DAV_2201, true, false,
                             SocVersion_2201::SOC910_B);
    tile.GetTiling();
    EXPECT_GT(tile.tilingM_.cutRes.totalTileCnt, 0U);
}

TEST(ReduceScatterFormulaicTilingTest, Soc910BBwGrowthByShapeOnly)
{
    // cubeUtil 高时走 bwGrowthByShape（k>=8192 且 n>5120）
    auto args = MakeRsFormulaicArgs(512, 9000, 6000, 8);
    auto cut = RunRsFormulaic(args, 8, Ops::Base::DAV_2201, false, SocVersion_2201::SOC910_B);
    EXPECT_GT(cut.totalTileCnt, 0U);
}

TEST(ReduceScatterFormulaicTilingTest, Dav9201ApaceBalanceCutShape)
{
    // keepAligned + 较大 M：尽量命中 FitApace balanceCut / moreFrontTile
    auto args = MakeRsFormulaicArgs(2048, 1024, 2048, 2);
    auto cut = RunRsFormulaic(args, 2, Ops::Base::DAV_9201, true, SocVersion_2201::SOC910_B, true, true);
    EXPECT_GT(cut.totalTileCnt, 0U);
}

TEST(ReduceScatterFormulaicTilingTest, Dav9201ApaceMaxTileCap)
{
    auto args = MakeRsFormulaicArgs(32768, 512, 512, 16);
    auto cut = RunRsFormulaic(args, 16, Ops::Base::DAV_9201, true, SocVersion_2201::SOC910_B, true, true);
    EXPECT_GT(cut.totalTileCnt, 0U);
}

TEST(ReduceScatterFormulaicTilingTest, Soc910BIncreaseMinLenDeterministic)
{
    // deterministic + 计算偏多 → increaseMinLen 分支
    auto args = MakeRsFormulaicArgs(8192, 1024, 1024, 8);
    MMPlusReduceScatter tile(args, 8, KernelType::REDUCE_SCATTER, Ops::Base::DAV_2201, true, false,
                             SocVersion_2201::SOC910_B);
    tile.GetTiling();
    EXPECT_GT(tile.tilingM_.cutRes.totalTileCnt, 0U);
}

TEST(ReduceScatterFitBalanceTilingTest, AicpuApaceLargeMMaxTile)
{
    auto args = MakeRsFormulaicArgs(16384, 1024, 1024, 8);
    MMReduceScatterFitBalanceTiling<> tile(args, KernelType::REDUCE_SCATTER_VIA_ALL_TO_ALL, TopoType::EIGHT_P, true);
    tile.SetApaceTileAlignment(true);
    EXPECT_GT(tile.GetTiling().totalTileCnt, 0U);
}

TEST(ReduceScatterFitBalanceTilingTest, AicpuApaceRank4MoreFront)
{
    auto args = MakeRsFormulaicArgs(4096, 512, 2048, 4);
    MMReduceScatterFitBalanceTiling<> tile(args, KernelType::REDUCE_SCATTER_VIA_ALL_TO_ALL, TopoType::STANDARD_CARD,
                                           true);
    tile.SetApaceTileAlignment(true);
    EXPECT_GT(tile.GetTiling().totalTileCnt, 0U);
}

TEST(ReduceScatterFitBalanceTilingTest, CcuNoApaceL2AndLargeN)
{
    auto args = MakeRsFormulaicArgs(2048, 8192, 65536, 4);
    MMReduceScatterFitBalanceTiling<> tile(args, KernelType::REDUCE_SCATTER_VIA_ALL_TO_ALL, TopoType::STANDARD_CARD,
                                           false);
    EXPECT_GT(tile.GetTiling().totalTileCnt, 0U);
}

TEST(ReduceScatterFitBalanceTilingTest, PerfCopyCtor960Apace)
{
    auto args = MakeRsFormulaicArgs(8192, 1536, 8192, 8);
    MatmulPerformance960dt mm(args);
    HCCLPerformance960dt comm(args.rankDim, KernelType::REDUCE_SCATTER, TopoType::EIGHT_P);
    MMReduceScatterFitBalanceTiling960 tile(args, mm, comm, true);
    tile.SetApaceTileAlignment(true);
    EXPECT_GT(tile.GetTiling().totalTileCnt, 0U);
}

TEST(ReduceScatterFitBalanceTilingTest, ApaceMoreFrontSmallNk)
{
    // goodLinearityShape=false（小 NK）时 balanceCut 不触发，尽量保留 largeBackTile → moreFrontTile
    auto args = MakeRsFormulaicArgs(3072, 256, 512, 4);
    MMReduceScatterFitBalanceTiling<> tile(args, KernelType::REDUCE_SCATTER_VIA_ALL_TO_ALL, TopoType::STANDARD_CARD,
                                           true);
    tile.SetApaceTileAlignment(true);
    EXPECT_GT(tile.GetTiling().totalTileCnt, 0U);
}

TEST(ReduceScatterFitBalanceTilingTest, ApaceRedistributeTwoTiles)
{
    // 逼近 totalTileCnt==2 → RedistributeTile 分支
    auto args = MakeRsFormulaicArgs(512, 256, 256, 2);
    MMReduceScatterFitBalanceTiling<> tile(args, KernelType::REDUCE_SCATTER_VIA_ALL_TO_ALL, TopoType::STANDARD_CARD,
                                           false);
    tile.SetApaceTileAlignment(true);
    EXPECT_GT(tile.GetTiling().totalTileCnt, 0U);
}

TEST(ReduceScatterFormulaicTilingTest, Soc910BIncreaseMinLenExtremeCompute)
{
    auto args = MakeRsFormulaicArgs(16384, 256, 256, 8);
    MMPlusReduceScatter tile(args, 8, KernelType::REDUCE_SCATTER, Ops::Base::DAV_2201, true, false,
                             SocVersion_2201::SOC910_B);
    tile.GetTiling();
    EXPECT_GT(tile.tilingM_.cutRes.totalTileCnt, 0U);
}

TEST(ReduceScatterFormulaicTilingTest, Rank2ApaceSmallDimAlignUp)
{
    // rank2 + keepAligned + 小 N/K，尽量 shortTileAtBack → smallDimAlignUp
    auto args = MakeRsFormulaicArgs(4096, 512, 512, 2);
    auto cut = RunRsFormulaic(args, 2, Ops::Base::DAV_2201, false, SocVersion_2201::SOC910_B, true, false);
    EXPECT_GT(cut.totalTileCnt, 0U);
}

} // namespace
