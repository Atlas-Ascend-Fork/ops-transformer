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

#include "../../../../op_host/op_tiling/common/allto_all_hccl_utils.h"

// HCCL utils 符号对 UT executable 不可见；与 all_gather_hccl_utils 白盒惯例相同，#include 编入本 TU。
#include "../../../../op_host/op_tiling/common/allto_all_hccl_utils.cpp"

namespace {

using namespace MC2Tiling;

CutResult MakeCut(uint64_t longTileLen, uint64_t numShortTile = 0, uint64_t shortTileLen = 0)
{
    CutResult cut{};
    cut.longTileLen = longTileLen;
    cut.numLongTile = 1;
    cut.shortTileLen = shortTileLen;
    cut.numShortTile = numShortTile;
    cut.totalTileCnt = 1 + numShortTile;
    cut.shortTileAtBack = true;
    return cut;
}

} // namespace

TEST(AllToAllHcclUtilsTest, CheckCcuTotalCommSizeRejectsZeroCommSize)
{
    CommSizeInfo zeroInner{0, 2};
    EXPECT_EQ(CheckCcuTotalCommSize(1024, zeroInner, HCCL_MAX_TOTAL_TILES, "ut"), ge::GRAPH_FAILED);

    CommSizeInfo zeroDtype{8192, 0};
    EXPECT_EQ(CheckCcuTotalCommSize(1024, zeroDtype, HCCL_MAX_TOTAL_TILES, "ut"), ge::GRAPH_FAILED);
}

TEST(AllToAllHcclUtilsTest, CheckCcuTotalCommSizeRejectsOverflowVolume)
{
    // perPeerRowBytes=16384; maxTotalBytes/row = 63 * 256MB / 16384; exceed that M
    CommSizeInfo commSize{8192, 2};
    const uint64_t maxRows = HCCL_MAX_TOTAL_TILES * HCCL_MEM_LIMIT / (8192ULL * 2ULL);
    EXPECT_EQ(CheckCcuTotalCommSize(maxRows + 1, commSize, HCCL_MAX_TOTAL_TILES, "ut"), ge::GRAPH_FAILED);
    EXPECT_EQ(CheckCcuTotalCommSize(maxRows, commSize, HCCL_MAX_TOTAL_TILES, "ut"), ge::GRAPH_SUCCESS);
}

TEST(AllToAllHcclUtilsTest, AdjustCutResultForCCURejectsZeroMaxTotalTiles)
{
    auto cut = MakeCut(128);
    CommSizeInfo commSize{8192, 2};
    EXPECT_EQ(AdjustCutResultForCCU(cut, 512, commSize, "ut", 0), ge::GRAPH_FAILED);
}

TEST(AllToAllHcclUtilsTest, AdjustCutResultForCCURejectsZeroCommSize)
{
    auto cut = MakeCut(128);
    CommSizeInfo zeroInner{0, 2};
    EXPECT_EQ(AdjustCutResultForCCU(cut, 512, zeroInner, "ut"), ge::GRAPH_FAILED);

    CommSizeInfo zeroDtype{8192, 0};
    EXPECT_EQ(AdjustCutResultForCCU(cut, 512, zeroDtype, "ut"), ge::GRAPH_FAILED);
}

TEST(AllToAllHcclUtilsTest, AdjustCutResultForCCUNoOpWhenWithinLimit)
{
    auto cut = MakeCut(128);
    CommSizeInfo commSize{8192, 2}; // 128 * 16384 << 256MB
    EXPECT_EQ(AdjustCutResultForCCU(cut, 512, commSize, "ut"), ge::GRAPH_SUCCESS);
    EXPECT_EQ(cut.longTileLen, 128U);
}

TEST(AllToAllHcclUtilsTest, AdjustCutResultForCCUNoOpWhenMaxTileLenZero)
{
    auto cut = MakeCut(0);
    cut.numLongTile = 0;
    cut.totalTileCnt = 0;
    CommSizeInfo commSize{8192, 2};
    EXPECT_EQ(AdjustCutResultForCCU(cut, 512, commSize, "ut"), ge::GRAPH_SUCCESS);
}

TEST(AllToAllHcclUtilsTest, AdjustCutResultForCCUResplitsWhenExceedsLimit)
{
    // 20000 * 8192 * 2 = 327680000 > 256MB → 触发重切
    auto cut = MakeCut(20000);
    CommSizeInfo commSize{8192, 2};
    const uint64_t mValue = 50000;
    EXPECT_EQ(AdjustCutResultForCCU(cut, mValue, commSize, "ut"), ge::GRAPH_SUCCESS);
    // maxTileM = 256MB/(8192*2)=16384, tileM=16384
    EXPECT_EQ(cut.longTileLen, 16384U);
    EXPECT_EQ(cut.numLongTile, 3U);
    EXPECT_EQ(cut.shortTileLen, 848U);
    EXPECT_EQ(cut.numShortTile, 1U);
    EXPECT_EQ(cut.totalTileCnt, 4U);
    EXPECT_TRUE(cut.shortTileAtBack);
}

TEST(AllToAllHcclUtilsTest, AdjustCutResultForCCUResplitWithShortTilePrefer)
{
    // short 更大时 GetMaxTileLen 走 short 分支；仍应触发重切
    auto cut = MakeCut(100, 1, 30000);
    CommSizeInfo commSize{8192, 2};
    EXPECT_EQ(AdjustCutResultForCCU(cut, 50000, commSize, "ut"), ge::GRAPH_SUCCESS);
    EXPECT_EQ(cut.longTileLen, 16384U);
}

TEST(AllToAllHcclUtilsTest, AdjustCutResultForCCUSingleBlockWhenMLessThanTileM)
{
    // 超限但 mValue < tileM → ApplyTileSplit 的 numLongTile==0 分支
    auto cut = MakeCut(20000);
    CommSizeInfo commSize{8192, 2};
    EXPECT_EQ(AdjustCutResultForCCU(cut, 1000, commSize, "ut"), ge::GRAPH_SUCCESS);
    EXPECT_EQ(cut.longTileLen, 1000U);
    EXPECT_EQ(cut.numLongTile, 1U);
    EXPECT_EQ(cut.shortTileLen, 0U);
    EXPECT_EQ(cut.numShortTile, 0U);
}

TEST(AllToAllHcclUtilsTest, AdjustCutResultForCCURejectsMaxTileMBelowAlign)
{
    // maxTileM = 256MB / 1048577 < 256 → 对齐失败
    auto cut = MakeCut(40000);
    CommSizeInfo commSize{1048577, 1};
    EXPECT_EQ(AdjustCutResultForCCU(cut, 100000, commSize, "ut"), ge::GRAPH_FAILED);
}

TEST(AllToAllHcclUtilsTest, AdjustCutResultForCCURejectsWhenTileCntExceedsBudget)
{
    // 重切后 totalTileCnt 很大，maxTotalTiles 故意设小
    auto cut = MakeCut(20000);
    CommSizeInfo commSize{8192, 2};
    // tileM=16384, mValue=200000 → numLong≈12 + short → > 2
    EXPECT_EQ(AdjustCutResultForCCU(cut, 200000, commSize, "ut", 2), ge::GRAPH_FAILED);
}
