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
#include "../../../../op_host/op_tiling/arch35/all_gather_hccl_utils.h"

// HCCL utils 符号对 UT executable 不可见，与 formulaic UT 相同通过 #include 编入本 TU。
#include "../../../../op_host/op_tiling/arch35/all_gather_hccl_utils.cpp"

// 通信算法表与选择器符号对 UT executable 不可见(arch35 源码按 SoC 条件编入), 同 hccl_utils 通过 #include 编入本 TU;
// selector.cpp 仅在此 TU 编入一次, mrs 的算法表 TU 在链接期复用本 TU 提供的选择器符号
#include "op_host/util/op_const_def.h"
#include "../../../../../common/utils/mc2_comm_algo_selector.cpp"
#include "../../../../op_host/op_tiling/arch35/all_gather_comm_algo_table.cpp"

namespace {

using namespace optiling;

CutResult MakeCutResult(uint64_t longTileLen)
{
    CutResult cut{};
    cut.longTileLen = longTileLen;
    cut.numLongTile = 1;
    cut.shortTileAtBack = true;
    cut.totalTileCnt = 1; // 对齐 formulaic 契约: 合法切分 totalTileCnt 恒 ≥ 1
    return cut;
}

} // namespace

TEST(AllGatherHcclUtilsTest, ApplyTileSplitWithTail)
{
    auto cut = MakeCutResult(4096);
    CommSizeInfo commSize{8192, 2, 4};
    ApplyTileSplit(cut, 1200, 256, commSize, "ut");
    EXPECT_EQ(cut.longTileLen, 256U);
    EXPECT_EQ(cut.numLongTile, 4U);
    EXPECT_EQ(cut.shortTileLen, 176U);
    EXPECT_EQ(cut.numShortTile, 1U);
}

TEST(AllGatherHcclUtilsTest, ApplyTileSplitPerfectAlign)
{
    auto cut = MakeCutResult(4096);
    CommSizeInfo commSize{8192, 2, 4};
    ApplyTileSplit(cut, 512, 256, commSize, "ut");
    EXPECT_EQ(cut.shortTileLen, 0U);
    EXPECT_EQ(cut.numShortTile, 0U);
    EXPECT_EQ(cut.numLongTile, 2U);
}

TEST(AllGatherHcclUtilsTest, ApplyTileSplitSingleBlockWhenMLessThanTileM)
{
    auto cut = MakeCutResult(4096);
    CommSizeInfo commSize{8192, 2, 4};
    ApplyTileSplit(cut, 100, 256, commSize, "ut");
    EXPECT_EQ(cut.longTileLen, 100U);
    EXPECT_EQ(cut.numLongTile, 1U);
    EXPECT_EQ(cut.shortTileLen, 0U);
}

TEST(AllGatherHcclUtilsTest, ApplyTileSplitExceedsLimitEarlyReturn)
{
    auto cut = MakeCutResult(4096);
    CommSizeInfo commSize{268436, 2, 4};
    // 单块 per-pair: 500 * 536872 = 268436000B > 256MB, 防御性校验提前返回
    ApplyTileSplit(cut, 500, 512, commSize, "ut");
    EXPECT_EQ(cut.longTileLen, 4096U);
}

TEST(AllGatherHcclUtilsTest, AdjustCutResultForCCUFullPath)
{
    auto cut = MakeCutResult(4096);
    CommSizeInfo commSize{8192, 2, 4};
    // cap = 16384 -> 候选 16384, 轮次 ceil(50000/16384) = 4 <= 62
    AdjustCutResultForCCU(cut, 50000, commSize, "ut");
    EXPECT_EQ(cut.longTileLen, 16384U);
    EXPECT_EQ(cut.numLongTile, 3U);
    EXPECT_EQ(cut.shortTileLen, 848U);
    EXPECT_EQ(cut.numShortTile, 1U);
    EXPECT_EQ(cut.totalTileCnt, 4U);
}

TEST(AllGatherHcclUtilsTest, AdjustCutResultForCCUNoOpWhenMCoversByCandidate)
{
    auto cut = MakeCutResult(128);
    CommSizeInfo commSize{8192, 2, 4};
    // 候选 16384 >= M=512: 单轮容纳, 保留模型配平切分
    AdjustCutResultForCCU(cut, 512, commSize, "ut");
    EXPECT_EQ(cut.longTileLen, 128U);
}

TEST(AllGatherHcclUtilsTest, AdjustCutResultForCCUBf16FourCardGolden)
{
    auto cut = MakeCutResult(4096);
    CommSizeInfo commSize{4096, 2, 4}; // bf16: 每行 4096*2=8KB, cap=32768 -> 候选 16384
    AdjustCutResultForCCU(cut, 40954, commSize, "ut_bf16_4p");
    EXPECT_EQ(cut.longTileLen, 16384U);
    EXPECT_EQ(cut.numLongTile, 2U);
    EXPECT_EQ(cut.shortTileLen, 8186U);
    EXPECT_EQ(cut.numShortTile, 1U);
    EXPECT_EQ(cut.totalTileCnt, 3U);
}

TEST(AllGatherHcclUtilsTest, AdjustCutResultForCCUMxfp8FourCardGolden)
{
    auto cut = MakeCutResult(4096);
    CommSizeInfo commSize{4096, 1, 4}; // mxfp8: 每行 4096*1=4KB, cap=65536 -> 候选 16384
    AdjustCutResultForCCU(cut, 40954, commSize, "ut_mxfp8_4p");
    EXPECT_EQ(cut.longTileLen, 16384U);
    EXPECT_EQ(cut.numLongTile, 2U);
    EXPECT_EQ(cut.shortTileLen, 8186U);
    EXPECT_EQ(cut.numShortTile, 1U);
    EXPECT_EQ(cut.totalTileCnt, 3U);
}

TEST(AllGatherHcclUtilsTest, AdjustCutResultForCCUMxfp8SixteenCardMaskingTier)
{
    auto cut = MakeCutResult(4096);
    CommSizeInfo commSize{4096, 1, 16}; // 16P 降档 4096
    // 等长重切 [4096 x9, 4090]
    AdjustCutResultForCCU(cut, 40954, commSize, "ut_mxfp8_16p");
    EXPECT_EQ(cut.longTileLen, 4096U);
    EXPECT_EQ(cut.numLongTile, 9U);
    EXPECT_EQ(cut.shortTileLen, 4090U);
    EXPECT_EQ(cut.numShortTile, 1U);
    EXPECT_EQ(cut.totalTileCnt, 10U);
}

TEST(AllGatherHcclUtilsTest, AdjustCutResultForCCUMaskingTierBoundary)
{
    auto cut15 = MakeCutResult(4096);
    CommSizeInfo commSize15{4096, 1, 15}; // 恰低于档位阈值: 不降档
    AdjustCutResultForCCU(cut15, 40954, commSize15, "ut_r15");
    EXPECT_EQ(cut15.longTileLen, 16384U);

    auto cut16 = MakeCutResult(4096);
    CommSizeInfo commSize16{4096, 1, 16}; // 达到档位阈值: 降档 4096
    AdjustCutResultForCCU(cut16, 40954, commSize16, "ut_r16");
    EXPECT_EQ(cut16.longTileLen, 4096U);
}

TEST(AllGatherHcclUtilsTest, CheckHCCLSizePrecheckUsesUncappedLimit)
{
    // 回归: 预检不得按候选档位(16384)截断, M 落在 (62x16384, 62xcap] 的合法输入须放行
    mc2tiling::TilingArgs args{};
    args.geAType = ge::DT_UINT16; // rowBytes = kValue * 2 = 512
    args.kValue = 256;
    args.mValue = 1048576;
    // cap = 256MB/512 = 524288, budgetRows = ceil(1048576/62) = 16913 <= cap -> 放行
    // (旧实现 Select(524288) = 16384, 16913 > 16384 误拒)
    EXPECT_EQ(CheckHCCLSize(args, "ccu", "ut"), ge::GRAPH_SUCCESS);

    // budgetRows = ceil(33000000/62) = 532259 > cap -> 拒绝
    args.mValue = 33000000;
    EXPECT_EQ(CheckHCCLSize(args, "ccu", "ut"), ge::GRAPH_FAILED);

    // 非 ccu 模式早退
    args.mValue = 1048576;
    EXPECT_EQ(CheckHCCLSize(args, "ai_cpu", "ut"), ge::GRAPH_SUCCESS);
}

TEST(AllGatherHcclUtilsTest, CheckHCCLSizeFp4RowBytesSameAsResplit)
{
    // HIF4 同源锚点: 目标版本 ge 枚举已注册 DT_HIFLOAT4=42, GetSizeByDataType 返回正常值;
    // 预检行宽与重切侧(k/2 x 1B)逐字一致, cap = 8192
    mc2tiling::TilingArgs argsHiF4{};
    argsHiF4.geAType = Ops::Transformer::DT_HIFLOAT4;
    argsHiF4.kValue = 65536;  // 行宽 = k/2 = 32768B, cap = 8192
    argsHiF4.mValue = 500000; // budgetRows = ceil(500000/62) = 8065 <= 8192 -> 放行
    EXPECT_EQ(CheckHCCLSize(argsHiF4, "ccu", "ut"), ge::GRAPH_SUCCESS);

    // E2M1 偶 k 放行锚点: 行宽 = k/2 = 2048B, cap = 131072, 预检/重切口径一致
    mc2tiling::TilingArgs argsE2m1{};
    argsE2m1.geAType = ge::DT_FLOAT4_E2M1;
    argsE2m1.kValue = 4096;
    argsE2m1.mValue = 40954; // budgetRows = 661 <= cap -> 放行
    EXPECT_EQ(CheckHCCLSize(argsE2m1, "ccu", "ut"), ge::GRAPH_SUCCESS);
}

TEST(AllGatherHcclUtilsTest, AdjustCutResultForCCUBf16R8K7168Golden)
{
    auto cut = MakeCutResult(4096);
    CommSizeInfo commSize{7168, 2, 8}; // bf16: 每行 14336B, cap 对齐 18688 -> 候选 16384
    AdjustCutResultForCCU(cut, 130000, commSize, "ut_bf16_r8");
    EXPECT_EQ(cut.longTileLen, 16384U);
    EXPECT_EQ(cut.numLongTile, 7U);
    EXPECT_EQ(cut.shortTileLen, 15312U);
    EXPECT_EQ(cut.numShortTile, 1U);
    EXPECT_EQ(cut.totalTileCnt, 8U);
}

TEST(AllGatherHcclUtilsTest, AdjustCutResultForCCURoundBudgetFallback)
{
    auto cut = MakeCutResult(4096);
    CommSizeInfo commSize{2048, 1, 8};
    // cap = CalcCcuMaxRoundRows(2048) = 131072 -> 候选 16384, 轮次 ceil(1100000/16384) = 68 > 62
    // -> 预算回退: ceil(1100000/62) = 17742, 256 对齐 17920 <= 131072 -> 62 轮合法切分
    AdjustCutResultForCCU(cut, 1100000, commSize, "ut");
    EXPECT_EQ(cut.longTileLen, 17920U);
    EXPECT_EQ(cut.numLongTile, 61U);
    EXPECT_EQ(cut.shortTileLen, 6880U);
    EXPECT_EQ(cut.numShortTile, 1U);
    EXPECT_EQ(cut.totalTileCnt, 62U);
}

TEST(AllGatherHcclUtilsTest, AdjustCutResultForCCURoundBudgetUnsupported)
{
    auto cut = MakeCutResult(40000);
    CommSizeInfo commSize{262144, 1, 8};
    // cap = 1024 -> 候选 1024, 轮次 ceil(200000/1024) = 196 > 62
    // -> 预算回退块 ceil(200000/62)=3226, 256 对齐 3328 > cap 1024: 无满足约束的切分, 失败标记
    AdjustCutResultForCCU(cut, 200000, commSize, "ut");
    EXPECT_EQ(cut.longTileLen, 40000U);
    EXPECT_EQ(cut.totalTileCnt, 0U);
}

TEST(AllGatherHcclUtilsTest, AdjustCutResultForCCUCapBelowAlignUnsupported)
{
    auto cut = MakeCutResult(40000);
    CommSizeInfo commSize{524416, 2, 8};
    // cap = 255 < 256: CalcCcuMaxRoundRows 返回 0(无有效块长) -> 失败标记
    AdjustCutResultForCCU(cut, 200000, commSize, "ut");
    EXPECT_EQ(cut.totalTileCnt, 0U);
}

// mxfp4 走 UINT8 通信（每字节 2 个 fp4），tiling 侧 GetTilingResult 对 FP4 调用
// AdjustCutResultForCCU(result, m, CommSizeInfo{kValue/2, 1}, opName)。本用例验证：
// 传 CommSizeInfo{K/2, 1} 与字节量等价的 CommSizeInfo{K/4, 2} 产生完全相同的切分结果。
// 两路径 per-pair 每行字节量均为 K/2，M=30000 超过候选块长 16384 触发实际重切。
TEST(AllGatherHcclUtilsTest, AdjustCutResultForCCUMxfp4Equivalence)
{
    const uint64_t mValue = 30000U;
    const uint64_t kValue = 32768U;

    // FP4 路径：每行字节量 = (K/2) * 1 = K/2
    auto cutFp4 = MakeCutResult(4096);
    CommSizeInfo commSizeFp4{kValue / 2, 1, 4};
    AdjustCutResultForCCU(cutFp4, mValue, commSizeFp4, "ut_fp4");

    // 等价对照路径：每行字节量 = (K/4) * 2 = K/2（与 FP4 路径相同）
    auto cutRef = MakeCutResult(4096);
    CommSizeInfo commSizeRef{kValue / 4, 2, 4};
    AdjustCutResultForCCU(cutRef, mValue, commSizeRef, "ut_ref");

    EXPECT_EQ(cutFp4.longTileLen, cutRef.longTileLen);
    EXPECT_EQ(cutFp4.numLongTile, cutRef.numLongTile);
    EXPECT_EQ(cutFp4.shortTileLen, cutRef.shortTileLen);
    EXPECT_EQ(cutFp4.numShortTile, cutRef.numShortTile);
    EXPECT_EQ(cutFp4.shortTileAtBack, cutRef.shortTileAtBack);
    EXPECT_NE(cutFp4.longTileLen, 4096U);
    EXPECT_GT(cutFp4.numLongTile, 0U);
}

TEST(AllGatherHcclUtilsTest, ApplyTileSplitMxfp4Equivalence)
{
    const uint64_t mValue = 1200U;
    const uint64_t kValue = 32768U;
    const uint64_t tileM = 256U;

    auto cutFp4 = MakeCutResult(4096);
    CommSizeInfo commSizeFp4{kValue / 2, 1, 4};
    ApplyTileSplit(cutFp4, mValue, tileM, commSizeFp4, "ut_fp4");

    auto cutRef = MakeCutResult(4096);
    CommSizeInfo commSizeRef{kValue / 4, 2, 4};
    ApplyTileSplit(cutRef, mValue, tileM, commSizeRef, "ut_ref");

    EXPECT_EQ(cutFp4.longTileLen, cutRef.longTileLen);
    EXPECT_EQ(cutFp4.numLongTile, cutRef.numLongTile);
    EXPECT_EQ(cutFp4.shortTileLen, cutRef.shortTileLen);
    EXPECT_EQ(cutFp4.numShortTile, cutRef.numShortTile);
}

TEST(AllGatherHcclUtilsTest, AdjustCutResultForAICPUReducesTileCount)
{
    CutResult cut{};
    cut.longTileLen = 2048;
    cut.numLongTile = 16;
    cut.shortTileLen = 0;
    cut.numShortTile = 0;
    cut.totalTileCnt = 16;
    cut.shortTileAtBack = true;

    AdjustCutResultForAICPU(cut, 32768, 256, "ut");

    EXPECT_EQ(cut.longTileLen, 8192U);
    EXPECT_EQ(cut.numLongTile, 4U);
    EXPECT_EQ(cut.shortTileLen, 0U);
    EXPECT_EQ(cut.numShortTile, 0U);
    EXPECT_EQ(cut.totalTileCnt, 4U);
}

TEST(AllGatherHcclUtilsTest, AdjustCutResultForAICPUNoOpWhenTileCountSmall)
{
    CutResult cut{};
    cut.longTileLen = 1024;
    cut.numLongTile = 4;
    cut.shortTileLen = 0;
    cut.numShortTile = 0;
    cut.totalTileCnt = 4;
    cut.shortTileAtBack = true;

    AdjustCutResultForAICPU(cut, 4096, 256, "ut");

    EXPECT_EQ(cut.longTileLen, 1024U);
    EXPECT_EQ(cut.numLongTile, 4U);
    EXPECT_EQ(cut.totalTileCnt, 4U);
}

TEST(AllGatherHcclUtilsTest, AdjustCutResultForAICPUSingleBlockWhenMSmall)
{
    CutResult cut{};
    cut.longTileLen = 256;
    cut.numLongTile = 7;
    cut.shortTileLen = 0;
    cut.numShortTile = 0;
    cut.totalTileCnt = 7;
    cut.shortTileAtBack = true;

    AdjustCutResultForAICPU(cut, 100, 256, "ut");

    EXPECT_EQ(cut.longTileLen, 100U);
    EXPECT_EQ(cut.numLongTile, 1U);
    EXPECT_EQ(cut.shortTileLen, 0U);
    EXPECT_EQ(cut.totalTileCnt, 1U);
}

// A6(ascend960dt/960pr)专属算法表 vs A5标定表: 覆盖 GetAllGatherCommAlgoTable(count, npuArch) 的
// 9201/9202 架构判定分支(960pr分支仅在9201不匹配时被求值)
TEST(AllGatherCommAlgoTableTest, A6ArchSelectsDedicatedAlgoTable)
{
    uint32_t count = 0;
    // 960pr(9202): 返回A6专属表(2项: CCU sole[mesh] + AICPU 默认算法)
    const auto* tableA6Pr = Mc2Tiling::GetAllGatherCommAlgoTable(count, static_cast<uint32_t>(Ops::Base::DAV_9202));
    EXPECT_NE(tableA6Pr, nullptr);
    EXPECT_EQ(count, 2U);
    EXPECT_EQ(std::string(tableA6Pr[0].algoName), std::string(Mc2Tiling::ALLGATHER_A6_CCU_ALGO_NAME));
    EXPECT_EQ(std::string(tableA6Pr[1].algoName), std::string(Mc2Tiling::ALLGATHER_DEFAULT_ALGO_NAME));

    // 960dt(9201): 同A6专属表(与960pr行为一致)
    const auto* tableA6Dt = Mc2Tiling::GetAllGatherCommAlgoTable(count, static_cast<uint32_t>(Ops::Base::DAV_9201));
    EXPECT_NE(tableA6Dt, nullptr);
    EXPECT_EQ(count, 2U);

    // A5(3510): 返回标定表(5条AICPU + 6条CCU标定 + 2条兜底 = 13项)
    const auto* tableA5 = Mc2Tiling::GetAllGatherCommAlgoTable(count, static_cast<uint32_t>(Ops::Base::DAV_3510));
    EXPECT_NE(tableA5, nullptr);
    EXPECT_EQ(count, 13U);
    EXPECT_EQ(std::string(tableA5[count - 1].algoName), std::string(Mc2Tiling::ALLGATHER_DEFAULT_ALGO_NAME));
}
