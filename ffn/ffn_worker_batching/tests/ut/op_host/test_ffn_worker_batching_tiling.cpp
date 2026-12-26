/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include <iostream>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "../../../op_host/ffn_worker_batching_tiling.h"
#include "../../../op_kernel/arch35/ffn_worker_batching_arch35_tiling_def.h"

using namespace ge;
using namespace optiling;

class FfnWorkerBatchingTilingTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "FfnWorkerBatchingTilingTest SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "FfnWorkerBatchingTilingTest TearDown" << std::endl;
    }
};

TEST_F(FfnWorkerBatchingTilingTest, ffn_worker_batching_tiling_test01)
{
    gert::StorageShape schedule_context_shape = {{1024}, {1024}};

    gert::StorageShape y_shape = {{1024, 4096}, {1024, 4096}};
    gert::StorageShape group_list_shape = {{8, 2}, {8, 2}};
    gert::StorageShape session_ids_shape = {{1024}, {1024}};
    gert::StorageShape micro_batch_ids_shape = {{1024}, {1024}};
    gert::StorageShape token_ids_shape = {{1024}, {1024}};
    gert::StorageShape expert_offsets_shape = {{1024}, {1024}};
    gert::StorageShape dynamic_scale_shape = {{1024}, {1024}};
    gert::StorageShape actual_token_num_shape = {{1}, {1}};

    FfnWorkerBatchingCompileInfo compileInfo = {};
    gert::TilingContextPara tilingContextPara(
        "FfnWorkerBatching",
        {// input
         {schedule_context_shape, ge::DT_INT8, ge::FORMAT_ND}},
        {
            // output
            {y_shape, ge::DT_INT8, ge::FORMAT_ND},                 // y
            {group_list_shape, ge::DT_INT64, ge::FORMAT_ND},       // group_list
            {session_ids_shape, ge::DT_INT32, ge::FORMAT_ND},      // session_ids
            {micro_batch_ids_shape, ge::DT_INT32, ge::FORMAT_ND},  // micro_batch_ids
            {token_ids_shape, ge::DT_INT32, ge::FORMAT_ND},        // token_ids
            {expert_offsets_shape, ge::DT_INT32, ge::FORMAT_ND},   // expert_offsets
            {dynamic_scale_shape, ge::DT_FLOAT, ge::FORMAT_ND},    // dynamic_scale
            {actual_token_num_shape, ge::DT_INT64, ge::FORMAT_ND}, // actual_token_num
        },
        {{"expert_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(8)},
         {"max_out_shape", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({16, 8, 9, 4096})},
         {"token_dtype", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"need_schedule", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
         {"layer_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)}},
        &compileInfo);
    int64_t expectTilingKey = 101;
    std::string expectTilingData = "1152 4096 0 8 32 261888 8160 1152 ";
    std::vector<size_t> expectWorkspaces = {16819232};

    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

// ---------------------------------------------------------------------------------------------------------------------
// 迭代一 A5(arch35/ascend950) 核心路径 UT
//
// 路由机制（本组用例的判定依据）：
//   socVersion="Ascend950" -> PlatformAscendC.GetCurNpuArch()==DAV_3510 -> IsRegbaseSocVersion()==true
//   -> Tiling4FfnWorkerBatching 走 TilingRegistry::DoTilingImpl -> 命中 1000 优先级模板
//      FfnWorkerBatchingRegbaseTiling(_tiling_arch35.cpp)。
//   socVersion="Ascend910B"/"Ascend910_93" -> DAV_2201 -> IsRegbaseSocVersion()==false
//   -> 走原 monolithic FfnWorkerBatchingTiling::RunFfnWorkerBatchingTiling（A2/A3，逐字不动）。
//
// arch35 TilingData 平铺 struct FfnWorkerBatchingArch35TilingData 与 A2 FfnWorkerBatchingTilingData 字段一一对应
// （8×int64：Y H tokenDtype expertNum coreNum ubSize sortLoopMaxElement sortNumWorkSpace），A5 功能对齐 A2，
// 故相同输入下 golden 值与 A2 一致 —— 本身即是「arch35 复算等价于 A2」的交叉校验。
// ---------------------------------------------------------------------------------------------------------------------

namespace {
// 构造 8 输出 desc：shape 与 max_out_shape/属性推导值一致（arch35 tiling 在第一段校验出参
// shape，声明偏小必须被拒绝而非写到缓冲外），dtype 按 def 顺序。
std::vector<gert::TilingContextPara::TensorDescription> MakeA5OutputDesc(int64_t a, int64_t bs, int64_t k, int64_t h,
                                                                         int64_t experts, int64_t dtype)
{
    const int64_t y = a * bs * k;
    gert::StorageShape y_shape = {{y, h}, {y, h}};
    gert::StorageShape group_list_shape = {{experts, 2}, {experts, 2}};
    gert::StorageShape idx_shape = {{y}, {y}};
    // token_dtype 3/4/5 的 dynamic_scale 为 (Y, ceil(H/32))，其余为 (Y)。
    const int64_t scaleCols = dtype >= 3 ? (h + 31) / 32 : 1;
    gert::StorageShape scale_shape =
        dtype >= 3 ? gert::StorageShape{{y, scaleCols}, {y, scaleCols}} : gert::StorageShape{{y}, {y}};
    gert::StorageShape actual_token_num_shape = {{1}, {1}};
    return {
        {y_shape, ge::DT_INT8, ge::FORMAT_ND},                 // y
        {group_list_shape, ge::DT_INT64, ge::FORMAT_ND},       // group_list
        {idx_shape, ge::DT_INT32, ge::FORMAT_ND},              // session_ids
        {idx_shape, ge::DT_INT32, ge::FORMAT_ND},              // micro_batch_ids
        {idx_shape, ge::DT_INT32, ge::FORMAT_ND},              // token_ids
        {idx_shape, ge::DT_INT32, ge::FORMAT_ND},              // expert_offsets
        {scale_shape, ge::DT_FLOAT, ge::FORMAT_ND},            // dynamic_scale
        {actual_token_num_shape, ge::DT_INT64, ge::FORMAT_ND}, // actual_token_num
    };
}
} // namespace

namespace {
void CheckArch35WithInput(gert::StorageShape scShape, int64_t dtype, int64_t mode, int64_t a, int64_t bs, int64_t k,
                          int64_t experts, int64_t ub, int64_t expectedCores, int64_t expectedSegments,
                          int64_t expectedPerSegment)
{
    FfnWorkerBatchingCompileInfo compileInfo = {};
    gert::TilingContextPara para(
        "FfnWorkerBatching", {{scShape, ge::DT_INT8, ge::FORMAT_ND}}, MakeA5OutputDesc(a, bs, k, 4096, experts, dtype),
        {{"expert_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(experts)},
         {"max_out_shape", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({a, bs, k, 4096})},
         {"token_dtype", Ops::Transformer::AnyValue::CreateFrom<int64_t>(dtype)},
         {"need_schedule", Ops::Transformer::AnyValue::CreateFrom<int64_t>(mode)},
         {"layer_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)}},
        &compileInfo, "Ascend950", 64, ub);
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    ASSERT_EQ(info.tilingDataSize, sizeof(FfnWorkerBatchingArch35TilingData));
    const auto& d = *reinterpret_cast<const FfnWorkerBatchingArch35TilingData*>(info.tilingData.get());
    EXPECT_EQ(info.tilingKey, 100 + mode);
    EXPECT_EQ(info.blockNum, expectedCores);
    EXPECT_EQ(d.Y, a * bs * k);
    EXPECT_EQ(d.H, 4096);
    EXPECT_EQ(d.tokenDtype, dtype);
    EXPECT_FALSE(d.syncFlag);
    EXPECT_EQ(d.expertNum, experts);
    EXPECT_EQ(d.ubSize, ub - 32768);
    EXPECT_EQ(d.sortSegNum, expectedSegments);
    EXPECT_EQ(d.sortPerSegElements, expectedPerSegment);
    EXPECT_EQ(d.expertStart, experts);
    // 各工作区不重叠且分配覆盖最后一个 gather 索引。
    EXPECT_LE(d.wsFlatIds + d.flatElements, d.wsPairA);
    EXPECT_LE(d.wsPairA + d.sortSegNum * d.sortLenPerSeg, d.wsPairB);
    EXPECT_LE(d.wsPairB + d.sortSegNum * d.sortLenPerSeg, d.wsSegCnt);
    EXPECT_LE(d.wsSegCnt + d.sortSegNum * 8, d.wsSortedIds);
    EXPECT_LE(d.wsSortedIds + d.Y, d.wsGatherIdx);
    ASSERT_EQ(info.workspaceSizes.size(), 1u);
    EXPECT_GE(info.workspaceSizes[0], (d.wsGatherIdx + d.Y) * sizeof(int32_t));
}

void CheckArch35(int64_t dtype, int64_t mode, int64_t a, int64_t bs, int64_t k, int64_t experts, int64_t ub,
                 int64_t expectedCores, int64_t expectedSegments, int64_t expectedPerSegment)
{
    CheckArch35WithInput({{1024}, {1024}}, dtype, mode, a, bs, k, experts, ub, expectedCores, expectedSegments,
                         expectedPerSegment);
}
} // namespace

// arch35 使用独立分段排序 ABI，核数随有效工作量变化。
TEST_F(FfnWorkerBatchingTilingTest, ffn_worker_batching_tiling_arch35_ascend950_norm_key100)
{
    CheckArch35(0, 0, 16, 8, 9, 8, 262144, 36, 36, 32);
}

// arch35 使用独立分段排序 ABI，核数随有效工作量变化。
TEST_F(FfnWorkerBatchingTilingTest, ffn_worker_batching_tiling_arch35_ascend950_recv_key101)
{
    CheckArch35(0, 1, 16, 8, 9, 8, 262144, 36, 36, 32);
}

// arch35 使用独立分段排序 ABI，核数随有效工作量变化。
TEST_F(FfnWorkerBatchingTilingTest, ffn_worker_batching_tiling_arch35_ascend950_bf16_norm)
{
    CheckArch35(1, 0, 16, 8, 9, 8, 262144, 36, 36, 32);
}

// arch35 使用独立分段排序 ABI，核数随有效工作量变化。
TEST_F(FfnWorkerBatchingTilingTest, ffn_worker_batching_tiling_arch35_ascend950_int8_recv)
{
    CheckArch35(2, 1, 16, 8, 9, 8, 262144, 36, 36, 32);
}

// 零回归①：Ascend910B(A2) + need_schedule=0(NORM) -> monolithic 路径 TilingKey=100，coreNum=64。
// 验证 IsRegbaseSocVersion 对 A2 返回 false（未误走 arch35），且 A2 NORM 分支输出正确。
TEST_F(FfnWorkerBatchingTilingTest, ffn_worker_batching_tiling_ascend910b_norm_no_regression)
{
    gert::StorageShape schedule_context_shape = {{1024}, {1024}};
    FfnWorkerBatchingCompileInfo compileInfo = {};
    gert::TilingContextPara tilingContextPara(
        "FfnWorkerBatching", {{schedule_context_shape, ge::DT_INT8, ge::FORMAT_ND}},
        MakeA5OutputDesc(16, 8, 9, 4096, 8, 0),
        {{"expert_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(8)},
         {"max_out_shape", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({16, 8, 9, 4096})},
         {"token_dtype", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"need_schedule", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"layer_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)}},
        &compileInfo,
        "Ascend910B"); // -> DAV_2201 -> monolithic A2 路径

    int64_t expectTilingKey = 100;
    std::string expectTilingData = "1152 4096 0 8 64 261888 8160 1152 ";
    std::vector<size_t> expectWorkspaces = {16819232};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

// 零回归②：Ascend910_93(A3) + need_schedule=1(RECV) -> monolithic 路径 TilingKey=101，coreNum=32。
// 与基线 test01（Ascend910B）语义一致，验证 A3 走原路径无回归。
TEST_F(FfnWorkerBatchingTilingTest, ffn_worker_batching_tiling_ascend910_93_recv_no_regression)
{
    gert::StorageShape schedule_context_shape = {{1024}, {1024}};
    FfnWorkerBatchingCompileInfo compileInfo = {};
    gert::TilingContextPara tilingContextPara(
        "FfnWorkerBatching", {{schedule_context_shape, ge::DT_INT8, ge::FORMAT_ND}},
        MakeA5OutputDesc(16, 8, 9, 4096, 8, 0),
        {{"expert_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(8)},
         {"max_out_shape", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({16, 8, 9, 4096})},
         {"token_dtype", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"need_schedule", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
         {"layer_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)}},
        &compileInfo,
        "Ascend910_93"); // -> DAV_2201 -> monolithic A3 路径

    int64_t expectTilingKey = 101;
    std::string expectTilingData = "1152 4096 0 8 32 261888 8160 1152 ";
    std::vector<size_t> expectWorkspaces = {16819232};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

// ---------------------------------------------------------------------------------------------------------------------
// BsK 尾块、非 BsK 多核与单核 workspace 白盒用例（A2/A3 monolithic 路径）。
// 覆盖 SetBatchingWorkspaceSize 的新分支：needSchedule=1、sortLoop>0、bsK 对齐后 > sortLoop。
// 每个用例独立核对 tilingData 与 workspaceSizes[0]，workspace 期望值由公式手算，不复用生产实现。
// ---------------------------------------------------------------------------------------------------------------------
namespace {
void CheckA2A3SortWorkspace(const char* socVersion, int64_t a, int64_t bs, int64_t k, int64_t expertNum, int64_t h,
                            int64_t needSchedule, uint64_t baseCoreNum, uint64_t expectedCoreNum,
                            size_t expectedWorkspace)
{
    gert::StorageShape scheduleContextShape = {{1024}, {1024}};
    FfnWorkerBatchingCompileInfo compileInfo = {};
    gert::TilingContextPara tilingContextPara(
        "FfnWorkerBatching", {{scheduleContextShape, ge::DT_INT8, ge::FORMAT_ND}},
        MakeA5OutputDesc(a, bs, k, h, expertNum, 0),
        {{"expert_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(expertNum)},
         {"max_out_shape", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({a, bs, k, h})},
         {"token_dtype", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"need_schedule", Ops::Transformer::AnyValue::CreateFrom<int64_t>(needSchedule)},
         {"layer_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)}},
        &compileInfo, socVersion, baseCoreNum, 262144);

    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, info));
    // A2/A3 TilingData 仅落盘 8 个 int64 字段，sizeof(TilingDataDef) 还含注册元数据，不能直接比较。
    ASSERT_EQ(info.tilingDataSize, 8U * sizeof(int64_t));
    // 落盘缓冲是扁平 8×int64 字段，不能用含注册元数据的 TilingDataDef 类直接强转。
    const int64_t* d = reinterpret_cast<const int64_t*>(info.tilingData.get());
    enum TilingField : size_t {
        kY = 0,
        kH,
        kTokenDtype,
        kExpertNum,
        kCoreNum,
        kUbSize,
        kSortLoop,
        kSortNumWorkSpace
    };
    EXPECT_EQ(info.tilingKey, needSchedule == 1 ? 101 : 100);
    EXPECT_EQ(info.blockNum, expectedCoreNum);
    EXPECT_EQ(d[kY], a * bs * k);
    EXPECT_EQ(d[kH], h);
    EXPECT_EQ(d[kTokenDtype], 0);
    EXPECT_EQ(d[kExpertNum], expertNum);
    EXPECT_EQ(d[kCoreNum], static_cast<int64_t>(expectedCoreNum));
    EXPECT_EQ(d[kUbSize], 261888);
    EXPECT_EQ(d[kSortLoop], 8160);
    EXPECT_EQ(d[kSortNumWorkSpace], a * bs * k);
    ASSERT_EQ(info.workspaceSizes.size(), 1U);
    EXPECT_EQ(info.workspaceSizes[0], expectedWorkspace);
}
} // namespace

// A3 / A=3 / bsK=8161：尾块只有 1 个有效元素，per-core 布局（2*8160）大于 totalLength，触发扩容。
TEST_F(FfnWorkerBatchingTilingTest, ffn_wb_tiling_a3_bsk_tail_expand)
{
    CheckA2A3SortWorkspace("Ascend910_93", 3, 8161, 1, 7, 128, 1, 32, 32, 17855080);
}

// A3 / A=3 / bsK=8160：对齐后等于 sortLoop，不进入 BsK 分支，workspace 保持原值。
TEST_F(FfnWorkerBatchingTilingTest, ffn_wb_tiling_a3_bsk_exact_sortloop_no_expand)
{
    CheckA2A3SortWorkspace("Ascend910_93", 3, 8160, 1, 7, 128, 1, 32, 32, 17659036);
}

// A3 / A=3 / bsK=8163：对齐到 8168，验证非 8 对齐尾数会进入 BsK 分支。
TEST_F(FfnWorkerBatchingTilingTest, ffn_wb_tiling_a3_bsk_unaligned_tail)
{
    CheckA2A3SortWorkspace("Ascend910_93", 3, 8163, 1, 7, 1, 1, 32, 32, 17855104);
}

// A3 / A=1：needCoreNum=1，单核也走 per-core 布局预留。
TEST_F(FfnWorkerBatchingTilingTest, ffn_wb_tiling_a3_bsk_single_session)
{
    CheckA2A3SortWorkspace("Ascend910_93", 1, 8161, 1, 1, 1, 1, 32, 32, 17136840);
}

// A3 / A=33：needCoreNum=17、lastCoreSessionNum=1，覆盖尾核 session 数小于主核的分支。
TEST_F(FfnWorkerBatchingTilingTest, ffn_wb_tiling_a3_bsk_last_core_partial)
{
    CheckA2A3SortWorkspace("Ascend910_93", 33, 8161, 1, 8, 1, 1, 32, 32, 28889444);
}

// A3 / bsK=16319：splitNum=2 且尾块接近满块，新公式小于基线，验证 max 取基线。
TEST_F(FfnWorkerBatchingTilingTest, ffn_wb_tiling_a3_bsk_baseline_wins)
{
    CheckA2A3SortWorkspace("Ascend910_93", 3, 16319, 1, 7, 1, 1, 32, 32, 18540208);
}

// A2 / A=65：Y 超过 200000，保持 64 核；needCoreNum=33、lastCoreSessionNum=1。
TEST_F(FfnWorkerBatchingTilingTest, ffn_wb_tiling_a2_bsk_64core)
{
    CheckA2A3SortWorkspace("Ascend910B", 65, 8161, 1, 8, 1, 1, 64, 64, 40380900);
}

// A2 / A=17：Y 未超过 200000，coreNum 被限制到 32，验证扩容公式使用限制后的核数。
TEST_F(FfnWorkerBatchingTilingTest, ffn_wb_tiling_a2_bsk_small_y_corelimit)
{
    CheckA2A3SortWorkspace("Ascend910B", 17, 8161, 1, 8, 1, 1, 64, 32, 22882596);
}

// A2 / needSchedule=0：NORM 不进入 BsK 扩容分支，大 bsK 也保持原 workspace。
TEST_F(FfnWorkerBatchingTilingTest, ffn_wb_tiling_a2_norm_bsk_no_expand)
{
    CheckA2A3SortWorkspace("Ascend910B", 3, 8161, 1, 7, 128, 0, 64, 64, 17659144);
}

// A3 / 极小 BS*K、大 A：非 BsK 多核排序区应按 sorted_ids + row_ids + ws0 + ws1 = 6T 预留。
TEST_F(FfnWorkerBatchingTilingTest, ffn_wb_tiling_a3_non_bsk_multicore_6t)
{
    CheckA2A3SortWorkspace("Ascend910_93", 1024, 1, 2, 64, 1, 1, 32, 32, 16982784);
}

// A3 / 极小 BS*K、小 A：单核排序区应按 sorted_ids + row_ids = 2T 预留。
TEST_F(FfnWorkerBatchingTilingTest, ffn_wb_tiling_a3_onecore_2t)
{
    CheckA2A3SortWorkspace("Ascend910_93", 2, 1, 1, 1, 50003, 1, 32, 32, 16777868);
}

// ---------------------------------------------------------------------------------------------------------------------
// 动态 shape 场景（skill rt2.0 加固：-1 未知维 / -2 未知秩，gert 编码为 1-D {-1}/{-2}），仅 arch35。
// tiling 对 schedule_context 仅做"dim[0] >= 1024"下界校验：arch35 侧未知维/未知秩视为通配不误拦
// （def 仅在 arch35 regbaseCfg 声明 dynamicRank/dynamicShape 支持；A2/A3 无此声明，GE 层即拦，
//  monolithic 路径保持逐字不动，不构造 A2/A3 动态用例）。
// ---------------------------------------------------------------------------------------------------------------------

// arch35（Ascend950 + NORM）：-1 未知维输入，tiling 结果与 norm_key100 静态基线一致。
TEST_F(FfnWorkerBatchingTilingTest, ffn_wb_tiling_arch35_dyn_dim_unknown_input)
{
    CheckArch35WithInput({{-1}, {-1}}, 0, 0, 16, 8, 9, 8, 262144, 36, 36, 32);
}

// arch35（Ascend950 + NORM）：-2 未知秩输入，tiling 结果与 norm_key100 静态基线一致。
TEST_F(FfnWorkerBatchingTilingTest, ffn_wb_tiling_arch35_dyn_rank_unknown_input)
{
    CheckArch35WithInput({{-2}, {-2}}, 0, 0, 16, 8, 9, 8, 262144, 36, 36, 32);
}

// arch35 平台参数注入和参数构造。
namespace {
constexpr uint64_t kArch35Ub248K = 253952; // GetCoreMemSize(UB) 真实 Ascend950 返回值（issue_20260708 收敛口径）
constexpr uint64_t kAivNum64 = 64;

// 按 (tokenDtype, needSchedule, A, BS, K, H) 构造 attrs；Y=A*BS*K，max_out_shape={A,BS,K,H}。
std::vector<gert::TilingContextPara::OpAttr> MakeArch35Attrs(int64_t tokenDtype, int64_t needSchedule, int64_t A,
                                                             int64_t BS, int64_t K, int64_t H, int64_t expertNum = 8)
{
    return {{"expert_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(expertNum)},
            {"max_out_shape", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({A, BS, K, H})},
            {"token_dtype", Ops::Transformer::AnyValue::CreateFrom<int64_t>(tokenDtype)},
            {"need_schedule", Ops::Transformer::AnyValue::CreateFrom<int64_t>(needSchedule)},
            {"layer_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)}};
}
} // namespace

// arch35 使用独立分段排序 ABI，核数随有效工作量变化。
TEST_F(FfnWorkerBatchingTilingTest, ffn_wb_tiling_arch35_norm_key100_ub248k_segments)
{
    CheckArch35(0, 0, 16, 8, 9, 8, 253952, 36, 36, 32);
}

// arch35 使用独立分段排序 ABI，核数随有效工作量变化。
TEST_F(FfnWorkerBatchingTilingTest, ffn_wb_tiling_arch35_recv_key101_ub248k_corelimit)
{
    CheckArch35(0, 1, 16, 8, 9, 8, 253952, 36, 36, 32);
}

// arch35 使用独立分段排序 ABI，核数随有效工作量变化。
TEST_F(FfnWorkerBatchingTilingTest, ffn_wb_tiling_arch35_segment_capacity_runtime_derived)
{
    CheckArch35(0, 0, 1024, 8, 64, 8, 253952, 64, 87, 6080);
    CheckArch35(0, 0, 1024, 8, 64, 8, 262144, 64, 83, 6336);
}

// arch35 使用独立分段排序 ABI，核数随有效工作量变化。
TEST_F(FfnWorkerBatchingTilingTest, ffn_wb_tiling_arch35_norm_multicore_largeshape)
{
    CheckArch35(0, 0, 1024, 1, 64, 8, 253952, 64, 64, 1024);
}

// arch35 使用独立分段排序 ABI，核数随有效工作量变化。
TEST_F(FfnWorkerBatchingTilingTest, ffn_wb_tiling_arch35_recv_corelimit_below_full_core_threshold)
{
    CheckArch35(0, 1, 31, 1, 64, 8, 253952, 62, 62, 32);
}

// arch35 使用独立分段排序 ABI，核数随有效工作量变化。
TEST_F(FfnWorkerBatchingTilingTest, ffn_wb_tiling_arch35_recv_corelimit_large_y_64)
{
    CheckArch35(0, 1, 32, 1, 64, 8, 253952, 64, 64, 32);
}

// arch35 使用独立分段排序 ABI，核数随有效工作量变化。
TEST_F(FfnWorkerBatchingTilingTest, ffn_wb_tiling_arch35_recv_large_expert_num_5120)
{
    CheckArch35(0, 1, 16, 8, 9, 5120, 253952, 36, 36, 32);
}

// D1｜A3 零回归（NORM）：Ascend910_93 + need_schedule=0 -> monolithic 路径 TilingKey=100，coreNum=64。
//     补齐现有 A3 RECV 无回归用例缺失的 A3 NORM 分支；DAV_2201 预留 256B -> ubSize=261888、sortLoopMaxElement=8160
//     （与 arch35 221184/6912 不同，证明 A3 未误走 arch35 1000 档）。
TEST_F(FfnWorkerBatchingTilingTest, ffn_wb_tiling_ascend910_93_norm_no_regression)
{
    gert::StorageShape scShape = {{1024}, {1024}};
    FfnWorkerBatchingCompileInfo compileInfo = {};
    gert::TilingContextPara para(
        "FfnWorkerBatching", {{scShape, ge::DT_INT8, ge::FORMAT_ND}}, MakeA5OutputDesc(16, 8, 9, 4096, 8, 0),
        MakeArch35Attrs(/*tokenDtype*/ 0, /*needSchedule*/ 0, /*A*/ 16, /*BS*/ 8, /*K*/ 9, /*H*/ 4096), &compileInfo,
        "Ascend910_93"); // 默认 coreNum=64/ubSize=262144 -> DAV_2201 monolithic

    std::string expectTilingData = "1152 4096 0 8 64 261888 8160 1152 ";
    std::vector<size_t> expectWorkspaces = {16819232};
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, 100, expectTilingData, expectWorkspaces);
}

// D2｜A2 零回归（大 shape 多核 + RECV 不限核边界）：Ascend910B + RECV + Y=204800(>200000) -> monolithic 路径
//     TilingKey=101、coreNum=64（不限核）。验证 A2 monolithic 与 arch35 共享同一 RECV 限核 <= 边界语义、
//     且大 shape 下仍走 DAV_2201 路径（ubSize=261888、sortLoopMaxElement=8160），零回归。
TEST_F(FfnWorkerBatchingTilingTest, ffn_wb_tiling_ascend910b_recv_largeshape_no_regression)
{
    gert::StorageShape scShape = {{1024}, {1024}};
    FfnWorkerBatchingCompileInfo compileInfo = {};
    gert::TilingContextPara para(
        "FfnWorkerBatching", {{scShape, ge::DT_INT8, ge::FORMAT_ND}}, MakeA5OutputDesc(800, 4, 64, 4096, 8, 0),
        MakeArch35Attrs(/*tokenDtype*/ 0, /*needSchedule*/ 1, /*A*/ 800, /*BS*/ 4, /*K*/ 64, /*H*/ 4096), // Y=204800
        &compileInfo, "Ascend910B");

    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    const int64_t* d = reinterpret_cast<const int64_t*>(info.tilingData.get());
    std::cout << "[D2][A2][RECV largeshape] coreNum=" << d[4] << " ubSize=" << d[5] << " sortLoopMaxElement=" << d[6]
              << std::endl;
    EXPECT_EQ(info.tilingKey, 101);
    EXPECT_EQ(d[4], 64);     // Y>200000 不限核（A2 monolithic 同语义）
    EXPECT_EQ(d[5], 261888); // DAV_2201 预留 256B -> 未走 arch35（arch35 扣 32KB 会是 221184）

    // Y=204800: workspace = 16777760 + 36*204800 = 24150560
    std::string expectTilingData = "204800 4096 0 8 64 261888 8160 204800 ";
    std::vector<size_t> expectWorkspaces = {24150560};
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, 101, expectTilingData, expectWorkspaces);
}

// =====================================================================================================================
// arch35 硬校验错误路径 UT（对齐 spec.yaml boundary_conditions 的 raises_error 契约）
//
// 覆盖 arch35 FfnWorkerBatchingRegbaseTiling::CheckInputParam / GetAttrsInfo 的硬校验分支——这是与 A2 monolithic
// 校验相互独立的全新代码路径。全部经 socVersion="Ascend950" 路由到 1000 档 arch35 tiling，期望返回 ge::GRAPH_FAILED。
// 逐条对应 spec.yaml boundary_conditions：expert_num>8192 / topK+1>64 / A>1024 / max_out_shape 长度≠4 /
// token_dtype∉[0,5] / need_schedule∉[0,1]。校验阈值(EXPERT_IDX_MAX/MAX_SESSION_NUM/MAX_K_NUM)为对外规格，与代次无关。
// =====================================================================================================================

// E1｜expert_num 越界(>8192) -> arch35 GetAttrsInfo 报错（spec: index_out_of_bounds / attribute_value_out_of_range）。
TEST_F(FfnWorkerBatchingTilingTest, ffn_wb_tiling_arch35_expert_num_out_of_range_fail)
{
    gert::StorageShape scShape = {{1024}, {1024}};
    FfnWorkerBatchingCompileInfo compileInfo = {};
    gert::TilingContextPara para("FfnWorkerBatching", {{scShape, ge::DT_INT8, ge::FORMAT_ND}},
                                 MakeA5OutputDesc(16, 8, 9, 4096, 8193, 0),
                                 MakeArch35Attrs(/*tokenDtype*/ 0, /*needSchedule*/ 0, /*A*/ 16, /*BS*/ 8, /*K*/ 9,
                                                 /*H*/ 4096, /*expertNum*/ 8193),
                                 &compileInfo, "Ascend950", kAivNum64, kArch35Ub248K);
    ExecuteTestCase(para, ge::GRAPH_FAILED);
}

// E2｜topK+1 = max_out_shape[2] 越界(>64) -> arch35 报错（spec MAX_K_NUM=64）。
TEST_F(FfnWorkerBatchingTilingTest, ffn_wb_tiling_arch35_topk_out_of_range_fail)
{
    gert::StorageShape scShape = {{1024}, {1024}};
    FfnWorkerBatchingCompileInfo compileInfo = {};
    gert::TilingContextPara para(
        "FfnWorkerBatching", {{scShape, ge::DT_INT8, ge::FORMAT_ND}}, MakeA5OutputDesc(16, 8, 65, 4096, 8, 0),
        MakeArch35Attrs(/*tokenDtype*/ 0, /*needSchedule*/ 0, /*A*/ 16, /*BS*/ 8, /*K*/ 65, /*H*/ 4096), &compileInfo,
        "Ascend950", kAivNum64, kArch35Ub248K);
    ExecuteTestCase(para, ge::GRAPH_FAILED);
}

// E3｜A = max_out_shape[0] 越界(>1024) -> arch35 报错（spec MAX_SESSION_NUM=1024）。
TEST_F(FfnWorkerBatchingTilingTest, ffn_wb_tiling_arch35_session_out_of_range_fail)
{
    gert::StorageShape scShape = {{1024}, {1024}};
    FfnWorkerBatchingCompileInfo compileInfo = {};
    gert::TilingContextPara para(
        "FfnWorkerBatching", {{scShape, ge::DT_INT8, ge::FORMAT_ND}}, MakeA5OutputDesc(1025, 1, 9, 4096, 8, 0),
        MakeArch35Attrs(/*tokenDtype*/ 0, /*needSchedule*/ 0, /*A*/ 1025, /*BS*/ 1, /*K*/ 9, /*H*/ 4096), &compileInfo,
        "Ascend950", kAivNum64, kArch35Ub248K);
    ExecuteTestCase(para, ge::GRAPH_FAILED);
}

// E4｜max_out_shape 长度 != 4 -> arch35 报错（spec: 长度必须为 4）。
TEST_F(FfnWorkerBatchingTilingTest, ffn_wb_tiling_arch35_max_out_shape_len_fail)
{
    gert::StorageShape scShape = {{1024}, {1024}};
    FfnWorkerBatchingCompileInfo compileInfo = {};
    gert::TilingContextPara para(
        "FfnWorkerBatching", {{scShape, ge::DT_INT8, ge::FORMAT_ND}}, MakeA5OutputDesc(16, 8, 9, 4096, 8, 0),
        {{"expert_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(8)},
         {"max_out_shape", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({16, 8, 9})}, // len=3
         {"token_dtype", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"need_schedule", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"layer_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)}},
        &compileInfo, "Ascend950", kAivNum64, kArch35Ub248K);
    ExecuteTestCase(para, ge::GRAPH_FAILED);
}

// E5｜token_dtype 越界(>5) -> arch35 报错（取值范围 [0,5]）。
TEST_F(FfnWorkerBatchingTilingTest, ffn_wb_tiling_arch35_token_dtype_out_of_range_fail)
{
    gert::StorageShape scShape = {{1024}, {1024}};
    FfnWorkerBatchingCompileInfo compileInfo = {};
    gert::TilingContextPara para(
        "FfnWorkerBatching", {{scShape, ge::DT_INT8, ge::FORMAT_ND}}, MakeA5OutputDesc(16, 8, 9, 4096, 8, 6),
        MakeArch35Attrs(/*tokenDtype*/ 6, /*needSchedule*/ 0, /*A*/ 16, /*BS*/ 8, /*K*/ 9, /*H*/ 4096), &compileInfo,
        "Ascend950", kAivNum64, kArch35Ub248K);
    ExecuteTestCase(para, ge::GRAPH_FAILED);
}

// E6｜need_schedule 越界(>1) -> arch35 报错（spec 取值范围 [0,1]）。
TEST_F(FfnWorkerBatchingTilingTest, ffn_wb_tiling_arch35_need_schedule_out_of_range_fail)
{
    gert::StorageShape scShape = {{1024}, {1024}};
    FfnWorkerBatchingCompileInfo compileInfo = {};
    gert::TilingContextPara para(
        "FfnWorkerBatching", {{scShape, ge::DT_INT8, ge::FORMAT_ND}}, MakeA5OutputDesc(16, 8, 9, 4096, 8, 0),
        MakeArch35Attrs(/*tokenDtype*/ 0, /*needSchedule*/ 2, /*A*/ 16, /*BS*/ 8, /*K*/ 9, /*H*/ 4096), &compileInfo,
        "Ascend950", kAivNum64, kArch35Ub248K);
    ExecuteTestCase(para, ge::GRAPH_FAILED);
}

TEST_F(FfnWorkerBatchingTilingTest, ffn_wb_tiling_arch35_mx_types)
{
    gert::StorageShape scShape = {{1024}, {1024}};
    FfnWorkerBatchingCompileInfo compileInfo = {};
    for (int64_t dtype = 3; dtype <= 5; ++dtype) {
        for (int64_t mode = 0; mode <= 1; ++mode) {
            gert::TilingContextPara para(
                "FfnWorkerBatching", {{scShape, ge::DT_INT8, ge::FORMAT_ND}}, MakeA5OutputDesc(3, 7, 9, 66, 8, dtype),
                MakeArch35Attrs(dtype, mode, 3, 7, 9, 66), &compileInfo, "Ascend950", kAivNum64, kArch35Ub248K);
            TilingInfo info;
            ASSERT_TRUE(ExecuteTiling(para, info));
            EXPECT_EQ(info.tilingKey, 100 + mode);
            const int64_t* data = reinterpret_cast<const int64_t*>(info.tilingData.get());
            EXPECT_EQ(data[0], 189);
            EXPECT_EQ(data[1], 66);
            EXPECT_EQ(data[2], dtype);
        }
    }
}

TEST_F(FfnWorkerBatchingTilingTest, ffn_wb_tiling_arch35_fp4_odd_h_fail)
{
    gert::StorageShape scShape = {{1024}, {1024}};
    FfnWorkerBatchingCompileInfo compileInfo = {};
    gert::TilingContextPara para("FfnWorkerBatching", {{scShape, ge::DT_INT8, ge::FORMAT_ND}},
                                 MakeA5OutputDesc(1, 1, 1, 33, 8, 5), MakeArch35Attrs(5, 0, 1, 1, 1, 33), &compileInfo,
                                 "Ascend950", kAivNum64, kArch35Ub248K);
    ExecuteTestCase(para, ge::GRAPH_FAILED);
}

TEST_F(FfnWorkerBatchingTilingTest, ffn_wb_tiling_mx_rejected_on_legacy_soc)
{
    gert::StorageShape scShape = {{1024}, {1024}};
    FfnWorkerBatchingCompileInfo compileInfo = {};
    for (const auto* soc : {"Ascend910B", "Ascend910_93"}) {
        for (int64_t dtype = 3; dtype <= 5; ++dtype) {
            gert::TilingContextPara para("FfnWorkerBatching", {{scShape, ge::DT_INT8, ge::FORMAT_ND}},
                                         MakeA5OutputDesc(1, 1, 1, 64, 8, dtype),
                                         MakeArch35Attrs(dtype, 0, 1, 1, 1, 64), &compileInfo, soc);
            ExecuteTestCase(para, ge::GRAPH_FAILED);
        }
    }
}

// 两种调度路径都覆盖布尔属性；保持 key=100/101，不把 syncFlag 编入 key。
// 对异步 RECV 再验证快照与 gather workspace 不重叠、按块对齐且总空间覆盖 A+1 个块。
TEST_F(FfnWorkerBatchingTilingTest, ffn_wb_tiling_arch35_sync_flag)
{
    gert::StorageShape scShape = {{1024}, {1024}};
    FfnWorkerBatchingCompileInfo compileInfo = {};
    for (int64_t mode : {0, 1}) {
        for (bool syncFlag : {false, true}) {
            auto attrs = MakeArch35Attrs(0, mode, 4, 3, 3, 66);
            attrs.push_back({"sync_flag", Ops::Transformer::AnyValue::CreateFrom<bool>(syncFlag)});
            gert::TilingContextPara para("FfnWorkerBatching", {{scShape, ge::DT_INT8, ge::FORMAT_ND}},
                                         MakeA5OutputDesc(4, 3, 3, 66, 8, 0), attrs, &compileInfo, "Ascend950",
                                         kAivNum64, kArch35Ub248K);
            TilingInfo info;
            ASSERT_TRUE(ExecuteTiling(para, info));
            const auto& d = *reinterpret_cast<const FfnWorkerBatchingArch35TilingData*>(info.tilingData.get());
            EXPECT_EQ(d.syncFlag, syncFlag);
            EXPECT_EQ(info.tilingKey, 100 + mode);
            EXPECT_GE(d.wsReady, d.wsGatherIdx + d.Y);
            EXPECT_EQ(d.wsReady % 8, 0);
            if (mode == 1 && syncFlag) {
                EXPECT_GE(info.workspaceSizes[0], (d.wsReady + 5 * 8) * sizeof(int32_t));
            }
        }
    }
}

// 根据 kernel 实际同时存活的缓冲验证预算，而不是仅核对某个 tiling 常量。
// 新字段为零时按旧实现的分配公式核算，可在修复前运行同一组测试记录失败。
TEST_F(FfnWorkerBatchingTilingTest, arch35_review_ub_capacity_contract)
{
    for (const auto& shape :
         std::vector<std::vector<int64_t>>{{1, 1024, 64, 2}, {1024, 648, 64, 2}, {1024, 257, 64, 2}, {16, 128, 4, 2}}) {
        for (int64_t mode : {0, 1}) {
            SCOPED_TRACE(::testing::Message() << "A=" << shape[0] << " BS=" << shape[1] << " mode=" << mode);
            gert::StorageShape scShape = {{1024}, {1024}};
            FfnWorkerBatchingCompileInfo compileInfo = {};
            gert::TilingContextPara para("FfnWorkerBatching", {{scShape, ge::DT_INT8, ge::FORMAT_ND}},
                                         MakeA5OutputDesc(shape[0], shape[1], shape[2], shape[3], 8, 0),
                                         MakeArch35Attrs(0, mode, shape[0], shape[1], shape[2], shape[3]), &compileInfo,
                                         "Ascend950", kAivNum64, kArch35Ub248K);
            TilingInfo info;
            ASSERT_TRUE(ExecuteTiling(para, info));
            const auto& d = *reinterpret_cast<const FfnWorkerBatchingArch35TilingData*>(info.tilingData.get());
            auto align = [](int64_t n, int64_t unit) { return (n + unit - 1) / unit * unit; };
            const int64_t row = align(shape[1] * shape[2], 8);
            const int64_t prepareElements =
                d.preparePerLoopElements > 0 ? d.preparePerLoopElements : d.preparePerLoopRows * row;
            EXPECT_LE(prepareElements * 4 + d.preparePerLoopRows * 32, d.ubSize) << "prepare";
            const int64_t seg = d.sortPerSegElements;
            EXPECT_LE(12 * align(seg, 64) + 24 * align(seg, 32) + 160, d.ubSize) << "sort";
            const int64_t cache = d.mergeCountCacheSegments > 0 ? d.mergeCountCacheSegments : d.sortSegNum;
            EXPECT_LE(64 * d.mergeOneLoopElements + 32 * cache + 96, d.ubSize) << "merge";
            EXPECT_LE(16 * align(d.extractPerLoopElements, 32) + 96, d.ubSize) << "extract";
            EXPECT_LE(align(d.extractPerLoopElements, 32) / 32, 255) << "Extract API repeatTime";
        }
    }
}

TEST_F(FfnWorkerBatchingTilingTest, arch35_review_context_length_contract)
{
    for (int64_t bytes : {0, 1, 1023, 1024, 1056}) {
        SCOPED_TRACE(bytes);
        gert::StorageShape scShape = {{bytes}, {bytes}};
        FfnWorkerBatchingCompileInfo compileInfo = {};
        gert::TilingContextPara para("FfnWorkerBatching", {{scShape, ge::DT_INT8, ge::FORMAT_ND}},
                                     MakeA5OutputDesc(1, 1, 1, 2, 8, 0), MakeArch35Attrs(0, 0, 1, 1, 1, 2),
                                     &compileInfo, "Ascend950", kAivNum64, kArch35Ub248K);
        TilingInfo info;
        EXPECT_EQ(ExecuteTiling(para, info), bytes >= 1024);
    }
}

// monolithic（A2/A3）同步 arch35 的 1024B context 下界校验：dim[0] < 1024（含空张量）
// 必须在下发 kernel 前拒绝，避免 kernel 无条件读 1024B 造成 GM 越界读（issue #5778）。
TEST_F(FfnWorkerBatchingTilingTest, monolithic_review_context_length_contract)
{
    for (const auto* soc : {"Ascend910B", "Ascend910_93"}) {
        for (int64_t bytes : {0, 1, 1023, 1024, 1056}) {
            SCOPED_TRACE(::testing::Message() << soc << " bytes=" << bytes);
            gert::StorageShape scShape = {{bytes}, {bytes}};
            FfnWorkerBatchingCompileInfo compileInfo = {};
            gert::TilingContextPara para("FfnWorkerBatching", {{scShape, ge::DT_INT8, ge::FORMAT_ND}},
                                         MakeA5OutputDesc(1, 1, 1, 2, 8, 0), MakeArch35Attrs(0, 0, 1, 1, 1, 2),
                                         &compileInfo, soc);
            TilingInfo info;
            EXPECT_EQ(ExecuteTiling(para, info), bytes >= 1024);
        }
    }
}

// Attribute arithmetic must fail before allocating outputs/workspace. Keep
// representable large indices legal: there is no artificial 2^22 limit.
TEST_F(FfnWorkerBatchingTilingTest, arch35_adopt_attribute_boundaries)
{
    struct Case {
        int64_t a, bs, k, h, dtype;
        bool pass;
    };
    const std::vector<Case> cases = {{1024, INT64_MAX, 1, 2, 0, false},
                                     {1, INT64_MAX, 64, 2, 0, false},
                                     {1, 2147483648LL, 1, 2, 0, false},
                                     {1024, 257, 64, 2, 0, true},
                                     {1, 1, 1, 2147483392LL, 0, true},
                                     {1, 1, 1, 2147483393LL, 1, false},
                                     {1, 1, 1, 4294966780LL, 2, true},
                                     {1, 1, 1, 4294966781LL, 2, false},
                                     {1, 1, 1, 4294967296LL, 5, false},
                                     // FP8 token + ceil(H/32) scale bytes exceed uint32 HS at large H.
                                     {1, 1, 1, 4294966780LL, 3, false},
                                     {1, 1, 1, 4294966780LL, 4, false},
                                     // FP4 packs H/2 bytes, so this H is representable for FP4.
                                     {1, 1, 1, 4294966780LL, 5, true}};
    for (const auto& c : cases) {
        SCOPED_TRACE(::testing::Message() << c.a << "," << c.bs << "," << c.k << "," << c.h << "," << c.dtype);
        gert::StorageShape sc = {{1024}, {1024}};
        FfnWorkerBatchingCompileInfo ci = {};
        gert::TilingContextPara para(
            "FfnWorkerBatching", {{sc, ge::DT_INT8, ge::FORMAT_ND}}, MakeA5OutputDesc(c.a, c.bs, c.k, c.h, 8, c.dtype),
            MakeArch35Attrs(c.dtype, 0, c.a, c.bs, c.k, c.h), &ci, "Ascend950", kAivNum64, kArch35Ub248K);
        TilingInfo info;
        EXPECT_EQ(ExecuteTiling(para, info), c.pass);
    }
}

TEST_F(FfnWorkerBatchingTilingTest, arch35_adopt_minimum_ub)
{
    for (uint64_t rawUb : {uint64_t(32768 + 1024), uint64_t(32768 + 19583)}) {
        gert::StorageShape sc = {{1024}, {1024}};
        FfnWorkerBatchingCompileInfo ci = {};
        gert::TilingContextPara para("FfnWorkerBatching", {{sc, ge::DT_INT8, ge::FORMAT_ND}},
                                     MakeA5OutputDesc(1, 1, 1, 2, 8, 0), MakeArch35Attrs(0, 0, 1, 1, 1, 2), &ci,
                                     "Ascend950", kAivNum64, rawUb);
        TilingInfo info;
        EXPECT_FALSE(ExecuteTiling(para, info));
    }
}

// Layer-derived expert IDs are exclusively an asynchronous RECV contract.
TEST_F(FfnWorkerBatchingTilingTest, ffn_wb_tiling_arch35_async_layer_contract)
{
    gert::StorageShape shape = {{1024}, {1024}};
    FfnWorkerBatchingCompileInfo compileInfo = {};
    for (int64_t mode : {0, 1}) {
        for (bool sync : {false, true}) {
            for (int64_t layers : {0, 1, 2, 3, 8}) {
                auto attrs = MakeArch35Attrs(0, mode, 3, 7, 1, 32);
                attrs.back() = {"layer_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(layers)};
                attrs.push_back({"sync_flag", Ops::Transformer::AnyValue::CreateFrom<bool>(sync)});
                gert::TilingContextPara para("FfnWorkerBatching", {{shape, ge::DT_INT8, ge::FORMAT_ND}},
                                             MakeA5OutputDesc(3, 7, 1, 32, 8, 0), attrs, &compileInfo, "Ascend950",
                                             kAivNum64, kArch35Ub248K);
                if (mode == 1 && sync && (layers == 0 || 8 % layers != 0)) {
                    ExecuteTestCase(para, ge::GRAPH_FAILED);
                } else {
                    TilingInfo info;
                    ASSERT_TRUE(ExecuteTiling(para, info));
                    const auto& data =
                        *reinterpret_cast<const FfnWorkerBatchingArch35TilingData*>(info.tilingData.get());
                    EXPECT_EQ(data.layerNum, layers);
                }
            }
        }
    }
}

// =====================================================================================================================
// 出参 shape 校验：kernel 按属性推导的 shape 寻址输出，aclnn 场景调用方按自身声明
// 分配缓冲；声明偏小/维度不符必须在第一段（tiling）拒绝（GRAPH_FAILED），而不是放行后写到声明缓冲之外。
// 期望值与 InferShape4FfnWorkerBatching 的推导同源：y=(Y,H)、group_list=(expertNum,2)、四个 id 输出=(Y)、
// dynamic_scale：dtype 0/1/2 为 (Y)、3/4/5 为 (Y, ceil(H/32))、actual_token_num=(1)。
// =====================================================================================================================

namespace {
// 基准：A=1、BS=8、K=9、H=64、expertNum=8、dtype=0 -> Y=72。
constexpr int64_t kOutChkA = 1;
constexpr int64_t kOutChkBS = 8;
constexpr int64_t kOutChkK = 9;
constexpr int64_t kOutChkH = 64;
constexpr int64_t kOutChkExperts = 8;
constexpr int64_t kOutChkY = kOutChkA * kOutChkBS * kOutChkK;

// 将第 idx 个输出的声明 shape 替换为 bad，其余输出保持与推导值一致。
std::vector<gert::TilingContextPara::TensorDescription> WithOutputShape(
    std::vector<gert::TilingContextPara::TensorDescription> descs, size_t idx, const gert::StorageShape& shape)
{
    descs[idx].shape_ = shape;
    return descs;
}
} // namespace

// 出参声明与推导值不一致（偏小/多一维/少一维/退化为标量）-> 第一段拒绝。
TEST_F(FfnWorkerBatchingTilingTest, ffn_wb_tiling_arch35_output_shape_mismatch_fail)
{
    struct Case {
        size_t idx;
        gert::StorageShape shape;
        const char* name;
    };
    const std::vector<Case> cases = {
        {0, {{kOutChkY / 2, kOutChkH}, {kOutChkY / 2, kOutChkH}}, "y half rows"}, // issue 复现脚本 y=[36,64]
        {0, {{1, kOutChkH}, {1, kOutChkH}}, "y one row"},                         // issue 复现脚本 y=[1,64]
        {0, {{kOutChkY}, {kOutChkY}}, "y missing H dim"},
        {0, {{kOutChkY, kOutChkH, 1}, {kOutChkY, kOutChkH, 1}}, "y extra dim"},
        {1, {{kOutChkExperts / 2, 2}, {kOutChkExperts / 2, 2}}, "group_list wrong rows"},
        {1, {{kOutChkExperts}, {kOutChkExperts}}, "group_list 1-D"},
        {2, {{kOutChkY / 2}, {kOutChkY / 2}}, "session_ids half"},
        {5, {{kOutChkY, 1}, {kOutChkY, 1}}, "expert_offsets extra dim"},
        {6, {{kOutChkY, 2}, {kOutChkY, 2}}, "dynamic_scale 2-D for dtype 0"},
        {7, {{2}, {2}}, "actual_token_num 2 elems"},
        {7, {{1, 1}, {1, 1}}, "actual_token_num extra dim"},
    };
    for (const auto& c : cases) {
        SCOPED_TRACE(c.name);
        gert::StorageShape sc = {{1024}, {1024}};
        FfnWorkerBatchingCompileInfo compileInfo = {};
        gert::TilingContextPara para(
            "FfnWorkerBatching", {{sc, ge::DT_INT8, ge::FORMAT_ND}},
            WithOutputShape(MakeA5OutputDesc(kOutChkA, kOutChkBS, kOutChkK, kOutChkH, kOutChkExperts, 0), c.idx,
                            c.shape),
            MakeArch35Attrs(0, 0, kOutChkA, kOutChkBS, kOutChkK, kOutChkH), &compileInfo, "Ascend950", kAivNum64,
            kArch35Ub248K);
        ExecuteTestCase(para, ge::GRAPH_FAILED);
    }
}

// 出参声明正确时正常通过（对照组，覆盖 NORM/RECV 两种 TilingKey）。
TEST_F(FfnWorkerBatchingTilingTest, ffn_wb_tiling_arch35_output_shape_match_pass)
{
    for (int64_t mode : {0, 1}) {
        gert::StorageShape sc = {{1024}, {1024}};
        FfnWorkerBatchingCompileInfo compileInfo = {};
        gert::TilingContextPara para("FfnWorkerBatching", {{sc, ge::DT_INT8, ge::FORMAT_ND}},
                                     MakeA5OutputDesc(kOutChkA, kOutChkBS, kOutChkK, kOutChkH, kOutChkExperts, 0),
                                     MakeArch35Attrs(0, mode, kOutChkA, kOutChkBS, kOutChkK, kOutChkH), &compileInfo,
                                     "Ascend950", kAivNum64, kArch35Ub248K);
        TilingInfo info;
        ASSERT_TRUE(ExecuteTiling(para, info));
        EXPECT_EQ(info.tilingKey, 100 + mode);
    }
}

// 未知维（-1）按通配处理：动态 shape 图不得被出参校验误拦（与 def 的 dynamicShape 声明一致）。
TEST_F(FfnWorkerBatchingTilingTest, ffn_wb_tiling_arch35_output_shape_unknown_dim_pass)
{
    gert::StorageShape sc = {{1024}, {1024}};
    FfnWorkerBatchingCompileInfo compileInfo = {};
    gert::TilingContextPara para(
        "FfnWorkerBatching", {{sc, ge::DT_INT8, ge::FORMAT_ND}},
        WithOutputShape(MakeA5OutputDesc(kOutChkA, kOutChkBS, kOutChkK, kOutChkH, kOutChkExperts, 0), 0,
                        gert::StorageShape{{-1, kOutChkH}, {-1, kOutChkH}}),
        MakeArch35Attrs(0, 0, kOutChkA, kOutChkBS, kOutChkK, kOutChkH), &compileInfo, "Ascend950", kAivNum64,
        kArch35Ub248K);
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    EXPECT_EQ(info.tilingKey, 100);
}

// token_dtype=3 的 dynamic_scale 期望 (Y, ceil(H/32))：正确 2-D 通过、列数错误或退化 1-D 拒绝。
TEST_F(FfnWorkerBatchingTilingTest, ffn_wb_tiling_arch35_mx_dynamic_scale_shape)
{
    constexpr int64_t h = 66; // ceil(66/32) = 3
    constexpr int64_t y = kOutChkA * kOutChkBS * kOutChkK;
    const std::vector<std::pair<gert::StorageShape, bool>> cases = {
        {gert::StorageShape{{y, 3}, {y, 3}}, true},
        {gert::StorageShape{{y, 2}, {y, 2}}, false},
        {gert::StorageShape{{y}, {y}}, false},
    };
    for (const auto& c : cases) {
        gert::StorageShape sc = {{1024}, {1024}};
        FfnWorkerBatchingCompileInfo compileInfo = {};
        gert::TilingContextPara para(
            "FfnWorkerBatching", {{sc, ge::DT_INT8, ge::FORMAT_ND}},
            WithOutputShape(MakeA5OutputDesc(kOutChkA, kOutChkBS, kOutChkK, h, kOutChkExperts, 3), 6, c.first),
            MakeArch35Attrs(3, 0, kOutChkA, kOutChkBS, kOutChkK, h), &compileInfo, "Ascend950", kAivNum64,
            kArch35Ub248K);
        TilingInfo info;
        EXPECT_EQ(ExecuteTiling(para, info), c.second);
    }
}

// =====================================================================================================================
// RECV 对齐后内部索引上限：Ascend950（arch35）上 Y=A×BS×(K+1) 受 int32 上限约束；
// need_schedule=1（RECV）还把每个 worker 的 BS×(K+1) 个 int32 索引按 8 元素对齐，要求
// A×AlignUp(BS×(K+1), 8) ≤ INT32_MAX。反例 A=1024、BS=699050、K+1=3：Y=2,147,481,600 未超限，
// 对齐后内部索引数 2,147,483,648 超限，tiling 返回 GRAPH_FAILED（NORM 同 shape 仍通过）。
// =====================================================================================================================
TEST_F(FfnWorkerBatchingTilingTest, ffn_wb_tiling_arch35_recv_aligned_index_overflow)
{
    constexpr int64_t a = 1024;
    constexpr int64_t bs = 699050;
    constexpr int64_t k = 3; // K+1 = topK+1
    const int64_t y = a * bs * k;
    const int64_t rowAlign8 = (bs * k + 7) / 8 * 8; // BS*(K+1) 按 8 个 int32 对齐
    const int64_t flat = a * rowAlign8;
    // 精确断言 issue 中的两个数值与预期失败状态。
    EXPECT_EQ(y, 2147481600LL);
    EXPECT_EQ(flat, 2147483648LL);
    EXPECT_LE(y, std::numeric_limits<int32_t>::max());
    EXPECT_GT(flat, std::numeric_limits<int32_t>::max());

    // RECV：对齐后内部索引数超 int32 -> 拒绝。
    {
        gert::StorageShape sc = {{1024}, {1024}};
        FfnWorkerBatchingCompileInfo compileInfo = {};
        gert::TilingContextPara para("FfnWorkerBatching", {{sc, ge::DT_INT8, ge::FORMAT_ND}},
                                     MakeA5OutputDesc(a, bs, k, 2, 8, 0), MakeArch35Attrs(0, 1, a, bs, k, 2),
                                     &compileInfo, "Ascend950", kAivNum64, kArch35Ub248K);
        ExecuteTestCase(para, ge::GRAPH_FAILED);
    }
    // 对照：同 shape NORM 的 flatElements=Y 未超限 -> 通过。
    {
        gert::StorageShape sc = {{1024}, {1024}};
        FfnWorkerBatchingCompileInfo compileInfo = {};
        gert::TilingContextPara para("FfnWorkerBatching", {{sc, ge::DT_INT8, ge::FORMAT_ND}},
                                     MakeA5OutputDesc(a, bs, k, 2, 8, 0), MakeArch35Attrs(0, 0, a, bs, k, 2),
                                     &compileInfo, "Ascend950", kAivNum64, kArch35Ub248K);
        TilingInfo info;
        ASSERT_TRUE(ExecuteTiling(para, info));
        EXPECT_EQ(info.tilingKey, 100);
    }
    // 输出 token 数本身超 int32（Y > INT32_MAX）-> NORM/RECV 均拒绝。
    {
        constexpr int64_t bsOver = 699051; // 1024*699051*3 = 2147484672 > INT32_MAX
        EXPECT_GT(a * bsOver * k, std::numeric_limits<int32_t>::max());
        for (int64_t mode : {0, 1}) {
            gert::StorageShape sc = {{1024}, {1024}};
            FfnWorkerBatchingCompileInfo compileInfo = {};
            gert::TilingContextPara para(
                "FfnWorkerBatching", {{sc, ge::DT_INT8, ge::FORMAT_ND}}, MakeA5OutputDesc(a, bsOver, k, 2, 8, 0),
                MakeArch35Attrs(0, mode, a, bsOver, k, 2), &compileInfo, "Ascend950", kAivNum64, kArch35Ub248K);
            ExecuteTestCase(para, ge::GRAPH_FAILED);
        }
    }
}

namespace {
void ExecuteArch35Case(ge::DataType contextDtype, const gert::StorageShape& contextShape,
                       const std::vector<gert::TilingContextPara::OpAttr>& attrs, ge::graphStatus expected)
{
    FfnWorkerBatchingCompileInfo compileInfo = {};
    gert::TilingContextPara para("FfnWorkerBatching", {{contextShape, contextDtype, ge::FORMAT_ND}},
                                 MakeA5OutputDesc(16, 8, 9, 4096, 8, 0), attrs, &compileInfo, "Ascend950", kAivNum64,
                                 kArch35Ub248K);
    ExecuteTestCase(para, expected);
}

using Arch35Attrs = std::vector<gert::TilingContextPara::OpAttr>;

Arch35Attrs WithIntAttr(Arch35Attrs attrs, const std::string& name, int64_t value)
{
    for (auto& attr : attrs) {
        if (attr.attrName_ == name) {
            attr.attr_ = Ops::Transformer::AnyValue::CreateFrom<int64_t>(value);
        }
    }
    return attrs;
}

Arch35Attrs WithListAttr(Arch35Attrs attrs, const std::string& name, const std::vector<int64_t>& value)
{
    for (auto& attr : attrs) {
        if (attr.attrName_ == name) {
            attr.attr_ = Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>(value);
        }
    }
    return attrs;
}

Arch35Attrs WithoutAttr(Arch35Attrs attrs, const std::string& name)
{
    attrs.erase(std::remove_if(attrs.begin(), attrs.end(),
                               [&name](const gert::TilingContextPara::OpAttr& attr) { return attr.attrName_ == name; }),
                attrs.end());
    return attrs;
}
} // namespace

TEST_F(FfnWorkerBatchingTilingTest, ffn_wb_tiling_arch35_context_dtype_fail)
{
    const Arch35Attrs attrs = MakeArch35Attrs(0, 0, 16, 8, 9, 4096);
    for (ge::DataType dtype : {ge::DT_INT32, ge::DT_UINT8, ge::DT_FLOAT16}) {
        SCOPED_TRACE(::testing::Message() << "context dtype " << dtype);
        ExecuteArch35Case(dtype, {{1024}, {1024}}, attrs, ge::GRAPH_FAILED);
    }
}

TEST_F(FfnWorkerBatchingTilingTest, ffn_wb_tiling_arch35_context_dim_fail)
{
    const Arch35Attrs attrs = MakeArch35Attrs(0, 0, 16, 8, 9, 4096);
    for (const auto& shape : std::vector<gert::StorageShape>{{{1024, 1}, {1024, 1}}, {{2, 512}, {2, 512}}}) {
        SCOPED_TRACE(::testing::Message() << "context dim num " << shape.GetStorageShape().GetDimNum());
        ExecuteArch35Case(ge::DT_INT8, shape, attrs, ge::GRAPH_FAILED);
    }
}

TEST_F(FfnWorkerBatchingTilingTest, ffn_wb_tiling_arch35_expert_num_lower_bound_fail)
{
    for (int64_t expertNum : {0, -1}) {
        SCOPED_TRACE(::testing::Message() << "expert_num " << expertNum);
        const Arch35Attrs attrs = WithIntAttr(MakeArch35Attrs(0, 0, 16, 8, 9, 4096), "expert_num", expertNum);
        ExecuteArch35Case(ge::DT_INT8, {{1024}, {1024}}, attrs, ge::GRAPH_FAILED);
    }
}

TEST_F(FfnWorkerBatchingTilingTest, ffn_wb_tiling_arch35_max_out_shape_lower_bound_fail)
{
    for (const auto& maxOutShape : std::vector<std::vector<int64_t>>{{0, 8, 9, 4096},
                                                                     {-1, 8, 9, 4096},
                                                                     {16, 0, 9, 4096},
                                                                     {16, -1, 9, 4096},
                                                                     {16, 8, 0, 4096},
                                                                     {16, 8, -1, 4096},
                                                                     {16, 8, 9, 0},
                                                                     {16, 8, 9, -1}}) {
        SCOPED_TRACE(::testing::Message() << "max_out_shape " << maxOutShape[0] << " " << maxOutShape[1] << " "
                                          << maxOutShape[2] << " " << maxOutShape[3]);
        const Arch35Attrs attrs = WithListAttr(MakeArch35Attrs(0, 0, 16, 8, 9, 4096), "max_out_shape", maxOutShape);
        ExecuteArch35Case(ge::DT_INT8, {{1024}, {1024}}, attrs, ge::GRAPH_FAILED);
    }
}

TEST_F(FfnWorkerBatchingTilingTest, ffn_wb_tiling_arch35_optional_attr_negative_fail)
{
    const std::vector<std::pair<std::string, int64_t>> invalidAttrs = {
        {"token_dtype", -1}, {"need_schedule", -1}, {"layer_num", -1}, {"layer_num", 9}};
    for (const auto& invalidAttr : invalidAttrs) {
        SCOPED_TRACE(::testing::Message() << invalidAttr.first << " " << invalidAttr.second);
        const Arch35Attrs attrs =
            WithIntAttr(MakeArch35Attrs(0, 0, 16, 8, 9, 4096), invalidAttr.first, invalidAttr.second);
        ExecuteArch35Case(ge::DT_INT8, {{1024}, {1024}}, attrs, ge::GRAPH_FAILED);
    }
}

TEST_F(FfnWorkerBatchingTilingTest, ffn_wb_tiling_arch35_optional_attrs_default_pass)
{
    FfnWorkerBatchingCompileInfo compileInfo = {};
    const Arch35Attrs attrs = WithoutAttr(
        WithoutAttr(WithoutAttr(MakeArch35Attrs(0, 0, 16, 8, 9, 4096), "token_dtype"), "need_schedule"), "layer_num");
    gert::StorageShape contextShape = {{1024}, {1024}};
    gert::TilingContextPara para("FfnWorkerBatching", {{contextShape, ge::DT_INT8, ge::FORMAT_ND}},
                                 MakeA5OutputDesc(16, 8, 9, 4096, 8, 0), attrs, &compileInfo, "Ascend950", kAivNum64,
                                 kArch35Ub248K);
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    ASSERT_EQ(info.tilingDataSize, sizeof(FfnWorkerBatchingArch35TilingData));
    const auto& d = *reinterpret_cast<const FfnWorkerBatchingArch35TilingData*>(info.tilingData.get());
    EXPECT_EQ(info.tilingKey, 100);
    EXPECT_EQ(d.tokenDtype, 0);
    EXPECT_EQ(d.layerNum, 0);
    EXPECT_FALSE(d.syncFlag);
}
