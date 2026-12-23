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
#include <functional>
#include <iostream>
#include <unordered_map>
#include <vector>
#include <string>
#include <gtest/gtest.h>
#include "mc2/common/tests/ut/internal_fallback_assertions.h"
#include "../../../../op_host/op_tiling/grouped_mat_mul_allto_allv_tiling.h"
#include "../../../../op_kernel/arch22/grouped_mat_mul_allto_allv_a3_tiling.h"
#include "mc2_tiling_case_executor.h"
#include "mc2/common/tests/ut/formal_error_assertions.h"

namespace GroupedMatMulAlltoAllvArch22UT {

constexpr uint64_t TILING_DATA_CAPACITY = sizeof(QuantGmmA2avTilingDataA3);
constexpr uint64_t LEGACY_TILING_DATA_CAPACITY = 8192U;
static_assert(sizeof(MC2KernelTemplate::TaskTilingInfo) == 2160U);
static_assert(offsetof(MC2KernelTemplate::TaskTilingInfo, sendCnt) == 112U);
static_assert(offsetof(MC2KernelTemplate::TaskTilingInfo, recvCnt) == 1136U);
static_assert(sizeof(MC2KernelTemplate::A3TaskTilingInfo) == 4208U);
static_assert(sizeof(QuantGmmA2avTilingData) <= LEGACY_TILING_DATA_CAPACITY);
static_assert(sizeof(QuantGmmA2avShortTilingData) == sizeof(QuantGmmA2avTilingData));
static_assert(sizeof(QuantGmmA2avTilingDataA3) - sizeof(QuantGmmA2avShortTilingData) == 2048U);
static_assert(MC2KernelTemplate::GMMA2AV_A3_SHORT_COUNTS_KEY_FLAG == 32UL);

struct TestParam {
    string testName{};
    std::vector<std::pair<string, string>> tilingParamsStrPair{};
    std::vector<std::pair<string, std::vector<int64_t>>> tilingParamsVecPair{};
    std::vector<std::pair<size_t, ge::DataType>> tilingDTypesPair{};
    ge::graphStatus status;
    bool omitCommMode{false};
    std::string socVersion{"Ascend910_93"};
    std::string commMode{"ai_cpu"};
    // 960dt+ccu 组网 mock 形态: default(单层Mesh+CLOS混联,白名单拦截面)/fullmesh(纯fullmesh 1D主路径)/
    // clos(纯CLOS)/multilevel(跨机多层)/queryfail(组网查询失败)/ranksize(超rank上限>16)
    std::string topoMock{"default"};
    uint64_t expectTilingKey{9UL};
    ge::DataType dtype{ge::DT_FLOAT16};
    bool transGmmWeight{false};
    bool transMmWeight{false};
};

struct TilingParams {
    uint64_t BSK{4096};
    uint64_t BS{2048};
    uint64_t K{2};
    uint64_t H1{7168};
    uint64_t H2{7168};
    uint64_t A{4096};
    uint64_t N1{4096};
    uint64_t N2{64};
    uint64_t epWorldSize{8};
    uint64_t e{4};
    uint64_t aivCoreNum{40};
    uint64_t aicCoreNum{20};
    uint64_t gmmWeightDim1{7168};
    uint64_t yDim1{4096};
    uint64_t mmWeightDim0{7168};
    bool transGmmWeight{false};
    bool transMmWeight{false};
    std::string group{"group"};
    std::vector<int64_t> sendCounts{128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128,
                                    128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128};
    std::vector<int64_t> recvCounts{128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128,
                                    128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128};
};

const std::unordered_map<string, std::function<void(TilingParams& tilingParams, const string& valueStr)>>
    g_tilingParamsStrHandlers = {
        {"BSK", [](TilingParams& tilingParams, const string& valueStr) { tilingParams.BSK = std::stoi(valueStr); }},
        {"BS", [](TilingParams& tilingParams, const string& valueStr) { tilingParams.BS = std::stoi(valueStr); }},
        {"K", [](TilingParams& tilingParams, const string& valueStr) { tilingParams.K = std::stoi(valueStr); }},
        {"H1", [](TilingParams& tilingParams, const string& valueStr) { tilingParams.H1 = std::stoi(valueStr); }},
        {"H2", [](TilingParams& tilingParams, const string& valueStr) { tilingParams.H2 = std::stoi(valueStr); }},
        {"A", [](TilingParams& tilingParams, const string& valueStr) { tilingParams.A = std::stoull(valueStr); }},
        {"N1", [](TilingParams& tilingParams, const string& valueStr) { tilingParams.N1 = std::stoi(valueStr); }},
        {"N2", [](TilingParams& tilingParams, const string& valueStr) { tilingParams.N2 = std::stoi(valueStr); }},
        {"epWorldSize",
         [](TilingParams& tilingParams, const string& valueStr) { tilingParams.epWorldSize = std::stoi(valueStr); }},
        {"e", [](TilingParams& tilingParams, const string& valueStr) { tilingParams.e = std::stoi(valueStr); }},
        {"gmmWeightDim1",
         [](TilingParams& tilingParams, const string& valueStr) { tilingParams.gmmWeightDim1 = std::stoi(valueStr); }},
        {"yDim1", [](TilingParams& tilingParams, const string& valueStr) { tilingParams.yDim1 = std::stoi(valueStr); }},
        {"mmWeightDim0",
         [](TilingParams& tilingParams, const string& valueStr) { tilingParams.mmWeightDim0 = std::stoi(valueStr); }},
        {"transGmmWeight",
         [](TilingParams& tilingParams, const string& valueStr) { tilingParams.transGmmWeight = valueStr == "true"; }},
        {"transMmWeight",
         [](TilingParams& tilingParams, const string& valueStr) { tilingParams.transMmWeight = valueStr == "true"; }}};

const std::unordered_map<string, std::function<void(TilingParams& tilingParams, const std::vector<int64_t> valueVec)>>
    g_tilingParamsVecHandlers = {
        {"sendCounts",
         [](TilingParams& tilingParams, const std::vector<int64_t> valueVec) { tilingParams.sendCounts = valueVec; }},
        {"recvCounts",
         [](TilingParams& tilingParams, const std::vector<int64_t> valueVec) { tilingParams.recvCounts = valueVec; }}};

std::vector<int64_t> sendCounts{128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128,
                                128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128};
std::vector<int64_t> recvCounts{128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128,
                                128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128};

class GroupedMatMulAlltoAllvArch22TilingTest : public testing::TestWithParam<TestParam> {
protected:
    static void SetUpTestCase()
    {
        std::cout << "GroupedMatMulAlltoAllvArch22TilingTest SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "GroupedMatMulAlltoAllvArch22TilingTest TearDown" << std::endl;
    }

    void TearDown() override
    {
        Mc2Hcom::MC2HcomTopologyMocker::GetInstance().Reset();
    }
};

template <typename TilingData>
static void ExpectA3CountsLayout(const TilingInfo& info, const TilingParams& params)
{
    ASSERT_EQ(info.tilingDataSize, sizeof(TilingData));
    ASSERT_NE(info.tilingData, nullptr);
    const auto& data = *reinterpret_cast<const TilingData*>(info.tilingData.get());
    const auto& task = data.taskTilingInfo;
    EXPECT_EQ(task.e, params.e);
    EXPECT_EQ(task.epWorldSize, params.epWorldSize);
    const auto& ws = data.workspaceInfo;
    constexpr uint64_t a3SystemWorkspace = 16ULL * 1024 * 1024;
    // Both FP16 and BF16 use two bytes per element. Check the output independently of the reported total.
    const uint64_t outputBytes = params.A * params.N1 * 2;
    EXPECT_EQ(ws.wsGmmOutputSize, (outputBytes + 511) / 512 * 512);
    ASSERT_EQ(info.workspaceSizes.size(), 1U);
    EXPECT_EQ(info.workspaceSizes[0], a3SystemWorkspace + ws.wsGmmOutputSize + ws.wsGmmComputeWorkspaceSize +
                                          ws.wsSharedGmmComputeWorkspaceSize);
    EXPECT_GT(ws.wsGmmComputeWorkspaceSize, 0U);
    EXPECT_GT(data.gmmBaseTiling.mmTilingData.usedCoreNum, 0U);
    for (size_t i = 0; i < params.sendCounts.size(); ++i) {
        EXPECT_EQ(task.sendCnt[i], params.sendCounts[i]) << i;
        EXPECT_EQ(task.recvCnt[i], params.recvCounts[i]) << i;
    }
}

TEST_P(GroupedMatMulAlltoAllvArch22TilingTest, ShapeSize)
{
    auto testParam = GetParam();
    Mc2ErrorCodeUT::ExcelErrorReportScope errors;
    struct GroupedMatMulAlltoAllvCompileInfo {};
    GroupedMatMulAlltoAllvCompileInfo compileInfo;
    std::string socVersion = testParam.socVersion;
    uint64_t coreNum = 20;
    uint64_t ubSize = 196608;
    uint64_t tilingData = socVersion == "Ascend910_93" ? TILING_DATA_CAPACITY : LEGACY_TILING_DATA_CAPACITY;
    auto tilingParams = TilingParams{};
    for (auto& kv : testParam.tilingParamsStrPair) {
        if (g_tilingParamsStrHandlers.count(kv.first) != 0) {
            g_tilingParamsStrHandlers.at(kv.first)(tilingParams, kv.second);
        }
    }
    for (auto& kv : testParam.tilingParamsVecPair) {
        if (g_tilingParamsVecHandlers.count(kv.first) != 0) {
            g_tilingParamsVecHandlers.at(kv.first)(tilingParams, kv.second);
        }
    }

    const uint64_t gmmRows = testParam.transGmmWeight ? tilingParams.N1 : tilingParams.gmmWeightDim1;
    const uint64_t gmmCols = testParam.transGmmWeight ? tilingParams.gmmWeightDim1 : tilingParams.N1;
    const uint64_t mmRows = testParam.transMmWeight ? tilingParams.N2 : tilingParams.mmWeightDim0;
    const uint64_t mmCols = testParam.transMmWeight ? tilingParams.mmWeightDim0 : tilingParams.N2;

    gert::TilingContextPara tilingContextPara(
        "GroupedMatMulAlltoAllv",
        {
            {{{tilingParams.A, tilingParams.H1}, {tilingParams.A, tilingParams.H1}}, testParam.dtype, ge::FORMAT_ND},
            {{{tilingParams.e, gmmRows, gmmCols}, {tilingParams.e, gmmRows, gmmCols}}, testParam.dtype, ge::FORMAT_ND},
            {{}, testParam.dtype, ge::FORMAT_ND},
            {{}, testParam.dtype, ge::FORMAT_ND},
            {{{tilingParams.BS, tilingParams.H2}, {tilingParams.BS, tilingParams.H2}}, testParam.dtype, ge::FORMAT_ND},
            {{{mmRows, mmCols}, {mmRows, mmCols}}, testParam.dtype, ge::FORMAT_ND},
        },
        {
            {{{tilingParams.BSK, tilingParams.yDim1}, {tilingParams.BSK, tilingParams.yDim1}},
             testParam.dtype,
             ge::FORMAT_ND},
            {{{tilingParams.BS, tilingParams.N2}, {tilingParams.BS, tilingParams.N2}}, testParam.dtype, ge::FORMAT_ND},
        },
        {
            {"group", Ops::Transformer::AnyValue::CreateFrom<std::string>("group")},
            {"epWorldSize", Ops::Transformer::AnyValue::CreateFrom<int64_t>(tilingParams.epWorldSize)},
            {"sendCounts", Ops::Transformer::AnyValue::CreateFrom<vector<int64_t>>(tilingParams.sendCounts)},
            {"recvCounts", Ops::Transformer::AnyValue::CreateFrom<vector<int64_t>>(tilingParams.recvCounts)},
            {"transGmmWeight", Ops::Transformer::AnyValue::CreateFrom<bool>(testParam.transGmmWeight)},
            {"transMmWeight", Ops::Transformer::AnyValue::CreateFrom<bool>(testParam.transMmWeight)},
            {"commMode", Ops::Transformer::AnyValue::CreateFrom<std::string>(testParam.commMode)},
        },
        &compileInfo, socVersion, coreNum, ubSize, tilingData);
    if (testParam.omitCommMode) {
        tilingContextPara.attrs_.pop_back();
    }
    // attrs_ is already RuntimeAttrs storage: removing its last entry simulates
    // a missing materialized default slot, not legal omission at the public IR.
    (void)ErrorManager::GetInstance().GetRawErrorMessages();
    const bool checkCountCapacity = testParam.testName == "Test_a3_aicpu_over_512_total_experts_rejected";
    const uint64_t mockRankNum =
        testParam.status == ge::GRAPH_FAILED && !checkCountCapacity ? 8U : tilingParams.epWorldSize;
    Mc2Hcom::MockValues hcomTopologyMockValues{{"rankNum", mockRankNum}};
    if (testParam.status == ge::GRAPH_FAILED) {
        Mc2ExecuteTestCase(tilingContextPara, hcomTopologyMockValues);
    } else if (socVersion == "Ascend910_93" && testParam.commMode == "ai_cpu") {
        Mc2Hcom::MC2HcomTopologyMocker::GetInstance().SetValues(hcomTopologyMockValues);
        TilingInfo info;
        const bool success = ExecuteTiling(tilingContextPara, info);
        Mc2Hcom::MC2HcomTopologyMocker::GetInstance().Reset();
        ASSERT_TRUE(success);
        if (tilingParams.e * tilingParams.epWorldSize <= 256U) {
            EXPECT_EQ(info.tilingKey, testParam.expectTilingKey | MC2KernelTemplate::GMMA2AV_A3_SHORT_COUNTS_KEY_FLAG);
            ExpectA3CountsLayout<QuantGmmA2avShortTilingData>(info, tilingParams);
        } else {
            EXPECT_EQ(info.tilingKey, testParam.expectTilingKey);
            ExpectA3CountsLayout<QuantGmmA2avTilingDataA3>(info, tilingParams);
        }
    } else {
        Mc2ExecuteTestCase(tilingContextPara, hcomTopologyMockValues, ge::GRAPH_SUCCESS, testParam.expectTilingKey);
    }
    if (testParam.testName == "Test_missing_comm_mode_retains_internal_fallback_a3") {
        Mc2ErrorCodeUT::ExpectInternalFallbackReport(
            "GetAttrPointer(comm_mode) returned null; expected default storage");
    } else if (testParam.testName == "Test_unknown_arch22_soc_aicpu_rejected") {
        Mc2ErrorCodeUT::ExpectInternalFallbackReport(
            "AI CPU on arch22 requires Short_SoC_version=Ascend910_93, got ''");
    } else if (testParam.testName == "Test_a3_aicpu_65_local_experts_rejected") {
        Mc2ErrorCodeUT::ExpectExcelFormalError("EZ0024", "ep", "65", nullptr, nullptr, {{"correct_value", "64"}});
    } else if (testParam.testName == "Test_a3_aicpu_over_512_total_experts_rejected") {
        Mc2ErrorCodeUT::ExpectExcelFormalError("EZ0026", "expertNum", "528", "exceeds max expert num");
    } else if (testParam.testName == "Test_default_comm_mode_materialized_a3" ||
               testParam.testName == "Test_a3_aicpu_topk8") {
        EXPECT_TRUE(ErrorManager::GetInstance().GetRawErrorMessages().empty());
    } else if (testParam.testName == "Test_a3_aicpu_topk9") {
        Mc2ErrorCodeUT::ExpectExcelFormalError("EZ0024", "K", "9", nullptr, nullptr,
                                               {{"correct_value", "[2, 8]"}, {"op_name", "GroupedMatMulAlltoAllv"}});
    }
    (void)ErrorManager::GetInstance().GetRawErrorMessages();
}

static std::vector<int64_t> Make512ExpertCounts(int64_t direction)
{
    // Every peer has the same total, but the send and receive tables contain distinct expert counts.
    std::vector<int64_t> counts(512);
    for (size_t i = 0; i < counts.size(); ++i) {
        int64_t delta = static_cast<int64_t>(i / 64);
        counts[i] = 8 + (i % 2 == 0 ? direction : -direction) * delta;
    }
    return counts;
}

static std::vector<int64_t> MakeBoundaryExpertCounts(size_t experts, int64_t direction)
{
    constexpr size_t ranks = 8;
    std::vector<int64_t> counts(ranks * experts, 16);
    for (size_t rank = 0; rank < ranks; ++rank) {
        const int64_t delta = direction * static_cast<int64_t>(rank + 1);
        counts[rank * experts] += delta;
        counts[(rank + 1) * experts - 1] -= delta;
    }
    return counts;
}

static TestParam MakeA3WorkspaceCase(uint64_t rows, uint64_t experts, uint64_t width, uint64_t ranks = 8)
{
    const uint64_t groups = ranks * experts;
    std::vector<int64_t> send(groups, rows / groups);
    send.back() += rows % groups;
    // The receive side uses a multiple of two for the shared expert's top-k.
    const uint64_t received = rows + rows % 2;
    auto recv = send;
    recv.back() += received - rows;
    return {"Test_a3_workspace_rows_" + std::to_string(rows) + "_experts_" + std::to_string(experts),
            {{"A", std::to_string(rows)},
             {"BSK", std::to_string(received)},
             {"epWorldSize", std::to_string(ranks)},
             {"BS", std::to_string(received / 2)},
             {"e", std::to_string(experts)},
             {"N1", std::to_string(width)},
             {"yDim1", std::to_string(width)},
             {"H1", "2048"},
             {"gmmWeightDim1", "2048"}},
            {{"sendCounts", send}, {"recvCounts", recv}},
            {},
            ge::GRAPH_SUCCESS};
}

static TestParam g_testParams[] = {
    // The total workspace crosses 4 GiB between these two consecutive row counts.
    MakeA3WorkspaceCase(298422, 32, 7168),
    MakeA3WorkspaceCase(298423, 32, 7168),
    MakeA3WorkspaceCase(320000, 16, 7168, 16),
    MakeA3WorkspaceCase(320000, 24, 7168, 16),
    MakeA3WorkspaceCase(320000, 32, 7168),
    MakeA3WorkspaceCase(524304, 48, 7168),
    MakeA3WorkspaceCase(655360, 64, 4096),
    {"Test_sample", {}, {}, {}, ge::GRAPH_SUCCESS},
    {"Test_a3_aicpu_256_total_experts_uses_short_layout",
     {{"e", "32"}},
     {{"sendCounts", MakeBoundaryExpertCounts(32, 1)}, {"recvCounts", MakeBoundaryExpertCounts(32, -1)}},
     {},
     ge::GRAPH_SUCCESS},
    {"Test_a3_aicpu_264_total_experts_uses_full_layout",
     {{"e", "33"}, {"A", "4224"}, {"BSK", "4224"}, {"BS", "2112"}},
     {{"sendCounts", MakeBoundaryExpertCounts(33, 1)}, {"recvCounts", MakeBoundaryExpertCounts(33, -1)}},
     {},
     ge::GRAPH_SUCCESS},
    {"Test_a3_aicpu_64_local_512_total_experts",
     {{"e", "64"}},
     {{"sendCounts", Make512ExpertCounts(1)}, {"recvCounts", Make512ExpertCounts(-1)}},
     {},
     ge::GRAPH_SUCCESS},
    {"Test_a3_send_count_exceeds_int32_rejected",
     {{"A", "2147483648"}, {"e", "1"}},
     {{"sendCounts", {2147483648LL, 0, 0, 0, 0, 0, 0, 0}}, {"recvCounts", std::vector<int64_t>(8, 512)}},
     {},
     ge::GRAPH_FAILED},
    {"Test_a3_aicpu_65_local_experts_rejected",
     {{"e", "65"}, {"A", "4160"}, {"BSK", "4160"}, {"BS", "2080"}},
     {{"sendCounts", std::vector<int64_t>(520, 8)}, {"recvCounts", std::vector<int64_t>(520, 8)}},
     {},
     ge::GRAPH_FAILED},
    {"Test_a3_aicpu_over_512_total_experts_rejected",
     {{"e", "33"}, {"epWorldSize", "16"}, {"A", "4224"}, {"BSK", "4224"}, {"BS", "2112"}},
     {{"sendCounts", std::vector<int64_t>(528, 8)}, {"recvCounts", std::vector<int64_t>(528, 8)}},
     {},
     ge::GRAPH_FAILED},
    {"Test_a2_aicpu_rejected", {}, {}, {}, ge::GRAPH_FAILED, false, "Ascend910B"},
    {"Test_unknown_arch22_soc_aicpu_rejected", {}, {}, {}, ge::GRAPH_FAILED, false, "2201"},
    {"Test_a2_missing_comm_mode_rejected", {}, {}, {}, ge::GRAPH_FAILED, true, "Ascend910B"},
    {"Test_a2_default_rejected", {}, {}, {}, ge::GRAPH_FAILED, false, "Ascend910B", "default"},
    {"Test_a2_ccu_rejected", {}, {}, {}, ge::GRAPH_FAILED, false, "Ascend910B", "ccu"},
    {"Test_missing_comm_mode_retains_internal_fallback_a3", {}, {}, {}, ge::GRAPH_FAILED, true, "Ascend910_93"},
    // The explicit ai_cpu slot matches the OpDef default; this fixture does not materialize IR defaults.
    {"Test_default_comm_mode_materialized_a3", {}, {}, {}, ge::GRAPH_SUCCESS, false, "Ascend910_93", "ai_cpu"},
    {"Test_a3_aicpu_topk8", {{"BS", "512"}}, {}, {}, ge::GRAPH_SUCCESS},
    {"Test_a3_aicpu_topk9",
     {{"BS", "512"}, {"BSK", "4608"}},
     {{"recvCounts", std::vector<int64_t>(32, 144)}},
     {},
     ge::GRAPH_FAILED},
    {"Test_BSK_1", {{"BSK", "52428800"}}, {}, {}, ge::GRAPH_FAILED},
    {"Test_BS_1", {{"BS", "52428800"}}, {}, {}, ge::GRAPH_FAILED},
    {"Test_H1", {{"H1", "65536"}}, {}, {}, ge::GRAPH_FAILED},
    {"Test_H2", {{"H2", "12889"}, {"mmWeightDim0", "12889"}}, {}, {}, ge::GRAPH_FAILED},
    {"Test_N1", {{"N1", "65536"}}, {}, {}, ge::GRAPH_FAILED},
    {"Test_N2", {{"N2", "65536"}}, {}, {}, ge::GRAPH_FAILED},
    {"Test_ep_world_size", {{"epWorldSize", "4"}}, {}, {}, ge::GRAPH_FAILED},
    {"Test_send_counts_size", {{"epWorldSize", "16"}, {"e", "32"}}, {}, {}, ge::GRAPH_FAILED},
    {"Test_H_1", {{"H1", "7168"}, {"gmmWeightDim1", "7169"}}, {}, {}, ge::GRAPH_FAILED},
    {"Test_H_3", {{"H2", "7168"}, {"mmWeightDim0", "7169"}}, {}, {}, ge::GRAPH_FAILED},
    {"Test_send_counts_0",
     {{"A", "16386"}},
     {{"sendCounts",
       std::vector<int64_t>{
           3201, 3201, 3200, 3200, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128,
           128,  128,  128,  128,  128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128,
       }}},
     {},
     ge::GRAPH_SUCCESS},
    {"Test_recv_counts_0",
     {{"BSK", "16386"}, {"BS", "8193"}},
     {{"recvCounts",
       std::vector<int64_t>{128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128,  128,  128,  128,
                            128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 3201, 3201, 3200, 3200}}},
     {},
     ge::GRAPH_SUCCESS},
    {"Test_recv_counts_1",
     {{"BSK", "16386"}},
     {{"recvCounts",
       std::vector<int64_t>{128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128,  128,  128,  128,  128, 128,
                            128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 3201, 3201, 3200, 1600, 1600}}},
     {},
     ge::GRAPH_FAILED},
};

INSTANTIATE_TEST_SUITE_P(GroupedMatMulAlltoAllv, GroupedMatMulAlltoAllvArch22TilingTest,
                         testing::ValuesIn(g_testParams),
                         [](const testing::TestParamInfo<GroupedMatMulAlltoAllvArch22TilingTest::ParamType>& info) {
                             return info.param.testName;
                         });

TEST_F(GroupedMatMulAlltoAllvArch22TilingTest, Dim1)
{
    struct GroupedMatMulAlltoAllvCompileInfo {};
    GroupedMatMulAlltoAllvCompileInfo compileInfo;
    std::string socVersion = "Ascend910_93";
    uint64_t coreNum = 20;
    uint64_t ubSize = 196608;
    uint64_t tilingData = TILING_DATA_CAPACITY;
    gert::TilingContextPara tilingContextPara(
        "GroupedMatMulAlltoAllv",
        {
            {{{2, 4096, 7168}, {2, 4096, 7168}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{4, 7168, 4096}, {4, 7168, 4096}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{4096, 4096}, {4096, 4096}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {"hcom", Ops::Transformer::AnyValue::CreateFrom<std::string>("hcom")},
            {"epWorldSize", Ops::Transformer::AnyValue::CreateFrom<int64_t>(8)},
            {"sendCounts", Ops::Transformer::AnyValue::CreateFrom<vector<int64_t>>(sendCounts)},
            {"recvCounts", Ops::Transformer::AnyValue::CreateFrom<vector<int64_t>>(recvCounts)},
            {"transGmmWeight", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
            {"transMmWeight", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
            {"commMode", Ops::Transformer::AnyValue::CreateFrom<std::string>("ai_cpu")},
        },
        &compileInfo, socVersion, coreNum, ubSize, tilingData);
    Mc2Hcom::MockValues hcomTopologyMockValues{{"rankNum", 8}};
    Mc2ExecuteTestCase(tilingContextPara, hcomTopologyMockValues);
}

TEST_F(GroupedMatMulAlltoAllvArch22TilingTest, Dim2)
{
    struct GroupedMatMulAlltoAllvCompileInfo {};
    GroupedMatMulAlltoAllvCompileInfo compileInfo;
    std::string socVersion = "Ascend910_93";
    uint64_t coreNum = 20;
    uint64_t ubSize = 196608;
    uint64_t tilingData = TILING_DATA_CAPACITY;
    gert::TilingContextPara tilingContextPara(
        "GroupedMatMulAlltoAllv",
        {
            {{{4096, 7168}, {4096, 7168}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{7168, 4096}, {7168, 4096}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{4096, 4096}, {4096, 4096}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {"hcom", Ops::Transformer::AnyValue::CreateFrom<std::string>("hcom")},
            {"epWorldSize", Ops::Transformer::AnyValue::CreateFrom<int64_t>(8)},
            {"sendCounts", Ops::Transformer::AnyValue::CreateFrom<vector<int64_t>>(sendCounts)},
            {"recvCounts", Ops::Transformer::AnyValue::CreateFrom<vector<int64_t>>(recvCounts)},
            {"transGmmWeight", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
            {"transMmWeight", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
            {"commMode", Ops::Transformer::AnyValue::CreateFrom<std::string>("ai_cpu")},
        },
        &compileInfo, socVersion, coreNum, ubSize, tilingData);
    Mc2Hcom::MockValues hcomTopologyMockValues{{"rankNum", 8}};
    Mc2ExecuteTestCase(tilingContextPara, hcomTopologyMockValues);
}

TEST_F(GroupedMatMulAlltoAllvArch22TilingTest, Dim3)
{
    struct GroupedMatMulAlltoAllvCompileInfo {};
    GroupedMatMulAlltoAllvCompileInfo compileInfo;
    std::string socVersion = "Ascend910_93";
    uint64_t coreNum = 20;
    uint64_t ubSize = 196608;
    uint64_t tilingData = TILING_DATA_CAPACITY;
    gert::TilingContextPara tilingContextPara(
        "GroupedMatMulAlltoAllv",
        {
            {{{2, 4096, 7168}, {2, 4096, 7168}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{4, 7168, 4096}, {4, 7168, 4096}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{4096}, {4096}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {"hcom", Ops::Transformer::AnyValue::CreateFrom<std::string>("hcom")},
            {"epWorldSize", Ops::Transformer::AnyValue::CreateFrom<int64_t>(8)},
            {"sendCounts", Ops::Transformer::AnyValue::CreateFrom<vector<int64_t>>(sendCounts)},
            {"recvCounts", Ops::Transformer::AnyValue::CreateFrom<vector<int64_t>>(recvCounts)},
            {"transGmmWeight", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
            {"transMmWeight", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
            {"commMode", Ops::Transformer::AnyValue::CreateFrom<std::string>("ai_cpu")},
        },
        &compileInfo, socVersion, coreNum, ubSize, tilingData);
    Mc2Hcom::MockValues hcomTopologyMockValues{{"rankNum", 8}};
    Mc2ExecuteTestCase(tilingContextPara, hcomTopologyMockValues);
}

TEST_F(GroupedMatMulAlltoAllvArch22TilingTest, Dim4)
{
    struct GroupedMatMulAlltoAllvCompileInfo {};
    GroupedMatMulAlltoAllvCompileInfo compileInfo;
    std::string socVersion = "Ascend910_93";
    uint64_t coreNum = 20;
    uint64_t ubSize = 196608;
    uint64_t tilingData = TILING_DATA_CAPACITY;
    gert::TilingContextPara tilingContextPara(
        "GroupedMatMulAlltoAllv",
        {
            {{{4096, 7168}, {4096, 7168}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{4, 7168, 4096}, {4, 7168, 4096}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{2, 2048, 7168}, {2, 2048, 7168}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{7168, 6464}, {7168, 4096}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{4096, 4096}, {4096, 4096}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{2048, 64}, {2048, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {"hcom", Ops::Transformer::AnyValue::CreateFrom<std::string>("hcom")},
            {"epWorldSize", Ops::Transformer::AnyValue::CreateFrom<int64_t>(8)},
            {"sendCounts", Ops::Transformer::AnyValue::CreateFrom<vector<int64_t>>(sendCounts)},
            {"recvCounts", Ops::Transformer::AnyValue::CreateFrom<vector<int64_t>>(recvCounts)},
            {"transGmmWeight", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
            {"transMmWeight", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
            {"commMode", Ops::Transformer::AnyValue::CreateFrom<std::string>("ai_cpu")},
        },
        &compileInfo, socVersion, coreNum, ubSize, tilingData);
    Mc2Hcom::MockValues hcomTopologyMockValues{{"rankNum", 8}};
    Mc2ExecuteTestCase(tilingContextPara, hcomTopologyMockValues);
}

TEST_F(GroupedMatMulAlltoAllvArch22TilingTest, Dim5)
{
    struct GroupedMatMulAlltoAllvCompileInfo {};
    GroupedMatMulAlltoAllvCompileInfo compileInfo;
    std::string socVersion = "Ascend910_93";
    uint64_t coreNum = 20;
    uint64_t ubSize = 196608;
    uint64_t tilingData = TILING_DATA_CAPACITY;
    gert::TilingContextPara tilingContextPara(
        "GroupedMatMulAlltoAllv",
        {
            {{{4096, 7168}, {4096, 7168}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{4, 7168, 4096}, {4, 7168, 4096}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{2048, 7168}, {2048, 7168}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{2, 7168, 6464}, {2, 7168, 4096}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{4096, 4096}, {4096, 4096}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{2048, 64}, {2048, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {"hcom", Ops::Transformer::AnyValue::CreateFrom<std::string>("hcom")},
            {"epWorldSize", Ops::Transformer::AnyValue::CreateFrom<int64_t>(8)},
            {"sendCounts", Ops::Transformer::AnyValue::CreateFrom<vector<int64_t>>(sendCounts)},
            {"recvCounts", Ops::Transformer::AnyValue::CreateFrom<vector<int64_t>>(recvCounts)},
            {"transGmmWeight", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
            {"transMmWeight", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
            {"commMode", Ops::Transformer::AnyValue::CreateFrom<std::string>("ai_cpu")},
        },
        &compileInfo, socVersion, coreNum, ubSize, tilingData);
    Mc2Hcom::MockValues hcomTopologyMockValues{{"rankNum", 8}};
    Mc2ExecuteTestCase(tilingContextPara, hcomTopologyMockValues);
}

TEST_F(GroupedMatMulAlltoAllvArch22TilingTest, Dim6)
{
    struct GroupedMatMulAlltoAllvCompileInfo {};
    GroupedMatMulAlltoAllvCompileInfo compileInfo;
    std::string socVersion = "Ascend910_93";
    uint64_t coreNum = 20;
    uint64_t ubSize = 196608;
    uint64_t tilingData = TILING_DATA_CAPACITY;
    gert::TilingContextPara tilingContextPara(
        "GroupedMatMulAlltoAllv",
        {
            {{{4096, 7168}, {4096, 7168}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{4, 7168, 4096}, {4, 7168, 4096}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{2048, 7168}, {2048, 7168}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{7168, 6464}, {7168, 4096}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{4096, 4096}, {4096, 4096}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{2, 2048, 64}, {2, 2048, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {"hcom", Ops::Transformer::AnyValue::CreateFrom<std::string>("hcom")},
            {"epWorldSize", Ops::Transformer::AnyValue::CreateFrom<int64_t>(8)},
            {"sendCounts", Ops::Transformer::AnyValue::CreateFrom<vector<int64_t>>(sendCounts)},
            {"recvCounts", Ops::Transformer::AnyValue::CreateFrom<vector<int64_t>>(recvCounts)},
            {"transGmmWeight", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
            {"transMmWeight", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
            {"commMode", Ops::Transformer::AnyValue::CreateFrom<std::string>("ai_cpu")},
        },
        &compileInfo, socVersion, coreNum, ubSize, tilingData);
    Mc2Hcom::MockValues hcomTopologyMockValues{{"rankNum", 8}};
    Mc2ExecuteTestCase(tilingContextPara, hcomTopologyMockValues);
}

TEST_F(GroupedMatMulAlltoAllvArch22TilingTest, TransMmWeightInvalid)
{
    struct GroupedMatMulAlltoAllvCompileInfo {};
    GroupedMatMulAlltoAllvCompileInfo compileInfo;
    std::string socVersion = "Ascend910_93";
    uint64_t coreNum = 20;
    uint64_t ubSize = 196608;
    uint64_t tilingData = TILING_DATA_CAPACITY;
    gert::TilingContextPara tilingContextPara(
        "GroupedMatMulAlltoAllv",
        {
            {{{4096, 7168}, {4096, 7168}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{4, 7168, 4096}, {4, 7168, 4096}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{4096, 4096}, {4096, 4096}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {"hcom", Ops::Transformer::AnyValue::CreateFrom<std::string>("hcom")},
            {"epWorldSize", Ops::Transformer::AnyValue::CreateFrom<int64_t>(8)},
            {"sendCounts", Ops::Transformer::AnyValue::CreateFrom<vector<int64_t>>(sendCounts)},
            {"recvCounts", Ops::Transformer::AnyValue::CreateFrom<vector<int64_t>>(recvCounts)},
            {"transGmmWeight", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
            {"transMmWeight", Ops::Transformer::AnyValue::CreateFrom<bool>(true)},
            {"commMode", Ops::Transformer::AnyValue::CreateFrom<std::string>("ai_cpu")},
        },
        &compileInfo, socVersion, coreNum, ubSize, tilingData);
    Mc2Hcom::MockValues hcomTopologyMockValues{{"rankNum", 8}};
    Mc2ExecuteTestCase(tilingContextPara, hcomTopologyMockValues);
}
} // namespace GroupedMatMulAlltoAllvArch22UT
