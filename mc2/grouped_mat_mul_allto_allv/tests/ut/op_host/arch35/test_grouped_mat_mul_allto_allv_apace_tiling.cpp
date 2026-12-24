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
#include <unordered_map>
#include <vector>
#include <string>
#include <gtest/gtest.h>
#include "../../../../op_host/op_tiling/grouped_mat_mul_allto_allv_tiling.h"
#include "../../../../op_kernel/grouped_mat_mul_allto_allv_tiling.h"
#include "mc2_tiling_case_executor.h"
#include "mc2/common/tests/ut/formal_error_assertions.h"
#include "mc2_hcom_topo_info.h"

namespace GroupedMatMulAlltoAllvA5UT {

struct TestParam {
    string testName{};
    std::vector<std::pair<string, string>> tilingParamsStrPair{};
    std::vector<std::pair<string, std::vector<int64_t>>> tilingParamsVecPair{};
    std::vector<std::pair<size_t, ge::DataType>> tilingDTypesPair{};
    ge::graphStatus status;
    bool omitCommMode{false};
    std::string socVersion{"Ascend950"};
    std::string commMode{"ai_cpu"};
    // 960dt+ccu 组网 mock 形态: default(单层Mesh+CLOS混联)/fullmesh(纯fullmesh 1D主路径)/
    // clos(纯CLOS)/multilevel(跨机多层)/queryfail(组网查询失败,拦截)/ranksize(超rank上限>16,拦截)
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
        {"A", [](TilingParams& tilingParams, const string& valueStr) { tilingParams.A = std::stoi(valueStr); }},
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

class GroupedMatMulAlltoAllvArch35TilingTest : public testing::TestWithParam<TestParam> {
protected:
    void TearDown() override
    {
        Mc2Hcom::MC2HcomTopologyMocker::GetInstance().Reset();
    }
};

// 960dt(a6)+CCU 组网 mock 路由: 正向用例显式 mock 单层纯 fullmesh 1D 主路径
// (六键显式设置, 不隐式依赖 mocker 默认值; mocker 默认为单层 Mesh+CLOS 混联);
// 组网形态已放开(clos/multilevel/default 均放行), 拦截面(queryfail/ranksize)按 topoMock 逐类构造
static void ApplyCcuTopoMock(Mc2Hcom::MockValues& mockValues, const std::string& socVersion,
                             const std::string& commMode, const std::string& topoMock)
{
    if ((socVersion != "Ascend960DT" && socVersion != "Ascend960PR") || commMode != "ccu") {
        return;
    }
    auto addFullmesh1DMainPath = [&mockValues](uint64_t userRankSize, uint64_t levelNums = 1U,
                                               uint64_t topoInfoRet = static_cast<uint64_t>(HCCL_SUCCESS)) {
        mockValues.emplace_back("l0InstTypeSet", 1ULL << COMM_TOPO_1DMESH);  // 实例类型位图恰为 1DMESH 单位
        mockValues.emplace_back("l0CoverTypeSet", 1ULL << COMM_TOPO_1DMESH); // 覆盖类型位图恰为 1DMESH 单位
        mockValues.emplace_back("level0Topo", static_cast<uint64_t>(Mc2Hcom::Mc2Level0Topo::MESH_1D)); // 日志辅助字段
        mockValues.emplace_back("topoLevelNums", levelNums);    // 单层组网(默认)
        mockValues.emplace_back("getTopoInfoRet", topoInfoRet); // 组网查询结果(默认成功)
        mockValues.emplace_back("userRankSize", userRankSize);  // 防御面正常态(<=16)
    };
    if (topoMock == "fullmesh") {
        addFullmesh1DMainPath(8U);
    } else if (topoMock == "clos") { // 放行面: 纯CLOS
        mockValues.emplace_back("l0InstTypeSet", 1ULL << COMM_TOPO_CLOS);
        mockValues.emplace_back("l0CoverTypeSet", 1ULL << COMM_TOPO_CLOS);
        mockValues.emplace_back("level0Topo", static_cast<uint64_t>(Mc2Hcom::Mc2Level0Topo::CLOS));
    } else if (topoMock == "multilevel") { // 放行面: 跨机多层
        addFullmesh1DMainPath(8U, 2U);
    } else if (topoMock == "queryfail") { // 拦截面①: 组网查询失败
        addFullmesh1DMainPath(8U, 1U, static_cast<uint64_t>(HCCL_E_PARA));
    } else if (topoMock == "ranksize") { // 拦截面②(防御面): 超rank上限(>16)
        addFullmesh1DMainPath(32U);
    }
    // "default": 保持默认混联形态(放行面)
}

TEST_P(GroupedMatMulAlltoAllvArch35TilingTest, ShapeSize)
{
    auto testParam = GetParam();
    Mc2ErrorCodeUT::ExcelErrorReportScope errors;
    struct GroupedMatMulAlltoAllvCompileInfo {};
    GroupedMatMulAlltoAllvCompileInfo compileInfo;
    std::string socVersion = testParam.socVersion;
    uint64_t coreNum = 20;
    uint64_t ubSize = 196608;
    uint64_t tilingData = 8192;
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

    // The routed 256 x 256 FP32 accumulator needs 256 KiB of L0C.
    const char* socInfo = R"({"hardware_info":{"CORE_NUM":20,"cube_core_cnt":20,"vector_core_cnt":40,
        "UB_SIZE":196608,"L1_SIZE":524288,"L0A_SIZE":65536,"L0B_SIZE":65536,
        "L0C_SIZE":262144,"L2_SIZE":33554432,"BT_SIZE":0}})";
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
        &compileInfo, socVersion, coreNum, ubSize, tilingData, socInfo);
    if (testParam.omitCommMode) {
        tilingContextPara.attrs_.pop_back();
    }
    // attrs_ is already RuntimeAttrs storage: removing its last entry simulates
    // a missing materialized default slot, not legal omission at the public IR.
    (void)ErrorManager::GetInstance().GetRawErrorMessages();
    Mc2Hcom::MockValues hcomTopologyMockValues{
        {"rankNum", testParam.status == ge::GRAPH_FAILED ? 8U : tilingParams.epWorldSize}};
    ApplyCcuTopoMock(hcomTopologyMockValues, socVersion, testParam.commMode, testParam.topoMock);
    if (testParam.status == ge::GRAPH_FAILED) {
        Mc2ExecuteTestCase(tilingContextPara, hcomTopologyMockValues);
    } else {
        Mc2ExecuteTestCase(tilingContextPara, hcomTopologyMockValues, ge::GRAPH_SUCCESS,
                           testParam.expectTilingKey | 16UL);
    }
    if (testParam.testName == "Test_a5_ccu_256mb_blocked") {
        // e=4, N1=4096: 单专家批单peer 32769行 * 8192B = 268443648B, 超过256MB(逐peer拦截);
        // 期望值与tiling侧同用 GMM_A2AV_CCU_SINGLE_COMM_BYTES_LIMIT 拼接, 保证两侧文案同源
        const uint64_t peerBytes = 32769UL * 8192UL; // 单peer单轮发送/接收字节数
        const uint64_t singleCommBytesLimit = Mc2Tiling::GMM_A2AV_CCU_SINGLE_COMM_BYTES_LIMIT;
        const std::string expectValues =
            "maxPeerSendBytes=" + std::to_string(peerBytes) + ", maxPeerRecvBytes=" + std::to_string(peerBytes) +
            " (limit " + std::to_string(singleCommBytesLimit) +
            " bytes = " + std::to_string(singleCommBytesLimit / (1024UL * 1024UL)) + "MB), N1=4096";
        Mc2ErrorCodeUT::ExpectExcelFormalError("EZ0027", "send_counts, recv_counts", expectValues.c_str());
    }
    if (testParam.testName == "Test_a5_ccu_8round_split" || testParam.testName == "Test_a5_ccu_256mb_boundary_exact") {
        // CCU: CeilDiv(32, 8) = 4专家/批共8轮; 二次执行解析tilingData锁定分批, 防撤掉切分逻辑后伪通过
        // (Mc2ExecuteTestCase 内部已 Reset mocker, 二次执行前需重新注入组网 mock)
        Mc2Hcom::MC2HcomTopologyMocker::GetInstance().SetValues(hcomTopologyMockValues);
        TilingInfo tilingInfo;
        const bool tilingOk = ExecuteTiling(tilingContextPara, tilingInfo);
        Mc2Hcom::MC2HcomTopologyMocker::GetInstance().Reset();
        ASSERT_TRUE(tilingOk);
        const auto* tilingData = reinterpret_cast<const QuantGmmA2avTilingData*>(tilingInfo.tilingData.get());
        EXPECT_EQ(tilingData->taskTilingInfo.expertNum, 4U);
        EXPECT_EQ(tilingData->taskTilingInfo.mainLoopExpertNum, 4U);
        EXPECT_EQ(tilingData->taskTilingInfo.tailLoopExpertNum, 0U);
        EXPECT_EQ(tilingData->taskTilingInfo.totalLoopCount, 8U);
        // 64 groups: three 512-byte tables and an 8-byte shared slot, rounded to 2048 bytes.
        EXPECT_EQ(tilingData->workspaceInfo.wsGmmComputeWorkspaceSize, 2048U);
    }
    (void)ErrorManager::GetInstance().GetRawErrorMessages();
    // 960dt+ccu 正向(含纯CLOS/多层/混联组网放开后的放行用例): 断言生效算法名被强制为 sole[mesh](经
    // Mc2CcTilingConfig 写入 tilingData 的 algConfig, 覆盖 legacy 默认名 AlltoAll=level0:fullmesh;level1:pairwise)
    if (testParam.status == ge::GRAPH_SUCCESS) {
        // Mc2ExecuteTestCase 内部已 Reset mocker, 断言用的二次执行前需重新注入组网 mock
        Mc2Hcom::MC2HcomTopologyMocker::GetInstance().SetValues(hcomTopologyMockValues);
        TilingInfo tilingInfo;
        const bool tilingOk = ExecuteTiling(tilingContextPara, tilingInfo);
        Mc2Hcom::MC2HcomTopologyMocker::GetInstance().Reset();
        ASSERT_TRUE(tilingOk);
        ASSERT_EQ(tilingInfo.tilingDataSize, sizeof(Apace::GroupedMatmulAlltoAllvTilingData));
        const auto* data =
            reinterpret_cast<const Apace::GroupedMatmulAlltoAllvTilingData*>(tilingInfo.tilingData.get());
        EXPECT_GT(data->legacyTiling.taskTilingInfo.aicCoreNum, 0UL);
        const uint32_t maxBatches = testParam.commMode == "ccu" ? 8U : 4U;
        const auto expertsPerBatch = (tilingParams.e + maxBatches - 1) / maxBatches;
        EXPECT_EQ(data->legacyTiling.taskTilingInfo.expertNum, expertsPerBatch);
        const auto expectedBatchCount = (tilingParams.e + expertsPerBatch - 1) / expertsPerBatch;
        EXPECT_EQ(data->legacyTiling.taskTilingInfo.totalLoopCount, expectedBatchCount);
        EXPECT_EQ(data->apaceGmmTiling.n, tilingParams.N1);
        EXPECT_EQ(data->apaceGmmTiling.k, tilingParams.H1);
        EXPECT_EQ(data->apaceSharedGmmTiling.m, tilingParams.BS);
        EXPECT_EQ(data->apaceSharedGmmTiling.n, tilingParams.N2);
        EXPECT_EQ(data->apaceGmmTiling.usedCoreNum, data->legacyTiling.taskTilingInfo.aicCoreNum);
        EXPECT_EQ(data->apaceGmmTiling.groupNum,
                  data->legacyTiling.taskTilingInfo.expertNum * tilingParams.epWorldSize);
        EXPECT_EQ(data->apaceSharedGmmTiling.groupNum, 1U);
        EXPECT_GT(data->apaceGmmTiling.kAL1, 0U);
        EXPECT_GT(data->apaceGmmTiling.kBL1, 0U);
        EXPECT_EQ(data->apaceGmmTiling.scaleKL1, 0U);
        EXPECT_GT(data->apaceSharedGmmTiling.usedCoreNum, 0U);
        EXPECT_LE(data->apaceSharedGmmTiling.usedCoreNum, data->legacyTiling.taskTilingInfo.aicCoreNum);
        // This checks only the value range of the serialized host tiling hint.
        EXPECT_LE(data->apaceGmmTiling.weightNoL2Cache, 1U);
        uint64_t maxExpertTokens = 0;
        for (uint64_t expert = 0; expert < tilingParams.e; ++expert) {
            uint64_t tokens = 0;
            for (uint64_t rank = 0; rank < tilingParams.epWorldSize; ++rank) {
                tokens += static_cast<uint64_t>(tilingParams.sendCounts[rank * tilingParams.e + expert]);
            }
            maxExpertTokens = std::max(maxExpertTokens, tokens);
        }
        EXPECT_EQ(data->apaceGmmTiling.m, std::max<uint64_t>(maxExpertTokens, 1));
        const auto& workspace = data->legacyTiling.workspaceInfo;
        const uint64_t groups = data->legacyTiling.taskTilingInfo.e * tilingParams.epWorldSize;
        const uint64_t tableEntries =
            (groups * Apace::GMM_A2AV_ROUTED_GROUP_TABLE_COUNT) + Apace::GMM_A2AV_SHARED_GROUP_LIST_ENTRIES;
        constexpr uint64_t alignmentBytes = 512U;
        const uint64_t tableBytes = tableEntries * sizeof(uint64_t);
        EXPECT_EQ(workspace.wsGmmComputeWorkspaceSize,
                  ((tableBytes + alignmentBytes - 1) / alignmentBytes) * alignmentBytes);
        EXPECT_EQ(workspace.wsSharedGmmComputeWorkspaceSize, 0UL);
        EXPECT_EQ(workspace.wsGmmOutputSize, (tilingParams.A * tilingParams.N1 * 2 + 511) / 512 * 512);
        if ((socVersion == "Ascend960DT" || socVersion == "Ascend960PR") && testParam.commMode == "ccu") {
            const std::string rawTiling(reinterpret_cast<const char*>(tilingInfo.tilingData.get()),
                                        tilingInfo.tilingDataSize);
            EXPECT_NE(rawTiling.find("sole[mesh]"), std::string::npos)
                << "960dt+ccu effective algConfig should be forced to sole[mesh]";
        }
    }
}

static TestParam g_testParams[] = {
    {"Test_a5_bf16_transpose",
     {},
     {},
     {},
     ge::GRAPH_SUCCESS,
     false,
     "Ascend950",
     "ai_cpu",
     "default",
     15UL,
     ge::DT_BF16,
     true,
     true},
    {"Test_a6_bf16_transpose",
     {},
     {},
     {},
     ge::GRAPH_SUCCESS,
     false,
     "Ascend960DT",
     "ai_cpu",
     "default",
     15UL,
     ge::DT_BF16,
     true,
     true},
    {"Test_a5_route_transpose",
     {},
     {},
     {},
     ge::GRAPH_SUCCESS,
     false,
     "Ascend950",
     "ai_cpu",
     "default",
     11UL,
     ge::DT_FLOAT16,
     true,
     false},
    {"Test_a6_shared_transpose",
     {},
     {},
     {},
     ge::GRAPH_SUCCESS,
     false,
     "Ascend960DT",
     "ai_cpu",
     "default",
     13UL,
     ge::DT_FLOAT16,
     false,
     true},
    {"Test_a5_aicpu_apace", {}, {}, {}, ge::GRAPH_SUCCESS, false, "Ascend950"},
    // A5 validates commMode in SetHcclTiling, before the final key conversion.
    {"Test_a5_missing_comm_mode_rejected", {}, {}, {}, ge::GRAPH_FAILED, true, "Ascend950"},
    // A5: invalid commMode rejected in GetAndConvertCommMode
    {"Test_a5_invalid_comm_mode_aiv", {}, {}, {}, ge::GRAPH_FAILED, false, "Ascend950", "aiv"},
    // A5: expert-per-rank out of (0, 33)
    {"Test_a5_invalid_ep_zero",
     {{"e", "0"}},
     {{"sendCounts", std::vector<int64_t>{}}, {"recvCounts", std::vector<int64_t>{}}},
     {},
     ge::GRAPH_FAILED,
     false,
     "Ascend950"},
    {"Test_a5_invalid_ep_too_large",
     {{"e", "40"}},
     {{"sendCounts", std::vector<int64_t>(320, 1)}, {"recvCounts", std::vector<int64_t>(320, 1)}},
     {},
     ge::GRAPH_FAILED,
     false,
     "Ascend950"},
    {"Test_a5_aicpu_topk8", {{"BS", "512"}}, {}, {}, ge::GRAPH_SUCCESS, false, "Ascend950"},
    {"Test_a5_aicpu_topk9",
     {{"BS", "512"}, {"BSK", "4608"}},
     {{"recvCounts", std::vector<int64_t>(32, 144)}},
     {},
     ge::GRAPH_FAILED,
     false,
     "Ascend950"},
    // A5 CCU: 通信域校验对非960dt零干预, 默认算法配置, key=1(有共享专家/无转置/CCU)
    {"Test_a5_ccu", {}, {}, {}, ge::GRAPH_SUCCESS, false, "Ascend950", "ccu", "default", 1UL},
    {"Test_a5_aicpu_4round_split",
     {{"A", "163840"}, {"BSK", "163840"}, {"BS", "81920"}, {"e", "32"}, {"epWorldSize", "2"}},
     {{"sendCounts", std::vector<int64_t>(64, 2560)}, {"recvCounts", std::vector<int64_t>(64, 2560)}},
     {},
     ge::GRAPH_SUCCESS,
     false,
     "Ascend950",
     "ai_cpu"},
    // A5 CCU 256MB拦截: e=32按CeilDiv(32,8)均分为4专家/批共8轮, 每轮单peer 80MB、总量1.25GB放行
    {"Test_a5_ccu_8round_split",
     {{"A", "163840"}, {"BSK", "163840"}, {"BS", "81920"}, {"e", "32"}, {"epWorldSize", "2"}},
     {{"sendCounts", std::vector<int64_t>(64, 2560)}, {"recvCounts", std::vector<int64_t>(64, 2560)}},
     {},
     ge::GRAPH_SUCCESS,
     false,
     "Ascend950",
     "ccu",
     "default",
     1UL},
    // A5 CCU 256MB边界: e=32按4专家/批, 单peer单轮恰为268435456B(4专家×4096行×16384B), <=闭区间放行
    {"Test_a5_ccu_256mb_boundary_exact",
     {{"A", "262144"},
      {"BSK", "262144"},
      {"BS", "131072"},
      {"e", "32"},
      {"epWorldSize", "2"},
      {"N1", "8192"},
      {"yDim1", "8192"}},
     {{"sendCounts", std::vector<int64_t>(64, 4096)}, {"recvCounts", std::vector<int64_t>(64, 4096)}},
     {},
     ge::GRAPH_SUCCESS,
     false,
     "Ascend950",
     "ccu",
     "default",
     1UL},
    // A5 CCU 256MB拦截: e=4按CeilDiv(4,8)切单专家/批共4轮, 单peer单轮32769行*8192B=268443648B超256MB, 逐peer报错拦截
    {"Test_a5_ccu_256mb_blocked",
     {{"A", "1048608"}, {"BSK", "1048608"}, {"BS", "524304"}, {"epWorldSize", "8"}},
     {{"sendCounts", std::vector<int64_t>(32, 32769)}, {"recvCounts", std::vector<int64_t>(32, 32769)}},
     {},
     ge::GRAPH_FAILED,
     false,
     "Ascend950",
     "ccu",
     "default"},
    // A6(960dt) ai_cpu: 与A5行为一致, key=9
    {"Test_a6_aicpu_apace", {}, {}, {}, ge::GRAPH_SUCCESS, false, "Ascend960DT", "ai_cpu", "default", 9UL},
    // A6 ccu 组网形态已放开(均放行并强制sole[mesh], key=1): 单层纯fullmesh 1D/默认混联/纯CLOS/跨机多层
    {"Test_a6_ccu_fullmesh", {}, {}, {}, ge::GRAPH_SUCCESS, false, "Ascend960DT", "ccu", "fullmesh", 1UL},
    {"Test_a6_ccu_meshclos_pass", {}, {}, {}, ge::GRAPH_SUCCESS, false, "Ascend960DT", "ccu", "default", 1UL},
    {"Test_a6_ccu_clos_pass", {}, {}, {}, ge::GRAPH_SUCCESS, false, "Ascend960DT", "ccu", "clos", 1UL},
    {"Test_a6_ccu_multilevel_pass", {}, {}, {}, ge::GRAPH_SUCCESS, false, "Ascend960DT", "ccu", "multilevel", 1UL},
    // A6 ccu 拦截面: 组网查询失败/超rank上限(>16)
    {"Test_a6_ccu_queryfail_blocked", {}, {}, {}, ge::GRAPH_FAILED, false, "Ascend960DT", "ccu", "queryfail"},
    {"Test_a6_ccu_ranksize_blocked", {}, {}, {}, ge::GRAPH_FAILED, false, "Ascend960DT", "ccu", "ranksize"},
    // A6(960pr) 镜像 960dt: ai_cpu 与 A5 行为一致, key=9
    {"Test_a6pr_aicpu_unchanged", {}, {}, {}, ge::GRAPH_SUCCESS, false, "Ascend960PR", "ai_cpu", "default", 9UL},
    // A6(960pr) ccu 镜像 960dt: 组网形态已放开(均放行并强制sole[mesh], key=1)
    {"Test_a6pr_ccu_fullmesh", {}, {}, {}, ge::GRAPH_SUCCESS, false, "Ascend960PR", "ccu", "fullmesh", 1UL},
    {"Test_a6pr_ccu_meshclos_pass", {}, {}, {}, ge::GRAPH_SUCCESS, false, "Ascend960PR", "ccu", "default", 1UL},
    {"Test_a6pr_ccu_clos_pass", {}, {}, {}, ge::GRAPH_SUCCESS, false, "Ascend960PR", "ccu", "clos", 1UL},
    {"Test_a6pr_ccu_multilevel_pass", {}, {}, {}, ge::GRAPH_SUCCESS, false, "Ascend960PR", "ccu", "multilevel", 1UL},
    // A6(960pr) ccu 拦截面镜像: 组网查询失败/超rank上限(>16)
    {"Test_a6pr_ccu_queryfail_blocked", {}, {}, {}, ge::GRAPH_FAILED, false, "Ascend960PR", "ccu", "queryfail"},
    {"Test_a6pr_ccu_ranksize_blocked", {}, {}, {}, ge::GRAPH_FAILED, false, "Ascend960PR", "ccu", "ranksize"},
};

INSTANTIATE_TEST_SUITE_P(GroupedMatMulAlltoAllv, GroupedMatMulAlltoAllvArch35TilingTest,
                         testing::ValuesIn(g_testParams),
                         [](const testing::TestParamInfo<GroupedMatMulAlltoAllvArch35TilingTest::ParamType>& info) {
                             return info.param.testName;
                         });

} // namespace GroupedMatMulAlltoAllvA5UT
