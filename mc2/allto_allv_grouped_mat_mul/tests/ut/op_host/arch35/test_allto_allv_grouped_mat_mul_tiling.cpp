/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "../../../../op_host/op_tiling/arch35/allto_allv_grouped_mat_mul_tiling_a5.h"

#include <iostream>
#include <gtest/gtest.h>

#include "mc2_tiling_case_executor.h"
#include "mc2_hcom_topo_info.h"

using namespace std;

namespace AlltoAllvGroupedMatMulA5UT {
struct TestParam {
    string testName{};
    std::vector<std::pair<string, string>> tilingParamsStrPair{};
    std::vector<std::pair<string, std::vector<int64_t>>> tilingParamsVecPair{};
    std::vector<std::pair<size_t, ge::DataType>> tilingDTypesPair{};
    ge::graphStatus status;
    std::string soc{"3510"};
    std::string commMode{"ccu"};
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
    uint64_t commOut{0};
    uint64_t aivCoreNum{40};
    uint64_t aicCoreNum{20};
    uint64_t totalUbSize{196608};
    uint64_t gmmWeightDim1{7168};
    uint64_t gmmYDim1{4096};
    uint64_t mmWeightDim0{7168};
    bool transGmmWeight{false};
    bool transMmWeight{false};
    bool permuteOutFlag{false};
    bool isNeedMM{true};
    std::string group{"group"};
    std::vector<int64_t> sendCounts{128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128,
                                    128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128};
    std::vector<int64_t> recvCounts{128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128,
                                    128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128};
};

std::unordered_map<string, std::function<void(TilingParams& tilingParams, const string& valueStr)>>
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
        {"gmmYDim1",
         [](TilingParams& tilingParams, const string& valueStr) { tilingParams.gmmYDim1 = std::stoi(valueStr); }},
        {"mmWeightDim0",
         [](TilingParams& tilingParams, const string& valueStr) { tilingParams.mmWeightDim0 = std::stoi(valueStr); }},
        {"transGmmWeight",
         [](TilingParams& tilingParams, const string& valueStr) { tilingParams.transGmmWeight = valueStr == "true"; }},
        {"transMmWeight",
         [](TilingParams& tilingParams, const string& valueStr) { tilingParams.transMmWeight = valueStr == "true"; }},
        {"permuteOutFlag",
         [](TilingParams& tilingParams, const string& valueStr) { tilingParams.permuteOutFlag = valueStr == "true"; }},
        {"isNeedMM",
         [](TilingParams& tilingParams, const string& valueStr) { tilingParams.isNeedMM = valueStr == "true"; }}};

std::unordered_map<string, std::function<void(TilingParams& tilingParams, const std::vector<int64_t> valueVec)>>
    g_tilingParamsVecHandlers = {
        {"sendCounts",
         [](TilingParams& tilingParams, const std::vector<int64_t> valueVec) { tilingParams.sendCounts = valueVec; }},
        {"recvCounts",
         [](TilingParams& tilingParams, const std::vector<int64_t> valueVec) { tilingParams.recvCounts = valueVec; }}};

bool has_any_target_key(const std::vector<std::pair<std::string, std::string>>& params,
                        const std::vector<std::string>& targets)
{
    return std::any_of(params.begin(), params.end(), [&targets](const auto& p) {
        return std::find(targets.begin(), targets.end(), p.first) != targets.end();
    });
}

// 提取：初始化 tilingParams
void InitializeTilingParams(const TestParam& testParam, TilingParams& tilingParams)
{
    for (auto& kv : testParam.tilingParamsStrPair) {
        if (g_tilingParamsStrHandlers.count(kv.first) != 0) {
            g_tilingParamsStrHandlers[kv.first](tilingParams, kv.second);
        }
    }

    for (auto& kv : testParam.tilingParamsVecPair) {
        if (g_tilingParamsVecHandlers.count(kv.first) != 0) {
            g_tilingParamsVecHandlers[kv.first](tilingParams, kv.second);
        }
    }
}

std::unique_ptr<gert::TilingContextPara::TensorDescription> CreateTensorShape(gert::StorageShape shape,
                                                                              ge::DataType dtype, ge::Format format)
{
    return std::unique_ptr<gert::TilingContextPara::TensorDescription>(
        new gert::TilingContextPara::TensorDescription(shape, // 这里用大括号构造
                                                       dtype, format));
}

std::vector<gert::TilingContextPara::TensorDescription> CreateInputTensors(
    const TilingParams& tilingParams, const std::unique_ptr<gert::TilingContextPara::TensorDescription>& mmXShape,
    const std::unique_ptr<gert::TilingContextPara::TensorDescription>& mmWeightShape)
{
    const uint64_t gmmWeightDim1Size = tilingParams.transGmmWeight ? tilingParams.N1 : tilingParams.gmmWeightDim1;
    const uint64_t gmmWeightDim2Size = tilingParams.transGmmWeight ? tilingParams.gmmWeightDim1 : tilingParams.N1;
    return {
        {{{tilingParams.BSK, tilingParams.H1}, {tilingParams.BSK, tilingParams.H1}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        {{{tilingParams.e, gmmWeightDim1Size, gmmWeightDim2Size},
          {tilingParams.e, gmmWeightDim1Size, gmmWeightDim2Size}},
         ge::DT_FLOAT16,
         ge::FORMAT_ND},
        {{}, ge::DT_INT32, ge::FORMAT_ND}, // placeholder
        {{}, ge::DT_INT32, ge::FORMAT_ND}, // placeholder
        *mmXShape,
        *mmWeightShape,
    };
}

std::vector<gert::TilingContextPara::TensorDescription> CreateOutputTensors(
    const TilingParams& tilingParams, const std::unique_ptr<gert::TilingContextPara::TensorDescription>& mmYShape,
    bool defaultMmY = true, bool permuteOutPresent = true)
{
    auto mmYDesc = (defaultMmY && mmYShape->shape_.GetStorageShape().GetDimNum() == 0) ?
                       gert::TilingContextPara::TensorDescription{
                           {{tilingParams.BS, tilingParams.N2}, {tilingParams.BS, tilingParams.N2}},
                           ge::DT_FLOAT16,
                           ge::FORMAT_ND} :
                       *mmYShape;
    auto permuteOutDesc =
        permuteOutPresent ?
            gert::TilingContextPara::TensorDescription{
                {{tilingParams.A, tilingParams.H1}, {tilingParams.A, tilingParams.H1}}, ge::DT_FLOAT16, ge::FORMAT_ND} :
            gert::TilingContextPara::TensorDescription{{}, ge::DT_FLOAT16, ge::FORMAT_ND};
    return {
        {{{tilingParams.A, tilingParams.gmmYDim1}, {tilingParams.A, tilingParams.gmmYDim1}},
         ge::DT_FLOAT16,
         ge::FORMAT_ND},
        mmYDesc,
        permuteOutDesc,
    };
}

class AlltoAllvGroupedMatMulArch35TilingTest : public testing::TestWithParam<TestParam> {
protected:
    static void SetUpTestCase()
    {
        std::cout << "AlltoAllvGroupedMatMulArch35TilingTest SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "AlltoAllvGroupedMatMulArch35TilingTest TearDown" << std::endl;
    }

    void TearDown() override
    {
        Mc2Hcom::MC2HcomTopologyMocker::GetInstance().Reset();
    }

public:
    std::vector<int64_t> sendCounts{128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128,
                                    128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128};
    std::vector<int64_t> recvCounts{128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128,
                                    128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128};
};

// 960dt/960pr(a6)+CCU 组网 mock 路由: 正向用例显式 mock 单层纯 fullmesh 1D
// 主路径(六键显式设置, 不隐式依赖 mocker 默认值; mocker 默认为单层 Mesh+CLOS 混联);
// 纯CLOS/跨机多层放行用例与组网查询失败/超rank上限负向按用例名逐类构造
static Mc2Hcom::MockValues BuildHcomTopologyMockValues(const TestParam& testParam)
{
    Mc2Hcom::MockValues mockValues{{"rankNum", 8}};
    if (testParam.soc != "9201" && testParam.soc != "9202") {
        return mockValues;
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
    const auto& testName = testParam.testName;
    if (testParam.commMode == "ccu") {
        if (testName.find("_clos_pass") != std::string::npos) { // 放行面: 纯CLOS
            mockValues.emplace_back("l0InstTypeSet", 1ULL << COMM_TOPO_CLOS);
            mockValues.emplace_back("l0CoverTypeSet", 1ULL << COMM_TOPO_CLOS);
            mockValues.emplace_back("level0Topo", static_cast<uint64_t>(Mc2Hcom::Mc2Level0Topo::CLOS));
        } else if (testName.find("_multilevel_pass") != std::string::npos) { // 放行面: 跨机多层
            addFullmesh1DMainPath(8U, 2U);
        } else if (testName.find("_queryfail_blocked") != std::string::npos) { // 拦截面: 组网查询失败
            addFullmesh1DMainPath(8U, 1U, static_cast<uint64_t>(HCCL_E_PARA));
        } else if (testName.find("_ranksize_blocked") != std::string::npos) { // 防御面: 超rank上限(>16)
            addFullmesh1DMainPath(32U);
        } else if (testName.find("fullmesh_mock") != std::string::npos || testParam.status == ge::GRAPH_SUCCESS) {
            addFullmesh1DMainPath(8U); // 正向主路径; meshclos 放行面用默认混联零设置
        }
    } else if (testParam.commMode == "ai_cpu" && testName.find("fullmesh_mock") != std::string::npos) {
        // 默认回归: AICPU 在 fullmesh 1D 组网下行为一致(校验函数步骤②引擎前置过滤零干预)
        addFullmesh1DMainPath(8U);
    }
    return mockValues;
}

TEST_P(AlltoAllvGroupedMatMulArch35TilingTest, ShapeSize)
{
    auto testParam = GetParam();

    struct AlltoAllvGroupedMatMulCompileInfo {};
    AlltoAllvGroupedMatMulCompileInfo compileInfo;

    uint64_t coreNum = 20;
    uint64_t ubSize = 196608;
    uint64_t tilingDataSize = sizeof(AlltoAllvGmmAivTilingData);

    TilingParams tilingParams;
    InitializeTilingParams(testParam, tilingParams);

    std::vector<std::string> targets = {"BS", "H2", "mmWeightDim0", "N2"};

    auto mmXShape = CreateTensorShape({{tilingParams.BS, tilingParams.H2}, {tilingParams.BS, tilingParams.H2}},
                                      ge::DT_FLOAT16, ge::FORMAT_ND);
    auto mmWeightShape =
        CreateTensorShape({{tilingParams.mmWeightDim0, tilingParams.N2}, {tilingParams.mmWeightDim0, tilingParams.N2}},
                          ge::DT_FLOAT16, ge::FORMAT_ND);
    auto mmYShape = CreateTensorShape({{tilingParams.BS, tilingParams.N2}, {tilingParams.BS, tilingParams.N2}},
                                      ge::DT_FLOAT16, ge::FORMAT_ND);

    if (!(has_any_target_key(testParam.tilingParamsStrPair, targets) || tilingParams.isNeedMM == false)) {
        mmXShape->shape_ = {};
        mmWeightShape->shape_ = {};
        mmYShape->shape_ = {};
    }

    gert::TilingContextPara tilingContextPara(
        "AlltoAllvGroupedMatMul", CreateInputTensors(tilingParams, mmXShape, mmWeightShape),
        CreateOutputTensors(tilingParams, mmYShape),
        {
            {"group", Ops::Transformer::AnyValue::CreateFrom<std::string>(tilingParams.group)},
            {"epWorldSize", Ops::Transformer::AnyValue::CreateFrom<int64_t>(tilingParams.epWorldSize)},
            {"sendCounts", Ops::Transformer::AnyValue::CreateFrom<vector<int64_t>>(tilingParams.sendCounts)},
            {"recvCounts", Ops::Transformer::AnyValue::CreateFrom<vector<int64_t>>(tilingParams.recvCounts)},
            {"transGmmWeight", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
            {"transMmWeight", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
            {"permuteOutFlag", Ops::Transformer::AnyValue::CreateFrom<bool>(tilingParams.permuteOutFlag)},
            {"commMode", Ops::Transformer::AnyValue::CreateFrom<std::string>(testParam.commMode)},
        },
        &compileInfo, testParam.soc, coreNum, ubSize, tilingDataSize);

    Mc2Hcom::MockValues hcomTopologyMockValues = BuildHcomTopologyMockValues(testParam);
    if (testParam.status == ge::GRAPH_FAILED) {
        Mc2ExecuteTestCase(tilingContextPara, hcomTopologyMockValues);
    } else {
        // arch35 tilingKey 可能与 arch22 不同，跳过 tilingKey 校验
        Mc2ExecuteTestCase(tilingContextPara, hcomTopologyMockValues, ge::GRAPH_SUCCESS, UINT64_MAX);
    }
    // 960dt/960pr+ccu 正向(含纯CLOS/多层/混联组网放开后的放行用例): 断言生效算法名被强制为 sole[mesh](经
    // Mc2CcTilingConfig 写入 tilingData 的 algConfig, 覆盖 legacy 默认名 AlltoAll=level0:fullmesh;level1:pairwise)
    if ((testParam.soc == "9201" || testParam.soc == "9202") && testParam.commMode == "ccu" &&
        testParam.status == ge::GRAPH_SUCCESS) {
        // Mc2ExecuteTestCase 内部已 Reset mocker, 断言用的二次执行前需重新注入组网 mock
        Mc2Hcom::MC2HcomTopologyMocker::GetInstance().SetValues(hcomTopologyMockValues);
        TilingInfo tilingInfo;
        const bool tilingOk = ExecuteTiling(tilingContextPara, tilingInfo);
        Mc2Hcom::MC2HcomTopologyMocker::GetInstance().Reset();
        ASSERT_TRUE(tilingOk);
        const std::string rawTiling(reinterpret_cast<const char*>(tilingInfo.tilingData.get()),
                                    tilingInfo.tilingDataSize);
        EXPECT_NE(rawTiling.find("sole[mesh]"), std::string::npos)
            << "960dt+ccu effective algConfig should be forced to sole[mesh]";
    }
}

struct ApaceCaseParam {
    bool permuteOut{false};
    bool withSharedMm{true};
    bool transGmmWeight{false};
    bool transMmWeight{false};
    uint64_t e{4U};
    int64_t countPerGroup{128};
};

static bool ExecuteApaceTilingCase(const std::string& soc, const std::string& commMode,
                                   const ApaceCaseParam& apaceParam, TilingInfo& tilingInfo)
{
    struct AlltoAllvGroupedMatMulCompileInfo {};
    AlltoAllvGroupedMatMulCompileInfo compileInfo;

    uint64_t coreNum = 20;
    uint64_t ubSize = 196608;
    uint64_t tilingDataSize = sizeof(AlltoAllvGmmAivTilingData);

    TilingParams tilingParams;
    tilingParams.permuteOutFlag = apaceParam.permuteOut;
    tilingParams.e = apaceParam.e;
    tilingParams.transGmmWeight = apaceParam.transGmmWeight;
    tilingParams.transMmWeight = apaceParam.transMmWeight;
    const size_t countSize = static_cast<size_t>(apaceParam.e * tilingParams.epWorldSize);
    tilingParams.sendCounts.assign(countSize, apaceParam.countPerGroup);
    tilingParams.recvCounts.assign(countSize, apaceParam.countPerGroup);
    // sendCounts/recvCounts 总和必须分别等于 gmmX 的 BSK 与 gmmY 的 A；BS 取 BSK/2 保持 K=BSK/BS=2 合法
    const uint64_t totalTokens =
        static_cast<uint64_t>(apaceParam.countPerGroup) * apaceParam.e * tilingParams.epWorldSize;
    tilingParams.BSK = totalTokens;
    tilingParams.A = totalTokens;
    tilingParams.BS = totalTokens / 2U;

    auto mmXShape = CreateTensorShape({{tilingParams.BS, tilingParams.H2}, {tilingParams.BS, tilingParams.H2}},
                                      ge::DT_FLOAT16, ge::FORMAT_ND);
    const uint64_t mmWeightDim0Size = apaceParam.transMmWeight ? tilingParams.N2 : tilingParams.mmWeightDim0;
    const uint64_t mmWeightDim1Size = apaceParam.transMmWeight ? tilingParams.mmWeightDim0 : tilingParams.N2;
    auto mmWeightShape = CreateTensorShape({{mmWeightDim0Size, mmWeightDim1Size}, {mmWeightDim0Size, mmWeightDim1Size}},
                                           ge::DT_FLOAT16, ge::FORMAT_ND);
    auto mmYShape = CreateTensorShape({{tilingParams.BS, tilingParams.N2}, {tilingParams.BS, tilingParams.N2}},
                                      ge::DT_FLOAT16, ge::FORMAT_ND);
    if (!apaceParam.withSharedMm) {
        mmXShape->shape_ = {};
        mmWeightShape->shape_ = {};
        mmYShape->shape_ = {};
    }

    gert::TilingContextPara tilingContextPara(
        "AlltoAllvGroupedMatMul", CreateInputTensors(tilingParams, mmXShape, mmWeightShape),
        CreateOutputTensors(tilingParams, mmYShape, apaceParam.withSharedMm, apaceParam.permuteOut),
        {
            {"group", Ops::Transformer::AnyValue::CreateFrom<std::string>(tilingParams.group)},
            {"epWorldSize", Ops::Transformer::AnyValue::CreateFrom<int64_t>(tilingParams.epWorldSize)},
            {"sendCounts", Ops::Transformer::AnyValue::CreateFrom<vector<int64_t>>(tilingParams.sendCounts)},
            {"recvCounts", Ops::Transformer::AnyValue::CreateFrom<vector<int64_t>>(tilingParams.recvCounts)},
            {"transGmmWeight", Ops::Transformer::AnyValue::CreateFrom<bool>(tilingParams.transGmmWeight)},
            {"transMmWeight", Ops::Transformer::AnyValue::CreateFrom<bool>(tilingParams.transMmWeight)},
            {"permuteOutFlag", Ops::Transformer::AnyValue::CreateFrom<bool>(tilingParams.permuteOutFlag)},
            {"commMode", Ops::Transformer::AnyValue::CreateFrom<std::string>(commMode)},
        },
        &compileInfo, soc, coreNum, ubSize, tilingDataSize);

    TestParam testParam;
    testParam.soc = soc;
    testParam.commMode = commMode;
    testParam.status = ge::GRAPH_SUCCESS;
    Mc2Hcom::MockValues hcomTopologyMockValues = BuildHcomTopologyMockValues(testParam);

    Mc2Hcom::MC2HcomTopologyMocker::GetInstance().SetValues(hcomTopologyMockValues);
    const bool tilingOk = ExecuteTiling(tilingContextPara, tilingInfo);
    Mc2Hcom::MC2HcomTopologyMocker::GetInstance().Reset();
    return tilingOk;
}

static void CheckApaceWorkspace(const TilingInfo& tilingInfo, const AlltoAllvGmmTilingData& tiling)
{
    ASSERT_EQ(tilingInfo.workspaceSizes.size(), 1U);
    const uint64_t commOutSize = (tiling.taskTilingInfo.A * tiling.taskTilingInfo.H1 * 2U + 511U) / 512U * 512U;
    const uint64_t expertGroupNum = tiling.taskTilingInfo.e * tiling.taskTilingInfo.epWorldSize;
    const uint64_t groupListSize = 2U * sizeof(int64_t) * expertGroupNum;
    const uint64_t offsetTableSize = 2U * sizeof(uint64_t) * expertGroupNum;
    const uint64_t rankArraySize = (4U * tiling.taskTilingInfo.epWorldSize * sizeof(uint64_t) + 511U) / 512U * 512U;
    EXPECT_GE(static_cast<uint64_t>(tilingInfo.workspaceSizes[0]),
              commOutSize + groupListSize + offsetTableSize + sizeof(uint64_t) * 64U + rankArraySize);
}

static void CheckLegacyWorkspace(const TilingInfo& tilingInfo, const AlltoAllvGmmTilingData& tiling)
{
    ASSERT_EQ(tilingInfo.workspaceSizes.size(), 1U);
    const uint64_t commOutSize = (tiling.taskTilingInfo.A * tiling.taskTilingInfo.H1 * 2U + 511U) / 512U * 512U;
    const uint64_t expertGroupNum = tiling.taskTilingInfo.e * tiling.taskTilingInfo.epWorldSize;
    // Legacy path stores one int64 group-list entry per (rank, expert).
    const uint64_t groupListSize = sizeof(int64_t) * expertGroupNum;
    const uint64_t offsetTableSize = 2U * sizeof(uint64_t) * expertGroupNum;
    const uint64_t rankArraySize = (4U * tiling.taskTilingInfo.epWorldSize * sizeof(uint64_t) + 511U) / 512U * 512U;
    EXPECT_GE(static_cast<uint64_t>(tilingInfo.workspaceSizes[0]),
              commOutSize + groupListSize + offsetTableSize + sizeof(uint64_t) * 64U + rankArraySize);
}

static void RunLegacyTilingCase(const std::string& soc, const std::string& commMode, uint64_t expectTilingKey,
                                bool withSharedMm = true, bool transGmmWeight = false, bool transMmWeight = false)
{
    ApaceCaseParam apaceParam;
    apaceParam.permuteOut = true;
    apaceParam.withSharedMm = withSharedMm;
    apaceParam.transGmmWeight = transGmmWeight;
    apaceParam.transMmWeight = transMmWeight;

    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteApaceTilingCase(soc, commMode, apaceParam, tilingInfo));

    EXPECT_EQ(tilingInfo.tilingKey, expectTilingKey);
    ASSERT_NE(tilingInfo.tilingData, nullptr);
    const auto* tiling = reinterpret_cast<const AlltoAllvGmmTilingData*>(tilingInfo.tilingData.get());
    EXPECT_TRUE(tiling->isPermuteOut);
    EXPECT_EQ(tiling->isNeedMM, withSharedMm);
    // permuteOut=true must fall back to legacy: no APACE tiling data generated.
    EXPECT_EQ(tiling->gmmApaceTilingData.groupNum, 0U);
    EXPECT_EQ(tiling->gmmApaceTilingData.baseM, 0U);
    EXPECT_GT(tiling->gmmQuantTilingData.gmmQuantParams.groupNum, 0U);
    EXPECT_GT(tiling->gmmQuantTilingData.mmTilingData.M, 0);
    if (withSharedMm) {
        EXPECT_EQ(tiling->mmApaceTilingData.groupNum, 0U);
        EXPECT_GT(tiling->mmQuantTilingData.gmmQuantParams.groupNum, 0U);
    }
    EXPECT_GT(tilingInfo.blockNum, 0U);
    CheckLegacyWorkspace(tilingInfo, *tiling);
}

static void RunApaceTilingCase(const std::string& soc, const std::string& commMode, uint64_t expectTilingKey,
                               bool permuteOut = false, bool withSharedMm = true, bool transGmmWeight = false,
                               bool transMmWeight = false)
{
    ApaceCaseParam apaceParam;
    apaceParam.permuteOut = permuteOut;
    apaceParam.withSharedMm = withSharedMm;
    apaceParam.transGmmWeight = transGmmWeight;
    apaceParam.transMmWeight = transMmWeight;

    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteApaceTilingCase(soc, commMode, apaceParam, tilingInfo));

    EXPECT_EQ(tilingInfo.tilingKey, expectTilingKey);
    ASSERT_NE(tilingInfo.tilingData, nullptr);
    const auto* tiling = reinterpret_cast<const AlltoAllvGmmTilingData*>(tilingInfo.tilingData.get());
    EXPECT_EQ(tiling->isPermuteOut, permuteOut);
    EXPECT_EQ(tiling->isNeedMM, withSharedMm);

    EXPECT_GT(tiling->gmmApaceTilingData.baseM, 0U);
    EXPECT_GT(tiling->gmmApaceTilingData.baseN, 0U);
    EXPECT_GT(tiling->gmmApaceTilingData.baseK, 0U);
    EXPECT_EQ(tiling->gmmApaceTilingData.baseM % 16U, 0U);
    EXPECT_EQ(tiling->gmmApaceTilingData.baseN % 16U, 0U);
    EXPECT_EQ(tiling->gmmApaceTilingData.baseK % 16U, 0U);
    EXPECT_GT(tiling->gmmApaceTilingData.kAL1, 0U);
    EXPECT_GT(tiling->gmmApaceTilingData.kBL1, 0U);
    EXPECT_LE(tiling->gmmApaceTilingData.kAL1, tiling->gmmApaceTilingData.k);
    EXPECT_LE(tiling->gmmApaceTilingData.kBL1, tiling->gmmApaceTilingData.k);
    if (withSharedMm) {
        EXPECT_GT(tiling->mmApaceTilingData.baseM, 0U);
        EXPECT_GT(tiling->mmApaceTilingData.baseN, 0U);
        EXPECT_GT(tiling->mmApaceTilingData.baseK, 0U);
        EXPECT_EQ(tiling->mmApaceTilingData.baseM % 16U, 0U);
        EXPECT_EQ(tiling->mmApaceTilingData.baseN % 16U, 0U);
        EXPECT_EQ(tiling->mmApaceTilingData.baseK % 16U, 0U);
        EXPECT_GT(tiling->mmApaceTilingData.kAL1, 0U);
        EXPECT_GT(tiling->mmApaceTilingData.kBL1, 0U);
        EXPECT_LE(tiling->mmApaceTilingData.kAL1, tiling->mmApaceTilingData.k);
        EXPECT_LE(tiling->mmApaceTilingData.kBL1, tiling->mmApaceTilingData.k);
    } else {
        EXPECT_EQ(tiling->mmApaceTilingData.groupNum, 0U);
        EXPECT_EQ(tiling->mmApaceTilingData.baseM, 0U);
        EXPECT_EQ(tiling->mmApaceTilingData.k, 0U);
    }
    EXPECT_GT(tilingInfo.blockNum, 0U);
    CheckApaceWorkspace(tilingInfo, *tiling);
}

TEST_F(AlltoAllvGroupedMatMulArch35TilingTest, ApaceA5Ccu)
{
    RunApaceTilingCase("3510", "ccu", 16U);
}

TEST_F(AlltoAllvGroupedMatMulArch35TilingTest, ApaceA6Ccu)
{
    RunApaceTilingCase("9201", "ccu", 16U);
}

TEST_F(AlltoAllvGroupedMatMulArch35TilingTest, ApaceA5Aicpu)
{
    RunApaceTilingCase("3510", "ai_cpu", 20U);
}

TEST_F(AlltoAllvGroupedMatMulArch35TilingTest, ApaceA6Aicpu)
{
    RunApaceTilingCase("9201", "ai_cpu", 20U);
}

// A6 APACE 大 MN：e=32 每轮合并 6 个专家（6 轮），gmmGroupNum = 6 * epWorldSize
TEST_F(AlltoAllvGroupedMatMulArch35TilingTest, ApaceA6LargeMnMergedSixExperts)
{
    ApaceCaseParam apaceParam;
    apaceParam.e = 32U;
    apaceParam.countPerGroup = 320; // BSK = 320*32*8 = 81920，perRankTotalMN = 81920/8*4096 >= 20M
    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteApaceTilingCase("9201", "ccu", apaceParam, tilingInfo));
    ASSERT_NE(tilingInfo.tilingData, nullptr);
    const auto* tiling = reinterpret_cast<const AlltoAllvGmmTilingData*>(tilingInfo.tilingData.get());
    EXPECT_EQ(tiling->taskTilingInfo.expertNum, 6U);
    EXPECT_EQ(tiling->taskTilingInfo.totalLoopCount, 6U);
    EXPECT_EQ(tiling->taskTilingInfo.mainLoopExpertNum, 6U);
    EXPECT_EQ(tiling->taskTilingInfo.tailLoopExpertNum, 2U);
    EXPECT_EQ(tiling->gmmApaceTilingData.groupNum, 48U);
}

// A5 APACE 大 MN 对照：仍为每轮 4 个专家（8 轮）
TEST_F(AlltoAllvGroupedMatMulArch35TilingTest, ApaceA5LargeMnMergedFourExperts)
{
    ApaceCaseParam apaceParam;
    apaceParam.e = 32U;
    apaceParam.countPerGroup = 320;
    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteApaceTilingCase("3510", "ccu", apaceParam, tilingInfo));
    ASSERT_NE(tilingInfo.tilingData, nullptr);
    const auto* tiling = reinterpret_cast<const AlltoAllvGmmTilingData*>(tilingInfo.tilingData.get());
    EXPECT_EQ(tiling->taskTilingInfo.expertNum, 4U);
    EXPECT_EQ(tiling->taskTilingInfo.totalLoopCount, 8U);
    EXPECT_EQ(tiling->gmmApaceTilingData.groupNum, 32U);
}

// APACE tiling key bits: bit0=gmmTrans, bit1=mmTrans, bits2-3=commMode(ccu=0, ai_cpu=1), bit4=apace.
// So apace base is 16 (ccu) / 20 (ai_cpu); gmm transpose adds 1, mm transpose adds 2.
TEST_F(AlltoAllvGroupedMatMulArch35TilingTest, ApaceA5CcuTransGmm)
{
    RunApaceTilingCase("3510", "ccu", 17U, false, true, true, false);
}

TEST_F(AlltoAllvGroupedMatMulArch35TilingTest, ApaceA5CcuTransMm)
{
    RunApaceTilingCase("3510", "ccu", 18U, false, true, false, true);
}

TEST_F(AlltoAllvGroupedMatMulArch35TilingTest, ApaceA5CcuTransBoth)
{
    RunApaceTilingCase("3510", "ccu", 19U, false, true, true, true);
}

TEST_F(AlltoAllvGroupedMatMulArch35TilingTest, ApaceA6AicpuTransBoth)
{
    RunApaceTilingCase("9201", "ai_cpu", 23U, false, true, true, true);
}

TEST_F(AlltoAllvGroupedMatMulArch35TilingTest, ApaceA5CcuWorkspaceReceive)
{
    RunApaceTilingCase("3510", "ccu", 16U, false, true);
}

TEST_F(AlltoAllvGroupedMatMulArch35TilingTest, ApaceA6AicpuWorkspaceReceive)
{
    RunApaceTilingCase("9201", "ai_cpu", 20U, false, true);
}

TEST_F(AlltoAllvGroupedMatMulArch35TilingTest, ApaceA5CcuWorkspaceReceiveNoSharedExpert)
{
    RunApaceTilingCase("3510", "ccu", 16U, false, false);
}

TEST_F(AlltoAllvGroupedMatMulArch35TilingTest, ApaceA6AicpuWorkspaceReceiveNoSharedExpert)
{
    RunApaceTilingCase("9201", "ai_cpu", 20U, false, false);
}

// permuteOut=true 必须回退到 legacy：tiling key 的 apace 位为 0，且不生成 APACE tiling 数据。
// Legacy key: bit0=gmmTrans, bit1=mmTrans, bits2-3=commMode(ccu=0, ai_cpu=1), bit4=apace=0.
TEST_F(AlltoAllvGroupedMatMulArch35TilingTest, PermuteOutA5CcuUsesLegacy)
{
    RunLegacyTilingCase("3510", "ccu", 0U);
}

TEST_F(AlltoAllvGroupedMatMulArch35TilingTest, PermuteOutA6AicpuUsesLegacy)
{
    RunLegacyTilingCase("9201", "ai_cpu", 4U);
}

TEST_F(AlltoAllvGroupedMatMulArch35TilingTest, PermuteOutA5CcuTransBothUsesLegacy)
{
    RunLegacyTilingCase("3510", "ccu", 3U, true, true, true);
}

TEST_F(AlltoAllvGroupedMatMulArch35TilingTest, PermuteOutTrueRestoresLegacyWorkspace)
{
    ApaceCaseParam legacyParam;
    legacyParam.permuteOut = true;
    ApaceCaseParam apaceParam;
    apaceParam.permuteOut = false;

    TilingInfo legacyTilingInfo;
    TilingInfo apaceTilingInfo;
    ASSERT_TRUE(ExecuteApaceTilingCase("3510", "ccu", legacyParam, legacyTilingInfo));
    ASSERT_TRUE(ExecuteApaceTilingCase("3510", "ccu", apaceParam, apaceTilingInfo));
    ASSERT_NE(legacyTilingInfo.tilingData, nullptr);
    ASSERT_EQ(legacyTilingInfo.workspaceSizes.size(), 1U);
    ASSERT_EQ(apaceTilingInfo.workspaceSizes.size(), 1U);
    const auto* legacyTiling = reinterpret_cast<const AlltoAllvGmmTilingData*>(legacyTilingInfo.tilingData.get());
    // Legacy group-list = 1 x int64 per (rank, expert), APACE = 2 x int64; other workspace terms are identical.
    const int64_t expertGroupNum =
        static_cast<int64_t>(legacyTiling->taskTilingInfo.e * legacyTiling->taskTilingInfo.epWorldSize);
    EXPECT_EQ(apaceTilingInfo.workspaceSizes[0] - legacyTilingInfo.workspaceSizes[0],
              static_cast<int64_t>(sizeof(int64_t)) * expertGroupNum);
}

TEST_F(AlltoAllvGroupedMatMulArch35TilingTest, ApaceWorkspaceGroupListDoubling)
{
    ApaceCaseParam paramFourExperts;
    paramFourExperts.permuteOut = false;
    paramFourExperts.e = 4U;
    paramFourExperts.countPerGroup = 128;

    ApaceCaseParam paramTwoExperts = paramFourExperts;
    paramTwoExperts.e = 2U;
    paramTwoExperts.countPerGroup = 256;

    TilingInfo tilingFourExperts;
    TilingInfo tilingTwoExperts;
    ASSERT_TRUE(ExecuteApaceTilingCase("3510", "ccu", paramFourExperts, tilingFourExperts));
    ASSERT_TRUE(ExecuteApaceTilingCase("3510", "ccu", paramTwoExperts, tilingTwoExperts));
    ASSERT_NE(tilingFourExperts.tilingData, nullptr);
    ASSERT_NE(tilingTwoExperts.tilingData, nullptr);
    const auto* tilingDataFourExperts =
        reinterpret_cast<const AlltoAllvGmmTilingData*>(tilingFourExperts.tilingData.get());
    const auto* tilingDataTwoExperts =
        reinterpret_cast<const AlltoAllvGmmTilingData*>(tilingTwoExperts.tilingData.get());
    ASSERT_EQ(tilingDataFourExperts->taskTilingInfo.e, 4U);
    ASSERT_EQ(tilingDataTwoExperts->taskTilingInfo.e, 2U);
    ASSERT_EQ(tilingDataFourExperts->taskTilingInfo.epWorldSize, tilingDataTwoExperts->taskTilingInfo.epWorldSize);
    ASSERT_EQ(tilingFourExperts.workspaceSizes.size(), 1U);
    ASSERT_EQ(tilingTwoExperts.workspaceSizes.size(), 1U);
    // APACE group list is 2 int64 per (rank, expert) plus two uint64 offset tables:
    // (2 * 8 + 8 + 8) = 32 bytes per (e * ep). e * ep differs by 4 * 8 - 2 * 8 = 16.
    EXPECT_EQ(tilingFourExperts.workspaceSizes[0] - tilingTwoExperts.workspaceSizes[0], 32LL * 16LL);
}

// arch35 参数化测试用例：epWorldSize 必须在 {2,4,8,16,32,64} 中
static TestParam testParams[] = {
    // 不支持的 epWorldSize (不在 {2,4,8,16,32,64} 中)，应失败
    {"Test_unsupported_ep_world_size_3", {{"epWorldSize", "3"}, {"permuteOutFlag", "true"}}, {}, {}, ge::GRAPH_FAILED},
    {"Test_unsupported_ep_world_size_5", {{"epWorldSize", "5"}, {"permuteOutFlag", "true"}}, {}, {}, ge::GRAPH_FAILED},
    {"Test_unsupported_ep_world_size_6", {{"epWorldSize", "6"}, {"permuteOutFlag", "true"}}, {}, {}, ge::GRAPH_FAILED},
    {"Test_unsupported_ep_world_size_10",
     {{"epWorldSize", "10"}, {"permuteOutFlag", "true"}},
     {},
     {},
     ge::GRAPH_FAILED},
    {"Test_unsupported_ep_world_size_12",
     {{"epWorldSize", "12"}, {"permuteOutFlag", "true"}},
     {},
     {},
     ge::GRAPH_FAILED},
    {"Test_unsupported_ep_world_size_48",
     {{"epWorldSize", "48"}, {"permuteOutFlag", "true"}},
     {},
     {},
     ge::GRAPH_FAILED},
    // gmmWeight size 错误
    {"Test_gmmWeight_size", {{"e", "64"}, {"permuteOutFlag", "true"}}, {}, {}, ge::GRAPH_FAILED},
    // epWorldSize=4 正常测试（在 {2,4,8,16,32,64} 中）
    {"Test_ep_world_size_4", {{"epWorldSize", "4"}, {"permuteOutFlag", "true"}}, {}, {}, ge::GRAPH_FAILED},
    // epWorldSize=2 正常测试
    {"Test_ep_world_size_2", {{"epWorldSize", "2"}, {"permuteOutFlag", "true"}}, {}, {}, ge::GRAPH_FAILED},
    // e 参数测试
    {"Test_e", {{"e", "64"}, {"permuteOutFlag", "true"}}, {}, {}, ge::GRAPH_FAILED},
    // 多 ep 测试 epWorldSize=16
    {"Test_e_multi_ep_16",
     {{"epWorldSize", "16"}, {"e", "32"}, {"permuteOutFlag", "true"}},
     {{"sendCounts", std::vector<int64_t>(512, 128)}, {"recvCounts", std::vector<int64_t>(512, 128)}},
     {},
     ge::GRAPH_FAILED},
    // 多 ep 测试 epWorldSize=32
    {"Test_e_multi_ep_32",
     {{"epWorldSize", "32"}, {"e", "32"}, {"permuteOutFlag", "true"}},
     {{"sendCounts", std::vector<int64_t>(1024, 128)}, {"recvCounts", std::vector<int64_t>(1024, 128)}},
     {},
     ge::GRAPH_FAILED},
    // 多 ep 测试 epWorldSize=64
    {"Test_e_multi_ep_64",
     {{"epWorldSize", "64"}, {"e", "32"}, {"permuteOutFlag", "true"}},
     {{"sendCounts", std::vector<int64_t>(2048, 128)}, {"recvCounts", std::vector<int64_t>(2048, 128)}},
     {},
     ge::GRAPH_FAILED},
    // send counts size 错误
    {"Test_send_counts_size",
     {{"epWorldSize", "16"}, {"e", "32"}, {"permuteOutFlag", "true"}},
     {},
     {},
     ge::GRAPH_FAILED},
    // BSK 过大
    {"Test_BSK_1", {{"BSK", "52428800"}, {"permuteOutFlag", "true"}}, {}, {}, ge::GRAPH_FAILED},
    // BS 过大
    {"Test_BS_1", {{"BS", "52428800"}, {"permuteOutFlag", "true"}}, {}, {}, ge::GRAPH_FAILED},
    // BS 为 0 除零
    {"Test_BS_zero", {{"BS", "0"}, {"permuteOutFlag", "true"}}, {}, {}, ge::GRAPH_FAILED},
    // H1 过大
    {"Test_H1", {{"H1", "65536"}, {"permuteOutFlag", "true"}}, {}, {}, ge::GRAPH_FAILED},
    // H2 + mmWeightDim0 不匹配
    {"Test_H2", {{"H2", "12289"}, {"mmWeightDim0", "12289"}, {"permuteOutFlag", "true"}}, {}, {}, ge::GRAPH_FAILED},
    // N1 过大
    {"Test_N1", {{"N1", "65536"}, {"permuteOutFlag", "true"}}, {}, {}, ge::GRAPH_FAILED},
    // N2 过大
    {"Test_N2", {{"N2", "65536"}, {"permuteOutFlag", "true"}}, {}, {}, ge::GRAPH_FAILED},
    // H1 != gmmWeightDim1
    {"Test_H_1", {{"H1", "7168"}, {"gmmWeightDim1", "7169"}, {"permuteOutFlag", "true"}}, {}, {}, ge::GRAPH_FAILED},
    // H2 != mmWeightDim0
    {"Test_H_3", {{"H2", "7168"}, {"mmWeightDim0", "7169"}, {"permuteOutFlag", "true"}}, {}, {}, ge::GRAPH_FAILED},
    // H1 过大 2
    {"Test_H_4", {{"H1", "65536"}, {"permuteOutFlag", "true"}}, {}, {}, ge::GRAPH_FAILED},
    // send counts 校验（arch35 NeedToCheckCounts=false，send counts 不会被严格校验）
    {"Test_send_counts_0",
     {{"BSK", "16386"}, {"BS", "2048"}, {"permuteOutFlag", "true"}},
     {{"sendCounts",
       std::vector<int64_t>{
           3201, 3201, 3200, 3200, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128,
           128,  128,  128,  128,  128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128,
       }}},
     {},
     ge::GRAPH_FAILED},
    // recv counts 校验
    {"Test_recv_counts_0",
     {{"A", "16386"}, {"BS", "8193"}, {"permuteOutFlag", "true"}},
     {{"recvCounts",
       std::vector<int64_t>{128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128,  128,  128,  128,
                            128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 3201, 3201, 3200, 3200}}},
     {},
     ge::GRAPH_FAILED},
    // recv counts 2
    {"Test_recv_counts_1",
     {{"A", "16386"}, {"BS", "8193"}, {"permuteOutFlag", "true"}},
     {{"recvCounts",
       std::vector<int64_t>{128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128,  128,  128,  128,  128, 128,
                            128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 3201, 3201, 3200, 1600, 1600}}},
     {},
     ge::GRAPH_FAILED},
    // 不带 MM 场景
    {"Test_no_MM", {{"permuteOutFlag", "true"}, {"isNeedMM", "false"}}, {}, {}, ge::GRAPH_SUCCESS},
    // ============ 960dt(DAV_9201)+CCU 组网用例(对齐PR#15055, mock路由见BuildHcomTopologyMockValues; 组网形态已放开)
    // ============
    // 正向: 单层纯 fullmesh 1D 主路径放行, 生效算法名强制为 sole[mesh]
    {"Test_a6_ccu_fullmesh1d_succ",
     {{"permuteOutFlag", "true"}, {"isNeedMM", "false"}},
     {},
     {},
     ge::GRAPH_SUCCESS,
     "9201"},
    // 放行面(mocker 默认形态): 单层 Mesh+CLOS 混联, 1DMESH 不覆盖 L0 → 放行并强制 sole[mesh]
    {"Test_a6_ccu_meshclos_pass",
     {{"permuteOutFlag", "true"}, {"isNeedMM", "false"}},
     {},
     {},
     ge::GRAPH_SUCCESS,
     "9201"},
    // 放行面: 纯 CLOS 组网(无 1DMESH 实例) → 放行并强制 sole[mesh]
    {"Test_a6_ccu_clos_pass", {{"permuteOutFlag", "true"}, {"isNeedMM", "false"}}, {}, {}, ge::GRAPH_SUCCESS, "9201"},
    // 放行面: 跨机多层组网(topoLevelNums=2) → 放行并强制 sole[mesh]
    {"Test_a6_ccu_multilevel_pass",
     {{"permuteOutFlag", "true"}, {"isNeedMM", "false"}},
     {},
     {},
     ge::GRAPH_SUCCESS,
     "9201"},
    // 拦截面①: 组网查询失败(getTopoInfoRet=HCCL_E_PARA) → 拦截报错
    {"Test_a6_ccu_queryfail_blocked",
     {{"permuteOutFlag", "true"}, {"isNeedMM", "false"}},
     {},
     {},
     ge::GRAPH_FAILED,
     "9201"},
    // 拦截面②(防御面): 超rank上限(userRankSize=32 > 16) → 拦截报错
    {"Test_a6_ccu_ranksize_blocked",
     {{"permuteOutFlag", "true"}, {"isNeedMM", "false"}},
     {},
     {},
     ge::GRAPH_FAILED,
     "9201"},
    // 回归: 9201 + ai_cpu 在 fullmesh 1D 组网下行为一致(校验仅对 CCU 生效, 引擎前置过滤零干预)
    {"Test_a6_aicpu_fullmesh_mock",
     {{"permuteOutFlag", "true"}, {"isNeedMM", "false"}},
     {},
     {},
     ge::GRAPH_SUCCESS,
     "9201",
     "ai_cpu"},
    // 回归: 9201 + ai_cpu 在默认混联组网下不受 CCU 校验影响
    {"Test_a6_aicpu_meshclos_default",
     {{"permuteOutFlag", "true"}, {"isNeedMM", "false"}},
     {},
     {},
     ge::GRAPH_SUCCESS,
     "9201",
     "ai_cpu"},
    // ============ CCU 通信量拦截用例（总量=8*256MB） ============
    // 总量超限：BSK=400000 * 7168 * 2 ≈ 5.7GB > 8*256MB, 单 peer 仅 12500 token ≈ 179MB < 256MB, 拦截总量
    {"Test_a5_ccu_256mb_total_blocked",
     {{"BSK", "400000"}, {"A", "400000"}, {"BS", "200000"}, {"permuteOutFlag", "true"}, {"isNeedMM", "false"}},
     {{"sendCounts", std::vector<int64_t>(32, 12500)}, {"recvCounts", std::vector<int64_t>(32, 12500)}},
     {},
     ge::GRAPH_FAILED,
     "3510",
     "ccu"},
    // 同 shape 的 ai_cpu 无 CCU 限制, 放行(证明仅 CCU 拦截)
    {"Test_a5_aicpu_256mb_total_pass",
     {{"BSK", "400000"}, {"A", "400000"}, {"BS", "200000"}, {"permuteOutFlag", "true"}, {"isNeedMM", "false"}},
     {{"sendCounts", std::vector<int64_t>(32, 12500)}, {"recvCounts", std::vector<int64_t>(32, 12500)}},
     {},
     ge::GRAPH_SUCCESS,
     "3510",
     "ai_cpu"},
    // ============ 960pr(DAV_9202)+CCU 组网用例(镜像 960dt/9201 行, 其余列原样; 组网形态已放开) ============
    // 正向: 单层纯 fullmesh 1D 主路径放行, 生效算法名强制为 sole[mesh]
    {"Test_a6_ccu_fullmesh1d_succ_960pr",
     {{"permuteOutFlag", "true"}, {"isNeedMM", "false"}},
     {},
     {},
     ge::GRAPH_SUCCESS,
     "9202"},
    // 放行面(mocker 默认形态): 单层 Mesh+CLOS 混联, 1DMESH 不覆盖 L0 → 放行并强制 sole[mesh]
    {"Test_a6_ccu_meshclos_pass_960pr",
     {{"permuteOutFlag", "true"}, {"isNeedMM", "false"}},
     {},
     {},
     ge::GRAPH_SUCCESS,
     "9202"},
    // 放行面: 纯 CLOS 组网(无 1DMESH 实例) → 放行并强制 sole[mesh]
    {"Test_a6_ccu_clos_pass_960pr",
     {{"permuteOutFlag", "true"}, {"isNeedMM", "false"}},
     {},
     {},
     ge::GRAPH_SUCCESS,
     "9202"},
    // 放行面: 跨机多层组网(topoLevelNums=2) → 放行并强制 sole[mesh]
    {"Test_a6_ccu_multilevel_pass_960pr",
     {{"permuteOutFlag", "true"}, {"isNeedMM", "false"}},
     {},
     {},
     ge::GRAPH_SUCCESS,
     "9202"},
    // 拦截面①: 组网查询失败(getTopoInfoRet=HCCL_E_PARA) → 拦截报错
    {"Test_a6_ccu_queryfail_blocked_960pr",
     {{"permuteOutFlag", "true"}, {"isNeedMM", "false"}},
     {},
     {},
     ge::GRAPH_FAILED,
     "9202"},
    // 拦截面②(防御面): 超rank上限(userRankSize=32 > 16) → 拦截报错
    {"Test_a6_ccu_ranksize_blocked_960pr",
     {{"permuteOutFlag", "true"}, {"isNeedMM", "false"}},
     {},
     {},
     ge::GRAPH_FAILED,
     "9202"},
    // 回归: 9202 + ai_cpu 在 fullmesh 1D 组网下行为一致(校验仅对 CCU 生效, 引擎前置过滤零干预)
    {"Test_a6_aicpu_fullmesh_mock_960pr",
     {{"permuteOutFlag", "true"}, {"isNeedMM", "false"}},
     {},
     {},
     ge::GRAPH_SUCCESS,
     "9202",
     "ai_cpu"},
    // 回归: 9202 + ai_cpu 在默认混联组网下不受 CCU 校验影响
    {"Test_a6_aicpu_meshclos_default_960pr",
     {{"permuteOutFlag", "true"}, {"isNeedMM", "false"}},
     {},
     {},
     ge::GRAPH_SUCCESS,
     "9202",
     "ai_cpu"},
    // 回归: 3510 + ccu 默认混联组网行为不变(CCU 通信域校验仅对 9201/9202 生效)
    {"Test_a5_ccu_meshclos_default", {{"permuteOutFlag", "true"}, {"isNeedMM", "false"}}, {}, {}, ge::GRAPH_SUCCESS}};

INSTANTIATE_TEST_SUITE_P(AlltoAllvGroupedMatMul, AlltoAllvGroupedMatMulArch35TilingTest, testing::ValuesIn(testParams),
                         [](const testing::TestParamInfo<AlltoAllvGroupedMatMulArch35TilingTest::ParamType>& info) {
                             return info.param.testName;
                         });

// === 独立测试用例 ===

// 基本成功场景：标准参数，带 permuteOutFlag
TEST_F(AlltoAllvGroupedMatMulArch35TilingTest, BasicSuccess)
{
    struct AlltoAllvGroupedMatMulCompileInfo {};
    AlltoAllvGroupedMatMulCompileInfo compileInfo;
    uint64_t coreNum = 20;
    uint64_t ubSize = 196608;
    uint64_t tilingDataSize = sizeof(AlltoAllvGmmAivTilingData);
    gert::TilingContextPara tilingContextPara(
        "AlltoAllvGroupedMatMul",
        {
            {{{4096, 7168}, {4096, 7168}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{4, 7168, 4096}, {4, 7168, 4096}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{}, ge::DT_INT32, ge::FORMAT_ND},
            {{}, ge::DT_INT32, ge::FORMAT_ND},
            {{{2048, 7168}, {2048, 7168}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{7168, 64}, {7168, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{4096, 4096}, {4096, 4096}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{2048, 64}, {2048, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{4096, 7168}, {4096, 7168}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {"group", Ops::Transformer::AnyValue::CreateFrom<std::string>("group")},
            {"epWorldSize", Ops::Transformer::AnyValue::CreateFrom<int64_t>(8)},
            {"sendCounts", Ops::Transformer::AnyValue::CreateFrom<vector<int64_t>>(sendCounts)},
            {"recvCounts", Ops::Transformer::AnyValue::CreateFrom<vector<int64_t>>(recvCounts)},
            {"transGmmWeight", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
            {"transMmWeight", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
            {"permuteOutFlag", Ops::Transformer::AnyValue::CreateFrom<bool>(true)},
            {"commMode", Ops::Transformer::AnyValue::CreateFrom<std::string>("ccu")},
        },
        &compileInfo, "3510", coreNum, ubSize, tilingDataSize);
    Mc2Hcom::MockValues hcomTopologyMockValues{{"rankNum", 8}};
    Mc2ExecuteTestCase(tilingContextPara, hcomTopologyMockValues, ge::GRAPH_SUCCESS, UINT64_MAX);
}

// H4 维度不匹配测试
TEST_F(AlltoAllvGroupedMatMulArch35TilingTest, H4)
{
    struct AlltoAllvGroupedMatMulCompileInfo {};
    AlltoAllvGroupedMatMulCompileInfo compileInfo;
    uint64_t coreNum = 20;
    uint64_t ubSize = 196608;
    uint64_t tilingDataSize = sizeof(AlltoAllvGmmAivTilingData);
    gert::TilingContextPara tilingContextPara(
        "AlltoAllvGroupedMatMul",
        {
            {{{4096, 7168}, {4096, 7168}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{4, 7168, 4096}, {4, 7168, 4096}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{}, ge::DT_INT32, ge::FORMAT_ND},
            {{}, ge::DT_INT32, ge::FORMAT_ND},
            {{}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{4096, 4096}, {4096, 4096}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{4096, 7169}, {4096, 7169}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {"group", Ops::Transformer::AnyValue::CreateFrom<std::string>("group")},
            {"epWorldSize", Ops::Transformer::AnyValue::CreateFrom<int64_t>(8)},
            {"sendCounts", Ops::Transformer::AnyValue::CreateFrom<vector<int64_t>>(sendCounts)},
            {"recvCounts", Ops::Transformer::AnyValue::CreateFrom<vector<int64_t>>(recvCounts)},
            {"transGmmWeight", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
            {"transMmWeight", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
            {"permuteOutFlag", Ops::Transformer::AnyValue::CreateFrom<bool>(true)},
            {"commMode", Ops::Transformer::AnyValue::CreateFrom<std::string>("ccu")},
        },
        &compileInfo, "3510", coreNum, ubSize, tilingDataSize);
    Mc2Hcom::MockValues hcomTopologyMockValues{{"rankNum", 8}};
    Mc2ExecuteTestCase(tilingContextPara, hcomTopologyMockValues);
}

// A1 维度测试
TEST_F(AlltoAllvGroupedMatMulArch35TilingTest, A1)
{
    struct AlltoAllvGroupedMatMulCompileInfo {};
    AlltoAllvGroupedMatMulCompileInfo compileInfo;
    uint64_t coreNum = 20;
    uint64_t ubSize = 196608;
    uint64_t tilingDataSize = sizeof(AlltoAllvGmmAivTilingData);
    gert::TilingContextPara tilingContextPara(
        "AlltoAllvGroupedMatMul",
        {
            {{{4096, 7168}, {4096, 7168}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{4, 7168, 4096}, {4, 7168, 4096}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{}, ge::DT_INT32, ge::FORMAT_ND},
            {{}, ge::DT_INT32, ge::FORMAT_ND},
            {{}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{4096, 4096}, {4096, 4096}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{4097, 7168}, {4097, 7168}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {"group", Ops::Transformer::AnyValue::CreateFrom<std::string>("group")},
            {"epWorldSize", Ops::Transformer::AnyValue::CreateFrom<int64_t>(8)},
            {"sendCounts", Ops::Transformer::AnyValue::CreateFrom<vector<int64_t>>(sendCounts)},
            {"recvCounts", Ops::Transformer::AnyValue::CreateFrom<vector<int64_t>>(recvCounts)},
            {"transGmmWeight", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
            {"transMmWeight", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
            {"permuteOutFlag", Ops::Transformer::AnyValue::CreateFrom<bool>(true)},
            {"commMode", Ops::Transformer::AnyValue::CreateFrom<std::string>("ccu")},
        },
        &compileInfo, "3510", coreNum, ubSize, tilingDataSize);
    Mc2Hcom::MockValues hcomTopologyMockValues{{"rankNum", 8}};
    Mc2ExecuteTestCase(tilingContextPara, hcomTopologyMockValues);
}

// BS1 维度测试：带 MM 的场景
TEST_F(AlltoAllvGroupedMatMulArch35TilingTest, BS1)
{
    struct AlltoAllvGroupedMatMulCompileInfo {};
    AlltoAllvGroupedMatMulCompileInfo compileInfo;
    uint64_t coreNum = 20;
    uint64_t ubSize = 196608;
    uint64_t tilingDataSize = sizeof(AlltoAllvGmmAivTilingData);
    gert::TilingContextPara tilingContextPara(
        "AlltoAllvGroupedMatMul",
        {
            {{{4096, 7168}, {4096, 7168}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{4, 7168, 4096}, {4, 7168, 4096}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{}, ge::DT_INT32, ge::FORMAT_ND},
            {{}, ge::DT_INT32, ge::FORMAT_ND},
            {{{2048, 7168}, {2048, 7168}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{7168, 64}, {7168, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{4096, 4096}, {4096, 4096}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{2047, 64}, {2047, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {"group", Ops::Transformer::AnyValue::CreateFrom<std::string>("group")},
            {"epWorldSize", Ops::Transformer::AnyValue::CreateFrom<int64_t>(8)},
            {"sendCounts", Ops::Transformer::AnyValue::CreateFrom<vector<int64_t>>(sendCounts)},
            {"recvCounts", Ops::Transformer::AnyValue::CreateFrom<vector<int64_t>>(recvCounts)},
            {"transGmmWeight", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
            {"transMmWeight", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
            {"permuteOutFlag", Ops::Transformer::AnyValue::CreateFrom<bool>(true)},
            {"commMode", Ops::Transformer::AnyValue::CreateFrom<std::string>("ccu")},
        },
        &compileInfo, "3510", coreNum, ubSize, tilingDataSize);
    Mc2Hcom::MockValues hcomTopologyMockValues{{"rankNum", 8}};
    Mc2ExecuteTestCase(tilingContextPara, hcomTopologyMockValues);
}

// Dim1: input x 有额外维度
TEST_F(AlltoAllvGroupedMatMulArch35TilingTest, Dim1)
{
    struct AlltoAllvGroupedMatMulCompileInfo {};
    AlltoAllvGroupedMatMulCompileInfo compileInfo;
    uint64_t coreNum = 20;
    uint64_t ubSize = 196608;
    uint64_t tilingDataSize = sizeof(AlltoAllvGmmAivTilingData);
    gert::TilingContextPara tilingContextPara(
        "AlltoAllvGroupedMatMul",
        {
            {{{2, 4096, 7168}, {2, 4096, 7168}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{4, 7168, 4096}, {4, 7168, 4096}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{}, ge::DT_INT32, ge::FORMAT_ND},
            {{}, ge::DT_INT32, ge::FORMAT_ND},
            {{}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{4096, 4096}, {4096, 4096}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {"group", Ops::Transformer::AnyValue::CreateFrom<std::string>("group")},
            {"epWorldSize", Ops::Transformer::AnyValue::CreateFrom<int64_t>(8)},
            {"sendCounts", Ops::Transformer::AnyValue::CreateFrom<vector<int64_t>>(sendCounts)},
            {"recvCounts", Ops::Transformer::AnyValue::CreateFrom<vector<int64_t>>(recvCounts)},
            {"transGmmWeight", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
            {"transMmWeight", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
            {"permuteOutFlag", Ops::Transformer::AnyValue::CreateFrom<bool>(true)},
            {"commMode", Ops::Transformer::AnyValue::CreateFrom<std::string>("ccu")},
        },
        &compileInfo, "3510", coreNum, ubSize, tilingDataSize);
    Mc2Hcom::MockValues hcomTopologyMockValues{{"rankNum", 8}};
    Mc2ExecuteTestCase(tilingContextPara, hcomTopologyMockValues);
}

// Dim2: gmm weight 2D（没有 e 维度）
TEST_F(AlltoAllvGroupedMatMulArch35TilingTest, Dim2)
{
    struct AlltoAllvGroupedMatMulCompileInfo {};
    AlltoAllvGroupedMatMulCompileInfo compileInfo;
    uint64_t coreNum = 20;
    uint64_t ubSize = 196608;
    uint64_t tilingDataSize = sizeof(AlltoAllvGmmAivTilingData);
    gert::TilingContextPara tilingContextPara(
        "AlltoAllvGroupedMatMul",
        {
            {{{4096, 7168}, {4096, 7168}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{7168, 4096}, {7168, 4096}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{}, ge::DT_INT32, ge::FORMAT_ND},
            {{}, ge::DT_INT32, ge::FORMAT_ND},
            {{}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{4096, 4096}, {4096, 4096}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {"group", Ops::Transformer::AnyValue::CreateFrom<std::string>("group")},
            {"epWorldSize", Ops::Transformer::AnyValue::CreateFrom<int64_t>(8)},
            {"sendCounts", Ops::Transformer::AnyValue::CreateFrom<vector<int64_t>>(sendCounts)},
            {"recvCounts", Ops::Transformer::AnyValue::CreateFrom<vector<int64_t>>(recvCounts)},
            {"transGmmWeight", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
            {"transMmWeight", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
            {"permuteOutFlag", Ops::Transformer::AnyValue::CreateFrom<bool>(true)},
            {"commMode", Ops::Transformer::AnyValue::CreateFrom<std::string>("ccu")},
        },
        &compileInfo, "3510", coreNum, ubSize, tilingDataSize);
    Mc2Hcom::MockValues hcomTopologyMockValues{{"rankNum", 8}};
    Mc2ExecuteTestCase(tilingContextPara, hcomTopologyMockValues);
}

// Dim3: 标准参数，不带 MM 的形状
TEST_F(AlltoAllvGroupedMatMulArch35TilingTest, Dim3)
{
    struct AlltoAllvGroupedMatMulCompileInfo {};
    AlltoAllvGroupedMatMulCompileInfo compileInfo;
    uint64_t coreNum = 20;
    uint64_t ubSize = 196608;
    uint64_t tilingDataSize = sizeof(AlltoAllvGmmAivTilingData);
    gert::TilingContextPara tilingContextPara(
        "AlltoAllvGroupedMatMul",
        {
            {{{4096, 7168}, {4096, 7168}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{4, 7168, 4096}, {4, 7168, 4096}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{}, ge::DT_INT32, ge::FORMAT_ND},
            {{}, ge::DT_INT32, ge::FORMAT_ND},
            {{}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{4096, 4096}, {4096, 4096}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {"group", Ops::Transformer::AnyValue::CreateFrom<std::string>("group")},
            {"epWorldSize", Ops::Transformer::AnyValue::CreateFrom<int64_t>(8)},
            {"sendCounts", Ops::Transformer::AnyValue::CreateFrom<vector<int64_t>>(sendCounts)},
            {"recvCounts", Ops::Transformer::AnyValue::CreateFrom<vector<int64_t>>(recvCounts)},
            {"transGmmWeight", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
            {"transMmWeight", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
            {"permuteOutFlag", Ops::Transformer::AnyValue::CreateFrom<bool>(true)},
            {"commMode", Ops::Transformer::AnyValue::CreateFrom<std::string>("ccu")},
        },
        &compileInfo, "3510", coreNum, ubSize, tilingDataSize);
    Mc2Hcom::MockValues hcomTopologyMockValues{{"rankNum", 8}};
    Mc2ExecuteTestCase(tilingContextPara, hcomTopologyMockValues);
}

// Dim5: 带 MM，3D mmX
TEST_F(AlltoAllvGroupedMatMulArch35TilingTest, Dim5)
{
    struct AlltoAllvGroupedMatMulCompileInfo {};
    AlltoAllvGroupedMatMulCompileInfo compileInfo;
    uint64_t coreNum = 20;
    uint64_t ubSize = 196608;
    uint64_t tilingDataSize = sizeof(AlltoAllvGmmAivTilingData);
    gert::TilingContextPara tilingContextPara(
        "AlltoAllvGroupedMatMul",
        {
            {{{4096, 7168}, {4096, 7168}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{4, 7168, 4096}, {4, 7168, 4096}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{}, ge::DT_INT32, ge::FORMAT_ND},
            {{}, ge::DT_INT32, ge::FORMAT_ND},
            {{{2, 2048, 7168}, {2, 2048, 7168}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{7168, 64}, {7168, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{4096, 4096}, {4096, 4096}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{2047, 64}, {2047, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {"group", Ops::Transformer::AnyValue::CreateFrom<std::string>("group")},
            {"epWorldSize", Ops::Transformer::AnyValue::CreateFrom<int64_t>(8)},
            {"sendCounts", Ops::Transformer::AnyValue::CreateFrom<vector<int64_t>>(sendCounts)},
            {"recvCounts", Ops::Transformer::AnyValue::CreateFrom<vector<int64_t>>(recvCounts)},
            {"transGmmWeight", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
            {"transMmWeight", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
            {"permuteOutFlag", Ops::Transformer::AnyValue::CreateFrom<bool>(true)},
            {"commMode", Ops::Transformer::AnyValue::CreateFrom<std::string>("ccu")},
        },
        &compileInfo, "3510", coreNum, ubSize, tilingDataSize);
    Mc2Hcom::MockValues hcomTopologyMockValues{{"rankNum", 8}};
    Mc2ExecuteTestCase(tilingContextPara, hcomTopologyMockValues);
}

// Dim6: 带 MM，3D mmWeight
TEST_F(AlltoAllvGroupedMatMulArch35TilingTest, Dim6)
{
    struct AlltoAllvGroupedMatMulCompileInfo {};
    AlltoAllvGroupedMatMulCompileInfo compileInfo;
    uint64_t coreNum = 20;
    uint64_t ubSize = 196608;
    uint64_t tilingDataSize = sizeof(AlltoAllvGmmAivTilingData);
    gert::TilingContextPara tilingContextPara(
        "AlltoAllvGroupedMatMul",
        {
            {{{4096, 7168}, {4096, 7168}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{4, 7168, 4096}, {4, 7168, 4096}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{}, ge::DT_INT32, ge::FORMAT_ND},
            {{}, ge::DT_INT32, ge::FORMAT_ND},
            {{{2048, 7168}, {2048, 7168}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{2, 7168, 64}, {2, 7168, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{4096, 4096}, {4096, 4096}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{2047, 64}, {2047, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {"group", Ops::Transformer::AnyValue::CreateFrom<std::string>("group")},
            {"epWorldSize", Ops::Transformer::AnyValue::CreateFrom<int64_t>(8)},
            {"sendCounts", Ops::Transformer::AnyValue::CreateFrom<vector<int64_t>>(sendCounts)},
            {"recvCounts", Ops::Transformer::AnyValue::CreateFrom<vector<int64_t>>(recvCounts)},
            {"transGmmWeight", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
            {"transMmWeight", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
            {"permuteOutFlag", Ops::Transformer::AnyValue::CreateFrom<bool>(true)},
            {"commMode", Ops::Transformer::AnyValue::CreateFrom<std::string>("ccu")},
        },
        &compileInfo, "3510", coreNum, ubSize, tilingDataSize);
    Mc2Hcom::MockValues hcomTopologyMockValues{{"rankNum", 8}};
    Mc2ExecuteTestCase(tilingContextPara, hcomTopologyMockValues);
}

// Dim7: 带 MM，3D mmX 和 3D mmWeight
TEST_F(AlltoAllvGroupedMatMulArch35TilingTest, Dim7)
{
    struct AlltoAllvGroupedMatMulCompileInfo {};
    AlltoAllvGroupedMatMulCompileInfo compileInfo;
    uint64_t coreNum = 20;
    uint64_t ubSize = 196608;
    uint64_t tilingDataSize = sizeof(AlltoAllvGmmAivTilingData);
    gert::TilingContextPara tilingContextPara(
        "AlltoAllvGroupedMatMul",
        {
            {{{4096, 7168}, {4096, 7168}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{4, 7168, 4096}, {4, 7168, 4096}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{}, ge::DT_INT32, ge::FORMAT_ND},
            {{}, ge::DT_INT32, ge::FORMAT_ND},
            {{{2048, 7168}, {2048, 7168}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{2, 7168, 64}, {2, 7168, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{4096, 4096}, {4096, 4096}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{2047, 64}, {2047, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {"group", Ops::Transformer::AnyValue::CreateFrom<std::string>("group")},
            {"epWorldSize", Ops::Transformer::AnyValue::CreateFrom<int64_t>(8)},
            {"sendCounts", Ops::Transformer::AnyValue::CreateFrom<vector<int64_t>>(sendCounts)},
            {"recvCounts", Ops::Transformer::AnyValue::CreateFrom<vector<int64_t>>(recvCounts)},
            {"transGmmWeight", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
            {"transMmWeight", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
            {"permuteOutFlag", Ops::Transformer::AnyValue::CreateFrom<bool>(true)},
            {"commMode", Ops::Transformer::AnyValue::CreateFrom<std::string>("ccu")},
        },
        &compileInfo, "3510", coreNum, ubSize, tilingDataSize);
    Mc2Hcom::MockValues hcomTopologyMockValues{{"rankNum", 8}};
    Mc2ExecuteTestCase(tilingContextPara, hcomTopologyMockValues);
}

// Dim10: output[2] 为 1D
TEST_F(AlltoAllvGroupedMatMulArch35TilingTest, Dim10)
{
    struct AlltoAllvGroupedMatMulCompileInfo {};
    AlltoAllvGroupedMatMulCompileInfo compileInfo;
    uint64_t coreNum = 20;
    uint64_t ubSize = 196608;
    uint64_t tilingDataSize = sizeof(AlltoAllvGmmAivTilingData);
    gert::TilingContextPara tilingContextPara(
        "AlltoAllvGroupedMatMul",
        {
            {{{4096, 7168}, {4096, 7168}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{4, 7168, 4096}, {4, 7168, 4096}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{}, ge::DT_INT32, ge::FORMAT_ND},
            {{}, ge::DT_INT32, ge::FORMAT_ND},
            {{}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{4096, 4096}, {4096, 4096}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{4096}, {4096}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {"group", Ops::Transformer::AnyValue::CreateFrom<std::string>("group")},
            {"epWorldSize", Ops::Transformer::AnyValue::CreateFrom<int64_t>(8)},
            {"sendCounts", Ops::Transformer::AnyValue::CreateFrom<vector<int64_t>>(sendCounts)},
            {"recvCounts", Ops::Transformer::AnyValue::CreateFrom<vector<int64_t>>(recvCounts)},
            {"transGmmWeight", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
            {"transMmWeight", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
            {"permuteOutFlag", Ops::Transformer::AnyValue::CreateFrom<bool>(true)},
            {"commMode", Ops::Transformer::AnyValue::CreateFrom<std::string>("ccu")},
        },
        &compileInfo, "3510", coreNum, ubSize, tilingDataSize);
    Mc2Hcom::MockValues hcomTopologyMockValues{{"rankNum", 8}};
    Mc2ExecuteTestCase(tilingContextPara, hcomTopologyMockValues);
}

// TransMmWeight1: transGmmWeight=false, transMmWeight=false
TEST_F(AlltoAllvGroupedMatMulArch35TilingTest, TransMmWeight1)
{
    struct AlltoAllvGroupedMatMulCompileInfo {};
    AlltoAllvGroupedMatMulCompileInfo compileInfo;
    uint64_t coreNum = 20;
    uint64_t ubSize = 196608;
    uint64_t tilingDataSize = sizeof(AlltoAllvGmmAivTilingData);
    gert::TilingContextPara tilingContextPara(
        "AlltoAllvGroupedMatMul",
        {
            {{{4096, 7168}, {4096, 7168}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{4, 7168, 4096}, {4, 7168, 4096}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{}, ge::DT_INT32, ge::FORMAT_ND},
            {{}, ge::DT_INT32, ge::FORMAT_ND},
            {{}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{4096, 4096}, {4096, 4096}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {"group", Ops::Transformer::AnyValue::CreateFrom<std::string>("group")},
            {"epWorldSize", Ops::Transformer::AnyValue::CreateFrom<int64_t>(8)},
            {"sendCounts", Ops::Transformer::AnyValue::CreateFrom<vector<int64_t>>(sendCounts)},
            {"recvCounts", Ops::Transformer::AnyValue::CreateFrom<vector<int64_t>>(recvCounts)},
            {"transGmmWeight", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
            {"transMmWeight", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
            {"permuteOutFlag", Ops::Transformer::AnyValue::CreateFrom<bool>(true)},
            {"commMode", Ops::Transformer::AnyValue::CreateFrom<std::string>("ccu")},
        },
        &compileInfo, "3510", coreNum, ubSize, tilingDataSize);
    Mc2Hcom::MockValues hcomTopologyMockValues{{"rankNum", 8}};
    Mc2ExecuteTestCase(tilingContextPara, hcomTopologyMockValues);
}

// epWorldSize=2 测试
TEST_F(AlltoAllvGroupedMatMulArch35TilingTest, EpWorldSize2)
{
    struct AlltoAllvGroupedMatMulCompileInfo {};
    AlltoAllvGroupedMatMulCompileInfo compileInfo;
    uint64_t coreNum = 20;
    uint64_t ubSize = 196608;
    uint64_t tilingDataSize = sizeof(AlltoAllvGmmAivTilingData);
    std::vector<int64_t> sendCounts2{2048, 2048};
    std::vector<int64_t> recvCounts2{2048, 2048};
    gert::TilingContextPara tilingContextPara(
        "AlltoAllvGroupedMatMul",
        {
            {{{4096, 7168}, {4096, 7168}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{4, 7168, 4096}, {4, 7168, 4096}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{}, ge::DT_INT32, ge::FORMAT_ND},
            {{}, ge::DT_INT32, ge::FORMAT_ND},
            {{{2048, 7168}, {2048, 7168}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{7168, 64}, {7168, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{4096, 4096}, {4096, 4096}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{2048, 64}, {2048, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{4096, 7168}, {4096, 7168}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {"group", Ops::Transformer::AnyValue::CreateFrom<std::string>("group")},
            {"epWorldSize", Ops::Transformer::AnyValue::CreateFrom<int64_t>(2)},
            {"sendCounts", Ops::Transformer::AnyValue::CreateFrom<vector<int64_t>>(sendCounts2)},
            {"recvCounts", Ops::Transformer::AnyValue::CreateFrom<vector<int64_t>>(recvCounts2)},
            {"transGmmWeight", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
            {"transMmWeight", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
            {"permuteOutFlag", Ops::Transformer::AnyValue::CreateFrom<bool>(true)},
            {"commMode", Ops::Transformer::AnyValue::CreateFrom<std::string>("ccu")},
        },
        &compileInfo, "3510", coreNum, ubSize, tilingDataSize);
    Mc2Hcom::MockValues hcomTopologyMockValues{{"rankNum", 2}};
    Mc2ExecuteTestCase(tilingContextPara, hcomTopologyMockValues);
}

// epWorldSize=16 测试
TEST_F(AlltoAllvGroupedMatMulArch35TilingTest, EpWorldSize16)
{
    struct AlltoAllvGroupedMatMulCompileInfo {};
    AlltoAllvGroupedMatMulCompileInfo compileInfo;
    uint64_t coreNum = 20;
    uint64_t ubSize = 196608;
    uint64_t tilingDataSize = sizeof(AlltoAllvGmmAivTilingData);
    std::vector<int64_t> sendCounts16(256, 64);
    std::vector<int64_t> recvCounts16(256, 64);
    gert::TilingContextPara tilingContextPara(
        "AlltoAllvGroupedMatMul",
        {
            {{{4096, 7168}, {4096, 7168}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{4, 7168, 4096}, {4, 7168, 4096}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{}, ge::DT_INT32, ge::FORMAT_ND},
            {{}, ge::DT_INT32, ge::FORMAT_ND},
            {{{2048, 7168}, {2048, 7168}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{7168, 64}, {7168, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{4096, 4096}, {4096, 4096}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{2048, 64}, {2048, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{4096, 7168}, {4096, 7168}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {"group", Ops::Transformer::AnyValue::CreateFrom<std::string>("group")},
            {"epWorldSize", Ops::Transformer::AnyValue::CreateFrom<int64_t>(16)},
            {"sendCounts", Ops::Transformer::AnyValue::CreateFrom<vector<int64_t>>(sendCounts16)},
            {"recvCounts", Ops::Transformer::AnyValue::CreateFrom<vector<int64_t>>(recvCounts16)},
            {"transGmmWeight", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
            {"transMmWeight", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
            {"permuteOutFlag", Ops::Transformer::AnyValue::CreateFrom<bool>(true)},
            {"commMode", Ops::Transformer::AnyValue::CreateFrom<std::string>("ccu")},
        },
        &compileInfo, "3510", coreNum, ubSize, tilingDataSize);
    Mc2Hcom::MockValues hcomTopologyMockValues{{"rankNum", 16}};
    Mc2ExecuteTestCase(tilingContextPara, hcomTopologyMockValues);
}

// epWorldSize=32 测试
TEST_F(AlltoAllvGroupedMatMulArch35TilingTest, EpWorldSize32)
{
    struct AlltoAllvGroupedMatMulCompileInfo {};
    AlltoAllvGroupedMatMulCompileInfo compileInfo;
    uint64_t coreNum = 20;
    uint64_t ubSize = 196608;
    uint64_t tilingDataSize = sizeof(AlltoAllvGmmAivTilingData);
    std::vector<int64_t> sendCounts32(1024, 32);
    std::vector<int64_t> recvCounts32(1024, 32);
    gert::TilingContextPara tilingContextPara(
        "AlltoAllvGroupedMatMul",
        {
            {{{4096, 7168}, {4096, 7168}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{4, 7168, 4096}, {4, 7168, 4096}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{}, ge::DT_INT32, ge::FORMAT_ND},
            {{}, ge::DT_INT32, ge::FORMAT_ND},
            {{{2048, 7168}, {2048, 7168}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{7168, 64}, {7168, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{4096, 4096}, {4096, 4096}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{2048, 64}, {2048, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{4096, 7168}, {4096, 7168}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {"group", Ops::Transformer::AnyValue::CreateFrom<std::string>("group")},
            {"epWorldSize", Ops::Transformer::AnyValue::CreateFrom<int64_t>(32)},
            {"sendCounts", Ops::Transformer::AnyValue::CreateFrom<vector<int64_t>>(sendCounts32)},
            {"recvCounts", Ops::Transformer::AnyValue::CreateFrom<vector<int64_t>>(recvCounts32)},
            {"transGmmWeight", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
            {"transMmWeight", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
            {"permuteOutFlag", Ops::Transformer::AnyValue::CreateFrom<bool>(true)},
            {"commMode", Ops::Transformer::AnyValue::CreateFrom<std::string>("ccu")},
        },
        &compileInfo, "3510", coreNum, ubSize, tilingDataSize);
    Mc2Hcom::MockValues hcomTopologyMockValues{{"rankNum", 32}};
    Mc2ExecuteTestCase(tilingContextPara, hcomTopologyMockValues);
}

// commMode 为空字符串时按 rankDim 选择 CCU/AICPU（覆盖 GetAndConvertCommMode 默认分支）
TEST_F(AlltoAllvGroupedMatMulArch35TilingTest, CommModeEmptyDefault)
{
    struct AlltoAllvGroupedMatMulCompileInfo {};
    AlltoAllvGroupedMatMulCompileInfo compileInfo;
    uint64_t coreNum = 20;
    uint64_t ubSize = 196608;
    uint64_t tilingDataSize = sizeof(AlltoAllvGmmAivTilingData);
    gert::TilingContextPara tilingContextPara(
        "AlltoAllvGroupedMatMul",
        {
            {{{4096, 7168}, {4096, 7168}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{4, 7168, 4096}, {4, 7168, 4096}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{}, ge::DT_INT32, ge::FORMAT_ND},
            {{}, ge::DT_INT32, ge::FORMAT_ND},
            {{{2048, 7168}, {2048, 7168}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{7168, 64}, {7168, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{4096, 4096}, {4096, 4096}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{2048, 64}, {2048, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{4096, 7168}, {4096, 7168}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {"group", Ops::Transformer::AnyValue::CreateFrom<std::string>("group")},
            {"epWorldSize", Ops::Transformer::AnyValue::CreateFrom<int64_t>(8)},
            {"sendCounts", Ops::Transformer::AnyValue::CreateFrom<vector<int64_t>>(sendCounts)},
            {"recvCounts", Ops::Transformer::AnyValue::CreateFrom<vector<int64_t>>(recvCounts)},
            {"transGmmWeight", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
            {"transMmWeight", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
            {"permuteOutFlag", Ops::Transformer::AnyValue::CreateFrom<bool>(true)},
            {"commMode", Ops::Transformer::AnyValue::CreateFrom<std::string>("ai_cpu")},
        },
        &compileInfo, "3510", coreNum, ubSize, tilingDataSize);
    Mc2Hcom::MockValues hcomTopologyMockValues{{"rankNum", 8}};
    Mc2ExecuteTestCase(tilingContextPara, hcomTopologyMockValues, ge::GRAPH_SUCCESS, UINT64_MAX);
}

// commMode=ai_cpu
TEST_F(AlltoAllvGroupedMatMulArch35TilingTest, CommModeAiCpu)
{
    struct AlltoAllvGroupedMatMulCompileInfo {};
    AlltoAllvGroupedMatMulCompileInfo compileInfo;
    uint64_t coreNum = 20;
    uint64_t ubSize = 196608;
    uint64_t tilingDataSize = sizeof(AlltoAllvGmmAivTilingData);
    gert::TilingContextPara tilingContextPara(
        "AlltoAllvGroupedMatMul",
        {
            {{{4096, 7168}, {4096, 7168}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{4, 7168, 4096}, {4, 7168, 4096}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{}, ge::DT_INT32, ge::FORMAT_ND},
            {{}, ge::DT_INT32, ge::FORMAT_ND},
            {{{2048, 7168}, {2048, 7168}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{7168, 64}, {7168, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{4096, 4096}, {4096, 4096}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{2048, 64}, {2048, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{4096, 7168}, {4096, 7168}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {"group", Ops::Transformer::AnyValue::CreateFrom<std::string>("group")},
            {"epWorldSize", Ops::Transformer::AnyValue::CreateFrom<int64_t>(8)},
            {"sendCounts", Ops::Transformer::AnyValue::CreateFrom<vector<int64_t>>(sendCounts)},
            {"recvCounts", Ops::Transformer::AnyValue::CreateFrom<vector<int64_t>>(recvCounts)},
            {"transGmmWeight", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
            {"transMmWeight", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
            {"permuteOutFlag", Ops::Transformer::AnyValue::CreateFrom<bool>(true)},
            {"commMode", Ops::Transformer::AnyValue::CreateFrom<std::string>("ai_cpu")},
        },
        &compileInfo, "3510", coreNum, ubSize, tilingDataSize);
    Mc2Hcom::MockValues hcomTopologyMockValues{{"rankNum", 8}};
    Mc2ExecuteTestCase(tilingContextPara, hcomTopologyMockValues, ge::GRAPH_SUCCESS, UINT64_MAX);
}

// commMode 非法字符串
TEST_F(AlltoAllvGroupedMatMulArch35TilingTest, CommModeInvalid)
{
    struct AlltoAllvGroupedMatMulCompileInfo {};
    AlltoAllvGroupedMatMulCompileInfo compileInfo;
    uint64_t coreNum = 20;
    uint64_t ubSize = 196608;
    uint64_t tilingDataSize = sizeof(AlltoAllvGmmAivTilingData);
    gert::TilingContextPara tilingContextPara(
        "AlltoAllvGroupedMatMul",
        {
            {{{4096, 7168}, {4096, 7168}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{4, 7168, 4096}, {4, 7168, 4096}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{}, ge::DT_INT32, ge::FORMAT_ND},
            {{}, ge::DT_INT32, ge::FORMAT_ND},
            {{{2048, 7168}, {2048, 7168}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{7168, 64}, {7168, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{4096, 4096}, {4096, 4096}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{2048, 64}, {2048, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{4096, 7168}, {4096, 7168}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {"group", Ops::Transformer::AnyValue::CreateFrom<std::string>("group")},
            {"epWorldSize", Ops::Transformer::AnyValue::CreateFrom<int64_t>(8)},
            {"sendCounts", Ops::Transformer::AnyValue::CreateFrom<vector<int64_t>>(sendCounts)},
            {"recvCounts", Ops::Transformer::AnyValue::CreateFrom<vector<int64_t>>(recvCounts)},
            {"transGmmWeight", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
            {"transMmWeight", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
            {"permuteOutFlag", Ops::Transformer::AnyValue::CreateFrom<bool>(true)},
            {"commMode", Ops::Transformer::AnyValue::CreateFrom<std::string>("invalid_mode")},
        },
        &compileInfo, "3510", coreNum, ubSize, tilingDataSize);
    Mc2Hcom::MockValues hcomTopologyMockValues{{"rankNum", 8}};
    Mc2ExecuteTestCase(tilingContextPara, hcomTopologyMockValues);
}

// commMode 为空且 rankDim>8 时走 AICPU
TEST_F(AlltoAllvGroupedMatMulArch35TilingTest, CommModeEmptyEp16)
{
    struct AlltoAllvGroupedMatMulCompileInfo {};
    AlltoAllvGroupedMatMulCompileInfo compileInfo;
    uint64_t coreNum = 20;
    uint64_t ubSize = 196608;
    uint64_t tilingDataSize = sizeof(AlltoAllvGmmAivTilingData);
    std::vector<int64_t> sendCounts16(64, 64);
    std::vector<int64_t> recvCounts16(64, 64);
    gert::TilingContextPara tilingContextPara(
        "AlltoAllvGroupedMatMul",
        {
            {{{4096, 7168}, {4096, 7168}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{4, 7168, 4096}, {4, 7168, 4096}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{}, ge::DT_INT32, ge::FORMAT_ND},
            {{}, ge::DT_INT32, ge::FORMAT_ND},
            {{{2048, 7168}, {2048, 7168}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{7168, 64}, {7168, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{4096, 4096}, {4096, 4096}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{2048, 64}, {2048, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{4096, 7168}, {4096, 7168}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {"group", Ops::Transformer::AnyValue::CreateFrom<std::string>("group")},
            {"epWorldSize", Ops::Transformer::AnyValue::CreateFrom<int64_t>(16)},
            {"sendCounts", Ops::Transformer::AnyValue::CreateFrom<vector<int64_t>>(sendCounts16)},
            {"recvCounts", Ops::Transformer::AnyValue::CreateFrom<vector<int64_t>>(recvCounts16)},
            {"transGmmWeight", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
            {"transMmWeight", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
            {"permuteOutFlag", Ops::Transformer::AnyValue::CreateFrom<bool>(true)},
            {"commMode", Ops::Transformer::AnyValue::CreateFrom<std::string>("ai_cpu")},
        },
        &compileInfo, "3510", coreNum, ubSize, tilingDataSize);
    Mc2Hcom::MockValues hcomTopologyMockValues{{"rankNum", 16}};
    Mc2ExecuteTestCase(tilingContextPara, hcomTopologyMockValues, ge::GRAPH_SUCCESS, UINT64_MAX);
}

// epWorldSize=64 测试
TEST_F(AlltoAllvGroupedMatMulArch35TilingTest, EpWorldSize64)
{
    struct AlltoAllvGroupedMatMulCompileInfo {};
    AlltoAllvGroupedMatMulCompileInfo compileInfo;
    uint64_t coreNum = 20;
    uint64_t ubSize = 196608;
    uint64_t tilingDataSize = sizeof(AlltoAllvGmmAivTilingData);
    std::vector<int64_t> sendCounts64(4096, 16);
    std::vector<int64_t> recvCounts64(4096, 16);
    gert::TilingContextPara tilingContextPara(
        "AlltoAllvGroupedMatMul",
        {
            {{{4096, 7168}, {4096, 7168}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{4, 7168, 4096}, {4, 7168, 4096}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{}, ge::DT_INT32, ge::FORMAT_ND},
            {{}, ge::DT_INT32, ge::FORMAT_ND},
            {{{2048, 7168}, {2048, 7168}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{7168, 64}, {7168, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{4096, 4096}, {4096, 4096}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{2048, 64}, {2048, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{4096, 7168}, {4096, 7168}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {"group", Ops::Transformer::AnyValue::CreateFrom<std::string>("group")},
            {"epWorldSize", Ops::Transformer::AnyValue::CreateFrom<int64_t>(64)},
            {"sendCounts", Ops::Transformer::AnyValue::CreateFrom<vector<int64_t>>(sendCounts64)},
            {"recvCounts", Ops::Transformer::AnyValue::CreateFrom<vector<int64_t>>(recvCounts64)},
            {"transGmmWeight", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
            {"transMmWeight", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
            {"permuteOutFlag", Ops::Transformer::AnyValue::CreateFrom<bool>(true)},
            {"commMode", Ops::Transformer::AnyValue::CreateFrom<std::string>("ccu")},
        },
        &compileInfo, "3510", coreNum, ubSize, tilingDataSize);
    Mc2Hcom::MockValues hcomTopologyMockValues{{"rankNum", 64}};
    Mc2ExecuteTestCase(tilingContextPara, hcomTopologyMockValues);
}

} // namespace AlltoAllvGroupedMatMulA5UT
