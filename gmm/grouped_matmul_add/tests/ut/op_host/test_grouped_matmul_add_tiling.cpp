/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_grouped_matmul_add.cpp
 * \brief
 */

#include <fstream>
#include <iostream>
#include <gtest/gtest.h>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>
#include "../../../op_host/op_tiling/grouped_matmul_add_tiling.h"
#include "../../../op_host/op_tiling/arch35/grouped_matmul_add_compile_info.h"
#include "../../../op_kernel/arch35/grouped_matmul_add_tiling_data.h"
#include "gmm_csv_ge_parse_utils.h"
#include "base/registry/op_impl_space_registry_v2.h"
#include "op_tiling_parse_context_builder.h"
#include "platform/platform_infos_def.h"
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"

using namespace std;
using namespace ge;

class GroupedMatmulAddTiling : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "GroupedMatmulAddTiling SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "GroupedMatmulAddTiling TearDown" << std::endl;
    }
};

TEST_F(GroupedMatmulAddTiling, test_tiling_bf16)
{
    optiling::GroupedMatmulAddCompileInfo compileInfo = {};
    gert::TilingContextPara tilingContextPara("GroupedMatmulAdd", // op_name
                                              {                   // input info
                                               // shape都需要重复一次，比如shape为{16,16}，要填入{{16, 16}, {16, 16}}
                                               {{{1280, 345}, {1280, 345}}, ge::DT_BF16, ge::FORMAT_ND},
                                               {{{1280, 567}, {1280, 567}}, ge::DT_BF16, ge::FORMAT_ND},
                                               {{{2}, {2}}, ge::DT_INT64, ge::FORMAT_ND},
                                               {{{690, 567}, {690, 567}}, ge::DT_FLOAT, ge::FORMAT_ND}},
                                              // output info
                                              {{{{690, 567}, {690, 567}}, ge::DT_FLOAT, ge::FORMAT_ND}}, &compileInfo);
    int64_t expectTilingKey = 1; // tilngkey
    string expectTilingData =
        "2 128 2 0 1481763717121 5497558139447 1481763718400 5497558139136 1099511627904 34359738432 4294967304 1 0 "
        "1970324836974592 131072 4294967297 4294967297 17179869188 0 8589934594 1 0 0 0 0 0 0 0 0 ";
    std::vector<size_t> expectWorkspaces = {33554432}; // workspace
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(GroupedMatmulAddTiling, test_tiling_fp16)
{
    optiling::GroupedMatmulAddCompileInfo compileInfo = {};
    gert::TilingContextPara tilingContextPara("GroupedMatmulAdd", // op_name
                                              {                   // input info
                                               // shape都需要重复一次，比如shape为{16,16}，要填入{{16, 16}, {16, 16}}
                                               {{{1280, 345}, {1280, 345}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                               {{{1280, 567}, {1280, 567}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                               {{{2}, {2}}, ge::DT_INT64, ge::FORMAT_ND},
                                               {{{690, 567}, {690, 567}}, ge::DT_FLOAT, ge::FORMAT_ND}},
                                              // output info
                                              {{{{690, 567}, {690, 567}}, ge::DT_FLOAT, ge::FORMAT_ND}}, &compileInfo);
    int64_t expectTilingKey = 0; // tilngkey
    string expectTilingData =
        "2 128 2 0 1481763717121 5497558139447 1481763718400 5497558139136 1099511627904 34359738432 4294967304 1 0 "
        "1970324836974592 131072 4294967297 4294967297 17179869188 0 8589934594 1 0 0 0 0 0 0 0 0 ";
    std::vector<size_t> expectWorkspaces = {33554432}; // workspace
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(GroupedMatmulAddTiling, test_tiling_bf16_v2)
{
    optiling::GroupedMatmulAddCompileInfo compileInfo = {};
    gert::TilingContextPara tilingContextPara(
        "GroupedMatmulAdd", // op_name
        {                   // input info
         // shape都需要重复一次，比如shape为{16,16}，要填入{{16, 16}, {16, 16}}
         {{{1280, 345}, {1280, 345}}, ge::DT_BF16, ge::FORMAT_ND},
         {{{1280, 567}, {1280, 567}}, ge::DT_BF16, ge::FORMAT_ND},
         {{{2}, {2}}, ge::DT_INT64, ge::FORMAT_ND},
         {{{690, 567}, {690, 567}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        // output info
        {{{{690, 567}, {690, 567}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{"transpose_x", Ops::Transformer::AnyValue::CreateFrom<bool>(true)},
         {"transpose_weight", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
         {"group_type", Ops::Transformer::AnyValue::CreateFrom<int64_t>(2)},
         {"group_list_type", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)}},
        &compileInfo);
    int64_t expectTilingKey = 1;                       // tilngkey
    std::vector<size_t> expectWorkspaces = {33554432}; // workspace
    int groupListTypeMode = 2;
    int groupListTypeIndex = 3;
    string expectTilingData = "";
    for (int i = 0; i < groupListTypeMode; i++) {
        expectTilingData =
            "2 128 2 " + to_string(i) +
            " 1481763717121 5497558139447 1481763718400 5497558139136 "
            "1099511627904 34359738432 4294967304 1 0 1970324836974592 131072 4294967297 4294967297 17179869188 0 "
            "8589934594 1 0 0 0 0 0 0 0 0 ";
        tilingContextPara.attrs_.at(groupListTypeIndex).attr_ = Ops::Transformer::AnyValue::CreateFrom<int64_t>(i);
        ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
    }
}

TEST_F(GroupedMatmulAddTiling, test_tiling_fp16_v2)
{
    optiling::GroupedMatmulAddCompileInfo compileInfo = {};
    gert::TilingContextPara tilingContextPara(
        "GroupedMatmulAdd", // op_name
        {                   // input info
         // shape都需要重复一次，比如shape为{16,16}，要填入{{16, 16}, {16, 16}}
         {{{1280, 345}, {1280, 345}}, ge::DT_FLOAT16, ge::FORMAT_ND},
         {{{1280, 567}, {1280, 567}}, ge::DT_FLOAT16, ge::FORMAT_ND},
         {{{2}, {2}}, ge::DT_INT64, ge::FORMAT_ND},
         {{{690, 567}, {690, 567}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        // output info
        {{{{690, 567}, {690, 567}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{"transpose_x", Ops::Transformer::AnyValue::CreateFrom<bool>(true)},
         {"transpose_weight", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
         {"group_type", Ops::Transformer::AnyValue::CreateFrom<int64_t>(2)},
         {"group_list_type", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)}},
        &compileInfo);
    int64_t expectTilingKey = 0;                       // tilngkey
    std::vector<size_t> expectWorkspaces = {33554432}; // workspace
    int groupListTypeMode = 2;
    int groupListTypeIndex = 3;
    string expectTilingData = "";
    for (int i = 0; i < groupListTypeMode; i++) {
        expectTilingData =
            "2 128 2 " + to_string(i) +
            " 1481763717121 5497558139447 1481763718400 5497558139136 "
            "1099511627904 34359738432 4294967304 1 0 1970324836974592 131072 4294967297 4294967297 17179869188 0 "
            "8589934594 1 0 0 0 0 0 0 0 0 ";
        tilingContextPara.attrs_.at(groupListTypeIndex).attr_ = Ops::Transformer::AnyValue::CreateFrom<int64_t>(i);
        ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
    }
}

TEST_F(GroupedMatmulAddTiling, ExpandedPathAcceptsLargerYBacking)
{
    optiling::GroupedMatmulAddCompileInfo compileInfo = {};
    gert::TilingContextPara context("GroupedMatmulAdd",
                                    {{{{17, 32}, {17, 32}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                     {{{32, 32}, {32, 32}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                     {{{2}, {2}}, ge::DT_INT64, ge::FORMAT_ND},
                                     {{{1120}, {1120}}, ge::DT_FLOAT16, ge::FORMAT_ND}},
                                    {{{{1120}, {1120}}, ge::DT_FLOAT16, ge::FORMAT_ND}},
                                    {{"transpose_x", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
                                     {"transpose_weight", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
                                     {"group_type", Ops::Transformer::AnyValue::CreateFrom<int64_t>(2)},
                                     {"group_list_type", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)}},
                                    &compileInfo);
    TilingInfo result;
    ASSERT_TRUE(ExecuteTiling(context, result));
    EXPECT_EQ(result.tilingKey, 6);
}

TEST_F(GroupedMatmulAddTiling, ExpandedPathRejectsTooSmallYBacking)
{
    optiling::GroupedMatmulAddCompileInfo compileInfo = {};
    gert::TilingContextPara context("GroupedMatmulAdd",
                                    {{{{17, 32}, {17, 32}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                     {{{32, 32}, {32, 32}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                     {{{2}, {2}}, ge::DT_INT64, ge::FORMAT_ND},
                                     {{{1087}, {1087}}, ge::DT_FLOAT16, ge::FORMAT_ND}},
                                    {{{{1087}, {1087}}, ge::DT_FLOAT16, ge::FORMAT_ND}},
                                    {{"transpose_x", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
                                     {"transpose_weight", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
                                     {"group_type", Ops::Transformer::AnyValue::CreateFrom<int64_t>(2)},
                                     {"group_list_type", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)}},
                                    &compileInfo);
    ExecuteTestCase(context, ge::GRAPH_FAILED);
}

TEST_F(GroupedMatmulAddTiling, ExpandedPathRejectsSchedulingOverflow)
{
    constexpr int64_t M = 2147483647;
    optiling::GroupedMatmulAddCompileInfo compileInfo = {};
    gert::TilingContextPara context("GroupedMatmulAdd",
                                    {{{{M, 16}, {M, 16}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                     {{{16, 65520}, {16, 65520}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                     {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND},
                                     {{{1, M, 65520}, {1, M, 65520}}, ge::DT_FLOAT, ge::FORMAT_ND}},
                                    {{{{1, M, 65520}, {1, M, 65520}}, ge::DT_FLOAT, ge::FORMAT_ND}},
                                    {{"transpose_x", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
                                     {"transpose_weight", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
                                     {"group_type", Ops::Transformer::AnyValue::CreateFrom<int64_t>(2)},
                                     {"group_list_type", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)}},
                                    &compileInfo);
    ExecuteTestCase(context, ge::GRAPH_FAILED);
}

namespace {
using Desc = gert::TilingContextPara::TensorDescription;
using Value = Ops::Transformer::AnyValue;

struct AdvancedTilingCase {
    string caseName;
    bool enable = true;
    bool expectSuccess = false;
    uint64_t expectTilingKey = 0UL;
    uint32_t aicNum = 8U;
    string xShape;
    string wShape;
    string groupShape;
    string yShape;
    ge::DataType xDtype = ge::DT_FLOAT16;
    ge::DataType yDtype = ge::DT_FLOAT;
    ge::Format wFormat = ge::FORMAT_ND;
    string attrsMode;
    uint32_t expectGroupNum = 0U;
    bool expectTail = false;
    bool loadError = false;
    string loadErrorMsg;
};

optiling::GMMCompileInfo MakeAdvancedCompileInfo(uint32_t aicNum)
{
    optiling::GMMCompileInfo info{};
    info.aicNum = aicNum;
    info.aivNum = aicNum * 2U;
    info.ubSize = 248UL * 1024UL;
    info.l1Size = 524288UL;
    info.l2Size = 134217728UL;
    info.l0CSize = 262144UL;
    info.l0ASize = 65536UL;
    info.l0BSize = 65536UL;
    info.socVersion = platform_ascendc::SocVersion::ASCEND950;
    info.npuArch = NpuArch::DAV_3510;
    return info;
}

Desc MakeTensorDesc(const std::vector<int64_t>& shape, ge::DataType dtype, ge::Format format = ge::FORMAT_ND)
{
    return Desc(ops::ut::MakeGertStorageShape(shape, shape), dtype, format);
}

std::vector<gert::TilingContextPara::OpAttr> MakeAttrs(const string& mode)
{
    if (mode == "noAttrs") {
        return {};
    }
    bool transposeX = true;
    bool transposeWeight = false;
    int64_t groupType = 2;
    if (mode == "default") {
        // Keep the default valid attributes.
    } else if (mode == "groupType0") {
        groupType = 0;
    } else if (mode == "transposeXFalse") {
        transposeX = false;
    } else if (mode == "transposeWeightTrue") {
        transposeWeight = true;
    } else {
        ADD_FAILURE() << "Unsupported attrsMode: " << mode;
    }
    return {{"transpose_x", Value::CreateFrom<bool>(transposeX)},
            {"transpose_weight", Value::CreateFrom<bool>(transposeWeight)},
            {"group_type", Value::CreateFrom<int64_t>(groupType)},
            {"group_list_type", Value::CreateFrom<int64_t>(0)}};
}

vector<AdvancedTilingCase> LoadCases()
{
    vector<AdvancedTilingCase> cases;
    const string csvPath = ops::ut::ResolveCsvPath("test_grouped_matmul_add_tiling.csv",
                                                   "gmm/grouped_matmul_add/tests/ut/op_host", __FILE__);
    ifstream in(csvPath);
    if (!in.is_open()) {
        AdvancedTilingCase tc;
        tc.caseName = "csv_load_error";
        tc.loadError = true;
        tc.loadErrorMsg = "Failed to open CSV: " + csvPath;
        cases.emplace_back(tc);
        return cases;
    }
    string line;
    bool headerSkipped = false;
    size_t lineNo = 0U;
    while (getline(in, line)) {
        ++lineNo;
        if (ops::ut::Trim(line).empty()) {
            continue;
        }
        vector<string> cols;
        ops::ut::SplitStr2Vec(line, ",", cols);
        if (!headerSkipped) {
            headerSkipped = true;
            continue;
        }
        if (cols.size() != 15U) {
            AdvancedTilingCase tc;
            tc.caseName = "csv_parse_error_line_" + to_string(lineNo);
            tc.loadError = true;
            tc.loadErrorMsg =
                "Invalid CSV line " + to_string(lineNo) + ": expected 15 columns, got " + to_string(cols.size());
            cases.emplace_back(tc);
            continue;
        }
        try {
            AdvancedTilingCase tc;
            tc.caseName = ops::ut::Trim(cols[0]);
            tc.enable = ops::ut::ParseBool(cols[1]);
            tc.expectSuccess = ops::ut::ParseBool(cols[2]);
            tc.expectTilingKey = static_cast<uint64_t>(stoull(ops::ut::Trim(cols[3])));
            tc.aicNum = static_cast<uint32_t>(stoul(ops::ut::Trim(cols[4])));
            tc.xShape = ops::ut::Trim(cols[5]);
            tc.wShape = ops::ut::Trim(cols[6]);
            tc.groupShape = ops::ut::Trim(cols[7]);
            tc.yShape = ops::ut::Trim(cols[8]);
            tc.xDtype = ops::ut::ParseGeDtype(cols[9]);
            tc.yDtype = ops::ut::ParseGeDtype(cols[10]);
            tc.wFormat = ops::ut::ParseGeFormat(cols[11]);
            tc.attrsMode = ops::ut::Trim(cols[12]);
            tc.expectGroupNum = static_cast<uint32_t>(stoul(ops::ut::Trim(cols[13])));
            tc.expectTail = ops::ut::ParseBool(cols[14]);
            cases.emplace_back(tc);
        } catch (const std::exception& error) {
            AdvancedTilingCase tc;
            tc.caseName = "csv_parse_error_line_" + to_string(lineNo);
            tc.loadError = true;
            tc.loadErrorMsg = ops::ut::BuildCsvParseErrorMessage(csvPath, lineNo, cols[0], error);
            cases.emplace_back(tc);
        }
    }
    if (cases.empty()) {
        AdvancedTilingCase tc;
        tc.caseName = "csv_empty_error";
        tc.loadError = true;
        tc.loadErrorMsg = "No test cases in CSV: " + csvPath;
        cases.emplace_back(tc);
    }
    return cases;
}

class GroupedMatmulAddAdvancedTilingTest : public testing::TestWithParam<AdvancedTilingCase> {};

TEST_P(GroupedMatmulAddAdvancedTilingTest, RunCase)
{
    const auto& tc = GetParam();
    if (tc.loadError) {
        FAIL() << tc.loadErrorMsg;
    }
    if (!tc.enable) {
        GTEST_SKIP() << "Skip disabled case: " << tc.caseName;
    }
    optiling::GMMCompileInfo compileInfo = MakeAdvancedCompileInfo(tc.aicNum);
    gert::TilingContextPara context("GroupedMatmulAdd",
                                    {MakeTensorDesc(ops::ut::ParseDims(tc.xShape), tc.xDtype),
                                     MakeTensorDesc(ops::ut::ParseDims(tc.wShape), tc.xDtype, tc.wFormat),
                                     MakeTensorDesc(ops::ut::ParseDims(tc.groupShape), ge::DT_INT64),
                                     MakeTensorDesc(ops::ut::ParseDims(tc.yShape), tc.yDtype)},
                                    {MakeTensorDesc(ops::ut::ParseDims(tc.yShape), tc.yDtype)}, MakeAttrs(tc.attrsMode),
                                    &compileInfo, "3510", tc.aicNum, compileInfo.ubSize);
    if (!tc.expectSuccess) {
        ExecuteTestCase(context, ge::GRAPH_FAILED);
        return;
    }
    TilingInfo result;
    ASSERT_TRUE(ExecuteTiling(context, result)) << "case=" << tc.caseName;
    EXPECT_EQ(result.tilingKey, tc.expectTilingKey) << "case=" << tc.caseName;
    ASSERT_EQ(result.tilingDataSize, sizeof(GroupedMatmulAdd::GmmAddTilingDataParams)) << "case=" << tc.caseName;
    const auto* data = reinterpret_cast<const GroupedMatmulAdd::GmmAddTilingDataParams*>(result.tilingData.get());
    EXPECT_EQ(data->gmmAddParams.groupNum, tc.expectGroupNum) << "case=" << tc.caseName;
    if (tc.expectTail) {
        EXPECT_GT(data->gmmAddParams.mTailCnt, 1U) << "case=" << tc.caseName;
        EXPECT_GT(data->gmmAddParams.nTailCnt, 1U) << "case=" << tc.caseName;
    } else {
        EXPECT_EQ(data->gmmAddParams.mTailCnt, 1U) << "case=" << tc.caseName;
        EXPECT_EQ(data->gmmAddParams.nTailCnt, 1U) << "case=" << tc.caseName;
    }
}

INSTANTIATE_TEST_SUITE_P(GroupedMatmulAddTilingAdvanced, GroupedMatmulAddAdvancedTilingTest,
                         testing::ValuesIn(LoadCases()), [](const testing::TestParamInfo<AdvancedTilingCase>& info) {
                             return ops::ut::MakeSafeParamName(info.param.caseName);
                         });
} // namespace

TEST_F(GroupedMatmulAddTiling, AdvancedCompileInfoInitCoversNullAndValid)
{
    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    optiling::GMMCompileInfo compileInfo{};
    EXPECT_EQ(optiling::gmm_add_advanced::InitCompileInfo(nullptr, nullptr), ge::GRAPH_FAILED);
    EXPECT_EQ(optiling::gmm_add_advanced::InitCompileInfo(&platformInfo, nullptr), ge::GRAPH_FAILED);
    EXPECT_EQ(optiling::gmm_add_advanced::InitCompileInfo(&platformInfo, &compileInfo), ge::GRAPH_SUCCESS);
    EXPECT_EQ(optiling::gmm_add_advanced::InitCompileInfo(static_cast<gert::TilingParseContext*>(nullptr)),
              ge::GRAPH_FAILED);
}

TEST_F(GroupedMatmulAddTiling, AdvancedTilingParseInitializesCompileInfo)
{
    optiling::GMMCompileInfo compileInfo{};
    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    std::map<std::string, std::string> socInfos = {
        {"ai_core_cnt", "8"}, {"l2_size", "33554432"}, {"core_type_list", "AICore"}};
    std::map<std::string, std::string> aicoreSpec = {{"ub_size", "253952"},
                                                     {"l1_size", "524288"},
                                                     {"l0_a_size", "65536"},
                                                     {"l0_b_size", "65536"},
                                                     {"l0_c_size", "262144"}};
    std::map<std::string, std::string> versions = {{"NpuArch", "3510"}, {"Short_SoC_version", "Ascend950"}};
    platformInfo.SetPlatformRes("SoCInfo", socInfos);
    platformInfo.SetPlatformRes("AICoreSpec", aicoreSpec);
    platformInfo.SetPlatformRes("version", versions);
    const char* compileJsonStr = "{}";
    gert::OpTilingParseContextBuilder builder;
    builder.OpType("GroupedMatmulAdd")
        .OpName("GroupedMatmulAdd")
        .IONum(4, 1)
        .CompiledJson(compileJsonStr)
        .CompiledInfo(reinterpret_cast<void*>(&compileInfo))
        .PlatformInfo(reinterpret_cast<void*>(&platformInfo));
    auto holder = builder.Build();
    auto parseContext = holder.GetContext();
    auto spaceRegistry = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
    ASSERT_NE(spaceRegistry, nullptr);
    auto opImpl = spaceRegistry->GetOpImpl("GroupedMatmulAdd");
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->tiling_parse, nullptr);
    auto ret = opImpl->tiling_parse(reinterpret_cast<gert::KernelContext*>(parseContext));
    EXPECT_EQ(ret, ge::GRAPH_SUCCESS);
    EXPECT_EQ(compileInfo.aicNum, 8U);
    EXPECT_EQ(compileInfo.ubSize, 253952UL);
    EXPECT_EQ(compileInfo.l1Size, 524288UL);
}

TEST_F(GroupedMatmulAddTiling, LegacyRejectsUnsupportedDtypeAndCoversStepBranch)
{
    optiling::GroupedMatmulAddCompileInfo compileInfo = {};
    gert::TilingContextPara context("GroupedMatmulAdd",
                                    {{{{1280, 345}, {1280, 345}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     {{{1280, 567}, {1280, 567}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     {{{2}, {2}}, ge::DT_INT64, ge::FORMAT_ND},
                                     {{{690, 567}, {690, 567}}, ge::DT_FLOAT, ge::FORMAT_ND}},
                                    {{{{690, 567}, {690, 567}}, ge::DT_FLOAT, ge::FORMAT_ND}}, &compileInfo);
    ExecuteTestCase(context, ge::GRAPH_FAILED);

    gert::TilingContextPara stepContext("GroupedMatmulAdd",
                                        {{{{16, 16}, {16, 16}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                         {{{16, 16}, {16, 16}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                         {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND},
                                         {{{1, 16, 16}, {1, 16, 16}}, ge::DT_FLOAT, ge::FORMAT_ND}},
                                        {{{{1, 16, 16}, {1, 16, 16}}, ge::DT_FLOAT, ge::FORMAT_ND}},
                                        {{"transpose_x", Ops::Transformer::AnyValue::CreateFrom<bool>(true)},
                                         {"transpose_weight", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
                                         {"group_type", Ops::Transformer::AnyValue::CreateFrom<int64_t>(2)}},
                                        &compileInfo);
    TilingInfo result;
    ASSERT_TRUE(ExecuteTiling(stepContext, result));

    gert::TilingContextPara equalBlockContext(
        "GroupedMatmulAdd",
        {{{{64, 512}, {64, 512}}, ge::DT_FLOAT16, ge::FORMAT_ND},
         {{{64, 256}, {64, 256}}, ge::DT_FLOAT16, ge::FORMAT_ND},
         {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND},
         {{{1, 512, 256}, {1, 512, 256}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{{{1, 512, 256}, {1, 512, 256}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{"transpose_x", Ops::Transformer::AnyValue::CreateFrom<bool>(true)},
         {"transpose_weight", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
         {"group_type", Ops::Transformer::AnyValue::CreateFrom<int64_t>(2)}},
        &compileInfo);
    equalBlockContext.socInfoString_ =
        R"({"hardware_info":{"CORE_NUM":32,"cube_core_cnt":32,"vector_core_cnt":64,"UB_SIZE":262144,"L1_SIZE":524288,"L0A_SIZE":65536,"L0B_SIZE":65536,"L0C_SIZE":262144}})";
    TilingInfo equalResult;
    ASSERT_TRUE(ExecuteTiling(equalBlockContext, equalResult));
}
