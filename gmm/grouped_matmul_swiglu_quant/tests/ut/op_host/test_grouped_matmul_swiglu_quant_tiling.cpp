/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file test_moe_gating_top_k_tiling.cpp
 * \brief
 */

#include <iostream>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include <fstream>
#include <map>
#include <string>
#include "base/registry/op_impl_space_registry_v2.h"
#include "op_tiling_parse_context_builder.h"
#include "platform/platform_infos_def.h"
#include "gmm_csv_ge_parse_utils.h"
#include "../../../op_host/grouped_matmul_swiglu_quant_tiling.h"

using namespace std;

class GroupedMatmulSwigluQuantTiling_TEST : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "GroupedMatmulSwigluQuantTiling_TEST SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "GroupedMatmulSwigluQuantTiling_TEST TearDown" << std::endl;
    }
};

struct GMMSwigluCompileInfo_ {
    uint64_t ubSize_ = 192 * 1024;
    uint32_t aicNum_ = 20;
    uint32_t baseM_ = 128;
    uint32_t baseN_ = 256;
};

TEST_F(GroupedMatmulSwigluQuantTiling_TEST, grouped_matmul_swiglu_quant_tiling_succ_01)
{
    GMMSwigluCompileInfo_ compileInfo;
    gert::TilingContextPara tilingContextPara(
        "GroupedMatmulSwigluQuant",
        {
            {{{16, 256}, {16, 256}}, ge::DT_INT8, ge::FORMAT_ND},                 // x
            {{{4, 256, 512}, {4, 256, 512}}, ge::DT_INT8, ge::FORMAT_FRACTAL_NZ}, // weight
            {{{4, 512}, {4, 512}}, ge::DT_FLOAT, ge::FORMAT_ND},                  // weightScale
            {{{16}, {16}}, ge::DT_FLOAT, ge::FORMAT_ND},                          // xscale
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},                              // weightAssistMatrix
            {{{4}, {4}}, ge::DT_FLOAT, ge::FORMAT_ND},                            // groupList
        },
        {
            {{{16, 256}, {16, 256}}, ge::DT_INT8, ge::FORMAT_ND}, // y
            {{{16}, {16}}, ge::DT_FLOAT, ge::FORMAT_ND}           // yscale
        },
        {{"is_enable_weight_assistance_matri", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
         {"dequant_mod", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)}},
        &compileInfo);
    uint64_t expectTilingKey = 0;
    string expectTilingData = "85899345924 2199023255808 549755813904 70368744177920 0 1 17179869225 512 68719476737 "
                              "1099511628288 549755814144 1099511628032 1099511627904 4294967552 4294967297 1 0 "
                              "211106232532992 131072 4294967297 4294967297 4294967297 0 8589934594 1 0 0 0 0 0 0 0 0 ";
    std::vector<size_t> expectWorkspaces = {16809984};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(GroupedMatmulSwigluQuantTiling_TEST, grouped_matmul_swiglu_quant_tiling_succ_02)
{
    GMMSwigluCompileInfo_ compileInfo;
    gert::TilingContextPara tilingContextPara(
        "GroupedMatmulSwigluQuant",
        {
            {{{1024, 256}, {16, 256}}, ge::DT_INT8, ge::FORMAT_ND},           // x
            {{{16, 256, 4096}, {16, 256, 4096}}, ge::DT_INT8, ge::FORMAT_ND}, // weight
            {{{16, 512}, {16, 512}}, ge::DT_FLOAT, ge::FORMAT_ND},            // weightScale
            {{{1024}, {1024}}, ge::DT_FLOAT, ge::FORMAT_ND},                  // xscale
            {{{16, 4096}, {16, 4096}}, ge::DT_FLOAT, ge::FORMAT_ND},          // weightAssistMatrix
            {{{16}, {16}}, ge::DT_FLOAT, ge::FORMAT_ND},                      // groupList
        },
        {
            {{{1024, 2048}, {1024, 2048}}, ge::DT_INT8, ge::FORMAT_ND}, // y
            {{{1024}, {1024}}, ge::DT_FLOAT, ge::FORMAT_ND}             // yscale
        },
        {{"is_enable_weight_assistance_matri", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
         {"dequant_mod", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)}},
        &compileInfo);
    uint64_t expectTilingKey = 0;
    string expectTilingData = "85899345936 17592186044672 549755813904 8796093022464 0 1 68719476740 4096 68719476737 "
                              "1099511631872 549755814144 1099511628032 1099511627904 4294967552 4294967297 1 0 "
                              "211106232532992 131072 4294967297 4294967297 4294967297 0 8589934594 1 0 0 0 0 0 0 0 0 ";
    std::vector<size_t> expectWorkspaces = {17039360};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(GroupedMatmulSwigluQuantTiling_TEST, grouped_matmul_swiglu_quant_tiling_succ_03)
{
    GMMSwigluCompileInfo_ compileInfo;
    gert::TilingContextPara tilingContextPara(
        "GroupedMatmulSwigluQuant",
        {
            {{{1024, 256}, {16, 256}}, ge::DT_INT8, ge::FORMAT_ND},           // x
            {{{16, 256, 4096}, {16, 256, 4096}}, ge::DT_INT4, ge::FORMAT_ND}, // weight
            {{{16, 512}, {16, 512}}, ge::DT_FLOAT, ge::FORMAT_ND},            // weightScale
            {{{1024}, {1024}}, ge::DT_FLOAT, ge::FORMAT_ND},                  // xscale
            {{{16, 4096}, {16, 4096}}, ge::DT_FLOAT, ge::FORMAT_ND},          // weightAssistMatrix
            {{{16}, {16}}, ge::DT_FLOAT, ge::FORMAT_ND},                      // groupList
        },
        {
            {{{1024, 2048}, {1024, 2048}}, ge::DT_INT8, ge::FORMAT_ND}, // y
            {{{1024}, {1024}}, ge::DT_FLOAT, ge::FORMAT_ND}             // yscale
        },
        {{"is_enable_weight_assistance_matri", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
         {"dequant_mod", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)}},
        &compileInfo);
    uint64_t expectTilingKey = 2;
    string expectTilingData =
        "85899345936 17592186044672 549755813904 2190433321216 287104476245130240 1 68719476740 4096 68719476737 "
        "1099511631872 549755814144 1099511628032 1099511627904 34359738624 4294967304 1 0 211106232532992 131072 "
        "4294967297 4294967297 17179869188 0 8589934594 1 0 0 0 0 0 0 0 0 ";
    std::vector<size_t> expectWorkspaces = {83885056};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

// N 非 32 倍时 host 侧不拦截(兼容性考虑),告警放行,tiling 正常执行返回 GRAPH_SUCCESS
TEST_F(GroupedMatmulSwigluQuantTiling_TEST, grouped_matmul_swiglu_quant_tiling_n_not_multiple_of_32_pass_01)
{
    GMMSwigluCompileInfo_ compileInfo;
    // ND weight [E, K, N] 取 dim2 作 N, N = 2064 非 32 倍(2064 % 32 = 16), 告警后应放行
    gert::TilingContextPara tilingContextPara(
        "GroupedMatmulSwigluQuant",
        {
            {{{1024, 256}, {16, 256}}, ge::DT_INT8, ge::FORMAT_ND},           // x
            {{{16, 256, 2064}, {16, 256, 2064}}, ge::DT_INT8, ge::FORMAT_ND}, // weight
            {{{16, 1032}, {16, 1032}}, ge::DT_FLOAT, ge::FORMAT_ND},          // weightScale
            {{{1024}, {1024}}, ge::DT_FLOAT, ge::FORMAT_ND},                  // xscale
            {{{16, 4096}, {16, 4096}}, ge::DT_FLOAT, ge::FORMAT_ND},          // weightAssistMatrix
            {{{16}, {16}}, ge::DT_FLOAT, ge::FORMAT_ND},                      // groupList
        },
        {
            {{{1024, 2064}, {1024, 2064}}, ge::DT_INT8, ge::FORMAT_ND}, // y
            {{{1024}, {1024}}, ge::DT_FLOAT, ge::FORMAT_ND}             // yscale
        },
        {{"is_enable_weight_assistance_matri", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
         {"dequant_mod", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)}},
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS);
}

namespace {
using Desc = gert::TilingContextPara::TensorDescription;
using Value = Ops::Transformer::AnyValue;

struct SwigluQuantTilingCase {
    string caseName;
    bool enable = true;
    bool expectSuccess = false;
    int64_t expectTilingKey = -1;
    string xShape;
    string weightShape;
    string weightStorageShape;
    ge::DataType weightDtype = ge::DT_INT8;
    ge::Format weightFormat = ge::FORMAT_ND;
    string weightScaleShape;
    ge::DataType weightScaleDtype = ge::DT_FLOAT;
    string xScaleShape;
    string groupListShape;
    string yShape;
    string yScaleShape;
    bool loadError = false;
    string loadErrorMsg;
};

Desc MakeNdDesc(const std::vector<int64_t>& shape, ge::DataType dtype, ge::Format format = ge::FORMAT_ND)
{
    return Desc(ops::ut::MakeGertStorageShape(shape, shape), dtype, format);
}

Desc MakeStorageDesc(const std::vector<int64_t>& originShape, const std::vector<int64_t>& storageShape,
                     ge::DataType dtype, ge::Format format)
{
    return Desc(ops::ut::MakeGertStorageShape(originShape, storageShape), dtype, format);
}

vector<SwigluQuantTilingCase> LoadCases()
{
    vector<SwigluQuantTilingCase> cases;
    const string csvPath = ops::ut::ResolveCsvPath("test_grouped_matmul_swiglu_quant_tiling.csv",
                                                   "gmm/grouped_matmul_swiglu_quant/tests/ut/op_host", __FILE__);
    ifstream in(csvPath);
    if (!in.is_open()) {
        SwigluQuantTilingCase tc;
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
            SwigluQuantTilingCase tc;
            tc.caseName = "csv_parse_error_line_" + to_string(lineNo);
            tc.loadError = true;
            tc.loadErrorMsg =
                "Invalid CSV line " + to_string(lineNo) + ": expected 15 columns, got " + to_string(cols.size());
            cases.emplace_back(tc);
            continue;
        }
        try {
            SwigluQuantTilingCase tc;
            tc.caseName = ops::ut::Trim(cols[0]);
            tc.enable = ops::ut::ParseBool(cols[1]);
            tc.expectSuccess = ops::ut::ParseBool(cols[2]);
            tc.expectTilingKey = stoll(ops::ut::Trim(cols[3]));
            tc.xShape = ops::ut::Trim(cols[4]);
            tc.weightShape = ops::ut::Trim(cols[5]);
            tc.weightStorageShape = ops::ut::Trim(cols[6]);
            tc.weightDtype = ops::ut::ParseGeDtype(cols[7]);
            tc.weightFormat = ops::ut::ParseGeFormat(cols[8]);
            tc.weightScaleShape = ops::ut::Trim(cols[9]);
            tc.weightScaleDtype = ops::ut::ParseGeDtype(cols[10]);
            tc.xScaleShape = ops::ut::Trim(cols[11]);
            tc.groupListShape = ops::ut::Trim(cols[12]);
            tc.yShape = ops::ut::Trim(cols[13]);
            tc.yScaleShape = ops::ut::Trim(cols[14]);
            cases.emplace_back(tc);
        } catch (const std::exception& error) {
            SwigluQuantTilingCase tc;
            tc.caseName = "csv_parse_error_line_" + to_string(lineNo);
            tc.loadError = true;
            tc.loadErrorMsg = ops::ut::BuildCsvParseErrorMessage(csvPath, lineNo, cols[0], error);
            cases.emplace_back(tc);
        }
    }
    if (cases.empty()) {
        SwigluQuantTilingCase tc;
        tc.caseName = "csv_empty_error";
        tc.loadError = true;
        tc.loadErrorMsg = "No test cases in CSV: " + csvPath;
        cases.emplace_back(tc);
    }
    return cases;
}

class GroupedMatmulSwigluQuantCsvTilingTest : public testing::TestWithParam<SwigluQuantTilingCase> {};

TEST_P(GroupedMatmulSwigluQuantCsvTilingTest, RunCase)
{
    const auto& tc = GetParam();
    if (tc.loadError) {
        FAIL() << tc.loadErrorMsg;
    }
    if (!tc.enable) {
        GTEST_SKIP() << "Skip disabled case: " << tc.caseName;
    }
    GMMSwigluCompileInfo_ compileInfo;
    const auto xShape = ops::ut::ParseDims(tc.xShape);
    const auto weightShape = ops::ut::ParseDims(tc.weightShape);
    const auto weightStorage = ops::ut::ParseDims(tc.weightStorageShape);
    const auto weightDesc = weightStorage.empty() ?
                                MakeNdDesc(weightShape, tc.weightDtype, tc.weightFormat) :
                                MakeStorageDesc(weightShape, weightStorage, tc.weightDtype, tc.weightFormat);
    gert::TilingContextPara context(
        "GroupedMatmulSwigluQuant",
        {MakeNdDesc(xShape, ge::DT_INT8), weightDesc,
         MakeNdDesc(ops::ut::ParseDims(tc.weightScaleShape), tc.weightScaleDtype),
         MakeNdDesc(ops::ut::ParseDims(tc.xScaleShape), ge::DT_FLOAT), MakeNdDesc({}, ge::DT_FLOAT),
         MakeNdDesc(ops::ut::ParseDims(tc.groupListShape), ge::DT_INT64)},
        {MakeNdDesc(ops::ut::ParseDims(tc.yShape), ge::DT_INT8),
         MakeNdDesc(ops::ut::ParseDims(tc.yScaleShape), ge::DT_FLOAT)},
        {{"is_enable_weight_assistance_matri", Value::CreateFrom<int64_t>(1)},
         {"dequant_mod", Value::CreateFrom<int64_t>(0)}},
        &compileInfo);
    TilingInfo result;
    if (!tc.expectSuccess) {
        ExecuteTestCase(context, ge::GRAPH_FAILED);
        return;
    }
    ASSERT_TRUE(ExecuteTiling(context, result)) << "case=" << tc.caseName;
    if (tc.expectTilingKey >= 0) {
        EXPECT_EQ(result.tilingKey, tc.expectTilingKey) << "case=" << tc.caseName;
    }
}
} // namespace

TEST_F(GroupedMatmulSwigluQuantTiling_TEST, tiling_parse_initializes_compile_info)
{
    GMMSwigluCompileInfo_ compileInfo;
    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    std::map<std::string, std::string> socInfos = {
        {"ai_core_cnt", "20"}, {"l2_size", "134217728"}, {"core_type_list", "AICore"}};
    std::map<std::string, std::string> aicoreSpec = {{"ub_size", "196608"},
                                                     {"l1_size", "524288"},
                                                     {"l0_a_size", "65536"},
                                                     {"l0_b_size", "65536"},
                                                     {"l0_c_size", "131072"}};
    platformInfo.SetPlatformRes("SoCInfo", socInfos);
    platformInfo.SetPlatformRes("AICoreSpec", aicoreSpec);
    const char* compileJsonStr = "{}";
    gert::OpTilingParseContextBuilder builder;
    builder.OpType("GroupedMatmulSwigluQuant")
        .OpName("GroupedMatmulSwigluQuant")
        .IONum(6, 2)
        .CompiledJson(compileJsonStr)
        .CompiledInfo(reinterpret_cast<void*>(&compileInfo))
        .PlatformInfo(reinterpret_cast<void*>(&platformInfo));
    auto holder = builder.Build();
    auto parseContext = holder.GetContext();
    auto spaceRegistry = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
    ASSERT_NE(spaceRegistry, nullptr);
    auto opImpl = spaceRegistry->GetOpImpl("GroupedMatmulSwigluQuant");
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->tiling_parse, nullptr);
    auto ret = opImpl->tiling_parse(reinterpret_cast<gert::KernelContext*>(parseContext));
    EXPECT_EQ(ret, ge::GRAPH_SUCCESS);
    EXPECT_EQ(compileInfo.aicNum_, 20U);
}

namespace {
INSTANTIATE_TEST_SUITE_P(GroupedMatmulSwigluQuantCsvTiling, GroupedMatmulSwigluQuantCsvTilingTest,
                         testing::ValuesIn(LoadCases()), [](const testing::TestParamInfo<SwigluQuantTilingCase>& info) {
                             return ops::ut::MakeSafeParamName(info.param.caseName);
                         });
} // namespace
