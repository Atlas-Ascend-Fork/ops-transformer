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
 * \file test_grouped_matmul_swiglu_quant_v2_tiling.cpp
 * \brief CSV-driven unit tests for grouped_matmul_swiglu_quant_v2 tiling.
 */

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "../../../../common/cgmct/epilogue/cgmct_block_epilogue_swiglu_mx_quant.h"
#include "../../../op_host/op_tiling/arch35/grouped_matmul_swiglu_quant_v2_kgroup_tiling.h"
#include "../../../op_host/op_tiling/grouped_matmul_swiglu_quant_v2_base_tiling.h"
#include "../../../op_host/op_tiling/grouped_matmul_swiglu_quant_v2_fusion_tiling.h"
#include "../../../op_host/op_tiling/grouped_matmul_swiglu_quant_v2_tiling.h"
#include "../../../op_kernel/arch35/grouped_matmul_swiglu_quant_v2_tensor_api_tiling_data.h"
#include "../../../op_kernel/arch35/weight_quant_asw/grouped_matmul_swiglu_quant_v2_weight_quant_asw_tiling_data.h"
#include "../../../op_kernel/arch35/weight_quant_basic_block/grouped_matmul_swiglu_quant_v2_weight_quant_tiling_data.h"
#include "../../../op_kernel/arch35/weight_quant_basic_block/grouped_matmul_swiglu_quant_v2_weight_quant_tiling_key.h"
#include "securec.h"
#include "tiling_case_executor.h"
#include "gmm_csv_ge_parse_utils.h"
#include "op_tiling_parse_context_builder.h"
#include "base/registry/op_impl_space_registry_v2.h"
#include "platform/platform_infos_def.h"

using namespace std;
using namespace ge;
using namespace optiling;

namespace {

using ops::ut::ParseBool;
using ops::ut::SplitStr2Vec;
using ops::ut::Trim;

struct TensorDescParam {
    vector<int64_t> originDims;
    vector<int64_t> storageDims;
    ge::DataType dtype = ge::DT_UNDEFINED;
    ge::Format format = ge::FORMAT_ND;
};

constexpr float DEFAULT_CLAMP_LIMIT = 7.0F;
constexpr float DEFAULT_GLU_ALPHA = 1.702F;
constexpr float DEFAULT_GLU_BIAS = 1.0F;
constexpr size_t kInputTensorCount = 8U;
constexpr size_t kOutputTensorCount = 2U;
constexpr size_t kTensorFieldCount = 4U;
constexpr size_t kScalarFieldCount = 19U;
constexpr size_t kCsvColumnCount = kScalarFieldCount + (kInputTensorCount + kOutputTensorCount) * kTensorFieldCount;

vector<string> ParseListField(const string& value)
{
    vector<string> items;
    const string trimmed = Trim(value);
    if (trimmed.empty() || trimmed == "NONE") {
        return items;
    }
    SplitStr2Vec(trimmed, ";", items);
    for (auto& item : items) {
        item = Trim(item);
    }
    return items;
}

const string& GetRepeatedField(const vector<string>& items, size_t index, const char* fieldName)
{
    if (items.empty()) {
        throw invalid_argument(string(fieldName) + " list is empty");
    }
    if (items.size() == 1U) {
        return items[0];
    }
    if (index >= items.size()) {
        throw invalid_argument(string(fieldName) + " list size does not match origin list size");
    }
    return items[index];
}

vector<TensorDescParam> ParseTensorDescList(const string& origin, const string& storage, const string& dtype,
                                            const string& format)
{
    const vector<string> originList = ParseListField(origin);
    if (originList.empty()) {
        return {};
    }

    const vector<string> storageList = ParseListField(storage);
    const vector<string> dtypeList = ParseListField(dtype);
    const vector<string> formatList = ParseListField(format);
    vector<TensorDescParam> tensors;
    tensors.reserve(originList.size());
    for (size_t i = 0; i < originList.size(); ++i) {
        tensors.push_back({ops::ut::ParseDims(originList[i]),
                           ops::ut::ParseDims(GetRepeatedField(storageList, i, "storage")),
                           ops::ut::ParseGeDtype(GetRepeatedField(dtypeList, i, "dtype")),
                           ops::ut::ParseGeFormat(GetRepeatedField(formatList, i, "format"))});
    }
    return tensors;
}

struct GroupedMatmulSwigluQuantV2TilingCase {
    gert::TilingContextPara BuildContext(optiling::GMMSwigluV2CompileInfo* compileInfoForRun) const
    {
        *compileInfoForRun = compileInfo;
        vector<int64_t> tuningConfigVec = ops::ut::ParseDims(tuningConfig, {});
        if (tuningConfigVec.empty()) {
            tuningConfigVec = {0};
        }
        vector<uint32_t> inputInstanceNum;
        vector<uint32_t> outputInstanceNum;
        return gert::TilingContextPara(
            "GroupedMatmulSwigluQuantV2", BuildTensorDescs(inputs, inputInstanceNum),
            BuildTensorDescs(outputs, outputInstanceNum),
            {
                {"dequant_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(dequantMode)},
                {"dequant_dtype", Ops::Transformer::AnyValue::CreateFrom<int64_t>(dequantDtype)},
                {"quant_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(quantMode)},
                {"quant_dtype", Ops::Transformer::AnyValue::CreateFrom<int64_t>(quantDtype)},
                {"transpose_weight", Ops::Transformer::AnyValue::CreateFrom<bool>(transposeWeight)},
                {"group_list_type", Ops::Transformer::AnyValue::CreateFrom<int64_t>(groupListType)},
                {"tuning_config", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>(tuningConfigVec)},
                {"swiglu_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
                {"clamp_limit", Ops::Transformer::AnyValue::CreateFrom<float>(DEFAULT_CLAMP_LIMIT)},
                {"glu_alpha", Ops::Transformer::AnyValue::CreateFrom<float>(DEFAULT_GLU_ALPHA)},
                {"glu_bias", Ops::Transformer::AnyValue::CreateFrom<float>(DEFAULT_GLU_BIAS)},
                {"round_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("rint")},
                {"scale_alg", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
                {"dst_type_max", Ops::Transformer::AnyValue::CreateFrom<float>(0.0F)},
            },
            inputInstanceNum, outputInstanceNum, compileInfoForRun, socVersion, compileInfoForRun->aicNum_,
            compileInfoForRun->ubSize_);
    }

    void Run() const
    {
        if (!enable) {
            return;
        }
        auto compileInfoForRun = compileInfo;
        auto tilingContextPara = BuildContext(&compileInfoForRun);
        if (expectSuccess) {
            TilingInfo tilingInfo;
            ExecuteTiling(tilingContextPara, tilingInfo);
            EXPECT_EQ(tilingInfo.tilingKey, expectTilingKey);
            return;
        } else {
            ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
        }
    }

    string socVersion;
    string caseName;
    bool enable = true;
    string prefix;
    bool expectSuccess = false;
    int64_t expectTilingKey = 0;
    optiling::GMMSwigluV2CompileInfo compileInfo;
    array<vector<TensorDescParam>, kInputTensorCount> inputs;
    array<vector<TensorDescParam>, kOutputTensorCount> outputs;
    int64_t dequantMode = 0;
    int64_t dequantDtype = 0;
    int64_t quantMode = 0;
    int64_t quantDtype = 0;
    bool transposeWeight = false;
    int64_t groupListType = 0;
    string tuningConfig;

private:
    template <size_t N>
    static vector<gert::TilingContextPara::TensorDescription> BuildTensorDescs(
        const array<vector<TensorDescParam>, N>& tensors, vector<uint32_t>& instanceNum)
    {
        vector<gert::TilingContextPara::TensorDescription> descs;
        for (const auto& tensorList : tensors) {
            instanceNum.push_back(static_cast<uint32_t>(tensorList.size()));
            for (const auto& tensor : tensorList) {
                descs.emplace_back(ops::ut::MakeGertStorageShape(tensor.originDims, tensor.storageDims), tensor.dtype,
                                   tensor.format);
            }
        }
        return descs;
    }
};

vector<GroupedMatmulSwigluQuantV2TilingCase> LoadCases(const string& socVersion)
{
    vector<GroupedMatmulSwigluQuantV2TilingCase> cases;
    string csvPath = ops::ut::ResolveCsvPath("test_grouped_matmul_swiglu_quant_v2_tiling.csv",
                                             "gmm/grouped_matmul_swiglu_quant_v2/tests/ut/op_host", __FILE__);
    ifstream csvData(csvPath, ios::in);
    if (!csvData.is_open()) {
        cout << "cannot open case file " << csvPath << endl;
        return cases;
    }

    string line;
    size_t lineNo = 0U;
    while (getline(csvData, line)) {
        ++lineNo;
        if (line.empty() || line[0] == '#') {
            continue;
        }
        vector<string> items;
        SplitStr2Vec(line, ",", items);
        if (items.empty() || items[0] == "socVersion") {
            continue;
        }
        const string caseName = items.size() > 1U ? Trim(items[1]) : "";
        if (items.size() != kCsvColumnCount) {
            ADD_FAILURE() << ops::ut::BuildCsvParseErrorMessage(
                csvPath, lineNo, caseName,
                invalid_argument("csv column count is " + to_string(items.size()) + ", expect " +
                                 to_string(kCsvColumnCount)));
            continue;
        }

        try {
            size_t idx = 0;
            GroupedMatmulSwigluQuantV2TilingCase tc;
            tc.socVersion = Trim(items[idx++]);
            if (tc.socVersion != socVersion) {
                continue;
            }
            tc.caseName = Trim(items[idx++]);
            tc.enable = ParseBool(Trim(items[idx++]));
            if (!tc.enable) {
                continue;
            }
            tc.prefix = Trim(items[idx++]);
            tc.expectSuccess = ParseBool(Trim(items[idx++]));
            tc.expectTilingKey = stoll(Trim(items[idx++]));

            tc.compileInfo = {
                static_cast<uint64_t>(stoull(Trim(items[idx++]))), static_cast<uint32_t>(stoul(Trim(items[idx++]))),
                static_cast<uint32_t>(stoul(Trim(items[idx++]))),  static_cast<uint32_t>(stoul(Trim(items[idx++]))),
                static_cast<uint32_t>(stoul(Trim(items[idx++]))),  ParseBool(Trim(items[idx++])),
            };

            for (size_t tensorIdx = 0; tensorIdx < kInputTensorCount; ++tensorIdx) {
                tc.inputs[tensorIdx] = ParseTensorDescList(Trim(items[idx]), Trim(items[idx + 1U]),
                                                           Trim(items[idx + 2U]), Trim(items[idx + 3U]));
                idx += kTensorFieldCount;
            }
            for (size_t tensorIdx = 0; tensorIdx < kOutputTensorCount; ++tensorIdx) {
                tc.outputs[tensorIdx] = ParseTensorDescList(Trim(items[idx]), Trim(items[idx + 1U]),
                                                            Trim(items[idx + 2U]), Trim(items[idx + 3U]));
                idx += kTensorFieldCount;
            }

            tc.dequantMode = stoll(Trim(items[idx++]));
            tc.dequantDtype = stof(Trim(items[idx++]));
            tc.quantMode = stoll(Trim(items[idx++]));
            tc.quantDtype = stoll(Trim(items[idx++]));
            tc.transposeWeight = ParseBool(Trim(items[idx++]));
            tc.groupListType = stoll(Trim(items[idx++]));
            tc.tuningConfig = Trim(items[idx++]);
            cases.push_back(tc);
        } catch (const std::exception& error) {
            ADD_FAILURE() << ops::ut::BuildCsvParseErrorMessage(csvPath, lineNo, caseName, error);
        }
    }
    return cases;
}

string MakeParamName(const testing::TestParamInfo<GroupedMatmulSwigluQuantV2TilingCase>& info)
{
    return ops::ut::MakeSafeParamName(info.param.prefix);
}

} // namespace

namespace GroupedMatmulSwigluQuantV2UT {

GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(TestGroupedMatmulSwigluQuantV2Tiling950);

const vector<GroupedMatmulSwigluQuantV2TilingCase>& GetAscend950Cases()
{
    static const vector<GroupedMatmulSwigluQuantV2TilingCase> cases = LoadCases("Ascend950");
    return cases;
}

const vector<GroupedMatmulSwigluQuantV2TilingCase>& GetAscend910BCases()
{
    static const vector<GroupedMatmulSwigluQuantV2TilingCase> cases = LoadCases("Ascend910B");
    return cases;
}

class TestGroupedMatmulSwigluQuantV2Tiling950 : public testing::TestWithParam<GroupedMatmulSwigluQuantV2TilingCase> {
protected:
    static void SetUpTestCase()
    {
        std::cout << "GroupedMatmulSwigluQuantV2Tiling950 SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "GroupedMatmulSwigluQuantV2Tiling950 TearDown" << std::endl;
    }
};

TEST_P(TestGroupedMatmulSwigluQuantV2Tiling950, csvDrivenCase)
{
    GetParam().Run();
}

INSTANTIATE_TEST_SUITE_P(GMMSQ_V2_TILING_950, TestGroupedMatmulSwigluQuantV2Tiling950,
                         testing::ValuesIn(GetAscend950Cases()), MakeParamName);

const GroupedMatmulSwigluQuantV2TilingCase* FindAscend950Case(const string& prefix)
{
    const auto& cases = GetAscend950Cases();
    const auto iter =
        find_if(cases.begin(), cases.end(), [&prefix](const auto& item) { return item.prefix == prefix; });
    return iter == cases.end() ? nullptr : &(*iter);
}

TEST(TestGroupedMatmulSwigluQuantV2Tiling950WhiteBox, RequiredInputNullptrErrorCase)
{
    const auto* testCase = FindAscend950Case("test_mxa8w4_sms_wb002_wq_nz_ws_nd_g2_glt1_min_k_n");
    ASSERT_NE(testCase, nullptr);

    const array<pair<uint32_t, const char*>, 5> requiredInputs = {
        {{optiling::GroupedMatmulSwigluQuantV2Tiling::X_INDEX, "x"},
         {optiling::GroupedMatmulSwigluQuantV2Tiling::X_SCALE_INDEX, "xScale"},
         {optiling::GroupedMatmulSwigluQuantV2Tiling::GROUPLIST_INDEX, "groupList"},
         {optiling::GroupedMatmulSwigluQuantV2Tiling::WEIGHT_INDEX, "weight"},
         {optiling::GroupedMatmulSwigluQuantV2Tiling::WEIGHT_SCALE_INDEX, "weightScale"}}};
    for (const auto& [inputIndex, inputName] : requiredInputs) {
        SCOPED_TRACE(inputName);
        auto nullInputCase = *testCase;
        nullInputCase.inputs[inputIndex].clear();
        auto compileInfoForRun = nullInputCase.compileInfo;
        auto tilingContextPara = nullInputCase.BuildContext(&compileInfoForRun);
        ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
    }
}

TEST(TestGroupedMatmulSwigluQuantV2Tiling950WhiteBox, SmsTilingKeyAndDataFields)
{
    const auto* testCase = FindAscend950Case("test_mxa8w4_sms_wb002_wq_nz_ws_nd_g2_glt1_min_k_n");
    ASSERT_NE(testCase, nullptr);

    auto compileInfoForRun = testCase->compileInfo;
    auto tilingContextPara = testCase->BuildContext(&compileInfoForRun);
    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
    EXPECT_EQ(tilingInfo.tilingKey, GET_TPL_TILING_KEY(1, 0, 1));
    ASSERT_GE(tilingInfo.tilingDataSize, sizeof(GMMSQArch35Tiling::GMMSQWeightQuantTilingData));

    const auto* tilingData =
        reinterpret_cast<const GMMSQArch35Tiling::GMMSQWeightQuantTilingData*>(tilingInfo.tilingData.get());
    ASSERT_NE(tilingData, nullptr);
    EXPECT_EQ(tilingData->groupListType, 1);
    EXPECT_EQ(tilingData->groupNum, 2U);
    EXPECT_EQ(tilingData->coreNum, 32U);
    EXPECT_EQ(tilingData->groupSize, 32U);
    EXPECT_EQ(tilingData->kSize, 32U);
    EXPECT_EQ(tilingData->nSize, 128U);
}

TEST(TestGroupedMatmulSwigluQuantV2Tiling950WhiteBox, NonSmsTilingKeyAndDataFields)
{
    const auto* testCase = FindAscend950Case("test_mxa8w4_sms_wb014_non_sms_tiling_key_whitebox");
    ASSERT_NE(testCase, nullptr);

    auto compileInfoForRun = testCase->compileInfo;
    auto tilingContextPara = testCase->BuildContext(&compileInfoForRun);
    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
    EXPECT_EQ(tilingInfo.tilingKey, GET_TPL_TILING_KEY(1, 0, 0));
    ASSERT_GE(tilingInfo.tilingDataSize, sizeof(GMMSQArch35Tiling::GMMSQWeightQuantTilingData));

    const auto* tilingData =
        reinterpret_cast<const GMMSQArch35Tiling::GMMSQWeightQuantTilingData*>(tilingInfo.tilingData.get());
    ASSERT_NE(tilingData, nullptr);
    EXPECT_EQ(tilingData->groupListType, 0);
    EXPECT_EQ(tilingData->groupNum, 1U);
    EXPECT_EQ(tilingData->coreNum, 32U);
    EXPECT_EQ(tilingData->groupSize, 32U);
    EXPECT_EQ(tilingData->kSize, 32U);
    EXPECT_EQ(tilingData->nSize, 128U);
}

void ConfigureAscend960Dt(GroupedMatmulSwigluQuantV2TilingCase& testCase)
{
    testCase.socVersion = "Ascend960DT";
    testCase.compileInfo.npuArch_ = static_cast<int32_t>(NpuArch::DAV_9201);
    testCase.compileInfo.aivNum_ = testCase.compileInfo.aicNum_;
    testCase.compileInfo.l0CSize_ = 256 * 1024;
}

TEST(TestGroupedMatmulSwigluQuantV2Tiling960Dt, MxA8W4AswWritesMultiTensorWeightFlag)
{
    const auto* baseCase = FindAscend950Case("test_mxa8w4_sms_wb009_n256_y_half");
    ASSERT_NE(baseCase, nullptr);
    auto testCase = *baseCase;
    ConfigureAscend960Dt(testCase);
    using namespace optiling::GroupedMatmulSwigluQuantV2Tiling;
    for (auto& weight : testCase.inputs[WEIGHT_INDEX]) {
        weight.storageDims = {2, 16, 16, 64};
    }

    auto compileInfo = testCase.compileInfo;
    auto context = testCase.BuildContext(&compileInfo);
    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(context, tilingInfo));
    using AswTilingData = GMMSQArch35Tiling::GMMSQWeightQuantAswTilingData;
    ASSERT_EQ(tilingInfo.tilingDataSize, sizeof(AswTilingData));
    const auto* tilingData = reinterpret_cast<const AswTilingData*>(tilingInfo.tilingData.get());
    ASSERT_NE(tilingData, nullptr);
    EXPECT_EQ(tilingData->gmmWeightQuantAswParam.isMultiTensorWeight, 1U);
    EXPECT_EQ(tilingData->gmmWeightQuantAswParam.groupNum, 2U);

    for (auto& scale : testCase.inputs[WEIGHT_SCALE_INDEX]) {
        scale.format = ge::FORMAT_NCL;
    }
    TilingInfo nclInfo;
    ASSERT_TRUE(ExecuteTiling(testCase.BuildContext(&compileInfo), nclInfo));
    testCase.inputs[WEIGHT_SCALE_INDEX][1].format = ge::FORMAT_FRACTAL_NZ;
    ExecuteTestCase(testCase.BuildContext(&compileInfo), ge::GRAPH_FAILED);

    auto& weights = testCase.inputs[WEIGHT_INDEX];
    weights.resize(1);
    weights.front().originDims = {2, 256, 128};
    weights.front().storageDims = {2, 2, 16, 16, 64};
    auto& scales = testCase.inputs[WEIGHT_SCALE_INDEX];
    scales.resize(1);
    scales.front().originDims = {2, 256, 2, 2};
    scales.front().storageDims = scales.front().originDims;
    scales.front().format = ge::FORMAT_NCHW;
    TilingInfo packedInfo;
    ASSERT_TRUE(ExecuteTiling(testCase.BuildContext(&compileInfo), packedInfo));
    scales.front().format = ge::FORMAT_NCL;
    ExecuteTestCase(testCase.BuildContext(&compileInfo), ge::GRAPH_FAILED);
}

TEST(TestGroupedMatmulSwigluQuantV2Tiling960Dt, MxFp8ChecksEachMultiTensorWeightAndScale)
{
    const auto* baseCase = FindAscend950Case("mxfp8_weightnz_multi_tensor_storage_valid");
    ASSERT_NE(baseCase, nullptr);
    auto validCase = *baseCase;
    ConfigureAscend960Dt(validCase);
    using namespace optiling::GroupedMatmulSwigluQuantV2Tiling;
    validCase.transposeWeight = true;
    for (auto& weight : validCase.inputs[WEIGHT_INDEX]) {
        weight.originDims = {128, 256};
        weight.storageDims = {8, 8, 16, 32};
    }
    for (auto& scale : validCase.inputs[WEIGHT_SCALE_INDEX]) {
        scale.originDims = {128, 4, 2};
        scale.storageDims = scale.originDims;
    }
    validCase.outputs[Y_INDEX][0].originDims = {512, 64};
    validCase.outputs[Y_INDEX][0].storageDims = {512, 64};

    auto compileInfo = validCase.compileInfo;
    auto context = validCase.BuildContext(&compileInfo);
    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(context, tilingInfo));

    auto badWeight = validCase;
    badWeight.inputs[WEIGHT_INDEX][1].dtype = ge::DT_FLOAT8_E5M2;
    ExecuteTestCase(badWeight.BuildContext(&compileInfo), ge::GRAPH_FAILED);
    badWeight = validCase;
    badWeight.inputs[WEIGHT_INDEX][1].storageDims = {4, 16, 16, 32};
    ExecuteTestCase(badWeight.BuildContext(&compileInfo), ge::GRAPH_FAILED);

    auto badScale = validCase;
    badScale.inputs[WEIGHT_SCALE_INDEX][1].dtype = ge::DT_FLOAT;
    ExecuteTestCase(badScale.BuildContext(&compileInfo), ge::GRAPH_FAILED);
    badScale = validCase;
    badScale.inputs[WEIGHT_SCALE_INDEX][1].storageDims = {128, 2, 4};
    ExecuteTestCase(badScale.BuildContext(&compileInfo), ge::GRAPH_FAILED);
}

TEST(TestGroupedMatmulSwigluQuantV2Tiling960Dt, MxFp8RejectsMultiplePackedWeights)
{
    const auto* baseCase = FindAscend950Case("mxfp8_weightnz_multi_tensor_storage_valid");
    ASSERT_NE(baseCase, nullptr);
    auto testCase = *baseCase;
    ConfigureAscend960Dt(testCase);
    using namespace optiling::GroupedMatmulSwigluQuantV2Tiling;
    for (auto& weight : testCase.inputs[WEIGHT_INDEX]) {
        weight.originDims = {2, 256, 128};
        weight.storageDims = {2, 4, 16, 16, 32};
    }
    for (auto& scale : testCase.inputs[WEIGHT_SCALE_INDEX]) {
        scale.originDims = {2, 4, 128, 2};
        scale.storageDims = scale.originDims;
    }
    auto compileInfo = testCase.compileInfo;
    ExecuteTestCase(testCase.BuildContext(&compileInfo), ge::GRAPH_FAILED);
}

class TestGroupedMatmulSwigluQuantV2Tiling910B : public testing::TestWithParam<GroupedMatmulSwigluQuantV2TilingCase> {
protected:
    static void SetUpTestCase()
    {
        std::cout << "GroupedMatmulSwigluQuantV2Tiling910B SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "GroupedMatmulSwigluQuantV2Tiling910B TearDown" << std::endl;
    }
};

TEST_P(TestGroupedMatmulSwigluQuantV2Tiling910B, csvDrivenCase)
{
    GetParam().Run();
}

INSTANTIATE_TEST_SUITE_P(GMMSQ_V2_TILING_910B, TestGroupedMatmulSwigluQuantV2Tiling910B,
                         testing::ValuesIn(GetAscend910BCases()), MakeParamName);

class TestTilingParseForGroupedMatmulSwigluQuantV2 : public testing::Test {
protected:
};

TEST_F(TestTilingParseForGroupedMatmulSwigluQuantV2, TilingPrepareSuccess)
{
    optiling::GMMSwigluV2CompileInfo compileInfo = {};
    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    std::map<std::string, std::string> socInfos = {
        {"ai_core_cnt", "24"}, {"l2_size", "33554432"}, {"core_type_list", "AICore"}};
    std::map<std::string, std::string> aicoreSpec = {{"ub_size", "201326592"},
                                                     {"l1_size", "524288"},
                                                     {"l0_a_size", "65536"},
                                                     {"l0_b_size", "65536"},
                                                     {"l0_c_size", "131072"}};
    std::map<std::string, std::string> intrinsics = {{"Intrinsic_data_move_l12ub", "float16"},
                                                     {"Intrinsic_data_move_l0c2ub", "float16"},
                                                     {"Intrinsic_fix_pipe_l0c2out", "float16"},
                                                     {"Intrinsic_data_move_out2l1_nd2nz", "float16"},
                                                     {"Intrinsic_data_move_l12bt", "bf16"}};
    platformInfo.SetPlatformRes("SoCInfo", socInfos);
    platformInfo.SetPlatformRes("AICoreSpec", aicoreSpec);
    platformInfo.SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    const char* compileJsonStr = "{}";

    gert::OpTilingParseContextBuilder builder;
    builder.OpType("GroupedMatmulSwigluQuantV2")
        .OpName("GroupedMatmulSwigluQuantV2")
        .IONum(2, 1)
        .CompiledJson(compileJsonStr)
        .CompiledInfo(reinterpret_cast<void*>(&compileInfo))
        .PlatformInfo(reinterpret_cast<void*>(&platformInfo));
    auto holder = builder.Build();
    auto parseContext = holder.GetContext();

    auto spaceRegistry = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
    ASSERT_NE(spaceRegistry, nullptr);
    auto opImpl = spaceRegistry->GetOpImpl("GroupedMatmulSwigluQuantV2");
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->tiling_parse, nullptr);

    auto ret = opImpl->tiling_parse(reinterpret_cast<gert::KernelContext*>(parseContext));
    EXPECT_EQ(ret, ge::GRAPH_SUCCESS);
    EXPECT_EQ(compileInfo.l0ASize_, 65536ULL);
    EXPECT_EQ(compileInfo.l0BSize_, 65536ULL);
}

TEST_F(TestTilingParseForGroupedMatmulSwigluQuantV2, TilingDataFieldCoverage)
{
    optiling::GMMSwigluQuantV2TilingData tilingData;
    auto& bp = tilingData.gmmSwigluQuantV2BaseParams;
    bp.set_groupNum(1);
    EXPECT_EQ(bp.get_groupNum(), 1);
    bp.set_coreNum(24);
    EXPECT_EQ(bp.get_coreNum(), 24);
    bp.set_K(2048);
    EXPECT_EQ(bp.get_K(), 2048);
    bp.set_N(256);
    EXPECT_EQ(bp.get_N(), 256);
    bp.set_M(1024);
    EXPECT_EQ(bp.get_M(), 1024);
    bp.set_baseM(128);
    EXPECT_EQ(bp.get_baseM(), 128);
    bp.set_baseN(256);
    EXPECT_EQ(bp.get_baseN(), 256);
    bp.set_mLimit(32768);
    EXPECT_EQ(bp.get_mLimit(), 32768);
    bp.set_workSpaceOffset1(0);
    EXPECT_EQ(bp.get_workSpaceOffset1(), 0);
    bp.set_workSpaceOffset2(0);
    EXPECT_EQ(bp.get_workSpaceOffset2(), 0);
    bp.set_quantGroupNum(1);
    EXPECT_EQ(bp.get_quantGroupNum(), 1);
    bp.set_isSingleTensor(1);
    EXPECT_EQ(bp.get_isSingleTensor(), 1);
    bp.set_groupListType(0);
    EXPECT_EQ(bp.get_groupListType(), 0);
    bp.set_smoothScaleDimNum(0);
    EXPECT_EQ(bp.get_smoothScaleDimNum(), 0);
    bp.set_singleN(256);
    EXPECT_EQ(bp.get_singleN(), 256);

    auto& sq = tilingData.gmmSwigluQuantV2;
    sq.set_maxProcessRowNum(100);
    EXPECT_EQ(sq.get_maxProcessRowNum(), 100);
    sq.set_groupListLen(16);
    EXPECT_EQ(sq.get_groupListLen(), 16);
    sq.set_tokenLen(256);
    EXPECT_EQ(sq.get_tokenLen(), 256);
}

TEST_F(TestTilingParseForGroupedMatmulSwigluQuantV2, FusionTilingDataFieldCoverage)
{
    optiling::GMMSwigluQuantV2TilingFusionData fusionData;
    fusionData.set_cubeBlockDim(24);
    EXPECT_EQ(fusionData.get_cubeBlockDim(), 24);
    fusionData.set_vectorBlockDim(48);
    EXPECT_EQ(fusionData.get_vectorBlockDim(), 48);
    fusionData.set_groupNum(16);
    EXPECT_EQ(fusionData.get_groupNum(), 16);
    fusionData.set_K(2048);
    EXPECT_EQ(fusionData.get_K(), 2048);
    fusionData.set_N(7168);
    EXPECT_EQ(fusionData.get_N(), 7168);
    fusionData.set_M(1024);
    EXPECT_EQ(fusionData.get_M(), 1024);
    fusionData.set_ubFactorDimx(2);
    EXPECT_EQ(fusionData.get_ubFactorDimx(), 2);
    fusionData.set_ubFactorDimy(3584);
    EXPECT_EQ(fusionData.get_ubFactorDimy(), 3584);
    fusionData.set_actRight(1);
    EXPECT_EQ(fusionData.get_actRight(), 1);
    fusionData.set_groupListType(0);
    EXPECT_EQ(fusionData.get_groupListType(), 0);
    fusionData.set_isSingleTensor(1);
    EXPECT_EQ(fusionData.get_isSingleTensor(), 1);
}

namespace {
using Cgmct::Gemm::Block::HasSwigluMxScalePadding;
constexpr uint64_t SCALE_GROUP = 32UL;
constexpr uint64_t SCALE_PAIR_WIDTH = 64UL;
constexpr uint64_t SCALE_PAIR = 2UL;
constexpr uint8_t POISON = 0xA5;
constexpr uint8_t VALID_SCALE = 0x7F;
constexpr uint64_t ROWS = 3UL;
constexpr uint64_t PROCESSED_ROWS = 2UL;
constexpr uint64_t MAX_OUTPUT_N = 1024UL;
} // namespace

TEST(GroupedMatmulSwigluQuantMxScalePadding, TailOwnership)
{
    EXPECT_TRUE(HasSwigluMxScalePadding(32UL, 32UL, 0UL));
    EXPECT_TRUE(HasSwigluMxScalePadding(96UL, 32UL, 64UL));
    EXPECT_TRUE(HasSwigluMxScalePadding(65UL, 1UL, 64UL));
    EXPECT_FALSE(HasSwigluMxScalePadding(96UL, 32UL, 0UL));
    EXPECT_FALSE(HasSwigluMxScalePadding(64UL, 32UL, 0UL));
    EXPECT_FALSE(HasSwigluMxScalePadding(96UL, 32UL, 32UL));
    EXPECT_FALSE(HasSwigluMxScalePadding(64UL, 32UL, 32UL));
    EXPECT_FALSE(HasSwigluMxScalePadding(0UL, 0UL, 0UL));
}

TEST(GroupedMatmulSwigluQuantMxScalePadding, PoisonedRowsAllTails)
{
    // This tests write-range arithmetic, not device numerical precision.
    // Leave one row unprocessed to model a groupList whose sum is less than M.
    for (uint64_t outputN = 1UL; outputN <= MAX_OUTPUT_N; ++outputN) {
        for (const uint64_t tileSize : {32UL, 64UL, 128UL, 256UL}) {
            const uint64_t validRowScales = (outputN + SCALE_GROUP - 1UL) / SCALE_GROUP;
            const uint64_t rowPitch = (outputN + SCALE_PAIR_WIDTH - 1UL) / SCALE_PAIR_WIDTH * SCALE_PAIR;
            std::vector<uint8_t> output(ROWS * rowPitch + 1UL, POISON);
            std::vector<uint32_t> writes(output.size(), 0);
            for (uint64_t nOffset = 0UL; nOffset < outputN; nOffset += tileSize) {
                const uint64_t tileN = std::min(tileSize, outputN - nOffset);
                const uint64_t scaleColumn = nOffset / SCALE_GROUP;
                const uint64_t validScales = (tileN + SCALE_GROUP - 1UL) / SCALE_GROUP;
                const bool padded = HasSwigluMxScalePadding(outputN, tileN, nOffset);
                const uint64_t writeScales = validScales + static_cast<uint64_t>(padded);
                for (uint64_t row = 0UL; row < PROCESSED_ROWS; ++row) {
                    for (uint64_t col = 0UL; col < writeScales; ++col) {
                        const uint64_t index = row * rowPitch + scaleColumn + col;
                        ASSERT_LT(index, PROCESSED_ROWS * rowPitch);
                        output[index] = col < validScales ? VALID_SCALE : 0;
                        ++writes[index];
                    }
                }
            }
            for (uint64_t row = 0UL; row < PROCESSED_ROWS; ++row) {
                for (uint64_t col = 0UL; col < rowPitch; ++col) {
                    const uint64_t index = row * rowPitch + col;
                    EXPECT_EQ(writes[index], 1U) << outputN << ", tile=" << tileSize << ", col=" << col;
                    EXPECT_EQ(output[index], col < validRowScales ? VALID_SCALE : 0);
                }
            }
            for (uint64_t index = PROCESSED_ROWS * rowPitch; index < output.size(); ++index) {
                EXPECT_EQ(output[index], POISON);
                EXPECT_EQ(writes[index], 0U);
            }
        }
    }
}

} // namespace GroupedMatmulSwigluQuantV2UT

namespace {

constexpr uint64_t KGROUP_TILING_KEY = 16ULL;

GroupedMatmulSwigluQuantV2TilingCase MakeA8W4TilingCase(int64_t m, int64_t k, int64_t n, int64_t e, int64_t t,
                                                        int64_t groups, bool singleWeight = true)
{
    GroupedMatmulSwigluQuantV2TilingCase tc;
    tc.socVersion = "Ascend950";
    tc.compileInfo.ubSize_ = 248 * 1024;
    tc.compileInfo.aicNum_ = 32;
    tc.compileInfo.aivNum_ = 64;
    tc.compileInfo.l1Size_ = 512 * 1024;
    tc.compileInfo.l0ASize_ = 64 * 1024;
    tc.compileInfo.l0BSize_ = 64 * 1024;
    tc.compileInfo.l0CSize_ = 128 * 1024;
    tc.compileInfo.npuArch_ = 3510;
    tc.dequantMode = groups == 1 ? 0 : 1;
    tc.dequantDtype = static_cast<int64_t>(ge::DT_FLOAT);
    tc.quantDtype = static_cast<int64_t>(ge::DT_INT8);
    tc.inputs[0] = {{{m, k}, {m, k}, ge::DT_INT8, ge::FORMAT_ND}};
    tc.inputs[1] = {{{m}, {m}, ge::DT_FLOAT, ge::FORMAT_ND}};
    tc.inputs[2] = {{{t}, {t}, ge::DT_INT64, ge::FORMAT_ND}};
    vector<int64_t> weightShape = {n / 64, k / 16, 16, 64};
    vector<int64_t> scaleShape = groups == 1 ? vector<int64_t>{n} : vector<int64_t>{groups, n};
    if (singleWeight) {
        weightShape.insert(weightShape.begin(), e);
        scaleShape.insert(scaleShape.begin(), e);
    }
    for (int64_t i = 0; i < (singleWeight ? 1 : e); ++i) {
        tc.inputs[3].push_back({weightShape, weightShape, ge::DT_INT4, ge::FORMAT_FRACTAL_NZ});
        tc.inputs[4].push_back({scaleShape, scaleShape, ge::DT_UINT64, ge::FORMAT_ND});
    }
    tc.outputs[0] = {{{m, n / 2}, {m, n / 2}, ge::DT_INT8, ge::FORMAT_ND}};
    tc.outputs[1] = {{{m}, {m}, ge::DT_FLOAT, ge::FORMAT_ND}};
    return tc;
}

gert::TilingContextPara BuildA8W4Context(const GroupedMatmulSwigluQuantV2TilingCase& tc,
                                         optiling::GMMSwigluV2CompileInfo& info)
{
    auto context = tc.BuildContext(&info);
    // Exercise the real platform-query path, with explicit 1C2V core counts and all capacities.
    context.socInfoString_ = "{\"hardware_info\":{\"CORE_NUM\":" + to_string(info.aicNum_) +
                             ",\"cube_core_cnt\":" + to_string(info.aicNum_) +
                             ",\"vector_core_cnt\":" + to_string(info.aivNum_) +
                             ",\"UB_SIZE\":" + to_string(info.ubSize_) + ",\"L1_SIZE\":" + to_string(info.l1Size_) +
                             ",\"L0A_SIZE\":" + to_string(info.l0ASize_) + ",\"L0B_SIZE\":" + to_string(info.l0BSize_) +
                             ",\"L0C_SIZE\":" + to_string(info.l0CSize_) + "}}";
    return context;
}

} // namespace

TEST(GroupedMatmulSwigluQuantV2KGroupTilingTest, AlignedGroupsAndWorkspace)
{
    struct TestCase {
        int64_t groupK;
        int64_t scaleGroups;
        bool singleWeight;
        uint32_t expectedL1K;
        uint64_t expectedSwigluOffset;
        uint64_t expectedWorkspaceSize;
    };
    const TestCase cases[] = {
        {1024, 1, true, 1024U, 983552ULL, 17802752ULL},
        {48, 3, false, 64U, 138752ULL, 16957952ULL},
    };
    for (const auto& test : cases) {
        SCOPED_TRACE(testing::Message() << "groupK=" << test.groupK << ", scaleGroups=" << test.scaleGroups);
        auto tc =
            MakeA8W4TilingCase(65, test.groupK * test.scaleGroups, 320, 4, 3, test.scaleGroups, test.singleWeight);
        tc.groupListType = test.singleWeight ? 0 : 1;

        optiling::GMMSwigluV2CompileInfo info;
        TilingInfo result;
        ASSERT_TRUE(ExecuteTiling(BuildA8W4Context(tc, info), result));
        GroupedMatmulSwigluQuantV2KGroup::GroupedMatmulSwigluQuantV2KGroupTilingData data;
        ASSERT_GE(result.tilingDataSize, sizeof(data));
        ASSERT_EQ(result.tilingDataSize, sizeof(data));
        ASSERT_EQ(memcpy_s(&data, sizeof(data), result.tilingData.get(), sizeof(data)), EOK);

        EXPECT_EQ(static_cast<uint64_t>(result.tilingKey), KGROUP_TILING_KEY);
        EXPECT_EQ(result.blockNum, 32U);
        EXPECT_EQ(data.m, 65U);
        EXPECT_EQ(data.n, 320U);
        EXPECT_EQ(data.k, static_cast<uint32_t>(test.groupK * test.scaleGroups));
        EXPECT_EQ(data.groupNum, 3U);
        ASSERT_GT(data.quantGroupNum, 0U);
        ASSERT_EQ(data.k % data.quantGroupNum, 0U);
        EXPECT_EQ(data.k / data.quantGroupNum, static_cast<uint32_t>(test.groupK));
        EXPECT_EQ(data.quantGroupNum, static_cast<uint32_t>(test.scaleGroups));
        EXPECT_EQ(data.singleWeight, test.singleWeight ? 1U : 0U);
        EXPECT_EQ(data.groupListType, static_cast<uint32_t>(tc.groupListType));
        EXPECT_EQ(data.baseM, 128U);
        EXPECT_EQ(data.baseH, 128U);
        EXPECT_EQ(data.baseK, 256U);
        EXPECT_EQ(data.kAL1, test.expectedL1K);
        EXPECT_EQ(data.kBL1, test.expectedL1K);
        EXPECT_EQ(GroupedMatmulSwigluQuantV2KGroup::CalcSwigluWorkspaceOffset(data.groupNum, data.k, data.n),
                  test.expectedSwigluOffset);
        ASSERT_EQ(result.workspaceSizes.size(), 1U);
        EXPECT_EQ(result.workspaceSizes[0], test.expectedWorkspaceSize);
    }
}

TEST(GroupedMatmulSwigluQuantV2KGroupTilingTest, UbCapacityAndQuantRowsPerPass)
{
    constexpr uint64_t stage1UbBytes = 199936;
    auto tc = MakeA8W4TilingCase(6400, 128, 10240, 1, 1, 1);
    tc.compileInfo.ubSize_ = stage1UbBytes;
    optiling::GMMSwigluV2CompileInfo info;
    TilingInfo result;
    ASSERT_TRUE(ExecuteTiling(BuildA8W4Context(tc, info), result));
    GroupedMatmulSwigluQuantV2KGroup::GroupedMatmulSwigluQuantV2KGroupTilingData data;
    ASSERT_GE(result.tilingDataSize, sizeof(data));
    ASSERT_EQ(result.tilingDataSize, sizeof(data));
    ASSERT_EQ(memcpy_s(&data, sizeof(data), result.tilingData.get(), sizeof(data)), EOK);
    EXPECT_EQ(data.quantRowsPerPass, 3U);

    tc.compileInfo.ubSize_ = stage1UbBytes - 1;
    ExecuteTestCase(BuildA8W4Context(tc, info), ge::GRAPH_FAILED);
}

TEST(GroupedMatmulSwigluQuantV2KGroupTilingTest, L1KGroupBoundaries)
{
    struct TestCase {
        int64_t groupK;
        int64_t quantGroups;
        uint64_t l1Size;
        uint32_t expectedL1K;
    };
    const TestCase cases[] = {{96, 2, 524288, 96U},     {112, 2, 524288, 128U},  {128, 2, 524288, 128U},
                              {144, 2, 524288, 128U},   {224, 2, 524288, 128U},  {240, 2, 524288, 256U},
                              {256, 2, 524288, 256U},   {272, 2, 524288, 256U},  {480, 2, 524288, 256U},
                              {496, 2, 524288, 512U},   {512, 2, 524288, 512U},  {528, 2, 524288, 512U},
                              {1024, 1, 524288, 1024U}, {1024, 1, 524287, 512U}, {1024, 2, 524288, 512U}};
    for (const auto& test : cases) {
        SCOPED_TRACE(testing::Message() << "groupK=" << test.groupK << ", groups=" << test.quantGroups
                                        << ", L1=" << test.l1Size);
        auto tc = MakeA8W4TilingCase(65, test.groupK * test.quantGroups, 320, 1, 1, test.quantGroups);
        tc.compileInfo.l1Size_ = test.l1Size;
        optiling::GMMSwigluV2CompileInfo info;
        TilingInfo result;
        ASSERT_TRUE(ExecuteTiling(BuildA8W4Context(tc, info), result));
        GroupedMatmulSwigluQuantV2KGroup::GroupedMatmulSwigluQuantV2KGroupTilingData data;
        ASSERT_GE(result.tilingDataSize, sizeof(data));
        ASSERT_EQ(result.tilingDataSize, sizeof(data));
        ASSERT_EQ(memcpy_s(&data, sizeof(data), result.tilingData.get(), sizeof(data)), EOK);
        EXPECT_EQ(static_cast<uint64_t>(result.tilingKey), KGROUP_TILING_KEY);
        EXPECT_EQ(data.kAL1, test.expectedL1K);
        EXPECT_EQ(data.kBL1, test.expectedL1K);
    }
}
