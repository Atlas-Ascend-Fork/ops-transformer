/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <fstream>
#include <string>
#include <vector>

#include "gtest/gtest.h"

#include "../../../op_api/aclnn_grouped_matmul_swiglu_quant.h"
#include "gmm_csv_acl_parse_utils.h"
#include "gmm_csv_parse_utils.h"
#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/tensor_desc.h"

using namespace std;

namespace {

using ops::ut::ParseAclDtype;
using ops::ut::ParseAclFormat;
using ops::ut::ParseBool;
using ops::ut::ParseDims;
using ops::ut::SplitStr2Vec;
using ops::ut::Trim;

constexpr size_t kCsvColumnCount = 26U;

struct SwigluQuantApiCase {
    string caseName;
    bool enable = true;
    aclnnStatus expectRet = ACLNN_SUCCESS;
    string xShape;
    string xDtype;
    string xFormat;
    string weightShape;
    string weightStorageShape;
    string weightDtype;
    string weightFormat;
    string weightScaleShape;
    string weightScaleDtype;
    string xScaleShape;
    string xScaleDtype;
    string groupListShape;
    string groupListDtype;
    string out1Shape;
    string out1Dtype;
    string out2Shape;
    string out2Dtype;
    string biasShape;
    string biasDtype;
    string offsetShape;
    string offsetDtype;
    string outOffsetShape;
    string outOffsetDtype;
    bool loadError = false;
    string loadErrorMsg;

    static bool IsPresent(const string& value)
    {
        const string trimmed = Trim(value);
        return !trimmed.empty() && trimmed != "NONE";
    }

    static TensorDesc MakeDesc(const string& shape, const string& dtype, const string& format,
                               const string& storageShape = "NONE")
    {
        const auto storage = IsPresent(storageShape) ? ParseDims(storageShape) : vector<int64_t>{};
        return ops::ut::MakeAclTensorDesc(ParseDims(shape), ParseAclDtype(dtype), ParseAclFormat(format), storage);
    }

    void Run() const
    {
        if (loadError) {
            FAIL() << loadErrorMsg;
        }
        if (!enable) {
            GTEST_SKIP() << "Skip disabled case: " << caseName;
        }
        auto x = MakeDesc(xShape, xDtype, xFormat);
        auto weight = MakeDesc(weightShape, weightDtype, weightFormat, weightStorageShape);
        auto weightScale = MakeDesc(weightScaleShape, weightScaleDtype, "ND");
        auto xScale = MakeDesc(xScaleShape, xScaleDtype, "ND");
        auto groupList = MakeDesc(groupListShape, groupListDtype, "ND");
        auto out1 = MakeDesc(out1Shape, out1Dtype, "ND");
        auto out2 = MakeDesc(out2Shape, out2Dtype, "ND");
        uint64_t workspaceSize = 0UL;
        aclnnStatus ret = ACLNN_ERR_INNER;
        const bool hasBias = IsPresent(biasShape);
        const bool hasOffset = IsPresent(offsetShape);
        const bool hasOutOffset = IsPresent(outOffsetShape);
        if (hasBias && hasOffset && hasOutOffset) {
            auto bias = MakeDesc(biasShape, biasDtype, "ND");
            auto offset = MakeDesc(offsetShape, offsetDtype, "ND");
            auto outOffset = MakeDesc(outOffsetShape, outOffsetDtype, "ND");
            auto ut =
                OP_API_UT(aclnnGroupedMatmulSwigluQuant, INPUT(x, weight, bias, offset, weightScale, xScale, groupList),
                          OUTPUT(out1, out2, outOffset));
            ret = ut.TestGetWorkspaceSize(&workspaceSize);
        } else if (hasBias && !hasOffset && !hasOutOffset) {
            auto bias = MakeDesc(biasShape, biasDtype, "ND");
            auto ut =
                OP_API_UT(aclnnGroupedMatmulSwigluQuant,
                          INPUT(x, weight, bias, nullptr, weightScale, xScale, groupList), OUTPUT(out1, out2, nullptr));
            ret = ut.TestGetWorkspaceSize(&workspaceSize);
        } else if (!hasBias && !hasOffset && !hasOutOffset) {
            auto ut = OP_API_UT(aclnnGroupedMatmulSwigluQuant,
                                INPUT(x, weight, nullptr, nullptr, weightScale, xScale, groupList),
                                OUTPUT(out1, out2, nullptr));
            ret = ut.TestGetWorkspaceSize(&workspaceSize);
        } else {
            ADD_FAILURE() << "Unsupported optional tensor combination in case: " << caseName;
            return;
        }
        EXPECT_EQ(ret, expectRet) << "case=" << caseName;
    }
};

vector<SwigluQuantApiCase> LoadCases(const string& csvPath)
{
    ifstream in(csvPath);
    vector<SwigluQuantApiCase> cases;
    if (!in.is_open()) {
        SwigluQuantApiCase c;
        c.caseName = "csv_load_error";
        c.loadError = true;
        c.loadErrorMsg = "Failed to open CSV: " + csvPath;
        cases.emplace_back(c);
        return cases;
    }
    string line;
    bool headerSkipped = false;
    size_t lineNo = 0U;
    while (getline(in, line)) {
        ++lineNo;
        if (Trim(line).empty()) {
            continue;
        }
        vector<string> cols;
        SplitStr2Vec(line, ",", cols);
        if (!headerSkipped) {
            headerSkipped = true;
            continue;
        }
        if (cols.size() != kCsvColumnCount) {
            SwigluQuantApiCase c;
            c.caseName = "csv_parse_error_line_" + to_string(lineNo);
            c.loadError = true;
            c.loadErrorMsg = "Invalid CSV line " + to_string(lineNo) + ": expected " + to_string(kCsvColumnCount) +
                             " columns, got " + to_string(cols.size());
            cases.emplace_back(c);
            continue;
        }
        SwigluQuantApiCase c;
        size_t i = 0U;
        c.caseName = Trim(cols[i++]);
        c.enable = ParseBool(cols[i++]);
        c.expectRet = ops::ut::ParseAclnnStatus(cols[i++]);
        c.xShape = Trim(cols[i++]);
        c.xDtype = Trim(cols[i++]);
        c.xFormat = Trim(cols[i++]);
        c.weightShape = Trim(cols[i++]);
        c.weightStorageShape = Trim(cols[i++]);
        c.weightDtype = Trim(cols[i++]);
        c.weightFormat = Trim(cols[i++]);
        c.weightScaleShape = Trim(cols[i++]);
        c.weightScaleDtype = Trim(cols[i++]);
        c.xScaleShape = Trim(cols[i++]);
        c.xScaleDtype = Trim(cols[i++]);
        c.groupListShape = Trim(cols[i++]);
        c.groupListDtype = Trim(cols[i++]);
        c.out1Shape = Trim(cols[i++]);
        c.out1Dtype = Trim(cols[i++]);
        c.out2Shape = Trim(cols[i++]);
        c.out2Dtype = Trim(cols[i++]);
        c.biasShape = Trim(cols[i++]);
        c.biasDtype = Trim(cols[i++]);
        c.offsetShape = Trim(cols[i++]);
        c.offsetDtype = Trim(cols[i++]);
        c.outOffsetShape = Trim(cols[i++]);
        c.outOffsetDtype = Trim(cols[i++]);
        cases.emplace_back(c);
    }
    if (cases.empty()) {
        SwigluQuantApiCase c;
        c.caseName = "csv_empty_error";
        c.loadError = true;
        c.loadErrorMsg = "No test cases in CSV: " + csvPath;
        cases.emplace_back(c);
    }
    return cases;
}

class GroupedMatmulSwigluQuantApiValidationTest : public testing::TestWithParam<SwigluQuantApiCase> {};

TEST_P(GroupedMatmulSwigluQuantApiValidationTest, RunCase)
{
    GetParam().Run();
}

INSTANTIATE_TEST_SUITE_P(
    GroupedMatmulSwigluQuantApiValidation, GroupedMatmulSwigluQuantApiValidationTest,
    testing::ValuesIn(LoadCases(ops::ut::ResolveCsvPath("test_aclnn_grouped_matmul_swiglu_quant_validation.csv",
                                                        "gmm/grouped_matmul_swiglu_quant/tests/ut/op_api", __FILE__))),
    [](const testing::TestParamInfo<SwigluQuantApiCase>& info) {
        return ops::ut::MakeSafeParamName(info.param.caseName);
    });
} // namespace
