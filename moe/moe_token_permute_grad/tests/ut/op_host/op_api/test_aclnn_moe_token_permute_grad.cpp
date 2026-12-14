/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <array>
#include <float.h>
#include <sstream>
#include <string>
#include <vector>
#include <gmock/gmock.h>
#include "experiment/metadef/common/util/error_manager/error_manager.h"
#include "gtest/gtest.h"
#include "base/err_msg.h"
#include "../../../../op_host/op_api/aclnn_moe_token_permute_grad.h"
#include "opdev/platform.h"
#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/op_api_ut.h"

using namespace std;

constexpr const char kEz0011ErrorMessage[] = R"json({"error_info_list":[
    {"errClass":"Operator Errors","errTitle":"Invalid_Argument_Tensor_Shape_Dim",
     "ErrCode":"EZ0011",
     "ErrMessage":"Parameter %s of %s has incorrect shape dim %s. It should be %s.",
     "Arglist":"param_name, op_name, incorrect_dim, correct_dim",
     "suggestion":{"Possible Cause":"N/A","Solution":"Check whether the shape dimension of input/output tensor is correct."}}
]})json";

class l2_moe_token_permute_grad_test : public testing::Test {
protected:
    void SetUp() override
    {
        cout << "l2_moe_token_permute_grad_test SetUp" << endl;
        originalSocVersion_ = op::GetCurrentPlatformInfo().GetSocVersion();
        op::SetPlatformSocVersion(op::SocVersion::ASCEND950);
    }

    void TearDown() override
    {
        cout << "l2_moe_token_permute_grad_test TearDown" << endl;
        (void)ErrorManager::GetInstance().GetRawErrorMessages();
        op::SetPlatformSocVersion(originalSocVersion_);
    }

private:
    op::SocVersion originalSocVersion_ = op::SocVersion::ASCEND910B;
};

TEST_F(l2_moe_token_permute_grad_test, Ascend950_moe_token_permute_grad_fp16)
{
    auto permutedOutputGrad = TensorDesc({6, 5}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto sortedIndices = TensorDesc({6}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 2);
    auto out = TensorDesc({2, 5}, ACL_FLOAT16, ACL_FORMAT_ND);
    int64_t numTopk = 3;
    bool paddedMode = false;

    auto ut =
        OP_API_UT(aclnnMoeTokenPermuteGrad, INPUT(permutedOutputGrad, sortedIndices, numTopk, paddedMode), OUTPUT(out));
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor);
    EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
}

TEST_F(l2_moe_token_permute_grad_test, Ascend950_moe_token_permute_grad_fp32)
{
    auto permutedOutputGrad = TensorDesc({6, 5}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto sortedIndices = TensorDesc({6}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 2);
    auto out = TensorDesc({2, 5}, ACL_FLOAT, ACL_FORMAT_ND);
    int64_t numTopk = 3;
    bool paddedMode = false;

    auto ut =
        OP_API_UT(aclnnMoeTokenPermuteGrad, INPUT(permutedOutputGrad, sortedIndices, numTopk, paddedMode), OUTPUT(out));
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor);
    EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
}

TEST_F(l2_moe_token_permute_grad_test, Ascend950_moe_token_permute_grad_bf16)
{
    auto permutedOutputGrad = TensorDesc({6, 5}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto sortedIndices = TensorDesc({6}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 2);
    auto out = TensorDesc({2, 5}, ACL_BF16, ACL_FORMAT_ND);
    int64_t numTopk = 3;
    bool paddedMode = false;

    auto ut =
        OP_API_UT(aclnnMoeTokenPermuteGrad, INPUT(permutedOutputGrad, sortedIndices, numTopk, paddedMode), OUTPUT(out));
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor);
    EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
}

TEST_F(l2_moe_token_permute_grad_test, Ascend950_moe_token_permute_grad_permuted_output_grad_nullptr)
{
    auto sortedIndices = TensorDesc({6}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 2);
    auto out = TensorDesc({2, 5}, ACL_FLOAT16, ACL_FORMAT_ND);
    int64_t numTopk = 3;
    bool paddedMode = false;

    auto ut = OP_API_UT(aclnnMoeTokenPermuteGrad, INPUT(nullptr, sortedIndices, numTopk, paddedMode), OUTPUT(out));
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor);
    EXPECT_EQ(getWorkspaceResult, ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_moe_token_permute_grad_test, Ascend950_moe_token_permute_grad_sorted_indices_nullptr)
{
    auto permutedOutputGrad = TensorDesc({6, 5}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto out = TensorDesc({2, 5}, ACL_FLOAT16, ACL_FORMAT_ND);
    int64_t numTopk = 3;
    bool paddedMode = false;

    auto ut = OP_API_UT(aclnnMoeTokenPermuteGrad, INPUT(permutedOutputGrad, nullptr, numTopk, paddedMode), OUTPUT(out));
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor);
    EXPECT_EQ(getWorkspaceResult, ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_moe_token_permute_grad_test, Ascend950_moe_token_permute_grad_out_nullptr)
{
    auto permutedOutputGrad = TensorDesc({6, 5}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto sortedIndices = TensorDesc({6}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 2);
    int64_t numTopk = 3;
    bool paddedMode = false;

    auto ut = OP_API_UT(aclnnMoeTokenPermuteGrad, INPUT(permutedOutputGrad, sortedIndices, numTopk, paddedMode),
                        OUTPUT(nullptr));
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor);
    EXPECT_EQ(getWorkspaceResult, ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_moe_token_permute_grad_test, Ascend950_moe_token_permute_grad_padded_mode_invalid)
{
    auto permutedOutputGrad = TensorDesc({6, 5}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto sortedIndices = TensorDesc({6}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 2);
    auto out = TensorDesc({2, 5}, ACL_FLOAT16, ACL_FORMAT_ND);
    int64_t numTopk = 3;
    bool paddedMode = true;

    auto ut =
        OP_API_UT(aclnnMoeTokenPermuteGrad, INPUT(permutedOutputGrad, sortedIndices, numTopk, paddedMode), OUTPUT(out));
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor);
    EXPECT_EQ(getWorkspaceResult, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_moe_token_permute_grad_test, Ascend950_moe_token_permute_grad_permuted_output_grad_dim_zero)
{
    ASSERT_EQ(error_message::RegisterFormatErrorMessage(kEz0011ErrorMessage, sizeof(kEz0011ErrorMessage) - 1), 0);
    auto permutedOutputGrad = TensorDesc({}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto sortedIndices = TensorDesc({6}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 2);
    auto out = TensorDesc({2, 5}, ACL_FLOAT16, ACL_FORMAT_ND);
    int64_t numTopk = 3;
    bool paddedMode = false;

    auto ut =
        OP_API_UT(aclnnMoeTokenPermuteGrad, INPUT(permutedOutputGrad, sortedIndices, numTopk, paddedMode), OUTPUT(out));
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    (void)ErrorManager::GetInstance().GetRawErrorMessages();
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor);
    EXPECT_EQ(getWorkspaceResult, ACLNN_ERR_PARAM_INVALID);

    int32_t shapeDimReports = 0;
    for (const auto& item : ErrorManager::GetInstance().GetRawErrorMessages()) {
        SCOPED_TRACE(item.error_id + " (" + item.error_message + ")");
        EXPECT_NE(item.error_id, "EZ9999");
        if (item.error_id == "EZ0011") {
            shapeDimReports++;
            EXPECT_NE(item.error_message.find("permutedOutputGrad"), std::string::npos);
        }
    }
    EXPECT_EQ(shapeDimReports, 1);
}

TEST_F(l2_moe_token_permute_grad_test, Ascend950_moe_token_permute_grad_permuted_output_grad_dtype_invalid)
{
    auto permutedOutputGrad = TensorDesc({6, 5}, ACL_INT8, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto sortedIndices = TensorDesc({6}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 2);
    auto out = TensorDesc({2, 5}, ACL_INT8, ACL_FORMAT_ND);
    int64_t numTopk = 3;
    bool paddedMode = false;

    auto ut =
        OP_API_UT(aclnnMoeTokenPermuteGrad, INPUT(permutedOutputGrad, sortedIndices, numTopk, paddedMode), OUTPUT(out));
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor);
    EXPECT_EQ(getWorkspaceResult, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_moe_token_permute_grad_test, Ascend950_moe_token_permute_grad_sorted_indices_dtype_invalid)
{
    auto permutedOutputGrad = TensorDesc({6, 5}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto sortedIndices = TensorDesc({6}, ACL_INT64, ACL_FORMAT_ND).ValueRange(0, 2);
    auto out = TensorDesc({2, 5}, ACL_FLOAT16, ACL_FORMAT_ND);
    int64_t numTopk = 3;
    bool paddedMode = false;

    auto ut =
        OP_API_UT(aclnnMoeTokenPermuteGrad, INPUT(permutedOutputGrad, sortedIndices, numTopk, paddedMode), OUTPUT(out));
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor);
    EXPECT_EQ(getWorkspaceResult, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_moe_token_permute_grad_test, Ascend950_moe_token_permute_grad_out_dtype_invalid)
{
    auto permutedOutputGrad = TensorDesc({6, 5}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto sortedIndices = TensorDesc({6}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 2);
    auto out = TensorDesc({2, 5}, ACL_INT8, ACL_FORMAT_ND);
    int64_t numTopk = 3;
    bool paddedMode = false;

    auto ut =
        OP_API_UT(aclnnMoeTokenPermuteGrad, INPUT(permutedOutputGrad, sortedIndices, numTopk, paddedMode), OUTPUT(out));
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor);
    EXPECT_EQ(getWorkspaceResult, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_moe_token_permute_grad_test, Ascend950_moe_token_permute_grad_dtype_diff)
{
    auto permutedOutputGrad = TensorDesc({6, 5}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto sortedIndices = TensorDesc({6}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 2);
    auto out = TensorDesc({2, 5}, ACL_FLOAT, ACL_FORMAT_ND);
    int64_t numTopk = 3;
    bool paddedMode = false;

    auto ut =
        OP_API_UT(aclnnMoeTokenPermuteGrad, INPUT(permutedOutputGrad, sortedIndices, numTopk, paddedMode), OUTPUT(out));
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor);
    EXPECT_EQ(getWorkspaceResult, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_moe_token_permute_grad_test, Ascend950_moe_token_permute_grad_execute)
{
    auto permutedOutputGrad = TensorDesc({6, 5}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto sortedIndices = TensorDesc({6}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 2);
    auto out = TensorDesc({2, 5}, ACL_FLOAT16, ACL_FORMAT_ND);
    int64_t numTopk = 3;
    bool paddedMode = false;

    auto ut =
        OP_API_UT(aclnnMoeTokenPermuteGrad, INPUT(permutedOutputGrad, sortedIndices, numTopk, paddedMode), OUTPUT(out));
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor);
    EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);

    aclnnStatus execRet = aclnnMoeTokenPermuteGrad(nullptr, workspaceSize, executor, nullptr);
    EXPECT_THAT(execRet, testing::AnyOf(testing::Eq(ACLNN_SUCCESS), testing::Eq(ACLNN_ERR_PARAM_NULLPTR),
                                        testing::Eq(ACLNN_ERR_PARAM_INVALID)));
}

// The hidden-dimension warning must not override the existing paddedMode error.
TEST_F(l2_moe_token_permute_grad_test, HiddenShapeWarningPreservesPaddedModeValidation)
{
    struct ShapeCase {
        const char* name;
        vector<int64_t> gradShape;
        vector<int64_t> outShape;
    };
    const vector<ShapeCase> cases = {
        {"gradient rank guard", {30}, {2, 5}}, {"output rank guard", {6, 5}, {10}},
        {"hidden too small", {6, 5}, {2, 4}},  {"hidden too large", {6, 5}, {2, 6}},
        {"matching hidden", {6, 5}, {2, 5}},
    };
    for (const auto& shapeCase : cases) {
        SCOPED_TRACE(shapeCase.name);
        auto permutedOutputGrad = TensorDesc(shapeCase.gradShape, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
        auto sortedIndices = TensorDesc({6}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 2);
        auto out = TensorDesc(shapeCase.outShape, ACL_FLOAT16, ACL_FORMAT_ND);
        int64_t numTopk = 3;
        bool paddedMode = true;
        auto ut = OP_API_UT(aclnnMoeTokenPermuteGrad, INPUT(permutedOutputGrad, sortedIndices, numTopk, paddedMode),
                            OUTPUT(out));
        uint64_t workspaceSize = 12345;
        aclOpExecutor* executor = nullptr;
        EXPECT_EQ(ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor), ACLNN_ERR_PARAM_INVALID);
        EXPECT_EQ(workspaceSize, 12345U);
    }
}

namespace {
void ExpectNoOpShapeOrInternalError()
{
    // In op_api UT, L2_DFX_PHASE_1 runs before parameter validation and may record unrelated runtime/DFX items in
    // ErrorManager, so verify warning-only shape checks never emit shape or internal ErrorManager codes.
    const auto errors = ErrorManager::GetInstance().GetRawErrorMessages();
    std::ostringstream detail;
    bool hasUnexpectedCode = false;
    for (const auto& item : errors) {
        detail << item.error_id << " (" << item.error_message << "); ";
        if (item.error_id == "EZ0010" || item.error_id == "EZ0011" || item.error_id == "EZ0015" ||
            item.error_id == "EZ9999" || item.error_id == "EZ9903" || item.error_id == "EZ1001") {
            hasUnexpectedCode = true;
        }
    }
    SCOPED_TRACE(detail.str());
    EXPECT_FALSE(hasUnexpectedCode);
}
} // namespace

TEST_F(l2_moe_token_permute_grad_test, ShapeWarningsPreserveBaselineSuccess)
{
    struct ShapeCase {
        const char* name;
        vector<int64_t> gradShape;
        vector<int64_t> indicesShape;
        vector<int64_t> outShape;
    };
    const vector<ShapeCase> cases = {
        {"1D gradient", {30}, {6}, {2, 5}},
        {"3D gradient", {6, 5, 1}, {6}, {2, 5}},
        {"2D indices", {6, 5}, {2, 3}, {2, 5}},
        {"1D output", {6, 5}, {6}, {10}},
        {"too few output rows", {6, 5}, {6}, {1, 5}},
        {"too many output rows", {6, 5}, {6}, {3, 5}},
        {"indices not multiple of topK", {7, 5}, {7}, {2, 5}},
    };
    for (const auto& shapeCase : cases) {
        SCOPED_TRACE(shapeCase.name);
        auto permutedOutputGrad = TensorDesc(shapeCase.gradShape, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
        auto sortedIndices = TensorDesc(shapeCase.indicesShape, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 2);
        auto out = TensorDesc(shapeCase.outShape, ACL_FLOAT16, ACL_FORMAT_ND);
        int64_t numTopk = 3;
        bool paddedMode = false;
        auto ut = OP_API_UT(aclnnMoeTokenPermuteGrad, INPUT(permutedOutputGrad, sortedIndices, numTopk, paddedMode),
                            OUTPUT(out));
        uint64_t workspaceSize = 0;
        aclOpExecutor* executor = nullptr;
        (void)ErrorManager::GetInstance().GetRawErrorMessages();
        EXPECT_EQ(ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor), ACLNN_SUCCESS);
        ExpectNoOpShapeOrInternalError();
    }
}

TEST_F(l2_moe_token_permute_grad_test, AcceptsSlicedGradientWithFullIndices)
{
    auto permutedOutputGrad = TensorDesc({4, 5}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto sortedIndices = TensorDesc({6}, ACL_INT32, ACL_FORMAT_ND);
    auto out = TensorDesc({2, 5}, ACL_FLOAT16, ACL_FORMAT_ND);
    int64_t numTopk = 3;
    bool paddedMode = false;
    auto ut =
        OP_API_UT(aclnnMoeTokenPermuteGrad, INPUT(permutedOutputGrad, sortedIndices, numTopk, paddedMode), OUTPUT(out));
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    (void)ErrorManager::GetInstance().GetRawErrorMessages();
    EXPECT_EQ(ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor), ACLNN_SUCCESS);
    ExpectNoOpShapeOrInternalError();
}
