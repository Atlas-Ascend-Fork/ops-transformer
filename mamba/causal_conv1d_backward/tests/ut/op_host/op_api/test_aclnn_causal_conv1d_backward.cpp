/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <vector>
#include <gmock/gmock.h>
#include "gtest/gtest.h"
#include "../../../../op_api/aclnn_causal_conv1d_backward.h"
#include "opdev/platform.h"
#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/op_api_ut.h"

using namespace std;

class l2_causal_conv1d_backward_test : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        op::SetPlatformSocVersion(op::SocVersion::ASCEND950);
    }
};

TEST_F(l2_causal_conv1d_backward_test, Ascend950_bwd_fp16_basic)
{
    auto gradY = TensorDesc({4, 16, 512}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto x = TensorDesc({4, 16, 512}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto weight = TensorDesc({4, 512}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto gradX = TensorDesc({4, 16, 512}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto gradWeight = TensorDesc({4, 512}, ACL_FLOAT16, ACL_FORMAT_ND);
    const char* activation = "silu";
    auto ut =
        OP_API_UT(aclnnCausalConv1dBackward, INPUT(gradY, x, weight, nullptr, activation), OUTPUT(gradX, gradWeight));
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus ret = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor);
    EXPECT_EQ(ret, ACLNN_SUCCESS);
}

TEST_F(l2_causal_conv1d_backward_test, Ascend950_bwd_bf16_basic)
{
    auto gradY = TensorDesc({4, 16, 512}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto x = TensorDesc({4, 16, 512}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto weight = TensorDesc({4, 512}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto gradX = TensorDesc({4, 16, 512}, ACL_BF16, ACL_FORMAT_ND);
    auto gradWeight = TensorDesc({4, 512}, ACL_BF16, ACL_FORMAT_ND);
    const char* activation = "silu";
    auto ut =
        OP_API_UT(aclnnCausalConv1dBackward, INPUT(gradY, x, weight, nullptr, activation), OUTPUT(gradX, gradWeight));
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus ret = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor);
    EXPECT_EQ(ret, ACLNN_SUCCESS);
}

TEST_F(l2_causal_conv1d_backward_test, Ascend950_bwd_varlen_basic)
{
    auto gradY = TensorDesc({64, 512}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto x = TensorDesc({64, 512}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto weight = TensorDesc({4, 512}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto queryStartLoc = TensorDesc({3}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 64);
    auto gradX = TensorDesc({64, 512}, ACL_BF16, ACL_FORMAT_ND);
    auto gradWeight = TensorDesc({4, 512}, ACL_BF16, ACL_FORMAT_ND);
    const char* activation = "silu";
    auto ut = OP_API_UT(aclnnCausalConv1dBackward, INPUT(gradY, x, weight, queryStartLoc, activation),
                        OUTPUT(gradX, gradWeight));
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus ret = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor);
    EXPECT_EQ(ret, ACLNN_SUCCESS);
}

TEST_F(l2_causal_conv1d_backward_test, Ascend950_bwd_act_none)
{
    auto gradY = TensorDesc({2, 8, 512}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto x = TensorDesc({2, 8, 512}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto weight = TensorDesc({4, 512}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto gradX = TensorDesc({2, 8, 512}, ACL_BF16, ACL_FORMAT_ND);
    auto gradWeight = TensorDesc({4, 512}, ACL_BF16, ACL_FORMAT_ND);
    const char* activation = "none";
    auto ut =
        OP_API_UT(aclnnCausalConv1dBackward, INPUT(gradY, x, weight, nullptr, activation), OUTPUT(gradX, gradWeight));
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus ret = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor);
    EXPECT_EQ(ret, ACLNN_SUCCESS);
}

TEST_F(l2_causal_conv1d_backward_test, Ascend950_bwd_gradY_nullptr)
{
    auto x = TensorDesc({4, 16, 512}, ACL_BF16, ACL_FORMAT_ND);
    auto weight = TensorDesc({4, 512}, ACL_BF16, ACL_FORMAT_ND);
    auto gradX = TensorDesc({4, 16, 512}, ACL_BF16, ACL_FORMAT_ND);
    auto gradWeight = TensorDesc({4, 512}, ACL_BF16, ACL_FORMAT_ND);
    const char* activation = "silu";
    auto ut = OP_API_UT(aclnnCausalConv1dBackward, INPUT((aclTensor*)nullptr, x, weight, nullptr, activation),
                        OUTPUT(gradX, gradWeight));
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus ret = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor);
    EXPECT_EQ(ret, ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_causal_conv1d_backward_test, Ascend950_bwd_x_nullptr)
{
    auto gradY = TensorDesc({4, 16, 512}, ACL_BF16, ACL_FORMAT_ND);
    auto weight = TensorDesc({4, 512}, ACL_BF16, ACL_FORMAT_ND);
    auto gradX = TensorDesc({4, 16, 512}, ACL_BF16, ACL_FORMAT_ND);
    auto gradWeight = TensorDesc({4, 512}, ACL_BF16, ACL_FORMAT_ND);
    const char* activation = "silu";
    auto ut = OP_API_UT(aclnnCausalConv1dBackward, INPUT(gradY, (aclTensor*)nullptr, weight, nullptr, activation),
                        OUTPUT(gradX, gradWeight));
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus ret = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor);
    EXPECT_EQ(ret, ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_causal_conv1d_backward_test, Ascend950_bwd_gradX_nullptr)
{
    auto gradY = TensorDesc({4, 16, 512}, ACL_BF16, ACL_FORMAT_ND);
    auto x = TensorDesc({4, 16, 512}, ACL_BF16, ACL_FORMAT_ND);
    auto weight = TensorDesc({4, 512}, ACL_BF16, ACL_FORMAT_ND);
    auto gradWeight = TensorDesc({4, 512}, ACL_BF16, ACL_FORMAT_ND);
    const char* activation = "silu";
    auto ut = OP_API_UT(aclnnCausalConv1dBackward, INPUT(gradY, x, weight, nullptr, activation),
                        OUTPUT((aclTensor*)nullptr, gradWeight));
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus ret = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor);
    EXPECT_EQ(ret, ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_causal_conv1d_backward_test, Ascend950_bwd_dtype_invalid)
{
    auto gradY = TensorDesc({4, 16, 512}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto x = TensorDesc({4, 16, 512}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto weight = TensorDesc({4, 512}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto gradX = TensorDesc({4, 16, 512}, ACL_FLOAT, ACL_FORMAT_ND);
    auto gradWeight = TensorDesc({4, 512}, ACL_FLOAT, ACL_FORMAT_ND);
    const char* activation = "silu";
    auto ut =
        OP_API_UT(aclnnCausalConv1dBackward, INPUT(gradY, x, weight, nullptr, activation), OUTPUT(gradX, gradWeight));
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus ret = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor);
    EXPECT_EQ(ret, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_causal_conv1d_backward_test, Ascend950_bwd_dtype_mismatch)
{
    auto gradY = TensorDesc({4, 16, 512}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto x = TensorDesc({4, 16, 512}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto weight = TensorDesc({4, 512}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto gradX = TensorDesc({4, 16, 512}, ACL_BF16, ACL_FORMAT_ND);
    auto gradWeight = TensorDesc({4, 512}, ACL_BF16, ACL_FORMAT_ND);
    const char* activation = "silu";
    auto ut =
        OP_API_UT(aclnnCausalConv1dBackward, INPUT(gradY, x, weight, nullptr, activation), OUTPUT(gradX, gradWeight));
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus ret = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor);
    EXPECT_EQ(ret, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_causal_conv1d_backward_test, Ascend950_bwd_kernel_width_invalid)
{
    auto gradY = TensorDesc({4, 16, 512}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto x = TensorDesc({4, 16, 512}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto weight = TensorDesc({5, 512}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto gradX = TensorDesc({4, 16, 512}, ACL_BF16, ACL_FORMAT_ND);
    auto gradWeight = TensorDesc({5, 512}, ACL_BF16, ACL_FORMAT_ND);
    const char* activation = "silu";
    auto ut =
        OP_API_UT(aclnnCausalConv1dBackward, INPUT(gradY, x, weight, nullptr, activation), OUTPUT(gradX, gradWeight));
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus ret = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor);
    EXPECT_EQ(ret, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_causal_conv1d_backward_test, Ascend950_bwd_2d_without_qsl)
{
    auto gradY = TensorDesc({64, 512}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto x = TensorDesc({64, 512}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto weight = TensorDesc({4, 512}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto gradX = TensorDesc({64, 512}, ACL_BF16, ACL_FORMAT_ND);
    auto gradWeight = TensorDesc({4, 512}, ACL_BF16, ACL_FORMAT_ND);
    const char* activation = "silu";
    auto ut = OP_API_UT(aclnnCausalConv1dBackward, INPUT(gradY, x, weight, (aclTensor*)nullptr, activation),
                        OUTPUT(gradX, gradWeight));
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus ret = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor);
    EXPECT_EQ(ret, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_causal_conv1d_backward_test, Ascend950_bwd_activation_invalid)
{
    auto gradY = TensorDesc({4, 16, 512}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto x = TensorDesc({4, 16, 512}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto weight = TensorDesc({4, 512}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto gradX = TensorDesc({4, 16, 512}, ACL_BF16, ACL_FORMAT_ND);
    auto gradWeight = TensorDesc({4, 512}, ACL_BF16, ACL_FORMAT_ND);
    const char* activation = "gelu";
    auto ut =
        OP_API_UT(aclnnCausalConv1dBackward, INPUT(gradY, x, weight, nullptr, activation), OUTPUT(gradX, gradWeight));
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus ret = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor);
    EXPECT_EQ(ret, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_causal_conv1d_backward_test, Ascend950_bwd_shape_mismatch)
{
    auto gradY = TensorDesc({4, 16, 512}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto x = TensorDesc({4, 8, 512}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto weight = TensorDesc({4, 512}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto gradX = TensorDesc({4, 16, 512}, ACL_BF16, ACL_FORMAT_ND);
    auto gradWeight = TensorDesc({4, 512}, ACL_BF16, ACL_FORMAT_ND);
    const char* activation = "silu";
    auto ut =
        OP_API_UT(aclnnCausalConv1dBackward, INPUT(gradY, x, weight, nullptr, activation), OUTPUT(gradX, gradWeight));
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus ret = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor);
    EXPECT_EQ(ret, ACLNN_ERR_PARAM_INVALID);
}
