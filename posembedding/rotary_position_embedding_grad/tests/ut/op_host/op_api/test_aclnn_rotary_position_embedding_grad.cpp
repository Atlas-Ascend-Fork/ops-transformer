/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <vector>
#include <array>
#include <float.h>
#include "gtest/gtest.h"
#include "../../../../op_host/op_api/aclnn_rotary_position_embedding_grad.h"
#include "opdev/platform.h"
#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/op_api_ut.h"

using namespace std;

class l2_rotary_position_embedding_grad_test : public testing::Test {
protected:
    void SetUp() override
    {
        originalSocVersion_ = op::GetCurrentPlatformInfo().GetSocVersion();
        op::SetPlatformSocVersion(op::SocVersion::ASCEND910B);
        cout << "l2_rotary_position_embedding_grad_test SetUp" << endl;
    }

    void TearDown() override
    {
        op::SetPlatformSocVersion(originalSocVersion_);
        cout << "l2_rotary_position_embedding_grad_test TearDown" << endl;
    }

private:
    op::SocVersion originalSocVersion_ = op::SocVersion::ASCEND910B;
};

// dtype/format 首段校验门控在 regbase 平台：负向用例单独切 ASCEND950
class l2_rotary_position_embedding_grad_regbase_test : public testing::Test {
protected:
    void SetUp() override
    {
        originalSocVersion_ = op::GetCurrentPlatformInfo().GetSocVersion();
        op::SetPlatformSocVersion(op::SocVersion::ASCEND950);
    }

    void TearDown() override
    {
        op::SetPlatformSocVersion(originalSocVersion_);
    }

private:
    op::SocVersion originalSocVersion_ = op::SocVersion::ASCEND910B;
};

TEST_F(l2_rotary_position_embedding_grad_test, rotary_position_embedding_grad_fp32)
{
    auto dy = TensorDesc({8, 1, 1, 64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto cos = TensorDesc({1, 1, 1, 64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 8);
    auto sin = TensorDesc({1, 1, 1, 64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 8);
    int64_t mode = 0;
    auto dx = TensorDesc({8, 1, 1, 64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto dcos = TensorDesc({1, 1, 1, 64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto dsin = TensorDesc({1, 1, 1, 64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnRotaryPositionEmbeddingGrad, INPUT(dy, cos, sin, nullptr, mode), OUTPUT(dx, dcos, dsin));
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor);
    EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
}

TEST_F(l2_rotary_position_embedding_grad_test, rotary_position_embedding_grad_with_x_fp16)
{
    auto dy = TensorDesc({8, 1, 1, 64}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto cos = TensorDesc({1, 1, 1, 64}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(0, 8);
    auto sin = TensorDesc({1, 1, 1, 64}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(0, 8);
    auto x = TensorDesc({8, 1, 1, 64}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    int64_t mode = 1;
    auto dx = TensorDesc({8, 1, 1, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto dcos = TensorDesc({1, 1, 1, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto dsin = TensorDesc({1, 1, 1, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnRotaryPositionEmbeddingGrad, INPUT(dy, cos, sin, x, mode), OUTPUT(dx, dcos, dsin));
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor);
    EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
}

TEST_F(l2_rotary_position_embedding_grad_test, rotary_position_embedding_grad_dy_nullptr)
{
    auto cos = TensorDesc({1, 1, 1, 64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 8);
    auto sin = TensorDesc({1, 1, 1, 64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 8);
    int64_t mode = 0;
    auto dx = TensorDesc({8, 1, 1, 64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto dcos = TensorDesc({1, 1, 1, 64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto dsin = TensorDesc({1, 1, 1, 64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut =
        OP_API_UT(aclnnRotaryPositionEmbeddingGrad, INPUT(nullptr, cos, sin, nullptr, mode), OUTPUT(dx, dcos, dsin));
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor);
    EXPECT_EQ(getWorkspaceResult, ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_rotary_position_embedding_grad_regbase_test, rotary_position_embedding_grad_mode_out_of_range)
{
    auto dy = TensorDesc({8, 1, 1, 64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto cos = TensorDesc({1, 1, 1, 64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 8);
    auto sin = TensorDesc({1, 1, 1, 64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 8);
    int64_t mode = 4;
    auto dx = TensorDesc({8, 1, 1, 64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto dcos = TensorDesc({1, 1, 1, 64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto dsin = TensorDesc({1, 1, 1, 64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnRotaryPositionEmbeddingGrad, INPUT(dy, cos, sin, nullptr, mode), OUTPUT(dx, dcos, dsin));
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor);
    EXPECT_EQ(getWorkspaceResult, ACLNN_ERR_INNER_TILING_ERROR);
}

TEST_F(l2_rotary_position_embedding_grad_regbase_test, rotary_position_embedding_grad_shape_mismatch)
{
    auto dy = TensorDesc({8, 1, 1, 64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto cos = TensorDesc({1, 1, 1, 32}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 8);
    auto sin = TensorDesc({1, 1, 1, 32}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 8);
    int64_t mode = 0;
    auto dx = TensorDesc({8, 1, 1, 64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto dcos = TensorDesc({1, 1, 1, 32}, ACL_FLOAT, ACL_FORMAT_ND);
    auto dsin = TensorDesc({1, 1, 1, 32}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnRotaryPositionEmbeddingGrad, INPUT(dy, cos, sin, nullptr, mode), OUTPUT(dx, dcos, dsin));
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor);
    EXPECT_EQ(getWorkspaceResult, ACLNN_ERR_PARAM_INVALID);
}

// issue 3280：xOptional 非法 dtype 首段返回 161002
TEST_F(l2_rotary_position_embedding_grad_regbase_test, rotary_position_embedding_grad_x_bad_dtype)
{
    auto dy = TensorDesc({8, 1, 1, 64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto cos = TensorDesc({1, 1, 1, 64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 8);
    auto sin = TensorDesc({1, 1, 1, 64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 8);
    auto x = TensorDesc({8, 1, 1, 64}, ACL_INT32, ACL_FORMAT_ND);
    int64_t mode = 0;
    auto dx = TensorDesc({8, 1, 1, 64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto dcos = TensorDesc({1, 1, 1, 64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto dsin = TensorDesc({1, 1, 1, 64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnRotaryPositionEmbeddingGrad, INPUT(dy, cos, sin, x, mode), OUTPUT(dx, dcos, dsin));
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor);
    EXPECT_EQ(getWorkspaceResult, ACLNN_ERR_PARAM_INVALID);
}

// issue 3288：xOptional 非法 format 首段返回 161002
TEST_F(l2_rotary_position_embedding_grad_regbase_test, rotary_position_embedding_grad_x_bad_format)
{
    auto dy = TensorDesc({8, 1, 1, 64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto cos = TensorDesc({1, 1, 1, 64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 8);
    auto sin = TensorDesc({1, 1, 1, 64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 8);
    auto x = TensorDesc({8, 1, 1, 64}, ACL_FLOAT, ACL_FORMAT_FRACTAL_NZ);
    int64_t mode = 0;
    auto dx = TensorDesc({8, 1, 1, 64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto dcos = TensorDesc({1, 1, 1, 64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto dsin = TensorDesc({1, 1, 1, 64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnRotaryPositionEmbeddingGrad, INPUT(dy, cos, sin, x, mode), OUTPUT(dx, dcos, dsin));
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor);
    EXPECT_EQ(getWorkspaceResult, ACLNN_ERR_PARAM_INVALID);
}

// ---- regbase（Ascend950）首段入参校验补充用例 ----

TEST_F(l2_rotary_position_embedding_grad_regbase_test, rotary_position_embedding_grad_cos_bad_dtype)
{
    auto dy = TensorDesc({8, 1, 1, 64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto cos = TensorDesc({1, 1, 1, 64}, ACL_INT8, ACL_FORMAT_ND);
    auto sin = TensorDesc({1, 1, 1, 64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 8);
    auto dx = TensorDesc({8, 1, 1, 64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto dcos = TensorDesc({1, 1, 1, 64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto dsin = TensorDesc({1, 1, 1, 64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnRotaryPositionEmbeddingGrad, INPUT(dy, cos, sin, nullptr, 0), OUTPUT(dx, dcos, dsin));
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor);
    EXPECT_EQ(getWorkspaceResult, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_rotary_position_embedding_grad_regbase_test, rotary_position_embedding_grad_dtype_mismatch)
{
    auto dy = TensorDesc({8, 1, 1, 64}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto cos = TensorDesc({1, 1, 1, 64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 8);
    auto sin = TensorDesc({1, 1, 1, 64}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(0, 8);
    auto dx = TensorDesc({8, 1, 1, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto dcos = TensorDesc({1, 1, 1, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto dsin = TensorDesc({1, 1, 1, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnRotaryPositionEmbeddingGrad, INPUT(dy, cos, sin, nullptr, 0), OUTPUT(dx, dcos, dsin));
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor);
    EXPECT_EQ(getWorkspaceResult, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_rotary_position_embedding_grad_regbase_test, rotary_position_embedding_grad_cos_bad_format)
{
    auto dy = TensorDesc({8, 1, 1, 64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto cos = TensorDesc({1, 1, 1, 64}, ACL_FLOAT, ACL_FORMAT_FRACTAL_NZ);
    auto sin = TensorDesc({1, 1, 1, 64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 8);
    auto dx = TensorDesc({8, 1, 1, 64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto dcos = TensorDesc({1, 1, 1, 64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto dsin = TensorDesc({1, 1, 1, 64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnRotaryPositionEmbeddingGrad, INPUT(dy, cos, sin, nullptr, 0), OUTPUT(dx, dcos, dsin));
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor);
    EXPECT_EQ(getWorkspaceResult, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_rotary_position_embedding_grad_regbase_test, rotary_position_embedding_grad_cos_sin_mismatch)
{
    auto dy = TensorDesc({8, 1, 1, 64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto cos = TensorDesc({1, 1, 1, 64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 8);
    auto sin = TensorDesc({1, 1, 1, 32}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 8);
    auto dx = TensorDesc({8, 1, 1, 64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto dcos = TensorDesc({1, 1, 1, 64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto dsin = TensorDesc({1, 1, 1, 32}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnRotaryPositionEmbeddingGrad, INPUT(dy, cos, sin, nullptr, 0), OUTPUT(dx, dcos, dsin));
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor);
    EXPECT_EQ(getWorkspaceResult, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_rotary_position_embedding_grad_regbase_test, rotary_position_embedding_grad_rank_mismatch)
{
    auto dy = TensorDesc({8, 1, 1, 64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto cos = TensorDesc({1, 1, 64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 8);
    auto sin = TensorDesc({1, 1, 64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 8);
    auto dx = TensorDesc({8, 1, 1, 64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto dcos = TensorDesc({1, 1, 64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto dsin = TensorDesc({1, 1, 64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnRotaryPositionEmbeddingGrad, INPUT(dy, cos, sin, nullptr, 0), OUTPUT(dx, dcos, dsin));
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor);
    EXPECT_EQ(getWorkspaceResult, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_rotary_position_embedding_grad_regbase_test, rotary_position_embedding_grad_broadcast_violation)
{
    auto dy = TensorDesc({8, 1, 1, 64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto cos = TensorDesc({1, 2, 1, 64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 8);
    auto sin = TensorDesc({1, 2, 1, 64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 8);
    auto dx = TensorDesc({8, 1, 1, 64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto dcos = TensorDesc({1, 2, 1, 64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto dsin = TensorDesc({1, 2, 1, 64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnRotaryPositionEmbeddingGrad, INPUT(dy, cos, sin, nullptr, 0), OUTPUT(dx, dcos, dsin));
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor);
    EXPECT_EQ(getWorkspaceResult, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_rotary_position_embedding_grad_regbase_test, rotary_position_embedding_grad_dx_mismatch)
{
    auto dy = TensorDesc({8, 1, 1, 64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto cos = TensorDesc({1, 1, 1, 64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 8);
    auto sin = TensorDesc({1, 1, 1, 64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 8);
    auto dx = TensorDesc({8, 1, 1, 32}, ACL_FLOAT, ACL_FORMAT_ND);
    auto dcos = TensorDesc({1, 1, 1, 64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto dsin = TensorDesc({1, 1, 1, 64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnRotaryPositionEmbeddingGrad, INPUT(dy, cos, sin, nullptr, 0), OUTPUT(dx, dcos, dsin));
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor);
    EXPECT_EQ(getWorkspaceResult, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_rotary_position_embedding_grad_regbase_test, rotary_position_embedding_grad_dcos_mismatch)
{
    auto dy = TensorDesc({8, 1, 1, 64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto cos = TensorDesc({1, 1, 1, 64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 8);
    auto sin = TensorDesc({1, 1, 1, 64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 8);
    auto x = TensorDesc({8, 1, 1, 64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto dx = TensorDesc({8, 1, 1, 64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto dcos = TensorDesc({1, 1, 1, 32}, ACL_FLOAT, ACL_FORMAT_ND);
    auto dsin = TensorDesc({1, 1, 1, 64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnRotaryPositionEmbeddingGrad, INPUT(dy, cos, sin, x, 0), OUTPUT(dx, dcos, dsin));
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor);
    EXPECT_EQ(getWorkspaceResult, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_rotary_position_embedding_grad_regbase_test, rotary_position_embedding_grad_dsin_mismatch)
{
    auto dy = TensorDesc({8, 1, 1, 64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto cos = TensorDesc({1, 1, 1, 64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 8);
    auto sin = TensorDesc({1, 1, 1, 64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 8);
    auto x = TensorDesc({8, 1, 1, 64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto dx = TensorDesc({8, 1, 1, 64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto dcos = TensorDesc({1, 1, 1, 64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto dsin = TensorDesc({1, 1, 1, 32}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnRotaryPositionEmbeddingGrad, INPUT(dy, cos, sin, x, 0), OUTPUT(dx, dcos, dsin));
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor);
    EXPECT_EQ(getWorkspaceResult, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_rotary_position_embedding_grad_regbase_test, rotary_position_embedding_grad_x_mismatch)
{
    auto dy = TensorDesc({8, 1, 1, 64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto cos = TensorDesc({1, 1, 1, 64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 8);
    auto sin = TensorDesc({1, 1, 1, 64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 8);
    auto x = TensorDesc({8, 1, 1, 32}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto dx = TensorDesc({8, 1, 1, 64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto dcos = TensorDesc({1, 1, 1, 64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto dsin = TensorDesc({1, 1, 1, 64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnRotaryPositionEmbeddingGrad, INPUT(dy, cos, sin, x, 0), OUTPUT(dx, dcos, dsin));
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor);
    EXPECT_EQ(getWorkspaceResult, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_rotary_position_embedding_grad_regbase_test, rotary_position_embedding_grad_dcos_nullptr)
{
    auto dy = TensorDesc({8, 1, 1, 64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto cos = TensorDesc({1, 1, 1, 64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 8);
    auto sin = TensorDesc({1, 1, 1, 64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 8);
    auto dx = TensorDesc({8, 1, 1, 64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto dsin = TensorDesc({1, 1, 1, 64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnRotaryPositionEmbeddingGrad, INPUT(dy, cos, sin, nullptr, 0), OUTPUT(dx, nullptr, dsin));
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor);
    EXPECT_EQ(getWorkspaceResult, ACLNN_ERR_PARAM_NULLPTR);
}
