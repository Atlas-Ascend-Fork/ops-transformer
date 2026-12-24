/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdint>
#include <utility>
#include <vector>
#include "gtest/gtest.h"
#include "../../../op_api/aclnn_recurrent_gated_delta_rule.h"
#include "op_api_ut_common/tensor_desc.h"
#include "opdev/common_types.h"
#include "opdev/platform.h"

namespace {
class RecurrentGatedDeltaRuleApi : public testing::TestWithParam<op::SocVersion> {
protected:
    void SetUp() override
    {
        previousSoc = op::GetCurrentPlatformInfo().GetSocVersion();
        op::SetPlatformSocVersion(GetParam());
    }

    void TearDown() override
    {
        op::SetPlatformSocVersion(previousSoc);
    }

    using Tensor = decltype(TensorDesc().ToAclType());
    op::SocVersion previousSoc;
    Tensor query = TensorDesc({4, 2, 64}, ACL_BF16, ACL_FORMAT_ND).ToAclType();
    Tensor key = TensorDesc({4, 2, 64}, ACL_BF16, ACL_FORMAT_ND).ToAclType();
    Tensor value = TensorDesc({4, 4, 32}, ACL_BF16, ACL_FORMAT_ND).ToAclType();
    Tensor beta = TensorDesc({4, 4}, ACL_BF16, ACL_FORMAT_ND).ToAclType();
    Tensor state = TensorDesc({6, 4, 32, 64}, ACL_FLOAT, ACL_FORMAT_ND).ToAclType();
    Tensor lengths = TensorDesc({2}, ACL_INT32, ACL_FORMAT_ND).ToAclType();
    Tensor indices = TensorDesc({4}, ACL_INT32, ACL_FORMAT_ND).ToAclType();
    Tensor g = TensorDesc({4, 4}, ACL_FLOAT, ACL_FORMAT_ND).ToAclType();
    Tensor gk = TensorDesc({4, 4, 64}, ACL_FLOAT, ACL_FORMAT_ND).ToAclType();
    Tensor accepted = TensorDesc({2}, ACL_INT32, ACL_FORMAT_ND).ToAclType();
    Tensor out = TensorDesc({4, 4, 32}, ACL_BF16, ACL_FORMAT_ND).ToAclType();

    aclnnStatus Prepare()
    {
        uint64_t workspace = 0;
        aclOpExecutor* executor = nullptr;
        auto status = aclnnRecurrentGatedDeltaRuleGetWorkspaceSize(
            query.get(), key.get(), value.get(), beta.get(), state.get(), lengths.get(), indices.get(), g.get(),
            gk.get(), accepted.get(), 0.125F, out.get(), &workspace, &executor);
        if (status == ACLNN_SUCCESS) {
            EXPECT_NE(executor, nullptr);
        }
        if (executor != nullptr) {
            aclDestroyAclOpExecutor(executor);
        }
        return status;
    }

    void RejectShape(Tensor& arg, const std::vector<int64_t>& shape)
    {
        auto saved = std::move(arg);
        arg = TensorDesc(shape, static_cast<aclDataType>(saved->GetDataType()), ACL_FORMAT_ND).ToAclType();
        EXPECT_EQ(Prepare(), ACLNN_ERR_PARAM_INVALID) << testing::PrintToString(shape);
        arg = std::move(saved);
    }
};

TEST_P(RecurrentGatedDeltaRuleApi, PreservesStateRefStorageAndStrides)
{
    state = TensorDesc({6, 4, 32, 64}, ACL_FLOAT, ACL_FORMAT_ND, {8448, 2112, 64, 1}, 64, {6, 4, 33, 64}).ToAclType();
    const auto strides = state->GetViewStrides();
    const auto storage = state->GetStorageShape();
    ASSERT_EQ(Prepare(), ACLNN_SUCCESS);
    EXPECT_EQ(state->GetViewStrides(), strides);
    EXPECT_EQ(state->GetStorageShape(), storage);
    EXPECT_EQ(state->GetViewOffset(), 64);
}

TEST_P(RecurrentGatedDeltaRuleApi, AcceptsIndependentGatesAndMissingAcceptedTokens)
{
    state = TensorDesc({4, 4, 32, 64}, ACL_BF16, ACL_FORMAT_ND).ToAclType();
    accepted.reset();
    auto saved = std::move(g);
    EXPECT_EQ(Prepare(), ACLNN_SUCCESS);
    gk.reset();
    EXPECT_EQ(Prepare(), ACLNN_SUCCESS);
    g = std::move(saved);
    EXPECT_EQ(Prepare(), ACLNN_SUCCESS);
}

TEST_P(RecurrentGatedDeltaRuleApi, RejectsMissingRequiredTensors)
{
    size_t position = 0;
    for (auto* arg : {&query, &key, &value, &beta, &state, &lengths, &indices, &out}) {
        SCOPED_TRACE(position++);
        auto saved = std::move(*arg);
        EXPECT_EQ(Prepare(), ACLNN_ERR_PARAM_NULLPTR);
        *arg = std::move(saved);
    }
}

TEST_P(RecurrentGatedDeltaRuleApi, RejectsWrongRankAndDtype)
{
    size_t position = 0;
    for (auto* arg : {&query, &key, &value, &beta, &state, &lengths, &indices, &g, &gk, &accepted, &out}) {
        SCOPED_TRACE(position++);
        const auto& view = (*arg)->GetViewShape();
        std::vector<int64_t> shape;
        for (size_t axis = 0; axis < view.GetDimNum(); ++axis) {
            shape.push_back(view.GetDim(axis));
        }
        auto saved = std::move(*arg);
        *arg = TensorDesc(shape, ACL_INT8, ACL_FORMAT_ND).ToAclType();
        EXPECT_EQ(Prepare(), ACLNN_ERR_PARAM_INVALID);
        *arg = std::move(saved);
        shape.push_back(1);
        RejectShape(*arg, shape);
    }
}

TEST_P(RecurrentGatedDeltaRuleApi, RejectsOutOfRangeDimensionsAndUnevenGroups)
{
    RejectShape(query, {0, 2, 64});
    RejectShape(lengths, {0});
    RejectShape(query, {4, 257, 64});
    RejectShape(value, {4, 257, 32});
    RejectShape(query, {4, 2, 513});
    RejectShape(value, {4, 4, 513});
    RejectShape(value, {4, 3, 32});
    RejectShape(state, {3, 4, 32, 64});
}

TEST_P(RecurrentGatedDeltaRuleApi, RejectsMismatchedTokenHeadAndBatchAxes)
{
    RejectShape(key, {4, 2, 32});
    RejectShape(value, {3, 4, 32});
    RejectShape(beta, {4, 2});
    RejectShape(state, {6, 4, 64, 32});
    RejectShape(indices, {3});
    RejectShape(out, {4, 2, 32});
    RejectShape(g, {3, 4});
    RejectShape(gk, {4, 4, 32});
    RejectShape(accepted, {4});
}

INSTANTIATE_TEST_SUITE_P(Ascend950, RecurrentGatedDeltaRuleApi, testing::Values(op::SocVersion::ASCEND950));
INSTANTIATE_TEST_SUITE_P(Ascend960DT, RecurrentGatedDeltaRuleApi, testing::Values(op::SocVersion::ASCEND960DT));
INSTANTIATE_TEST_SUITE_P(Ascend960PR, RecurrentGatedDeltaRuleApi, testing::Values(op::SocVersion::ASCEND960PR));
} // namespace
