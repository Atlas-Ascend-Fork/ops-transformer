/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <float.h>
#include <thread>
#include <gmock/gmock.h>
#include <vector>
#include <array>
#include <functional>
#include "gtest/gtest.h"
#include "../../../../op_host/op_api/aclnn_chunk_gated_delta_rule.h"
#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/op_api_ut.h"
#include "opdev/platform.h"
#include "opdev/common_types.h"

using namespace std;
using namespace op;

class aclnnChunkGatedDeltaRule_test : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        op::SetPlatformSocVersion(op::SocVersion::ASCEND910B);
    }

    static void TearDownTestCase()
    {
        // cout << "aclnnChunkGatedDeltaRule_test TearDown" << endl;
    }
};

class aclnnChunkGatedDeltaRule_test_case {
public:
    uint32_t bs = 2;
    uint32_t seqLen = 100;
    uint32_t t = bs * seqLen;
    uint32_t nk = 4;
    uint32_t nv = 8;
    uint32_t dk = 128;
    uint32_t dv = 128;

    TensorDesc initialState;
    TensorDesc query;
    TensorDesc key;
    TensorDesc value;
    TensorDesc beta;
    TensorDesc actualSeqLengths;
    TensorDesc gOptional;
    TensorDesc out;
    TensorDesc finalState;

    void ApplyInvalidDtype(int validIdx, int32_t low, int32_t high)
    {
        const std::array<std::function<void()>, 10> cases = {
            []() {},
            [this, low, high]() {
                initialState = TensorDesc({bs, nv, dv, dk}, ACL_INT8, ACL_FORMAT_ND).ValueRange(low, high);
            },
            [this, low, high]() { query = TensorDesc({t, nk, dk}, ACL_INT8, ACL_FORMAT_ND).ValueRange(low, high); },
            [this, low, high]() { key = TensorDesc({t, nk, dk}, ACL_INT8, ACL_FORMAT_ND).ValueRange(low, high); },
            [this, low, high]() { value = TensorDesc({t, nv, dv}, ACL_INT8, ACL_FORMAT_ND).ValueRange(low, high); },
            [this, low, high]() { beta = TensorDesc({t, nv}, ACL_INT8, ACL_FORMAT_ND).ValueRange(low, high); },
            [this, low, high]() { actualSeqLengths = TensorDesc({bs}, ACL_INT8, ACL_FORMAT_ND).ValueRange(low, high); },
            [this, low, high]() { gOptional = TensorDesc({t, nv}, ACL_INT8, ACL_FORMAT_ND).ValueRange(low, high); },
            [this, low, high]() { out = TensorDesc({t, nv, dv}, ACL_INT8, ACL_FORMAT_ND).ValueRange(low, high); },
            [this, low, high]() {
                finalState = TensorDesc({bs, nv, dv, dk}, ACL_INT8, ACL_FORMAT_ND).ValueRange(low, high);
            },
        };
        if (validIdx >= 0 && validIdx < static_cast<int>(cases.size())) {
            cases[validIdx]();
        }
    }

    void ChunkGatedDeltaRuleTestCase(int validIdx, int nullIdx)
    {
        constexpr int32_t kValueLow = 0;
        constexpr int32_t kValueHigh = 1;
        // actualSeqLengths: [seqLen, 2 * seqLen, ..., bs * seqLen] 的等差序列
        vector<int32_t> actualSeqLens(bs, 0);
        for (uint32_t i = 0; i < bs; ++i) {
            actualSeqLens[i] = static_cast<int32_t>((i + 1) * seqLen);
        }

        initialState = TensorDesc({bs, nv, dv, dk}, ACL_BF16, ACL_FORMAT_ND).ValueRange(kValueLow, kValueHigh);
        query = TensorDesc({t, nk, dk}, ACL_BF16, ACL_FORMAT_ND).ValueRange(kValueLow, kValueHigh);
        key = TensorDesc({t, nk, dk}, ACL_BF16, ACL_FORMAT_ND).ValueRange(kValueLow, kValueHigh);
        value = TensorDesc({t, nv, dv}, ACL_BF16, ACL_FORMAT_ND).ValueRange(kValueLow, kValueHigh);
        beta = TensorDesc({t, nv}, ACL_BF16, ACL_FORMAT_ND).ValueRange(kValueLow, kValueHigh);
        actualSeqLengths = TensorDesc({bs}, ACL_INT32, ACL_FORMAT_ND).Value(actualSeqLens);
        gOptional = TensorDesc({t, nv}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(kValueLow, kValueHigh);
        out = TensorDesc({t, nv, dv}, ACL_BF16, ACL_FORMAT_ND).ValueRange(kValueLow, kValueHigh);
        finalState = TensorDesc({bs, nv, dv, dk}, ACL_BF16, ACL_FORMAT_ND).ValueRange(kValueLow, kValueHigh);
        ApplyInvalidDtype(validIdx, kValueLow, kValueHigh);
        aclnnStatus aclRet = utTest(nullIdx);
        // 空指针返回 ACLNN_ERR_PARAM_NULLPTR；dtype 非法返回 ACLNN_ERR_PARAM_INVALID；
        // 仅 gOptional 允许为空（nullIdx == 7）时仍视为合法
        bool nullPtrCase = (nullIdx != 0 && nullIdx != 7);
        aclnnStatus expected =
            nullPtrCase ? ACLNN_ERR_PARAM_NULLPTR : (validIdx == 0 ? ACLNN_SUCCESS : ACLNN_ERR_PARAM_INVALID);
        EXPECT_EQ(aclRet, expected);
    }

    aclnnStatus RunNullCase(int idx, uint64_t& ws)
    {
        constexpr float scale = 1.0f;
        switch (idx) {
            case 0:
                return OP_API_UT(aclnnChunkGatedDeltaRule,
                                 INPUT(query, key, value, beta, initialState, actualSeqLengths, gOptional, scale),
                                 OUTPUT(out, finalState))
                    .TestGetWorkspaceSize(&ws);
            case 1:
                return OP_API_UT(aclnnChunkGatedDeltaRule,
                                 INPUT(nullptr, key, value, beta, initialState, actualSeqLengths, gOptional, scale),
                                 OUTPUT(out, finalState))
                    .TestGetWorkspaceSize(&ws);
            case 2:
                return OP_API_UT(aclnnChunkGatedDeltaRule,
                                 INPUT(query, nullptr, value, beta, initialState, actualSeqLengths, gOptional, scale),
                                 OUTPUT(out, finalState))
                    .TestGetWorkspaceSize(&ws);
            case 3:
                return OP_API_UT(aclnnChunkGatedDeltaRule,
                                 INPUT(query, key, nullptr, beta, initialState, actualSeqLengths, gOptional, scale),
                                 OUTPUT(out, finalState))
                    .TestGetWorkspaceSize(&ws);
            case 4:
                return OP_API_UT(aclnnChunkGatedDeltaRule,
                                 INPUT(query, key, value, nullptr, initialState, actualSeqLengths, gOptional, scale),
                                 OUTPUT(out, finalState))
                    .TestGetWorkspaceSize(&ws);
            case 5:
                return OP_API_UT(aclnnChunkGatedDeltaRule,
                                 INPUT(query, key, value, beta, nullptr, actualSeqLengths, gOptional, scale),
                                 OUTPUT(out, finalState))
                    .TestGetWorkspaceSize(&ws);
            case 6:
                return OP_API_UT(aclnnChunkGatedDeltaRule,
                                 INPUT(query, key, value, beta, initialState, nullptr, gOptional, scale),
                                 OUTPUT(out, finalState))
                    .TestGetWorkspaceSize(&ws);
            case 7:
                return OP_API_UT(aclnnChunkGatedDeltaRule,
                                 INPUT(query, key, value, beta, initialState, actualSeqLengths, nullptr, scale),
                                 OUTPUT(out, finalState))
                    .TestGetWorkspaceSize(&ws);
            case 8:
                return OP_API_UT(aclnnChunkGatedDeltaRule,
                                 INPUT(query, key, value, beta, initialState, actualSeqLengths, gOptional, scale),
                                 OUTPUT(nullptr, finalState))
                    .TestGetWorkspaceSize(&ws);
            case 9:
                return OP_API_UT(aclnnChunkGatedDeltaRule,
                                 INPUT(query, key, value, beta, initialState, actualSeqLengths, gOptional, scale),
                                 OUTPUT(out, nullptr))
                    .TestGetWorkspaceSize(&ws);
            default:
                return OP_API_UT(aclnnChunkGatedDeltaRule,
                                 INPUT(query, key, value, beta, initialState, actualSeqLengths, gOptional, scale),
                                 OUTPUT(nullptr, nullptr))
                    .TestGetWorkspaceSize(&ws);
        }
    }

    aclnnStatus utTest(int nullIdx)
    {
        uint64_t ws = 0;
        return RunNullCase((nullIdx >= 0 && nullIdx <= 10) ? nullIdx : 10, ws);
    }
};

aclnnChunkGatedDeltaRule_test_case cgdr_test;
// case 0-9: validIdx=0~9, nullIdx=0（覆盖各输入/输出 dtype 非法）
// case 10-19: validIdx=0，nullIdx=1~10（覆盖各输入/输出为 nullptr）
TEST_F(aclnnChunkGatedDeltaRule_test, ascend910B2_test_opapi_case0)
{
    cgdr_test.ChunkGatedDeltaRuleTestCase(0, 0);
}
TEST_F(aclnnChunkGatedDeltaRule_test, ascend910B2_test_opapi_case1)
{
    cgdr_test.ChunkGatedDeltaRuleTestCase(1, 0);
}
TEST_F(aclnnChunkGatedDeltaRule_test, ascend910B2_test_opapi_case2)
{
    cgdr_test.ChunkGatedDeltaRuleTestCase(2, 0);
}
TEST_F(aclnnChunkGatedDeltaRule_test, ascend910B2_test_opapi_case3)
{
    cgdr_test.ChunkGatedDeltaRuleTestCase(3, 0);
}
TEST_F(aclnnChunkGatedDeltaRule_test, ascend910B2_test_opapi_case4)
{
    cgdr_test.ChunkGatedDeltaRuleTestCase(4, 0);
}
TEST_F(aclnnChunkGatedDeltaRule_test, ascend910B2_test_opapi_case5)
{
    cgdr_test.ChunkGatedDeltaRuleTestCase(5, 0);
}
TEST_F(aclnnChunkGatedDeltaRule_test, ascend910B2_test_opapi_case6)
{
    cgdr_test.ChunkGatedDeltaRuleTestCase(6, 0);
}
TEST_F(aclnnChunkGatedDeltaRule_test, ascend910B2_test_opapi_case7)
{
    cgdr_test.ChunkGatedDeltaRuleTestCase(7, 0);
}
TEST_F(aclnnChunkGatedDeltaRule_test, ascend910B2_test_opapi_case8)
{
    cgdr_test.ChunkGatedDeltaRuleTestCase(8, 0);
}
TEST_F(aclnnChunkGatedDeltaRule_test, ascend910B2_test_opapi_case9)
{
    cgdr_test.ChunkGatedDeltaRuleTestCase(9, 0);
}
TEST_F(aclnnChunkGatedDeltaRule_test, ascend910B2_test_opapi_case10)
{
    cgdr_test.ChunkGatedDeltaRuleTestCase(0, 1);
}
TEST_F(aclnnChunkGatedDeltaRule_test, ascend910B2_test_opapi_case11)
{
    cgdr_test.ChunkGatedDeltaRuleTestCase(0, 2);
}
TEST_F(aclnnChunkGatedDeltaRule_test, ascend910B2_test_opapi_case12)
{
    cgdr_test.ChunkGatedDeltaRuleTestCase(0, 3);
}
TEST_F(aclnnChunkGatedDeltaRule_test, ascend910B2_test_opapi_case13)
{
    cgdr_test.ChunkGatedDeltaRuleTestCase(0, 4);
}
TEST_F(aclnnChunkGatedDeltaRule_test, ascend910B2_test_opapi_case14)
{
    cgdr_test.ChunkGatedDeltaRuleTestCase(0, 5);
}
TEST_F(aclnnChunkGatedDeltaRule_test, ascend910B2_test_opapi_case15)
{
    cgdr_test.ChunkGatedDeltaRuleTestCase(0, 6);
}
TEST_F(aclnnChunkGatedDeltaRule_test, ascend910B2_test_opapi_case16)
{
    cgdr_test.ChunkGatedDeltaRuleTestCase(0, 7);
}
TEST_F(aclnnChunkGatedDeltaRule_test, ascend910B2_test_opapi_case17)
{
    cgdr_test.ChunkGatedDeltaRuleTestCase(0, 8);
}
TEST_F(aclnnChunkGatedDeltaRule_test, ascend910B2_test_opapi_case18)
{
    cgdr_test.ChunkGatedDeltaRuleTestCase(0, 9);
}
TEST_F(aclnnChunkGatedDeltaRule_test, ascend910B2_test_opapi_case19)
{
    cgdr_test.ChunkGatedDeltaRuleTestCase(0, 10);
}

namespace {
class ChunkGatedDeltaRuleApi : public testing::TestWithParam<op::SocVersion> {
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
    Tensor query = TensorDesc({4, 1, 64}, ACL_BF16, ACL_FORMAT_ND).ToAclType();
    Tensor key = TensorDesc({4, 1, 64}, ACL_BF16, ACL_FORMAT_ND).ToAclType();
    Tensor value = TensorDesc({4, 2, 32}, ACL_BF16, ACL_FORMAT_ND).ToAclType();
    Tensor beta = TensorDesc({4, 2}, ACL_BF16, ACL_FORMAT_ND).ToAclType();
    Tensor state = TensorDesc({2, 2, 32, 64}, ACL_FLOAT, ACL_FORMAT_ND).ToAclType();
    Tensor lengths = TensorDesc({2}, ACL_INT32, ACL_FORMAT_ND).Value(vector<int32_t>{2, 4}).ToAclType();
    Tensor g = TensorDesc({4, 2}, ACL_FLOAT, ACL_FORMAT_ND).ToAclType();
    Tensor out = TensorDesc({4, 2, 32}, ACL_BF16, ACL_FORMAT_ND).ToAclType();
    Tensor finalState = TensorDesc({2, 2, 32, 64}, ACL_FLOAT, ACL_FORMAT_ND).ToAclType();
    uint64_t workspace = 1;
    op::SocVersion previousSoc;

    aclnnStatus Prepare()
    {
        aclOpExecutor* executor = nullptr;
        auto status = aclnnChunkGatedDeltaRuleGetWorkspaceSize(query.get(), key.get(), value.get(), beta.get(),
                                                               state.get(), lengths.get(), g.get(), 0.125F, out.get(),
                                                               finalState.get(), &workspace, &executor);
        if (status == ACLNN_SUCCESS) {
            EXPECT_NE(executor, nullptr);
        }
        if (executor != nullptr) {
            aclDestroyAclOpExecutor(executor);
        }
        return status;
    }
};

TEST_P(ChunkGatedDeltaRuleApi, KeepsPaddedStateViewWithOffset)
{
    state = TensorDesc({2, 2, 32, 64}, ACL_FLOAT, ACL_FORMAT_ND, {8192, 4096, 64, 1}, 64, {2, 2, 64, 64}).ToAclType();
    const auto strides = state->GetViewStrides();
    const auto storage = state->GetStorageShape();
    ASSERT_EQ(Prepare(), ACLNN_SUCCESS);
    EXPECT_EQ(state->GetViewStrides(), strides);
    EXPECT_EQ(state->GetStorageShape(), storage);
    EXPECT_EQ(state->GetViewOffset(), 64);
}

TEST_P(ChunkGatedDeltaRuleApi, MaterializesInnerStateViewsWithoutGate)
{
    g.reset();
    finalState = TensorDesc({2, 2, 32, 64}, ACL_BF16, ACL_FORMAT_ND).ToAclType();
    for (const auto& stride : vector<vector<int64_t>>{{4096, 2048, 1, 32}, {4160, 2080, 65, 1}}) {
        SCOPED_TRACE(testing::PrintToString(stride));
        state = TensorDesc({2, 2, 32, 64}, ACL_BF16, ACL_FORMAT_ND, stride, 0, {2, 2, 32, 65}).ToAclType();
        const auto original = state->GetViewStrides();
        ASSERT_EQ(Prepare(), ACLNN_SUCCESS);
        EXPECT_EQ(state->GetViewStrides(), original);
    }
}

TEST_P(ChunkGatedDeltaRuleApi, EmptyOutputsRequireNoWorkspace)
{
    out = TensorDesc({0, 2, 32}, ACL_BF16, ACL_FORMAT_ND).ToAclType();
    finalState = TensorDesc({0, 2, 32, 64}, ACL_FLOAT, ACL_FORMAT_ND).ToAclType();
    ASSERT_EQ(Prepare(), ACLNN_SUCCESS);
    EXPECT_EQ(workspace, 0U);
}

TEST_P(ChunkGatedDeltaRuleApi, RejectsInvalidStateRankBeforeViewCreation)
{
    state = TensorDesc({2, 32, 64}, ACL_FLOAT, ACL_FORMAT_ND).ToAclType();
    EXPECT_EQ(Prepare(), ACLNN_ERR_INNER_CREATE_EXECUTOR);
}

TEST_P(ChunkGatedDeltaRuleApi, RejectsMissingRequiredTensors)
{
    size_t position = 0;
    for (auto* arg : {&query, &key, &value, &beta, &state, &lengths, &out, &finalState}) {
        SCOPED_TRACE(position++);
        auto saved = std::move(*arg);
        EXPECT_EQ(Prepare(), ACLNN_ERR_PARAM_NULLPTR);
        *arg = std::move(saved);
    }
}

TEST_P(ChunkGatedDeltaRuleApi, RejectsInvalidDtypesIncludingOptionalGate)
{
    size_t position = 0;
    for (auto* arg : {&query, &key, &value, &beta, &state, &lengths, &g, &out, &finalState}) {
        SCOPED_TRACE(position++);
        auto saved = std::move(*arg);
        const auto& view = saved->GetViewShape();
        vector<int64_t> shape;
        for (size_t axis = 0; axis < view.GetDimNum(); ++axis) {
            shape.push_back(view.GetDim(axis));
        }
        *arg = TensorDesc(shape, ACL_INT8, ACL_FORMAT_ND).ToAclType();
        EXPECT_EQ(Prepare(), ACLNN_ERR_PARAM_INVALID);
        *arg = std::move(saved);
    }
}

INSTANTIATE_TEST_SUITE_P(Ascend950, ChunkGatedDeltaRuleApi, testing::Values(op::SocVersion::ASCEND950));
INSTANTIATE_TEST_SUITE_P(Ascend960DT, ChunkGatedDeltaRuleApi, testing::Values(op::SocVersion::ASCEND960DT));
INSTANTIATE_TEST_SUITE_P(Ascend960PR, ChunkGatedDeltaRuleApi, testing::Values(op::SocVersion::ASCEND960PR));
} // namespace
