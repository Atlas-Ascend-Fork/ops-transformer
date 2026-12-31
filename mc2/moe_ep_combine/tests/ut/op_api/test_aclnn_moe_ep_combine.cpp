/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_aclnn_moe_ep_combine.cpp
 * \brief MoeEpCombine aclnn UT
 */

#include <gtest/gtest.h>
#include <gmock/gmock.h>
#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/tensor_desc.h"
#include "opdev/platform.h"
#include "aclnn/aclnn_base.h"
#include "../../../../common/moe/op_kernel/moe_shared_jetty_context.h"

extern "C" {
aclnnStatus aclnnMoeEpCombineGetWorkspaceSize(const aclTensor* context, const aclTensor* x, const aclTensor* topkIdx,
                                              const aclTensor* recvSrcMetadata, const aclTensor* numRecvTokensPerExpert,
                                              const aclTensor* topkWeights, const aclTensor* numRecvTokensPerRank,
                                              int64_t epWorldSize, int64_t epRankId, int64_t numExperts,
                                              int64_t numMaxTokensPerRank, int64_t cclBufferSize, int64_t topoType,
                                              int64_t rankNumPerServer, const char* commAlg,
                                              bool allowMultipleReduction, uint64_t* workspaceSize,
                                              aclOpExecutor** executor);
aclnnStatus aclnnMoeEpCombine(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream);
}

using namespace op;

class AclnnMoeEpCombineTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        op::SetPlatformNpuArch(Ops::Base::DAV_3510);
    }
};

TEST_F(AclnnMoeEpCombineTest, nullptr_context)
{
    auto x = TensorDesc({8, 7168}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto topkIdx = TensorDesc({8, 8}, ACL_INT32, ACL_FORMAT_ND);
    auto recvSrcMetadata = TensorDesc({896}, ACL_INT32, ACL_FORMAT_ND);
    auto numRecvTokensPerExpert = TensorDesc({4}, ACL_INT64, ACL_FORMAT_ND);
    auto topkWeights = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnMoeEpCombine,
                        INPUT(nullptr, x, topkIdx, recvSrcMetadata, numRecvTokensPerExpert, topkWeights, nullptr, 8, 0,
                              32, 8, 12000, 0, 8, "auto", false),
                        OUTPUT());
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    EXPECT_EQ(ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor), ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(AclnnMoeEpCombineTest, nullptr_x)
{
    auto context = TensorDesc({2052}, ACL_INT32, ACL_FORMAT_ND);
    auto topkIdx = TensorDesc({8, 8}, ACL_INT32, ACL_FORMAT_ND);
    auto recvSrcMetadata = TensorDesc({896}, ACL_INT32, ACL_FORMAT_ND);
    auto numRecvTokensPerExpert = TensorDesc({4}, ACL_INT64, ACL_FORMAT_ND);
    auto topkWeights = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnMoeEpCombine,
                        INPUT(context, nullptr, topkIdx, recvSrcMetadata, numRecvTokensPerExpert, topkWeights, nullptr,
                              8, 0, 32, 8, 12000, 0, 8, "auto", false),
                        OUTPUT());
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    EXPECT_EQ(ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor), ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(AclnnMoeEpCombineTest, invalid_epWorldSize)
{
    auto context = TensorDesc({2052}, ACL_INT32, ACL_FORMAT_ND);
    auto x = TensorDesc({8, 7168}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto topkIdx = TensorDesc({8, 8}, ACL_INT32, ACL_FORMAT_ND);
    auto recvSrcMetadata = TensorDesc({896}, ACL_INT32, ACL_FORMAT_ND);
    auto numRecvTokensPerExpert = TensorDesc({4}, ACL_INT64, ACL_FORMAT_ND);
    auto topkWeights = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnMoeEpCombine,
                        INPUT(context, x, topkIdx, recvSrcMetadata, numRecvTokensPerExpert, topkWeights, nullptr, 1, 0,
                              32, 8, 12000, 0, 1, "auto", false),
                        OUTPUT());
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    EXPECT_EQ(ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(AclnnMoeEpCombineTest, invalid_epRankId)
{
    auto context = TensorDesc({2052}, ACL_INT32, ACL_FORMAT_ND);
    auto x = TensorDesc({8, 7168}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto topkIdx = TensorDesc({8, 8}, ACL_INT32, ACL_FORMAT_ND);
    auto recvSrcMetadata = TensorDesc({896}, ACL_INT32, ACL_FORMAT_ND);
    auto numRecvTokensPerExpert = TensorDesc({4}, ACL_INT64, ACL_FORMAT_ND);
    auto topkWeights = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnMoeEpCombine,
                        INPUT(context, x, topkIdx, recvSrcMetadata, numRecvTokensPerExpert, topkWeights, nullptr, 8, 8,
                              32, 8, 12000, 0, 8, "auto", false),
                        OUTPUT());
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    EXPECT_EQ(ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(AclnnMoeEpCombineTest, invalid_numExpertsNotDivisible)
{
    auto context = TensorDesc({2052}, ACL_INT32, ACL_FORMAT_ND);
    auto x = TensorDesc({8, 7168}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto topkIdx = TensorDesc({8, 8}, ACL_INT32, ACL_FORMAT_ND);
    auto recvSrcMetadata = TensorDesc({896}, ACL_INT32, ACL_FORMAT_ND);
    auto numRecvTokensPerExpert = TensorDesc({4}, ACL_INT64, ACL_FORMAT_ND);
    auto topkWeights = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnMoeEpCombine,
                        INPUT(context, x, topkIdx, recvSrcMetadata, numRecvTokensPerExpert, topkWeights, nullptr, 8, 0,
                              30, 8, 12000, 0, 8, "auto", false),
                        OUTPUT());
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    EXPECT_EQ(ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(AclnnMoeEpCombineTest, invalid_numMaxTokensPerRank)
{
    auto context = TensorDesc({2052}, ACL_INT32, ACL_FORMAT_ND);
    auto x = TensorDesc({8, 7168}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto topkIdx = TensorDesc({8, 8}, ACL_INT32, ACL_FORMAT_ND);
    auto recvSrcMetadata = TensorDesc({896}, ACL_INT32, ACL_FORMAT_ND);
    auto numRecvTokensPerExpert = TensorDesc({4}, ACL_INT64, ACL_FORMAT_ND);
    auto topkWeights = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnMoeEpCombine,
                        INPUT(context, x, topkIdx, recvSrcMetadata, numRecvTokensPerExpert, topkWeights, nullptr, 8, 0,
                              32, 0, 12000, 0, 8, "auto", false),
                        OUTPUT());
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    EXPECT_EQ(ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(AclnnMoeEpCombineTest, invalid_cclBufferSize)
{
    auto context = TensorDesc({2052}, ACL_INT32, ACL_FORMAT_ND);
    auto x = TensorDesc({8, 7168}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto topkIdx = TensorDesc({8, 8}, ACL_INT32, ACL_FORMAT_ND);
    auto recvSrcMetadata = TensorDesc({896}, ACL_INT32, ACL_FORMAT_ND);
    auto numRecvTokensPerExpert = TensorDesc({4}, ACL_INT64, ACL_FORMAT_ND);
    auto topkWeights = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnMoeEpCombine,
                        INPUT(context, x, topkIdx, recvSrcMetadata, numRecvTokensPerExpert, topkWeights, nullptr, 8, 0,
                              32, 8, 0, 0, 8, "auto", false),
                        OUTPUT());
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    EXPECT_EQ(ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(AclnnMoeEpCombineTest, invalid_topoType)
{
    auto context = TensorDesc({2052}, ACL_INT32, ACL_FORMAT_ND);
    auto x = TensorDesc({8, 7168}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto topkIdx = TensorDesc({8, 8}, ACL_INT32, ACL_FORMAT_ND);
    auto recvSrcMetadata = TensorDesc({896}, ACL_INT32, ACL_FORMAT_ND);
    auto numRecvTokensPerExpert = TensorDesc({4}, ACL_INT64, ACL_FORMAT_ND);
    auto topkWeights = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnMoeEpCombine,
                        INPUT(context, x, topkIdx, recvSrcMetadata, numRecvTokensPerExpert, topkWeights, nullptr, 8, 0,
                              32, 8, 12000, 2, 8, "auto", false),
                        OUTPUT());
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    EXPECT_EQ(ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(AclnnMoeEpCombineTest, invalid_rankNumPerServer)
{
    auto context = TensorDesc({2052}, ACL_INT32, ACL_FORMAT_ND);
    auto x = TensorDesc({8, 7168}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto topkIdx = TensorDesc({8, 8}, ACL_INT32, ACL_FORMAT_ND);
    auto recvSrcMetadata = TensorDesc({896}, ACL_INT32, ACL_FORMAT_ND);
    auto numRecvTokensPerExpert = TensorDesc({4}, ACL_INT64, ACL_FORMAT_ND);
    auto topkWeights = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnMoeEpCombine,
                        INPUT(context, x, topkIdx, recvSrcMetadata, numRecvTokensPerExpert, topkWeights, nullptr, 8, 0,
                              32, 8, 12000, 0, 0, "auto", false),
                        OUTPUT());
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    EXPECT_EQ(ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(AclnnMoeEpCombineTest, invalid_epWorldSizeNotDivisibleByRankNumPerServer)
{
    auto context = TensorDesc({2052}, ACL_INT32, ACL_FORMAT_ND);
    auto x = TensorDesc({8, 7168}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto topkIdx = TensorDesc({8, 8}, ACL_INT32, ACL_FORMAT_ND);
    auto recvSrcMetadata = TensorDesc({896}, ACL_INT32, ACL_FORMAT_ND);
    auto numRecvTokensPerExpert = TensorDesc({4}, ACL_INT64, ACL_FORMAT_ND);
    auto topkWeights = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnMoeEpCombine,
                        INPUT(context, x, topkIdx, recvSrcMetadata, numRecvTokensPerExpert, topkWeights, nullptr, 8, 0,
                              32, 8, 12000, 0, 3, "auto", false),
                        OUTPUT());
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    EXPECT_EQ(ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(AclnnMoeEpCombineTest, invalid_commAlg)
{
    auto context = TensorDesc({2052}, ACL_INT32, ACL_FORMAT_ND);
    auto x = TensorDesc({8, 7168}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto topkIdx = TensorDesc({8, 8}, ACL_INT32, ACL_FORMAT_ND);
    auto recvSrcMetadata = TensorDesc({896}, ACL_INT32, ACL_FORMAT_ND);
    auto numRecvTokensPerExpert = TensorDesc({4}, ACL_INT64, ACL_FORMAT_ND);
    auto topkWeights = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnMoeEpCombine,
                        INPUT(context, x, topkIdx, recvSrcMetadata, numRecvTokensPerExpert, topkWeights, nullptr, 8, 0,
                              32, 8, 12000, 0, 8, "bad_alg", false),
                        OUTPUT());
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    EXPECT_EQ(ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(AclnnMoeEpCombineTest, clos_only_hybrid_rejected)
{
    auto context = TensorDesc({2052}, ACL_INT32, ACL_FORMAT_ND);
    auto x = TensorDesc({8, 7168}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto topkIdx = TensorDesc({8, 8}, ACL_INT32, ACL_FORMAT_ND);
    auto recvSrcMetadata = TensorDesc({896}, ACL_INT32, ACL_FORMAT_ND);
    auto numRecvTokensPerExpert = TensorDesc({4}, ACL_INT64, ACL_FORMAT_ND);
    auto topkWeights = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
    // topoType=1 (HYBRID) + clos_only → 拒绝
    auto ut = OP_API_UT(aclnnMoeEpCombine,
                        INPUT(context, x, topkIdx, recvSrcMetadata, numRecvTokensPerExpert, topkWeights, nullptr, 8, 0,
                              32, 8, 12000, 1, 8, "clos_only", false),
                        OUTPUT());
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    EXPECT_EQ(ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(AclnnMoeEpCombineTest, success_auto_reaches_inner)
{
    auto context = TensorDesc({2052}, ACL_INT32, ACL_FORMAT_ND);
    auto x = TensorDesc({8, 7168}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto topkIdx = TensorDesc({8, 8}, ACL_INT32, ACL_FORMAT_ND);
    auto recvSrcMetadata = TensorDesc({896}, ACL_INT32, ACL_FORMAT_ND);
    auto numRecvTokensPerExpert = TensorDesc({4}, ACL_INT64, ACL_FORMAT_ND);
    auto topkWeights = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnMoeEpCombine,
                        INPUT(context, x, topkIdx, recvSrcMetadata, numRecvTokensPerExpert, topkWeights, nullptr, 8, 0,
                              32, 8, 16 * 1024 * 1024, 0, 8, "auto", false),
                        OUTPUT());
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, nullptr);
    EXPECT_NE(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(AclnnMoeEpCombineTest, local_reduce_auto_with_rank_counts)
{
    auto context = TensorDesc({2052}, ACL_INT32, ACL_FORMAT_ND);
    auto x = TensorDesc({8, 7168}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto topkIdx = TensorDesc({8, 8}, ACL_INT32, ACL_FORMAT_ND);
    auto recvSrcMetadata = TensorDesc({896}, ACL_INT32, ACL_FORMAT_ND);
    auto numRecvTokensPerExpert = TensorDesc({4}, ACL_INT64, ACL_FORMAT_ND);
    auto topkWeights = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto numRecvTokensPerRank = TensorDesc({8}, ACL_INT32, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnMoeEpCombine,
                        INPUT(context, x, topkIdx, recvSrcMetadata, numRecvTokensPerExpert, topkWeights,
                              numRecvTokensPerRank, 8, 0, 32, 8, 16 * 1024 * 1024, 0, 8, "auto", true),
                        OUTPUT());
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, nullptr);
    EXPECT_NE(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(AclnnMoeEpCombineTest, local_reduce_requires_expert_counts)
{
    auto context = TensorDesc({2052}, ACL_INT32, ACL_FORMAT_ND);
    auto x = TensorDesc({8, 7168}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto topkIdx = TensorDesc({8, 8}, ACL_INT32, ACL_FORMAT_ND);
    auto recvSrcMetadata = TensorDesc({896}, ACL_INT32, ACL_FORMAT_ND);
    auto numRecvTokensPerRank = TensorDesc({8}, ACL_INT32, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnMoeEpCombine,
                        INPUT(context, x, topkIdx, recvSrcMetadata, nullptr, nullptr, numRecvTokensPerRank, 8, 0, 32, 8,
                              16 * 1024 * 1024, 0, 8, "auto", true),
                        OUTPUT());
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, nullptr), ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(AclnnMoeEpCombineTest, clos_only_ok)
{
    constexpr int64_t contextElements = sizeof(Mc2Kernel::MoeSharedJettyContext) / sizeof(int32_t);
    auto context = TensorDesc({contextElements}, ACL_INT32, ACL_FORMAT_ND);
    auto x = TensorDesc({8, 7168}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto topkIdx = TensorDesc({8, 8}, ACL_INT32, ACL_FORMAT_ND);
    auto recvSrcMetadata = TensorDesc({896}, ACL_INT32, ACL_FORMAT_ND);
    auto numRecvTokensPerExpert = TensorDesc({4}, ACL_INT64, ACL_FORMAT_ND);
    auto topkWeights = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnMoeEpCombine,
                        INPUT(context, x, topkIdx, recvSrcMetadata, numRecvTokensPerExpert, topkWeights, nullptr, 8, 0,
                              32, 8, 16 * 1024 * 1024, 0, 8, "clos_only", false),
                        OUTPUT());
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, nullptr);
    EXPECT_NE(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(AclnnMoeEpCombineTest, execute_entry)
{
    EXPECT_EQ(aclnnMoeEpCombine(nullptr, 0, nullptr, nullptr), ACLNN_SUCCESS);
}
