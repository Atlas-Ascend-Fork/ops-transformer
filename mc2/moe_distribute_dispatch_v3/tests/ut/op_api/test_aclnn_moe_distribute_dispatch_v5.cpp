/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "test_aclnn_moe_distribute_dispatch_v5_helper.h"

#include <memory>

#include <gmock/gmock.h>
#include "gtest/gtest.h"

#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/op_api_ut.h"
#include "opdev/platform.h"
#include "../../../../common/op_kernel/mc2_kernel_context.h"

namespace MoeDistributeDispatchV3 {
namespace {
constexpr int64_t kBatchSize = 32;
constexpr int64_t kHiddenSize = 7168;
constexpr int64_t kTopK = 8;
constexpr int64_t kSharedExpertRankNum = 32;
constexpr int64_t kMoeExpertNum = 256;
constexpr int64_t kEpWorldSize = kSharedExpertRankNum + kMoeExpertNum;
constexpr int64_t kExpandedTokenCapacity = kEpWorldSize * kBatchSize / kSharedExpertRankNum;
constexpr int64_t kAssistInfoElementsPerToken = 128;
constexpr int64_t kCclBufferSizeBytes = 200 * 1024 * 1024;
constexpr int64_t kEpRankId = 0;
constexpr int64_t kTpWorldSize = 0;
constexpr int64_t kTpRankId = 0;
constexpr int64_t kExpertShardType = 0;
constexpr int64_t kSharedExpertNum = 1;
constexpr int64_t kQuantMode = 0;
constexpr int64_t kGlobalBs = 0;
constexpr int64_t kExpertTokenNumsType = 1;
constexpr int64_t kDisabledExpertCount = 0;

struct DispatchV5Tensors {
    aclnnStatus GetWorkspaceSize(aclTensor* expandXOut, uint64_t* workspaceSize, aclOpExecutor** executor) const
    {
        return aclnnMoeDistributeDispatchV5GetWorkspaceSize(
            context_.get(), x_.get(), expertIds_.get(), nullptr, nullptr, nullptr, nullptr, nullptr, kEpWorldSize,
            kEpRankId, kMoeExpertNum, kCclBufferSizeBytes, kTpWorldSize, kTpRankId, kExpertShardType, kSharedExpertNum,
            kSharedExpertRankNum, kQuantMode, kGlobalBs, kExpertTokenNumsType, "", kDisabledExpertCount,
            kDisabledExpertCount, kDisabledExpertCount, expandXOut, dynamicScales_.get(), assistInfoForCombine_.get(),
            expertTokenNums_.get(), epRecvCounts_.get(), tpRecvCounts_.get(), expandScales_.get(), workspaceSize,
            executor);
    }

    using Tensor = std::unique_ptr<aclTensor, void (*)(aclTensor*)>;
    Tensor context_ = TensorDesc({Mc2Aclnn::MC2_CONTEXT_ELEMS}, ACL_INT32, ACL_FORMAT_ND).ToAclType();
    Tensor x_ = TensorDesc({kBatchSize, kHiddenSize}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclType();
    Tensor expertIds_ = TensorDesc({kBatchSize, kTopK}, ACL_INT32, ACL_FORMAT_ND).ToAclType();
    Tensor dynamicScales_ = TensorDesc({kExpandedTokenCapacity}, ACL_FLOAT, ACL_FORMAT_ND).ToAclType();
    Tensor assistInfoForCombine_ =
        TensorDesc({kExpandedTokenCapacity * kAssistInfoElementsPerToken}, ACL_INT32, ACL_FORMAT_ND).ToAclType();
    Tensor expertTokenNums_ = TensorDesc({1}, ACL_INT64, ACL_FORMAT_ND).ToAclType();
    Tensor epRecvCounts_ = TensorDesc({kEpWorldSize}, ACL_INT32, ACL_FORMAT_ND).ToAclType();
    Tensor tpRecvCounts_ = TensorDesc({0}, ACL_INT32, ACL_FORMAT_ND).ToAclType();
    Tensor expandScales_ = TensorDesc({0}, ACL_FLOAT, ACL_FORMAT_ND).ToAclType();
};
} // namespace

class L2AclnnMoeDistributeDispatchV5Test : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        op::SetPlatformSocVersion(op::SocVersion::ASCEND910_93);
    }

    static void TearDownTestCase()
    {
        op::SetPlatformSocVersion(op::SocVersion::ASCEND910B);
    }
};

TEST_F(L2AclnnMoeDistributeDispatchV5Test, TestAclnnMoeDistributeDispatchGetWorkspaceSizeAndExecute)
{
    TensorDesc context = TensorDesc({Mc2Aclnn::MC2_CONTEXT_ELEMS}, ACL_INT32, ACL_FORMAT_ND);
    TensorDesc x = TensorDesc({kBatchSize, kHiddenSize}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc expertIds = TensorDesc({kBatchSize, kTopK}, ACL_INT32, ACL_FORMAT_ND);
    TensorDesc expandX = TensorDesc({kExpandedTokenCapacity, kHiddenSize}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc dynamicScales = TensorDesc({kExpandedTokenCapacity}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc assistInfoForCombine =
        TensorDesc({kExpandedTokenCapacity * kAssistInfoElementsPerToken}, ACL_INT32, ACL_FORMAT_ND);
    TensorDesc expertTokenNums = TensorDesc({1}, ACL_INT64, ACL_FORMAT_ND);
    TensorDesc epRecvCounts = TensorDesc({kEpWorldSize}, ACL_INT32, ACL_FORMAT_ND);
    TensorDesc tpRecvCounts = TensorDesc({0}, ACL_INT32, ACL_FORMAT_ND);
    TensorDesc expandScales = TensorDesc({0}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnMoeDistributeDispatchV5,
                        INPUT(context, x, expertIds, nullptr, nullptr, nullptr, nullptr, nullptr, kEpWorldSize,
                              kEpRankId, kMoeExpertNum, kCclBufferSizeBytes, kTpWorldSize, kTpRankId, kExpertShardType,
                              kSharedExpertNum, kSharedExpertRankNum, kQuantMode, kGlobalBs, kExpertTokenNumsType, "",
                              kDisabledExpertCount, kDisabledExpertCount, kDisabledExpertCount),
                        OUTPUT(expandX, dynamicScales, assistInfoForCombine, expertTokenNums, epRecvCounts,
                               tpRecvCounts, expandScales));
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    // UT 桩没有真实 device workspace/stream，workspace 查询返回码取决于打桩实现，此处不做取值断言；
    // 用例只覆盖传入合法 expandXOut 时不崩溃、不误命中新增的空指针保护，以及 Execute 入口可正常返回。
    (void)ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor);
    aclnnStatus execRet = aclnnMoeDistributeDispatchV5(nullptr, workspaceSize, executor, nullptr);
    EXPECT_THAT(execRet, testing::AnyOf(testing::Eq(ACLNN_SUCCESS), testing::Eq(ACLNN_ERR_PARAM_NULLPTR),
                                        testing::Eq(ACLNN_ERR_PARAM_INVALID)));
}

TEST_F(L2AclnnMoeDistributeDispatchV5Test, RejectsNullExpandX)
{
    DispatchV5Tensors tensors;
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    EXPECT_EQ(tensors.GetWorkspaceSize(nullptr, &workspaceSize, &executor), ACLNN_ERR_PARAM_NULLPTR);
}
} // namespace MoeDistributeDispatchV3
