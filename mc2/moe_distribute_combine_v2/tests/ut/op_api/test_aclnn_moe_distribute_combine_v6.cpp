/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "gtest/gtest.h"

#include "../../../op_api/moe_distribute_combine_v2_base.h"
#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/op_api_ut.h"
#include "opdev/platform.h"
#include "aclnn/aclnn_base.h"

using namespace op;
using namespace std;

// v6 header may not be published separately; declare the C API used by this thin wrapper.
extern "C" {
aclnnStatus aclnnMoeDistributeCombineV6GetWorkspaceSize(
    const aclTensor* expandX, const aclTensor* expertIds, const aclTensor* assistInfoForCombine,
    const aclTensor* epSendCounts, const aclTensor* expertScales, const aclTensor* tpSendCountsOptional,
    const aclTensor* xActiveMaskOptional, const aclTensor* activationScaleOptional,
    const aclTensor* weightScaleOptional, const aclTensor* groupListOptional, const aclTensor* expandScalesOptional,
    const aclTensor* sharedExpertXOptional, const aclTensor* elasticInfoOptional, const aclTensor* oriXOptional,
    const aclTensor* constExpertAlpha1Optional, const aclTensor* constExpertAlpha2Optional,
    const aclTensor* constExpertVOptional, const aclTensor* performanceInfoOptional, const char* groupEp,
    int64_t epWorldSize, int64_t epRankId, int64_t moeExpertNum, const char* groupTp, int64_t tpWorldSize,
    int64_t tpRankId, int64_t expertShardType, int64_t sharedExpertNum, int64_t sharedExpertRankNum, int64_t globalBs,
    int64_t outDtype, int64_t commQuantMode, int64_t groupListType, const char* commAlg, int64_t zeroExpertNum,
    int64_t copyExpertNum, int64_t constExpertNum, bool enablePreReduce, aclTensor* xOut, uint64_t* workspaceSize,
    aclOpExecutor** executor);
aclnnStatus aclnnMoeDistributeCombineV6(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                        aclrtStream stream);
}

namespace MoeDistributeCombineV6 {
namespace {
constexpr int64_t EP_WORLD_SIZE = 288;
constexpr int64_t TP_WORLD_SIZE = 1;
constexpr int64_t EP_RANK_ID = 0;
constexpr int64_t TP_RANK_ID = 0;
constexpr int64_t EXPERT_SHARD_TYPE = 0;
constexpr int64_t SHARED_EXPERT_NUM = 1;
constexpr int64_t SHARED_EXPERT_RANK_NUM = 32;
constexpr int64_t MOE_EXPERT_NUM = 256;
constexpr int64_t GLOBAL_BS = 0;
constexpr int64_t OUT_DTYPE = 0;
constexpr int64_t COMM_QUANT_MODE = 0;
constexpr int64_t GROUP_LIST_TYPE = 0;

struct WorkspaceCallResult {
    aclnnStatus status;
    uint64_t workspaceSize;
};

WorkspaceCallResult CallGetWorkspaceSize(bool useV6, bool enablePreReduce)
{
    TensorDesc expandXDesc = TensorDesc({32, 7168}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc expertIdsDesc = TensorDesc({32, 8}, ACL_INT32, ACL_FORMAT_ND);
    TensorDesc assistInfoDesc = TensorDesc({32 * 8}, ACL_INT32, ACL_FORMAT_ND);
    TensorDesc epSendCountsDesc = TensorDesc({288}, ACL_INT32, ACL_FORMAT_ND);
    TensorDesc expertScalesDesc = TensorDesc({32, 8}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc performanceInfoDesc = TensorDesc({8}, ACL_INT64, ACL_FORMAT_ND);
    TensorDesc xOutDesc = TensorDesc({32, 7168}, ACL_FLOAT16, ACL_FORMAT_ND);

    auto expandX = expandXDesc.ToAclType();
    auto expertIds = expertIdsDesc.ToAclType();
    auto assistInfo = assistInfoDesc.ToAclType();
    auto epSendCounts = epSendCountsDesc.ToAclType();
    auto expertScales = expertScalesDesc.ToAclType();
    auto performanceInfo = performanceInfoDesc.ToAclType();
    auto xOut = xOutDesc.ToAclType();

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    const char* groupEp = "test_moe_distribute_combine_ep";
    const char* groupTp = "test_moe_distribute_combine_tp";
    const char* commAlg = "test";
    aclnnStatus status = ACLNN_ERR_INNER;
    if (useV6) {
        status = aclnnMoeDistributeCombineV6GetWorkspaceSize(
            expandX.get(), expertIds.get(), assistInfo.get(), epSendCounts.get(), expertScales.get(), nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            performanceInfo.get(), groupEp, EP_WORLD_SIZE, EP_RANK_ID, MOE_EXPERT_NUM, groupTp, TP_WORLD_SIZE,
            TP_RANK_ID, EXPERT_SHARD_TYPE, SHARED_EXPERT_NUM, SHARED_EXPERT_RANK_NUM, GLOBAL_BS, OUT_DTYPE,
            COMM_QUANT_MODE, GROUP_LIST_TYPE, commAlg, 0, 0, 0, enablePreReduce, xOut.get(), &workspaceSize, &executor);
    } else {
        status = aclnnMoeDistributeCombineBaseGetWorkspaceSize(
            expandX.get(), expertIds.get(), assistInfo.get(), epSendCounts.get(), expertScales.get(), nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            performanceInfo.get(), groupEp, EP_WORLD_SIZE, EP_RANK_ID, MOE_EXPERT_NUM, groupTp, TP_WORLD_SIZE,
            TP_RANK_ID, EXPERT_SHARD_TYPE, SHARED_EXPERT_NUM, SHARED_EXPERT_RANK_NUM, GLOBAL_BS, OUT_DTYPE,
            COMM_QUANT_MODE, GROUP_LIST_TYPE, commAlg, 0, 0, 0, enablePreReduce, xOut.get(), &workspaceSize, &executor);
    }
    return {status, workspaceSize};
}
} // namespace

class L2MoeDistributeCombineV6Test : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        savedSocVersion_ = op::GetCurrentPlatformInfo().GetSocVersion();
        op::SetPlatformSocVersion(op::SocVersion::ASCEND910B);
        cout << "L2MoeDistributeCombineV6Test SetUp" << endl;
    }

    static void TearDownTestCase()
    {
        op::SetPlatformSocVersion(savedSocVersion_);
        cout << "L2MoeDistributeCombineV6Test TearDown" << endl;
    }

    static op::SocVersion savedSocVersion_;
};

op::SocVersion L2MoeDistributeCombineV6Test::savedSocVersion_ = op::SocVersion::ASCEND910B;

TEST_F(L2MoeDistributeCombineV6Test, ForwardsEnablePreReduceAndReturnCode)
{
    const auto v6False = CallGetWorkspaceSize(true, false);
    const auto baseFalse = CallGetWorkspaceSize(false, false);
    EXPECT_EQ(v6False.status, baseFalse.status);
    EXPECT_EQ(v6False.workspaceSize, baseFalse.workspaceSize);
    // 910B 上 enablePreReduce=false 会被 Base 以 A5 hierarchy 约束拒绝。
    EXPECT_EQ(v6False.status, ACLNN_ERR_PARAM_INVALID);

    const auto v6True = CallGetWorkspaceSize(true, true);
    const auto baseTrue = CallGetWorkspaceSize(false, true);
    EXPECT_EQ(v6True.status, baseTrue.status);
    EXPECT_EQ(v6True.workspaceSize, baseTrue.workspaceSize);
}

TEST_F(L2MoeDistributeCombineV6Test, TestMoeDistributeCombineV6ExecuteEntry)
{
    aclnnStatus v6Ret = aclnnMoeDistributeCombineV6(nullptr, 0, nullptr, nullptr);
    aclnnStatus baseRet = aclnnMoeDistributeCombineBase(nullptr, 0, nullptr, nullptr);
    EXPECT_EQ(v6Ret, baseRet);
}
} // namespace MoeDistributeCombineV6
