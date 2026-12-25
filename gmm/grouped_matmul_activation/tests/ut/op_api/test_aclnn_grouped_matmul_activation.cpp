/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <limits>
#include <memory>
#include <vector>
#include "gtest/gtest.h"
#include "../../../op_api/aclnn_grouped_matmul_activation.h"
#include "op_api_ut_common/array_desc.h"
#include "op_api_ut_common/tensor_desc.h"
#include "gmm_csv_acl_parse_utils.h"
#include "opdev/platform.h"

namespace {
using ops::ut::BuildAclTensorDescFromSpec;

TEST(GroupedMatmulActivationNdApi, RunsBothPhasesForNdWeightLayouts)
{
    op::ScopedPlatformNpuArch platform(NpuArch::DAV_3510);
    constexpr int64_t k = 128;
    constexpr int64_t n = 384;
    auto groups = TensorDesc({3}, ACL_INT64, ACL_FORMAT_ND).ToAclType();
    for (const auto dtype : {ACL_FLOAT16, ACL_BF16}) {
        auto x = TensorDesc({4, k}, dtype, ACL_FORMAT_ND).ToAclType();
        auto y = TensorDesc({4, n / 2}, dtype, ACL_FORMAT_ND).ToAclType();
        for (const bool transposed : {false, true}) {
            // Both weights expose [E,K,N]. The transposed view is backed by [E,N,K] storage.
            const auto desc = transposed ? TensorDesc({3, k, n}, dtype, ACL_FORMAT_ND, {k * n, 1, k}, 0, {3, n, k}) :
                                           TensorDesc({3, k, n}, dtype, ACL_FORMAT_ND);
            auto weight = TensorListDesc({desc}).ToAclType();
            for (const int64_t type : {0L, 1L}) {
                SCOPED_TRACE(::testing::Message()
                             << "dtype=" << dtype << ", transposed=" << transposed << ", groupListType=" << type);
                uint64_t workspaceSize = 0;
                aclOpExecutor* executor = nullptr;
                ASSERT_EQ(aclnnGroupedMatmulActivationGetWorkspaceSize(
                              x.get(), nullptr, groups.get(), weight.get(), nullptr, nullptr, 2, 0, "swiglu", type,
                              nullptr, 2, 7.0, 1.702, 1.0, y.get(), &workspaceSize, &executor),
                          ACLNN_SUCCESS);
                ASSERT_NE(executor, nullptr);
                std::vector<uint8_t> workspace(workspaceSize);
                EXPECT_EQ(aclnnGroupedMatmulActivation(workspace.data(), workspaceSize, executor, nullptr),
                          ACLNN_SUCCESS);
            }
        }
    }
}

TEST(GroupedMatmulActivationNdApi, RejectsInvalidWeightAndOutputDescriptors)
{
    op::ScopedPlatformNpuArch platform(NpuArch::DAV_3510);
    auto x = TensorDesc({4, 128}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclType();
    auto groups = TensorDesc({3}, ACL_INT64, ACL_FORMAT_ND).ToAclType();
    const TensorDesc weightDesc({3, 128, 384}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto weight = TensorListDesc({weightDesc}).ToAclType();
    auto twoWeights = TensorListDesc(2, weightDesc).ToAclType();
    auto y = TensorDesc({4, 192}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclType();
    auto wrongDtype = TensorDesc({4, 192}, ACL_BF16, ACL_FORMAT_ND).ToAclType();
    auto wrongRank = TensorDesc({4, 1, 192}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclType();
    auto shortStorage = TensorDesc({4, 192}, ACL_FLOAT16, ACL_FORMAT_ND, {192, 1}, 0, {4, 191}).ToAclType();
    auto check = [&](const aclTensorList* weights, aclTensor* output) {
        uint64_t workspaceSize = 0;
        aclOpExecutor* executor = nullptr;
        EXPECT_EQ(aclnnGroupedMatmulActivationGetWorkspaceSize(x.get(), nullptr, groups.get(), weights, nullptr,
                                                               nullptr, 2, 0, "swiglu", 0, nullptr, 2, 7.0, 1.702, 1.0,
                                                               output, &workspaceSize, &executor),
                  ACLNN_ERR_PARAM_INVALID);
        EXPECT_EQ(executor, nullptr);
    };
    check(twoWeights.get(), y.get());
    check(weight.get(), wrongDtype.get());
    check(weight.get(), wrongRank.get());
    check(weight.get(), shortStorage.get());
}

TEST(GroupedMatmulActivationNdApi, RejectsMissingOutputsNonemptyTuningAndUnsupportedArch)
{
    op::ScopedPlatformNpuArch platform(NpuArch::DAV_3510);
    auto x = TensorDesc({4, 128}, ACL_BF16, ACL_FORMAT_ND).ToAclType();
    auto groups = TensorDesc({3}, ACL_INT64, ACL_FORMAT_ND).ToAclType();
    auto weight = TensorListDesc({TensorDesc({3, 128, 384}, ACL_BF16, ACL_FORMAT_ND)}).ToAclType();
    auto y = TensorDesc({4, 192}, ACL_BF16, ACL_FORMAT_ND).ToAclType();
    auto prepare = [&](uint64_t* size, aclOpExecutor** exec, const aclIntArray* tuning) {
        return aclnnGroupedMatmulActivationGetWorkspaceSize(x.get(), nullptr, groups.get(), weight.get(), nullptr,
                                                            nullptr, 2, 0, "swiglu", 0, tuning, 2, 7.0, 1.702, 1.0,
                                                            y.get(), size, exec);
    };
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    EXPECT_EQ(prepare(nullptr, &executor, nullptr), ACLNN_ERR_PARAM_NULLPTR);
    EXPECT_EQ(prepare(&workspaceSize, nullptr, nullptr), ACLNN_ERR_PARAM_NULLPTR);
    auto tuning = IntArrayDesc(std::vector<int64_t>{1}).ToAclType();
    EXPECT_EQ(prepare(&workspaceSize, &executor, tuning.get()), ACLNN_ERR_PARAM_INVALID);
    op::ScopedPlatformNpuArch unsupported(NpuArch::DAV_2201);
    EXPECT_EQ(prepare(&workspaceSize, &executor, nullptr), ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(executor, nullptr);
}

TEST(GroupedMatmulActivationBf16Api, RejectsInvalidArgumentsBeforeDispatch)
{
    op::ScopedPlatformNpuArch platform(NpuArch::DAV_3510);
    auto x = BuildAclTensorDescFromSpec("4:128", "BF16", "ND").ToAclType();
    auto weightTensor = BuildAclTensorDescFromSpec("3:128:384", "BF16", "ND").ToAclType();
    auto groups = BuildAclTensorDescFromSpec("3", "INT64", "ND").ToAclType();
    auto shortGroups = BuildAclTensorDescFromSpec("2", "INT64", "ND").ToAclType();
    auto y = BuildAclTensorDescFromSpec("4:192", "BF16", "ND").ToAclType();
    auto wrongY = BuildAclTensorDescFromSpec("4:384", "BF16", "ND").ToAclType();
    const aclTensor* weights[] = {weightTensor.get()};
    std::unique_ptr<aclTensorList, decltype(&aclDestroyTensorList)> weight(aclCreateTensorList(weights, 1),
                                                                           aclDestroyTensorList);
    ASSERT_NE(weight.get(), nullptr);
    (void)weightTensor.release();
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    auto prepare = [&](const aclTensor* groupList, aclTensor* output, const aclTensor* scale, int64_t type,
                       double clamp) {
        return aclnnGroupedMatmulActivationGetWorkspaceSize(x.get(), scale, groupList, weight.get(), nullptr, nullptr,
                                                            2, 0, "swiglu", type, nullptr, 2, clamp, 1.702, 1.0, output,
                                                            &workspaceSize, &executor);
    };
    EXPECT_EQ(prepare(nullptr, y.get(), nullptr, 0, 7.0), ACLNN_ERR_PARAM_NULLPTR);
    EXPECT_EQ(prepare(shortGroups.get(), y.get(), nullptr, 0, 7.0), ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(prepare(groups.get(), wrongY.get(), nullptr, 0, 7.0), ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(prepare(groups.get(), y.get(), x.get(), 1, 7.0), ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(prepare(groups.get(), y.get(), nullptr, 2, 7.0), ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(prepare(groups.get(), y.get(), nullptr, 1, 1e-50), ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(prepare(groups.get(), y.get(), nullptr, 1, std::numeric_limits<double>::infinity()),
              ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(executor, nullptr);
    EXPECT_EQ(aclnnGroupedMatmulActivation(nullptr, 0, nullptr, nullptr), ACLNN_ERR_PARAM_NULLPTR);
}

TEST(GroupedMatmulActivationNdApi, RejectsEachDimensionAboveInt32BeforeDispatch)
{
    op::ScopedPlatformNpuArch platform(NpuArch::DAV_3510);
    constexpr int64_t tooLarge = static_cast<int64_t>(std::numeric_limits<int32_t>::max()) + 1;
    auto groups = TensorDesc({1}, ACL_INT64, ACL_FORMAT_ND).ToAclType();
    for (const auto dtype : {ACL_FLOAT16, ACL_BF16}) {
        // Use descriptors only. The oversized K and N still meet the 128-element alignment requirement.
        auto check = [&](int64_t m, int64_t n, int64_t k) {
            auto x = TensorDesc({m, k}, dtype, ACL_FORMAT_ND).ToAclType();
            auto weight = TensorListDesc({TensorDesc({1, k, n}, dtype, ACL_FORMAT_ND)}).ToAclType();
            auto y = TensorDesc({m, n / 2}, dtype, ACL_FORMAT_ND).ToAclType();
            uint64_t workspaceSize = 0;
            aclOpExecutor* executor = nullptr;
            EXPECT_EQ(aclnnGroupedMatmulActivationGetWorkspaceSize(x.get(), nullptr, groups.get(), weight.get(),
                                                                   nullptr, nullptr, 2, 0, "swiglu", 0, nullptr, 2, 7.0,
                                                                   1.702, 1.0, y.get(), &workspaceSize, &executor),
                      ACLNN_ERR_PARAM_INVALID);
            EXPECT_EQ(executor, nullptr);
        };
        check(tooLarge, 128, 128);
        check(1, tooLarge, 128);
        check(1, 128, tooLarge);
    }
}
} // namespace
