/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <memory>

#include "acl/acl.h"
#include "gtest/gtest.h"
#include "../../../op_host/op_api/aclnn_generic_block_sparse_attention_metadata.h"
#include "op_api_ut_common/tensor_desc.h"

namespace {
constexpr int64_t kNumQHeads = 64;
constexpr int64_t kNumKvHeads = 2;
constexpr int64_t kHeadDim = 128;
constexpr int64_t kLayoutSparsePatternKvnTotalQbKb = 4;
constexpr int64_t kMaskType = 1;
constexpr int64_t kSoftmaxPrecisionMixed = 1;

using BlockShapePtr = std::unique_ptr<aclIntArray, decltype(&aclDestroyIntArray)>;

aclnnStatus CallGetWorkspaceSize(const aclTensor* sparseBlockIdx, const aclTensor* sparseBlockCount,
                                 const aclTensor* metadata, const aclIntArray* blockShape, uint64_t* workspaceSize,
                                 aclOpExecutor** executor)
{
    return aclnnGenericBlockSparseAttentionMetadataGetWorkspaceSize(
        sparseBlockIdx, sparseBlockCount, nullptr, nullptr, nullptr, nullptr, -1, -1, kNumQHeads, kNumKvHeads, kHeadDim,
        blockShape, "TND", "PA_BBND", kLayoutSparsePatternKvnTotalQbKb, kMaskType, 0, kSoftmaxPrecisionMixed, -1, -1, 0,
        true, metadata, workspaceSize, executor);
}
} // namespace

class aclnnGenericBlockSparseAttentionMetadata_test : public testing::Test {};

// 公共API边界出参为空是用户参数契约错误：返回 ACLNN_ERR_PARAM_NULLPTR 并经 errno 映射上报正式参数码 EZ1001。
TEST_F(aclnnGenericBlockSparseAttentionMetadata_test, null_workspace_size)
{
    aclOpExecutor* executor = nullptr;
    EXPECT_EQ(CallGetWorkspaceSize(nullptr, nullptr, nullptr, nullptr, nullptr, &executor), ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(aclnnGenericBlockSparseAttentionMetadata_test, null_executor)
{
    uint64_t workspaceSize = 0;
    EXPECT_EQ(CallGetWorkspaceSize(nullptr, nullptr, nullptr, nullptr, &workspaceSize, nullptr),
              ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(aclnnGenericBlockSparseAttentionMetadata_test, invalid_block_shape)
{
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    EXPECT_EQ(CallGetWorkspaceSize(nullptr, nullptr, nullptr, nullptr, &workspaceSize, &executor),
              ACLNN_ERR_PARAM_INVALID);
    const int64_t oneElem[] = {1};
    BlockShapePtr badShape(aclCreateIntArray(oneElem, 1), aclDestroyIntArray);
    ASSERT_NE(badShape.get(), nullptr);
    EXPECT_EQ(CallGetWorkspaceSize(nullptr, nullptr, nullptr, badShape.get(), &workspaceSize, &executor),
              ACLNN_ERR_PARAM_INVALID);
}
