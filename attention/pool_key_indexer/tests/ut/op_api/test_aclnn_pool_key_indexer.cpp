/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <memory>
#include <vector>
#include <cstdint>
#include "gtest/gtest.h"
#include "../../../op_host/op_api/aclnn_pool_key_indexer.h"
#include "../../../op_host/op_api/aclnn_pool_key_indexer_v2.h"
#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/array_desc.h"
#include "opdev/platform.h"
using namespace std;
using namespace op;

namespace {
void DestroyAclTensor(aclTensor* tensor)
{
    Release(tensor);
}

void DestroyAclIntArray(aclIntArray* arr)
{
    if (arr != nullptr) {
        aclDestroyIntArray(arr);
    }
}

struct PkiNullFlags {
    bool query = false;
    bool poolKey = false;
    bool weights = false;
    bool poolTailK = false;
    bool sparseIndicesOut = false;
    bool sparseValuesOut = false;
    bool workspaceSize = false;
    bool executor = false;
};

// 构造一组合法的必选入参（形状参照资料示例），供逐参置空用例复用
struct PkiCaseEnv {
    unique_ptr<aclTensor, decltype(&DestroyAclTensor)> query;
    unique_ptr<aclTensor, decltype(&DestroyAclTensor)> poolKey;
    unique_ptr<aclTensor, decltype(&DestroyAclTensor)> weights;
    unique_ptr<aclIntArray, decltype(&DestroyAclIntArray)> poolTailK;
    unique_ptr<aclTensor, decltype(&DestroyAclTensor)> sparseIndicesOut;
    unique_ptr<aclTensor, decltype(&DestroyAclTensor)> sparseValuesOut;

    PkiCaseEnv()
        : query(TensorDesc({1, 2, 1, 128}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclTypeRawPtr(), DestroyAclTensor),
          poolKey(TensorDesc({1, 2, 1, 128}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclTypeRawPtr(), DestroyAclTensor),
          weights(TensorDesc({1, 2, 1}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclTypeRawPtr(), DestroyAclTensor),
          poolTailK(IntArrayDesc({0}).ToAclTypeRawPtr(), DestroyAclIntArray),
          sparseIndicesOut(TensorDesc({1, 2, 2063}, ACL_INT32, ACL_FORMAT_ND).ToAclTypeRawPtr(), DestroyAclTensor),
          sparseValuesOut(TensorDesc({1, 2, 128}, ACL_FLOAT, ACL_FORMAT_ND).ToAclTypeRawPtr(), DestroyAclTensor)
    {}
};

// V1 第一段；flags 置 true 的参数以 nullptr 传入
aclnnStatus CallV1WorkspaceSize(const PkiNullFlags& flags)
{
    PkiCaseEnv env;
    char layoutQ[] = "BSND";
    char layoutK[] = "BSND";
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    return aclnnPoolKeyIndexerGetWorkspaceSize(
        flags.query ? nullptr : env.query.get(), flags.poolKey ? nullptr : env.poolKey.get(),
        flags.weights ? nullptr : env.weights.get(), flags.poolTailK ? nullptr : env.poolTailK.get(), nullptr, nullptr,
        nullptr, nullptr, nullptr, 2048, 16, layoutQ, layoutK, 3, -1, true, -1, -1,
        flags.sparseIndicesOut ? nullptr : env.sparseIndicesOut.get(),
        flags.sparseValuesOut ? nullptr : env.sparseValuesOut.get(), flags.workspaceSize ? nullptr : &workspaceSize,
        flags.executor ? nullptr : &executor);
}

// V2 第一段（多 sparse_indices_mode 属性）；flags 置 true 的参数以 nullptr 传入
aclnnStatus CallV2WorkspaceSize(const PkiNullFlags& flags)
{
    PkiCaseEnv env;
    char layoutQ[] = "BSND";
    char layoutK[] = "BSND";
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    return aclnnPoolKeyIndexerV2GetWorkspaceSize(
        flags.query ? nullptr : env.query.get(), flags.poolKey ? nullptr : env.poolKey.get(),
        flags.weights ? nullptr : env.weights.get(), flags.poolTailK ? nullptr : env.poolTailK.get(), nullptr, nullptr,
        nullptr, nullptr, nullptr, 2048, 16, layoutQ, layoutK, 3, -1, true, -1, -1, 0,
        flags.sparseIndicesOut ? nullptr : env.sparseIndicesOut.get(),
        flags.sparseValuesOut ? nullptr : env.sparseValuesOut.get(), flags.workspaceSize ? nullptr : &workspaceSize,
        flags.executor ? nullptr : &executor);
}
} // namespace

class pool_key_indexer_opapi_ut : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        op::SetPlatformSocVersion(op::SocVersion::ASCEND910B);
        cout << "pool_key_indexer_opapi_ut SetUp" << endl;
    }

    static void TearDownTestCase()
    {
        cout << "pool_key_indexer_opapi_ut TearDown" << endl;
    }
};

// 手写 aclnn 接口注册冒烟：libopapi_transformer_ut.so 加载即完成 OpDef 注册与符号解析。
// 注：须用 TEST_F 与同 suite 其余用例统一 fixture（gtest 禁止同 suite 混用 TEST/TEST_F）。
TEST_F(pool_key_indexer_opapi_ut, op_def_registration_smoke)
{
    SUCCEED();
}

// V1/V2 第一段：六个必选入参逐参置空必须返回 ACLNN_ERR_PARAM_NULLPTR(161001)，不得越出枚举域返回 -1（issue #9336）
TEST_F(pool_key_indexer_opapi_ut, pool_key_indexer_v1_null_query)
{
    PkiNullFlags flags;
    flags.query = true;
    EXPECT_EQ(CallV1WorkspaceSize(flags), ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(pool_key_indexer_opapi_ut, pool_key_indexer_v1_null_pool_key)
{
    PkiNullFlags flags;
    flags.poolKey = true;
    EXPECT_EQ(CallV1WorkspaceSize(flags), ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(pool_key_indexer_opapi_ut, pool_key_indexer_v1_null_weights)
{
    PkiNullFlags flags;
    flags.weights = true;
    EXPECT_EQ(CallV1WorkspaceSize(flags), ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(pool_key_indexer_opapi_ut, pool_key_indexer_v1_null_pool_tail_k)
{
    PkiNullFlags flags;
    flags.poolTailK = true;
    EXPECT_EQ(CallV1WorkspaceSize(flags), ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(pool_key_indexer_opapi_ut, pool_key_indexer_v1_null_sparse_indices_out)
{
    PkiNullFlags flags;
    flags.sparseIndicesOut = true;
    EXPECT_EQ(CallV1WorkspaceSize(flags), ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(pool_key_indexer_opapi_ut, pool_key_indexer_v1_null_sparse_values_out)
{
    PkiNullFlags flags;
    flags.sparseValuesOut = true;
    EXPECT_EQ(CallV1WorkspaceSize(flags), ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(pool_key_indexer_opapi_ut, pool_key_indexer_v2_null_query)
{
    PkiNullFlags flags;
    flags.query = true;
    EXPECT_EQ(CallV2WorkspaceSize(flags), ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(pool_key_indexer_opapi_ut, pool_key_indexer_v2_null_pool_key)
{
    PkiNullFlags flags;
    flags.poolKey = true;
    EXPECT_EQ(CallV2WorkspaceSize(flags), ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(pool_key_indexer_opapi_ut, pool_key_indexer_v2_null_weights)
{
    PkiNullFlags flags;
    flags.weights = true;
    EXPECT_EQ(CallV2WorkspaceSize(flags), ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(pool_key_indexer_opapi_ut, pool_key_indexer_v2_null_pool_tail_k)
{
    PkiNullFlags flags;
    flags.poolTailK = true;
    EXPECT_EQ(CallV2WorkspaceSize(flags), ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(pool_key_indexer_opapi_ut, pool_key_indexer_v2_null_sparse_indices_out)
{
    PkiNullFlags flags;
    flags.sparseIndicesOut = true;
    EXPECT_EQ(CallV2WorkspaceSize(flags), ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(pool_key_indexer_opapi_ut, pool_key_indexer_v2_null_sparse_values_out)
{
    PkiNullFlags flags;
    flags.sparseValuesOut = true;
    EXPECT_EQ(CallV2WorkspaceSize(flags), ACLNN_ERR_PARAM_NULLPTR);
}

// workspaceSize / executor 输出指针置空
TEST_F(pool_key_indexer_opapi_ut, pool_key_indexer_v1_null_workspace_size)
{
    PkiNullFlags flags;
    flags.workspaceSize = true;
    EXPECT_EQ(CallV1WorkspaceSize(flags), ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(pool_key_indexer_opapi_ut, pool_key_indexer_v1_null_executor)
{
    PkiNullFlags flags;
    flags.executor = true;
    EXPECT_EQ(CallV1WorkspaceSize(flags), ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(pool_key_indexer_opapi_ut, pool_key_indexer_v2_null_workspace_size)
{
    PkiNullFlags flags;
    flags.workspaceSize = true;
    EXPECT_EQ(CallV2WorkspaceSize(flags), ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(pool_key_indexer_opapi_ut, pool_key_indexer_v2_null_executor)
{
    PkiNullFlags flags;
    flags.executor = true;
    EXPECT_EQ(CallV2WorkspaceSize(flags), ACLNN_ERR_PARAM_NULLPTR);
}
