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
#include <type_traits>
#include <utility>
#include <vector>
#include <array>
#include <cstdint>
#include <dlfcn.h>
#include "acl/acl.h"
#include "gtest/gtest.h"
#include "graph/types.h"
#include "../../../op_host/op_api/aclnn_sparse_flash_attention.h"
#include "../../../op_host/op_api/aclnn_sparse_flash_attention_v2.h"
#include "../../../op_host/op_api/aclnn_sparse_flash_attention_v3.h"
#include "op_api_ut_common/tensor_desc.h"
#include "opdev/op_dfx.h"
#include "opdev/platform.h"
using namespace std;
using namespace op;

namespace {
using SfaV1WorkspaceSignature = aclnnStatus (*)(const aclTensor*, const aclTensor*, const aclTensor*, const aclTensor*,
                                                const aclTensor*, const aclTensor*, const aclTensor*, const aclTensor*,
                                                const aclTensor*, double, int64_t, char*, char*, int64_t, int64_t,
                                                int64_t, int64_t, bool, const aclTensor*, const aclTensor*,
                                                const aclTensor*, uint64_t*, aclOpExecutor**);
using SfaV2WorkspaceSignature = aclnnStatus (*)(const aclTensor*, const aclTensor*, const aclTensor*, const aclTensor*,
                                                const aclTensor*, const aclTensor*, const aclTensor*, const aclTensor*,
                                                const aclTensor*, const aclTensor*, double, int64_t, char*, char*,
                                                int64_t, int64_t, int64_t, int64_t, bool, const aclTensor*,
                                                const aclTensor*, const aclTensor*, uint64_t*, aclOpExecutor**);
static_assert(std::is_same<decltype(&aclnnSparseFlashAttentionGetWorkspaceSize), SfaV1WorkspaceSignature>::value,
              "SparseFlashAttention V1 ABI changed");
static_assert(std::is_same<decltype(&aclnnSparseFlashAttentionV2GetWorkspaceSize), SfaV2WorkspaceSignature>::value,
              "SparseFlashAttention V2 ABI changed");

// The Host UT stubs workspace execution, but the real executor still looks up
// the operator's binary metadata. This placeholder kernel is never launched.
void EnsureSfaUtResourceRegistered()
{
    static const bool registered = [] {
        static const char opDesc[] = R"({
            "binList": [{
                "simplifiedKey": ["SparseFlashAttention/d=0,p=0/1,2"],
                "binInfo": {"jsonFilePath": "sparse_flash_attention_opapi_ut.json"}
            }]
        })";
        static const char binDesc[] = R"({
            "coreType": "AiCore",
            "filePath": "sparse_flash_attention_opapi_ut.json",
            "supportInfo": {"simplifiedKey": ["SparseFlashAttention/d=0,p=0/1,2"]}
        })";
        static const uint8_t binary[] = {0};
        const auto* opBegin = reinterpret_cast<const uint8_t*>(opDesc);
        const auto* binBegin = reinterpret_cast<const uint8_t*>(binDesc);
        const op::OP_BINARY_RES binaryResource = {{opBegin, opBegin + sizeof(opDesc) - 1},
                                                  {binBegin, binBegin + sizeof(binDesc) - 1},
                                                  {binary, binary + sizeof(binary)}};
        const op::OP_RESOURCES resources = {
            {"SparseFlashAttention", {op::OP_HOST_FUNC_HANDLE{}, binaryResource, op::OP_RUNTIME_KB_RES{}}}};
        op::GenOpTypeId("SparseFlashAttention", resources);
        return true;
    }();
    (void)registered;
}

void DestroyAclTensor(aclTensor* tensor)
{
    Release(tensor);
}
} // namespace

class sparse_flash_attention_opapi_ut : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        op::SetPlatformSocVersion(op::SocVersion::ASCEND910B);
        cout << "sparse_flash_attention_opapi_ut SetUp" << endl;
    }

    static void TearDownTestCase()
    {
        cout << "sparse_flash_attention_opapi_ut TearDown" << endl;
    }
};

TEST_F(sparse_flash_attention_opapi_ut, v3_rejects_cu_for_paged_kv)
{
    char tnd[] = "TND";
    char paged[] = "PA_BSND";
    auto length = unique_ptr<aclTensor, decltype(&DestroyAclTensor)>(
        TensorDesc({2}, ACL_INT32, ACL_FORMAT_ND).ToAclTypeRawPtr(), DestroyAclTensor);
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    auto ret = aclnnSparseFlashAttentionV3GetWorkspaceSize(nullptr, nullptr, nullptr, nullptr, length.get(), nullptr,
                                                           nullptr, length.get(), length.get(), nullptr, nullptr,
                                                           nullptr, 1.0, 1, tnd, paged, 0, INT64_MAX, INT64_MAX, 2,
                                                           false, nullptr, nullptr, nullptr, &workspaceSize, &executor);
    EXPECT_EQ(ret, ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(executor, nullptr);
}

TEST_F(sparse_flash_attention_opapi_ut, v3_rejects_cu_for_bsnd)
{
    char bsnd[] = "BSND";
    auto length = unique_ptr<aclTensor, decltype(&DestroyAclTensor)>(
        TensorDesc({2}, ACL_INT32, ACL_FORMAT_ND).ToAclTypeRawPtr(), DestroyAclTensor);
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    auto ret = aclnnSparseFlashAttentionV3GetWorkspaceSize(
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, length.get(), nullptr, nullptr, nullptr, nullptr,
        1.0, 1, bsnd, bsnd, 0, INT64_MAX, INT64_MAX, 2, false, nullptr, nullptr, nullptr, &workspaceSize, &executor);
    EXPECT_EQ(ret, ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(executor, nullptr);
}

TEST_F(sparse_flash_attention_opapi_ut, v3_rejects_paged_without_actual_kv)
{
    char tnd[] = "TND";
    char paged[] = "PA_BSND";
    auto cuQ = unique_ptr<aclTensor, decltype(&DestroyAclTensor)>(
        TensorDesc({2}, ACL_INT32, ACL_FORMAT_ND).ToAclTypeRawPtr(), DestroyAclTensor);
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    auto ret = aclnnSparseFlashAttentionV3GetWorkspaceSize(
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, cuQ.get(), nullptr, nullptr, nullptr, nullptr,
        1.0, 1, tnd, paged, 0, INT64_MAX, INT64_MAX, 2, false, nullptr, nullptr, nullptr, &workspaceSize, &executor);
    EXPECT_EQ(ret, ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(executor, nullptr);
}

TEST_F(sparse_flash_attention_opapi_ut, v3_null_softmax_outputs_preserve_error_codes)
{
    char bsnd[] = "BSND";
    auto softmax = unique_ptr<aclTensor, decltype(&DestroyAclTensor)>(
        TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND).ToAclTypeRawPtr(), DestroyAclTensor);
    ASSERT_TRUE(softmax != nullptr);
    const vector<pair<const aclTensor*, const aclTensor*>> missingOutputs = {
        {nullptr, nullptr}, {nullptr, softmax.get()}, {softmax.get(), nullptr}};
    for (bool returnLse : {false, true}) {
        for (const auto& outputs : missingOutputs) {
            uint64_t workspaceSize = 0;
            aclOpExecutor* executor = nullptr;
            auto ret = aclnnSparseFlashAttentionV3GetWorkspaceSize(
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                nullptr, 1.0, 1, bsnd, bsnd, 0, INT64_MAX, INT64_MAX, 2, returnLse, nullptr, outputs.first,
                outputs.second, &workspaceSize, &executor);
            EXPECT_EQ(ret, returnLse ? ACLNN_ERR_PARAM_NULLPTR : static_cast<aclnnStatus>(ge::GRAPH_FAILED));
            EXPECT_EQ(executor, nullptr);
        }
    }
}

// A5 must reject the V3 entry before creating an executor.
TEST_F(sparse_flash_attention_opapi_ut, a5_rejects_v3)
{
    op::SetPlatformSocVersion(op::SocVersion::ASCEND950);
    char tnd[] = "TND";
    auto q = unique_ptr<aclTensor, decltype(&DestroyAclTensor)>(
        TensorDesc({1, 16, 512}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclTypeRawPtr(), DestroyAclTensor);
    auto k = unique_ptr<aclTensor, decltype(&DestroyAclTensor)>(
        TensorDesc({128, 1, 512}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclTypeRawPtr(), DestroyAclTensor);
    auto indices = unique_ptr<aclTensor, decltype(&DestroyAclTensor)>(
        TensorDesc({1, 1, 128}, ACL_INT32, ACL_FORMAT_ND).ToAclTypeRawPtr(), DestroyAclTensor);
    auto lengths = unique_ptr<aclTensor, decltype(&DestroyAclTensor)>(
        TensorDesc({1}, ACL_INT32, ACL_FORMAT_ND).ToAclTypeRawPtr(), DestroyAclTensor);
    auto out = unique_ptr<aclTensor, decltype(&DestroyAclTensor)>(
        TensorDesc({1, 16, 512}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclTypeRawPtr(), DestroyAclTensor);
    auto max = unique_ptr<aclTensor, decltype(&DestroyAclTensor)>(
        TensorDesc({0}, ACL_FLOAT, ACL_FORMAT_ND).ToAclTypeRawPtr(), DestroyAclTensor);
    auto sum = unique_ptr<aclTensor, decltype(&DestroyAclTensor)>(
        TensorDesc({0}, ACL_FLOAT, ACL_FORMAT_ND).ToAclTypeRawPtr(), DestroyAclTensor);
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    auto ret = aclnnSparseFlashAttentionV3GetWorkspaceSize(
        q.get(), k.get(), k.get(), indices.get(), nullptr, lengths.get(), lengths.get(), nullptr, nullptr, nullptr,
        nullptr, nullptr, 1.0, 1, tnd, tnd, 0, INT64_MAX, INT64_MAX, 2, false, out.get(), max.get(), sum.get(),
        &workspaceSize, &executor);
    EXPECT_EQ(ret, ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(executor, nullptr);

    op::SetPlatformSocVersion(op::SocVersion::ASCEND910B);
}

// Missing lse outputs
TEST_F(sparse_flash_attention_opapi_ut, sparse_flash_attention_aclnn_0)
{
    char layoutQ[] = "BSND";
    char layoutKv[] = "BSND";
    auto query = unique_ptr<aclTensor, decltype(&DestroyAclTensor)>(
        TensorDesc({2, 1, 32, 64}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclTypeRawPtr(), DestroyAclTensor);
    auto key = unique_ptr<aclTensor, decltype(&DestroyAclTensor)>(
        TensorDesc({2, 128, 1, 64}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclTypeRawPtr(), DestroyAclTensor);
    auto value = unique_ptr<aclTensor, decltype(&DestroyAclTensor)>(
        TensorDesc({2, 128, 1, 64}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclTypeRawPtr(), DestroyAclTensor);
    auto sparseIndices = unique_ptr<aclTensor, decltype(&DestroyAclTensor)>(
        TensorDesc({2, 1, 1, 2}, ACL_INT32, ACL_FORMAT_ND).ToAclTypeRawPtr(), DestroyAclTensor);
    auto attentionOut = unique_ptr<aclTensor, decltype(&DestroyAclTensor)>(
        TensorDesc({2, 1, 32, 64}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclTypeRawPtr(), DestroyAclTensor);
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    aclnnStatus aclRet = aclnnSparseFlashAttentionGetWorkspaceSize(
        query.get(), key.get(), value.get(), sparseIndices.get(), nullptr, nullptr, nullptr, nullptr, nullptr,
        0.0416666666666667, 64, layoutQ, layoutKv, 3, INT64_MAX, INT64_MAX, 0, true, attentionOut.get(), nullptr,
        nullptr, &workspaceSize, &executor);

    EXPECT_NE(aclRet, ACL_SUCCESS);
    EXPECT_EQ(executor, nullptr);
}

// Holder fallback
TEST_F(sparse_flash_attention_opapi_ut, sparse_flash_attention_aclnn_1)
{
    char layoutQ[] = "BSND";
    char layoutKv[] = "BSND";
    auto query = unique_ptr<aclTensor, decltype(&DestroyAclTensor)>(
        TensorDesc({2, 1, 32, 64}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclTypeRawPtr(), DestroyAclTensor);
    auto value = unique_ptr<aclTensor, decltype(&DestroyAclTensor)>(
        TensorDesc({2, 128, 1, 64}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclTypeRawPtr(), DestroyAclTensor);
    auto sparseIndices = unique_ptr<aclTensor, decltype(&DestroyAclTensor)>(
        TensorDesc({2, 1, 1, 2}, ACL_INT32, ACL_FORMAT_ND).ToAclTypeRawPtr(), DestroyAclTensor);
    auto attentionOut = unique_ptr<aclTensor, decltype(&DestroyAclTensor)>(
        TensorDesc({2, 1, 32, 64}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclTypeRawPtr(), DestroyAclTensor);
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    aclnnStatus aclRet = aclnnSparseFlashAttentionGetWorkspaceSize(
        query.get(), nullptr, value.get(), sparseIndices.get(), nullptr, nullptr, nullptr, nullptr, nullptr,
        0.0416666666666667, 64, layoutQ, layoutKv, 3, INT64_MAX, INT64_MAX, 0, false, attentionOut.get(), nullptr,
        nullptr, &workspaceSize, &executor);

    EXPECT_NE(aclRet, ACL_SUCCESS);
    EXPECT_EQ(executor, nullptr);
}

// V1: a null value behaves the same as passing key explicitly
TEST_F(sparse_flash_attention_opapi_ut, sparse_flash_attention_v1_aclnn_value_null_passthrough)
{
    EnsureSfaUtResourceRegistered();
    char layoutQ[] = "TND";
    char layoutKv[] = "TND";
    auto query = unique_ptr<aclTensor, decltype(&DestroyAclTensor)>(
        TensorDesc({1, 16, 512}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclTypeRawPtr(), DestroyAclTensor);
    auto key = unique_ptr<aclTensor, decltype(&DestroyAclTensor)>(
        TensorDesc({2048, 1, 512}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclTypeRawPtr(), DestroyAclTensor);
    auto sparseIndices = unique_ptr<aclTensor, decltype(&DestroyAclTensor)>(
        TensorDesc({1, 1, 2048}, ACL_INT32, ACL_FORMAT_ND).ToAclTypeRawPtr(), DestroyAclTensor);
    auto actualSeqLengthsQuery = unique_ptr<aclTensor, decltype(&DestroyAclTensor)>(
        TensorDesc({1}, ACL_INT32, ACL_FORMAT_ND).ToAclTypeRawPtr(), DestroyAclTensor);
    auto actualSeqLengthsKv = unique_ptr<aclTensor, decltype(&DestroyAclTensor)>(
        TensorDesc({1}, ACL_INT32, ACL_FORMAT_ND).ToAclTypeRawPtr(), DestroyAclTensor);
    auto queryRope = unique_ptr<aclTensor, decltype(&DestroyAclTensor)>(
        TensorDesc({1, 16, 64}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclTypeRawPtr(), DestroyAclTensor);
    auto keyRope = unique_ptr<aclTensor, decltype(&DestroyAclTensor)>(
        TensorDesc({2048, 1, 64}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclTypeRawPtr(), DestroyAclTensor);
    auto softmaxMax = unique_ptr<aclTensor, decltype(&DestroyAclTensor)>(
        TensorDesc({1, 1, 16}, ACL_FLOAT, ACL_FORMAT_ND).ToAclTypeRawPtr(), DestroyAclTensor);
    auto softmaxSum = unique_ptr<aclTensor, decltype(&DestroyAclTensor)>(
        TensorDesc({1, 1, 16}, ACL_FLOAT, ACL_FORMAT_ND).ToAclTypeRawPtr(), DestroyAclTensor);
    auto attentionOut = unique_ptr<aclTensor, decltype(&DestroyAclTensor)>(
        TensorDesc({1, 16, 512}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclTypeRawPtr(), DestroyAclTensor);
    auto getWorkspaceSize = [&](const aclTensor* valueInput, uint64_t* workspaceSize, aclOpExecutor** executor) {
        return aclnnSparseFlashAttentionGetWorkspaceSize(
            query.get(), key.get(), valueInput, sparseIndices.get(), nullptr, actualSeqLengthsQuery.get(),
            actualSeqLengthsKv.get(), queryRope.get(), keyRope.get(), 0.0416666666666667, 1, layoutQ, layoutKv, 0,
            INT64_MAX, INT64_MAX, 2, false, attentionOut.get(), softmaxMax.get(), softmaxSum.get(), workspaceSize,
            executor);
    };

    uint64_t explicitWorkspaceSize = 0;
    aclOpExecutor* explicitExecutor = nullptr;
    const aclnnStatus explicitRet = getWorkspaceSize(key.get(), &explicitWorkspaceSize, &explicitExecutor);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    const aclnnStatus aclRet = getWorkspaceSize(nullptr, &workspaceSize, &executor);

    // The Host UT runtime can return an error after accepting the inputs.
    // Passing a null value must have the same result as passing key explicitly.
    ASSERT_TRUE(explicitRet == ACL_SUCCESS || explicitRet == ACLNN_ERR_RUNTIME_ERROR) << explicitRet;
    ASSERT_EQ(aclRet, explicitRet);
    if (aclRet == ACL_SUCCESS) {
        EXPECT_NE(explicitExecutor, nullptr);
        EXPECT_NE(executor, nullptr);
    }
}

TEST_F(sparse_flash_attention_opapi_ut, sparse_flash_attention_v2_aclnn_a3_sinks_not_supported)
{
    op::SetPlatformSocVersion(op::SocVersion::ASCEND910B);
    char layoutQ[] = "BSND";
    char layoutKv[] = "BSND";
    auto query = unique_ptr<aclTensor, decltype(&DestroyAclTensor)>(
        TensorDesc({2, 1, 32, 64}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclTypeRawPtr(), DestroyAclTensor);
    auto key = unique_ptr<aclTensor, decltype(&DestroyAclTensor)>(
        TensorDesc({2, 128, 1, 64}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclTypeRawPtr(), DestroyAclTensor);
    auto value = unique_ptr<aclTensor, decltype(&DestroyAclTensor)>(
        TensorDesc({2, 128, 1, 64}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclTypeRawPtr(), DestroyAclTensor);
    auto sparseIndices = unique_ptr<aclTensor, decltype(&DestroyAclTensor)>(
        TensorDesc({2, 1, 1, 2}, ACL_INT32, ACL_FORMAT_ND).ToAclTypeRawPtr(), DestroyAclTensor);
    auto sinks = unique_ptr<aclTensor, decltype(&DestroyAclTensor)>(
        TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND).ToAclTypeRawPtr(), DestroyAclTensor);
    auto attentionOut = unique_ptr<aclTensor, decltype(&DestroyAclTensor)>(
        TensorDesc({2, 1, 32, 64}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclTypeRawPtr(), DestroyAclTensor);
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    aclnnStatus aclRet = aclnnSparseFlashAttentionV2GetWorkspaceSize(
        query.get(), key.get(), value.get(), sparseIndices.get(), nullptr, nullptr, nullptr, nullptr, nullptr,
        sinks.get(), 0.0416666666666667, 64, layoutQ, layoutKv, 3, INT64_MAX, INT64_MAX, 0, false, attentionOut.get(),
        nullptr, nullptr, &workspaceSize, &executor);

    EXPECT_EQ(aclRet, ACLNN_ERR_RUNTIME_ERROR);
    EXPECT_EQ(executor, nullptr);
}

TEST_F(sparse_flash_attention_opapi_ut, sparse_flash_attention_v2_aclnn_a3_without_sinks_not_blocked)
{
    op::SetPlatformSocVersion(op::SocVersion::ASCEND910B);
    char layoutQ[] = "BSND";
    char layoutKv[] = "BSND";
    auto query = unique_ptr<aclTensor, decltype(&DestroyAclTensor)>(
        TensorDesc({2, 1, 32, 64}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclTypeRawPtr(), DestroyAclTensor);
    auto key = unique_ptr<aclTensor, decltype(&DestroyAclTensor)>(
        TensorDesc({2, 128, 1, 64}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclTypeRawPtr(), DestroyAclTensor);
    auto value = unique_ptr<aclTensor, decltype(&DestroyAclTensor)>(
        TensorDesc({2, 128, 1, 64}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclTypeRawPtr(), DestroyAclTensor);
    auto sparseIndices = unique_ptr<aclTensor, decltype(&DestroyAclTensor)>(
        TensorDesc({2, 1, 1, 2}, ACL_INT32, ACL_FORMAT_ND).ToAclTypeRawPtr(), DestroyAclTensor);
    auto attentionOut = unique_ptr<aclTensor, decltype(&DestroyAclTensor)>(
        TensorDesc({2, 1, 32, 64}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclTypeRawPtr(), DestroyAclTensor);
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    aclnnStatus aclRet = aclnnSparseFlashAttentionV2GetWorkspaceSize(
        query.get(), key.get(), value.get(), sparseIndices.get(), nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        0.0416666666666667, 64, layoutQ, layoutKv, 3, INT64_MAX, INT64_MAX, 0, true, attentionOut.get(), nullptr,
        nullptr, &workspaceSize, &executor);

    EXPECT_NE(aclRet, ACLNN_ERR_RUNTIME_ERROR);
    EXPECT_EQ(executor, nullptr);
}

// V2: returnSoftmaxLse is false and both lse outputs are null
TEST_F(sparse_flash_attention_opapi_ut, sparse_flash_attention_v2_aclnn_lse_false_both_null)
{
    char layoutQ[] = "BSND";
    char layoutKv[] = "BSND";
    auto query = unique_ptr<aclTensor, decltype(&DestroyAclTensor)>(
        TensorDesc({2, 1, 32, 64}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclTypeRawPtr(), DestroyAclTensor);
    auto key = unique_ptr<aclTensor, decltype(&DestroyAclTensor)>(
        TensorDesc({2, 128, 1, 64}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclTypeRawPtr(), DestroyAclTensor);
    auto value = unique_ptr<aclTensor, decltype(&DestroyAclTensor)>(
        TensorDesc({2, 128, 1, 64}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclTypeRawPtr(), DestroyAclTensor);
    auto sparseIndices = unique_ptr<aclTensor, decltype(&DestroyAclTensor)>(
        TensorDesc({2, 1, 1, 2}, ACL_INT32, ACL_FORMAT_ND).ToAclTypeRawPtr(), DestroyAclTensor);
    auto attentionOut = unique_ptr<aclTensor, decltype(&DestroyAclTensor)>(
        TensorDesc({2, 1, 32, 64}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclTypeRawPtr(), DestroyAclTensor);
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    aclnnStatus aclRet = aclnnSparseFlashAttentionV2GetWorkspaceSize(
        query.get(), key.get(), value.get(), sparseIndices.get(), nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        0.0416666666666667, 64, layoutQ, layoutKv, 3, INT64_MAX, INT64_MAX, 0, false, attentionOut.get(), nullptr,
        nullptr, &workspaceSize, &executor);

    EXPECT_NE(aclRet, ACL_SUCCESS);
    EXPECT_EQ(executor, nullptr);
}

// V2: a null value behaves the same as passing key explicitly
TEST_F(sparse_flash_attention_opapi_ut, sparse_flash_attention_v2_aclnn_value_null_passthrough)
{
    EnsureSfaUtResourceRegistered();
    char layoutQ[] = "TND";
    char layoutKv[] = "TND";
    auto query = unique_ptr<aclTensor, decltype(&DestroyAclTensor)>(
        TensorDesc({1, 16, 512}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclTypeRawPtr(), DestroyAclTensor);
    auto key = unique_ptr<aclTensor, decltype(&DestroyAclTensor)>(
        TensorDesc({2048, 1, 512}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclTypeRawPtr(), DestroyAclTensor);
    auto sparseIndices = unique_ptr<aclTensor, decltype(&DestroyAclTensor)>(
        TensorDesc({1, 1, 2048}, ACL_INT32, ACL_FORMAT_ND).ToAclTypeRawPtr(), DestroyAclTensor);
    auto actualSeqLengthsQuery = unique_ptr<aclTensor, decltype(&DestroyAclTensor)>(
        TensorDesc({1}, ACL_INT32, ACL_FORMAT_ND).ToAclTypeRawPtr(), DestroyAclTensor);
    auto actualSeqLengthsKv = unique_ptr<aclTensor, decltype(&DestroyAclTensor)>(
        TensorDesc({1}, ACL_INT32, ACL_FORMAT_ND).ToAclTypeRawPtr(), DestroyAclTensor);
    auto queryRope = unique_ptr<aclTensor, decltype(&DestroyAclTensor)>(
        TensorDesc({1, 16, 64}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclTypeRawPtr(), DestroyAclTensor);
    auto keyRope = unique_ptr<aclTensor, decltype(&DestroyAclTensor)>(
        TensorDesc({2048, 1, 64}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclTypeRawPtr(), DestroyAclTensor);
    auto softmaxMax = unique_ptr<aclTensor, decltype(&DestroyAclTensor)>(
        TensorDesc({1, 1, 16}, ACL_FLOAT, ACL_FORMAT_ND).ToAclTypeRawPtr(), DestroyAclTensor);
    auto softmaxSum = unique_ptr<aclTensor, decltype(&DestroyAclTensor)>(
        TensorDesc({1, 1, 16}, ACL_FLOAT, ACL_FORMAT_ND).ToAclTypeRawPtr(), DestroyAclTensor);
    auto attentionOut = unique_ptr<aclTensor, decltype(&DestroyAclTensor)>(
        TensorDesc({1, 16, 512}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclTypeRawPtr(), DestroyAclTensor);
    auto getWorkspaceSize = [&](const aclTensor* valueInput, uint64_t* workspaceSize, aclOpExecutor** executor) {
        return aclnnSparseFlashAttentionV2GetWorkspaceSize(
            query.get(), key.get(), valueInput, sparseIndices.get(), nullptr, actualSeqLengthsQuery.get(),
            actualSeqLengthsKv.get(), queryRope.get(), keyRope.get(), nullptr, 0.0416666666666667, 1, layoutQ, layoutKv,
            0, INT64_MAX, INT64_MAX, 2, false, attentionOut.get(), softmaxMax.get(), softmaxSum.get(), workspaceSize,
            executor);
    };

    uint64_t explicitWorkspaceSize = 0;
    aclOpExecutor* explicitExecutor = nullptr;
    const aclnnStatus explicitRet = getWorkspaceSize(key.get(), &explicitWorkspaceSize, &explicitExecutor);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    const aclnnStatus aclRet = getWorkspaceSize(nullptr, &workspaceSize, &executor);

    // The Host UT runtime can return an error after accepting the inputs.
    // Passing a null value must have the same result as passing key explicitly.
    ASSERT_TRUE(explicitRet == ACL_SUCCESS || explicitRet == ACLNN_ERR_RUNTIME_ERROR) << explicitRet;
    ASSERT_EQ(aclRet, explicitRet);
    if (aclRet == ACL_SUCCESS) {
        EXPECT_NE(explicitExecutor, nullptr);
        EXPECT_NE(executor, nullptr);
    }
}

// V2: sinks is supported on Ascend950 and the call reaches the inner api
TEST_F(sparse_flash_attention_opapi_ut, sparse_flash_attention_v2_aclnn_950_sinks_supported)
{
    op::SetPlatformSocVersion(op::SocVersion::ASCEND950);
    char layoutQ[] = "BSND";
    char layoutKv[] = "BSND";
    auto query = unique_ptr<aclTensor, decltype(&DestroyAclTensor)>(
        TensorDesc({2, 1, 32, 64}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclTypeRawPtr(), DestroyAclTensor);
    auto key = unique_ptr<aclTensor, decltype(&DestroyAclTensor)>(
        TensorDesc({2, 128, 1, 64}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclTypeRawPtr(), DestroyAclTensor);
    auto value = unique_ptr<aclTensor, decltype(&DestroyAclTensor)>(
        TensorDesc({2, 128, 1, 64}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclTypeRawPtr(), DestroyAclTensor);
    auto sparseIndices = unique_ptr<aclTensor, decltype(&DestroyAclTensor)>(
        TensorDesc({2, 1, 1, 2}, ACL_INT32, ACL_FORMAT_ND).ToAclTypeRawPtr(), DestroyAclTensor);
    auto sinks = unique_ptr<aclTensor, decltype(&DestroyAclTensor)>(
        TensorDesc({32}, ACL_FLOAT, ACL_FORMAT_ND).ToAclTypeRawPtr(), DestroyAclTensor);
    auto attentionOut = unique_ptr<aclTensor, decltype(&DestroyAclTensor)>(
        TensorDesc({2, 1, 32, 64}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclTypeRawPtr(), DestroyAclTensor);
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    aclnnStatus aclRet = aclnnSparseFlashAttentionV2GetWorkspaceSize(
        query.get(), key.get(), value.get(), sparseIndices.get(), nullptr, nullptr, nullptr, nullptr, nullptr,
        sinks.get(), 0.0416666666666667, 64, layoutQ, layoutKv, 3, INT64_MAX, INT64_MAX, 0, false, attentionOut.get(),
        nullptr, nullptr, &workspaceSize, &executor);

    EXPECT_NE(aclRet, ACLNN_ERR_RUNTIME_ERROR);
    EXPECT_EQ(executor, nullptr);
    op::SetPlatformSocVersion(op::SocVersion::ASCEND910B);
}

// Null executor of the second phase entry
TEST_F(sparse_flash_attention_opapi_ut, sparse_flash_attention_aclnn_entry)
{
    op::SetPlatformSocVersion(op::SocVersion::ASCEND910B);
    aclnnStatus aclRet = aclnnSparseFlashAttention(nullptr, 0, nullptr, nullptr);
    EXPECT_EQ(aclRet, ACL_SUCCESS);

    aclRet = aclnnSparseFlashAttentionV2(nullptr, 0, nullptr, nullptr);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}
