/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <vector>
#include "gtest/gtest.h"
#include "../../../op_host/op_api/aclnn_scatter_pa_kv_cache.h"
#include "aclnn/acl_meta.h"
#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/op_api_ut.h"
#include "opdev/platform.h"

using namespace std;
using namespace op;

class aclnn_scatter_pa_kv_cache_test : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "aclnn_scatter_pa_kv_cache_test SetUp" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "aclnn_scatter_pa_kv_cache_test TearDown" << endl;
    }
};

namespace {
struct CacheTensors {
    unique_ptr<aclTensor, void (*)(aclTensor*)> key;
    unique_ptr<aclTensor, void (*)(aclTensor*)> keyCache;
    unique_ptr<aclTensor, void (*)(aclTensor*)> slot;
    unique_ptr<aclTensor, void (*)(aclTensor*)> value;
    unique_ptr<aclTensor, void (*)(aclTensor*)> valueCache;
};

CacheTensors MakeCacheTensors(aclDataType dtype = ACL_FLOAT16, aclDataType valueDtype = ACL_FLOAT16)
{
    return {
        TensorDesc({2, 2, 64}, dtype, ACL_FORMAT_ND).ToAclType(),
        TensorDesc({4, 2, 16, 64}, dtype, ACL_FORMAT_ND).ToAclType(),
        TensorDesc({2}, ACL_INT32, ACL_FORMAT_ND).ToAclType(),
        TensorDesc({2, 2, 64}, valueDtype, ACL_FORMAT_ND).ToAclType(),
        TensorDesc({4, 2, 16, 64}, valueDtype, ACL_FORMAT_ND).ToAclType(),
    };
}

aclnnStatus CallWorkspace(const CacheTensors& cacheTensors, uint64_t* workspaceSize, aclOpExecutor** executor,
                          char* cacheMode = nullptr, char* scatterMode = nullptr,
                          const aclTensor* compressLens = nullptr, const aclTensor* compressSeqOffset = nullptr,
                          const aclTensor* seqLens = nullptr)
{
    char defaultCacheMode[] = "Norm";
    char defaultScatterMode[] = "None";
    return aclnnScatterPaKvCacheGetWorkspaceSize(
        cacheTensors.key.get(), cacheTensors.keyCache.get(), cacheTensors.slot.get(), cacheTensors.value.get(),
        cacheTensors.valueCache.get(), compressLens, compressSeqOffset, seqLens,
        cacheMode == nullptr ? defaultCacheMode : cacheMode, scatterMode == nullptr ? defaultScatterMode : scatterMode,
        nullptr, nullptr, workspaceSize, executor);
}

void DestroyExecutor(aclOpExecutor* executor)
{
    if (executor != nullptr) {
        aclDestroyAclOpExecutor(executor);
    }
}
} // namespace

TEST_F(aclnn_scatter_pa_kv_cache_test, null_key)
{
    auto cacheTensors = MakeCacheTensors();
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    EXPECT_EQ(
        aclnnScatterPaKvCacheGetWorkspaceSize(nullptr, cacheTensors.keyCache.get(), cacheTensors.slot.get(),
                                              cacheTensors.value.get(), cacheTensors.valueCache.get(), nullptr, nullptr,
                                              nullptr, "Norm", "None", nullptr, nullptr, &workspaceSize, &executor),
        ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(aclnn_scatter_pa_kv_cache_test, null_key_cache)
{
    auto cacheTensors = MakeCacheTensors();
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    EXPECT_EQ(
        aclnnScatterPaKvCacheGetWorkspaceSize(cacheTensors.key.get(), nullptr, cacheTensors.slot.get(),
                                              cacheTensors.value.get(), cacheTensors.valueCache.get(), nullptr, nullptr,
                                              nullptr, "Norm", "None", nullptr, nullptr, &workspaceSize, &executor),
        ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(aclnn_scatter_pa_kv_cache_test, null_slot_mapping)
{
    auto cacheTensors = MakeCacheTensors();
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    EXPECT_EQ(
        aclnnScatterPaKvCacheGetWorkspaceSize(cacheTensors.key.get(), cacheTensors.keyCache.get(), nullptr,
                                              cacheTensors.value.get(), cacheTensors.valueCache.get(), nullptr, nullptr,
                                              nullptr, "Norm", "None", nullptr, nullptr, &workspaceSize, &executor),
        ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(aclnn_scatter_pa_kv_cache_test, null_value_cache_with_value)
{
    auto cacheTensors = MakeCacheTensors();
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    EXPECT_EQ(aclnnScatterPaKvCacheGetWorkspaceSize(cacheTensors.key.get(), cacheTensors.keyCache.get(),
                                                    cacheTensors.slot.get(), cacheTensors.value.get(), nullptr, nullptr,
                                                    nullptr, nullptr, "Norm", "None", nullptr, nullptr, &workspaceSize,
                                                    &executor),
              ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(aclnn_scatter_pa_kv_cache_test, null_workspace_size)
{
    auto cacheTensors = MakeCacheTensors();
    aclOpExecutor* executor = nullptr;
    EXPECT_EQ(CallWorkspace(cacheTensors, nullptr, &executor), ACLNN_ERR_PARAM_NULLPTR);
    DestroyExecutor(executor);
}

TEST_F(aclnn_scatter_pa_kv_cache_test, null_executor)
{
    auto cacheTensors = MakeCacheTensors();
    uint64_t workspaceSize = 0;
    EXPECT_EQ(CallWorkspace(cacheTensors, &workspaceSize, nullptr), ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(aclnn_scatter_pa_kv_cache_test, empty_tensors_success)
{
    auto key = TensorDesc({0, 2, 64}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclType();
    auto keyCache = TensorDesc({4, 2, 16, 64}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclType();
    auto slot = TensorDesc({0}, ACL_INT32, ACL_FORMAT_ND).ToAclType();
    auto value = TensorDesc({0, 2, 64}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclType();
    auto valueCache = TensorDesc({4, 2, 16, 64}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclType();
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    EXPECT_EQ(aclnnScatterPaKvCacheGetWorkspaceSize(key.get(), keyCache.get(), slot.get(), value.get(),
                                                    valueCache.get(), nullptr, nullptr, nullptr, "Norm", "None",
                                                    nullptr, nullptr, &workspaceSize, &executor),
              ACL_SUCCESS);
    EXPECT_EQ(workspaceSize, 0U);
    DestroyExecutor(executor);
}

TEST_F(aclnn_scatter_pa_kv_cache_test, invalid_key_dim)
{
    auto key = TensorDesc({2, 2}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclType();
    auto keyCache = TensorDesc({4, 2, 16, 64}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclType();
    auto slot = TensorDesc({2}, ACL_INT32, ACL_FORMAT_ND).ToAclType();
    auto value = TensorDesc({2, 2, 64}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclType();
    auto valueCache = TensorDesc({4, 2, 16, 64}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclType();
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    EXPECT_EQ(aclnnScatterPaKvCacheGetWorkspaceSize(key.get(), keyCache.get(), slot.get(), value.get(),
                                                    valueCache.get(), nullptr, nullptr, nullptr, "Norm", "None",
                                                    nullptr, nullptr, &workspaceSize, &executor),
              ACLNN_ERR_PARAM_INVALID);
}

TEST_F(aclnn_scatter_pa_kv_cache_test, invalid_value_dim)
{
    auto cacheTensors = MakeCacheTensors();
    auto badValue = TensorDesc({2, 2}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclType();
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    EXPECT_EQ(aclnnScatterPaKvCacheGetWorkspaceSize(cacheTensors.key.get(), cacheTensors.keyCache.get(),
                                                    cacheTensors.slot.get(), badValue.get(),
                                                    cacheTensors.valueCache.get(), nullptr, nullptr, nullptr, "Norm",
                                                    "None", nullptr, nullptr, &workspaceSize, &executor),
              ACLNN_ERR_PARAM_INVALID);
}

TEST_F(aclnn_scatter_pa_kv_cache_test, invalid_key_dtype)
{
    auto cacheTensors = MakeCacheTensors(ACL_DOUBLE, ACL_DOUBLE);
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    EXPECT_EQ(CallWorkspace(cacheTensors, &workspaceSize, &executor), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(aclnn_scatter_pa_kv_cache_test, key_keycache_dtype_mismatch)
{
    auto cacheTensors = MakeCacheTensors();
    auto badKeyCache = TensorDesc({4, 2, 16, 64}, ACL_BF16, ACL_FORMAT_ND).ToAclType();
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    EXPECT_EQ(
        aclnnScatterPaKvCacheGetWorkspaceSize(cacheTensors.key.get(), badKeyCache.get(), cacheTensors.slot.get(),
                                              cacheTensors.value.get(), cacheTensors.valueCache.get(), nullptr, nullptr,
                                              nullptr, "Norm", "None", nullptr, nullptr, &workspaceSize, &executor),
        ACLNN_ERR_PARAM_INVALID);
}

TEST_F(aclnn_scatter_pa_kv_cache_test, invalid_slot_dtype)
{
    auto cacheTensors = MakeCacheTensors();
    auto slot = TensorDesc({2}, ACL_INT8, ACL_FORMAT_ND).ToAclType();
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    EXPECT_EQ(
        aclnnScatterPaKvCacheGetWorkspaceSize(cacheTensors.key.get(), cacheTensors.keyCache.get(), slot.get(),
                                              cacheTensors.value.get(), cacheTensors.valueCache.get(), nullptr, nullptr,
                                              nullptr, "Norm", "None", nullptr, nullptr, &workspaceSize, &executor),
        ACLNN_ERR_PARAM_INVALID);
}

TEST_F(aclnn_scatter_pa_kv_cache_test, invalid_value_dtype)
{
    auto cacheTensors = MakeCacheTensors(ACL_FLOAT16, ACL_DOUBLE);
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    EXPECT_EQ(CallWorkspace(cacheTensors, &workspaceSize, &executor), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(aclnn_scatter_pa_kv_cache_test, value_cache_dtype_mismatch)
{
    auto cacheTensors = MakeCacheTensors();
    auto badValueCache = TensorDesc({4, 2, 16, 64}, ACL_BF16, ACL_FORMAT_ND).ToAclType();
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    EXPECT_EQ(aclnnScatterPaKvCacheGetWorkspaceSize(cacheTensors.key.get(), cacheTensors.keyCache.get(),
                                                    cacheTensors.slot.get(), cacheTensors.value.get(),
                                                    badValueCache.get(), nullptr, nullptr, nullptr, "Norm", "None",
                                                    nullptr, nullptr, &workspaceSize, &executor),
              ACLNN_ERR_PARAM_INVALID);
}

TEST_F(aclnn_scatter_pa_kv_cache_test, key_value_dtype_mismatch_when_not_pa_nz)
{
    auto cacheTensors = MakeCacheTensors(ACL_FLOAT16, ACL_BF16);
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    EXPECT_EQ(CallWorkspace(cacheTensors, &workspaceSize, &executor), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(aclnn_scatter_pa_kv_cache_test, pa_nz_allows_key_value_dtype_mismatch)
{
    auto cacheTensors = MakeCacheTensors(ACL_FLOAT16, ACL_BF16);
    char cacheMode[] = "PA_NZ";
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    EXPECT_EQ(CallWorkspace(cacheTensors, &workspaceSize, &executor, cacheMode), ACL_SUCCESS);
    DestroyExecutor(executor);
}

TEST_F(aclnn_scatter_pa_kv_cache_test, compress_lens_dtype_mismatch)
{
    auto cacheTensors = MakeCacheTensors();
    auto compressLens = TensorDesc({2, 2}, ACL_INT64, ACL_FORMAT_ND).ToAclType();
    auto compressSeqOffset = TensorDesc({4}, ACL_INT32, ACL_FORMAT_ND).ToAclType();
    auto seqLens = TensorDesc({2}, ACL_INT32, ACL_FORMAT_ND).ToAclType();
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    EXPECT_EQ(CallWorkspace(cacheTensors, &workspaceSize, &executor, nullptr, nullptr, compressLens.get(),
                            compressSeqOffset.get(), seqLens.get()),
              ACLNN_ERR_PARAM_INVALID);
}

TEST_F(aclnn_scatter_pa_kv_cache_test, compress_seq_offset_dtype_mismatch)
{
    auto cacheTensors = MakeCacheTensors();
    auto compressLens = TensorDesc({2, 2}, ACL_INT32, ACL_FORMAT_ND).ToAclType();
    auto compressSeqOffset = TensorDesc({4}, ACL_INT64, ACL_FORMAT_ND).ToAclType();
    auto seqLens = TensorDesc({2}, ACL_INT32, ACL_FORMAT_ND).ToAclType();
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    EXPECT_EQ(CallWorkspace(cacheTensors, &workspaceSize, &executor, nullptr, nullptr, compressLens.get(),
                            compressSeqOffset.get(), seqLens.get()),
              ACLNN_ERR_PARAM_INVALID);
}

TEST_F(aclnn_scatter_pa_kv_cache_test, seq_lens_dtype_mismatch)
{
    auto cacheTensors = MakeCacheTensors();
    auto compressLens = TensorDesc({2, 2}, ACL_INT32, ACL_FORMAT_ND).ToAclType();
    auto compressSeqOffset = TensorDesc({4}, ACL_INT32, ACL_FORMAT_ND).ToAclType();
    auto seqLens = TensorDesc({2}, ACL_INT64, ACL_FORMAT_ND).ToAclType();
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    EXPECT_EQ(CallWorkspace(cacheTensors, &workspaceSize, &executor, nullptr, nullptr, compressLens.get(),
                            compressSeqOffset.get(), seqLens.get()),
              ACLNN_ERR_PARAM_INVALID);
}

TEST_F(aclnn_scatter_pa_kv_cache_test, contiguous_dual_success)
{
    auto cacheTensors = MakeCacheTensors();
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    EXPECT_EQ(CallWorkspace(cacheTensors, &workspaceSize, &executor), ACL_SUCCESS);
    DestroyExecutor(executor);
}

TEST_F(aclnn_scatter_pa_kv_cache_test, contiguous_single_success)
{
    auto key = TensorDesc({2, 2, 64}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclType();
    auto keyCache = TensorDesc({4, 2, 16, 64}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclType();
    auto slot = TensorDesc({2}, ACL_INT32, ACL_FORMAT_ND).ToAclType();
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    EXPECT_EQ(
        aclnnScatterPaKvCacheGetWorkspaceSize(key.get(), keyCache.get(), slot.get(), nullptr, nullptr, nullptr, nullptr,
                                              nullptr, "Norm", "None", nullptr, nullptr, &workspaceSize, &executor),
        ACL_SUCCESS);
    DestroyExecutor(executor);
}

TEST_F(aclnn_scatter_pa_kv_cache_test, contiguous_with_optionals_success)
{
    auto key = TensorDesc({2, 8, 2, 64}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclType();
    auto keyCache = TensorDesc({4, 2, 1, 64}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclType();
    auto slot = TensorDesc({2, 2}, ACL_INT32, ACL_FORMAT_ND).ToAclType();
    auto value = TensorDesc({2, 8, 2, 64}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclType();
    auto valueCache = TensorDesc({4, 2, 1, 64}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclType();
    auto compressLens = TensorDesc({2, 2}, ACL_INT32, ACL_FORMAT_ND).ToAclType();
    auto compressSeqOffset = TensorDesc({4}, ACL_INT32, ACL_FORMAT_ND).ToAclType();
    auto seqLens = TensorDesc({2}, ACL_INT32, ACL_FORMAT_ND).ToAclType();
    char scatterMode[] = "Rope";
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    EXPECT_EQ(
        aclnnScatterPaKvCacheGetWorkspaceSize(key.get(), keyCache.get(), slot.get(), value.get(), valueCache.get(),
                                              compressLens.get(), compressSeqOffset.get(), seqLens.get(), "Norm",
                                              scatterMode, nullptr, nullptr, &workspaceSize, &executor),
        ACL_SUCCESS);
    DestroyExecutor(executor);
}

TEST_F(aclnn_scatter_pa_kv_cache_test, noncontiguous_cache_view_arch22_success)
{
    auto cacheTensors = MakeCacheTensors();
    auto keyCacheView =
        TensorDesc({4, 2, 16, 64}, ACL_FLOAT16, ACL_FORMAT_ND, {4096, 1024, 64, 1}, 0, {8, 2, 16, 64}).ToAclType();
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    EXPECT_EQ(
        aclnnScatterPaKvCacheGetWorkspaceSize(cacheTensors.key.get(), keyCacheView.get(), cacheTensors.slot.get(),
                                              cacheTensors.value.get(), cacheTensors.valueCache.get(), nullptr, nullptr,
                                              nullptr, "Norm", "None", nullptr, nullptr, &workspaceSize, &executor),
        ACL_SUCCESS);
    DestroyExecutor(executor);
}

TEST_F(aclnn_scatter_pa_kv_cache_test, noncontiguous_cache_view_arch35_success)
{
    ScopedPlatformNpuArch archGuard(NpuArch::DAV_3510);
    auto cacheTensors = MakeCacheTensors();
    auto keyCacheView =
        TensorDesc({4, 2, 16, 64}, ACL_FLOAT16, ACL_FORMAT_ND, {4096, 1024, 64, 1}, 0, {8, 2, 16, 64}).ToAclType();
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    EXPECT_EQ(
        aclnnScatterPaKvCacheGetWorkspaceSize(cacheTensors.key.get(), keyCacheView.get(), cacheTensors.slot.get(),
                                              cacheTensors.value.get(), cacheTensors.valueCache.get(), nullptr, nullptr,
                                              nullptr, "Norm", "None", nullptr, nullptr, &workspaceSize, &executor),
        ACL_SUCCESS);
    DestroyExecutor(executor);
}

TEST_F(aclnn_scatter_pa_kv_cache_test, noncontiguous_key_and_cache_arch35_success)
{
    ScopedPlatformNpuArch archGuard(NpuArch::DAV_3510);
    auto keyView = TensorDesc({2, 2, 64}, ACL_FLOAT16, ACL_FORMAT_ND, {256, 64, 1}, 0, {4, 2, 64}).ToAclType();
    auto keyCacheView =
        TensorDesc({4, 2, 16, 64}, ACL_FLOAT16, ACL_FORMAT_ND, {4096, 1024, 64, 1}, 0, {8, 2, 16, 64}).ToAclType();
    auto slot = TensorDesc({2}, ACL_INT32, ACL_FORMAT_ND).ToAclType();
    auto valueView = TensorDesc({2, 2, 64}, ACL_FLOAT16, ACL_FORMAT_ND, {256, 64, 1}, 0, {4, 2, 64}).ToAclType();
    auto valueCacheView =
        TensorDesc({4, 2, 16, 64}, ACL_FLOAT16, ACL_FORMAT_ND, {4096, 1024, 64, 1}, 0, {8, 2, 16, 64}).ToAclType();
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    EXPECT_EQ(aclnnScatterPaKvCacheGetWorkspaceSize(keyView.get(), keyCacheView.get(), slot.get(), valueView.get(),
                                                    valueCacheView.get(), nullptr, nullptr, nullptr, "Norm", "None",
                                                    nullptr, nullptr, &workspaceSize, &executor),
              ACL_SUCCESS);
    DestroyExecutor(executor);
}
