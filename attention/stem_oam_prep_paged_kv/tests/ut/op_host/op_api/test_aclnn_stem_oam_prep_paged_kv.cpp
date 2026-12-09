/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <memory>
#include <gtest/gtest.h>
#include "../../../../op_host/op_api/aclnn_stem_oam_prep_paged_kv.h"
#include "op_api_ut_common/tensor_desc.h"
#include "opdev/platform.h"

namespace {
using TensorPtr = std::unique_ptr<aclTensor, void (*)(aclTensor*)>;
} // namespace

class StemOamPrepPagedKvOpapiUt : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "StemOamPrepPagedKvOpapiUt SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "StemOamPrepPagedKvOpapiUt TearDown" << std::endl;
    }
};

// A 0-dim (scalar) kCache has an empty stride array. CheckCacheContinuous must reject it before reading the last
// stride; otherwise the index strideSize - 1 underflows. All the other inputs are valid 4D tensors, so the failure
// comes from the rank check of kCache.
TEST_F(StemOamPrepPagedKvOpapiUt, aclnn_stem_oam_prep_paged_kv_invalid_kcache_rank0)
{
    TensorPtr kCache = TensorDesc({}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND).ToAclType();
    TensorPtr vCache = TensorDesc({1, 128, 4, 128}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND).ToAclType();
    TensorPtr kScaleCache = TensorDesc({1, 128, 4, 128}, ACL_FLOAT, ACL_FORMAT_ND).ToAclType();
    TensorPtr vScale = TensorDesc({4}, ACL_FLOAT, ACL_FORMAT_ND).ToAclType();
    TensorPtr kvIndices = TensorDesc({1, 1}, ACL_INT32, ACL_FORMAT_ND).ToAclType();
    TensorPtr kFlat = TensorDesc({1, 4, 1, 16}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND).ToAclType();
    TensorPtr vBias = TensorDesc({1, 4, 1}, ACL_FLOAT, ACL_FORMAT_ND).ToAclType();
    const int64_t kvSeqLensValue[] = {128};
    std::unique_ptr<aclIntArray, decltype(&aclDestroyIntArray)> kvSeqLens(aclCreateIntArray(kvSeqLensValue, 1),
                                                                          aclDestroyIntArray);
    char kvLayout[] = "BBND";
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    auto aclRet = aclnnStemOamPrepPagedKvGetWorkspaceSize(kCache.get(), vCache.get(), kvIndices.get(), kvSeqLens.get(),
                                                          kScaleCache.get(), vScale.get(), 0.5, kvLayout, 32, 16,
                                                          kFlat.get(), vBias.get(), &workspaceSize, &executor);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}
