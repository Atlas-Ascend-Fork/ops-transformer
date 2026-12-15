/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <vector>
#include <array>
#include <cstdint>
#include <float.h>
#include "gtest/gtest.h"
#include "../../../../op_host/op_api/aclnn_norm_rope_concat.h"
#include "opdev/op_dfx.h"
#include "opdev/op_errno.h"
#include "opdev/op_executor.h"
#include "opdev/platform.h"
#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/op_api_ut.h"

extern "C" __attribute__((weak)) aclError aclrtCtxGetFloatOverflowAddr(void** overflowAddr)
{
    // Only used by GetWorkspaceSize tests that do not execute a kernel.
    // 0x005 is a nonnull sentinel; the test path must not dereference it.
    *overflowAddr = reinterpret_cast<void*>(0x005);
    return ACL_SUCCESS;
}

using namespace std;

class l2_norm_rope_concat : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        op::SetPlatformSocVersion(op::SocVersion::ASCEND910B);
        // The framework stubs workspace execution; register metadata so the positive
        // wrapper test can reach the generated inner API without an installed op package.
        static const char opDesc[] = R"({"binList": [{
            "simplifiedKey": ["NormRopeConcat/d=0,p=0/1,2"],
            "binInfo": {"jsonFilePath": "norm_rope_concat_opapi_ut.json"}
        }]})";
        static const char binDesc[] = R"({"coreType": "AiCore",
            "filePath": "norm_rope_concat_opapi_ut.json",
            "supportInfo": {"simplifiedKey": ["NormRopeConcat/d=0,p=0/1,2"]}
        })";
        static const uint8_t binary[] = {0};
        const auto* opBegin = reinterpret_cast<const uint8_t*>(opDesc);
        const auto* binBegin = reinterpret_cast<const uint8_t*>(binDesc);
        const op::OP_BINARY_RES binaryResource = {{opBegin, opBegin + sizeof(opDesc) - 1},
                                                  {binBegin, binBegin + sizeof(binDesc) - 1},
                                                  {binary, binary + sizeof(binary)}};
        const op::OP_RESOURCES resources = {
            {"NormRopeConcat", {op::OP_HOST_FUNC_HANDLE{}, binaryResource, op::OP_RUNTIME_KB_RES{}}}};
        op::GenOpTypeId("NormRopeConcat", resources);
        cout << "l2_norm_rope_concat SetUp" << endl;
    }

    static void TearDownTestCase()
    {
        cout << "l2_norm_rope_concat TearDown" << endl;
    }
};

// dtype fp32
TEST_F(l2_norm_rope_concat, Ascend910B2_norm_rope_concat_fp32)
{
    //    query, key, value, encoderQuery, encoderKey, encoderValue, normQueryWeight, normQueryBias, normKeyWeight,
    //     normKeyBias, normAddedQueryWeight, normAddedQueryBias, normAddedKeyWeight, normAddedKeyBias, ropeSin,
    //     ropeCos, normType, normAddedType, ropeType, concatOrder, eps, isTraing, queryOutput, keyOutput, valueOutput,
    //     normQueryMean, normQueryRstd, normKeyMean, normKeyRstd, normAddedQueryMean, normAddedQueryRstd,
    //     normAddedKeyMean, normAddedKeyRstd
    auto query = TensorDesc({1, 8, 8, 64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-5, 5);
    auto key = TensorDesc({1, 8, 8, 64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-5, 5);
    auto value = TensorDesc({1, 8, 8, 64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-5, 5);
    auto encoderQuery = TensorDesc({1, 8, 8, 64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-5, 5);
    auto encoderKey = TensorDesc({1, 8, 8, 64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-5, 5);
    auto encoderValue = TensorDesc({1, 8, 8, 64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-5, 5);
    auto normQueryWeight = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto normQueryBias = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto normKeyWeight = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto normKeyBias = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto normAddedQueryWeight = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto normAddedQueryBias = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto normAddedKeyWeight = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto normAddedKeyBias = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto ropeSin = TensorDesc({16, 64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto ropeCos = TensorDesc({16, 64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto queryOutput = TensorDesc({1, 8, 16, 64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto keyOutput = TensorDesc({1, 8, 16, 64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto valueOutput = TensorDesc({1, 8, 16, 64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto normQueryMean = TensorDesc({1, 8, 8, 1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto normQueryRstd = TensorDesc({1, 8, 8, 1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto normKeyMean = TensorDesc({1, 8, 8, 1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto normKeyRstd = TensorDesc({1, 8, 8, 1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto normAddedQueryMean = TensorDesc({1, 8, 8, 1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto normAddedQueryRstd = TensorDesc({1, 8, 8, 1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto normAddedKeyMean = TensorDesc({1, 8, 8, 1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto normAddedKeyRstd = TensorDesc({1, 8, 8, 1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut =
        OP_API_UT(aclnnNormRopeConcat,
                  INPUT(query, key, value, encoderQuery, encoderKey, encoderValue, normQueryWeight, normQueryBias,
                        normKeyWeight, normKeyBias, normAddedQueryWeight, normAddedQueryBias, normAddedKeyWeight,
                        normAddedKeyBias, ropeSin, ropeCos, 1, 1, 1, 0, 1e-5, true),
                  OUTPUT(queryOutput, keyOutput, valueOutput, normQueryMean, normQueryRstd, normKeyMean, normKeyRstd,
                         normAddedQueryMean, normAddedQueryRstd, normAddedKeyMean, normAddedKeyRstd));
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor);
    EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
}

// normAddedType=4 且 encoder 输入存在时，缺少 normAddedQueryWeight 返回 161001
TEST_F(l2_norm_rope_concat, Ascend910B2_norm_rope_concat_added_query_weight_nullptr)
{
    auto query = TensorDesc({1, 8, 8, 64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-5, 5);
    auto key = TensorDesc({1, 8, 8, 64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-5, 5);
    auto value = TensorDesc({1, 8, 8, 64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-5, 5);
    auto encoderQuery = TensorDesc({1, 8, 8, 64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-5, 5);
    auto encoderKey = TensorDesc({1, 8, 8, 64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-5, 5);
    auto encoderValue = TensorDesc({1, 8, 8, 64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-5, 5);
    auto normQueryWeight = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto normQueryBias = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto normKeyWeight = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto normKeyBias = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto normAddedQueryBias = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto normAddedKeyWeight = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto normAddedKeyBias = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto ropeSin = TensorDesc({16, 64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto ropeCos = TensorDesc({16, 64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto queryOutput = TensorDesc({1, 8, 16, 64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto keyOutput = TensorDesc({1, 8, 16, 64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto valueOutput = TensorDesc({1, 8, 16, 64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnNormRopeConcat,
                        INPUT(query, key, value, encoderQuery, encoderKey, encoderValue, normQueryWeight, normQueryBias,
                              normKeyWeight, normKeyBias, nullptr, normAddedQueryBias, normAddedKeyWeight,
                              normAddedKeyBias, ropeSin, ropeCos, 4, 4, 1, 0, 1e-5, false),
                        OUTPUT(queryOutput, keyOutput, valueOutput, nullptr, nullptr, nullptr, nullptr, nullptr,
                               nullptr, nullptr, nullptr));
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor);
    EXPECT_EQ(getWorkspaceResult, ACLNN_ERR_PARAM_NULLPTR);
}
