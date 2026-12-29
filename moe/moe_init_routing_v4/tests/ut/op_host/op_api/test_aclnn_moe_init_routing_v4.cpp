/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <vector>
#include <array>
#include <float.h>
#include "gtest/gtest.h"
#include "../../../../op_host/op_api/aclnn_moe_init_routing_v4.h"
#include "../../../../op_host/op_api/moe_init_routing_v4.h"
#include "opdev/make_op_executor.h"
#include "opdev/platform.h"
#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/op_api_ut.h"

using namespace std;

class l2_moe_init_routing_v4_test : public testing::Test {
protected:
};

// basic: no scale, no offset, no active_num, no topk_weight
TEST_F(l2_moe_init_routing_v4_test, Ascend950_moe_init_routing_v4_basic)
{
    auto x = TensorDesc({5, 8}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto expertIdx = TensorDesc({5, 4}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 8);

    auto expandedXOut = TensorDesc({20, 8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto expandedRowIdxOut = TensorDesc({20}, ACL_INT32, ACL_FORMAT_ND);
    auto expertTokensCountOrCumsumOut = TensorDesc({8}, ACL_INT64, ACL_FORMAT_ND);
    auto expandedScaleOut = TensorDesc({20}, ACL_FLOAT, ACL_FORMAT_ND);
    auto expandedTopkWeightOut = TensorDesc({}, ACL_FLOAT, ACL_FORMAT_ND);
    std::vector<int64_t> activeExpertRangeArray = {0, 8};
    aclIntArray* activeExpertRange = aclCreateIntArray(activeExpertRangeArray.data(), activeExpertRangeArray.size());

    int64_t expertCapacity = -1;
    int64_t expertNum = 32;
    int64_t dropPadMode = 0;
    int64_t expertTokensNumType = 1;
    int64_t expertTokensNumFlag = true;
    int64_t quantMode = -1;
    int64_t rowIdxType = 1;

    auto ut =
        OP_API_UT(aclnnMoeInitRoutingV4,
                  INPUT(x, expertIdx, nullptr, nullptr, nullptr, nullptr, expertCapacity, expertNum, dropPadMode,
                        expertTokensNumType, expertTokensNumFlag, quantMode, activeExpertRange, rowIdxType),
                  OUTPUT(expandedXOut, expandedRowIdxOut, expertTokensCountOrCumsumOut, expandedScaleOut, nullptr));
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor);
    EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
}

// quantMode=2(MXFP8)下x仅支持FP16/BF16，FLOAT32非法
TEST_F(l2_moe_init_routing_v4_test, Ascend950_quant_dtype_joint_constraint_invalid_x)
{
    const op::ScopedPlatformNpuArch platformGuard(NpuArch::DAV_3510);
    auto x = TensorDesc({5, 8}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto expertIdx = TensorDesc({5, 4}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 8);

    auto expandedXOut = TensorDesc({20, 8}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND);
    auto expandedRowIdxOut = TensorDesc({20}, ACL_INT32, ACL_FORMAT_ND);
    auto expertTokensCountOrCumsumOut = TensorDesc({8}, ACL_INT64, ACL_FORMAT_ND);
    auto expandedScaleOut = TensorDesc({20, 1}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    std::vector<int64_t> activeExpertRangeArray = {0, 8};
    aclIntArray* activeExpertRange = aclCreateIntArray(activeExpertRangeArray.data(), activeExpertRangeArray.size());

    int64_t expertCapacity = -1;
    int64_t expertNum = 32;
    int64_t dropPadMode = 0;
    int64_t expertTokensNumType = 1;
    int64_t expertTokensNumFlag = true;
    int64_t quantMode = 2;
    int64_t rowIdxType = 1;

    auto ut =
        OP_API_UT(aclnnMoeInitRoutingV4,
                  INPUT(x, expertIdx, nullptr, nullptr, nullptr, nullptr, expertCapacity, expertNum, dropPadMode,
                        expertTokensNumType, expertTokensNumFlag, quantMode, activeExpertRange, rowIdxType),
                  OUTPUT(expandedXOut, expandedRowIdxOut, expertTokensCountOrCumsumOut, expandedScaleOut, nullptr));
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor);
    EXPECT_EQ(getWorkspaceResult, ACLNN_ERR_PARAM_INVALID);
}

// quantMode=9(MXFP4)下expanded_x应为FLOAT4_E2M1，传入FLOAT16非法
TEST_F(l2_moe_init_routing_v4_test, Ascend950_quant_dtype_joint_constraint_invalid_expanded_x)
{
    const op::ScopedPlatformNpuArch platformGuard(NpuArch::DAV_3510);
    auto x = TensorDesc({5, 8}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto expertIdx = TensorDesc({5, 4}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 8);

    auto expandedXOut = TensorDesc({20, 8}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto expandedRowIdxOut = TensorDesc({20}, ACL_INT32, ACL_FORMAT_ND);
    auto expertTokensCountOrCumsumOut = TensorDesc({8}, ACL_INT64, ACL_FORMAT_ND);
    auto expandedScaleOut = TensorDesc({20, 1}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    std::vector<int64_t> activeExpertRangeArray = {0, 8};
    aclIntArray* activeExpertRange = aclCreateIntArray(activeExpertRangeArray.data(), activeExpertRangeArray.size());

    int64_t expertCapacity = -1;
    int64_t expertNum = 32;
    int64_t dropPadMode = 0;
    int64_t expertTokensNumType = 1;
    int64_t expertTokensNumFlag = true;
    int64_t quantMode = 9;
    int64_t rowIdxType = 1;

    auto ut =
        OP_API_UT(aclnnMoeInitRoutingV4,
                  INPUT(x, expertIdx, nullptr, nullptr, nullptr, nullptr, expertCapacity, expertNum, dropPadMode,
                        expertTokensNumType, expertTokensNumFlag, quantMode, activeExpertRange, rowIdxType),
                  OUTPUT(expandedXOut, expandedRowIdxOut, expertTokensCountOrCumsumOut, expandedScaleOut, nullptr));
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor);
    EXPECT_EQ(getWorkspaceResult, ACLNN_ERR_PARAM_INVALID);
}

// DropPad模式下x仅支持FLOAT16/BF16/FLOAT32/INT8/HIFLOAT8，FLOAT4_E2M1非法
TEST_F(l2_moe_init_routing_v4_test, Ascend950_drop_pad_x_dtype_invalid)
{
    const op::ScopedPlatformNpuArch platformGuard(NpuArch::DAV_3510);
    auto x = TensorDesc({5, 8}, ACL_FLOAT4_E2M1, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto expertIdx = TensorDesc({5, 4}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 8);

    auto expandedXOut = TensorDesc({8, 5, 8}, ACL_FLOAT4_E2M1, ACL_FORMAT_ND);
    auto expandedRowIdxOut = TensorDesc({40}, ACL_INT32, ACL_FORMAT_ND);
    auto expertTokensCountOrCumsumOut = TensorDesc({8}, ACL_INT64, ACL_FORMAT_ND);
    auto expandedScaleOut = TensorDesc({40}, ACL_FLOAT, ACL_FORMAT_ND);
    std::vector<int64_t> activeExpertRangeArray = {0, 8};
    aclIntArray* activeExpertRange = aclCreateIntArray(activeExpertRangeArray.data(), activeExpertRangeArray.size());

    int64_t expertCapacity = 5;
    int64_t expertNum = 32;
    int64_t dropPadMode = 1;
    int64_t expertTokensNumType = 1;
    int64_t expertTokensNumFlag = false;
    int64_t quantMode = -1;
    int64_t rowIdxType = 0;

    auto ut =
        OP_API_UT(aclnnMoeInitRoutingV4,
                  INPUT(x, expertIdx, nullptr, nullptr, nullptr, nullptr, expertCapacity, expertNum, dropPadMode,
                        expertTokensNumType, expertTokensNumFlag, quantMode, activeExpertRange, rowIdxType),
                  OUTPUT(expandedXOut, expandedRowIdxOut, expertTokensCountOrCumsumOut, expandedScaleOut, nullptr));
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor);
    EXPECT_EQ(getWorkspaceResult, ACLNN_ERR_PARAM_INVALID);
}

// quantMode取值非法（18不在支持列表）
TEST_F(l2_moe_init_routing_v4_test, Ascend950_quant_mode_invalid_value)
{
    const op::ScopedPlatformNpuArch platformGuard(NpuArch::DAV_3510);
    auto x = TensorDesc({5, 8}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto expertIdx = TensorDesc({5, 4}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 8);

    auto expandedXOut = TensorDesc({20, 8}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto expandedRowIdxOut = TensorDesc({20}, ACL_INT32, ACL_FORMAT_ND);
    auto expertTokensCountOrCumsumOut = TensorDesc({8}, ACL_INT64, ACL_FORMAT_ND);
    auto expandedScaleOut = TensorDesc({20}, ACL_FLOAT, ACL_FORMAT_ND);
    std::vector<int64_t> activeExpertRangeArray = {0, 8};
    aclIntArray* activeExpertRange = aclCreateIntArray(activeExpertRangeArray.data(), activeExpertRangeArray.size());

    int64_t expertCapacity = -1;
    int64_t expertNum = 32;
    int64_t dropPadMode = 0;
    int64_t expertTokensNumType = 1;
    int64_t expertTokensNumFlag = true;
    int64_t quantMode = 18;
    int64_t rowIdxType = 1;

    auto ut =
        OP_API_UT(aclnnMoeInitRoutingV4,
                  INPUT(x, expertIdx, nullptr, nullptr, nullptr, nullptr, expertCapacity, expertNum, dropPadMode,
                        expertTokensNumType, expertTokensNumFlag, quantMode, activeExpertRange, rowIdxType),
                  OUTPUT(expandedXOut, expandedRowIdxOut, expertTokensCountOrCumsumOut, expandedScaleOut, nullptr));
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor);
    EXPECT_EQ(getWorkspaceResult, ACLNN_ERR_PARAM_INVALID);
}

// DropPad模式下quantMode必须为-1
TEST_F(l2_moe_init_routing_v4_test, Ascend950_drop_pad_quant_mode_must_unquant)
{
    const op::ScopedPlatformNpuArch platformGuard(NpuArch::DAV_3510);
    auto x = TensorDesc({5, 8}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto expertIdx = TensorDesc({5, 4}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 8);

    auto expandedXOut = TensorDesc({8, 5, 8}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto expandedRowIdxOut = TensorDesc({40}, ACL_INT32, ACL_FORMAT_ND);
    auto expertTokensCountOrCumsumOut = TensorDesc({8}, ACL_INT64, ACL_FORMAT_ND);
    auto expandedScaleOut = TensorDesc({40}, ACL_FLOAT, ACL_FORMAT_ND);
    std::vector<int64_t> activeExpertRangeArray = {0, 8};
    aclIntArray* activeExpertRange = aclCreateIntArray(activeExpertRangeArray.data(), activeExpertRangeArray.size());

    int64_t expertCapacity = 5;
    int64_t expertNum = 32;
    int64_t dropPadMode = 1;
    int64_t expertTokensNumType = 1;
    int64_t expertTokensNumFlag = false;
    int64_t quantMode = 2;
    int64_t rowIdxType = 0;

    auto ut =
        OP_API_UT(aclnnMoeInitRoutingV4,
                  INPUT(x, expertIdx, nullptr, nullptr, nullptr, nullptr, expertCapacity, expertNum, dropPadMode,
                        expertTokensNumType, expertTokensNumFlag, quantMode, activeExpertRange, rowIdxType),
                  OUTPUT(expandedXOut, expandedRowIdxOut, expertTokensCountOrCumsumOut, expandedScaleOut, nullptr));
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor);
    EXPECT_EQ(getWorkspaceResult, ACLNN_ERR_PARAM_INVALID);
}

// MXFP4全链路合法组合
TEST_F(l2_moe_init_routing_v4_test, Ascend950_quant_dtype_joint_constraint_mxfp4_valid)
{
    const op::ScopedPlatformNpuArch platformGuard(NpuArch::DAV_3510);
    auto x = TensorDesc({5, 8}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto expertIdx = TensorDesc({5, 4}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 8);

    auto expandedXOut = TensorDesc({20, 8}, ACL_FLOAT4_E2M1, ACL_FORMAT_ND);
    auto expandedRowIdxOut = TensorDesc({20}, ACL_INT32, ACL_FORMAT_ND);
    auto expertTokensCountOrCumsumOut = TensorDesc({8}, ACL_INT64, ACL_FORMAT_ND);
    auto expandedScaleOut = TensorDesc({20, 1}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    std::vector<int64_t> activeExpertRangeArray = {0, 8};
    aclIntArray* activeExpertRange = aclCreateIntArray(activeExpertRangeArray.data(), activeExpertRangeArray.size());

    int64_t expertCapacity = -1;
    int64_t expertNum = 32;
    int64_t dropPadMode = 0;
    int64_t expertTokensNumType = 1;
    int64_t expertTokensNumFlag = true;
    int64_t quantMode = 9;
    int64_t rowIdxType = 1;

    auto ut =
        OP_API_UT(aclnnMoeInitRoutingV4,
                  INPUT(x, expertIdx, nullptr, nullptr, nullptr, nullptr, expertCapacity, expertNum, dropPadMode,
                        expertTokensNumType, expertTokensNumFlag, quantMode, activeExpertRange, rowIdxType),
                  OUTPUT(expandedXOut, expandedRowIdxOut, expertTokensCountOrCumsumOut, expandedScaleOut, nullptr));
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor);
    EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
}

// with scale and offset
TEST_F(l2_moe_init_routing_v4_test, Ascend950_moe_init_routing_v4_with_scale_offset)
{
    auto x = TensorDesc({5, 8}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto expertIdx = TensorDesc({5, 4}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 8);
    auto scale = TensorDesc({5, 8}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto offset = TensorDesc({5, 8}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);

    auto expandedXOut = TensorDesc({20, 8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto expandedRowIdxOut = TensorDesc({20}, ACL_INT32, ACL_FORMAT_ND);
    auto expertTokensCountOrCumsumOut = TensorDesc({8}, ACL_INT64, ACL_FORMAT_ND);
    auto expandedScaleOut = TensorDesc({20}, ACL_FLOAT, ACL_FORMAT_ND);
    auto expandedTopkWeightOut = TensorDesc({}, ACL_FLOAT, ACL_FORMAT_ND);
    std::vector<int64_t> activeExpertRangeArray = {0, 8};
    aclIntArray* activeExpertRange = aclCreateIntArray(activeExpertRangeArray.data(), activeExpertRangeArray.size());

    int64_t expertCapacity = -1;
    int64_t expertNum = 32;
    int64_t dropPadMode = 0;
    int64_t expertTokensNumType = 1;
    int64_t expertTokensNumFlag = true;
    int64_t quantMode = -1;
    int64_t rowIdxType = 1;

    auto ut =
        OP_API_UT(aclnnMoeInitRoutingV4,
                  INPUT(x, expertIdx, scale, offset, nullptr, nullptr, expertCapacity, expertNum, dropPadMode,
                        expertTokensNumType, expertTokensNumFlag, quantMode, activeExpertRange, rowIdxType),
                  OUTPUT(expandedXOut, expandedRowIdxOut, expertTokensCountOrCumsumOut, expandedScaleOut, nullptr));
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor);
    EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
}

// with topk_weight input and expanded_topk_weight output
TEST_F(l2_moe_init_routing_v4_test, Ascend950_moe_init_routing_v4_with_topkweight)
{
    auto x = TensorDesc({5, 8}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto expertIdx = TensorDesc({5, 4}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 8);
    auto topkWeight = TensorDesc({5, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);

    auto expandedXOut = TensorDesc({20, 8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto expandedRowIdxOut = TensorDesc({20}, ACL_INT32, ACL_FORMAT_ND);
    auto expertTokensCountOrCumsumOut = TensorDesc({8}, ACL_INT64, ACL_FORMAT_ND);
    auto expandedScaleOut = TensorDesc({20}, ACL_FLOAT, ACL_FORMAT_ND);
    auto expandedTopkWeightOut = TensorDesc({20}, ACL_FLOAT, ACL_FORMAT_ND);
    std::vector<int64_t> activeExpertRangeArray = {0, 8};
    aclIntArray* activeExpertRange = aclCreateIntArray(activeExpertRangeArray.data(), activeExpertRangeArray.size());

    int64_t expertCapacity = -1;
    int64_t expertNum = 32;
    int64_t dropPadMode = 0;
    int64_t expertTokensNumType = 1;
    int64_t expertTokensNumFlag = true;
    int64_t quantMode = -1;
    int64_t rowIdxType = 1;

    auto ut = OP_API_UT(
        aclnnMoeInitRoutingV4,
        INPUT(x, expertIdx, nullptr, nullptr, nullptr, topkWeight, expertCapacity, expertNum, dropPadMode,
              expertTokensNumType, expertTokensNumFlag, quantMode, activeExpertRange, rowIdxType),
        OUTPUT(expandedXOut, expandedRowIdxOut, expertTokensCountOrCumsumOut, expandedScaleOut, expandedTopkWeightOut));
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor);
    EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
}

// with active_num input (scalar int64 tensor)
TEST_F(l2_moe_init_routing_v4_test, Ascend950_moe_init_routing_v4_with_active_num)
{
    auto x = TensorDesc({5, 8}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto expertIdx = TensorDesc({5, 4}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 8);
    auto activeNumTensor = TensorDesc({1}, ACL_INT64, ACL_FORMAT_ND);

    auto expandedXOut = TensorDesc({20, 8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto expandedRowIdxOut = TensorDesc({20}, ACL_INT32, ACL_FORMAT_ND);
    auto expertTokensCountOrCumsumOut = TensorDesc({8}, ACL_INT64, ACL_FORMAT_ND);
    auto expandedScaleOut = TensorDesc({20}, ACL_FLOAT, ACL_FORMAT_ND);
    auto expandedTopkWeightOut = TensorDesc({}, ACL_FLOAT, ACL_FORMAT_ND);
    std::vector<int64_t> activeExpertRangeArray = {0, 8};
    aclIntArray* activeExpertRange = aclCreateIntArray(activeExpertRangeArray.data(), activeExpertRangeArray.size());

    int64_t expertCapacity = -1;
    int64_t expertNum = 32;
    int64_t dropPadMode = 0;
    int64_t expertTokensNumType = 1;
    int64_t expertTokensNumFlag = true;
    int64_t quantMode = -1;
    int64_t rowIdxType = 1;

    auto ut = OP_API_UT(
        aclnnMoeInitRoutingV4,
        INPUT(x, expertIdx, nullptr, nullptr, activeNumTensor, nullptr, expertCapacity, expertNum, dropPadMode,
              expertTokensNumType, expertTokensNumFlag, quantMode, activeExpertRange, rowIdxType),
        OUTPUT(expandedXOut, expandedRowIdxOut, expertTokensCountOrCumsumOut, expandedScaleOut, nullptr));
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor);
    EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
}

// with both active_num and topk_weight
TEST_F(l2_moe_init_routing_v4_test, Ascend950_moe_init_routing_v4_with_active_num_and_topkweight)
{
    auto x = TensorDesc({5, 8}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto expertIdx = TensorDesc({5, 4}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 8);
    auto scale = TensorDesc({5, 8}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto activeNumTensor = TensorDesc({1}, ACL_INT64, ACL_FORMAT_ND);
    auto topkWeight = TensorDesc({5, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);

    auto expandedXOut = TensorDesc({20, 8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto expandedRowIdxOut = TensorDesc({20}, ACL_INT32, ACL_FORMAT_ND);
    auto expertTokensCountOrCumsumOut = TensorDesc({8}, ACL_INT64, ACL_FORMAT_ND);
    auto expandedScaleOut = TensorDesc({20}, ACL_FLOAT, ACL_FORMAT_ND);
    auto expandedTopkWeightOut = TensorDesc({20}, ACL_FLOAT, ACL_FORMAT_ND);
    std::vector<int64_t> activeExpertRangeArray = {0, 8};
    aclIntArray* activeExpertRange = aclCreateIntArray(activeExpertRangeArray.data(), activeExpertRangeArray.size());

    int64_t expertCapacity = -1;
    int64_t expertNum = 32;
    int64_t dropPadMode = 0;
    int64_t expertTokensNumType = 1;
    int64_t expertTokensNumFlag = true;
    int64_t quantMode = -1;
    int64_t rowIdxType = 1;

    auto ut = OP_API_UT(
        aclnnMoeInitRoutingV4,
        INPUT(x, expertIdx, scale, nullptr, activeNumTensor, topkWeight, expertCapacity, expertNum, dropPadMode,
              expertTokensNumType, expertTokensNumFlag, quantMode, activeExpertRange, rowIdxType),
        OUTPUT(expandedXOut, expandedRowIdxOut, expertTokensCountOrCumsumOut, expandedScaleOut, expandedTopkWeightOut));
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor);
    EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
}

// phase2: null executor path
TEST(l2_moe_init_routing_v4_phase2_test, phase2_null_executor_path)
{
    aclnnStatus ret = aclnnMoeInitRoutingV4(nullptr, 0, nullptr, nullptr);
    EXPECT_NE(ret, ACLNN_SUCCESS);
}

namespace {
// 构造V4调用（DAV_3510平台）并返回GWS结果：quantMode=0时传入静态量化所需的scale/offset；
// isScaleOutNull为true时expandedScaleOut传nullptr，否则传入dtype为scaleOutDtype的[0]空Tensor
aclnnStatus RunV4ScaleOutCase(aclDataType xDtype, int64_t quantMode, bool isScaleOutNull, aclDataType scaleOutDtype)
{
    const bool isStaticQuant = quantMode == 0;
    const aclDataType expandedXDtype = isStaticQuant ? ACL_INT8 : (quantMode == 9 ? ACL_FLOAT4_E2M1 : xDtype);
    auto x = TensorDesc({5, 8}, xDtype, ACL_FORMAT_ND);
    auto expertIdx = TensorDesc({5, 4}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 8);
    auto scale = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto offset = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto expandedXOut = TensorDesc({20, 8}, expandedXDtype, ACL_FORMAT_ND);
    auto expandedRowIdxOut = TensorDesc({20}, ACL_INT32, ACL_FORMAT_ND);
    auto expertTokensCountOrCumsumOut = TensorDesc({8}, ACL_INT64, ACL_FORMAT_ND);
    auto expandedScaleOutDesc = TensorDesc({0}, scaleOutDtype, ACL_FORMAT_ND);
    const aclTensor* scaleIn = isStaticQuant ? scale.ToAclTypeRawPtr() : nullptr;
    const aclTensor* offsetIn = isStaticQuant ? offset.ToAclTypeRawPtr() : nullptr;
    const aclTensor* expandedScaleOut = isScaleOutNull ? nullptr : expandedScaleOutDesc.ToAclTypeRawPtr();
    std::vector<int64_t> activeExpertRangeArray = {0, 8};
    aclIntArray* activeExpertRange = aclCreateIntArray(activeExpertRangeArray.data(), activeExpertRangeArray.size());
    int64_t expertCapacity = -1;
    int64_t expertNum = 8;
    int64_t dropPadMode = 0;
    int64_t expertTokensNumType = 1;
    int64_t expertTokensNumFlag = true;
    int64_t rowIdxType = 0;
    auto ut =
        OP_API_UT(aclnnMoeInitRoutingV4,
                  INPUT(x, expertIdx, scaleIn, offsetIn, nullptr, nullptr, expertCapacity, expertNum, dropPadMode,
                        expertTokensNumType, expertTokensNumFlag, quantMode, activeExpertRange, rowIdxType),
                  OUTPUT(expandedXOut, expandedRowIdxOut, expertTokensCountOrCumsumOut, expandedScaleOut, nullptr));
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    return ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor);
}
} // namespace

// 不产出scale的场景（非量化且不传scale）允许expandedScaleOut为nullptr；
// 传空Tensor时dtype须与算子原型一致：x为FP8/FP4时为FLOAT8_E8M0，其余为FLOAT32
TEST_F(l2_moe_init_routing_v4_test, Ascend950_unquant_no_scale_expanded_scale_nullptr_or_empty_dtype)
{
    const op::ScopedPlatformNpuArch platformGuard(NpuArch::DAV_3510);
    for (auto xDtype : {ACL_FLOAT4_E2M1, ACL_FLOAT8_E4M3FN, ACL_FLOAT8_E5M2}) {
        EXPECT_EQ(RunV4ScaleOutCase(xDtype, -1, true, ACL_FLOAT), ACLNN_SUCCESS);
        EXPECT_EQ(RunV4ScaleOutCase(xDtype, -1, false, ACL_FLOAT8_E8M0), ACLNN_SUCCESS);
        EXPECT_EQ(RunV4ScaleOutCase(xDtype, -1, false, ACL_FLOAT), ACLNN_ERR_PARAM_INVALID);
    }
    EXPECT_EQ(RunV4ScaleOutCase(ACL_FLOAT16, -1, true, ACL_FLOAT), ACLNN_SUCCESS);
    EXPECT_EQ(RunV4ScaleOutCase(ACL_FLOAT16, -1, false, ACL_FLOAT), ACLNN_SUCCESS);
    EXPECT_EQ(RunV4ScaleOutCase(ACL_FLOAT16, -1, false, ACL_FLOAT8_E8M0), ACLNN_ERR_PARAM_INVALID);
}

// 静态量化（quantMode=0）不产出scale：expandedScaleOut允许nullptr或FLOAT32空Tensor；scale有产出时不可传nullptr
TEST_F(l2_moe_init_routing_v4_test, Ascend950_expanded_scale_nullptr_by_quant_mode)
{
    const op::ScopedPlatformNpuArch platformGuard(NpuArch::DAV_3510);
    EXPECT_EQ(RunV4ScaleOutCase(ACL_FLOAT16, 0, true, ACL_FLOAT), ACLNN_SUCCESS);
    EXPECT_EQ(RunV4ScaleOutCase(ACL_FLOAT16, 0, false, ACL_FLOAT), ACLNN_SUCCESS);
    EXPECT_EQ(RunV4ScaleOutCase(ACL_FLOAT16, 9, true, ACL_FLOAT8_E8M0), ACLNN_ERR_PARAM_NULLPTR);
}

// l0直调：expandedScale为nullptr时按binary形态对齐占位dtype（非量化FP8/FP4为E8M0，其余为FLOAT），非空指针时透传
TEST_F(l2_moe_init_routing_v4_test, l0_null_expanded_scale_placeholder_dtype)
{
    auto checkPlaceholder = [](aclDataType xDtype, int64_t quantMode, bool isNull, op::DataType expected) {
        auto x = TensorDesc({5, 8}, xDtype, ACL_FORMAT_ND).ToAclType();
        auto expertIdx = TensorDesc({5, 4}, ACL_INT32, ACL_FORMAT_ND).ToAclType();
        auto expandedXOut = TensorDesc({20, 8}, xDtype, ACL_FORMAT_ND).ToAclType();
        auto expandedRowIdxOut = TensorDesc({20}, ACL_INT32, ACL_FORMAT_ND).ToAclType();
        auto expertTokensCountOrCumsumOut = TensorDesc({8}, ACL_INT64, ACL_FORMAT_ND).ToAclType();
        auto expandedScaleOut = TensorDesc({0}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND).ToAclType();
        auto executor = CREATE_EXECUTOR();
        auto result = l0op::MoeInitRoutingV4(x.get(), expertIdx.get(), nullptr, nullptr, nullptr, nullptr, -1, 8, 0, 1,
                                             true, quantMode, nullptr, 0, 0, expandedXOut.get(),
                                             expandedRowIdxOut.get(), expertTokensCountOrCumsumOut.get(),
                                             isNull ? nullptr : expandedScaleOut.get(), nullptr, executor.get());
        ASSERT_NE(std::get<3>(result), nullptr);
        EXPECT_EQ(std::get<3>(result)->GetDataType(), expected);
        EXPECT_EQ(std::get<3>(result)->GetViewShape().GetShapeSize(), 0);
    };
    checkPlaceholder(ACL_FLOAT4_E2M1, -1, true, op::DataType::DT_FLOAT8_E8M0);
    checkPlaceholder(ACL_FLOAT8_E4M3FN, -1, true, op::DataType::DT_FLOAT8_E8M0);
    checkPlaceholder(ACL_FLOAT8_E5M2, -1, true, op::DataType::DT_FLOAT8_E8M0);
    checkPlaceholder(ACL_FLOAT16, -1, true, op::DataType::DT_FLOAT);
    checkPlaceholder(ACL_FLOAT16, 0, true, op::DataType::DT_FLOAT);
    checkPlaceholder(ACL_FLOAT8_E5M2, -1, false, op::DataType::DT_FLOAT8_E8M0);
}
