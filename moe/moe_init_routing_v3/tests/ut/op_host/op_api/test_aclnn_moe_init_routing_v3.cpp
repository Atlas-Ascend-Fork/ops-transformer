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
#include <float.h>
#include "gtest/gtest.h"
#include "../../../../op_host/op_api/aclnn_moe_init_routing_v3.h"
#include "opdev/platform.h"
#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/op_api_ut.h"

using namespace std;

class l2_moe_init_routing_v3_test : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "l2_moe_init_routing_v3_test SetUp" << endl;
    }

    static void TearDownTestCase()
    {
        cout << "l2_moe_init_routing_v3_test TearDown" << endl;
    }
};

TEST_F(l2_moe_init_routing_v3_test, Ascend910B2_moe_init_routing_v3)
{
    auto x = TensorDesc({5, 8}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto expertIdx = TensorDesc({5, 4}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 8);

    auto expandedXOut = TensorDesc({20, 8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto expandedRowIdxOut = TensorDesc({20}, ACL_INT32, ACL_FORMAT_ND);
    auto expertTokensCountOrCumsumOut = TensorDesc({8}, ACL_INT64, ACL_FORMAT_ND);
    auto expandedScaleOut = TensorDesc({20}, ACL_FLOAT, ACL_FORMAT_ND);
    std::vector<int64_t> activeExpertRangeArray = {0, 8};
    aclIntArray* activeExpertRange = aclCreateIntArray(activeExpertRangeArray.data(), activeExpertRangeArray.size());

    int64_t activeNum = 20;
    int64_t expertCapacity = -1;
    int64_t expertNum = 32;
    int64_t dropPadMode = 0;
    int64_t expertTokensNumType = 1;
    int64_t expertTokensNumFlag = true;
    int64_t quantMode = -1;
    int64_t rowIdxType = 1;

    auto ut = OP_API_UT(aclnnMoeInitRoutingV3,
                        INPUT(x, expertIdx, nullptr, nullptr, activeNum, expertCapacity, expertNum, dropPadMode,
                              expertTokensNumType, expertTokensNumFlag, quantMode, activeExpertRange, rowIdxType),
                        OUTPUT(expandedXOut, expandedRowIdxOut, expertTokensCountOrCumsumOut, expandedScaleOut));
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor);
    EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
}

TEST_F(l2_moe_init_routing_v3_test, Ascend910B2_moe_init_routing_v3_with_scale_offset)
{
    auto x = TensorDesc({5, 8}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto expertIdx = TensorDesc({5, 4}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 8);
    auto scale = TensorDesc({5, 8}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto offset = TensorDesc({5, 8}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);

    auto expandedXOut = TensorDesc({20, 8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto expandedRowIdxOut = TensorDesc({20}, ACL_INT32, ACL_FORMAT_ND);
    auto expertTokensCountOrCumsumOut = TensorDesc({8}, ACL_INT64, ACL_FORMAT_ND);
    auto expandedScaleOut = TensorDesc({20}, ACL_FLOAT, ACL_FORMAT_ND);
    std::vector<int64_t> activeExpertRangeArray = {0, 8};
    aclIntArray* activeExpertRange = aclCreateIntArray(activeExpertRangeArray.data(), activeExpertRangeArray.size());

    int64_t activeNum = 20;
    int64_t expertCapacity = -1;
    int64_t expertNum = 32;
    int64_t dropPadMode = 0;
    int64_t expertTokensNumType = 1;
    int64_t expertTokensNumFlag = true;
    int64_t quantMode = -1;
    int64_t rowIdxType = 1;

    auto ut = OP_API_UT(aclnnMoeInitRoutingV3,
                        INPUT(x, expertIdx, scale, offset, activeNum, expertCapacity, expertNum, dropPadMode,
                              expertTokensNumType, expertTokensNumFlag, quantMode, activeExpertRange, rowIdxType),
                        OUTPUT(expandedXOut, expandedRowIdxOut, expertTokensCountOrCumsumOut, expandedScaleOut));
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor);
    EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
}

TEST_F(l2_moe_init_routing_v3_test, Ascend950_drop_pad_x_dtype_invalid)
{
    const op::ScopedPlatformNpuArch platformGuard(NpuArch::DAV_3510);
    // DropPad模式下x仅支持FLOAT16/BF16/FLOAT32/INT8/HIFLOAT8，FLOAT4_E2M1非法
    auto x = TensorDesc({5, 8}, ACL_FLOAT4_E2M1, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto expertIdx = TensorDesc({5, 4}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 8);

    auto expandedXOut = TensorDesc({8, 5, 8}, ACL_FLOAT4_E2M1, ACL_FORMAT_ND);
    auto expandedRowIdxOut = TensorDesc({40}, ACL_INT32, ACL_FORMAT_ND);
    auto expertTokensCountOrCumsumOut = TensorDesc({8}, ACL_INT64, ACL_FORMAT_ND);
    auto expandedScaleOut = TensorDesc({40}, ACL_FLOAT, ACL_FORMAT_ND);
    std::vector<int64_t> activeExpertRangeArray = {0, 8};
    aclIntArray* activeExpertRange = aclCreateIntArray(activeExpertRangeArray.data(), activeExpertRangeArray.size());

    int64_t activeNum = 40;
    int64_t expertCapacity = 5;
    int64_t expertNum = 32;
    int64_t dropPadMode = 1;
    int64_t expertTokensNumType = 1;
    int64_t expertTokensNumFlag = false;
    int64_t quantMode = -1;
    int64_t rowIdxType = 0;

    auto ut = OP_API_UT(aclnnMoeInitRoutingV3,
                        INPUT(x, expertIdx, nullptr, nullptr, activeNum, expertCapacity, expertNum, dropPadMode,
                              expertTokensNumType, expertTokensNumFlag, quantMode, activeExpertRange, rowIdxType),
                        OUTPUT(expandedXOut, expandedRowIdxOut, expertTokensCountOrCumsumOut, expandedScaleOut));
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor);
    EXPECT_EQ(getWorkspaceResult, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_moe_init_routing_v3_test, Ascend950_drop_pad_x_dtype_valid_hifloat8)
{
    const op::ScopedPlatformNpuArch platformGuard(NpuArch::DAV_3510);
    // DropPad模式下HIFLOAT8输入为合法dtype
    auto x = TensorDesc({5, 8}, ACL_HIFLOAT8, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto expertIdx = TensorDesc({5, 4}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 8);

    auto expandedXOut = TensorDesc({8, 5, 8}, ACL_HIFLOAT8, ACL_FORMAT_ND);
    auto expandedRowIdxOut = TensorDesc({40}, ACL_INT32, ACL_FORMAT_ND);
    auto expertTokensCountOrCumsumOut = TensorDesc({8}, ACL_INT64, ACL_FORMAT_ND);
    auto expandedScaleOut = TensorDesc({40}, ACL_FLOAT, ACL_FORMAT_ND);
    std::vector<int64_t> activeExpertRangeArray = {0, 8};
    aclIntArray* activeExpertRange = aclCreateIntArray(activeExpertRangeArray.data(), activeExpertRangeArray.size());

    int64_t activeNum = 40;
    int64_t expertCapacity = 5;
    int64_t expertNum = 32;
    int64_t dropPadMode = 1;
    int64_t expertTokensNumType = 1;
    int64_t expertTokensNumFlag = false;
    int64_t quantMode = -1;
    int64_t rowIdxType = 0;

    auto ut = OP_API_UT(aclnnMoeInitRoutingV3,
                        INPUT(x, expertIdx, nullptr, nullptr, activeNum, expertCapacity, expertNum, dropPadMode,
                              expertTokensNumType, expertTokensNumFlag, quantMode, activeExpertRange, rowIdxType),
                        OUTPUT(expandedXOut, expandedRowIdxOut, expertTokensCountOrCumsumOut, expandedScaleOut));
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor);
    EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
}

TEST(l2_moe_init_routing_v3_phase2_test, phase2_null_executor_path)
{
    // Cover phase2: L2_DFX_PHASE_2 + CommonOpExecutorRun
    aclnnStatus ret = aclnnMoeInitRoutingV3(nullptr, 0, nullptr, nullptr);
    EXPECT_NE(ret, ACLNN_SUCCESS);
}

TEST_F(l2_moe_init_routing_v3_test, Ascend910B2_moe_init_routing_v3_flag_false_and_unquant_no_scale_out_nullptr)
{
    auto x = TensorDesc({5, 8}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto expertIdx = TensorDesc({5, 4}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 8);

    auto expandedXOut = TensorDesc({20, 8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto expandedRowIdxOut = TensorDesc({20}, ACL_INT32, ACL_FORMAT_ND);
    std::vector<int64_t> activeExpertRangeArray = {0, 8};
    aclIntArray* activeExpertRange = aclCreateIntArray(activeExpertRangeArray.data(), activeExpertRangeArray.size());

    int64_t activeNum = 20;
    int64_t expertCapacity = -1;
    int64_t expertNum = 32;
    int64_t dropPadMode = 0;
    int64_t expertTokensNumType = 1;
    int64_t expertTokensNumFlag = false;
    int64_t quantMode = -1;
    int64_t rowIdxType = 1;

    auto ut = OP_API_UT(aclnnMoeInitRoutingV3,
                        INPUT(x, expertIdx, nullptr, nullptr, activeNum, expertCapacity, expertNum, dropPadMode,
                              expertTokensNumType, expertTokensNumFlag, quantMode, activeExpertRange, rowIdxType),
                        OUTPUT(expandedXOut, expandedRowIdxOut, nullptr, nullptr));
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor);
    EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
}

TEST_F(l2_moe_init_routing_v3_test, Ascend910B2_moe_init_routing_v3_flag_true_count_out_nullptr)
{
    auto x = TensorDesc({5, 8}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto expertIdx = TensorDesc({5, 4}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 8);

    auto expandedXOut = TensorDesc({20, 8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto expandedRowIdxOut = TensorDesc({20}, ACL_INT32, ACL_FORMAT_ND);
    std::vector<int64_t> activeExpertRangeArray = {0, 8};
    aclIntArray* activeExpertRange = aclCreateIntArray(activeExpertRangeArray.data(), activeExpertRangeArray.size());

    int64_t activeNum = 20;
    int64_t expertCapacity = -1;
    int64_t expertNum = 32;
    int64_t dropPadMode = 0;
    int64_t expertTokensNumType = 1;
    int64_t expertTokensNumFlag = true;
    int64_t quantMode = -1;
    int64_t rowIdxType = 1;

    auto ut = OP_API_UT(aclnnMoeInitRoutingV3,
                        INPUT(x, expertIdx, nullptr, nullptr, activeNum, expertCapacity, expertNum, dropPadMode,
                              expertTokensNumType, expertTokensNumFlag, quantMode, activeExpertRange, rowIdxType),
                        OUTPUT(expandedXOut, expandedRowIdxOut, nullptr, nullptr));
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor);
    EXPECT_EQ(getWorkspaceResult, ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_moe_init_routing_v3_test, Ascend910B2_moe_init_routing_v3_static_quant_scale_out_nullptr)
{
    auto x = TensorDesc({5, 8}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto expertIdx = TensorDesc({5, 4}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 8);
    auto scale = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto offset = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);

    auto expandedXOut = TensorDesc({20, 8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto expandedRowIdxOut = TensorDesc({20}, ACL_INT32, ACL_FORMAT_ND);
    std::vector<int64_t> activeExpertRangeArray = {0, 8};
    aclIntArray* activeExpertRange = aclCreateIntArray(activeExpertRangeArray.data(), activeExpertRangeArray.size());

    int64_t activeNum = 20;
    int64_t expertCapacity = -1;
    int64_t expertNum = 32;
    int64_t dropPadMode = 0;
    int64_t expertTokensNumType = 1;
    int64_t expertTokensNumFlag = false;
    int64_t quantMode = 0;
    int64_t rowIdxType = 1;

    auto ut = OP_API_UT(aclnnMoeInitRoutingV3,
                        INPUT(x, expertIdx, scale, offset, activeNum, expertCapacity, expertNum, dropPadMode,
                              expertTokensNumType, expertTokensNumFlag, quantMode, activeExpertRange, rowIdxType),
                        OUTPUT(expandedXOut, expandedRowIdxOut, nullptr, nullptr));
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor);
    EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
}

TEST_F(l2_moe_init_routing_v3_test, Ascend910B2_moe_init_routing_v3_dynamic_quant_scale_out_nullptr)
{
    auto x = TensorDesc({5, 8}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto expertIdx = TensorDesc({5, 4}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 8);

    auto expandedXOut = TensorDesc({20, 8}, ACL_INT8, ACL_FORMAT_ND);
    auto expandedRowIdxOut = TensorDesc({20}, ACL_INT32, ACL_FORMAT_ND);
    auto expertTokensCountOrCumsumOut = TensorDesc({8}, ACL_INT64, ACL_FORMAT_ND);
    std::vector<int64_t> activeExpertRangeArray = {0, 8};
    aclIntArray* activeExpertRange = aclCreateIntArray(activeExpertRangeArray.data(), activeExpertRangeArray.size());

    int64_t activeNum = 20;
    int64_t expertCapacity = -1;
    int64_t expertNum = 32;
    int64_t dropPadMode = 0;
    int64_t expertTokensNumType = 1;
    int64_t expertTokensNumFlag = false;
    int64_t quantMode = 1;
    int64_t rowIdxType = 1;

    auto ut = OP_API_UT(aclnnMoeInitRoutingV3,
                        INPUT(x, expertIdx, nullptr, nullptr, activeNum, expertCapacity, expertNum, dropPadMode,
                              expertTokensNumType, expertTokensNumFlag, quantMode, activeExpertRange, rowIdxType),
                        OUTPUT(expandedXOut, expandedRowIdxOut, expertTokensCountOrCumsumOut, nullptr));
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor);
    EXPECT_EQ(getWorkspaceResult, ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_moe_init_routing_v3_test, Ascend910B2_moe_init_routing_v3_unquant_with_scale_scale_out_nullptr)
{
    auto x = TensorDesc({5, 8}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto expertIdx = TensorDesc({5, 4}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 8);
    auto scale = TensorDesc({5, 8}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);

    auto expandedXOut = TensorDesc({20, 8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto expandedRowIdxOut = TensorDesc({20}, ACL_INT32, ACL_FORMAT_ND);
    auto expertTokensCountOrCumsumOut = TensorDesc({8}, ACL_INT64, ACL_FORMAT_ND);
    std::vector<int64_t> activeExpertRangeArray = {0, 8};
    aclIntArray* activeExpertRange = aclCreateIntArray(activeExpertRangeArray.data(), activeExpertRangeArray.size());

    int64_t activeNum = 20;
    int64_t expertCapacity = -1;
    int64_t expertNum = 32;
    int64_t dropPadMode = 0;
    int64_t expertTokensNumType = 1;
    int64_t expertTokensNumFlag = true;
    int64_t quantMode = -1;
    int64_t rowIdxType = 1;

    auto ut = OP_API_UT(aclnnMoeInitRoutingV3,
                        INPUT(x, expertIdx, scale, nullptr, activeNum, expertCapacity, expertNum, dropPadMode,
                              expertTokensNumType, expertTokensNumFlag, quantMode, activeExpertRange, rowIdxType),
                        OUTPUT(expandedXOut, expandedRowIdxOut, expertTokensCountOrCumsumOut, nullptr));
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor);
    EXPECT_EQ(getWorkspaceResult, ACLNN_ERR_PARAM_NULLPTR);
}

// ------------------------------------ arch35(Regbase)场景 quantMode与dtype联合约束校验
// ------------------------------------

// 复现fuzz场景：x=BF16+quantMode=1要求expandedXOut为INT8，非法组合应在GWS阶段拦截，而非执行期报561000
TEST_F(l2_moe_init_routing_v3_test, Ascend950_quant_dtype_joint_constraint_invalid_expanded_x)
{
    const op::ScopedPlatformNpuArch platformGuard(NpuArch::DAV_3510);
    auto x = TensorDesc({5, 8}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto expertIdx = TensorDesc({5, 4}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 8);

    auto expandedXOut = TensorDesc({20, 8}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto expandedRowIdxOut = TensorDesc({20}, ACL_INT32, ACL_FORMAT_ND);
    auto expertTokensCountOrCumsumOut = TensorDesc({8}, ACL_INT64, ACL_FORMAT_ND);
    auto expandedScaleOut = TensorDesc({20}, ACL_FLOAT, ACL_FORMAT_ND);
    std::vector<int64_t> activeExpertRangeArray = {0, 8};
    aclIntArray* activeExpertRange = aclCreateIntArray(activeExpertRangeArray.data(), activeExpertRangeArray.size());

    int64_t activeNum = 20;
    int64_t expertCapacity = -1;
    int64_t expertNum = 32;
    int64_t dropPadMode = 0;
    int64_t expertTokensNumType = 1;
    int64_t expertTokensNumFlag = true;
    int64_t quantMode = 1;
    int64_t rowIdxType = 1;

    auto ut = OP_API_UT(aclnnMoeInitRoutingV3,
                        INPUT(x, expertIdx, nullptr, nullptr, activeNum, expertCapacity, expertNum, dropPadMode,
                              expertTokensNumType, expertTokensNumFlag, quantMode, activeExpertRange, rowIdxType),
                        OUTPUT(expandedXOut, expandedRowIdxOut, expertTokensCountOrCumsumOut, expandedScaleOut));
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor);
    EXPECT_EQ(getWorkspaceResult, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_moe_init_routing_v3_test, Ascend950_quant_mode_invalid_value)
{
    const op::ScopedPlatformNpuArch platformGuard(NpuArch::DAV_3510);
    auto x = TensorDesc({5, 8}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto expertIdx = TensorDesc({5, 4}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 8);

    auto expandedXOut = TensorDesc({20, 8}, ACL_INT8, ACL_FORMAT_ND);
    auto expandedRowIdxOut = TensorDesc({20}, ACL_INT32, ACL_FORMAT_ND);
    auto expertTokensCountOrCumsumOut = TensorDesc({8}, ACL_INT64, ACL_FORMAT_ND);
    auto expandedScaleOut = TensorDesc({20}, ACL_FLOAT, ACL_FORMAT_ND);
    std::vector<int64_t> activeExpertRangeArray = {0, 8};
    aclIntArray* activeExpertRange = aclCreateIntArray(activeExpertRangeArray.data(), activeExpertRangeArray.size());

    int64_t activeNum = 20;
    int64_t expertCapacity = -1;
    int64_t expertNum = 32;
    int64_t dropPadMode = 0;
    int64_t expertTokensNumType = 1;
    int64_t expertTokensNumFlag = true;
    int64_t quantMode = 33;
    int64_t rowIdxType = 1;

    auto ut = OP_API_UT(aclnnMoeInitRoutingV3,
                        INPUT(x, expertIdx, nullptr, nullptr, activeNum, expertCapacity, expertNum, dropPadMode,
                              expertTokensNumType, expertTokensNumFlag, quantMode, activeExpertRange, rowIdxType),
                        OUTPUT(expandedXOut, expandedRowIdxOut, expertTokensCountOrCumsumOut, expandedScaleOut));
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor);
    EXPECT_EQ(getWorkspaceResult, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_moe_init_routing_v3_test, Ascend950_drop_pad_quant_mode_must_unquant)
{
    const op::ScopedPlatformNpuArch platformGuard(NpuArch::DAV_3510);
    auto x = TensorDesc({5, 8}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto expertIdx = TensorDesc({5, 4}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 8);

    auto expandedXOut = TensorDesc({32, 1, 8}, ACL_BF16, ACL_FORMAT_ND);
    auto expandedRowIdxOut = TensorDesc({20}, ACL_INT32, ACL_FORMAT_ND);
    auto expertTokensCountOrCumsumOut = TensorDesc({8}, ACL_INT64, ACL_FORMAT_ND);
    auto expandedScaleOut = TensorDesc({32}, ACL_FLOAT, ACL_FORMAT_ND);
    std::vector<int64_t> activeExpertRangeArray = {0, 8};
    aclIntArray* activeExpertRange = aclCreateIntArray(activeExpertRangeArray.data(), activeExpertRangeArray.size());

    int64_t activeNum = 20;
    int64_t expertCapacity = 1;
    int64_t expertNum = 32;
    int64_t dropPadMode = 1;
    int64_t expertTokensNumType = 1;
    int64_t expertTokensNumFlag = true;
    int64_t quantMode = 1;
    int64_t rowIdxType = 0;

    auto ut = OP_API_UT(aclnnMoeInitRoutingV3,
                        INPUT(x, expertIdx, nullptr, nullptr, activeNum, expertCapacity, expertNum, dropPadMode,
                              expertTokensNumType, expertTokensNumFlag, quantMode, activeExpertRange, rowIdxType),
                        OUTPUT(expandedXOut, expandedRowIdxOut, expertTokensCountOrCumsumOut, expandedScaleOut));
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor);
    EXPECT_EQ(getWorkspaceResult, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_moe_init_routing_v3_test, Ascend950_quant_dtype_joint_constraint_invalid_x)
{
    const op::ScopedPlatformNpuArch platformGuard(NpuArch::DAV_3510);
    // quantMode=2(MXFP8)下x仅支持FP16/BF16，FLOAT32非法
    auto x = TensorDesc({5, 8}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto expertIdx = TensorDesc({5, 4}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 8);

    auto expandedXOut = TensorDesc({20, 8}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND);
    auto expandedRowIdxOut = TensorDesc({20}, ACL_INT32, ACL_FORMAT_ND);
    auto expertTokensCountOrCumsumOut = TensorDesc({8}, ACL_INT64, ACL_FORMAT_ND);
    auto expandedScaleOut = TensorDesc({20, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    std::vector<int64_t> activeExpertRangeArray = {0, 8};
    aclIntArray* activeExpertRange = aclCreateIntArray(activeExpertRangeArray.data(), activeExpertRangeArray.size());

    int64_t activeNum = 20;
    int64_t expertCapacity = -1;
    int64_t expertNum = 32;
    int64_t dropPadMode = 0;
    int64_t expertTokensNumType = 1;
    int64_t expertTokensNumFlag = true;
    int64_t quantMode = 2;
    int64_t rowIdxType = 1;

    auto ut = OP_API_UT(aclnnMoeInitRoutingV3,
                        INPUT(x, expertIdx, nullptr, nullptr, activeNum, expertCapacity, expertNum, dropPadMode,
                              expertTokensNumType, expertTokensNumFlag, quantMode, activeExpertRange, rowIdxType),
                        OUTPUT(expandedXOut, expandedRowIdxOut, expertTokensCountOrCumsumOut, expandedScaleOut));
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor);
    EXPECT_EQ(getWorkspaceResult, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_moe_init_routing_v3_test, Ascend950_static_quant_scale_missing)
{
    const op::ScopedPlatformNpuArch platformGuard(NpuArch::DAV_3510);
    auto x = TensorDesc({5, 8}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto expertIdx = TensorDesc({5, 4}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 8);

    auto expandedXOut = TensorDesc({20, 8}, ACL_INT8, ACL_FORMAT_ND);
    auto expandedRowIdxOut = TensorDesc({20}, ACL_INT32, ACL_FORMAT_ND);
    auto expertTokensCountOrCumsumOut = TensorDesc({8}, ACL_INT64, ACL_FORMAT_ND);
    std::vector<int64_t> activeExpertRangeArray = {0, 8};
    aclIntArray* activeExpertRange = aclCreateIntArray(activeExpertRangeArray.data(), activeExpertRangeArray.size());

    int64_t activeNum = 20;
    int64_t expertCapacity = -1;
    int64_t expertNum = 32;
    int64_t dropPadMode = 0;
    int64_t expertTokensNumType = 1;
    int64_t expertTokensNumFlag = true;
    int64_t quantMode = 0;
    int64_t rowIdxType = 1;

    auto ut = OP_API_UT(aclnnMoeInitRoutingV3,
                        INPUT(x, expertIdx, nullptr, nullptr, activeNum, expertCapacity, expertNum, dropPadMode,
                              expertTokensNumType, expertTokensNumFlag, quantMode, activeExpertRange, rowIdxType),
                        OUTPUT(expandedXOut, expandedRowIdxOut, expertTokensCountOrCumsumOut, nullptr));
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor);
    EXPECT_EQ(getWorkspaceResult, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_moe_init_routing_v3_test, Ascend950_unquant_success)
{
    const op::ScopedPlatformNpuArch platformGuard(NpuArch::DAV_3510);
    auto x = TensorDesc({5, 8}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto expertIdx = TensorDesc({5, 4}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 8);

    auto expandedXOut = TensorDesc({20, 8}, ACL_BF16, ACL_FORMAT_ND);
    auto expandedRowIdxOut = TensorDesc({20}, ACL_INT32, ACL_FORMAT_ND);
    auto expertTokensCountOrCumsumOut = TensorDesc({8}, ACL_INT64, ACL_FORMAT_ND);
    auto expandedScaleOut = TensorDesc({20}, ACL_FLOAT, ACL_FORMAT_ND);
    std::vector<int64_t> activeExpertRangeArray = {0, 8};
    aclIntArray* activeExpertRange = aclCreateIntArray(activeExpertRangeArray.data(), activeExpertRangeArray.size());

    int64_t activeNum = 20;
    int64_t expertCapacity = -1;
    int64_t expertNum = 32;
    int64_t dropPadMode = 0;
    int64_t expertTokensNumType = 1;
    int64_t expertTokensNumFlag = true;
    int64_t quantMode = -1;
    int64_t rowIdxType = 1;

    auto ut = OP_API_UT(aclnnMoeInitRoutingV3,
                        INPUT(x, expertIdx, nullptr, nullptr, activeNum, expertCapacity, expertNum, dropPadMode,
                              expertTokensNumType, expertTokensNumFlag, quantMode, activeExpertRange, rowIdxType),
                        OUTPUT(expandedXOut, expandedRowIdxOut, expertTokensCountOrCumsumOut, expandedScaleOut));
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor);
    EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
}

TEST_F(l2_moe_init_routing_v3_test, Ascend950_mxfp8_quant_success)
{
    const op::ScopedPlatformNpuArch platformGuard(NpuArch::DAV_3510);
    auto x = TensorDesc({5, 8}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto expertIdx = TensorDesc({5, 4}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 8);

    auto expandedXOut = TensorDesc({20, 8}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND);
    auto expandedRowIdxOut = TensorDesc({20}, ACL_INT32, ACL_FORMAT_ND);
    auto expertTokensCountOrCumsumOut = TensorDesc({8}, ACL_INT64, ACL_FORMAT_ND);
    auto expandedScaleOut = TensorDesc({20, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    std::vector<int64_t> activeExpertRangeArray = {0, 8};
    aclIntArray* activeExpertRange = aclCreateIntArray(activeExpertRangeArray.data(), activeExpertRangeArray.size());

    int64_t activeNum = 20;
    int64_t expertCapacity = -1;
    int64_t expertNum = 32;
    int64_t dropPadMode = 0;
    int64_t expertTokensNumType = 1;
    int64_t expertTokensNumFlag = true;
    int64_t quantMode = 2;
    int64_t rowIdxType = 1;

    auto ut = OP_API_UT(aclnnMoeInitRoutingV3,
                        INPUT(x, expertIdx, nullptr, nullptr, activeNum, expertCapacity, expertNum, dropPadMode,
                              expertTokensNumType, expertTokensNumFlag, quantMode, activeExpertRange, rowIdxType),
                        OUTPUT(expandedXOut, expandedRowIdxOut, expertTokensCountOrCumsumOut, expandedScaleOut));
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor);
    EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
}

TEST_F(l2_moe_init_routing_v3_test, Ascend950_mxfp8_scale_out_dtype_invalid)
{
    const op::ScopedPlatformNpuArch platformGuard(NpuArch::DAV_3510);
    // quantMode=2(MXFP8)下expandedScaleOut应为FLOAT8_E8M0
    auto x = TensorDesc({5, 8}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto expertIdx = TensorDesc({5, 4}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 8);

    auto expandedXOut = TensorDesc({20, 8}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND);
    auto expandedRowIdxOut = TensorDesc({20}, ACL_INT32, ACL_FORMAT_ND);
    auto expertTokensCountOrCumsumOut = TensorDesc({8}, ACL_INT64, ACL_FORMAT_ND);
    auto expandedScaleOut = TensorDesc({20, 2}, ACL_FLOAT, ACL_FORMAT_ND);
    std::vector<int64_t> activeExpertRangeArray = {0, 8};
    aclIntArray* activeExpertRange = aclCreateIntArray(activeExpertRangeArray.data(), activeExpertRangeArray.size());

    int64_t activeNum = 20;
    int64_t expertCapacity = -1;
    int64_t expertNum = 32;
    int64_t dropPadMode = 0;
    int64_t expertTokensNumType = 1;
    int64_t expertTokensNumFlag = true;
    int64_t quantMode = 2;
    int64_t rowIdxType = 1;

    auto ut = OP_API_UT(aclnnMoeInitRoutingV3,
                        INPUT(x, expertIdx, nullptr, nullptr, activeNum, expertCapacity, expertNum, dropPadMode,
                              expertTokensNumType, expertTokensNumFlag, quantMode, activeExpertRange, rowIdxType),
                        OUTPUT(expandedXOut, expandedRowIdxOut, expertTokensCountOrCumsumOut, expandedScaleOut));
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor);
    EXPECT_EQ(getWorkspaceResult, ACLNN_ERR_PARAM_INVALID);
}

// 非 Regbase(910B)场景不受新增校验影响，同参数组合在GWS阶段不拦截
TEST_F(l2_moe_init_routing_v3_test, Ascend910B2_quant_dtype_joint_constraint_not_checked_on_non_regbase)
{
    auto x = TensorDesc({5, 8}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto expertIdx = TensorDesc({5, 4}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 8);

    auto expandedXOut = TensorDesc({20, 8}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto expandedRowIdxOut = TensorDesc({20}, ACL_INT32, ACL_FORMAT_ND);
    auto expertTokensCountOrCumsumOut = TensorDesc({8}, ACL_INT64, ACL_FORMAT_ND);
    auto expandedScaleOut = TensorDesc({20}, ACL_FLOAT, ACL_FORMAT_ND);
    std::vector<int64_t> activeExpertRangeArray = {0, 8};
    aclIntArray* activeExpertRange = aclCreateIntArray(activeExpertRangeArray.data(), activeExpertRangeArray.size());

    int64_t activeNum = 20;
    int64_t expertCapacity = -1;
    int64_t expertNum = 32;
    int64_t dropPadMode = 0;
    int64_t expertTokensNumType = 1;
    int64_t expertTokensNumFlag = true;
    int64_t quantMode = 1;
    int64_t rowIdxType = 1;

    auto ut = OP_API_UT(aclnnMoeInitRoutingV3,
                        INPUT(x, expertIdx, nullptr, nullptr, activeNum, expertCapacity, expertNum, dropPadMode,
                              expertTokensNumType, expertTokensNumFlag, quantMode, activeExpertRange, rowIdxType),
                        OUTPUT(expandedXOut, expandedRowIdxOut, expertTokensCountOrCumsumOut, expandedScaleOut));
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    // 非regbase场景不做quantMode与dtype组合校验（仅arch35 regbase场景校验），GWS正常返回
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor);
    EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
}
