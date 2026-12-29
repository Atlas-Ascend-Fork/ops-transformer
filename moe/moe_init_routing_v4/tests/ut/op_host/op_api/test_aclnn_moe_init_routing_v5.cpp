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
#include "gtest/gtest.h"
#include "../../../../op_host/op_api/aclnn_moe_init_routing_v5.h"
#include "opdev/platform.h"
#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/op_api_ut.h"

TEST(AclnnMoeInitRoutingV5, scale_alg_validation)
{
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    auto callV5 = [&](int64_t quantMode, int64_t scaleAlg) {
        return aclnnMoeInitRoutingV5GetWorkspaceSize(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, -1, -1, 0, 0,
                                                     false, quantMode, nullptr, 0, scaleAlg, nullptr, nullptr, nullptr,
                                                     nullptr, nullptr, &workspaceSize, &executor);
    };
    EXPECT_EQ(callV5(10, -1), ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(callV5(10, 2), ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(callV5(-1, 1), ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(callV5(10, 1), ACLNN_ERR_PARAM_NULLPTR);
    EXPECT_EQ(callV5(10, 0), ACLNN_ERR_PARAM_NULLPTR);
}

namespace {
struct Hif4UtTensorParam {
    aclDataType xDtype;
    aclDataType expandedXDtype;
    int64_t quantMode;
};

// HIF4 门禁用例：非 Ascend960 平台、或 quantMode 与 expandedX dtype 不匹配时，均应在 aclnn 层报错
aclnnStatus RunHif4GateCase(const Hif4UtTensorParam& param)
{
    auto x = TensorDesc({2, 128}, param.xDtype, ACL_FORMAT_ND).ValueRange(-4, 4);
    auto expertIdx = TensorDesc({2, 2}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 8);
    auto expandedXOut = TensorDesc({4, 128}, param.expandedXDtype, ACL_FORMAT_ND);
    auto expandedRowIdxOut = TensorDesc({4}, ACL_INT32, ACL_FORMAT_ND);
    auto expertTokensCountOrCumsumOut = TensorDesc({8}, ACL_INT64, ACL_FORMAT_ND);
    auto expandedScaleOut = TensorDesc({4, 2}, ACL_FLOAT, ACL_FORMAT_ND);
    std::vector<int64_t> activeExpertRangeArray = {0, 8};
    aclIntArray* activeExpertRange = aclCreateIntArray(activeExpertRangeArray.data(), activeExpertRangeArray.size());

    int64_t expertCapacity = -1;
    int64_t expertNum = 8;
    int64_t dropPadMode = 0;
    int64_t expertTokensNumType = 1;
    int64_t expertTokensNumFlag = true;
    int64_t quantMode = param.quantMode;
    int64_t rowIdxType = 0;
    int64_t scaleAlg = 0;

    auto ut =
        OP_API_UT(aclnnMoeInitRoutingV5,
                  INPUT(x, expertIdx, nullptr, nullptr, nullptr, nullptr, expertCapacity, expertNum, dropPadMode,
                        expertTokensNumType, expertTokensNumFlag, quantMode, activeExpertRange, rowIdxType, scaleAlg),
                  OUTPUT(expandedXOut, expandedRowIdxOut, expertTokensCountOrCumsumOut, expandedScaleOut, nullptr));
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    return ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor);
}

} // namespace

// UT 使用 tests/ut/framework_normal/op_api/stub 的平台桩件（默认 SocVersion=ASCEND910B），
// 通过 op::SetPlatformNpuArch 显式指定平台，用例与真实机器型号无关。
class Hif4GateFixture : public testing::Test {
protected:
    void TearDown() override
    {
        op::SetPlatformSocVersion(op::SocVersion::ASCEND910B);
    }
};

// 非 Ascend960 平台：quant_mode=10 被平台门禁拦截
// 注：ACL_HIFLOAT4 枚举需要较新版本的 CANN acl 头，此处以 BF16 输出构造非法组合，
// HiFloat4 输出的正向用例由 ST 覆盖。
TEST_F(Hif4GateFixture, hif4_rejected_on_non_ascend960)
{
    op::SetPlatformNpuArch(NpuArch::DAV_2201);
    EXPECT_EQ(RunHif4GateCase({ACL_BF16, ACL_BF16, 10}), ACLNN_ERR_PARAM_INVALID);
}

// Ascend960 平台：quant_mode=10 但 expanded_x 不是 HiFloat4，被 dtype 一致性校验拦截
TEST_F(Hif4GateFixture, hif4_quant_mode_requires_hifloat4_output)
{
    op::SetPlatformNpuArch(NpuArch::DAV_9201);
    EXPECT_EQ(RunHif4GateCase({ACL_BF16, ACL_BF16, 10}), ACLNN_ERR_PARAM_INVALID);
}

// 以下为quantMode与dtype联合校验用例（对齐aclnnMoeInitRoutingV3/V4的校验体系）
namespace {
// 构造V5调用（DAV_3510平台）并返回GWS结果；inDtypes/outDtypes按V5签名顺序排列
aclnnStatus RunV5JointConstraintCase(const std::vector<aclDataType>& outDtypes, int64_t quantMode,
                                     int64_t dropPadMode = 0)
{
    auto x = TensorDesc({5, 8}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto expertIdx = TensorDesc({5, 4}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 8);
    auto expandedXOut = TensorDesc({20, 8}, outDtypes[0], ACL_FORMAT_ND);
    auto expandedRowIdxOut = TensorDesc({20}, outDtypes[1], ACL_FORMAT_ND);
    auto expertTokensCountOrCumsumOut = TensorDesc({8}, outDtypes[2], ACL_FORMAT_ND);
    auto expandedScaleOut = TensorDesc({20}, outDtypes[3], ACL_FORMAT_ND);
    std::vector<int64_t> activeExpertRangeArray = {0, 8};
    aclIntArray* activeExpertRange = aclCreateIntArray(activeExpertRangeArray.data(), activeExpertRangeArray.size());

    int64_t expertCapacity = -1;
    int64_t expertNum = 32;
    int64_t expertTokensNumType = 1;
    int64_t expertTokensNumFlag = true;
    int64_t rowIdxType = 1;
    int64_t scaleAlg = 0;

    auto ut =
        OP_API_UT(aclnnMoeInitRoutingV5,
                  INPUT(x, expertIdx, nullptr, nullptr, nullptr, nullptr, expertCapacity, expertNum, dropPadMode,
                        expertTokensNumType, expertTokensNumFlag, quantMode, activeExpertRange, rowIdxType, scaleAlg),
                  OUTPUT(expandedXOut, expandedRowIdxOut, expertTokensCountOrCumsumOut, expandedScaleOut, nullptr));
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    return ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor);
}
} // namespace

// quantMode=9(MXFP4)下x仅支持FP16/BF16，FLOAT32非法
TEST(AclnnMoeInitRoutingV5, quant_dtype_joint_constraint_invalid_x)
{
    op::SetPlatformNpuArch(NpuArch::DAV_3510);
    auto x = TensorDesc({5, 8}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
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
    int64_t scaleAlg = 0;
    auto ut =
        OP_API_UT(aclnnMoeInitRoutingV5,
                  INPUT(x, expertIdx, nullptr, nullptr, nullptr, nullptr, expertCapacity, expertNum, dropPadMode,
                        expertTokensNumType, expertTokensNumFlag, quantMode, activeExpertRange, rowIdxType, scaleAlg),
                  OUTPUT(expandedXOut, expandedRowIdxOut, expertTokensCountOrCumsumOut, expandedScaleOut, nullptr));
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor);
    EXPECT_EQ(getWorkspaceResult, ACLNN_ERR_PARAM_INVALID);
}

// quantMode=9(MXFP4)下expanded_x应为FLOAT4_E2M1，FLOAT16非法
TEST(AclnnMoeInitRoutingV5, quant_dtype_joint_constraint_invalid_expanded_x)
{
    op::SetPlatformNpuArch(NpuArch::DAV_3510);
    aclnnStatus ret = RunV5JointConstraintCase({ACL_FLOAT16, ACL_INT32, ACL_INT64, ACL_FLOAT8_E8M0}, 9);
    EXPECT_EQ(ret, ACLNN_ERR_PARAM_INVALID);
}

// DropPad模式下x仅支持FLOAT16/BF16/FLOAT32/INT8/HIFLOAT8，FLOAT4_E2M1非法
TEST(AclnnMoeInitRoutingV5, drop_pad_x_dtype_invalid)
{
    op::SetPlatformNpuArch(NpuArch::DAV_3510);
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
    int64_t scaleAlg = 0;
    auto ut =
        OP_API_UT(aclnnMoeInitRoutingV5,
                  INPUT(x, expertIdx, nullptr, nullptr, nullptr, nullptr, expertCapacity, expertNum, dropPadMode,
                        expertTokensNumType, expertTokensNumFlag, quantMode, activeExpertRange, rowIdxType, scaleAlg),
                  OUTPUT(expandedXOut, expandedRowIdxOut, expertTokensCountOrCumsumOut, expandedScaleOut, nullptr));
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor);
    EXPECT_EQ(getWorkspaceResult, ACLNN_ERR_PARAM_INVALID);
}

// quantMode取值非法（18不在支持列表）
TEST(AclnnMoeInitRoutingV5, quant_mode_invalid_value)
{
    op::SetPlatformNpuArch(NpuArch::DAV_3510);
    aclnnStatus ret = RunV5JointConstraintCase({ACL_FLOAT16, ACL_INT32, ACL_INT64, ACL_FLOAT}, 18);
    EXPECT_EQ(ret, ACLNN_ERR_PARAM_INVALID);
}

// DropPad模式下quantMode必须为-1
TEST(AclnnMoeInitRoutingV5, drop_pad_quant_mode_must_unquant)
{
    op::SetPlatformNpuArch(NpuArch::DAV_3510);
    aclnnStatus ret = RunV5JointConstraintCase({ACL_FLOAT16, ACL_INT32, ACL_INT64, ACL_FLOAT}, 2, 1);
    EXPECT_EQ(ret, ACLNN_ERR_PARAM_INVALID);
}

// MXFP4全链路合法组合
TEST(AclnnMoeInitRoutingV5, quant_dtype_joint_constraint_mxfp4_valid)
{
    op::SetPlatformNpuArch(NpuArch::DAV_3510);
    aclnnStatus ret = RunV5JointConstraintCase({ACL_FLOAT4_E2M1, ACL_INT32, ACL_INT64, ACL_FLOAT8_E8M0}, 9);
    EXPECT_EQ(ret, ACLNN_SUCCESS);
}

namespace {
// 构造V5调用（DAV_3510平台）并返回GWS结果：quantMode=0时传入静态量化所需的scale/offset；
// isScaleOutNull为true时expandedScaleOut传nullptr，否则传入dtype为scaleOutDtype的[0]空Tensor
aclnnStatus RunV5ScaleOutCase(aclDataType xDtype, int64_t quantMode, bool isScaleOutNull, aclDataType scaleOutDtype)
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
    int64_t scaleAlg = 0;
    auto ut =
        OP_API_UT(aclnnMoeInitRoutingV5,
                  INPUT(x, expertIdx, scaleIn, offsetIn, nullptr, nullptr, expertCapacity, expertNum, dropPadMode,
                        expertTokensNumType, expertTokensNumFlag, quantMode, activeExpertRange, rowIdxType, scaleAlg),
                  OUTPUT(expandedXOut, expandedRowIdxOut, expertTokensCountOrCumsumOut, expandedScaleOut, nullptr));
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    return ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor);
}
} // namespace

// 不产出scale的场景（非量化且不传scale）允许expandedScaleOut为nullptr；
// 传空Tensor时dtype须与算子原型一致：x为FP8/FP4时为FLOAT8_E8M0，其余为FLOAT32
TEST(AclnnMoeInitRoutingV5, unquant_no_scale_expanded_scale_nullptr_or_empty_dtype)
{
    const op::ScopedPlatformNpuArch platformGuard(NpuArch::DAV_3510);
    for (auto xDtype : {ACL_FLOAT4_E2M1, ACL_FLOAT8_E4M3FN, ACL_FLOAT8_E5M2}) {
        EXPECT_EQ(RunV5ScaleOutCase(xDtype, -1, true, ACL_FLOAT), ACLNN_SUCCESS);
        EXPECT_EQ(RunV5ScaleOutCase(xDtype, -1, false, ACL_FLOAT8_E8M0), ACLNN_SUCCESS);
        EXPECT_EQ(RunV5ScaleOutCase(xDtype, -1, false, ACL_FLOAT), ACLNN_ERR_PARAM_INVALID);
    }
    EXPECT_EQ(RunV5ScaleOutCase(ACL_FLOAT16, -1, true, ACL_FLOAT), ACLNN_SUCCESS);
    EXPECT_EQ(RunV5ScaleOutCase(ACL_FLOAT16, -1, false, ACL_FLOAT), ACLNN_SUCCESS);
    EXPECT_EQ(RunV5ScaleOutCase(ACL_FLOAT16, -1, false, ACL_FLOAT8_E8M0), ACLNN_ERR_PARAM_INVALID);
}

// 静态量化（quantMode=0）不产出scale：expandedScaleOut允许nullptr或FLOAT32空Tensor
TEST(AclnnMoeInitRoutingV5, static_quant_expanded_scale_nullptr_or_float_empty_valid)
{
    const op::ScopedPlatformNpuArch platformGuard(NpuArch::DAV_3510);
    EXPECT_EQ(RunV5ScaleOutCase(ACL_FLOAT16, 0, true, ACL_FLOAT), ACLNN_SUCCESS);
    EXPECT_EQ(RunV5ScaleOutCase(ACL_FLOAT16, 0, false, ACL_FLOAT), ACLNN_SUCCESS);
}

// scale有产出的场景（quantMode=9 MXFP4）expandedScaleOut不可传nullptr
TEST(AclnnMoeInitRoutingV5, expanded_scale_nullptr_rejected_when_scale_produced)
{
    const op::ScopedPlatformNpuArch platformGuard(NpuArch::DAV_3510);
    EXPECT_EQ(RunV5ScaleOutCase(ACL_FLOAT16, 9, true, ACL_FLOAT8_E8M0), ACLNN_ERR_PARAM_NULLPTR);
}
