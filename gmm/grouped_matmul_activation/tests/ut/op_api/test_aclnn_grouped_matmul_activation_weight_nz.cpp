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
#include <limits>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "../../../op_api/aclnn_grouped_matmul_activation_weight_nz.h"
#include "op_api_ut_common/tensor_desc.h"
#include "gmm_csv_acl_parse_utils.h"
#include "opdev/platform.h"

namespace {
using ops::ut::BuildAclTensorDescFromSpec;

constexpr size_t SINGLE_TENSOR_SIZE = 1UL;
constexpr int64_t MX_DEQUANT_MODE = 2L;
constexpr int64_t FLOAT_DEQUANT_DTYPE = 0L;
constexpr char SWIGLU_ACT_TYPE[] = "swiglu";
constexpr int64_t SWIGLU_MODE_NO_CLAMP = 0L;
constexpr int64_t SWIGLU_MODE_FRONT_BACK_HALF = 2L;
constexpr double CLAMP_LIMIT = 7.0;
constexpr double GLU_ALPHA = 1.702;
constexpr double GLU_BIAS = 1.0;

class grouped_matmul_activation_weight_nz_opapi : public testing::Test {
protected:
    void SetUp() override
    {
        previousSocVersion_ = op::GetCurrentPlatformInfo().GetSocVersion();
        op::SetPlatformSocVersion(op::SocVersion::ASCEND950);
    }

    void TearDown() override
    {
        op::SetPlatformSocVersion(previousSocVersion_);
    }

private:
    op::SocVersion previousSocVersion_ = op::SocVersion::ASCEND910B;
};

TEST_F(grouped_matmul_activation_weight_nz_opapi, a4w4_bf16_output_uses_activation_ir)
{
    auto x = BuildAclTensorDescFromSpec("32:128", "FLOAT4_E2M1", "ND").ToAclType();
    auto xScale = BuildAclTensorDescFromSpec("32:2:2", "FLOAT8_E8M0", "ND").ToAclType();
    auto groupList = BuildAclTensorDescFromSpec("1", "INT64", "ND").ToAclType();
    auto weightTensor =
        BuildAclTensorDescFromSpec("1:128:128#16384:128:1#1:2:8:16:64", "FLOAT4_E2M1", "FRACTAL_NZ").ToAclType();
    auto weightScaleTensor = BuildAclTensorDescFromSpec("1:2:128:2", "FLOAT8_E8M0", "ND").ToAclType();
    auto y = BuildAclTensorDescFromSpec("32:64", "BF16", "ND").ToAclType();

    const aclTensor* weightElements[] = {weightTensor.get()};
    std::unique_ptr<aclTensorList, decltype(&aclDestroyTensorList)> weight(
        aclCreateTensorList(weightElements, SINGLE_TENSOR_SIZE), aclDestroyTensorList);
    ASSERT_NE(weight.get(), nullptr);
    (void)weightTensor.release();
    const aclTensor* weightScaleElements[] = {weightScaleTensor.get()};
    std::unique_ptr<aclTensorList, decltype(&aclDestroyTensorList)> weightScale(
        aclCreateTensorList(weightScaleElements, SINGLE_TENSOR_SIZE), aclDestroyTensorList);
    ASSERT_NE(weightScale.get(), nullptr);
    (void)weightScaleTensor.release();

    const std::vector<std::pair<double, aclnnStatus>> clampCases = {
        {CLAMP_LIMIT, ACLNN_SUCCESS},
        {static_cast<double>(std::numeric_limits<float>::denorm_min()), ACLNN_SUCCESS},
        {1e-50, ACLNN_ERR_PARAM_INVALID},
        {0.0, ACLNN_ERR_PARAM_INVALID},
        {-1.0, ACLNN_ERR_PARAM_INVALID},
        {1e100, ACLNN_ERR_PARAM_INVALID},
        {std::numeric_limits<double>::infinity(), ACLNN_ERR_PARAM_INVALID}};
    for (const auto& clampCase : clampCases) {
        SCOPED_TRACE(clampCase.first);
        uint64_t workspaceSize = 0UL;
        aclOpExecutor* executor = nullptr;
        const aclnnStatus ret = aclnnGroupedMatmulActivationWeightNzGetWorkspaceSize(
            x.get(), xScale.get(), groupList.get(), weight.get(), weightScale.get(), nullptr, MX_DEQUANT_MODE,
            FLOAT_DEQUANT_DTYPE, SWIGLU_ACT_TYPE, 0L, nullptr, SWIGLU_MODE_FRONT_BACK_HALF, clampCase.first, GLU_ALPHA,
            GLU_BIAS, y.get(), &workspaceSize, &executor);
        EXPECT_EQ(ret, clampCase.second);
        if (executor != nullptr) {
            (void)aclDestroyAclOpExecutor(executor);
        }
    }
}

TEST_F(grouped_matmul_activation_weight_nz_opapi, a4w4_bf16_output_rejects_no_clamp_swiglu)
{
    auto x = BuildAclTensorDescFromSpec("32:128", "FLOAT4_E2M1", "ND").ToAclType();
    auto xScale = BuildAclTensorDescFromSpec("32:2:2", "FLOAT8_E8M0", "ND").ToAclType();
    auto groupList = BuildAclTensorDescFromSpec("1", "INT64", "ND").ToAclType();
    auto weightTensor =
        BuildAclTensorDescFromSpec("1:128:128#16384:128:1#1:2:8:16:64", "FLOAT4_E2M1", "FRACTAL_NZ").ToAclType();
    auto weightScaleTensor = BuildAclTensorDescFromSpec("1:2:128:2", "FLOAT8_E8M0", "ND").ToAclType();
    auto y = BuildAclTensorDescFromSpec("32:64", "BF16", "ND").ToAclType();

    const aclTensor* weightElements[] = {weightTensor.get()};
    std::unique_ptr<aclTensorList, decltype(&aclDestroyTensorList)> weight(
        aclCreateTensorList(weightElements, SINGLE_TENSOR_SIZE), aclDestroyTensorList);
    ASSERT_NE(weight.get(), nullptr);
    (void)weightTensor.release();
    const aclTensor* weightScaleElements[] = {weightScaleTensor.get()};
    std::unique_ptr<aclTensorList, decltype(&aclDestroyTensorList)> weightScale(
        aclCreateTensorList(weightScaleElements, SINGLE_TENSOR_SIZE), aclDestroyTensorList);
    ASSERT_NE(weightScale.get(), nullptr);
    (void)weightScaleTensor.release();

    uint64_t workspaceSize = 0UL;
    aclOpExecutor* executor = nullptr;
    const aclnnStatus ret = aclnnGroupedMatmulActivationWeightNzGetWorkspaceSize(
        x.get(), xScale.get(), groupList.get(), weight.get(), weightScale.get(), nullptr, MX_DEQUANT_MODE,
        FLOAT_DEQUANT_DTYPE, SWIGLU_ACT_TYPE, 0L, nullptr, SWIGLU_MODE_NO_CLAMP, 0.0, 0.0, 0.0, y.get(), &workspaceSize,
        &executor);
    EXPECT_EQ(ret, ACLNN_ERR_PARAM_INVALID);
    if (executor != nullptr) {
        (void)aclDestroyAclOpExecutor(executor);
    }
}

TEST_F(grouped_matmul_activation_weight_nz_opapi, invalid_params_and_phase2_checks)
{
    auto x = BuildAclTensorDescFromSpec("32:128", "FLOAT4_E2M1", "ND").ToAclType();
    auto xScale = BuildAclTensorDescFromSpec("32:2:2", "FLOAT8_E8M0", "ND").ToAclType();
    auto groupList = BuildAclTensorDescFromSpec("1", "INT64", "ND").ToAclType();
    auto weightTensor =
        BuildAclTensorDescFromSpec("1:128:128#16384:128:1#1:2:8:16:64", "FLOAT4_E2M1", "FRACTAL_NZ").ToAclType();
    auto weightScaleTensor = BuildAclTensorDescFromSpec("1:2:128:2", "FLOAT8_E8M0", "ND").ToAclType();
    auto y = BuildAclTensorDescFromSpec("32:64", "BF16", "ND").ToAclType();

    const aclTensor* weightElements[] = {weightTensor.get()};
    std::unique_ptr<aclTensorList, decltype(&aclDestroyTensorList)> weight(
        aclCreateTensorList(weightElements, SINGLE_TENSOR_SIZE), aclDestroyTensorList);
    ASSERT_NE(weight.get(), nullptr);
    (void)weightTensor.release();
    const aclTensor* weightScaleElements[] = {weightScaleTensor.get()};
    std::unique_ptr<aclTensorList, decltype(&aclDestroyTensorList)> weightScale(
        aclCreateTensorList(weightScaleElements, SINGLE_TENSOR_SIZE), aclDestroyTensorList);
    ASSERT_NE(weightScale.get(), nullptr);
    (void)weightScaleTensor.release();

    uint64_t workspaceSize = 0UL;
    aclOpExecutor* executor = nullptr;

    // Null workspaceSize / executor
    EXPECT_EQ(aclnnGroupedMatmulActivationWeightNzGetWorkspaceSize(
                  x.get(), xScale.get(), groupList.get(), weight.get(), weightScale.get(), nullptr, MX_DEQUANT_MODE,
                  FLOAT_DEQUANT_DTYPE, SWIGLU_ACT_TYPE, 0L, nullptr, SWIGLU_MODE_FRONT_BACK_HALF, CLAMP_LIMIT,
                  GLU_ALPHA, GLU_BIAS, y.get(), nullptr, &executor),
              ACLNN_ERR_PARAM_NULLPTR);

    // Null required tensor
    EXPECT_EQ(aclnnGroupedMatmulActivationWeightNzGetWorkspaceSize(
                  nullptr, xScale.get(), groupList.get(), weight.get(), weightScale.get(), nullptr, MX_DEQUANT_MODE,
                  FLOAT_DEQUANT_DTYPE, SWIGLU_ACT_TYPE, 0L, nullptr, SWIGLU_MODE_FRONT_BACK_HALF, CLAMP_LIMIT,
                  GLU_ALPHA, GLU_BIAS, y.get(), &workspaceSize, &executor),
              ACLNN_ERR_PARAM_NULLPTR);

    auto xLarge = BuildAclTensorDescFromSpec("2147483648:128", "FLOAT4_E2M1", "ND").ToAclType();
    auto xScaleLarge = BuildAclTensorDescFromSpec("2147483648:2:2", "FLOAT8_E8M0", "ND").ToAclType();
    auto yLarge = BuildAclTensorDescFromSpec("2147483648:64", "BF16", "ND").ToAclType();
    EXPECT_EQ(aclnnGroupedMatmulActivationWeightNzGetWorkspaceSize(
                  xLarge.get(), xScaleLarge.get(), groupList.get(), weight.get(), weightScale.get(), nullptr,
                  MX_DEQUANT_MODE, FLOAT_DEQUANT_DTYPE, SWIGLU_ACT_TYPE, 0L, nullptr, SWIGLU_MODE_FRONT_BACK_HALF,
                  CLAMP_LIMIT, GLU_ALPHA, GLU_BIAS, yLarge.get(), &workspaceSize, &executor),
              ACLNN_ERR_PARAM_INVALID);

    // Unsupported x dtype
    auto xBadDtype = BuildAclTensorDescFromSpec("32:128", "FLOAT8_E4M3FN", "ND").ToAclType();
    EXPECT_EQ(aclnnGroupedMatmulActivationWeightNzGetWorkspaceSize(
                  xBadDtype.get(), xScale.get(), groupList.get(), weight.get(), weightScale.get(), nullptr,
                  MX_DEQUANT_MODE, FLOAT_DEQUANT_DTYPE, SWIGLU_ACT_TYPE, 0L, nullptr, SWIGLU_MODE_FRONT_BACK_HALF,
                  CLAMP_LIMIT, GLU_ALPHA, GLU_BIAS, y.get(), &workspaceSize, &executor),
              ACLNN_ERR_PARAM_INVALID);

    // Keep one element like the valid (E) input and vary only the rank.
    const std::vector<std::vector<int64_t>> invalidGroupListShapes = {{}, {1, 1}, {1, 1, 1}};
    for (const auto& shape : invalidGroupListShapes) {
        SCOPED_TRACE(shape.size());
        auto invalidGroupList = TensorDesc(shape, ACL_INT64, ACL_FORMAT_ND).ToAclType();
        ASSERT_NE(invalidGroupList.get(), nullptr);
        EXPECT_EQ(aclnnGroupedMatmulActivationWeightNzGetWorkspaceSize(
                      x.get(), xScale.get(), invalidGroupList.get(), weight.get(), weightScale.get(), nullptr,
                      MX_DEQUANT_MODE, FLOAT_DEQUANT_DTYPE, SWIGLU_ACT_TYPE, 0L, nullptr, SWIGLU_MODE_FRONT_BACK_HALF,
                      CLAMP_LIMIT, GLU_ALPHA, GLU_BIAS, y.get(), &workspaceSize, &executor),
                  ACLNN_ERR_PARAM_INVALID);
        ASSERT_EQ(executor, nullptr);
    }

    // Unsupported dequantMode / actType
    EXPECT_EQ(aclnnGroupedMatmulActivationWeightNzGetWorkspaceSize(
                  x.get(), xScale.get(), groupList.get(), weight.get(), weightScale.get(), nullptr, 0L,
                  FLOAT_DEQUANT_DTYPE, SWIGLU_ACT_TYPE, 0L, nullptr, SWIGLU_MODE_FRONT_BACK_HALF, CLAMP_LIMIT,
                  GLU_ALPHA, GLU_BIAS, y.get(), &workspaceSize, &executor),
              ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(aclnnGroupedMatmulActivationWeightNzGetWorkspaceSize(
                  x.get(), xScale.get(), groupList.get(), weight.get(), weightScale.get(), nullptr, MX_DEQUANT_MODE,
                  FLOAT_DEQUANT_DTYPE, "gelu", 0L, nullptr, SWIGLU_MODE_FRONT_BACK_HALF, CLAMP_LIMIT, GLU_ALPHA,
                  GLU_BIAS, y.get(), &workspaceSize, &executor),
              ACLNN_ERR_PARAM_INVALID);

    // Phase 2 null executor check
    EXPECT_EQ(aclnnGroupedMatmulActivationWeightNz(nullptr, 0UL, nullptr, nullptr), ACLNN_ERR_PARAM_NULLPTR);
    // Phase 2 valid call
    EXPECT_EQ(aclnnGroupedMatmulActivationWeightNzGetWorkspaceSize(
                  x.get(), xScale.get(), groupList.get(), weight.get(), weightScale.get(), nullptr, MX_DEQUANT_MODE,
                  FLOAT_DEQUANT_DTYPE, SWIGLU_ACT_TYPE, 0L, nullptr, SWIGLU_MODE_FRONT_BACK_HALF, CLAMP_LIMIT,
                  GLU_ALPHA, GLU_BIAS, y.get(), &workspaceSize, &executor),
              ACLNN_SUCCESS);
    ASSERT_NE(executor, nullptr);
    EXPECT_EQ(aclnnGroupedMatmulActivationWeightNz(nullptr, 0UL, executor, nullptr), ACLNN_SUCCESS);
}
} // namespace
