/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN " AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <array>
#include <limits>
#include <string>
#include <type_traits>
#include <vector>
#include <gtest/gtest.h>
#include "op_api_ut_common/array_desc.h"
#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/tensor_desc.h"
#include "opdev/make_op_executor.h"
#include "opdev/platform.h"
#include "aclnnInner_mega_moe.h"
#include "aclnn_mega_moe.h"

using namespace op;
using namespace std;

namespace {
constexpr uint64_t kMockWorkspaceSize = 128;

struct WorkspaceInputs {
    unsigned int callCount = 0;
    NpuArch npuArch = NpuArch::DAV_RESV;
    std::string activation;
    std::vector<float> activationParams;
    std::array<const aclTensorList*, 8> weightsAndScales{};
    std::array<const aclTensorList*, 4> biases{};
};

thread_local WorkspaceInputs workspaceInputs;

aclnnStatus CaptureWorkspaceInputs(
    const aclTensor*, const aclTensor*, const aclTensor*, const aclTensor*, const aclTensorList* weight1,
    const aclTensorList* weight2, const aclTensorList* weightScales1, const aclTensorList* weightScales2,
    const aclTensorList* bias1, const aclTensorList* bias2, const aclTensor*, const aclTensor*,
    const aclTensorList* sharedWeight1, const aclTensorList* sharedWeight2, const aclTensorList* sharedWeightScales1,
    const aclTensorList* sharedWeightScales2, const aclTensorList* sharedBias1, const aclTensorList* sharedBias2,
    const aclTensor*, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, char*, int64_t,
    char* activation, const aclFloatArray* activationParams, int64_t, bool, bool, int64_t, int64_t, int64_t, int64_t,
    int64_t, const aclTensor*, const aclTensor*, uint64_t* workspaceSize, aclOpExecutor**)
{
    ++workspaceInputs.callCount;
    workspaceInputs.npuArch = GetCurrentPlatformInfo().GetCurNpuArch();
    workspaceInputs.activation = activation == nullptr ? "" : activation;
    if (activationParams != nullptr && activationParams->Size() > 0) {
        const auto* values = activationParams->GetData();
        workspaceInputs.activationParams.assign(values, values + activationParams->Size());
    }
    workspaceInputs.weightsAndScales = {weight1,       weight2,       weightScales1,       weightScales2,
                                        sharedWeight1, sharedWeight2, sharedWeightScales1, sharedWeightScales2};
    workspaceInputs.biases = {bias1, bias2, sharedBias1, sharedBias2};
    if (workspaceSize == nullptr) {
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    *workspaceSize = kMockWorkspaceSize;
    return ACLNN_SUCCESS;
}

static_assert(std::is_same_v<decltype(&CaptureWorkspaceInputs), decltype(&aclnnInnerMegaMoeGetWorkspaceSize)>);
} // namespace

// Compile a private wrapper so these cases can observe the inner call without initializing opbase.
#define aclnnMegaMoeGetWorkspaceSize MegaMoeUtGetWorkspaceSize
#define aclnnMegaMoe MegaMoeUt
#define aclnnInnerMegaMoeGetWorkspaceSize CaptureWorkspaceInputs
#include "../../../op_api/aclnn_mega_moe.cpp"
#undef aclnnInnerMegaMoeGetWorkspaceSize
#undef aclnnMegaMoe
#undef aclnnMegaMoeGetWorkspaceSize

class AclnnMegaMoeTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        op::SetPlatformNpuArch(Ops::Base::DAV_3510);
        std::cout << "MegaMoe AclnnMegaMoeTest SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        op::SetPlatformNpuArch(Ops::Base::DAV_3510);
        std::cout << "MegaMoe AclnnMegaMoeTest TearDown" << std::endl;
    }
};

static void ExpectActivationParamsForwarded(const char* activation, const std::vector<float>& activationParams)
{
    SCOPED_TRACE(::testing::Message() << activation << " params=" << ::testing::PrintToString(activationParams));
    auto context = TensorDesc({1}, ACL_INT32, ACL_FORMAT_ND).ToAclType();
    auto x = TensorDesc({128, 4096}, ACL_BF16, ACL_FORMAT_ND).ToAclType();
    auto topkIds = TensorDesc({128, 8}, ACL_INT32, ACL_FORMAT_ND).ToAclType();
    auto topkWeights = TensorDesc({128, 8}, ACL_FLOAT, ACL_FORMAT_ND).ToAclType();
    auto weight1 = TensorListDesc(4, TensorDesc({2048, 4096}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND)).ToAclType();
    auto weight2 = TensorListDesc(4, TensorDesc({4096, 1024}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND)).ToAclType();
    auto weightScales1 = TensorListDesc(4, TensorDesc({2048}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND)).ToAclType();
    auto weightScales2 = TensorListDesc(4, TensorDesc({4096}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND)).ToAclType();
    auto y = TensorDesc({128, 4096}, ACL_BF16, ACL_FORMAT_ND).ToAclType();
    auto expertTokenNums = TensorDesc({4}, ACL_INT32, ACL_FORMAT_ND).ToAclType();
    auto params = FloatArrayDesc(activationParams).ToAclType();
    ASSERT_NE(params.get(), nullptr);

    auto executorOwner = CREATE_EXECUTOR();
    auto* executor = executorOwner.get();
    ASSERT_NE(executor, nullptr);
    workspaceInputs = {};
    uint64_t workspaceSize = 0;
    const aclnnStatus ret = MegaMoeUtGetWorkspaceSize(
        context.get(), x.get(), topkIds.get(), topkWeights.get(), weight1.get(), weight2.get(), weightScales1.get(),
        weightScales2.get(), nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        nullptr, 16, 4, 2097152, 0, 0, 0, 0, 0, "", 0, activation, params.get(), 0, 2, 0, 0, y.get(),
        expertTokenNums.get(), &workspaceSize, &executor);

    EXPECT_EQ(ret, ACLNN_SUCCESS);
    EXPECT_EQ(workspaceSize, kMockWorkspaceSize);
    EXPECT_EQ(executor, executorOwner.get());
    ASSERT_EQ(workspaceInputs.callCount, 1U);
    EXPECT_EQ(workspaceInputs.npuArch, Ops::Base::DAV_3510);
    EXPECT_EQ(workspaceInputs.activation, activation);
    EXPECT_EQ(workspaceInputs.activationParams, activationParams);
}

static void ExpectArch22SharedQuantInputsForwarded(bool isInt4)
{
    constexpr int64_t kMoeExpertNum = 2;
    constexpr int64_t kSharedExpertNum = 2;
    const aclDataType weightDtype = isInt4 ? ACL_INT32 : ACL_INT8;
    const int64_t packedFactor = isInt4 ? 8 : 1;

    auto context = TensorDesc({1}, ACL_INT32, ACL_FORMAT_ND).ToAclType();
    auto x = TensorDesc({1, 1024}, ACL_BF16, ACL_FORMAT_ND).ToAclType();
    auto topkIds = TensorDesc({1, 2}, ACL_INT32, ACL_FORMAT_ND).ToAclType();
    auto topkWeights = TensorDesc({1, 2}, ACL_FLOAT, ACL_FORMAT_ND).ToAclType();

    const TensorDesc weight1Desc({2048, 1024 / packedFactor}, weightDtype, ACL_FORMAT_ND);
    const TensorDesc weight2Desc({1024, 1024 / packedFactor}, weightDtype, ACL_FORMAT_ND);
    const TensorDesc scale1Desc({2048}, ACL_UINT64, ACL_FORMAT_ND);
    const TensorDesc scale2Desc({1024}, ACL_UINT64, ACL_FORMAT_ND);
    const TensorDesc bias1Desc({2048}, ACL_FLOAT, ACL_FORMAT_ND);
    const TensorDesc bias2Desc({1024}, ACL_FLOAT, ACL_FORMAT_ND);
    auto weight1 = TensorListDesc(kMoeExpertNum, weight1Desc).ToAclType();
    auto weight2 = TensorListDesc(kMoeExpertNum, weight2Desc).ToAclType();
    auto weightScales1 = TensorListDesc(kMoeExpertNum, scale1Desc).ToAclType();
    auto weightScales2 = TensorListDesc(kMoeExpertNum, scale2Desc).ToAclType();
    auto sharedWeight1 = TensorListDesc(kSharedExpertNum, weight1Desc).ToAclType();
    auto sharedWeight2 = TensorListDesc(kSharedExpertNum, weight2Desc).ToAclType();
    auto sharedWeightScales1 = TensorListDesc(kSharedExpertNum, scale1Desc).ToAclType();
    auto sharedWeightScales2 = TensorListDesc(kSharedExpertNum, scale2Desc).ToAclType();
    auto bias1 = TensorListDesc(kMoeExpertNum, bias1Desc).ToAclType();
    auto bias2 = TensorListDesc(kMoeExpertNum, bias2Desc).ToAclType();
    auto sharedBias1 = TensorListDesc(kSharedExpertNum, bias1Desc).ToAclType();
    auto sharedBias2 = TensorListDesc(kSharedExpertNum, bias2Desc).ToAclType();
    ASSERT_TRUE(weight1 && weight2 && weightScales1 && weightScales2);
    ASSERT_TRUE(sharedWeight1 && sharedWeight2 && sharedWeightScales1 && sharedWeightScales2);
    ASSERT_TRUE(bias1 && bias2 && sharedBias1 && sharedBias2);

    auto y = TensorDesc({1, 1024}, ACL_BF16, ACL_FORMAT_ND).ToAclType();
    auto expertTokenNums = TensorDesc({kMoeExpertNum}, ACL_INT32, ACL_FORMAT_ND).ToAclType();
    auto activationParams = FloatArrayDesc(std::vector<float>{std::numeric_limits<float>::max()}).ToAclType();

    auto executorOwner = CREATE_EXECUTOR();
    auto* executor = executorOwner.get();
    ASSERT_NE(executor, nullptr);
    workspaceInputs = {};
    uint64_t workspaceSize = 0;
    const aclnnStatus ret = MegaMoeUtGetWorkspaceSize(
        context.get(), x.get(), topkIds.get(), topkWeights.get(), weight1.get(), weight2.get(), weightScales1.get(),
        weightScales2.get(), isInt4 ? bias1.get() : nullptr, isInt4 ? bias2.get() : nullptr, nullptr, nullptr,
        sharedWeight1.get(), sharedWeight2.get(), sharedWeightScales1.get(), sharedWeightScales2.get(),
        isInt4 ? sharedBias1.get() : nullptr, isInt4 ? sharedBias2.get() : nullptr, nullptr, kMoeExpertNum, 2, 2097152,
        0, 0, 0, 0, 0, "", 0, "swiglu", activationParams.get(), 0, 2, 0, 0, y.get(), expertTokenNums.get(),
        &workspaceSize, &executor);

    EXPECT_EQ(ret, ACLNN_SUCCESS);
    EXPECT_EQ(workspaceSize, kMockWorkspaceSize);
    EXPECT_EQ(executor, executorOwner.get());
    ASSERT_EQ(workspaceInputs.callCount, 1U);
    EXPECT_EQ(workspaceInputs.npuArch, Ops::Base::DAV_2201);
    const std::array<const aclTensorList*, 8> expectedWeightsAndScales = {
        weight1.get(),       weight2.get(),       weightScales1.get(),       weightScales2.get(),
        sharedWeight1.get(), sharedWeight2.get(), sharedWeightScales1.get(), sharedWeightScales2.get()};
    EXPECT_EQ(workspaceInputs.weightsAndScales, expectedWeightsAndScales);
    if (isInt4) {
        const std::array<const aclTensorList*, 4> expectedBiases = {bias1.get(), bias2.get(), sharedBias1.get(),
                                                                    sharedBias2.get()};
        EXPECT_EQ(workspaceInputs.biases, expectedBiases);
    } else {
        for (size_t i = 0; i < workspaceInputs.biases.size(); ++i) {
            SCOPED_TRACE(::testing::Message() << "bias index " << i);
            const auto* bias = workspaceInputs.biases[i];
            ASSERT_NE(bias, nullptr);
            ASSERT_EQ(bias->Size(), 1U);
            const auto* tensor = (*bias)[0];
            ASSERT_NE(tensor, nullptr);
            EXPECT_EQ(static_cast<aclDataType>(tensor->GetDataType()), ACL_FLOAT);
            const auto& shape = tensor->GetViewShape();
            ASSERT_EQ(shape.GetDimNum(), 1U);
            EXPECT_EQ(shape.GetDim(0), 0);
        }
    }
}

TEST_F(AclnnMegaMoeTest, activation_param_domain)
{
    constexpr float kMax = std::numeric_limits<float>::max();

    // Arch-specific tiling UTs cover activation parameter validation.
    ExpectActivationParamsForwarded("swigluoai", {kMax, 0.0f, -1.0f});
    ExpectActivationParamsForwarded("situglu", {4.0f});
    ExpectActivationParamsForwarded("situglu", {4.0f, 25.0f});
}

TEST_F(AclnnMegaMoeTest, arch22_int8_shared_expert_inputs_are_forwarded)
{
    op::SetPlatformSocVersion(op::SocVersion::ASCEND910_93);
    ExpectArch22SharedQuantInputsForwarded(false);
    op::SetPlatformSocVersion(op::SocVersion::ASCEND950);
}

TEST_F(AclnnMegaMoeTest, arch22_packed_int32_weight_lists_wrapper_smoke)
{
    op::SetPlatformSocVersion(op::SocVersion::ASCEND910_93);
    ExpectArch22SharedQuantInputsForwarded(true);
    op::SetPlatformSocVersion(op::SocVersion::ASCEND950);
}

TEST_F(AclnnMegaMoeTest, dav3510_nullptr_context)
{
    auto x_desc = TensorDesc({128, 4096}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto topk_ids_desc = TensorDesc({128, 8}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 3);
    auto topk_weights_desc = TensorDesc({128, 8}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);

    TensorListDesc weight1_descs(4, TensorDesc({2048, 4096}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND).ValueRange(-1, 1));
    TensorListDesc weight2_descs(4, TensorDesc({4096, 1024}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND).ValueRange(-1, 1));
    TensorListDesc weight_scales1_descs(4, TensorDesc({2048}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND).ValueRange(0, 2));
    TensorListDesc weight_scales2_descs(4, TensorDesc({4096}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND).ValueRange(0, 2));

    auto y_desc = TensorDesc({128, 4096}, ACL_BF16, ACL_FORMAT_ND);
    auto expert_token_nums_desc = TensorDesc({4}, ACL_INT32, ACL_FORMAT_ND);
    auto activation_params_desc = FloatArrayDesc(std::vector<float>{std::numeric_limits<float>::max()});

    auto ut = OP_API_UT(
        aclnnMegaMoe,
        INPUT(nullptr, x_desc, topk_ids_desc, topk_weights_desc, weight1_descs, weight2_descs, weight_scales1_descs,
              weight_scales2_descs, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
              nullptr, nullptr, 16, 4, 2097152, 0, 0, 0, 0, 0, "", 0, "swiglu", activation_params_desc, 0, 2, 0, 0),
        OUTPUT(y_desc, expert_token_nums_desc));

    uint64_t workspace_size = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus aclRet = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspace_size, executor);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(AclnnMegaMoeTest, dav3510_nullptr_x)
{
    auto context_desc = TensorDesc({1}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 1);
    auto topk_ids_desc = TensorDesc({128, 8}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 3);
    auto topk_weights_desc = TensorDesc({128, 8}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);

    TensorListDesc weight1_descs(4, TensorDesc({2048, 4096}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND).ValueRange(-1, 1));
    TensorListDesc weight2_descs(4, TensorDesc({4096, 1024}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND).ValueRange(-1, 1));
    TensorListDesc weight_scales1_descs(4, TensorDesc({2048}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND).ValueRange(0, 2));
    TensorListDesc weight_scales2_descs(4, TensorDesc({4096}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND).ValueRange(0, 2));

    auto y_desc = TensorDesc({128, 4096}, ACL_BF16, ACL_FORMAT_ND);
    auto expert_token_nums_desc = TensorDesc({4}, ACL_INT32, ACL_FORMAT_ND);
    auto activation_params_desc = FloatArrayDesc(std::vector<float>{std::numeric_limits<float>::max()});

    auto ut = OP_API_UT(aclnnMegaMoe,
                        INPUT(context_desc, nullptr, topk_ids_desc, topk_weights_desc, weight1_descs, weight2_descs,
                              weight_scales1_descs, weight_scales2_descs, nullptr, nullptr, nullptr, nullptr, nullptr,
                              nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 16, 4, 2097152, 0, 0, 0, 0, 0, "",
                              0, "swiglu", activation_params_desc, 0, 2, 0, 0),
                        OUTPUT(y_desc, expert_token_nums_desc));

    uint64_t workspace_size = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus aclRet = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspace_size, executor);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(AclnnMegaMoeTest, dav3510_nullptr_topk_ids)
{
    auto context_desc = TensorDesc({1}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 1);
    auto x_desc = TensorDesc({128, 4096}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto topk_weights_desc = TensorDesc({128, 8}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);

    TensorListDesc weight1_descs(4, TensorDesc({2048, 4096}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND).ValueRange(-1, 1));
    TensorListDesc weight2_descs(4, TensorDesc({4096, 1024}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND).ValueRange(-1, 1));
    TensorListDesc weight_scales1_descs(4, TensorDesc({2048}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND).ValueRange(0, 2));
    TensorListDesc weight_scales2_descs(4, TensorDesc({4096}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND).ValueRange(0, 2));

    auto y_desc = TensorDesc({128, 4096}, ACL_BF16, ACL_FORMAT_ND);
    auto expert_token_nums_desc = TensorDesc({4}, ACL_INT32, ACL_FORMAT_ND);
    auto activation_params_desc = FloatArrayDesc(std::vector<float>{std::numeric_limits<float>::max()});

    auto ut = OP_API_UT(
        aclnnMegaMoe,
        INPUT(context_desc, x_desc, nullptr, topk_weights_desc, weight1_descs, weight2_descs, weight_scales1_descs,
              weight_scales2_descs, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
              nullptr, nullptr, 16, 4, 2097152, 0, 0, 0, 0, 0, "", 0, "swiglu", activation_params_desc, 0, 2, 0, 0),
        OUTPUT(y_desc, expert_token_nums_desc));

    uint64_t workspace_size = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus aclRet = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspace_size, executor);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(AclnnMegaMoeTest, dav3510_nullptr_topk_weights)
{
    auto context_desc = TensorDesc({1}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 1);
    auto x_desc = TensorDesc({128, 4096}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto topk_ids_desc = TensorDesc({128, 8}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 3);

    TensorListDesc weight1_descs(4, TensorDesc({2048, 4096}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND).ValueRange(-1, 1));
    TensorListDesc weight2_descs(4, TensorDesc({4096, 1024}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND).ValueRange(-1, 1));
    TensorListDesc weight_scales1_descs(4, TensorDesc({2048}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND).ValueRange(0, 2));
    TensorListDesc weight_scales2_descs(4, TensorDesc({4096}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND).ValueRange(0, 2));

    auto y_desc = TensorDesc({128, 4096}, ACL_BF16, ACL_FORMAT_ND);
    auto expert_token_nums_desc = TensorDesc({4}, ACL_INT32, ACL_FORMAT_ND);
    auto activation_params_desc = FloatArrayDesc(std::vector<float>{std::numeric_limits<float>::max()});

    auto ut = OP_API_UT(
        aclnnMegaMoe,
        INPUT(context_desc, x_desc, topk_ids_desc, nullptr, weight1_descs, weight2_descs, weight_scales1_descs,
              weight_scales2_descs, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
              nullptr, nullptr, 16, 4, 2097152, 0, 0, 0, 0, 0, "", 0, "swiglu", activation_params_desc, 0, 2, 0, 0),
        OUTPUT(y_desc, expert_token_nums_desc));

    uint64_t workspace_size = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus aclRet = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspace_size, executor);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(AclnnMegaMoeTest, dav3510_nullptr_weight1)
{
    auto context_desc = TensorDesc({1}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 1);
    auto x_desc = TensorDesc({128, 4096}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto topk_ids_desc = TensorDesc({128, 8}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 3);
    auto topk_weights_desc = TensorDesc({128, 8}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);

    TensorListDesc weight2_descs(4, TensorDesc({4096, 1024}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND).ValueRange(-1, 1));
    TensorListDesc weight_scales1_descs(4, TensorDesc({2048}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND).ValueRange(0, 2));
    TensorListDesc weight_scales2_descs(4, TensorDesc({4096}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND).ValueRange(0, 2));

    auto y_desc = TensorDesc({128, 4096}, ACL_BF16, ACL_FORMAT_ND);
    auto expert_token_nums_desc = TensorDesc({4}, ACL_INT32, ACL_FORMAT_ND);
    auto activation_params_desc = FloatArrayDesc(std::vector<float>{std::numeric_limits<float>::max()});

    auto ut = OP_API_UT(
        aclnnMegaMoe,
        INPUT(context_desc, x_desc, topk_ids_desc, topk_weights_desc, nullptr, weight2_descs, weight_scales1_descs,
              weight_scales2_descs, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
              nullptr, nullptr, 16, 4, 2097152, 0, 0, 0, 0, 0, "", 0, "swiglu", activation_params_desc, 0, 2, 0, 0),
        OUTPUT(y_desc, expert_token_nums_desc));

    uint64_t workspace_size = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus aclRet = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspace_size, executor);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(AclnnMegaMoeTest, dav3510_nullptr_weight2)
{
    auto context_desc = TensorDesc({1}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 1);
    auto x_desc = TensorDesc({128, 4096}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto topk_ids_desc = TensorDesc({128, 8}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 3);
    auto topk_weights_desc = TensorDesc({128, 8}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);

    TensorListDesc weight1_descs(4, TensorDesc({2048, 4096}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND).ValueRange(-1, 1));
    TensorListDesc weight_scales1_descs(4, TensorDesc({2048}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND).ValueRange(0, 2));
    TensorListDesc weight_scales2_descs(4, TensorDesc({4096}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND).ValueRange(0, 2));

    auto y_desc = TensorDesc({128, 4096}, ACL_BF16, ACL_FORMAT_ND);
    auto expert_token_nums_desc = TensorDesc({4}, ACL_INT32, ACL_FORMAT_ND);
    auto activation_params_desc = FloatArrayDesc(std::vector<float>{std::numeric_limits<float>::max()});

    auto ut = OP_API_UT(
        aclnnMegaMoe,
        INPUT(context_desc, x_desc, topk_ids_desc, topk_weights_desc, weight1_descs, nullptr, weight_scales1_descs,
              weight_scales2_descs, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
              nullptr, nullptr, 16, 4, 2097152, 0, 0, 0, 0, 0, "", 0, "swiglu", activation_params_desc, 0, 2, 0, 0),
        OUTPUT(y_desc, expert_token_nums_desc));

    uint64_t workspace_size = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus aclRet = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspace_size, executor);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(AclnnMegaMoeTest, dav3510_nullptr_y_out)
{
    auto context_desc = TensorDesc({1}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 1);
    auto x_desc = TensorDesc({128, 4096}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto topk_ids_desc = TensorDesc({128, 8}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 3);
    auto topk_weights_desc = TensorDesc({128, 8}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);

    TensorListDesc weight1_descs(4, TensorDesc({2048, 4096}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND).ValueRange(-1, 1));
    TensorListDesc weight2_descs(4, TensorDesc({4096, 1024}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND).ValueRange(-1, 1));
    TensorListDesc weight_scales1_descs(4, TensorDesc({2048}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND).ValueRange(0, 2));
    TensorListDesc weight_scales2_descs(4, TensorDesc({4096}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND).ValueRange(0, 2));

    auto expert_token_nums_desc = TensorDesc({4}, ACL_INT32, ACL_FORMAT_ND);
    auto activation_params_desc = FloatArrayDesc(std::vector<float>{std::numeric_limits<float>::max()});

    auto ut = OP_API_UT(aclnnMegaMoe,
                        INPUT(context_desc, x_desc, topk_ids_desc, topk_weights_desc, weight1_descs, weight2_descs,
                              weight_scales1_descs, weight_scales2_descs, nullptr, nullptr, nullptr, nullptr, nullptr,
                              nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 16, 4, 2097152, 0, 0, 0, 0, 0, "",
                              0, "swiglu", activation_params_desc, 0, 2, 0, 0),
                        OUTPUT(nullptr, expert_token_nums_desc));

    uint64_t workspace_size = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus aclRet = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspace_size, executor);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(AclnnMegaMoeTest, dav3510_nullptr_expert_token_nums_out)
{
    auto context_desc = TensorDesc({1}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 1);
    auto x_desc = TensorDesc({128, 4096}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto topk_ids_desc = TensorDesc({128, 8}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 3);
    auto topk_weights_desc = TensorDesc({128, 8}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);

    TensorListDesc weight1_descs(4, TensorDesc({2048, 4096}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND).ValueRange(-1, 1));
    TensorListDesc weight2_descs(4, TensorDesc({4096, 1024}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND).ValueRange(-1, 1));
    TensorListDesc weight_scales1_descs(4, TensorDesc({2048}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND).ValueRange(0, 2));
    TensorListDesc weight_scales2_descs(4, TensorDesc({4096}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND).ValueRange(0, 2));

    auto y_desc = TensorDesc({128, 4096}, ACL_BF16, ACL_FORMAT_ND);
    auto activation_params_desc = FloatArrayDesc(std::vector<float>{std::numeric_limits<float>::max()});

    auto ut = OP_API_UT(aclnnMegaMoe,
                        INPUT(context_desc, x_desc, topk_ids_desc, topk_weights_desc, weight1_descs, weight2_descs,
                              weight_scales1_descs, weight_scales2_descs, nullptr, nullptr, nullptr, nullptr, nullptr,
                              nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 16, 4, 2097152, 0, 0, 0, 0, 0, "",
                              0, "swiglu", activation_params_desc, 0, 2, 0, 0),
                        OUTPUT(y_desc, nullptr));

    uint64_t workspace_size = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus aclRet = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspace_size, executor);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}
