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
#include "graph/types.h"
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
constexpr int64_t kDefaultActivationQuantType = 0;
constexpr uint64_t kMockWorkspaceSize = 128;

struct WorkspaceInputs {
    unsigned int callCount = 0;
    NpuArch npuArch = NpuArch::DAV_RESV;
    std::string activation;
    std::vector<float> activationParams;
    int64_t activationQuantType = -1;
    int64_t sharedActivationQuantType = -1;
    int64_t sharedScaleDtype = -1;
    std::array<const aclTensorList*, 8> weightsAndScales{};
    std::array<const aclTensorList*, 4> biases{};
    // inner 入口看到的 *executor。用于固化「本函数不预先创建 executor」这一前提：
    // 若重新引入 `if (*executor == nullptr) { CREATE_EXECUTOR(); }`，这里的值就不再是 nullptr。
    const aclOpExecutor* executorOnEntry = nullptr;
    // 占位列表在 GetWorkspaceSize 返回前就被 aclDestroyTensorList 销毁，返回后再解引用是 UAF，
    // 因此列表内首元素的元信息必须在 inner 调用时刻记录。
    std::array<int64_t, 4> biasSizes{};
    std::array<int64_t, 4> biasDtypes{};
    std::array<int64_t, 4> biasDimNums{};
    std::array<int64_t, 4> biasDim0{};
};

thread_local WorkspaceInputs workspaceInputs;

// inner 桩的返回码。默认成功，用例可临时改成错误码来覆盖失败出口。
thread_local aclnnStatus mockInnerStatus = ACLNN_SUCCESS;

// inner 桩回填的 executor。默认 nullptr 表示不改写出参，与既有用例的「executor 原样返回」一致；
// 只有从 nullptr 起步的用例才置上它，用来模拟真实 inner 覆盖 *executor 的行为。
thread_local aclOpExecutor* mockBackfillExecutor = nullptr;
} // namespace

// 桩必须用 C 链接，且定义在全局作用域：aclnnInner_mega_moe.h 是 opbuild 生成的头，其中声明带
// extern "C"，被宏改名后要和这里的定义合并成同一个实体。生成头在本文件开头已带 include guard
// 被包含过，宏改名后的第二次 include 不会产生改名后的声明，因此这里签名写错不会有重声明冲突，
// 由下面的 static_assert 兜住。
extern "C" aclnnStatus CaptureWorkspaceInputs(
    const aclTensor*, const aclTensor*, const aclTensor*, const aclTensor*, const aclTensorList* weight1,
    const aclTensorList* weight2, const aclTensorList* weightScales1, const aclTensorList* weightScales2,
    const aclTensorList* bias1, const aclTensorList* bias2, const aclTensor*, const aclTensor*,
    const aclTensorList* sharedWeight1, const aclTensorList* sharedWeight2, const aclTensorList* sharedWeightScales1,
    const aclTensorList* sharedWeightScales2, const aclTensorList* sharedBias1, const aclTensorList* sharedBias2,
    const aclTensor*, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, char*, int64_t,
    char* activation, const aclFloatArray* activationParams, int64_t activationQuantType, bool, bool, int64_t, int64_t,
    int64_t, int64_t, int64_t, int64_t sharedActivationQuantType, const aclTensor*, const aclTensor*,
    uint64_t* workspaceSize, aclOpExecutor** executor)
{
    ++workspaceInputs.callCount;
    workspaceInputs.npuArch = GetCurrentPlatformInfo().GetCurNpuArch();
    workspaceInputs.activation = activation == nullptr ? "" : activation;
    workspaceInputs.activationQuantType = activationQuantType;
    workspaceInputs.sharedActivationQuantType = sharedActivationQuantType;
    if (sharedWeightScales1 != nullptr && sharedWeightScales1->Size() > 0 && (*sharedWeightScales1)[0] != nullptr) {
        workspaceInputs.sharedScaleDtype = static_cast<int64_t>((*sharedWeightScales1)[0]->GetDataType());
    }
    if (executor != nullptr) {
        // 记录入口状态，再按用例配置模拟真实 inner 覆盖 *executor。
        workspaceInputs.executorOnEntry = *executor;
        if (mockBackfillExecutor != nullptr) {
            *executor = mockBackfillExecutor;
        }
    }
    if (activationParams != nullptr && activationParams->Size() > 0) {
        const auto* values = activationParams->GetData();
        workspaceInputs.activationParams.assign(values, values + activationParams->Size());
    }
    workspaceInputs.weightsAndScales = {weight1,       weight2,       weightScales1,       weightScales2,
                                        sharedWeight1, sharedWeight2, sharedWeightScales1, sharedWeightScales2};
    workspaceInputs.biases = {bias1, bias2, sharedBias1, sharedBias2};
    for (size_t i = 0; i < workspaceInputs.biases.size(); ++i) {
        const aclTensorList* list = workspaceInputs.biases[i];
        workspaceInputs.biasSizes[i] = list == nullptr ? -1 : static_cast<int64_t>(list->Size());
        if (list == nullptr || list->Size() == 0 || (*list)[0] == nullptr) {
            continue;
        }
        const aclTensor* first = (*list)[0];
        workspaceInputs.biasDtypes[i] = static_cast<int64_t>(first->GetDataType());
        workspaceInputs.biasDimNums[i] = first->GetViewShape().GetDimNum();
        workspaceInputs.biasDim0[i] = workspaceInputs.biasDimNums[i] > 0 ? first->GetViewShape().GetDim(0) : -1;
    }
    if (workspaceSize == nullptr) {
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    *workspaceSize = kMockWorkspaceSize;
    return mockInnerStatus;
}

namespace {

// 记录 op_api 内部对空占位列表的销毁行为。拦截宏只作用于下面 include 进来的
// aclnn_mega_moe.cpp 文本，用例自身创建的 tensor list 不会经过这里。
struct DestroyedLists {
    std::vector<const aclTensorList*> lists;
    void Reset()
    {
        lists.clear();
    }
};

thread_local DestroyedLists destroyedLists;

// 必须在下面的 #define 之前取真实符号，否则会被替换成桩自己。
const auto kRealDestroyTensorList = &aclDestroyTensorList;

// 占位列表创建失败注入：createListFailAt 为 1 基序号，0 表示不注入。
thread_local uint64_t createListFailAt = 0;
thread_local uint64_t createListCallCount = 0;
const auto kRealCreateTensorList = &aclCreateTensorList;

// 占位 Tensor 创建失败注入：createTensorFailAt 为 1 基序号，0 表示不注入。
thread_local uint64_t createTensorFailAt = 0;
thread_local uint64_t createTensorCallCount = 0;
const auto kRealCreateTensor = &aclCreateTensor;

// aclCreateTensor 成功但 aclCreateTensorList 失败时，这个 Tensor 还没被列表接管，holder 清理
// 覆盖不到它，只能由 op_api 直接释放。这里统计 include 文本里的直接销毁调用。
const auto kRealDestroyTensor = &aclDestroyTensor;
thread_local uint64_t destroyedTensorsFromOpApi = 0;
} // namespace

// 与 aclDestroyTensorList 保持相同的 C 链接：include 文本里的 acl 头若被宏改写，
// 只有链接性一致才不会冲突。
extern "C" aclnnStatus MegaMoeUtDestroyTensorList(const aclTensorList* list)
{
    destroyedLists.lists.push_back(list);
    return kRealDestroyTensorList(list);
}

// aclCreateTensorList 的失败注入桩：让第 createListFailAt 次创建返回 nullptr，
// 用于验证「占位列表创建失败时立即返回错误并释放已入 holder 的列表」。
extern "C" aclTensorList* MegaMoeUtCreateTensorList(const aclTensor* const* tensors, uint64_t size)
{
    ++createListCallCount;
    if (createListFailAt != 0 && createListCallCount == createListFailAt) {
        return nullptr;
    }
    return kRealCreateTensorList(tensors, size);
}

// aclCreateTensor 的失败注入桩：让第 createTensorFailAt 次创建返回 nullptr，
// 用于验证「占位 Tensor 创建失败时立即返回错误且不产生半成品」。
extern "C" aclTensor* MegaMoeUtCreateTensor(const int64_t* viewDims, uint64_t viewDimsNum, aclDataType dataType,
                                            const int64_t* stride, int64_t offset, aclFormat format,
                                            const int64_t* storageDims, uint64_t storageDimsNum, void* tensorData)
{
    ++createTensorCallCount;
    if (createTensorFailAt != 0 && createTensorCallCount == createTensorFailAt) {
        return nullptr;
    }
    return kRealCreateTensor(viewDims, viewDimsNum, dataType, stride, offset, format, storageDims, storageDimsNum,
                             tensorData);
}

// aclDestroyTensor 的可观测桩：用于断言「列表创建失败时半成品 Tensor 被直接释放」。
extern "C" aclnnStatus MegaMoeUtDestroyTensor(const aclTensor* tensor)
{
    ++destroyedTensorsFromOpApi;
    return kRealDestroyTensor(tensor);
}

// Compile a private wrapper so these cases can observe the inner call without initializing opbase.
#define aclnnMegaMoeGetWorkspaceSize MegaMoeUtGetWorkspaceSize
#define aclnnMegaMoe MegaMoeUt
#define aclnnInnerMegaMoeGetWorkspaceSize CaptureWorkspaceInputs
// 把 include 文本里的销毁调用改到可观测的桩上，用于断言占位列表恰好释放一次。
#define aclDestroyTensorList MegaMoeUtDestroyTensorList
// 把 include 文本里对半成品 Tensor 的直接销毁改到可观测的桩上。
#define aclDestroyTensor MegaMoeUtDestroyTensor
// 把 include 文本里的列表创建改到可注入失败的桩上。
#define aclCreateTensorList MegaMoeUtCreateTensorList
// 把 include 文本里的 Tensor 创建改到可注入失败的桩上。
#define aclCreateTensor MegaMoeUtCreateTensor
#include "../../../op_api/aclnn_mega_moe.cpp"
#undef aclCreateTensor
#undef aclCreateTensorList
#undef aclDestroyTensor
#undef aclDestroyTensorList
#undef aclnnInnerMegaMoeGetWorkspaceSize
#undef aclnnMegaMoe
#undef aclnnMegaMoeGetWorkspaceSize

// 生成头在文件开头已经带 include guard/#pragma once 被包含过，宏改名后的第二次 include 不会产生
// 改名后的声明，extern "C" 也只按名字链接、不校验参数。这里显式比较两个函数类型：参数若被改成
// 可以隐式转换的类型（如 int64_t -> uint64_t、char* -> const char*），static_assert 会直接失败。
using InnerGetWorkspaceSizeFn = decltype(&aclnnInnerMegaMoeGetWorkspaceSize);
static_assert(std::is_same<decltype(&CaptureWorkspaceInputs), InnerGetWorkspaceSizeFn>::value,
              "CaptureWorkspaceInputs must match the prototype of aclnnInnerMegaMoeGetWorkspaceSize");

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

static void ExpectActivationParamsForwarded(const char* activation, const std::vector<float>& activationParams,
                                            bool hif4 = false)
{
    SCOPED_TRACE(::testing::Message() << activation << " params=" << ::testing::PrintToString(activationParams));
    const auto weightType = hif4 ? static_cast<aclDataType>(Ops::Transformer::DT_HIFLOAT4) : ACL_FLOAT8_E4M3FN;
    const auto scaleType = hif4 ? static_cast<aclDataType>(Ops::Transformer::DT_HIFLOAT4_SCALE) : ACL_FLOAT8_E8M0;
    const int64_t activationQuantType = hif4 ? 1 : kDefaultActivationQuantType;
    auto context = TensorDesc({1}, ACL_INT32, ACL_FORMAT_ND).ToAclType();
    auto x = TensorDesc({128, 4096}, ACL_BF16, ACL_FORMAT_ND).ToAclType();
    auto topkIds = TensorDesc({128, 8}, ACL_INT32, ACL_FORMAT_ND).ToAclType();
    auto topkWeights = TensorDesc({128, 8}, ACL_FLOAT, ACL_FORMAT_ND).ToAclType();
    auto weight1 = TensorListDesc(4, TensorDesc({2048, 4096}, weightType, ACL_FORMAT_ND)).ToAclType();
    auto weight2 = TensorListDesc(4, TensorDesc({4096, 1024}, weightType, ACL_FORMAT_ND)).ToAclType();
    auto weightScales1 = TensorListDesc(4, hif4 ? TensorDesc({2048, 64, 1}, scaleType, ACL_FORMAT_ND) :
                                                  TensorDesc({2048}, scaleType, ACL_FORMAT_ND))
                             .ToAclType();
    auto weightScales2 = TensorListDesc(4, hif4 ? TensorDesc({4096, 16, 1}, scaleType, ACL_FORMAT_ND) :
                                                  TensorDesc({4096}, scaleType, ACL_FORMAT_ND))
                             .ToAclType();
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
        nullptr, 16, 4, 2097152, 0, hif4 ? 4 : 0, hif4 ? static_cast<int64_t>(weightType) : 0, 0, 0, "", 0, activation,
        params.get(), 0, 2, 0, 0, activationQuantType, kDefaultActivationQuantType, y.get(), expertTokenNums.get(),
        &workspaceSize, &executor);

    EXPECT_EQ(ret, ACLNN_SUCCESS);
    EXPECT_EQ(workspaceSize, kMockWorkspaceSize);
    EXPECT_EQ(executor, executorOwner.get());
    ASSERT_EQ(workspaceInputs.callCount, 1U);
    EXPECT_EQ(workspaceInputs.npuArch, hif4 ? Ops::Base::DAV_9201 : Ops::Base::DAV_3510);
    EXPECT_EQ(workspaceInputs.activation, activation);
    EXPECT_EQ(workspaceInputs.activationParams, activationParams);
    EXPECT_EQ(workspaceInputs.activationQuantType, activationQuantType);
    EXPECT_EQ(workspaceInputs.sharedActivationQuantType, kDefaultActivationQuantType);
    EXPECT_EQ(workspaceInputs.sharedScaleDtype, static_cast<int64_t>(scaleType));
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
        0, 0, 0, 0, 0, "", 0, "swiglu", activationParams.get(), 0, 2, 0, 0, kDefaultActivationQuantType,
        kDefaultActivationQuantType, y.get(), expertTokenNums.get(), &workspaceSize, &executor);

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
        // 未传 bias 时 op_api 补建 ACL_FLOAT、shape 为 {0} 的单元素占位列表。
        // 元信息取自 inner 调用时刻的记录，不能在 GetWorkspaceSize 返回后再解引用。
        for (size_t i = 0; i < workspaceInputs.biases.size(); ++i) {
            SCOPED_TRACE(::testing::Message() << "bias index " << i);
            EXPECT_NE(workspaceInputs.biases[i], nullptr);
            EXPECT_EQ(workspaceInputs.biasSizes[i], 1);
            EXPECT_EQ(workspaceInputs.biasDtypes[i], static_cast<int64_t>(ACL_FLOAT));
            EXPECT_EQ(workspaceInputs.biasDimNums[i], 1);
            EXPECT_EQ(workspaceInputs.biasDim0[i], 0);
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
    // 路由使用 HiF4，未启用共享专家。非对称取值可检出两个属性传反。
    op::SetPlatformNpuArch(Ops::Base::DAV_9201);
    ExpectActivationParamsForwarded("swiglu", {}, true);
    op::SetPlatformNpuArch(Ops::Base::DAV_3510);
}

// 混合所有权：10 个可选列表中 bias1、sharedWeight2 由调用方真实传入（外部持有），
// 其余 8 个（bias2、sharedBias1/2、weightScales1/2、sharedWeight1、sharedWeightScales1/2）传 nullptr，
// op_api 为原型匹配补建 8 个占位列表。用于固化：占位列表各释放一次，外部列表不被释放，
// 且 inner 的状态码原样返回。
static void RunEmptyOptionalListsCase(aclnnStatus innerStatus)
{
    SCOPED_TRACE(::testing::Message() << "inner status " << innerStatus);
    auto context = TensorDesc({1}, ACL_INT32, ACL_FORMAT_ND).ToAclType();
    auto x = TensorDesc({128, 4096}, ACL_BF16, ACL_FORMAT_ND).ToAclType();
    auto topkIds = TensorDesc({128, 8}, ACL_INT32, ACL_FORMAT_ND).ToAclType();
    auto topkWeights = TensorDesc({128, 8}, ACL_FLOAT, ACL_FORMAT_ND).ToAclType();
    auto weight1 = TensorListDesc(4, TensorDesc({2048, 4096}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND)).ToAclType();
    auto weight2 = TensorListDesc(4, TensorDesc({4096, 1024}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND)).ToAclType();
    auto bias1 = TensorListDesc(4, TensorDesc({2048}, ACL_FLOAT, ACL_FORMAT_ND)).ToAclType();
    auto sharedWeight2 = TensorListDesc(4, TensorDesc({4096, 1024}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND)).ToAclType();
    auto y = TensorDesc({128, 4096}, ACL_BF16, ACL_FORMAT_ND).ToAclType();
    auto expertTokenNums = TensorDesc({4}, ACL_INT32, ACL_FORMAT_ND).ToAclType();
    auto params = FloatArrayDesc(std::vector<float>{std::numeric_limits<float>::max()}).ToAclType();
    ASSERT_NE(params.get(), nullptr);
    ASSERT_TRUE(weight1 && weight2 && bias1 && sharedWeight2);

    auto executorOwner = CREATE_EXECUTOR();
    auto* executor = executorOwner.get();
    ASSERT_NE(executor, nullptr);

    destroyedLists.Reset();
    mockInnerStatus = innerStatus;
    uint64_t workspaceSize = 0;
    const aclnnStatus ret = MegaMoeUtGetWorkspaceSize(
        context.get(), x.get(), topkIds.get(), topkWeights.get(), weight1.get(), weight2.get(), nullptr, nullptr,
        bias1.get(), nullptr, nullptr, nullptr, nullptr, sharedWeight2.get(), nullptr, nullptr, nullptr, nullptr,
        nullptr, 16, 4, 2097152, 0, 0, 0, 0, 0, "", 0, "swiglu", params.get(), 0, 2, 0, 0, kDefaultActivationQuantType,
        kDefaultActivationQuantType, y.get(), expertTokenNums.get(), &workspaceSize, &executor);
    mockInnerStatus = ACLNN_SUCCESS;

    // 释放流程不得改写 inner 的状态码。
    EXPECT_EQ(ret, innerStatus);
    EXPECT_EQ(workspaceSize, kMockWorkspaceSize);

    // 8 个占位列表必须各销毁一次；同一指针出现两次即重复释放。
    ASSERT_EQ(destroyedLists.lists.size(), 8U);
    std::vector<const aclTensorList*> uniqueLists;
    for (const aclTensorList* list : destroyedLists.lists) {
        ASSERT_NE(list, nullptr);
        bool destroyedTwice = false;
        for (const aclTensorList* seen : uniqueLists) {
            if (seen == list) {
                destroyedTwice = true;
            }
        }
        EXPECT_FALSE(destroyedTwice) << "placeholder list must be destroyed exactly once";
        uniqueLists.push_back(list);
    }
    EXPECT_EQ(uniqueLists.size(), 8U);

    // 调用方持有并真实传入的列表不归 op_api 释放。
    const std::array<const aclTensorList*, 4> callerOwned = {weight1.get(), weight2.get(), bias1.get(),
                                                             sharedWeight2.get()};
    for (const aclTensorList* owned : callerOwned) {
        for (const aclTensorList* destroyed : destroyedLists.lists) {
            EXPECT_NE(destroyed, owned) << "caller-owned list must not be destroyed by op_api";
        }
    }
}

// 占位列表创建失败：应立刻返回错误、不再继续创建、不进入 inner，并释放已入 holder 的列表。
// failAtCreateTensor 为 true 时让 aclCreateTensor 失败，否则让 aclCreateTensorList 失败。
static void RunPlaceholderCreationFailureCase(bool failAtCreateTensor, uint64_t failAt, size_t expectedDestroyed)
{
    SCOPED_TRACE(::testing::Message() << (failAtCreateTensor ? "aclCreateTensor #" : "aclCreateTensorList #")
                                      << failAt);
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
    auto params = FloatArrayDesc(std::vector<float>{1.0F}).ToAclType();
    ASSERT_NE(params.get(), nullptr);

    auto executorOwner = CREATE_EXECUTOR();
    auto* executor = executorOwner.get();
    ASSERT_NE(executor, nullptr);

    destroyedLists.Reset();
    destroyedTensorsFromOpApi = 0;
    workspaceInputs = {};
    createTensorFailAt = failAtCreateTensor ? failAt : 0;
    createListFailAt = failAtCreateTensor ? 0 : failAt;
    createTensorCallCount = 0;
    createListCallCount = 0;
    mockInnerStatus = ACLNN_SUCCESS;
    uint64_t workspaceSize = 0;
    const aclnnStatus ret = MegaMoeUtGetWorkspaceSize(
        context.get(), x.get(), topkIds.get(), topkWeights.get(), weight1.get(), weight2.get(), weightScales1.get(),
        weightScales2.get(), nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        nullptr, 16, 4, 2097152, 0, 0, 0, 0, 0, "", 0, "swiglu", params.get(), 0, 2, 0, 0, kDefaultActivationQuantType,
        kDefaultActivationQuantType, y.get(), expertTokenNums.get(), &workspaceSize, &executor);
    createTensorFailAt = 0;
    createListFailAt = 0;

    EXPECT_EQ(ret, ACLNN_ERR_INNER_NULLPTR);
    EXPECT_EQ(workspaceSize, 0U);
    // 失败即停：不再尝试创建后续占位列表，也不进入 inner。
    EXPECT_EQ(createTensorCallCount, failAt);
    EXPECT_EQ(createListCallCount, failAtCreateTensor ? failAt - 1 : failAt);
    EXPECT_EQ(workspaceInputs.callCount, 0U);
    // 已经建好并入 holder 的列表必须全部释放，否则失败路径会泄漏。
    EXPECT_EQ(destroyedLists.lists.size(), expectedDestroyed);
    // Tensor 创建失败时没有半成品，不该有直接销毁；列表创建失败时半成品只能由 op_api 直接释放，
    // holder 清理覆盖不到它。
    EXPECT_EQ(destroyedTensorsFromOpApi, failAtCreateTensor ? 0U : 1U);
    const std::array<const aclTensorList*, 4> callerOwned = {weight1.get(), weight2.get(), weightScales1.get(),
                                                             weightScales2.get()};
    for (const aclTensorList* owned : callerOwned) {
        for (const aclTensorList* destroyed : destroyedLists.lists) {
            EXPECT_NE(destroyed, owned) << "caller-owned list must not be destroyed by op_api";
        }
    }
}

TEST_F(AclnnMegaMoeTest, empty_optional_lists_destroyed_once_on_success)
{
    RunEmptyOptionalListsCase(ACLNN_SUCCESS);
}

TEST_F(AclnnMegaMoeTest, empty_optional_lists_destroyed_once_on_inner_failure)
{
    // inner 失败时同样要销毁占位列表：销毁循环不能被提前 return 跳过。
    RunEmptyOptionalListsCase(ACLNN_ERR_RUNTIME_ERROR);
}

// 原始缺陷的触发条件：ACLNN_CMD 每次调用都会把 executor 置空。这里从 nullptr 起步，要求 inner
// 入口看到的 *executor 仍为 nullptr，即本函数不再为了创建占位列表而预先创建 executor；inner 桩
// 回填自己的 executor 后，外层必须原样返回，且 10 个占位列表仍各释放一次。
TEST_F(AclnnMegaMoeTest, empty_optional_lists_start_from_null_executor)
{
    auto context = TensorDesc({1}, ACL_INT32, ACL_FORMAT_ND).ToAclType();
    auto x = TensorDesc({128, 4096}, ACL_BF16, ACL_FORMAT_ND).ToAclType();
    auto topkIds = TensorDesc({128, 8}, ACL_INT32, ACL_FORMAT_ND).ToAclType();
    auto topkWeights = TensorDesc({128, 8}, ACL_FLOAT, ACL_FORMAT_ND).ToAclType();
    auto weight1 = TensorListDesc(4, TensorDesc({2048, 4096}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND)).ToAclType();
    auto weight2 = TensorListDesc(4, TensorDesc({4096, 1024}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND)).ToAclType();
    auto y = TensorDesc({128, 4096}, ACL_BF16, ACL_FORMAT_ND).ToAclType();
    auto expertTokenNums = TensorDesc({4}, ACL_INT32, ACL_FORMAT_ND).ToAclType();
    auto params = FloatArrayDesc(std::vector<float>{std::numeric_limits<float>::max()}).ToAclType();
    ASSERT_NE(params.get(), nullptr);
    ASSERT_TRUE(weight1 && weight2);

    auto executorOwner = CREATE_EXECUTOR();
    ASSERT_NE(executorOwner.get(), nullptr);

    destroyedLists.Reset();
    workspaceInputs = {};
    mockInnerStatus = ACLNN_SUCCESS;
    mockBackfillExecutor = executorOwner.get();
    aclOpExecutor* executor = nullptr;
    uint64_t workspaceSize = 0;
    const aclnnStatus ret = MegaMoeUtGetWorkspaceSize(
        context.get(), x.get(), topkIds.get(), topkWeights.get(), weight1.get(), weight2.get(), nullptr, nullptr,
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 16, 4,
        2097152, 0, 0, 0, 0, 0, "", 0, "swiglu", params.get(), 0, 2, 0, 0, kDefaultActivationQuantType,
        kDefaultActivationQuantType, y.get(), expertTokenNums.get(), &workspaceSize, &executor);
    mockBackfillExecutor = nullptr;

    EXPECT_EQ(ret, ACLNN_SUCCESS);
    EXPECT_EQ(workspaceSize, kMockWorkspaceSize);
    ASSERT_EQ(workspaceInputs.callCount, 1U);
    // 入口必须是空的：重新引入「预建 executor」会在这里立刻暴露。
    EXPECT_EQ(workspaceInputs.executorOnEntry, nullptr);
    // inner 回填的 executor 原样返回给调用方。
    EXPECT_EQ(executor, executorOwner.get());

    // 10 个占位列表各释放一次；调用方传入的 weight1/weight2 不归 op_api 释放。
    ASSERT_EQ(destroyedLists.lists.size(), 10U);
    std::vector<const aclTensorList*> uniqueLists;
    for (const aclTensorList* list : destroyedLists.lists) {
        ASSERT_NE(list, nullptr);
        bool destroyedTwice = false;
        for (const aclTensorList* seen : uniqueLists) {
            if (seen == list) {
                destroyedTwice = true;
            }
        }
        EXPECT_FALSE(destroyedTwice) << "placeholder list must be destroyed exactly once";
        EXPECT_NE(list, weight1.get()) << "caller-owned list must not be destroyed by op_api";
        EXPECT_NE(list, weight2.get()) << "caller-owned list must not be destroyed by op_api";
        uniqueLists.push_back(list);
    }
    EXPECT_EQ(uniqueLists.size(), 10U);
}

TEST_F(AclnnMegaMoeTest, empty_optional_lists_cleanup_on_create_tensor_first_failure)
{
    // 第一个占位 Tensor 就创建失败：holder 为空，且没有半成品需要销毁。
    RunPlaceholderCreationFailureCase(true, 1, 0U);
}

TEST_F(AclnnMegaMoeTest, empty_optional_lists_cleanup_on_create_tensor_last_failure)
{
    // 第 8 个（sharedWeight2）的 Tensor 创建失败：前 7 个列表已入 holder，必须全部释放，
    // 且失败那次没有半成品可销毁。
    RunPlaceholderCreationFailureCase(true, 8, 7U);
}

TEST_F(AclnnMegaMoeTest, empty_optional_lists_cleanup_on_create_first_failure)
{
    // 第一个占位列表就创建失败：holder 为空，但已创建的 Tensor 必须就地释放。
    RunPlaceholderCreationFailureCase(false, 1, 0U);
}

TEST_F(AclnnMegaMoeTest, empty_optional_lists_cleanup_on_create_last_failure)
{
    // 第 8 个（sharedWeight2）的列表创建失败：前 7 个已入 holder，必须在返回前全部释放，
    // 第 8 个的半成品 Tensor 也要直接释放。
    RunPlaceholderCreationFailureCase(false, 8, 7U);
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
              nullptr, nullptr, 16, 4, 2097152, 0, 0, 0, 0, 0, "", 0, "swiglu", activation_params_desc, 0, 2, 0, 0,
              kDefaultActivationQuantType, kDefaultActivationQuantType),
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

    auto ut = OP_API_UT(
        aclnnMegaMoe,
        INPUT(context_desc, nullptr, topk_ids_desc, topk_weights_desc, weight1_descs, weight2_descs,
              weight_scales1_descs, weight_scales2_descs, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
              nullptr, nullptr, nullptr, nullptr, 16, 4, 2097152, 0, 0, 0, 0, 0, "", 0, "swiglu",
              activation_params_desc, 0, 2, 0, 0, kDefaultActivationQuantType, kDefaultActivationQuantType),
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
              nullptr, nullptr, 16, 4, 2097152, 0, 0, 0, 0, 0, "", 0, "swiglu", activation_params_desc, 0, 2, 0, 0,
              kDefaultActivationQuantType, kDefaultActivationQuantType),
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
              nullptr, nullptr, 16, 4, 2097152, 0, 0, 0, 0, 0, "", 0, "swiglu", activation_params_desc, 0, 2, 0, 0,
              kDefaultActivationQuantType, kDefaultActivationQuantType),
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
              nullptr, nullptr, 16, 4, 2097152, 0, 0, 0, 0, 0, "", 0, "swiglu", activation_params_desc, 0, 2, 0, 0,
              kDefaultActivationQuantType, kDefaultActivationQuantType),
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
              nullptr, nullptr, 16, 4, 2097152, 0, 0, 0, 0, 0, "", 0, "swiglu", activation_params_desc, 0, 2, 0, 0,
              kDefaultActivationQuantType, kDefaultActivationQuantType),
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

    auto ut = OP_API_UT(
        aclnnMegaMoe,
        INPUT(context_desc, x_desc, topk_ids_desc, topk_weights_desc, weight1_descs, weight2_descs,
              weight_scales1_descs, weight_scales2_descs, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
              nullptr, nullptr, nullptr, nullptr, 16, 4, 2097152, 0, 0, 0, 0, 0, "", 0, "swiglu",
              activation_params_desc, 0, 2, 0, 0, kDefaultActivationQuantType, kDefaultActivationQuantType),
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

    auto ut = OP_API_UT(
        aclnnMegaMoe,
        INPUT(context_desc, x_desc, topk_ids_desc, topk_weights_desc, weight1_descs, weight2_descs,
              weight_scales1_descs, weight_scales2_descs, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
              nullptr, nullptr, nullptr, nullptr, 16, 4, 2097152, 0, 0, 0, 0, 0, "", 0, "swiglu",
              activation_params_desc, 0, 2, 0, 0, kDefaultActivationQuantType, kDefaultActivationQuantType),
        OUTPUT(y_desc, nullptr));

    uint64_t workspace_size = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus aclRet = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspace_size, executor);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}
