/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <array>
#include <cstdint>
#include <iostream>
#include <memory>
#include <utility>
#include <vector>
#include "gtest/gtest.h"
#include "aclnn_ffn_worker_batching.h"
#include "aclnn_ffn_worker_batching_v2.h"
#include "op_api_ut_common/array_desc.h"
#include "op_api_ut_common/tensor_desc.h"
#include "opdev/platform.h"

using namespace std;

namespace {
using TensorPtr = unique_ptr<aclTensor, void (*)(aclTensor*)>;
using HeldOutputs = vector<TensorPtr>;
using IntArrayPtr = unique_ptr<aclIntArray, void (*)(aclIntArray*)>;
using Outputs = array<TensorDesc, 8>;

constexpr int64_t kExperts = 8;
constexpr int64_t kA = 1;
constexpr int64_t kBS = 8;
constexpr int64_t kK = 9;
constexpr int64_t kH = 66;
constexpr int64_t kY = kA * kBS * kK;
constexpr size_t kOutputNum = 8;
constexpr size_t kOutDynamicScale = 6;
constexpr size_t kOutActualTokenNum = 7;

const array<aclDataType, kOutputNum> kOutputDtypes = {ACL_FLOAT16, ACL_INT64, ACL_INT32, ACL_INT32,
                                                      ACL_INT32,   ACL_INT32, ACL_FLOAT, ACL_INT64};

enum class Api {
    kV1,
    kV2
};

const array<Api, 2> kApis = {Api::kV1, Api::kV2};

vector<int64_t> DefaultOutputDims(size_t index, int64_t tokenDtype)
{
    if (index == 0) {
        return {kY, kH};
    }
    if (index == 1) {
        return {kExperts, 2};
    }
    if (index == kOutDynamicScale) {
        return tokenDtype >= 3 ? vector<int64_t>{kY, (kH + 31) / 32} : vector<int64_t>{kY};
    }
    if (index == kOutActualTokenNum) {
        return {1};
    }
    return {kY};
}

TensorDesc MakeTensor(const vector<int64_t>& dims, aclDataType dtype, bool nonContiguous)
{
    if (!nonContiguous) {
        return TensorDesc(dims, dtype, ACL_FORMAT_ND);
    }
    vector<int64_t> stride = dims;
    vector<int64_t> storage = dims;
    stride.front() = dims.back() * 2;
    storage.back() = dims.back() * 2;
    return TensorDesc(dims, dtype, ACL_FORMAT_ND, stride, 0, storage);
}

Outputs MakeOutputs(int64_t tokenDtype, size_t overrideIndex = kOutputNum, const vector<int64_t>& overrideDims = {},
                    bool nonContiguous = false)
{
    Outputs outputs = {};
    for (size_t i = 0; i < kOutputNum; ++i) {
        const bool overridden = i == overrideIndex;
        const vector<int64_t>& dims =
            overridden && !overrideDims.empty() ? overrideDims : DefaultOutputDims(i, tokenDtype);
        outputs[i] = MakeTensor(dims, kOutputDtypes[i], overridden && nonContiguous);
    }
    return outputs;
}

HeldOutputs HoldOutputs(const Outputs& outputs)
{
    HeldOutputs held;
    held.reserve(kOutputNum);
    for (size_t i = 0; i < kOutputNum; ++i) {
        held.push_back(outputs[i].ToAclType());
    }
    return held;
}

array<aclTensor*, kOutputNum> RawOutputs(const HeldOutputs& held)
{
    array<aclTensor*, kOutputNum> raw = {};
    for (size_t i = 0; i < kOutputNum; ++i) {
        raw[i] = held[i].get();
    }
    return raw;
}

IntArrayPtr MakeMaxOutShape()
{
    return IntArrayDesc({kA, kBS, kK, kH}).ToAclType();
}

aclnnStatus Call(Api api, const aclTensor* context, const aclIntArray* maxOutShape, int64_t tokenDtype,
                 int64_t needSchedule, int64_t layerNum, bool syncFlag, const array<aclTensor*, kOutputNum>& outputs)
{
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus ret = ACLNN_SUCCESS;
    if (api == Api::kV1) {
        ret = aclnnFfnWorkerBatchingGetWorkspaceSize(context, kExperts, maxOutShape, tokenDtype, needSchedule, layerNum,
                                                     outputs[0], outputs[1], outputs[2], outputs[3], outputs[4],
                                                     outputs[5], outputs[6], outputs[7], &workspaceSize, &executor);
    } else {
        ret = aclnnFfnWorkerBatchingV2GetWorkspaceSize(
            context, kExperts, maxOutShape, tokenDtype, needSchedule, layerNum, syncFlag, outputs[0], outputs[1],
            outputs[2], outputs[3], outputs[4], outputs[5], outputs[6], outputs[7], &workspaceSize, &executor);
    }
    delete executor;
    return ret;
}

aclnnStatus CallWithOutputs(Api api, const Outputs& outputs, int64_t tokenDtype, int64_t needSchedule = 0,
                            int64_t layerNum = 1, bool syncFlag = false)
{
    auto context = TensorDesc({1024}, ACL_INT8, ACL_FORMAT_ND).ToAclType();
    auto maxOutShape = MakeMaxOutShape();
    auto held = HoldOutputs(outputs);
    return Call(api, context.get(), maxOutShape.get(), tokenDtype, needSchedule, layerNum, syncFlag, RawOutputs(held));
}
} // namespace

class AclnnFfnWorkerBatchingTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "AclnnFfnWorkerBatchingTest SetUp" << endl;
    }

    static void TearDownTestCase()
    {
        cout << "AclnnFfnWorkerBatchingTest TearDown" << endl;
    }
};

void ExpectNotRejectedByAclnnChecks(Api api, const Outputs& outputs, int64_t tokenDtype, int64_t needSchedule,
                                    int64_t layerNum, bool syncFlag)
{
    const aclnnStatus ret = CallWithOutputs(api, outputs, tokenDtype, needSchedule, layerNum, syncFlag);
    EXPECT_NE(ret, ACLNN_ERR_PARAM_NULLPTR);
    EXPECT_NE(ret, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(AclnnFfnWorkerBatchingTest, ascend950_v1_norm_each_token_dtype_not_rejected)
{
    for (int64_t tokenDtype = 0; tokenDtype <= 5; ++tokenDtype) {
        ExpectNotRejectedByAclnnChecks(Api::kV1, MakeOutputs(tokenDtype), tokenDtype, 0, 1, false);
    }
}

TEST_F(AclnnFfnWorkerBatchingTest, ascend950_v2_norm_each_token_dtype_not_rejected)
{
    for (int64_t tokenDtype = 0; tokenDtype <= 5; ++tokenDtype) {
        ExpectNotRejectedByAclnnChecks(Api::kV2, MakeOutputs(tokenDtype), tokenDtype, 0, 1, false);
    }
}

TEST_F(AclnnFfnWorkerBatchingTest, ascend950_v2_recv_each_token_dtype_not_rejected)
{
    for (int64_t tokenDtype = 0; tokenDtype <= 5; ++tokenDtype) {
        ExpectNotRejectedByAclnnChecks(Api::kV2, MakeOutputs(tokenDtype), tokenDtype, 1, 2, true);
    }
}

TEST_F(AclnnFfnWorkerBatchingTest, schedule_context_nullptr)
{
    auto maxOutShape = MakeMaxOutShape();
    auto held = HoldOutputs(MakeOutputs(0));
    for (Api api : kApis) {
        EXPECT_EQ(Call(api, nullptr, maxOutShape.get(), 0, 0, 1, false, RawOutputs(held)), ACLNN_ERR_PARAM_NULLPTR);
    }
}

TEST_F(AclnnFfnWorkerBatchingTest, each_output_nullptr)
{
    auto context = TensorDesc({1024}, ACL_INT8, ACL_FORMAT_ND).ToAclType();
    auto maxOutShape = MakeMaxOutShape();
    for (size_t i = 0; i < kOutputNum; ++i) {
        auto held = HoldOutputs(MakeOutputs(0));
        held[i].reset();
        for (Api api : kApis) {
            EXPECT_EQ(Call(api, context.get(), maxOutShape.get(), 0, 0, 1, false, RawOutputs(held)),
                      ACLNN_ERR_PARAM_NULLPTR)
                << "output " << i;
        }
    }
}

TEST_F(AclnnFfnWorkerBatchingTest, schedule_context_non_contiguous)
{
    auto context = MakeTensor({1024}, ACL_INT8, true).ToAclType();
    auto maxOutShape = MakeMaxOutShape();
    auto held = HoldOutputs(MakeOutputs(0));
    for (Api api : kApis) {
        EXPECT_EQ(Call(api, context.get(), maxOutShape.get(), 0, 0, 1, false, RawOutputs(held)),
                  ACLNN_ERR_PARAM_INVALID);
    }
}

TEST_F(AclnnFfnWorkerBatchingTest, each_multi_element_output_non_contiguous)
{
    for (size_t i = 0; i < kOutActualTokenNum; ++i) {
        for (int64_t tokenDtype : {0, 3}) {
            const Outputs outputs = MakeOutputs(tokenDtype, i, {}, true);
            for (Api api : kApis) {
                EXPECT_EQ(CallWithOutputs(api, outputs, tokenDtype), ACLNN_ERR_PARAM_INVALID)
                    << "output " << i << " tokenDtype " << tokenDtype;
            }
        }
    }
}

TEST_F(AclnnFfnWorkerBatchingTest, each_output_shape_mismatch)
{
    for (size_t i = 0; i < kOutputNum; ++i) {
        vector<int64_t> wrongDims = DefaultOutputDims(i, 0);
        wrongDims.front() += 1;
        const Outputs outputs = MakeOutputs(0, i, wrongDims);
        for (Api api : kApis) {
            EXPECT_EQ(CallWithOutputs(api, outputs, 0), ACLNN_ERR_PARAM_INVALID) << "output " << i;
        }
    }
}

TEST_F(AclnnFfnWorkerBatchingTest, dynamic_scale_shape_follows_token_dtype)
{
    for (int64_t tokenDtype = 0; tokenDtype <= 5; ++tokenDtype) {
        const vector<int64_t> wrongScale = tokenDtype >= 3 ? vector<int64_t>{kY} : vector<int64_t>{kY, (kH + 31) / 32};
        const Outputs outputs = MakeOutputs(tokenDtype, kOutDynamicScale, wrongScale);
        for (Api api : kApis) {
            EXPECT_EQ(CallWithOutputs(api, outputs, tokenDtype), ACLNN_ERR_PARAM_INVALID) << tokenDtype;
        }
    }
}
