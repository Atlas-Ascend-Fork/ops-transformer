/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include <array>
#include <dlfcn.h>
#include <memory>
#include <string>
#include <vector>

#include "experiment/metadef/common/util/error_manager/error_manager.h"
#include "gtest/gtest.h"

#include "../../../op_host/op_api/aclnn_chunk_kda_fwd.h"
#include "../../../op_host/op_api/chunk_kda_fwd.h"
#include "stub/chunk_kda_launcher_test_hook.h"
#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/tensor_desc.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_executor.h"
#include "opdev/platform.h"

namespace {
constexpr int64_t kBatch = 1;
constexpr int64_t kSeqLen = 64;
constexpr int64_t kSeqLen128 = 128;
constexpr int64_t kHeadNum = 2;
constexpr int64_t kVHeadNum = 4;
constexpr int64_t kHeadDim = 128;
constexpr int64_t kHeadDim64 = 64;
constexpr int64_t kChunkSize = 64;
constexpr size_t kOutputTensorCount = 11;
constexpr double kSafeLowerBound = -4.0;
constexpr double kScaleDim128 = 1.0 / 16.0;
constexpr double kScaleDim64 = 1.0 / 8.0;

struct AclTensorDeleter {
    void operator()(aclTensor* value) const
    {
        if (value != nullptr) {
            (void)aclDestroyTensor(value);
        }
    }
};

using AclTensorPtr = std::unique_ptr<aclTensor, AclTensorDeleter>;

AclTensorPtr MakeTensor(std::initializer_list<int64_t> shape, aclDataType dtype)
{
    auto tensor = TensorDesc(std::vector<int64_t>(shape), dtype, ACL_FORMAT_ND).ToAclType();
    return AclTensorPtr(tensor.release(), AclTensorDeleter{});
}

struct AclIntArrayDeleter {
    void operator()(aclIntArray* value) const
    {
        if (value != nullptr) {
            (void)aclDestroyIntArray(value);
        }
    }
};

using AclIntArrayPtr = std::unique_ptr<aclIntArray, AclIntArrayDeleter>;

AclIntArrayPtr MakeIntArray(std::initializer_list<int64_t> values)
{
    std::vector<int64_t> data(values);
    return AclIntArrayPtr(aclCreateIntArray(data.data(), data.size()), AclIntArrayDeleter{});
}

struct ApiCase {
    AclTensorPtr q;
    AclTensorPtr k;
    AclTensorPtr v;
    AclTensorPtr g;
    AclTensorPtr beta;
    AclTensorPtr aLog;
    AclTensorPtr dtBias;
    AclTensorPtr initialState;
    AclIntArrayPtr cuSeqlens;
    AclIntArrayPtr chunkIndices;
    const char* layout = "BSND";
    double scale = 0.125;
    int64_t chunkSize = 64;
    bool safeGate = false;
    double lowerBound = -5.0;
    bool useGateInKernel = false;
    bool stateVFirst = false;
    AclTensorPtr attnOut;
    AclTensorPtr finalStateOut;
    AclTensorPtr gkOut;
    AclTensorPtr aqkOut;
    AclTensorPtr akkOut;
    AclTensorPtr wOut;
    AclTensorPtr uOut;
    AclTensorPtr qgOut;
    AclTensorPtr kgOut;
    AclTensorPtr vNewOut;
    AclTensorPtr hOut;
};

ApiCase MakeBsndCase(int64_t b = 1, int64_t t = 64, int64_t h = 2, int64_t hv = 4, int64_t d = 64, int64_t c = 64,
                     bool withOptionals = false, bool stateVFirst = false)
{
    ApiCase apiCase;
    apiCase.layout = "BSND";
    apiCase.chunkSize = c;
    apiCase.stateVFirst = stateVFirst;
    apiCase.q = MakeTensor({b, t, h, d}, ACL_BF16);
    apiCase.k = MakeTensor({b, t, h, d}, ACL_BF16);
    apiCase.v = MakeTensor({b, t, hv, d}, ACL_BF16);
    apiCase.g = MakeTensor({b, t, hv, d}, ACL_FLOAT);
    apiCase.beta = MakeTensor({b, t, hv}, ACL_FLOAT);
    apiCase.attnOut = MakeTensor({b, t, hv, d}, ACL_BF16);
    apiCase.aqkOut = MakeTensor({b, hv, t, c}, ACL_BF16);
    apiCase.akkOut = MakeTensor({b, hv, t, c}, ACL_BF16);
    if (withOptionals) {
        const int64_t totalChunks = (t + c - 1) / c;
        apiCase.useGateInKernel = true;
        apiCase.safeGate = true;
        apiCase.lowerBound = kSafeLowerBound;
        apiCase.aLog = MakeTensor({hv}, ACL_FLOAT);
        apiCase.dtBias = MakeTensor({hv * d}, ACL_FLOAT);
        apiCase.initialState = MakeTensor({b, hv, d, d}, ACL_FLOAT);
        apiCase.finalStateOut = MakeTensor({b, hv, d, d}, ACL_FLOAT);
        apiCase.gkOut = MakeTensor({b, hv, t, d}, ACL_FLOAT);
        apiCase.wOut = MakeTensor({b, hv, t, d}, ACL_BF16);
        apiCase.uOut = MakeTensor({b, hv, t, d}, ACL_BF16);
        apiCase.qgOut = MakeTensor({b, hv, t, d}, ACL_BF16);
        apiCase.kgOut = MakeTensor({b, hv, t, d}, ACL_BF16);
        apiCase.vNewOut = MakeTensor({b, hv, t, d}, ACL_BF16);
        apiCase.hOut = MakeTensor({b, totalChunks, hv, d, d}, ACL_BF16);
    }
    return apiCase;
}

ApiCase MakeTndCase(int64_t t = 128, int64_t h = 2, int64_t hv = 4, int64_t d = 64, int64_t c = 64,
                    bool withOptionals = false, bool stateVFirst = false)
{
    ApiCase apiCase;
    apiCase.layout = "TND";
    apiCase.chunkSize = c;
    apiCase.stateVFirst = stateVFirst;
    apiCase.q = MakeTensor({t, h, d}, ACL_BF16);
    apiCase.k = MakeTensor({t, h, d}, ACL_BF16);
    apiCase.v = MakeTensor({t, hv, d}, ACL_BF16);
    apiCase.g = MakeTensor({t, hv, d}, ACL_FLOAT);
    apiCase.beta = MakeTensor({t, hv}, ACL_FLOAT);
    apiCase.cuSeqlens = MakeIntArray({0, 64, t});
    apiCase.chunkIndices = MakeIntArray({0, 0, 1, 0});
    apiCase.attnOut = MakeTensor({t, hv, d}, ACL_BF16);
    apiCase.aqkOut = MakeTensor({hv, t, c}, ACL_BF16);
    apiCase.akkOut = MakeTensor({hv, t, c}, ACL_BF16);
    if (withOptionals) {
        apiCase.initialState = MakeTensor({2, hv, d, d}, ACL_FLOAT);
        apiCase.finalStateOut = MakeTensor({2, hv, d, d}, ACL_FLOAT);
        apiCase.gkOut = MakeTensor({hv, t, d}, ACL_FLOAT);
        apiCase.wOut = MakeTensor({hv, t, d}, ACL_BF16);
        apiCase.uOut = MakeTensor({hv, t, d}, ACL_BF16);
        apiCase.qgOut = MakeTensor({hv, t, d}, ACL_BF16);
        apiCase.kgOut = MakeTensor({hv, t, d}, ACL_BF16);
        apiCase.vNewOut = MakeTensor({hv, t, d}, ACL_BF16);
        apiCase.hOut = MakeTensor({2, hv, d, d}, ACL_BF16);
    }
    return apiCase;
}

aclnnStatus InvokeApiWorkspace(const ApiCase& apiCase, uint64_t* workspaceSize, aclOpExecutor** executor)
{
    return aclnnChunkKdaFwdGetWorkspaceSize(
        apiCase.q.get(), apiCase.k.get(), apiCase.v.get(), apiCase.g.get(), apiCase.beta.get(), apiCase.aLog.get(),
        apiCase.dtBias.get(), apiCase.initialState.get(), apiCase.cuSeqlens.get(), apiCase.chunkIndices.get(),
        apiCase.layout, apiCase.scale, apiCase.chunkSize, apiCase.safeGate, apiCase.lowerBound, apiCase.useGateInKernel,
        apiCase.stateVFirst, apiCase.attnOut.get(), apiCase.finalStateOut.get(), apiCase.gkOut.get(),
        apiCase.aqkOut.get(), apiCase.akkOut.get(), apiCase.wOut.get(), apiCase.uOut.get(), apiCase.qgOut.get(),
        apiCase.kgOut.get(), apiCase.vNewOut.get(), apiCase.hOut.get(), workspaceSize, executor);
}

aclnnStatus RunApiWorkspace(const ApiCase& apiCase, bool runPhase2 = false)
{
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    const aclnnStatus ret = InvokeApiWorkspace(apiCase, &workspaceSize, &executor);
    if (ret != ACLNN_SUCCESS) {
        EXPECT_EQ(executor, nullptr);
        return ret;
    }
    EXPECT_NE(executor, nullptr);
    if (runPhase2) {
        uint64_t dummyWorkspace = 0;
        void* workspacePtr = workspaceSize > 0 ? static_cast<void*>(&dummyWorkspace) : nullptr;
        return aclnnChunkKdaFwd(workspacePtr, workspaceSize, executor, nullptr);
    }
    delete executor;
    return ret;
}

aclnnStatus RunWorkspaceCase(const std::string& layout, int64_t chunkSize, bool includeALog = true,
                             int64_t kDim = kHeadDim, int64_t vDim = kHeadDim)
{
    auto q = TensorDesc({kBatch, kSeqLen, kHeadNum, kDim}, ACL_BF16, ACL_FORMAT_ND);
    auto k = TensorDesc({kBatch, kSeqLen, kHeadNum, kDim}, ACL_BF16, ACL_FORMAT_ND);
    auto v = TensorDesc({kBatch, kSeqLen, kHeadNum, vDim}, ACL_BF16, ACL_FORMAT_ND);
    auto g = TensorDesc({kBatch, kSeqLen, kHeadNum, kDim}, ACL_FLOAT, ACL_FORMAT_ND);
    auto beta = TensorDesc({kBatch, kSeqLen, kHeadNum}, ACL_FLOAT, ACL_FORMAT_ND);
    auto aLog = TensorDesc({kHeadNum}, ACL_FLOAT, ACL_FORMAT_ND);
    auto dtBias = TensorDesc({kHeadNum * kDim}, ACL_FLOAT, ACL_FORMAT_ND);
    auto attn = TensorDesc({kBatch, kSeqLen, kHeadNum, vDim}, ACL_BF16, ACL_FORMAT_ND);
    auto aqk = TensorDesc({kBatch, kHeadNum, kSeqLen, chunkSize}, ACL_BF16, ACL_FORMAT_ND);
    auto akk = TensorDesc({kBatch, kHeadNum, kSeqLen, chunkSize}, ACL_BF16, ACL_FORMAT_ND);

    uint64_t workspaceSize = 0;
    if (includeALog) {
        auto ut =
            OP_API_UT(aclnnChunkKdaFwd,
                      INPUT(q, k, v, g, beta, aLog, dtBias, nullptr, nullptr, nullptr, layout.c_str(), 1.0 / 16.0,
                            chunkSize, true, -5.0, true, false),
                      OUTPUT(attn, nullptr, nullptr, aqk, akk, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr));
        return ut.TestGetWorkspaceSize(&workspaceSize);
    }
    auto ut = OP_API_UT(aclnnChunkKdaFwd,
                        INPUT(q, k, v, g, beta, nullptr, dtBias, nullptr, nullptr, nullptr, layout.c_str(), 1.0 / 16.0,
                              chunkSize, true, -5.0, true, false),
                        OUTPUT(attn, nullptr, nullptr, aqk, akk, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr));
    return ut.TestGetWorkspaceSize(&workspaceSize);
}

std::vector<ErrorManager::ErrorItem> DrainErrorItems()
{
    return ErrorManager::GetInstance().GetRawErrorMessages();
}

bool HasErrorCode(const std::vector<ErrorManager::ErrorItem>& items, const std::string& code)
{
    return std::any_of(items.begin(), items.end(), [&code](const auto& item) { return item.error_id == code; });
}

bool IsInnerErrorCode(const std::string& code)
{
    return code == "EZ9001" || code == "EZ9999";
}

int64_t CountInnerErrorCodes(const std::vector<ErrorManager::ErrorItem>& items)
{
    int64_t count = 0;
    for (const auto& item : items) {
        if (IsInnerErrorCode(item.error_id)) {
            ++count;
        }
    }
    return count;
}

bool HasInnerErrorCode(const std::vector<ErrorManager::ErrorItem>& items)
{
    return CountInnerErrorCodes(items) > 0;
}

using RealConvertToTensor = const aclTensor* (*)(aclOpExecutor*, const aclIntArray*, op::DataType);

RealConvertToTensor GetRealConvertToTensor()
{
    static RealConvertToTensor realConvert = []() {
        void* handle = dlopen("libnnopbase.so", RTLD_NOW | RTLD_LOCAL);
        if (handle == nullptr) {
            return static_cast<RealConvertToTensor>(nullptr);
        }
        return reinterpret_cast<RealConvertToTensor>(
            dlsym(handle, "_ZN13aclOpExecutor15ConvertToTensorEPK11aclIntArrayN2ge8DataTypeE"));
    }();
    return realConvert;
}

class ChunkKdaFwdErrorCodeTest : public testing::Test {
protected:
    void SetUp() override
    {
        op::SetPlatformSocVersion(op::SocVersion::ASCEND910B);
        chunk_kda_ut::SetNextLauncherStatus(ACLNN_SUCCESS);
        (void)DrainErrorItems();
    }

    void TearDown() override
    {
        chunk_kda_ut::ClearLauncherStatus();
        chunk_kda_ut::ClearConvertToTensorFailCall();
        (void)DrainErrorItems();
    }
};
} // namespace

const aclTensor* aclOpExecutor::ConvertToTensor(const aclIntArray* value, op::DataType dataType)
{
    if (chunk_kda_ut::ShouldFailConvertToTensor()) {
        OP_LOGE(ACLNN_ERR_INNER, "aclOpExecutor::ConvertToTensor fail.");
        return nullptr;
    }
    static const RealConvertToTensor realConvert = GetRealConvertToTensor();
    if (realConvert == nullptr) {
        return nullptr;
    }
    return realConvert(this, value, dataType);
}

TEST_F(ChunkKdaFwdErrorCodeTest, invalid_layout_reports_param_error)
{
    EXPECT_EQ(RunWorkspaceCase("INVALID", kChunkSize), ACLNN_ERR_PARAM_INVALID);
    const auto errors = DrainErrorItems();
    EXPECT_TRUE(HasErrorCode(errors, "EZ0002"));
    EXPECT_FALSE(HasInnerErrorCode(errors));
}

TEST_F(ChunkKdaFwdErrorCodeTest, invalid_chunk_size_reports_param_error)
{
    EXPECT_EQ(RunWorkspaceCase("BSND", 32), ACLNN_ERR_PARAM_INVALID);
    const auto errors = DrainErrorItems();
    EXPECT_TRUE(HasErrorCode(errors, "EZ0002"));
    EXPECT_FALSE(HasInnerErrorCode(errors));
}

TEST_F(ChunkKdaFwdErrorCodeTest, invalid_head_dimensions_report_param_error)
{
    const std::array<std::array<int64_t, 2>, 10> invalidDimensions = {{
        {8, 8},
        {17, 17},
        {128, 24},
        {24, 128},
        {129, 129},
        {144, 144},
        {144, 64},
        {64, 144},
        {256, 256},
        {128, 256},
    }};
    for (const auto& dims : invalidDimensions) {
        SCOPED_TRACE("K=" + std::to_string(dims[0]) + ", V=" + std::to_string(dims[1]));
        EXPECT_EQ(RunWorkspaceCase("BSND", kChunkSize, true, dims[0], dims[1]), ACLNN_ERR_PARAM_INVALID);
        const auto errors = DrainErrorItems();
        EXPECT_TRUE(HasErrorCode(errors, "EZ0027"));
        EXPECT_FALSE(HasInnerErrorCode(errors));
        EXPECT_TRUE(std::any_of(errors.begin(), errors.end(), [](const auto& item) {
            return item.error_message.find("must each be multiples of 16 in [16, 128]") != std::string::npos;
        }));
    }
}

TEST_F(ChunkKdaFwdErrorCodeTest, unequal_k_and_v_dimensions_succeed)
{
    const std::array<std::array<int64_t, 2>, 3> validPairs = {{{128, 64}, {64, 128}, {32, 96}}};
    for (const auto& dims : validPairs) {
        const int64_t kDim = dims[0];
        const int64_t vDim = dims[1];
        for (const bool stateVFirst : {false, true}) {
            SCOPED_TRACE("K=" + std::to_string(kDim) + ", V=" + std::to_string(vDim) +
                         ", stateVFirst=" + std::to_string(stateVFirst));
            ApiCase c;
            c.layout = "BSND";
            c.chunkSize = kChunkSize;
            c.stateVFirst = stateVFirst;
            c.useGateInKernel = true;
            c.safeGate = true;
            c.lowerBound = kSafeLowerBound;
            c.q = MakeTensor({2, 128, 2, kDim}, ACL_BF16);
            c.k = MakeTensor({2, 128, 2, kDim}, ACL_BF16);
            c.v = MakeTensor({2, 128, 4, vDim}, ACL_BF16);
            c.g = MakeTensor({2, 128, 4, kDim}, ACL_FLOAT);
            c.beta = MakeTensor({2, 128, 4}, ACL_FLOAT);
            c.aLog = MakeTensor({4}, ACL_FLOAT);
            c.dtBias = MakeTensor({4 * kDim}, ACL_FLOAT);
            const int64_t s0 = stateVFirst ? vDim : kDim;
            const int64_t s1 = stateVFirst ? kDim : vDim;
            c.initialState = MakeTensor({2, 4, s0, s1}, ACL_FLOAT);
            c.attnOut = MakeTensor({2, 128, 4, vDim}, ACL_BF16);
            c.finalStateOut = MakeTensor({2, 4, s0, s1}, ACL_FLOAT);
            c.gkOut = MakeTensor({2, 4, 128, kDim}, ACL_FLOAT);
            c.aqkOut = MakeTensor({2, 4, 128, 64}, ACL_BF16);
            c.akkOut = MakeTensor({2, 4, 128, 64}, ACL_BF16);
            c.wOut = MakeTensor({2, 4, 128, kDim}, ACL_BF16);
            c.uOut = MakeTensor({2, 4, 128, vDim}, ACL_BF16);
            c.qgOut = MakeTensor({2, 4, 128, kDim}, ACL_BF16);
            c.kgOut = MakeTensor({2, 4, 128, kDim}, ACL_BF16);
            c.vNewOut = MakeTensor({2, 4, 128, vDim}, ACL_BF16);
            c.hOut = MakeTensor({2, 2, 4, s0, s1}, ACL_BF16);
            EXPECT_EQ(RunApiWorkspace(c, false), ACLNN_SUCCESS);
            (void)DrainErrorItems();
        }
    }
}

TEST_F(ChunkKdaFwdErrorCodeTest, noncontiguous_outputs_succeed_via_view_copy)
{
    auto makeStrided = [](const std::vector<int64_t>& shape, aclDataType dtype) {
        std::vector<int64_t> storage = shape;
        storage.back() *= 2;
        std::vector<int64_t> strides(storage.size());
        int64_t stride = 2;
        for (size_t axis = storage.size(); axis-- > 0;) {
            strides[axis] = stride;
            stride *= shape[axis];
        }
        auto tensor = TensorDesc(shape, dtype, ACL_FORMAT_ND, strides, 0, storage).ToAclType();
        return AclTensorPtr(tensor.release(), AclTensorDeleter{});
    };

    // 4D BSND: every single one of the 11 outputs non-contiguous (both stateVFirst=false and true)
    for (const bool stateVFirst : {false, true}) {
        SCOPED_TRACE("BSND stateVFirst=" + std::to_string(stateVFirst));
        auto q = MakeTensor({kBatch, kSeqLen, kHeadNum, 128}, ACL_BF16);
        auto k = MakeTensor({kBatch, kSeqLen, kHeadNum, 128}, ACL_BF16);
        auto v = MakeTensor({kBatch, kSeqLen, kHeadNum, 64}, ACL_BF16);
        auto g = MakeTensor({kBatch, kSeqLen, kHeadNum, 128}, ACL_FLOAT);
        auto beta = MakeTensor({kBatch, kSeqLen, kHeadNum}, ACL_FLOAT);
        const int64_t s0 = stateVFirst ? 64 : 128;
        const int64_t s1 = stateVFirst ? 128 : 64;
        const std::array<std::vector<int64_t>, 11> shapes = {{
            {kBatch, kSeqLen, kHeadNum, 64},
            {kBatch, kHeadNum, s0, s1},
            {kBatch, kHeadNum, kSeqLen, 128},
            {kBatch, kHeadNum, kSeqLen, kChunkSize},
            {kBatch, kHeadNum, kSeqLen, kChunkSize},
            {kBatch, kHeadNum, kSeqLen, 128},
            {kBatch, kHeadNum, kSeqLen, 64},
            {kBatch, kHeadNum, kSeqLen, 128},
            {kBatch, kHeadNum, kSeqLen, 128},
            {kBatch, kHeadNum, kSeqLen, 64},
            {kBatch, 1, kHeadNum, s0, s1},
        }};
        std::array<AclTensorPtr, kOutputTensorCount> outputs;
        for (size_t index = 0; index < outputs.size(); ++index) {
            const auto dtype = index == 1 || index == 2 ? ACL_FLOAT : ACL_BF16;
            outputs[index] = makeStrided(shapes[index], dtype);
            ASSERT_NE(outputs[index].get(), nullptr);
        }
        uint64_t workspaceSize = 0;
        aclOpExecutor* executor = nullptr;
        EXPECT_EQ(
            aclnnChunkKdaFwdGetWorkspaceSize(
                q.get(), k.get(), v.get(), g.get(), beta.get(), nullptr, nullptr, nullptr, nullptr, nullptr, "BSND",
                kScaleDim128, kChunkSize, false, -5.0, false, stateVFirst, outputs[0].get(), outputs[1].get(),
                outputs[2].get(), outputs[3].get(), outputs[4].get(), outputs[5].get(), outputs[6].get(),
                outputs[7].get(), outputs[8].get(), outputs[9].get(), outputs[10].get(), &workspaceSize, &executor),
            ACLNN_SUCCESS);
        ASSERT_NE(executor, nullptr);
        delete executor;
        (void)DrainErrorItems();
    }

    // 3D TND: every single one of the 11 outputs non-contiguous (both stateVFirst=false and true)
    for (const bool stateVFirst : {false, true}) {
        SCOPED_TRACE("TND stateVFirst=" + std::to_string(stateVFirst));
        auto q = MakeTensor({kSeqLen, kHeadNum, 64}, ACL_BF16);
        auto k = MakeTensor({kSeqLen, kHeadNum, 64}, ACL_BF16);
        auto v = MakeTensor({kSeqLen, kHeadNum, 128}, ACL_BF16);
        auto g = MakeTensor({kSeqLen, kHeadNum, 64}, ACL_FLOAT);
        auto beta = MakeTensor({kSeqLen, kHeadNum}, ACL_FLOAT);
        auto cuSeqlens = MakeIntArray({0, kSeqLen});
        const int64_t s0 = stateVFirst ? 128 : 64;
        const int64_t s1 = stateVFirst ? 64 : 128;
        const std::array<std::vector<int64_t>, 11> shapes = {{
            {kSeqLen, kHeadNum, 128},
            {1, kHeadNum, s0, s1},
            {kHeadNum, kSeqLen, 64},
            {kHeadNum, kSeqLen, kChunkSize},
            {kHeadNum, kSeqLen, kChunkSize},
            {kHeadNum, kSeqLen, 64},
            {kHeadNum, kSeqLen, 128},
            {kHeadNum, kSeqLen, 64},
            {kHeadNum, kSeqLen, 64},
            {kHeadNum, kSeqLen, 128},
            {1, kHeadNum, s0, s1},
        }};
        std::array<AclTensorPtr, kOutputTensorCount> outputs;
        for (size_t index = 0; index < outputs.size(); ++index) {
            const auto dtype = index == 1 || index == 2 ? ACL_FLOAT : ACL_BF16;
            outputs[index] = makeStrided(shapes[index], dtype);
            ASSERT_NE(outputs[index].get(), nullptr);
        }
        uint64_t workspaceSize = 0;
        aclOpExecutor* executor = nullptr;
        EXPECT_EQ(
            aclnnChunkKdaFwdGetWorkspaceSize(
                q.get(), k.get(), v.get(), g.get(), beta.get(), nullptr, nullptr, nullptr, cuSeqlens.get(), nullptr,
                "TND", kScaleDim64, kChunkSize, false, -5.0, false, stateVFirst, outputs[0].get(), outputs[1].get(),
                outputs[2].get(), outputs[3].get(), outputs[4].get(), outputs[5].get(), outputs[6].get(),
                outputs[7].get(), outputs[8].get(), outputs[9].get(), outputs[10].get(), &workspaceSize, &executor),
            ACLNN_SUCCESS);
        ASSERT_NE(executor, nullptr);
        delete executor;
        (void)DrainErrorItems();
    }
}

TEST_F(ChunkKdaFwdErrorCodeTest, required_tensor_nullptr_returns_param_nullptr)
{
    std::array<AclTensorPtr, 8> tensors = {MakeTensor({kBatch, kSeqLen, kHeadNum, kHeadDim}, ACL_BF16),
                                           MakeTensor({kBatch, kSeqLen, kHeadNum, kHeadDim}, ACL_BF16),
                                           MakeTensor({kBatch, kSeqLen, kHeadNum, kHeadDim}, ACL_BF16),
                                           MakeTensor({kBatch, kSeqLen, kHeadNum, kHeadDim}, ACL_FLOAT),
                                           MakeTensor({kBatch, kSeqLen, kHeadNum}, ACL_FLOAT),
                                           MakeTensor({kBatch, kSeqLen, kHeadNum, kHeadDim}, ACL_BF16),
                                           MakeTensor({kBatch, kHeadNum, kSeqLen, kChunkSize}, ACL_BF16),
                                           MakeTensor({kBatch, kHeadNum, kSeqLen, kChunkSize}, ACL_BF16)};
    const std::array<const char*, 8> names = {"q", "k", "v", "g", "beta", "attnOut", "aqkOut", "akkOut"};
    for (size_t nullIndex = 0; nullIndex < tensors.size(); ++nullIndex) {
        SCOPED_TRACE(names[nullIndex]);
        std::array<const aclTensor*, 8> args;
        for (size_t index = 0; index < tensors.size(); ++index) {
            ASSERT_NE(tensors[index].get(), nullptr);
            args[index] = index == nullIndex ? nullptr : tensors[index].get();
        }
        uint64_t workspaceSize = 0;
        aclOpExecutor* executor = nullptr;
        EXPECT_EQ(aclnnChunkKdaFwdGetWorkspaceSize(
                      args[0], args[1], args[2], args[3], args[4], nullptr, nullptr, nullptr, nullptr, nullptr, "BSND",
                      1.0 / 16.0, kChunkSize, false, -5.0, false, false, args[5], nullptr, nullptr, args[6], args[7],
                      nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, &workspaceSize, &executor),
                  ACLNN_ERR_PARAM_NULLPTR);
        const auto errors = DrainErrorItems();
        EXPECT_TRUE(HasErrorCode(errors, "EZ0004"));
        EXPECT_FALSE(HasErrorCode(errors, "EZ1001"));
        EXPECT_FALSE(HasInnerErrorCode(errors));
    }
}

TEST_F(ChunkKdaFwdErrorCodeTest, missing_gate_input_returns_param_nullptr)
{
    EXPECT_EQ(RunWorkspaceCase("BSND", kChunkSize, false), ACLNN_ERR_PARAM_NULLPTR);
    const auto errors = DrainErrorItems();
    EXPECT_TRUE(HasErrorCode(errors, "EZ0004"));
    EXPECT_FALSE(HasErrorCode(errors, "EZ1001"));
    EXPECT_FALSE(HasInnerErrorCode(errors));
}

TEST_F(ChunkKdaFwdErrorCodeTest, launcher_failure_returns_null_outputs_without_error_report)
{
    chunk_kda_ut::SetNextLauncherStatus(ACLNN_ERR_PARAM_NULLPTR);
    auto q = MakeTensor({1}, ACL_BF16);
    auto k = MakeTensor({1}, ACL_BF16);
    auto v = MakeTensor({1}, ACL_BF16);
    auto g = MakeTensor({1}, ACL_FLOAT);
    auto beta = MakeTensor({1}, ACL_FLOAT);
    auto attn = MakeTensor({1}, ACL_BF16);
    auto aqk = MakeTensor({1}, ACL_BF16);
    auto akk = MakeTensor({1}, ACL_BF16);
    auto executor = CREATE_EXECUTOR();
    ASSERT_NE(executor.get(), nullptr);

    const auto result =
        l0op::KdaChunkForward(q.get(), k.get(), v.get(), g.get(), beta.get(), nullptr, nullptr, nullptr, nullptr,
                              nullptr, 1.0, 64, false, true, false, -5.0, attn.get(), nullptr, nullptr, aqk.get(),
                              akk.get(), nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, executor.get());

    if (chunk_kda_ut::HasPendingLauncherStatus()) {
        GTEST_SKIP() << "Launcher test hook is inactive for the linked KdaChunkForward implementation.";
    }
    EXPECT_TRUE(std::all_of(result.begin(), result.end(), [](const aclTensor* tensor) { return tensor == nullptr; }));
    EXPECT_TRUE(DrainErrorItems().empty());
}

TEST_F(ChunkKdaFwdErrorCodeTest, launcher_success_preserves_output_aliases)
{
    auto q = MakeTensor({1}, ACL_BF16);
    auto k = MakeTensor({1}, ACL_BF16);
    auto v = MakeTensor({1}, ACL_BF16);
    auto g = MakeTensor({1}, ACL_FLOAT);
    auto beta = MakeTensor({1}, ACL_FLOAT);
    std::array<AclTensorPtr, 11> outputs;
    for (auto& output : outputs) {
        output = MakeTensor({1}, ACL_FLOAT);
    }
    auto executor = CREATE_EXECUTOR();
    ASSERT_NE(executor.get(), nullptr);

    const auto result =
        l0op::KdaChunkForward(q.get(), k.get(), v.get(), g.get(), beta.get(), nullptr, nullptr, nullptr, nullptr,
                              nullptr, 1.0, 64, false, true, false, -5.0, outputs[0].get(), outputs[1].get(),
                              outputs[2].get(), outputs[3].get(), outputs[4].get(), outputs[5].get(), outputs[6].get(),
                              outputs[7].get(), outputs[8].get(), outputs[9].get(), outputs[10].get(), executor.get());

    for (size_t index = 0; index < outputs.size(); ++index) {
        EXPECT_EQ(result[index], outputs[index].get());
    }
    EXPECT_TRUE(DrainErrorItems().empty());
}

TEST_F(ChunkKdaFwdErrorCodeTest, metadata_conversion_success_preserves_output_aliases)
{
    auto q = MakeTensor({1}, ACL_BF16);
    auto k = MakeTensor({1}, ACL_BF16);
    auto v = MakeTensor({1}, ACL_BF16);
    auto g = MakeTensor({1}, ACL_FLOAT);
    auto beta = MakeTensor({1}, ACL_FLOAT);
    auto attn = MakeTensor({1}, ACL_BF16);
    auto aqk = MakeTensor({1}, ACL_BF16);
    auto akk = MakeTensor({1}, ACL_BF16);
    int64_t cuSeqlensData[] = {0, kSeqLen};
    int64_t chunkIndicesData[] = {0, 0};
    auto cuSeqlens = aclCreateIntArray(cuSeqlensData, 2);
    auto chunkIndices = aclCreateIntArray(chunkIndicesData, 2);
    ASSERT_NE(cuSeqlens, nullptr);
    ASSERT_NE(chunkIndices, nullptr);
    auto executor = CREATE_EXECUTOR();
    ASSERT_NE(executor.get(), nullptr);

    const auto result =
        l0op::KdaChunkForward(q.get(), k.get(), v.get(), g.get(), beta.get(), nullptr, nullptr, nullptr, cuSeqlens,
                              chunkIndices, 1.0, 64, false, true, false, -5.0, attn.get(), nullptr, nullptr, aqk.get(),
                              akk.get(), nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, executor.get());

    EXPECT_EQ(result[0], attn.get());
    EXPECT_EQ(result[3], aqk.get());
    EXPECT_EQ(result[4], akk.get());
    EXPECT_TRUE(DrainErrorItems().empty());
    aclDestroyIntArray(cuSeqlens);
    aclDestroyIntArray(chunkIndices);
}

TEST_F(ChunkKdaFwdErrorCodeTest, cu_seqlens_conversion_failure_preserves_lower_error)
{
    auto q = MakeTensor({1}, ACL_BF16);
    auto k = MakeTensor({1}, ACL_BF16);
    auto v = MakeTensor({1}, ACL_BF16);
    auto g = MakeTensor({1}, ACL_FLOAT);
    auto beta = MakeTensor({1}, ACL_FLOAT);
    auto attn = MakeTensor({1}, ACL_BF16);
    auto aqk = MakeTensor({1}, ACL_BF16);
    auto akk = MakeTensor({1}, ACL_BF16);
    int64_t cuSeqlensData[] = {0, kSeqLen};
    auto cuSeqlens = aclCreateIntArray(cuSeqlensData, 2);
    ASSERT_NE(cuSeqlens, nullptr);
    auto executor = CREATE_EXECUTOR();
    ASSERT_NE(executor.get(), nullptr);
    chunk_kda_ut::SetConvertToTensorFailCall(1);

    const auto result =
        l0op::KdaChunkForward(q.get(), k.get(), v.get(), g.get(), beta.get(), nullptr, nullptr, nullptr, cuSeqlens,
                              nullptr, 1.0, 64, false, true, false, -5.0, attn.get(), nullptr, nullptr, aqk.get(),
                              akk.get(), nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, executor.get());

    EXPECT_TRUE(std::all_of(result.begin(), result.end(), [](const aclTensor* tensor) { return tensor == nullptr; }));
    const auto errors = DrainErrorItems();
    EXPECT_EQ(errors.size(), 1U);
    EXPECT_EQ(CountInnerErrorCodes(errors), 1);
    EXPECT_FALSE(HasErrorCode(errors, "EZ1001"));
    aclDestroyIntArray(cuSeqlens);
}

TEST_F(ChunkKdaFwdErrorCodeTest, chunk_indices_conversion_failure_preserves_lower_error)
{
    auto q = MakeTensor({1}, ACL_BF16);
    auto k = MakeTensor({1}, ACL_BF16);
    auto v = MakeTensor({1}, ACL_BF16);
    auto g = MakeTensor({1}, ACL_FLOAT);
    auto beta = MakeTensor({1}, ACL_FLOAT);
    auto attn = MakeTensor({1}, ACL_BF16);
    auto aqk = MakeTensor({1}, ACL_BF16);
    auto akk = MakeTensor({1}, ACL_BF16);
    int64_t cuSeqlensData[] = {0, kSeqLen};
    int64_t chunkIndicesData[] = {0, 0};
    auto cuSeqlens = aclCreateIntArray(cuSeqlensData, 2);
    auto chunkIndices = aclCreateIntArray(chunkIndicesData, 2);
    ASSERT_NE(cuSeqlens, nullptr);
    ASSERT_NE(chunkIndices, nullptr);
    auto executor = CREATE_EXECUTOR();
    ASSERT_NE(executor.get(), nullptr);
    chunk_kda_ut::SetConvertToTensorFailCall(2);

    const auto result =
        l0op::KdaChunkForward(q.get(), k.get(), v.get(), g.get(), beta.get(), nullptr, nullptr, nullptr, cuSeqlens,
                              chunkIndices, 1.0, 64, false, true, false, -5.0, attn.get(), nullptr, nullptr, aqk.get(),
                              akk.get(), nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, executor.get());

    EXPECT_TRUE(std::all_of(result.begin(), result.end(), [](const aclTensor* tensor) { return tensor == nullptr; }));
    const auto errors = DrainErrorItems();
    EXPECT_EQ(errors.size(), 1U);
    EXPECT_EQ(CountInnerErrorCodes(errors), 1);
    EXPECT_FALSE(HasErrorCode(errors, "EZ1001"));
    aclDestroyIntArray(cuSeqlens);
    aclDestroyIntArray(chunkIndices);
}

TEST_F(ChunkKdaFwdErrorCodeTest, phase2_null_executor_does_not_add_internal_error)
{
    const auto ret = aclnnChunkKdaFwd(nullptr, 0, nullptr, nullptr);
    EXPECT_EQ(ret, ACLNN_ERR_INNER);
    const auto errors = DrainErrorItems();
    EXPECT_TRUE(HasErrorCode(errors, "EZ1001"));
    EXPECT_EQ(std::count_if(errors.begin(), errors.end(), [](const auto& item) { return item.error_id == "EZ1001"; }),
              1);
    EXPECT_NE(std::find_if(errors.begin(), errors.end(),
                           [](const auto& item) { return item.error_message.find("executor") != std::string::npos; }),
              errors.end());
    EXPECT_FALSE(HasInnerErrorCode(errors));
    EXPECT_FALSE(HasErrorCode(errors, "EZ9903"));
}

TEST_F(ChunkKdaFwdErrorCodeTest, bsnd_full_optionals_state_v_first_and_phase2_succeed)
{
    const ApiCase fullCase = MakeBsndCase(2, 128, 2, 4, 64, 64, true, false);
    EXPECT_EQ(RunApiWorkspace(fullCase, true), ACLNN_SUCCESS);
    (void)DrainErrorItems();

    ApiCase stateVFirstCase = MakeBsndCase(2, 128, 2, 4, 64, 128, false, true);
    stateVFirstCase.initialState = MakeTensor({2, 4, 64, 64}, ACL_FLOAT);
    stateVFirstCase.finalStateOut = MakeTensor({2, 4, 64, 64}, ACL_FLOAT);
    stateVFirstCase.hOut = MakeTensor({2, 1, 4, 64, 64}, ACL_BF16);
    EXPECT_EQ(RunApiWorkspace(stateVFirstCase, false), ACLNN_SUCCESS);
    (void)DrainErrorItems();
}

TEST_F(ChunkKdaFwdErrorCodeTest, bnsd_tnd_ntd_varlen_and_fp16_paths_succeed)
{
    // BNSD with FP16 q/k/v, BF16 g/beta, and varlen cuSeqlens + chunkIndices
    ApiCase bnsdCase;
    bnsdCase.layout = "BNSD";
    bnsdCase.chunkSize = kChunkSize;
    bnsdCase.q = MakeTensor({1, 2, 128, 64}, ACL_FLOAT16);
    bnsdCase.k = MakeTensor({1, 2, 128, 64}, ACL_FLOAT16);
    bnsdCase.v = MakeTensor({1, 4, 128, 64}, ACL_FLOAT16);
    bnsdCase.g = MakeTensor({1, 4, 128, 64}, ACL_BF16);
    bnsdCase.beta = MakeTensor({1, 4, 128}, ACL_BF16);
    bnsdCase.initialState = MakeTensor({2, 4, 64, 64}, ACL_FLOAT);
    bnsdCase.cuSeqlens = MakeIntArray({0, 64, 128});
    bnsdCase.chunkIndices = MakeIntArray({0, 0, 1, 0});
    bnsdCase.attnOut = MakeTensor({1, 128, 4, 64}, ACL_FLOAT16);
    bnsdCase.aqkOut = MakeTensor({1, 4, 128, 64}, ACL_FLOAT16);
    bnsdCase.akkOut = MakeTensor({1, 4, 128, 64}, ACL_FLOAT16);
    EXPECT_EQ(RunApiWorkspace(bnsdCase, false), ACLNN_SUCCESS);
    (void)DrainErrorItems();

    // TND with all optional outputs (stateVFirst=false and stateVFirst=true)
    EXPECT_EQ(RunApiWorkspace(MakeTndCase(kSeqLen128, kHeadNum, kVHeadNum, kHeadDim64, kChunkSize, true, false), false),
              ACLNN_SUCCESS);
    (void)DrainErrorItems();
    EXPECT_EQ(RunApiWorkspace(MakeTndCase(kSeqLen128, kHeadNum, kVHeadNum, kHeadDim64, kChunkSize, true, true), false),
              ACLNN_SUCCESS);
    (void)DrainErrorItems();

    // NTD rank-3 varlen without chunkIndices
    ApiCase ntdCase;
    ntdCase.layout = "NTD";
    ntdCase.chunkSize = kChunkSize;
    ntdCase.q = MakeTensor({2, 64, 64}, ACL_BF16);
    ntdCase.k = MakeTensor({2, 64, 64}, ACL_BF16);
    ntdCase.v = MakeTensor({4, 64, 64}, ACL_BF16);
    ntdCase.g = MakeTensor({4, 64, 64}, ACL_FLOAT);
    ntdCase.beta = MakeTensor({4, 64}, ACL_FLOAT);
    ntdCase.cuSeqlens = MakeIntArray({0, 64});
    ntdCase.attnOut = MakeTensor({64, 4, 64}, ACL_BF16);
    ntdCase.aqkOut = MakeTensor({4, 64, 64}, ACL_BF16);
    ntdCase.akkOut = MakeTensor({4, 64, 64}, ACL_BF16);
    EXPECT_EQ(RunApiWorkspace(ntdCase, false), ACLNN_SUCCESS);
    (void)DrainErrorItems();
}

TEST_F(ChunkKdaFwdErrorCodeTest, validates_null_out_args_ranks_shapes_heads_and_dtypes)
{
    // Null workspaceSize / executor output pointers
    {
        const ApiCase c = MakeBsndCase();
        uint64_t ws = 0;
        aclOpExecutor* exec = nullptr;
        EXPECT_EQ(InvokeApiWorkspace(c, nullptr, &exec), ACLNN_ERR_PARAM_NULLPTR);
        EXPECT_EQ(InvokeApiWorkspace(c, &ws, nullptr), ACLNN_ERR_PARAM_NULLPTR);
        (void)DrainErrorItems();
    }
    // Null layout
    {
        ApiCase c = MakeBsndCase();
        c.layout = nullptr;
        EXPECT_EQ(RunApiWorkspace(c), ACLNN_ERR_PARAM_INVALID);
    }
    // Rank mismatches on q/k/v/g/beta
    {
        ApiCase c = MakeBsndCase();
        c.q = MakeTensor({64, 2, 64}, ACL_BF16);
        EXPECT_EQ(RunApiWorkspace(c), ACLNN_ERR_PARAM_INVALID);
    }
    {
        ApiCase c = MakeBsndCase();
        c.k = MakeTensor({64, 2, 64}, ACL_BF16);
        EXPECT_EQ(RunApiWorkspace(c), ACLNN_ERR_PARAM_INVALID);
    }
    {
        ApiCase c = MakeBsndCase();
        c.v = MakeTensor({64, 4, 64}, ACL_BF16);
        EXPECT_EQ(RunApiWorkspace(c), ACLNN_ERR_PARAM_INVALID);
    }
    {
        ApiCase c = MakeBsndCase();
        c.g = MakeTensor({64, 4, 64}, ACL_FLOAT);
        EXPECT_EQ(RunApiWorkspace(c), ACLNN_ERR_PARAM_INVALID);
    }
    {
        ApiCase c = MakeBsndCase();
        c.beta = MakeTensor({64, 4}, ACL_FLOAT);
        EXPECT_EQ(RunApiWorkspace(c), ACLNN_ERR_PARAM_INVALID);
    }
    // q/k shape mismatch and v/g/beta shape mismatches across layouts
    {
        ApiCase c = MakeBsndCase();
        c.k = MakeTensor({1, 65, 2, 64}, ACL_BF16);
        EXPECT_EQ(RunApiWorkspace(c), ACLNN_ERR_PARAM_INVALID);
    }
    {
        ApiCase c = MakeBsndCase();
        c.g = MakeTensor({1, 65, 4, 64}, ACL_FLOAT);
        EXPECT_EQ(RunApiWorkspace(c), ACLNN_ERR_PARAM_INVALID);
    }
    {
        ApiCase c = MakeTndCase();
        c.beta = MakeTensor({129, 4}, ACL_FLOAT);
        EXPECT_EQ(RunApiWorkspace(c), ACLNN_ERR_PARAM_INVALID);
    }
    {
        ApiCase c;
        c.layout = "NTD";
        c.q = MakeTensor({2, 64, 64}, ACL_BF16);
        c.k = MakeTensor({2, 64, 64}, ACL_BF16);
        c.v = MakeTensor({4, 65, 64}, ACL_BF16);
        c.g = MakeTensor({4, 64, 64}, ACL_FLOAT);
        c.beta = MakeTensor({4, 64}, ACL_FLOAT);
        c.attnOut = MakeTensor({64, 4, 64}, ACL_BF16);
        c.aqkOut = MakeTensor({4, 64, 64}, ACL_BF16);
        c.akkOut = MakeTensor({4, 64, 64}, ACL_BF16);
        EXPECT_EQ(RunApiWorkspace(c), ACLNN_ERR_PARAM_INVALID);
    }
    {
        ApiCase c;
        c.layout = "BNSD";
        c.q = MakeTensor({1, 2, 64, 64}, ACL_BF16);
        c.k = MakeTensor({1, 2, 64, 64}, ACL_BF16);
        c.v = MakeTensor({1, 4, 65, 64}, ACL_BF16);
        c.g = MakeTensor({1, 4, 64, 64}, ACL_FLOAT);
        c.beta = MakeTensor({1, 4, 64}, ACL_FLOAT);
        c.attnOut = MakeTensor({1, 64, 4, 64}, ACL_BF16);
        c.aqkOut = MakeTensor({1, 4, 64, 64}, ACL_BF16);
        c.akkOut = MakeTensor({1, 4, 64, 64}, ACL_BF16);
        EXPECT_EQ(RunApiWorkspace(c), ACLNN_ERR_PARAM_INVALID);
    }
    // Invalid head counts (non-divisible and > 128)
    {
        ApiCase c = MakeBsndCase(1, 64, 3, 4, 64, 64);
        EXPECT_EQ(RunApiWorkspace(c), ACLNN_ERR_PARAM_INVALID);
    }
    {
        ApiCase c = MakeBsndCase(1, 64, 2, 130, 64, 64);
        EXPECT_EQ(RunApiWorkspace(c), ACLNN_ERR_PARAM_INVALID);
    }
    // Invalid input dtypes
    {
        ApiCase c = MakeBsndCase();
        c.q = MakeTensor({1, 64, 2, 64}, ACL_FLOAT);
        EXPECT_EQ(RunApiWorkspace(c), ACLNN_ERR_PARAM_INVALID);
    }
    {
        ApiCase c = MakeBsndCase();
        c.k = MakeTensor({1, 64, 2, 64}, ACL_FLOAT16);
        EXPECT_EQ(RunApiWorkspace(c), ACLNN_ERR_PARAM_INVALID);
    }
    {
        ApiCase c = MakeBsndCase();
        c.v = MakeTensor({1, 64, 4, 64}, ACL_FLOAT16);
        EXPECT_EQ(RunApiWorkspace(c), ACLNN_ERR_PARAM_INVALID);
    }
    {
        ApiCase c = MakeBsndCase();
        c.g = MakeTensor({1, 64, 4, 64}, ACL_FLOAT16);
        EXPECT_EQ(RunApiWorkspace(c), ACLNN_ERR_PARAM_INVALID);
    }
    {
        ApiCase c = MakeBsndCase();
        c.beta = MakeTensor({1, 64, 4}, ACL_FLOAT16);
        EXPECT_EQ(RunApiWorkspace(c), ACLNN_ERR_PARAM_INVALID);
    }
    {
        ApiCase c = MakeBsndCase(1, 64, 2, 4, 64, 64, true);
        c.aLog = MakeTensor({4}, ACL_BF16);
        EXPECT_EQ(RunApiWorkspace(c), ACLNN_ERR_PARAM_INVALID);
    }
    {
        ApiCase c = MakeBsndCase(1, 64, 2, 4, 64, 64, true);
        c.dtBias = MakeTensor({4 * 64}, ACL_BF16);
        EXPECT_EQ(RunApiWorkspace(c), ACLNN_ERR_PARAM_INVALID);
    }
    {
        ApiCase c = MakeBsndCase(1, 64, 2, 4, 64, 64, true);
        c.initialState = MakeTensor({1, 4, 64, 64}, ACL_BF16);
        EXPECT_EQ(RunApiWorkspace(c), ACLNN_ERR_PARAM_INVALID);
    }
    (void)DrainErrorItems();
}

TEST_F(ChunkKdaFwdErrorCodeTest, validates_varlen_gate_outputs_and_launcher_failure)
{
    // cuSeqlens errors: size < 2, start != 0, end != seqlen, decreasing, 4D batch > 1
    {
        ApiCase c = MakeBsndCase();
        c.cuSeqlens = MakeIntArray({0});
        EXPECT_EQ(RunApiWorkspace(c), ACLNN_ERR_PARAM_INVALID);
    }
    {
        ApiCase c = MakeBsndCase();
        c.cuSeqlens = MakeIntArray({1, 64});
        EXPECT_EQ(RunApiWorkspace(c), ACLNN_ERR_PARAM_INVALID);
    }
    {
        ApiCase c = MakeBsndCase();
        c.cuSeqlens = MakeIntArray({0, 63});
        EXPECT_EQ(RunApiWorkspace(c), ACLNN_ERR_PARAM_INVALID);
    }
    {
        ApiCase c = MakeBsndCase();
        c.cuSeqlens = MakeIntArray({0, 40, 30, 64});
        EXPECT_EQ(RunApiWorkspace(c), ACLNN_ERR_PARAM_INVALID);
    }
    {
        ApiCase c = MakeBsndCase(2, 64, 2, 4, 64, 64);
        c.cuSeqlens = MakeIntArray({0, 64});
        EXPECT_EQ(RunApiWorkspace(c), ACLNN_ERR_PARAM_INVALID);
    }
    // chunkIndices errors: missing cuSeqlens, wrong size, wrong order
    {
        ApiCase c = MakeBsndCase();
        c.chunkIndices = MakeIntArray({0, 0});
        EXPECT_EQ(RunApiWorkspace(c), ACLNN_ERR_PARAM_INVALID);
    }
    {
        ApiCase c = MakeTndCase();
        c.chunkIndices = MakeIntArray({0, 0});
        EXPECT_EQ(RunApiWorkspace(c), ACLNN_ERR_PARAM_INVALID);
    }
    {
        ApiCase c = MakeTndCase();
        c.chunkIndices = MakeIntArray({1, 0, 0, 0});
        EXPECT_EQ(RunApiWorkspace(c), ACLNN_ERR_PARAM_INVALID);
    }
    // initialState shape and useGateInKernel parameter checks
    {
        ApiCase c = MakeBsndCase(1, 64, 2, 4, 64, 64, true);
        c.initialState = MakeTensor({2, 4, 64, 64}, ACL_FLOAT);
        EXPECT_EQ(RunApiWorkspace(c), ACLNN_ERR_PARAM_INVALID);
    }
    {
        ApiCase c = MakeBsndCase(1, 64, 2, 4, 64, 64, true);
        c.aLog = MakeTensor({5}, ACL_FLOAT);
        EXPECT_EQ(RunApiWorkspace(c), ACLNN_ERR_PARAM_INVALID);
    }
    {
        ApiCase c = MakeBsndCase(1, 64, 2, 4, 64, 64, true);
        c.dtBias = MakeTensor({4}, ACL_FLOAT);
        EXPECT_EQ(RunApiWorkspace(c), ACLNN_ERR_PARAM_INVALID);
    }
    {
        ApiCase c = MakeBsndCase(1, 64, 2, 4, 64, 64, true);
        c.lowerBound = 0.0;
        EXPECT_EQ(RunApiWorkspace(c), ACLNN_ERR_PARAM_INVALID);
    }
    // Output shape and dtype mismatches
    {
        ApiCase c = MakeBsndCase(1, 64, 2, 4, 64, 64, true);
        c.attnOut = MakeTensor({1, 64, 4, 64}, ACL_FLOAT);
        EXPECT_EQ(RunApiWorkspace(c), ACLNN_ERR_PARAM_INVALID);
    }
    {
        ApiCase c = MakeBsndCase(1, 64, 2, 4, 64, 64, true);
        c.gkOut = MakeTensor({1, 4, 64, 64}, ACL_BF16);
        EXPECT_EQ(RunApiWorkspace(c), ACLNN_ERR_PARAM_INVALID);
    }
    {
        ApiCase c = MakeBsndCase(1, 64, 2, 4, 64, 64, true);
        c.aqkOut = MakeTensor({1, 4, 64, 64}, ACL_FLOAT);
        EXPECT_EQ(RunApiWorkspace(c), ACLNN_ERR_PARAM_INVALID);
    }
    {
        ApiCase c = MakeBsndCase(1, 64, 2, 4, 64, 64, true);
        c.wOut = MakeTensor({1, 4, 64, 64}, ACL_FLOAT);
        EXPECT_EQ(RunApiWorkspace(c), ACLNN_ERR_PARAM_INVALID);
    }
    {
        ApiCase c = MakeBsndCase(1, 64, 2, 4, 64, 64, true);
        c.uOut = MakeTensor({1, 4, 64, 64}, ACL_FLOAT);
        EXPECT_EQ(RunApiWorkspace(c), ACLNN_ERR_PARAM_INVALID);
    }
    {
        ApiCase c = MakeBsndCase(1, 64, 2, 4, 64, 64, true);
        c.hOut = MakeTensor({1, 1, 4, 64, 64}, ACL_FLOAT);
        EXPECT_EQ(RunApiWorkspace(c), ACLNN_ERR_PARAM_INVALID);
    }
    {
        ApiCase c = MakeBsndCase(1, 64, 2, 4, 64, 64, true);
        c.finalStateOut = MakeTensor({2, 4, 64, 64}, ACL_FLOAT);
        EXPECT_EQ(RunApiWorkspace(c), ACLNN_ERR_PARAM_INVALID);
    }
    {
        ApiCase c = MakeBsndCase(1, 64, 2, 4, 64, 64, true);
        c.finalStateOut = MakeTensor({1, 4, 64, 64}, ACL_BF16);
        EXPECT_EQ(RunApiWorkspace(c), ACLNN_ERR_PARAM_INVALID);
    }
    // Launcher failure propagates ACLNN_ERR_INNER_NULLPTR from GetWorkspaceSize
    {
        chunk_kda_ut::SetNextLauncherStatus(ACLNN_ERR_INNER);
        const ApiCase c = MakeBsndCase();
        EXPECT_EQ(RunApiWorkspace(c), ACLNN_ERR_INNER_NULLPTR);
    }
    (void)DrainErrorItems();
}
