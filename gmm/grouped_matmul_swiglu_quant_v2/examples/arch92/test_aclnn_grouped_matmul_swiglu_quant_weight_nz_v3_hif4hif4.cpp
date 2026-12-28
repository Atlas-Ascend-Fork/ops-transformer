/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <cstdint>
#include <cstdio>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_grouped_matmul_swiglu_quant_weight_nz_v3.h"

namespace {
constexpr int64_t EXPERTS = 2;
constexpr int64_t TOKENS = 33;
constexpr int64_t FIRST_GROUP_TOKENS = 1;
constexpr int64_t INPUT_K = 64;
constexpr int64_t OUTPUT_N = 128;
constexpr int64_t SWIGLU_SPLIT = 2;
constexpr int64_t OUT_N = OUTPUT_N / SWIGLU_SPLIT;
constexpr int64_t SCALE_BLOCK = 64;
constexpr int64_t SCALE_K = INPUT_K / SCALE_BLOCK;
constexpr int64_t OUT_SCALE_N = OUT_N / SCALE_BLOCK;
constexpr int64_t HIF4_SCALE_PAIR = 1;
constexpr int64_t NZ_K0 = 16;
constexpr int64_t FP4_C0 = 64;
constexpr int64_t PACKED_VALUES = 2;
constexpr int64_t HIF4_MODE = 3;
constexpr int64_t SPLIT_SWIGLU = 2;
constexpr int64_t GROUP_LIST_COUNTS = 1;
// ACL descriptor IDs compatible with older SDK headers.
constexpr aclDataType HIFLOAT4 = static_cast<aclDataType>(42);
constexpr aclDataType HIFLOAT4_SCALE = static_cast<aclDataType>(43);
constexpr uint8_t PACKED_HIF4_ONE = 0x44;
constexpr uint32_t HIF4_SCALE_ONE = 0x000000c0;
constexpr uint8_t PACKED_HIF4_OUTPUT = 0x66;
constexpr uint32_t HIF4_OUTPUT_SCALE = 0xffffffb5;
constexpr uint8_t OUTPUT_SENTINEL = 0xcd;
constexpr uint32_t SCALE_SENTINEL = 0xcdcdcdcd;
constexpr double CLAMP_LIMIT = 1.0;
constexpr double GLU_ALPHA = 0.0;
constexpr double GLU_BIAS = 1.0;

bool CheckStatus(const char* operation, int32_t status)
{
    if (status == ACL_SUCCESS) {
        return true;
    }
    std::printf("%s failed: %d\n", operation, status);
    const char* message = aclGetRecentErrMsg();
    if (message != nullptr) {
        std::printf("%s\n", message);
    }
    return false;
}

struct TensorResource {
    void* device = nullptr;
    aclTensor* tensor = nullptr;
    aclTensorList* list = nullptr;

    ~TensorResource()
    {
        if (list != nullptr) {
            aclDestroyTensorList(list);
        } else if (tensor != nullptr) {
            aclDestroyTensor(tensor);
        }
        if (device != nullptr) {
            aclrtFree(device);
        }
    }
};

struct Workspace {
    void* device = nullptr;

    ~Workspace()
    {
        if (device != nullptr) {
            aclrtFree(device);
        }
    }
};

template <typename T>
bool CreateTensor(const std::vector<T>& host, const std::vector<int64_t>& view, const std::vector<int64_t>& storage,
                  aclDataType dtype, aclFormat format, TensorResource& resource,
                  const std::vector<int64_t>& customStrides = {})
{
    const size_t bytes = host.size() * sizeof(T);
    if (!CheckStatus("aclrtMalloc", aclrtMalloc(&resource.device, bytes, ACL_MEM_MALLOC_HUGE_FIRST)) ||
        !CheckStatus("aclrtMemcpy",
                     aclrtMemcpy(resource.device, bytes, host.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE))) {
        return false;
    }
    std::vector<int64_t> strides(view.size(), 1);
    for (size_t i = view.size() - 1; i > 0; --i) {
        strides[i - 1] = strides[i] * view[i];
    }
    if (!customStrides.empty()) {
        strides = customStrides;
    }
    resource.tensor = aclCreateTensor(view.data(), view.size(), dtype, strides.data(), 0, format, storage.data(),
                                      storage.size(), resource.device);
    if (resource.tensor == nullptr) {
        std::printf("aclCreateTensor failed: dtype=%d, format=%d, rank=%zu\n", dtype, format, view.size());
        return false;
    }
    return true;
}

template <typename T>
bool CheckBuffer(const char* name, const TensorResource& tensor, size_t count, T expected)
{
    std::vector<T> host(count);
    const size_t bytes = count * sizeof(T);
    if (!CheckStatus(name, aclrtMemcpy(host.data(), bytes, tensor.device, bytes, ACL_MEMCPY_DEVICE_TO_HOST))) {
        return false;
    }
    for (size_t i = 0; i < count; ++i) {
        if (host[i] != expected) {
            std::printf("%s mismatch at %zu: got 0x%x, expected 0x%x\n", name, i, static_cast<unsigned>(host[i]),
                        static_cast<unsigned>(expected));
            return false;
        }
    }
    return true;
}

bool CreateInputs(TensorResource& x, TensorResource& xScale, TensorResource& groups, TensorResource& weight,
                  TensorResource& weightScale, TensorResource& y, TensorResource& yScale)
{
    // Uniform +1 payloads have identical byte layouts in ND and transposed FRACTAL_NZ.
    const std::vector<uint8_t> xHost(TOKENS * INPUT_K / PACKED_VALUES, PACKED_HIF4_ONE);
    const std::vector<uint8_t> weightHost(EXPERTS * INPUT_K * OUTPUT_N / PACKED_VALUES, PACKED_HIF4_ONE);
    const std::vector<uint32_t> xScaleHost(TOKENS * SCALE_K * HIF4_SCALE_PAIR, HIF4_SCALE_ONE);
    const std::vector<uint32_t> weightScaleHost(EXPERTS * SCALE_K * OUTPUT_N * HIF4_SCALE_PAIR, HIF4_SCALE_ONE);
    const std::vector<int64_t> groupHost = {FIRST_GROUP_TOKENS, TOKENS - FIRST_GROUP_TOKENS};
    const std::vector<uint8_t> yHost(TOKENS * OUT_N / PACKED_VALUES, OUTPUT_SENTINEL);
    const std::vector<uint32_t> yScaleHost(TOKENS * OUT_SCALE_N * HIF4_SCALE_PAIR, SCALE_SENTINEL);

    const std::vector<int64_t> weightView = {EXPERTS, INPUT_K, OUTPUT_N};
    const std::vector<int64_t> weightStorage = {EXPERTS, INPUT_K / FP4_C0, OUTPUT_N / NZ_K0, NZ_K0, FP4_C0};
    const std::vector<int64_t> weightStrides = {INPUT_K * OUTPUT_N, 1, INPUT_K};
    const std::vector<int64_t> weightScaleView = {EXPERTS, SCALE_K, OUTPUT_N, HIF4_SCALE_PAIR};
    const std::vector<int64_t> weightScaleStorage = {EXPERTS, OUTPUT_N, SCALE_K, HIF4_SCALE_PAIR};
    const std::vector<int64_t> weightScaleStrides = {OUTPUT_N * SCALE_K * HIF4_SCALE_PAIR, HIF4_SCALE_PAIR,
                                                     SCALE_K * HIF4_SCALE_PAIR, 1};

    bool ok =
        CreateTensor(xHost, {TOKENS, INPUT_K}, {TOKENS, INPUT_K}, HIFLOAT4, ACL_FORMAT_ND, x) &&
        CreateTensor(xScaleHost, {TOKENS, SCALE_K, HIF4_SCALE_PAIR}, {TOKENS, SCALE_K, HIF4_SCALE_PAIR}, HIFLOAT4_SCALE,
                     ACL_FORMAT_ND, xScale) &&
        CreateTensor(groupHost, {EXPERTS}, {EXPERTS}, ACL_INT64, ACL_FORMAT_ND, groups) &&
        CreateTensor(weightHost, weightView, weightStorage, HIFLOAT4, ACL_FORMAT_FRACTAL_NZ, weight, weightStrides) &&
        CreateTensor(weightScaleHost, weightScaleView, weightScaleStorage, HIFLOAT4_SCALE, ACL_FORMAT_ND, weightScale,
                     weightScaleStrides) &&
        CreateTensor(yHost, {TOKENS, OUT_N}, {TOKENS, OUT_N}, HIFLOAT4, ACL_FORMAT_ND, y) &&
        CreateTensor(yScaleHost, {TOKENS, OUT_SCALE_N, HIF4_SCALE_PAIR}, {TOKENS, OUT_SCALE_N, HIF4_SCALE_PAIR},
                     HIFLOAT4_SCALE, ACL_FORMAT_ND, yScale);
    if (!ok) {
        return false;
    }
    weight.list = aclCreateTensorList(&weight.tensor, 1);
    weightScale.list = aclCreateTensorList(&weightScale.tensor, 1);
    if (weight.list == nullptr || weightScale.list == nullptr) {
        std::printf("aclCreateTensorList failed\n");
        return false;
    }
    return true;
}

bool RunExample(aclrtStream stream)
{
    TensorResource x, xScale, groups, weight, weightScale, y, yScale;
    if (!CreateInputs(x, xScale, groups, weight, weightScale, y, yScale)) {
        std::printf("CreateInputs failed\n");
        return false;
    }
    // With unit inputs/scales, the dot product equals K. Clamp to 1, alpha=0,
    // and bias=1 produce an exact SwiGLU output of 1 before HIF4 quantization.
    // HIF4 encodes unit output as 0x66 with E6M2 base 0xb5 and sub-exponents set.
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    auto ret = aclnnGroupedMatmulSwigluQuantWeightNzV3GetWorkspaceSize(
        x.tensor, weight.list, weightScale.list, nullptr, nullptr, xScale.tensor, nullptr, groups.tensor, HIF4_MODE,
        ACL_FLOAT, HIF4_MODE, GROUP_LIST_COUNTS, nullptr, SPLIT_SWIGLU, CLAMP_LIMIT, GLU_ALPHA, GLU_BIAS, "rint", 0,
        0.0, y.tensor, yScale.tensor, &workspaceSize, &executor);
    Workspace workspace;
    if (ret == ACL_SUCCESS && workspaceSize > 0) {
        ret = aclrtMalloc(&workspace.device, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    }
    if (!CheckStatus("GetWorkspaceSize or workspace allocation", ret)) {
        if (executor != nullptr) {
            CheckStatus("aclDestroyAclOpExecutor", aclDestroyAclOpExecutor(executor));
        }
        return false;
    }
    ret = aclnnGroupedMatmulSwigluQuantWeightNzV3(workspace.device, workspaceSize, executor, stream);
    const auto syncRet = aclrtSynchronizeStream(stream);
    if (!CheckStatus("aclnnGroupedMatmulSwigluQuantWeightNzV3", ret) ||
        !CheckStatus("aclrtSynchronizeStream", syncRet)) {
        return false;
    }
    const bool ok = CheckBuffer("output", y, TOKENS * OUT_N / PACKED_VALUES, PACKED_HIF4_OUTPUT) &&
                    CheckBuffer("outputScale", yScale, TOKENS * OUT_SCALE_N * HIF4_SCALE_PAIR, HIF4_OUTPUT_SCALE);
    if (ok) {
        std::printf("GroupedMatmulSwigluQuantWeightNzV3 HIF4HIF4 passed: HIF4 shape [%ld, %ld]\n", TOKENS, OUT_N);
    }
    return ok;
}
} // namespace

int main()
{
    constexpr int32_t deviceId = 0;
    if (!CheckStatus("aclInit", aclInit(nullptr))) {
        return 1;
    }
    if (!CheckStatus("aclrtSetDevice", aclrtSetDevice(deviceId))) {
        CheckStatus("aclFinalize", aclFinalize());
        return 1;
    }
    aclrtStream stream = nullptr;
    bool ok = CheckStatus("aclrtCreateStream", aclrtCreateStream(&stream));
    if (ok) {
        ok = RunExample(stream);
        ok = CheckStatus("aclrtDestroyStream", aclrtDestroyStream(stream)) && ok;
    }
    ok = CheckStatus("aclrtResetDevice", aclrtResetDevice(deviceId)) && ok;
    ok = CheckStatus("aclFinalize", aclFinalize()) && ok;
    return ok ? 0 : 1;
}
