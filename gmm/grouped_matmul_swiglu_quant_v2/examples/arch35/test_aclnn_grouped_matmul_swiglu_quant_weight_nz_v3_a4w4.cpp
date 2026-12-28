/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <cstdio>
#include <cstring>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_grouped_matmul_swiglu_quant_weight_nz_v3.h"

namespace {
constexpr int64_t EXPERTS = 1;
constexpr int64_t TOKENS = 32;
constexpr int64_t INPUT_K = 128;
constexpr int64_t OUTPUT_N = 128;
constexpr int64_t PAIR = 2;
constexpr int64_t SCALE_BLOCK = 64;
constexpr int64_t NZ_K = 16;
constexpr int64_t NZ_N = 64;
constexpr int64_t SCALE_K = INPUT_K / SCALE_BLOCK;
constexpr int64_t MX_DEQUANT = 2;
constexpr int64_t SPLIT_SWIGLU = 2;
constexpr uint8_t PACKED_FP4_ONE = 0x22;
constexpr uint8_t SCALE_ONE = 127;
constexpr double CLAMP_LIMIT = 7.0;
constexpr double GLU_ALPHA = 1.702;
constexpr double GLU_BIAS = 1.0;

bool CheckStatus(const char* operation, int32_t status)
{
    if (status != ACL_SUCCESS) {
        std::printf("%s failed: %d\n", operation, status);
        const char* message = aclGetRecentErrMsg();
        if (message != nullptr) {
            std::printf("%s\n", message);
        }
        return false;
    }
    return true;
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
                  aclDataType dtype, aclFormat format, TensorResource& resource)
{
    const size_t bytes = host.size() * sizeof(T);
    auto ret = aclrtMalloc(&resource.device, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret == ACL_SUCCESS) {
        ret = aclrtMemcpy(resource.device, bytes, host.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE);
    }
    if (ret != ACL_SUCCESS) {
        std::printf("CreateTensor memory operation failed: %d\n", ret);
        return false;
    }
    std::vector<int64_t> strides(view.size(), 1);
    for (size_t i = view.size() - 1; i > 0; --i) {
        strides[i - 1] = strides[i] * view[i];
    }
    resource.tensor = aclCreateTensor(view.data(), view.size(), dtype, strides.data(), 0, format, storage.data(),
                                      storage.size(), resource.device);
    if (resource.tensor == nullptr) {
        std::printf("aclCreateTensor failed: dtype=%d, format=%d, rank=%zu\n", dtype, format, view.size());
    }
    return resource.tensor != nullptr;
}

bool CreateInputs(TensorResource& x, TensorResource& xScale, TensorResource& groups, TensorResource& weight,
                  TensorResource& weightScale, TensorResource& y, TensorResource& yScale, bool bf16Output)
{
    // Every FP4 nibble encodes 1. Constant weights have identical ND and NZ byte contents.
    std::vector<uint8_t> xHost(TOKENS * INPUT_K / PAIR, PACKED_FP4_ONE);
    std::vector<uint8_t> weightHost(EXPERTS * INPUT_K * OUTPUT_N / PAIR, PACKED_FP4_ONE);
    std::vector<uint8_t> xScaleHost(TOKENS * SCALE_K * PAIR, SCALE_ONE);
    std::vector<uint8_t> weightScaleHost(EXPERTS * SCALE_K * OUTPUT_N * PAIR, SCALE_ONE);
    std::vector<int64_t> groupHost = {TOKENS};
    bool ok =
        CreateTensor(xHost, {TOKENS, INPUT_K}, {TOKENS, INPUT_K}, ACL_FLOAT4_E2M1, ACL_FORMAT_ND, x) &&
        CreateTensor(xScaleHost, {TOKENS, SCALE_K, PAIR}, {TOKENS, SCALE_K, PAIR}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND,
                     xScale) &&
        CreateTensor(groupHost, {EXPERTS}, {EXPERTS}, ACL_INT64, ACL_FORMAT_ND, groups) &&
        CreateTensor(weightHost, {EXPERTS, INPUT_K, OUTPUT_N}, {EXPERTS, OUTPUT_N / NZ_N, INPUT_K / NZ_K, NZ_K, NZ_N},
                     ACL_FLOAT4_E2M1, ACL_FORMAT_FRACTAL_NZ, weight) &&
        CreateTensor(weightScaleHost, {EXPERTS, SCALE_K, OUTPUT_N, PAIR}, {EXPERTS, SCALE_K, OUTPUT_N, PAIR},
                     ACL_FLOAT8_E8M0, ACL_FORMAT_ND, weightScale);
    if (!ok) {
        return false;
    }
    const std::vector<int64_t> outputShape = {TOKENS, OUTPUT_N / PAIR};
    if (bf16Output) {
        ok = CreateTensor(std::vector<uint16_t>(TOKENS * OUTPUT_N / PAIR), outputShape, outputShape, ACL_BF16,
                          ACL_FORMAT_ND, y);
    } else {
        const std::vector<int64_t> scaleShape = {TOKENS, OUTPUT_N / 128, PAIR};
        ok = CreateTensor(std::vector<uint8_t>(TOKENS * OUTPUT_N / PAIR), outputShape, outputShape, ACL_FLOAT8_E4M3FN,
                          ACL_FORMAT_ND, y) &&
             CreateTensor(std::vector<uint8_t>(TOKENS * (OUTPUT_N / 128) * PAIR), scaleShape, scaleShape,
                          ACL_FLOAT8_E8M0, ACL_FORMAT_ND, yScale);
    }
    if (!ok) {
        return false;
    }
    weight.list = aclCreateTensorList(&weight.tensor, 1);
    weightScale.list = aclCreateTensorList(&weightScale.tensor, 1);
    if (weight.list == nullptr || weightScale.list == nullptr) {
        std::printf("aclCreateTensorList failed: weight=%p, weightScale=%p\n", static_cast<void*>(weight.list),
                    static_cast<void*>(weightScale.list));
    }
    return weight.list != nullptr && weightScale.list != nullptr;
}

bool CheckOutput(const TensorResource& y, const TensorResource& yScale)
{
    std::vector<uint8_t> output(TOKENS * OUTPUT_N / PAIR);
    const size_t bytes = output.size() * sizeof(uint8_t);
    auto ret = aclrtMemcpy(output.data(), bytes, y.device, bytes, ACL_MEMCPY_DEVICE_TO_HOST);
    if (ret != ACL_SUCCESS) {
        std::printf("Copy output failed: %d\n", ret);
        return false;
    }
    std::vector<uint8_t> scales(TOKENS * (OUTPUT_N / 128) * PAIR);
    ret = aclrtMemcpy(scales.data(), scales.size(), yScale.device, scales.size(), ACL_MEMCPY_DEVICE_TO_HOST);
    if (ret != ACL_SUCCESS) {
        return false;
    }
    // The uniform dot product is 128. Mode 2 clamps both inputs to 7; the
    // activation rounds to BF16 56, encoded as E4M3FN 448 with E8M0 scale 2^-3.
    constexpr uint8_t expectedOutput = 0x7E;
    constexpr uint8_t expectedScale = 124;
    for (size_t i = 0; i < output.size(); ++i) {
        if (output[i] != expectedOutput) {
            std::printf("FP8 output mismatch at %zu: got 0x%02x, expected 0x%02x\n", i,
                        static_cast<unsigned>(output[i]), static_cast<unsigned>(expectedOutput));
            return false;
        }
    }
    for (size_t i = 0; i < scales.size(); ++i) {
        if (scales[i] != expectedScale) {
            std::printf("E8M0 scale mismatch at %zu: got %u, expected %u\n", i, static_cast<unsigned>(scales[i]),
                        static_cast<unsigned>(expectedScale));
            return false;
        }
    }
    std::printf("GroupedMatmulSwigluQuantWeightNzV3 passed: FP8 shape [%ld, %ld]\n", TOKENS, OUTPUT_N / PAIR);
    return true;
}

bool CheckBf16Output(const TensorResource& y, int64_t mode)
{
    std::vector<uint16_t> output(TOKENS * OUTPUT_N / PAIR);
    const size_t bytes = output.size() * sizeof(uint16_t);
    if (!CheckStatus("Copy BF16 output",
                     aclrtMemcpy(output.data(), bytes, y.device, bytes, ACL_MEMCPY_DEVICE_TO_HOST))) {
        return false;
    }
    // Mode 0 yields 128 * 128; mode 2 rounds its clamped result to 56.
    const uint16_t expected = mode == 0 ? 0x4680 : 0x4260;
    for (uint16_t actual : output) {
        if (actual != expected) {
            std::printf("BF16 mode %ld: got 0x%04x, expected 0x%04x\n", mode, static_cast<unsigned>(actual),
                        static_cast<unsigned>(expected));
            return false;
        }
    }
    std::printf("Legacy BF16 mode %ld passed\n", mode);
    return true;
}

bool RunExample(aclrtStream stream, bool bf16Output, int64_t mode)
{
    TensorResource x, xScale, groups, weight, weightScale, y, yScale;
    if (!CreateInputs(x, xScale, groups, weight, weightScale, y, yScale, bf16Output)) {
        std::printf("CreateInputs failed\n");
        return false;
    }
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    auto ret = aclnnGroupedMatmulSwigluQuantWeightNzV3GetWorkspaceSize(
        x.tensor, weight.list, weightScale.list, nullptr, nullptr, xScale.tensor, nullptr, groups.tensor, MX_DEQUANT, 0,
        MX_DEQUANT, 1, nullptr, mode, CLAMP_LIMIT, GLU_ALPHA, GLU_BIAS, "rint", 0, 0.0, y.tensor, yScale.tensor,
        &workspaceSize, &executor);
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
    if (ret == ACL_SUCCESS) {
        ret = aclnnGroupedMatmulSwigluQuantWeightNzV3(workspace.device, workspaceSize, executor, stream);
    }
    // Drain issued work before releasing tensors, including the API error path.
    auto syncRet = aclrtSynchronizeStream(stream);
    if (ret != ACL_SUCCESS || syncRet != ACL_SUCCESS) {
        std::printf("Run failed: ACLNN=%d, synchronize=%d\n", ret, syncRet);
        return false;
    }
    return bf16Output ? CheckBf16Output(y, mode) : CheckOutput(y, yScale);
}
} // namespace

int main(int argc, char** argv)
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
        ok = RunExample(stream, false, SPLIT_SWIGLU);
        if (ok && argc == 2 && std::strcmp(argv[1], "--check-legacy-bf16") == 0) {
            ok = RunExample(stream, true, 0) && RunExample(stream, true, SPLIT_SWIGLU);
        }
        ok = CheckStatus("aclrtDestroyStream", aclrtDestroyStream(stream)) && ok;
    }
    ok = CheckStatus("aclrtResetDevice", aclrtResetDevice(deviceId)) && ok;
    ok = CheckStatus("aclFinalize", aclFinalize()) && ok;
    return ok ? 0 : 1;
}
