/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Finalize routing WeightNzV2, FLOAT8_E4M3FN x HIFLOAT4 on Ascend 960DT.
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_grouped_matmul_finalize_routing_weight_nz_v2.h"

namespace {
constexpr int64_t E = 2;
constexpr int64_t M = 16;
constexpr int64_t K = 128;
constexpr int64_t N = 256;
constexpr int64_t Q = K / 64;
constexpr uint8_t FP8_QUARTER = 0x28;
constexpr uint8_t PACKED_HIF4 = 0x11; // Two HIFLOAT4 values of 0.25 per byte.
constexpr uint8_t MX_SCALE = 127;     // E8M0 encoding of 1.0.
static_assert(K % 64 == 0 && N % 16 == 0, "The example fills whole NZ tiles.");
constexpr uint32_t HIF4_SCALE = 0xc0; // E6M2 base 1.0 with zero sub-block exponents.

void Check(int status, const char* step)
{
    if (status != ACL_SUCCESS) {
        const char* detail = aclGetRecentErrMsg();
        throw std::runtime_error(std::string(step) + " failed with status " + std::to_string(status) +
                                 (detail == nullptr ? "" : std::string(" ") + detail));
    }
}

struct FreeDevice {
    void operator()(void* ptr) const
    {
        aclrtFree(ptr);
    }
};
using DeviceMemory = std::unique_ptr<void, FreeDevice>;
using Tensor = std::unique_ptr<aclTensor, decltype(&aclDestroyTensor)>;

DeviceMemory Allocate(size_t bytes)
{
    void* address = nullptr;
    if (bytes != 0UL) {
        Check(aclrtMalloc(&address, bytes, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc");
    }
    return DeviceMemory(address);
}

template <class T>
Tensor MakeTensor(DeviceMemory& memory, const std::vector<T>& host, aclDataType dtype, const std::vector<int64_t>& view,
                  std::vector<int64_t> strides = {}, std::vector<int64_t> storage = {},
                  aclFormat format = ACL_FORMAT_ND)
{
    const size_t bytes = host.size() * sizeof(T);
    memory = Allocate(bytes);
    Check(aclrtMemcpy(memory.get(), bytes, host.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE), "copy input");
    if (strides.empty()) {
        strides.resize(view.size(), 1);
        for (size_t i = view.size(); i > 1; --i) {
            strides[i - 2] = strides[i - 1] * view[i - 1];
        }
    }
    if (storage.empty()) {
        storage = view;
    }
    Tensor tensor(aclCreateTensor(view.data(), view.size(), dtype, strides.data(), 0, format, storage.data(),
                                  storage.size(), memory.get()),
                  aclDestroyTensor);
    if (!tensor) {
        throw std::runtime_error("aclCreateTensor failed");
    }
    return tensor;
}

void Run(aclrtStream stream)
{
    DeviceMemory xMem, weightMem, scaleMem, tokenMem, groupMem, sharedMem, logitMem, indexMem, outMem;
    auto x = MakeTensor(xMem, std::vector<uint8_t>(M * K, FP8_QUARTER), ACL_FLOAT8_E4M3FN, {M, K});
    // With transposeX2=true the view is [E,N,K]. All packed values are identical, so fill the NZ tiles directly.
    auto weight = MakeTensor(weightMem, std::vector<uint8_t>(E * N * K / 2, PACKED_HIF4), ACL_HIFLOAT4, {E, N, K}, {},
                             {E, K / 64, N / 16, 16, 64}, ACL_FORMAT_FRACTAL_NZ);
    auto scale = MakeTensor(scaleMem, std::vector<uint32_t>(E * N * Q, HIF4_SCALE), ACL_HIFLOAT4_SCALE, {E, N, Q, 1});
    auto token = MakeTensor(tokenMem, std::vector<uint8_t>(M * Q * 2, MX_SCALE), ACL_FLOAT8_E8M0, {M, Q, 2});

    // Route one row from each expert to each output row with equal weights.
    constexpr int64_t batch = M / E;
    auto groups = MakeTensor(groupMem, std::vector<int64_t>{batch, M}, ACL_INT64, {E});
    auto shared = MakeTensor(sharedMem, std::vector<uint16_t>(batch * N, 0x3e80), ACL_BF16, {batch, N});
    auto logit = MakeTensor(logitMem, std::vector<float>(M, 0.5F), ACL_FLOAT, {M});
    std::vector<int64_t> rows(M);
    for (int64_t i = 0; i < M; ++i) {
        rows[i] = i % batch;
    }
    auto index = MakeTensor(indexMem, rows, ACL_INT64, {M});
    std::vector<float> result(batch * N);
    auto out = MakeTensor(outMem, result, ACL_FLOAT, {batch, N});
    constexpr bool transposeX2 = true;
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    Check(aclnnGroupedMatmulFinalizeRoutingWeightNzV2GetWorkspaceSize(
              x.get(), weight.get(), scale.get(), nullptr, nullptr, nullptr, nullptr, token.get(), groups.get(),
              shared.get(), logit.get(), index.get(), 0, 1.0F, 0, false, transposeX2, 0, nullptr, out.get(),
              &workspaceSize, &executor),
          "aclnnGroupedMatmulFinalizeRoutingWeightNzV2GetWorkspaceSize");
    auto workspace = Allocate(workspaceSize);
    Check(aclnnGroupedMatmulFinalizeRoutingWeightNzV2(workspace.get(), workspaceSize, executor, stream),
          "aclnnGroupedMatmulFinalizeRoutingWeightNzV2");
    Check(aclrtSynchronizeStream(stream), "aclrtSynchronizeStream");

    const size_t bytes = result.size() * sizeof(float);
    Check(aclrtMemcpy(result.data(), bytes, outMem.get(), bytes, ACL_MEMCPY_DEVICE_TO_HOST), "copy output");
    // Each row receives two equal contributions and a BF16 residual of 0.25. All terms are exactly representable.
    constexpr float expected = 0.25F + E * 0.5F * K * 0.25F * 0.25F;
    for (size_t i = 0; i < result.size(); ++i) {
        if (result[i] != expected) {
            throw std::runtime_error("Output[" + std::to_string(i / N) + "," + std::to_string(i % N) + "] expected " +
                                     std::to_string(expected) + ", got " + std::to_string(result[i]));
        }
    }
    std::cout << "PASS: all " << result.size() << " outputs equal " << expected << std::endl;
}
} // namespace

int main()
{
    int32_t device = 0;
    aclrtStream stream = nullptr;
    bool initialized = false;
    bool deviceSet = false;
    int result = 0;
    try {
        const char* id = std::getenv("ASCEND_DEVICE_ID");
        device = id == nullptr ? 0 : std::stoi(id);
        Check(aclInit(nullptr), "aclInit");
        initialized = true;
        Check(aclrtSetDevice(device), "aclrtSetDevice");
        deviceSet = true;
        Check(aclrtCreateStream(&stream), "aclrtCreateStream");
        Run(stream);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        result = 1;
    }
    if (stream != nullptr) {
        aclrtDestroyStream(stream);
    }
    if (deviceSet) {
        aclrtResetDevice(device);
    }
    if (initialized) {
        aclFinalize();
    }
    return result;
}
