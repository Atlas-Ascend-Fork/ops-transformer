/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Finalize routing V3, HIFLOAT4 x HIFLOAT4 on Ascend 960DT.
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_grouped_matmul_finalize_routing_v3.h"

namespace {
constexpr int64_t E = 2;
constexpr int64_t M = 16;
constexpr int64_t K = 128;
constexpr int64_t N = 256;
constexpr int64_t Q = K / 64;
constexpr uint8_t PACKED_HIF4 = 0x11; // Two identical HIFLOAT4 values per byte.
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
    auto x = MakeTensor(xMem, std::vector<uint8_t>(M * K / 2, PACKED_HIF4), ACL_HIFLOAT4, {M, K});
    // V3 takes the physical shapes and a separate transposeX2 flag.
    auto weight = MakeTensor(weightMem, std::vector<uint8_t>(E * N * K / 2, PACKED_HIF4), ACL_HIFLOAT4, {E, N, K});
    auto scale = MakeTensor(scaleMem, std::vector<uint32_t>(E * N * Q, HIF4_SCALE), ACL_HIFLOAT4_SCALE, {E, N, Q, 1});
    auto token = MakeTensor(tokenMem, std::vector<uint32_t>(M * Q, HIF4_SCALE), ACL_HIFLOAT4_SCALE, {M, Q, 1});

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
    Check(aclnnGroupedMatmulFinalizeRoutingV3GetWorkspaceSize(x.get(), weight.get(), scale.get(), nullptr, nullptr,
                                                              nullptr, nullptr, token.get(), groups.get(), shared.get(),
                                                              logit.get(), index.get(), 0, 1.0F, 0, false, transposeX2,
                                                              0, nullptr, out.get(), &workspaceSize, &executor),
          "aclnnGroupedMatmulFinalizeRoutingV3GetWorkspaceSize");
    auto workspace = Allocate(workspaceSize);
    Check(aclnnGroupedMatmulFinalizeRoutingV3(workspace.get(), workspaceSize, executor, stream),
          "aclnnGroupedMatmulFinalizeRoutingV3");
    Check(aclrtSynchronizeStream(stream), "aclrtSynchronizeStream");

    const size_t bytes = result.size() * sizeof(float);
    Check(aclrtMemcpy(result.data(), bytes, outMem.get(), bytes, ACL_MEMCPY_DEVICE_TO_HOST), "copy output");
    std::cout << "Output[0,0] = " << result.front() << std::endl;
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
