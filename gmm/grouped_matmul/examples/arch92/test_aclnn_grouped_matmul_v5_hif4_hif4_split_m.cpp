/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// GMM V5 HIFLOAT4 x HIFLOAT4, split M on Ascend 960DT.
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_grouped_matmul_v5.h"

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
using TensorList = std::unique_ptr<aclTensorList, decltype(&aclDestroyTensorList)>;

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

TensorList MakeList(Tensor tensor)
{
    aclTensor* entry = tensor.get();
    TensorList list(aclCreateTensorList(&entry, 1), aclDestroyTensorList);
    if (!list) {
        throw std::runtime_error("aclCreateTensorList failed");
    }
    (void)tensor.release();
    return list;
}

void Run(aclrtStream stream)
{
    DeviceMemory xMem, weightMem, scaleMem, tokenMem, groupMem, outMem;
    // Store weight as [E,N,K] and scale as [E,N,Q,1]. Transpose both views together.
    auto x = MakeList(MakeTensor(xMem, std::vector<uint8_t>(M * K / 2, PACKED_HIF4), ACL_HIFLOAT4, {M, K}));
    auto weight = MakeList(MakeTensor(weightMem, std::vector<uint8_t>(E * K * N / 2, PACKED_HIF4), ACL_HIFLOAT4,
                                      {E, K, N}, {K * N, 1, K}, {E, N, K}));
    auto scale = MakeList(MakeTensor(scaleMem, std::vector<uint32_t>(E * Q * N, HIF4_SCALE), ACL_HIFLOAT4_SCALE,
                                     {E, Q, N, 1}, {N * Q, 1, Q, 1}, {E, N, Q, 1}));
    auto token =
        MakeList(MakeTensor(tokenMem, std::vector<uint32_t>(M * Q, HIF4_SCALE), ACL_HIFLOAT4_SCALE, {M, Q, 1}));
    auto groups = MakeTensor(groupMem, std::vector<int64_t>{M / 2, M}, ACL_INT64, {E});
    std::vector<uint16_t> result(M * N);
    auto out = MakeList(MakeTensor(outMem, result, ACL_FLOAT16, {M, N}));

    constexpr int64_t splitItem = 3;     // One x, one weight, one output.
    constexpr int64_t groupType = 0;     // Split M.
    constexpr int64_t groupListType = 0; // Cumulative group sizes.
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    Check(aclnnGroupedMatmulV5GetWorkspaceSize(x.get(), weight.get(), nullptr, scale.get(), nullptr, nullptr, nullptr,
                                               token.get(), groups.get(), nullptr, nullptr, nullptr, splitItem,
                                               groupType, groupListType, 0, nullptr, out.get(), nullptr, nullptr,
                                               &workspaceSize, &executor),
          "aclnnGroupedMatmulV5GetWorkspaceSize");
    auto workspace = Allocate(workspaceSize);
    Check(aclnnGroupedMatmulV5(workspace.get(), workspaceSize, executor, stream), "aclnnGroupedMatmulV5");
    Check(aclrtSynchronizeStream(stream), "aclrtSynchronizeStream");

    const size_t bytes = result.size() * sizeof(uint16_t);
    Check(aclrtMemcpy(result.data(), bytes, outMem.get(), bytes, ACL_MEMCPY_DEVICE_TO_HOST), "copy output");
    std::cout << "ACL_FLOAT16 output [M,N] first value (raw bits): 0x" << std::hex << result.front() << std::endl;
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
