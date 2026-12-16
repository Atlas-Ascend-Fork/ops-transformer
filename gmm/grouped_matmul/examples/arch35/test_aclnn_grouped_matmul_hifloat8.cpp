/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "acl/acl.h"
#include "aclnnop/aclnn_grouped_matmul_v5.h"

namespace {
constexpr int64_t EXPERTS = 2L;
constexpr int64_t ROWS_PER_EXPERT = 17L;
constexpr int64_t M = EXPERTS * ROWS_PER_EXPERT;
constexpr int64_t N = 65L;
constexpr int64_t K = 128L;
constexpr int64_t SINGLE_X_W_Y = 3L;
constexpr int64_t SPLIT_M = 0L;
constexpr int64_t GROUP_LIST_COUNTS = 1L;
constexpr uint8_t HIFLOAT8_ONE = 0x08;
constexpr uint8_t HIFLOAT8_HALF = 0x18;
constexpr float SECOND_EXPERT_SCALE = 0.5F;

void Check(int status, const char* step)
{
    if (status != ACL_SUCCESS) {
        throw std::runtime_error(std::string(step) + " failed with status " + std::to_string(status));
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
Tensor MakeTensor(const std::vector<T>& host, const std::vector<int64_t>& shape, aclDataType dtype,
                  DeviceMemory& memory)
{
    const size_t bytes = host.size() * sizeof(T);
    memory = Allocate(bytes);
    Check(aclrtMemcpy(memory.get(), bytes, host.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE), "copy input");
    std::vector<int64_t> strides(shape.size(), 1L);
    for (size_t i = shape.size() - 1UL; i != 0UL; --i) {
        strides[i - 1UL] = strides[i] * shape[i];
    }
    Tensor tensor(aclCreateTensor(shape.data(), shape.size(), dtype, strides.data(), 0L, ACL_FORMAT_ND, shape.data(),
                                  shape.size(), memory.get()),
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
    DeviceMemory xMemory, wMemory, scaleMemory, groupMemory, yMemory;
    std::vector<uint8_t> xData(M * K);
    for (int64_t row = 0L; row < M; ++row) {
        xData[row * K] = HIFLOAT8_HALF;
        xData[row * K + 1L] = HIFLOAT8_HALF;
    }
    auto x = MakeList(MakeTensor(xData, {M, K}, ACL_HIFLOAT8, xMemory));
    auto w = MakeList(
        MakeTensor(std::vector<uint8_t>(EXPERTS * K * N, HIFLOAT8_ONE), {EXPERTS, K, N}, ACL_HIFLOAT8, wMemory));
    auto scale = MakeList(MakeTensor(std::vector<float>{1.0F, SECOND_EXPERT_SCALE}, {EXPERTS}, ACL_FLOAT, scaleMemory));
    auto groupList = MakeTensor(std::vector<int64_t>(EXPERTS, ROWS_PER_EXPERT), {EXPERTS}, ACL_INT64, groupMemory);
    std::vector<uint8_t> output(M * N);
    auto y = MakeList(MakeTensor(output, {M, N}, ACL_HIFLOAT8, yMemory));
    uint64_t workspaceSize = 0UL;
    aclOpExecutor* executor = nullptr;
    Check(aclnnGroupedMatmulV5GetWorkspaceSize(x.get(), w.get(), nullptr, scale.get(), nullptr, nullptr, nullptr,
                                               nullptr, groupList.get(), nullptr, nullptr, nullptr, SINGLE_X_W_Y,
                                               SPLIT_M, GROUP_LIST_COUNTS, 0L, nullptr, y.get(), nullptr, nullptr,
                                               &workspaceSize, &executor),
          "aclnnGroupedMatmulV5GetWorkspaceSize");
    auto workspace = Allocate(workspaceSize);
    Check(aclnnGroupedMatmulV5(workspace.get(), workspaceSize, executor, stream), "aclnnGroupedMatmulV5");
    Check(aclrtSynchronizeStream(stream), "aclrtSynchronizeStream");
    Check(aclrtMemcpy(output.data(), output.size(), yMemory.get(), output.size(), ACL_MEMCPY_DEVICE_TO_HOST),
          "copy output");
    const auto expertBoundary = output.begin() + ROWS_PER_EXPERT * N;
    if (std::find_if(output.begin(), expertBoundary, [](auto value) { return value != HIFLOAT8_ONE; }) !=
            expertBoundary ||
        std::find_if(expertBoundary, output.end(), [](auto value) { return value != HIFLOAT8_HALF; }) != output.end()) {
        throw std::runtime_error("HiFloat8 output does not match the reference bytes");
    }
    std::cout << "HiFloat8 output matched " << output.size() << " reference bytes\n";
}
} // namespace

int main()
{
    constexpr int32_t device = 0;
    aclrtStream stream = nullptr;
    bool initialized = false;
    bool deviceSet = false;
    int result = 0;
    try {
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
