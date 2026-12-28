/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// In-place add, A8 x HIFLOAT4 on Ascend 960DT.
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_quant_grouped_matmul_inplace_add.h"

namespace {
constexpr int64_t E = 2;
constexpr int64_t M = 128;
constexpr int64_t K = 256;
constexpr int64_t N = 128;
constexpr int64_t R = K / 64 + E;     // One additional scale row per group.
constexpr uint8_t PACKED_HIF4 = 0x11; // Two identical HIFLOAT4 values per byte.
constexpr uint32_t HIF4_SCALE = 0xc0; // E6M2 base 1.0 with zero sub-block exponents.
constexpr uint8_t MX_SCALE = 127;     // E8M0 encoding of 1.0.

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
    DeviceMemory x1Mem, x2Mem, scale1Mem, scale2Mem, groupMem, yMem;
    // Present x1 as a transposed view over a contiguous [K,M] buffer.
    auto x1 = MakeTensor(x1Mem, std::vector<uint8_t>(M * K, 0x28), ACL_FLOAT8_E4M3FN, {M, K}, {1, M}, {K, M});
    auto x2 = MakeTensor(x2Mem, std::vector<uint8_t>(K * N / 2, PACKED_HIF4), ACL_HIFLOAT4, {K, N});
    // Each scale row holds two E8M0 bytes per activation row. Only the first two axes transpose.
    auto scale1 = MakeTensor(scale1Mem, std::vector<uint8_t>(M * R * 2, MX_SCALE), ACL_FLOAT8_E8M0, {M, R, 2},
                             {2, M * 2, 1}, {R, M, 2});
    auto scale2 = MakeTensor(scale2Mem, std::vector<uint32_t>(R * N, HIF4_SCALE), ACL_HIFLOAT4_SCALE, {R, N, 1});
    auto groups = MakeTensor(groupMem, std::vector<int64_t>{K / 2, K}, ACL_INT64, {E});
    std::vector<float> result(E * M * N, 1.0F);
    auto yRef = MakeTensor(yMem, result, ACL_FLOAT, {E, M, N});
    constexpr int64_t groupListType = 0; // Cumulative K lengths.
    constexpr int64_t groupSize = 0;
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    Check(aclnnQuantGroupedMatmulInplaceAddGetWorkspaceSize(x1.get(), x2.get(), scale1.get(), scale2.get(),
                                                            groups.get(), yRef.get(), groupListType, groupSize,
                                                            &workspaceSize, &executor),
          "aclnnQuantGroupedMatmulInplaceAddGetWorkspaceSize");
    auto workspace = Allocate(workspaceSize);
    Check(aclnnQuantGroupedMatmulInplaceAdd(workspace.get(), workspaceSize, executor, stream),
          "aclnnQuantGroupedMatmulInplaceAdd");
    Check(aclrtSynchronizeStream(stream), "aclrtSynchronizeStream");

    const size_t bytes = result.size() * sizeof(float);
    Check(aclrtMemcpy(result.data(), bytes, yMem.get(), bytes, ACL_MEMCPY_DEVICE_TO_HOST), "copy yRef");
    std::cout << "Updated yRef[0,0,0] = " << result.front() << std::endl;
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
