/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// SwiGLU A8 x HIFLOAT4, transposed NZ weight on Ascend 960DT.
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_grouped_matmul_swiglu_quant_weight_nz_v2.h"

namespace {
constexpr int64_t E = 2;
constexpr int64_t M = 16;
constexpr int64_t K = 128;
constexpr int64_t N = 256;
constexpr int64_t Q = K / 64;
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
    DeviceMemory xMem, weightMem, weightScaleMem, xScaleMem, groupMem, outMem, outScaleMem;
    auto x = MakeTensor(xMem, std::vector<uint8_t>(M * K, 0x28), ACL_FLOAT8_E4M3FN, {M, K});
    // The weight and its scale both transpose their K and N axes. A uniform fill is invariant under NZ packing.
    auto weights = MakeList(MakeTensor(weightMem, std::vector<uint8_t>(E * K * N / 2, PACKED_HIF4), ACL_HIFLOAT4,
                                       {E, K, N}, {K * N, 1, K}, {E, K / 64, N / 16, 16, 64}, ACL_FORMAT_FRACTAL_NZ));
    auto weightScales = MakeList(MakeTensor(weightScaleMem, std::vector<uint32_t>(E * Q * N, HIF4_SCALE),
                                            ACL_HIFLOAT4_SCALE, {E, Q, N, 1}, {N * Q, 1, Q, 1}, {E, N, Q, 1}));
    auto xScale = MakeTensor(xScaleMem, std::vector<uint8_t>(M * Q * 2, MX_SCALE), ACL_FLOAT8_E8M0, {M, Q, 2});
    auto groups = MakeTensor(groupMem, std::vector<int64_t>{M / 2, M}, ACL_INT64, {E});

    // SwiGLU halves the column count. Each FP8 value occupies one byte.
    constexpr int64_t outQ = (N / 2) / 64;
    std::vector<uint8_t> result(M * N / 2);
    std::vector<uint8_t> scales(M * outQ * 2);
    auto out = MakeTensor(outMem, result, ACL_FLOAT8_E4M3FN, {M, N / 2});
    auto outScale = MakeTensor(outScaleMem, scales, ACL_FLOAT8_E8M0, {M, outQ, 2});
    constexpr int64_t mode = 2; // MX dequantization and output quantization.
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    Check(aclnnGroupedMatmulSwigluQuantWeightNzV2GetWorkspaceSize(
              x.get(), weights.get(), weightScales.get(), nullptr, nullptr, xScale.get(), nullptr, groups.get(), mode,
              0, mode, 0, nullptr, out.get(), outScale.get(), &workspaceSize, &executor),
          "aclnnGroupedMatmulSwigluQuantWeightNzV2GetWorkspaceSize");
    auto workspace = Allocate(workspaceSize);
    Check(aclnnGroupedMatmulSwigluQuantWeightNzV2(workspace.get(), workspaceSize, executor, stream),
          "aclnnGroupedMatmulSwigluQuantWeightNzV2");
    Check(aclrtSynchronizeStream(stream), "aclrtSynchronizeStream");

    Check(aclrtMemcpy(result.data(), result.size(), outMem.get(), result.size(), ACL_MEMCPY_DEVICE_TO_HOST),
          "copy output");
    const size_t scaleBytes = scales.size() * sizeof(scales[0]);
    Check(aclrtMemcpy(scales.data(), scaleBytes, outScaleMem.get(), scaleBytes, ACL_MEMCPY_DEVICE_TO_HOST),
          "copy output scale");
    std::cout << "First output byte: 0x" << std::hex << static_cast<unsigned>(result.front()) << ", first scale: 0x"
              << static_cast<unsigned>(scales.front()) << std::endl;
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
