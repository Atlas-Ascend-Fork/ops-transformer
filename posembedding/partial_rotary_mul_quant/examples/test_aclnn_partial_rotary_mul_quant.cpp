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
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_partial_rotary_mul_quant.h"

constexpr int32_t DEVICE_ID = 0;
constexpr int64_t BATCH_SIZE = 1;
constexpr int64_t SEQ_LENGTH = 2;
constexpr int64_t NUM_HEADS = 2;
constexpr int64_t HEAD_DIM = 80;
constexpr int64_t SLICE_START = 16;
constexpr int64_t Y_DTYPE_HIFLOAT8 = 0;
constexpr int64_t QUANT_MODE = 0;
constexpr int64_t AXIS = -1;
constexpr int64_t ROTARY_MODE_HALF = 0;
constexpr size_t Y_PREVIEW_BYTES = 10;

void Check(int32_t status, const char* operation)
{
    if (status != 0) {
        throw std::runtime_error(std::string(operation) + " failed: " + std::to_string(status));
    }
}

struct Resources {
    bool initialized_ = false;
    bool deviceSet_ = false;
    bool streamSynced_ = false;
    aclrtStream stream_ = nullptr;
    aclIntArray* slice_ = nullptr;
    std::vector<aclTensor*> tensors_;
    std::vector<void*> buffers_;

    static bool CheckCleanup(int32_t status, const char* operation) noexcept
    {
        if (status != ACL_SUCCESS) {
            std::fprintf(stderr, "%s failed during cleanup: %d\n", operation, status);
            return false;
        }
        return true;
    }

    ~Resources()
    {
        if (stream_ != nullptr && !streamSynced_) {
            if (!CheckCleanup(aclrtSynchronizeStream(stream_), "aclrtSynchronizeStream") &&
                !CheckCleanup(aclrtSynchronizeDevice(), "aclrtSynchronizeDevice")) {
                std::fprintf(stderr, "Cannot confirm task completion. Skipping cleanup until process exit.\n");
                return;
            }
        }
        for (auto tensor : tensors_) {
            CheckCleanup(aclDestroyTensor(tensor), "aclDestroyTensor");
        }
        if (slice_ != nullptr) {
            CheckCleanup(aclDestroyIntArray(slice_), "aclDestroyIntArray");
        }
        for (auto buffer : buffers_) {
            CheckCleanup(aclrtFree(buffer), "aclrtFree");
        }
        if (stream_ != nullptr) {
            CheckCleanup(aclrtDestroyStream(stream_), "aclrtDestroyStream");
        }
        if (deviceSet_) {
            CheckCleanup(aclrtResetDevice(DEVICE_ID), "aclrtResetDevice");
        }
        if (initialized_) {
            CheckCleanup(aclFinalize(), "aclFinalize");
        }
    }

    void* Allocate(size_t bytes)
    {
        if (bytes == 0) {
            return nullptr;
        }
        void* buffer = nullptr;
        Check(aclrtMalloc(&buffer, bytes, ACL_MEM_MALLOC_NORMAL_ONLY), "aclrtMalloc");
        buffers_.push_back(buffer);
        return buffer;
    }

    aclTensor* CreateTensor(const std::vector<int64_t>& shape, aclDataType dtype, size_t bytes,
                            const void* host = nullptr)
    {
        std::vector<int64_t> strides(shape.size(), 1);
        for (size_t i = shape.size(); i > 1; --i) {
            strides[i - 2] = strides[i - 1] * shape[i - 1];
        }
        void* data = Allocate(bytes);
        if (host != nullptr && bytes != 0) {
            Check(aclrtMemcpy(data, bytes, host, bytes, ACL_MEMCPY_HOST_TO_DEVICE), "aclrtMemcpy H2D");
        }
        auto tensor = aclCreateTensor(shape.data(), shape.size(), dtype, strides.data(), 0, ACL_FORMAT_ND, shape.data(),
                                      shape.size(), data);
        if (tensor == nullptr) {
            throw std::runtime_error("aclCreateTensor failed");
        }
        tensors_.push_back(tensor);
        return tensor;
    }
};

int main()
{
    try {
        Resources resources;
        Check(aclInit(nullptr), "aclInit");
        resources.initialized_ = true;
        Check(aclrtSetDevice(DEVICE_ID), "aclrtSetDevice");
        resources.deviceSet_ = true;
        Check(aclrtCreateStream(&resources.stream_), "aclrtCreateStream");

        const int64_t length = HEAD_DIM - SLICE_START;
        const std::vector<int64_t> shape{BATCH_SIZE, SEQ_LENGTH, NUM_HEADS, HEAD_DIM};
        const size_t elements = BATCH_SIZE * SEQ_LENGTH * NUM_HEADS * HEAD_DIM;
        std::vector<float> xHost(elements, 2.0f);
        std::vector<float> cosHost(length, 1.0f);
        std::vector<float> sinHost(length, 0.0f);
        float scaleHost = 0.5f;

        auto x = resources.CreateTensor(shape, ACL_FLOAT, elements * sizeof(float), xHost.data());
        auto cos = resources.CreateTensor({1, 1, 1, length}, ACL_FLOAT, length * sizeof(float), cosHost.data());
        auto sin = resources.CreateTensor({1, 1, 1, length}, ACL_FLOAT, length * sizeof(float), sinHost.data());
        auto scale = resources.CreateTensor({1}, ACL_FLOAT, sizeof(float), &scaleHost);
        auto y = resources.CreateTensor(shape, ACL_HIFLOAT8, elements);
        void* yDevice = resources.buffers_.back();
        auto yScale = resources.CreateTensor({0}, ACL_FLOAT, 0);

        int64_t sliceValues[] = {SLICE_START, HEAD_DIM};
        resources.slice_ = aclCreateIntArray(sliceValues, sizeof(sliceValues) / sizeof(sliceValues[0]));
        if (resources.slice_ == nullptr) {
            throw std::runtime_error("aclCreateIntArray failed");
        }
        char roundMode[] = "round";
        uint64_t workspaceSize = 0;
        aclOpExecutor* executor = nullptr;
        Check(aclnnPartialRotaryMulQuantGetWorkspaceSize(x, cos, sin, scale, Y_DTYPE_HIFLOAT8, QUANT_MODE, roundMode,
                                                         AXIS, ROTARY_MODE_HALF, resources.slice_, y, yScale,
                                                         &workspaceSize, &executor),
              "aclnnPartialRotaryMulQuantGetWorkspaceSize");

        void* workspace = resources.Allocate(workspaceSize);
        Check(aclnnPartialRotaryMulQuant(workspace, workspaceSize, executor, resources.stream_),
              "aclnnPartialRotaryMulQuant");
        Check(aclrtSynchronizeStream(resources.stream_), "aclrtSynchronizeStream");
        resources.streamSynced_ = true;

        std::vector<uint8_t> output(elements);
        Check(aclrtMemcpy(output.data(), elements, yDevice, elements, ACL_MEMCPY_DEVICE_TO_HOST), "copy y");
        for (size_t i = 0; i < std::min(Y_PREVIEW_BYTES, output.size()); ++i) {
            std::printf("y byte %zu = 0x%02x\n", i, static_cast<unsigned int>(output[i]));
        }
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
