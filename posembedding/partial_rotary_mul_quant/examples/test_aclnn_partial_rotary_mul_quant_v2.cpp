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
#include "aclnnop/aclnn_partial_rotary_mul_quant_v2.h"

constexpr int32_t DEVICE_ID = 0;
constexpr int HIF4_ARGC = 2;
constexpr int64_t BATCH_SIZE = 1;
constexpr int64_t SEQ_LENGTH = 2;
constexpr int64_t NUM_HEADS = 2;
constexpr int64_t HIF8_HEAD_DIM = 80;
constexpr int64_t HIF8_SLICE_START = 16;
constexpr int64_t HIF4_HEAD_DIM = 512;
constexpr int64_t HIF4_QUANT_GROUP = 64;
constexpr size_t HIF4_VALUES_PER_BYTE = 2;
constexpr size_t HIF4_EB_GROUP_SIZE = 8;
constexpr size_t EB_TEST_OFFSET = HIF4_EB_GROUP_SIZE;
constexpr size_t EC_TEST_OFFSET = 2 * HIF4_EB_GROUP_SIZE;
constexpr float HIF4_GROUP_MAX = 7.0f;
constexpr float UNBIASED_EB_THRESHOLD = 3.75f;
constexpr float UNBIASED_EC_THRESHOLD = 1.875f;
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

int main(int argc, char** argv)
{
    try {
        // Without arguments, run the HiFloat8 example.
        // On Ascend 960, pass 0 (mse_first) or 1 (unbiased) for HiFloat4.
        const bool hif4 = argc == HIF4_ARGC;
        if (argc > HIF4_ARGC || (hif4 && std::string(argv[1]) != "0" && std::string(argv[1]) != "1")) {
            throw std::invalid_argument("Usage: test_aclnn_partial_rotary_mul_quant_v2 [0|1]");
        }
        const int64_t scaleAlg = hif4 ? std::stoi(argv[1]) : 0;
        Resources resources;
        Check(aclInit(nullptr), "aclInit");
        resources.initialized_ = true;
        Check(aclrtSetDevice(DEVICE_ID), "aclrtSetDevice");
        resources.deviceSet_ = true;
        Check(aclrtCreateStream(&resources.stream_), "aclrtCreateStream");

        const int64_t d = hif4 ? HIF4_HEAD_DIM : HIF8_HEAD_DIM;
        const int64_t start = hif4 ? 0 : HIF8_SLICE_START;
        const int64_t length = d - start;
        const std::vector<int64_t> shape{BATCH_SIZE, SEQ_LENGTH, NUM_HEADS, d};
        const size_t elements = BATCH_SIZE * SEQ_LENGTH * NUM_HEADS * d;
        std::vector<float> xHost(elements, 2.0f);
        std::vector<float> cosHost(length, 1.0f);
        std::vector<float> sinHost(length, 0.0f);
        if (hif4) {
            // Pin Ea to 1 and exercise both comparison boundaries in other subgroups.
            for (size_t i = 0; i < elements; i += HIF4_QUANT_GROUP) {
                xHost[i] = HIF4_GROUP_MAX;
                xHost[i + EB_TEST_OFFSET] = UNBIASED_EB_THRESHOLD;
                xHost[i + EC_TEST_OFFSET] = UNBIASED_EC_THRESHOLD;
                // Keep the Ec probe as the maximum of its subgroup.
                for (size_t k = 1; k < HIF4_EB_GROUP_SIZE; ++k) {
                    xHost[i + EC_TEST_OFFSET + k] = 0.0f;
                }
            }
        }
        float scaleHost = 0.5f;

        auto x = resources.CreateTensor(shape, ACL_FLOAT, elements * sizeof(float), xHost.data());
        auto cos = resources.CreateTensor({1, 1, 1, length}, ACL_FLOAT, length * sizeof(float), cosHost.data());
        auto sin = resources.CreateTensor({1, 1, 1, length}, ACL_FLOAT, length * sizeof(float), sinHost.data());
        auto scale = hif4 ? nullptr : resources.CreateTensor({1}, ACL_FLOAT, sizeof(float), &scaleHost);
        // Match the dtype IDs in the PRMQ Torch wrapper on SDKs without named constants.
        constexpr auto hif4Type = static_cast<aclDataType>(42);
        constexpr auto hif4ScaleType = static_cast<aclDataType>(43);
        const size_t yBytes = hif4 ? elements / HIF4_VALUES_PER_BYTE : elements;
        const size_t scaleBytes = hif4 ? elements / HIF4_QUANT_GROUP * sizeof(uint32_t) : 0;
        auto y = resources.CreateTensor(shape, hif4 ? hif4Type : ACL_HIFLOAT8, yBytes);
        void* yDevice = resources.buffers_.back();
        auto yScale = hif4 ? resources.CreateTensor({BATCH_SIZE, SEQ_LENGTH, NUM_HEADS, d / HIF4_QUANT_GROUP, 1},
                                                    hif4ScaleType, scaleBytes) :
                             resources.CreateTensor({0}, ACL_FLOAT, 0);
        void* scaleDevice = hif4 ? resources.buffers_.back() : nullptr;

        int64_t sliceValues[] = {start, d};
        resources.slice_ = aclCreateIntArray(sliceValues, sizeof(sliceValues) / sizeof(sliceValues[0]));
        if (resources.slice_ == nullptr) {
            throw std::runtime_error("aclCreateIntArray failed");
        }
        char roundMode[] = "round";
        uint64_t workspaceSize = 0;
        aclOpExecutor* executor = nullptr;
        Check(aclnnPartialRotaryMulQuantV2GetWorkspaceSize(x, cos, sin, scale, hif4 ? 1 : 0, 0, roundMode, -1, 0,
                                                           resources.slice_, scaleAlg, y, yScale, &workspaceSize,
                                                           &executor),
              "aclnnPartialRotaryMulQuantV2GetWorkspaceSize");

        void* workspace = resources.Allocate(workspaceSize);
        Check(aclnnPartialRotaryMulQuantV2(workspace, workspaceSize, executor, resources.stream_),
              "aclnnPartialRotaryMulQuantV2");
        Check(aclrtSynchronizeStream(resources.stream_), "aclrtSynchronizeStream");
        resources.streamSynced_ = true;

        std::vector<uint8_t> output(yBytes);
        Check(aclrtMemcpy(output.data(), yBytes, yDevice, yBytes, ACL_MEMCPY_DEVICE_TO_HOST), "copy y");
        for (size_t i = 0; i < std::min(Y_PREVIEW_BYTES, output.size()); ++i) {
            std::printf("y byte %zu = 0x%02x\n", i, static_cast<unsigned int>(output[i]));
        }
        if (hif4) {
            std::vector<uint8_t> scales(scaleBytes);
            Check(aclrtMemcpy(scales.data(), scaleBytes, scaleDevice, scaleBytes, ACL_MEMCPY_DEVICE_TO_HOST),
                  "copy yScale");
            std::printf("scaleAlg=%d, first scale bytes:", static_cast<int>(scaleAlg));
            for (size_t i = 0; i < sizeof(uint32_t); ++i) {
                std::printf(" %02x", static_cast<unsigned int>(scales[i]));
            }
            std::printf("\n");
        }
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
