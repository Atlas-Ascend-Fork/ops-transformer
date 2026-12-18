/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_aclnn_causal_conv1d_backward.cpp
 * \brief Example for aclnnCausalConv1dBackward (training backward).
 */

#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_causal_conv1d_backward.h"

#define CHECK_RET(cond, return_expr) \
    do { \
        if (!(cond)) { \
            return_expr; \
        } \
    } while (0)

#define LOG_PRINT(message, ...) \
    do { \
        printf(message, ##__VA_ARGS__); \
    } while (0)

int64_t GetShapeSize(const std::vector<int64_t>& shape)
{
    int64_t shapeSize = 1;
    for (auto i : shape) {
        shapeSize *= i;
    }
    return shapeSize;
}

int Init(int32_t deviceId, aclrtContext* context, aclrtStream* stream)
{
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
    ret = aclrtCreateContext(context, deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateContext failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSetCurrentContext(*context);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetCurrentContext failed. ERROR: %d\n", ret); return ret);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
    return 0;
}

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                    aclDataType dataType, aclTensor** tensor)
{
    auto size = GetShapeSize(shape) * sizeof(T);
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                              shape.data(), shape.size(), *deviceAddr);
    return ACL_SUCCESS;
}

template <typename Func>
class ScopeGuard {
public:
    explicit ScopeGuard(Func func)
        : func_(func)
    {}
    ~ScopeGuard()
    {
        func_();
    }

private:
    Func func_;
};

int main()
{
    int32_t deviceId = 0;
    aclrtContext context;
    aclrtStream stream;
    auto ret = Init(deviceId, &context, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    // 3D 固定 batch：batch=2, seqLen=16, dim=64
    int64_t batch = 2;
    int64_t seqLen = 16;
    int64_t dim = 64;
    int64_t width = 4;

    std::vector<int64_t> gradYShape = {batch, seqLen, dim};
    std::vector<int64_t> xShape = {batch, seqLen, dim};
    std::vector<int64_t> weightShape = {width, dim};
    std::vector<int64_t> gradXShape = {batch, seqLen, dim};
    std::vector<int64_t> gradWeightShape = {width, dim};

    std::vector<uint16_t> gradYHostData(GetShapeSize(gradYShape), 0x3F80); // bf16 1.0
    std::vector<uint16_t> xHostData(GetShapeSize(xShape), 0x3F80);
    std::vector<uint16_t> weightHostData(GetShapeSize(weightShape), 0x3F80);
    std::vector<uint16_t> gradXHostData(GetShapeSize(gradXShape), 0);
    std::vector<uint16_t> gradWeightHostData(GetShapeSize(gradWeightShape), 0);

    uint64_t workspaceSize = 0;
    void* workspaceAddr = nullptr;
    aclOpExecutor* executor = nullptr;
    const char* activation = "silu";

    void* gradYDeviceAddr = nullptr;
    void* xDeviceAddr = nullptr;
    void* weightDeviceAddr = nullptr;
    void* gradXDeviceAddr = nullptr;
    void* gradWeightDeviceAddr = nullptr;

    aclTensor* gradY = nullptr;
    aclTensor* x = nullptr;
    aclTensor* weight = nullptr;
    aclTensor* gradX = nullptr;
    aclTensor* gradWeight = nullptr;

    auto cleanup = [&]() {
        if (gradY != nullptr) {
            aclDestroyTensor(gradY);
        }
        if (x != nullptr) {
            aclDestroyTensor(x);
        }
        if (weight != nullptr) {
            aclDestroyTensor(weight);
        }
        if (gradX != nullptr) {
            aclDestroyTensor(gradX);
        }
        if (gradWeight != nullptr) {
            aclDestroyTensor(gradWeight);
        }
        if (gradYDeviceAddr != nullptr) {
            aclrtFree(gradYDeviceAddr);
        }
        if (xDeviceAddr != nullptr) {
            aclrtFree(xDeviceAddr);
        }
        if (weightDeviceAddr != nullptr) {
            aclrtFree(weightDeviceAddr);
        }
        if (gradXDeviceAddr != nullptr) {
            aclrtFree(gradXDeviceAddr);
        }
        if (gradWeightDeviceAddr != nullptr) {
            aclrtFree(gradWeightDeviceAddr);
        }
        if (workspaceAddr != nullptr) {
            aclrtFree(workspaceAddr);
        }
        aclrtDestroyStream(stream);
        aclrtDestroyContext(context);
        aclrtResetDevice(deviceId);
        aclFinalize();
    };
    ScopeGuard<decltype(cleanup)> guard(cleanup);

    ret = CreateAclTensor(gradYHostData, gradYShape, &gradYDeviceAddr, aclDataType::ACL_BF16, &gradY);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_BF16, &x);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(weightHostData, weightShape, &weightDeviceAddr, aclDataType::ACL_BF16, &weight);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(gradXHostData, gradXShape, &gradXDeviceAddr, aclDataType::ACL_BF16, &gradX);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret =
        CreateAclTensor(gradWeightHostData, gradWeightShape, &gradWeightDeviceAddr, aclDataType::ACL_BF16, &gradWeight);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclnnCausalConv1dBackwardGetWorkspaceSize(gradY, x, weight, nullptr, activation, gradX, gradWeight,
                                                    &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnCausalConv1dBackwardGetWorkspaceSize failed. ERROR: %d\n", ret);
              return ret);

    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }

    ret = aclnnCausalConv1dBackward(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnCausalConv1dBackward failed. ERROR: %d\n", ret); return ret);

    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    // 打印结果前 5 个元素
    std::vector<uint16_t> gradXResult(5, 0);
    ret = aclrtMemcpy(gradXResult.data(), 5 * sizeof(uint16_t), gradXDeviceAddr, 5 * sizeof(uint16_t),
                      ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy gradX result failed. ERROR: %d\n", ret); return ret);
    LOG_PRINT("grad_x (first 5):\n");
    for (int64_t i = 0; i < 5; i++) {
        uint16_t bits = gradXResult[i];
        float val;
        uint32_t tmp = static_cast<uint32_t>(bits) << 16;
        memcpy(&val, &tmp, sizeof(float));
        LOG_PRINT("  [%ld] = %f\n", i, val);
    }

    return 0;
}
