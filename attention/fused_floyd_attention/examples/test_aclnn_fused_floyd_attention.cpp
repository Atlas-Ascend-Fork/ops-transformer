/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_aclnn_fused_floyd_attention.cpp
 * \brief
 */

#include <iostream>
#include <memory>
#include <vector>
#include <cstdint>
#include <cmath>
#include "acl/acl.h"
#include "aclnnop/aclnn_fused_floyd_attention.h"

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

void PrintOutResultFp16(std::vector<int64_t>& shape, void** deviceAddr)
{
    auto size = GetShapeSize(shape);
    std::vector<aclFloat16> resultData(size, 0);
    auto ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), *deviceAddr,
                           size * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return);
    size = size > 1000 ? 1000 : size; // 打印数据个数小于等于1000
    for (int64_t i = 0; i < size; i++) {
        LOG_PRINT("mean result[%ld] is: %f\n", i, aclFloat16ToFloat(resultData[i]));
    }
}

void PrintOutResult(std::vector<int64_t>& shape, void** deviceAddr)
{
    auto size = GetShapeSize(shape);
    std::vector<float> resultData(size, 0);
    auto ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), *deviceAddr,
                           size * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return);
    size = size > 1000 ? 1000 : size; // 打印数据个数小于等于1000
    for (int64_t i = 0; i < size; i++) {
        LOG_PRINT("mean result[%ld] is: %f\n", i, resultData[i]);
    }
}

int Init(int32_t deviceId, aclrtStream* stream)
{
    // 固定写法，AscendCL初始化
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret);
        aclFinalize();
        return ret;
    }
    ret = aclrtCreateStream(stream);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret);
        aclrtResetDevice(deviceId);
        aclFinalize();
        return ret;
    }
    return 0;
}

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                    aclDataType dataType, aclTensor** tensor)
{
    auto size = GetShapeSize(shape) * sizeof(T);
    // 调用aclrtMalloc申请device侧内存
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    // 调用aclrtMemcpy将host侧数据拷贝到device侧内存上
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret);
        aclrtFree(*deviceAddr);
        *deviceAddr = nullptr;
        return ret;
    }

    // 计算连续tensor的strides
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    // 调用aclCreateTensor接口创建aclTensor
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                              shape.data(), shape.size(), *deviceAddr);
    if (*tensor == nullptr) {
        LOG_PRINT("aclCreateTensor failed.\n");
        aclrtFree(*deviceAddr);
        *deviceAddr = nullptr;
        return -1;
    }
    return 0;
}

struct AclRuntimeGuard {
    int32_t deviceId;
    aclrtStream stream;

    AclRuntimeGuard(int32_t id, aclrtStream s)
        : deviceId(id),
          stream(s)
    {}
    AclRuntimeGuard(const AclRuntimeGuard&) = delete;
    AclRuntimeGuard& operator=(const AclRuntimeGuard&) = delete;

    ~AclRuntimeGuard()
    {
        aclrtDestroyStream(stream);
        aclrtResetDevice(deviceId);
        aclFinalize();
    }
};

struct TensorResource {
    void* deviceAddr = nullptr;
    aclTensor* tensor = nullptr;

    TensorResource() = default;
    TensorResource(const TensorResource&) = delete;
    TensorResource& operator=(const TensorResource&) = delete;

    ~TensorResource()
    {
        if (tensor != nullptr) {
            aclDestroyTensor(tensor);
        }
        if (deviceAddr != nullptr) {
            aclrtFree(deviceAddr);
        }
    }
};

int main()
{
    // 1. （固定写法）device/stream初始化，参考AscendCL对外接口列表
    // 根据自己的实际device填写deviceId
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);
    AclRuntimeGuard runtime(deviceId, stream);

    // 2. 构造输入与输出，需要根据API的接口自定义构造
    int64_t B = 1;
    int64_t H = 32;
    int64_t N = 128;
    int64_t M = 128;
    int64_t K = 128;
    int64_t D = 32;
    double scaleValue = 1.0; // 建议值1.0，也可取1/sqrt(D)

    int64_t q_size = B * H * N * M * D;
    int64_t key1_size = B * H * N * K * D;
    int64_t key2_size = B * H * K * M * D;
    int64_t atten_mask_size = B * 1 * N * 1 * K;

    std::vector<int64_t> qShape = {B, H, N, M, D};
    std::vector<int64_t> key1Shape = {B, H, N, K, D};
    std::vector<int64_t> key2Shape = {B, H, K, M, D};
    std::vector<int64_t> value1Shape = {B, H, N, K, D};
    std::vector<int64_t> value2Shape = {B, H, K, M, D};
    std::vector<int64_t> attenmaskShape = {B, 1, N, 1, K};
    std::vector<int64_t> attentionOutShape = {B, H, N, M, D};
    std::vector<int64_t> softmaxMaxShape = {B, H, N, M, 8};
    std::vector<int64_t> softmaxSumShape = {B, H, N, M, 8};

    std::vector<aclFloat16> qHostData(q_size, aclFloatToFloat16(1.0f));
    std::vector<aclFloat16> key1HostData(key1_size, aclFloatToFloat16(1.0f));
    std::vector<aclFloat16> value1HostData(key1_size, aclFloatToFloat16(1.0f));
    std::vector<aclFloat16> key2HostData(key2_size, aclFloatToFloat16(1.0f));
    std::vector<aclFloat16> value2HostData(key2_size, aclFloatToFloat16(1.0f));
    std::vector<uint8_t> attenmaskHostData(atten_mask_size, 0);
    std::vector<aclFloat16> attentionOutHostData(B * H * N * M * D, aclFloatToFloat16(0.0f));
    std::vector<float> softmaxMaxHostData(B * H * N * M * 8, 0.0);
    std::vector<float> softmaxSumHostData(B * H * N * M * 8, 0.0);

    TensorResource q;
    ret = CreateAclTensor(qHostData, qShape, &q.deviceAddr, aclDataType::ACL_FLOAT16, &q.tensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    TensorResource key1;
    ret = CreateAclTensor(key1HostData, key1Shape, &key1.deviceAddr, aclDataType::ACL_FLOAT16, &key1.tensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    TensorResource value1;
    ret = CreateAclTensor(value1HostData, value1Shape, &value1.deviceAddr, aclDataType::ACL_FLOAT16, &value1.tensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    TensorResource key2;
    ret = CreateAclTensor(key2HostData, key2Shape, &key2.deviceAddr, aclDataType::ACL_FLOAT16, &key2.tensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    TensorResource value2;
    ret = CreateAclTensor(value2HostData, value2Shape, &value2.deviceAddr, aclDataType::ACL_FLOAT16, &value2.tensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    TensorResource attenMask;
    ret = CreateAclTensor(attenmaskHostData, attenmaskShape, &attenMask.deviceAddr, aclDataType::ACL_UINT8,
                          &attenMask.tensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    TensorResource attentionOut;
    ret = CreateAclTensor(attentionOutHostData, attentionOutShape, &attentionOut.deviceAddr, aclDataType::ACL_FLOAT16,
                          &attentionOut.tensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    TensorResource softmaxMax;
    ret = CreateAclTensor(softmaxMaxHostData, softmaxMaxShape, &softmaxMax.deviceAddr, aclDataType::ACL_FLOAT,
                          &softmaxMax.tensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    TensorResource softmaxSum;
    ret = CreateAclTensor(softmaxSumHostData, softmaxSumShape, &softmaxSum.deviceAddr, aclDataType::ACL_FLOAT,
                          &softmaxSum.tensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // 3. 调用CANN算子库API
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor;

    // 调用aclnnFusedFloydAttention第一段接口
    ret = aclnnFusedFloydAttentionGetWorkspaceSize(q.tensor, key1.tensor, value1.tensor, key2.tensor, value2.tensor,
                                                   attenMask.tensor, scaleValue, softmaxMax.tensor, softmaxSum.tensor,
                                                   attentionOut.tensor, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnFusedFloydAttentionGetWorkspaceSize failed. ERROR: %d\n", ret);
              return ret);

    // 根据第一段接口计算出的workspaceSize申请device内存
    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }
    std::unique_ptr<void, decltype(&aclrtFree)> workspace(workspaceAddr, aclrtFree);

    // 调用aclnnFusedFloydAttention第二段接口
    ret = aclnnFusedFloydAttention(workspace.get(), workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnFusedFloydAttention failed. ERROR: %d\n", ret); return ret);

    // 4. （固定写法）同步等待任务执行结束
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    // 5. 获取输出的值，将device侧内存上的结果拷贝至host侧
    PrintOutResultFp16(attentionOutShape, &attentionOut.deviceAddr);
    PrintOutResult(softmaxMaxShape, &softmaxMax.deviceAddr);
    PrintOutResult(softmaxSumShape, &softmaxSum.deviceAddr);

    return 0;
}
