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
 * \file test_aclnn_fused_floyd_attention_grad.cpp
 * \brief
 */

#include <iostream>
#include <memory>
#include <vector>
#include <cstdint>
#include <cmath>
#include "acl/acl.h"
#include "aclnnop/aclnn_fused_floyd_attention_grad.h"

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
    int64_t N = 1;
    int64_t S1 = 256;
    int64_t S2 = 256;
    int64_t S3 = 256;
    int64_t D = 128;

    int64_t q_size = B * N * S1 * S2 * D;
    int64_t k1_v1_size = B * N * S1 * S3 * D;
    int64_t k2_v2_size = B * N * S3 * S2 * D;
    int64_t atten_mask_size = B * S1 * S3;
    int64_t softmax_size = B * N * S1 * S2 * 8;

    std::vector<int64_t> qShape = {B, N, S1, S2, D};
    std::vector<int64_t> k1v1Shape = {B, N, S1, S3, D};
    std::vector<int64_t> k2v2Shape = {B, N, S3, S2, D};
    std::vector<int64_t> attenmaskShape = {B, 1, S1, 1, S3};
    std::vector<int64_t> softmaxMaxShape = {B, N, S1, S2, 8};
    std::vector<int64_t> softmaxSumShape = {B, N, S1, S2, 8};
    std::vector<int64_t> attentionInShape = {B, N, S1, S2, D};

    std::vector<int64_t> dqShape = {B, N, S1, S2, D};
    std::vector<int64_t> dk1dv1Shape = {B, N, S1, S3, D};
    std::vector<int64_t> dk2dv2Shape = {B, N, S3, S2, D};

    std::vector<aclFloat16> qHostData(q_size, aclFloatToFloat16(1.0f));
    std::vector<aclFloat16> k1HostData(k1_v1_size, aclFloatToFloat16(1.0f));
    std::vector<aclFloat16> v1HostData(k1_v1_size, aclFloatToFloat16(1.0f));
    std::vector<aclFloat16> k2HostData(k2_v2_size, aclFloatToFloat16(1.0f));
    std::vector<aclFloat16> v2HostData(k2_v2_size, aclFloatToFloat16(1.0f));
    std::vector<aclFloat16> dxHostData(q_size, aclFloatToFloat16(1.0f));
    std::vector<uint8_t> attenmaskHostData(atten_mask_size, 0);
    std::vector<float> softmaxMaxHostData(softmax_size, 3.0);
    std::vector<float> softmaxSumHostData(softmax_size, 3.0);
    std::vector<aclFloat16> attentionInHostData(q_size, aclFloatToFloat16(1.0f));
    std::vector<aclFloat16> dqHostData(q_size, aclFloatToFloat16(0.0f));
    std::vector<aclFloat16> dk1HostData(k1_v1_size, aclFloatToFloat16(0.0f));
    std::vector<aclFloat16> dv1HostData(k1_v1_size, aclFloatToFloat16(0.0f));
    std::vector<aclFloat16> dk2HostData(k2_v2_size, aclFloatToFloat16(0.0f));
    std::vector<aclFloat16> dv2HostData(k2_v2_size, aclFloatToFloat16(0.0f));

    TensorResource q;
    ret = CreateAclTensor(qHostData, qShape, &q.deviceAddr, aclDataType::ACL_FLOAT16, &q.tensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    TensorResource k1;
    ret = CreateAclTensor(k1HostData, k1v1Shape, &k1.deviceAddr, aclDataType::ACL_FLOAT16, &k1.tensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    TensorResource v1;
    ret = CreateAclTensor(v1HostData, k1v1Shape, &v1.deviceAddr, aclDataType::ACL_FLOAT16, &v1.tensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    TensorResource k2;
    ret = CreateAclTensor(k2HostData, k2v2Shape, &k2.deviceAddr, aclDataType::ACL_FLOAT16, &k2.tensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    TensorResource v2;
    ret = CreateAclTensor(v2HostData, k2v2Shape, &v2.deviceAddr, aclDataType::ACL_FLOAT16, &v2.tensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    TensorResource dx;
    ret = CreateAclTensor(dxHostData, qShape, &dx.deviceAddr, aclDataType::ACL_FLOAT16, &dx.tensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    TensorResource attenmask;
    ret = CreateAclTensor(attenmaskHostData, attenmaskShape, &attenmask.deviceAddr, aclDataType::ACL_UINT8,
                          &attenmask.tensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    TensorResource softmaxMax;
    ret = CreateAclTensor(softmaxMaxHostData, softmaxMaxShape, &softmaxMax.deviceAddr, aclDataType::ACL_FLOAT,
                          &softmaxMax.tensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    TensorResource softmaxSum;
    ret = CreateAclTensor(softmaxSumHostData, softmaxSumShape, &softmaxSum.deviceAddr, aclDataType::ACL_FLOAT,
                          &softmaxSum.tensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    TensorResource attentionIn;
    ret = CreateAclTensor(attentionInHostData, attentionInShape, &attentionIn.deviceAddr, aclDataType::ACL_FLOAT16,
                          &attentionIn.tensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    TensorResource dq;
    ret = CreateAclTensor(dqHostData, dqShape, &dq.deviceAddr, aclDataType::ACL_FLOAT16, &dq.tensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    TensorResource dk1;
    ret = CreateAclTensor(dk1HostData, dk1dv1Shape, &dk1.deviceAddr, aclDataType::ACL_FLOAT16, &dk1.tensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    TensorResource dv1;
    ret = CreateAclTensor(dv1HostData, dk1dv1Shape, &dv1.deviceAddr, aclDataType::ACL_FLOAT16, &dv1.tensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    TensorResource dk2;
    ret = CreateAclTensor(dk2HostData, dk2dv2Shape, &dk2.deviceAddr, aclDataType::ACL_FLOAT16, &dk2.tensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    TensorResource dv2;
    ret = CreateAclTensor(dv2HostData, dk2dv2Shape, &dv2.deviceAddr, aclDataType::ACL_FLOAT16, &dv2.tensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    double scaleValue = 1.0 / sqrt(static_cast<double>(D));

    // 3. 调用CANN算子库API
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor;

    // 调用aclnnFusedFloydAttentionGrad第一段接口
    ret = aclnnFusedFloydAttentionGradGetWorkspaceSize(q.tensor, k1.tensor, v1.tensor, k2.tensor, v2.tensor, dx.tensor,
                                                       attenmask.tensor, softmaxMax.tensor, softmaxSum.tensor,
                                                       attentionIn.tensor, scaleValue, dq.tensor, dk1.tensor,
                                                       dv1.tensor, dk2.tensor, dv2.tensor, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnFusedFloydAttentionGradGetWorkspaceSize failed. ERROR: %d\n", ret);
              return ret);

    // 根据第一段接口计算出的workspaceSize申请device内存
    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }
    std::unique_ptr<void, decltype(&aclrtFree)> workspace(workspaceAddr, aclrtFree);

    // 调用aclnnFusedFloydAttentionGrad第二段接口
    ret = aclnnFusedFloydAttentionGrad(workspace.get(), workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnFusedFloydAttentionGrad failed. ERROR: %d\n", ret); return ret);

    // 4. （固定写法）同步等待任务执行结束
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    // 5. 获取输出的值，将device侧内存上的结果拷贝至host侧
    PrintOutResultFp16(dqShape, &dq.deviceAddr);
    PrintOutResultFp16(dk1dv1Shape, &dk1.deviceAddr);
    PrintOutResultFp16(dk1dv1Shape, &dv1.deviceAddr);
    PrintOutResultFp16(dk2dv2Shape, &dk2.deviceAddr);
    PrintOutResultFp16(dk2dv2Shape, &dv2.deviceAddr);

    return 0;
}
