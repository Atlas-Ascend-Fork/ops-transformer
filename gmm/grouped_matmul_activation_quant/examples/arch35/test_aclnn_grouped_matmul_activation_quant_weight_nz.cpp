/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdio>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

#include "acl/acl.h"
#include "aclnnop/aclnn_grouped_matmul_activation_quant_weight_nz.h"

/*!
 * \file test_aclnn_grouped_matmul_activation_quant_weight_nz.cpp
 * \brief GroupedMatmulActivationQuant WeightNz MXFP8 aclnn example for Ascend 950PR/Ascend 950DT.
 */

#define CHECK_RET(cond, return_expr) \
    do { \
        if (!(cond)) { \
            return_expr; \
        } \
    } while (0)

#define CHECK_FREE_RET(cond, return_expr) \
    do { \
        if (!(cond)) { \
            Finalize(deviceId, stream); \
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
    for (auto dim : shape) {
        shapeSize *= dim;
    }
    return shapeSize;
}

template <typename T1, typename T2>
auto CeilDiv(T1 a, T2 b) -> T1
{
    if (b == 0) {
        return a;
    }
    return (a + b - 1) / b;
}

int Init(int32_t deviceId, aclrtStream* stream)
{
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
    return ACL_SUCCESS;
}

void Finalize(int32_t deviceId, aclrtStream stream)
{
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
}

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                    aclDataType dataType, aclFormat formatType, aclTensor** tensor)
{
    auto size = GetShapeSize(shape) * sizeof(T);
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);

    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, formatType, shape.data(),
                              shape.size(), *deviceAddr);
    return ACL_SUCCESS;
}

template <typename T>
int CreateAclTensorList(const std::vector<std::vector<T>>& hostData, const std::vector<std::vector<int64_t>>& shapes,
                        void** deviceAddr, aclDataType dataType, aclFormat formatType, aclTensorList** tensorList)
{
    int size = static_cast<int>(shapes.size());
    std::vector<aclTensor*> tensors(size, nullptr);
    for (int i = 0; i < size; ++i) {
        int ret = CreateAclTensor<T>(hostData[i], shapes[i], deviceAddr + i, dataType, formatType, &tensors[i]);
        CHECK_RET(ret == ACL_SUCCESS, return ret);
    }
    *tensorList = aclCreateTensorList(tensors.data(), size);
    return ACL_SUCCESS;
}

template <typename T>
int CreateAclTensorListWithStorageShape(const std::vector<std::vector<T>>& hostData,
                                        const std::vector<std::vector<int64_t>>& viewShapes,
                                        const std::vector<std::vector<int64_t>>& storageShapes,
                                        const std::vector<std::vector<int64_t>>& strides, void** deviceAddr,
                                        aclDataType dataType, aclFormat formatType, aclTensorList** tensorList)
{
    int size = static_cast<int>(storageShapes.size());
    std::vector<aclTensor*> tensors(size, nullptr);
    for (int i = 0; i < size; ++i) {
        auto storageSize = hostData[i].size() * sizeof(T);
        auto ret = aclrtMalloc(deviceAddr + i, storageSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);

        ret = aclrtMemcpy(*(deviceAddr + i), storageSize, hostData[i].data(), storageSize, ACL_MEMCPY_HOST_TO_DEVICE);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

        tensors[i] = aclCreateTensor(viewShapes[i].data(), viewShapes[i].size(), dataType, strides[i].data(), 0,
                                     formatType, storageShapes[i].data(), storageShapes[i].size(), *(deviceAddr + i));
    }
    *tensorList = aclCreateTensorList(tensors.data(), size);
    return ACL_SUCCESS;
}

int RunGroupedMatmulActivationQuantWeightNz(int32_t deviceId, aclrtStream& stream, bool a8w4)
{
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    constexpr int64_t EXPERT_COUNT = 2L;
    constexpr int64_t ROWS_PER_EXPERT = 2L;
    const int64_t e = EXPERT_COUNT;
    const int64_t m = EXPERT_COUNT * ROWS_PER_EXPERT;
    constexpr int64_t MXFP8_K = 64L;
    constexpr int64_t A8W4_K = 128L;
    constexpr int64_t OUTPUT_N = 128L;
    constexpr int64_t NZ_C0 = 32L;
    constexpr int64_t NZ_INNER_N = 16L;
    constexpr int64_t MX_SCALE_BLOCK = 64L;
    constexpr int64_t MX_SCALE_PAIR = 2L;
    constexpr int64_t FP4_VALUES_PER_BYTE = 2L;
    constexpr uint8_t FP8_ONE = 0x38U;
    constexpr uint8_t PACKED_FP4_ONES = 0x22U;
    constexpr uint8_t E8M0_ONE = 127U;
    const int64_t k = a8w4 ? A8W4_K : MXFP8_K;
    const int64_t n = OUTPUT_N;
    const int64_t kScaleBlock = CeilDiv(k, MX_SCALE_BLOCK);
    const int64_t nScaleBlock = CeilDiv(n, MX_SCALE_BLOCK);

    std::vector<int64_t> xShape = {m, k};
    std::vector<int64_t> groupListShape = {e};
    std::vector<std::vector<int64_t>> weightViewShapes = {{e, k, n}};
    std::vector<std::vector<int64_t>> weightStorageShapes = {
        {e, CeilDiv(n, NZ_C0), CeilDiv(k, NZ_INNER_N), NZ_INNER_N, NZ_C0}};
    std::vector<std::vector<int64_t>> weightStrides = {{k * n, n, 1}};
    std::vector<std::vector<int64_t>> weightScaleShapes = {{e, kScaleBlock, n, MX_SCALE_PAIR}};
    const std::vector<std::vector<int64_t>> weightScaleStorageShapes = {{e, n, kScaleBlock, MX_SCALE_PAIR}};
    const std::vector<std::vector<int64_t>> weightScaleStrides = {
        {n * kScaleBlock * MX_SCALE_PAIR, MX_SCALE_PAIR, kScaleBlock * MX_SCALE_PAIR, 1}};
    if (a8w4) {
        weightStorageShapes = {{e, k / NZ_C0, n / NZ_INNER_N, NZ_INNER_N, NZ_C0}};
        weightStrides = {{k * n, 1, k}};
    }
    std::vector<int64_t> xScaleShape = {m, kScaleBlock, MX_SCALE_PAIR};
    std::vector<int64_t> yShape = {m, n};
    std::vector<int64_t> yScaleShape = {m, nScaleBlock, MX_SCALE_PAIR};

    std::vector<uint8_t> xHostData(GetShapeSize(xShape), a8w4 ? FP8_ONE : 1);
    std::vector<int64_t> groupListHostData(EXPERT_COUNT, ROWS_PER_EXPERT);
    const auto weightBytes = GetShapeSize(weightStorageShapes[0]) / (a8w4 ? FP4_VALUES_PER_BYTE : 1);
    std::vector<uint8_t> weightHostData(weightBytes, a8w4 ? PACKED_FP4_ONES : 1);
    std::vector<uint8_t> weightScaleHostData(GetShapeSize(weightScaleShapes[0]), a8w4 ? E8M0_ONE : 1);
    std::vector<uint8_t> xScaleHostData(GetShapeSize(xScaleShape), a8w4 ? E8M0_ONE : 1);
    std::vector<uint8_t> yHostData(GetShapeSize(yShape), 0);
    std::vector<uint8_t> yScaleHostData(GetShapeSize(yScaleShape), 0);

    void* xDeviceAddr = nullptr;
    void* groupListDeviceAddr = nullptr;
    void* weightDeviceAddr = nullptr;
    void* weightScaleDeviceAddr = nullptr;
    void* xScaleDeviceAddr = nullptr;
    void* yDeviceAddr = nullptr;
    void* yScaleDeviceAddr = nullptr;

    aclTensor* x = nullptr;
    aclTensor* groupList = nullptr;
    aclTensorList* weight = nullptr;
    aclTensorList* weightScale = nullptr;
    aclTensorList* bias = nullptr;
    aclTensor* xScale = nullptr;
    aclTensor* y = nullptr;
    aclTensor* yScale = nullptr;

    ret = CreateAclTensor<uint8_t>(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_FLOAT8_E4M3FN,
                                   aclFormat::ACL_FORMAT_ND, &x);
    std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor*)> xTensorPtr(x, aclDestroyTensor);
    std::unique_ptr<void, aclError (*)(void*)> xDeviceAddrPtr(xDeviceAddr, aclrtFree);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = CreateAclTensor<int64_t>(groupListHostData, groupListShape, &groupListDeviceAddr, aclDataType::ACL_INT64,
                                   aclFormat::ACL_FORMAT_ND, &groupList);
    std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor*)> groupListTensorPtr(groupList, aclDestroyTensor);
    std::unique_ptr<void, aclError (*)(void*)> groupListDeviceAddrPtr(groupListDeviceAddr, aclrtFree);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    std::vector<std::vector<uint8_t>> weightHostDataList = {weightHostData};
    ret = CreateAclTensorListWithStorageShape<uint8_t>(
        weightHostDataList, weightViewShapes, weightStorageShapes, weightStrides, &weightDeviceAddr,
        a8w4 ? ACL_FLOAT4_E2M1 : ACL_FLOAT8_E4M3FN, aclFormat::ACL_FORMAT_FRACTAL_NZ, &weight);
    std::unique_ptr<aclTensorList, aclnnStatus (*)(const aclTensorList*)> weightTensorListPtr(weight,
                                                                                              aclDestroyTensorList);
    std::unique_ptr<void, aclError (*)(void*)> weightDeviceAddrPtr(weightDeviceAddr, aclrtFree);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    std::vector<std::vector<uint8_t>> weightScaleHostDataList = {weightScaleHostData};
    if (a8w4) {
        ret = CreateAclTensorListWithStorageShape<uint8_t>(
            weightScaleHostDataList, weightScaleShapes, weightScaleStorageShapes, weightScaleStrides,
            &weightScaleDeviceAddr, ACL_FLOAT8_E8M0, ACL_FORMAT_ND, &weightScale);
    } else {
        ret = CreateAclTensorList<uint8_t>(weightScaleHostDataList, weightScaleShapes, &weightScaleDeviceAddr,
                                           ACL_FLOAT8_E8M0, ACL_FORMAT_ND, &weightScale);
    }
    std::unique_ptr<aclTensorList, aclnnStatus (*)(const aclTensorList*)> weightScaleTensorListPtr(
        weightScale, aclDestroyTensorList);
    std::unique_ptr<void, aclError (*)(void*)> weightScaleDeviceAddrPtr(weightScaleDeviceAddr, aclrtFree);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = CreateAclTensor<uint8_t>(xScaleHostData, xScaleShape, &xScaleDeviceAddr, aclDataType::ACL_FLOAT8_E8M0,
                                   aclFormat::ACL_FORMAT_ND, &xScale);
    std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor*)> xScaleTensorPtr(xScale, aclDestroyTensor);
    std::unique_ptr<void, aclError (*)(void*)> xScaleDeviceAddrPtr(xScaleDeviceAddr, aclrtFree);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = CreateAclTensor<uint8_t>(yHostData, yShape, &yDeviceAddr, aclDataType::ACL_FLOAT8_E4M3FN,
                                   aclFormat::ACL_FORMAT_ND, &y);
    std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor*)> yTensorPtr(y, aclDestroyTensor);
    std::unique_ptr<void, aclError (*)(void*)> yDeviceAddrPtr(yDeviceAddr, aclrtFree);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = CreateAclTensor<uint8_t>(yScaleHostData, yScaleShape, &yScaleDeviceAddr, aclDataType::ACL_FLOAT8_E8M0,
                                   aclFormat::ACL_FORMAT_ND, &yScale);
    std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor*)> yScaleTensorPtr(yScale, aclDestroyTensor);
    std::unique_ptr<void, aclError (*)(void*)> yScaleDeviceAddrPtr(yScaleDeviceAddr, aclrtFree);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    const char* activationType = "gelu_tanh";
    int64_t groupListType = 1;
    aclIntArray* tuningConfig = nullptr;
    const char* quantMode = "mx";
    const char* roundMode = "rint";
    int64_t scaleAlg = 0;
    float dstTypeMax = 0.0F;
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    void* workspaceAddr = nullptr;

    ret = aclnnGroupedMatmulActivationQuantWeightNzGetWorkspaceSize(
        x, groupList, weight, weightScale, bias, xScale, activationType, groupListType, tuningConfig, quantMode,
        roundMode, scaleAlg, dstTypeMax, y, yScale, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("aclnnGroupedMatmulActivationQuantWeightNzGetWorkspaceSize failed. ERROR: %d\n", ret);
              return ret);

    std::unique_ptr<void, aclError (*)(void*)> workspaceAddrPtr(nullptr, aclrtFree);
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
        workspaceAddrPtr.reset(workspaceAddr);
    }

    ret = aclnnGroupedMatmulActivationQuantWeightNz(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnGroupedMatmulActivationQuantWeightNz failed. ERROR: %d\n", ret);
              return ret);

    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    LOG_PRINT("y shape is: [%ld, %ld]\n", yShape[0], yShape[1]);
    LOG_PRINT("yScale shape is: [%ld, %ld, %ld]\n", yScaleShape[0], yScaleShape[1], yScaleShape[2]);
    LOG_PRINT("GroupedMatmulActivationQuantWeightNz example execute success.\n");
    return ACL_SUCCESS;
}

int main(int argc, char** argv)
{
    const bool a8w4 = argc > 1 && std::strcmp(argv[1], "--a8w4") == 0;
    int32_t deviceId = 0;
    aclrtStream stream = nullptr;
    auto ret = RunGroupedMatmulActivationQuantWeightNz(deviceId, stream, a8w4);
    CHECK_FREE_RET(ret == ACL_SUCCESS, LOG_PRINT("RunGroupedMatmulActivationQuantWeightNz failed. ERROR: %d\n", ret);
                   return ret);

    Finalize(deviceId, stream);
    return ACL_SUCCESS;
}
