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
 * \file aicpu_common.h
 * \brief AICPU算子的公共函数头文件
 */

#ifndef AICPU_COMMON_H
#define AICPU_COMMON_H

#include <algorithm>
#include <cstdint>
#include <vector>
#include "log.h"
#include "cpu_tensor.h"
#include "cpu_context.h"

namespace aicpu {
template <typename T>
inline typename std::enable_if<std::is_integral_v<T>, bool>::type GetAttrValue(CpuKernelContext& ctx,
                                                                               const std::string& name, T& value)
{
    auto attr = ctx.GetAttr(name);
    if (!attr) {
        KERNEL_LOG_ERROR("attr is null: %s", name.c_str());
        return false;
    }
    value = static_cast<T>(attr->GetInt());
    return true;
}

inline bool GetAttrValue(CpuKernelContext& ctx, const std::string& name, std::string& value)
{
    auto attr = ctx.GetAttr(name);
    if (!attr) {
        KERNEL_LOG_ERROR("attr is null: %s", name.c_str());
        return false;
    }
    value = attr->GetString();
    return true;
}

inline bool GetAttrValue(CpuKernelContext& ctx, const std::string& name, bool& value)
{
    auto attr = ctx.GetAttr(name);
    if (!attr) {
        KERNEL_LOG_ERROR("attr is null: %s", name.c_str());
        return false;
    }
    value = attr->GetBool();
    return true;
}

template <typename T>
inline typename std::enable_if<std::is_integral_v<T>, void>::type GetAttrValueOpt(CpuKernelContext& ctx,
                                                                                  const std::string& name, T& value)
{
    auto attr = ctx.GetAttr(name);
    if (attr != nullptr) {
        value = static_cast<T>(attr->GetInt());
    }
}

inline void GetAttrValueOpt(CpuKernelContext& ctx, const std::string& name, std::string& value)
{
    auto attr = ctx.GetAttr(name);
    if (attr != nullptr) {
        value = attr->GetString();
    }
}

inline void GetAttrValueOpt(CpuKernelContext& ctx, const std::string& name, bool& value)
{
    auto attr = ctx.GetAttr(name);
    if (attr != nullptr) {
        value = attr->GetBool();
    }
}

inline bool IsTensorExists(const Tensor* tensor)
{
    return (tensor != nullptr && tensor->GetData() != nullptr);
}

inline std::vector<int64_t> GetTensorDataAsInt64(const Tensor* tensor)
{
    std::vector<int64_t> result{};

    if (!IsTensorExists(tensor)) {
        return result;
    }

    int64_t size = tensor->NumElements();
    if (size <= 0) {
        return result;
    }

    result.resize(size);

    void* data = tensor->GetData();
    switch (tensor->GetDataType()) {
        case DT_INT32:
            std::transform(static_cast<int32_t*>(data), static_cast<int32_t*>(data) + size, result.begin(),
                           [](int32_t v) { return static_cast<int64_t>(v); });
            break;
        case DT_INT64:
            std::copy(static_cast<int64_t*>(data), static_cast<int64_t*>(data) + size, result.begin());
            break;
        case DT_INT16:
            std::transform(static_cast<int16_t*>(data), static_cast<int16_t*>(data) + size, result.begin(),
                           [](int16_t v) { return static_cast<int64_t>(v); });
            break;
        case DT_UINT32:
            std::transform(static_cast<uint32_t*>(data), static_cast<uint32_t*>(data) + size, result.begin(),
                           [](uint32_t v) { return static_cast<int64_t>(v); });
            break;
        case DT_UINT64:
            std::transform(static_cast<uint64_t*>(data), static_cast<uint64_t*>(data) + size, result.begin(),
                           [](uint64_t v) { return static_cast<int64_t>(v); });
            break;
        case DT_UINT16:
            std::transform(static_cast<uint16_t*>(data), static_cast<uint16_t*>(data) + size, result.begin(),
                           [](uint16_t v) { return static_cast<int64_t>(v); });
            break;
        default:
            KERNEL_LOG_ERROR("Tensor is unable to cast to int64_t, the datatype is : %u",
                             static_cast<uint32_t>(tensor->GetDataType()));
            break;
    }
    return result;
}
} // namespace aicpu

#endif
