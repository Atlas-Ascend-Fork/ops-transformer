/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#pragma once
#include "mega_mhc_streaming_layout.h"

namespace MegaMhc::Streaming {
using namespace AscendC;

__aicore__ inline uint64_t GetWorkspaceRowOffset(uint64_t row, uint32_t split, uint32_t splits, uint32_t blockRows)
{
    return (row / blockRows * splits + split) * blockRows + row % blockRows;
}

template <typename T>
__aicore__ inline void CopyIn(const LocalTensor<T>& dst, const GlobalTensor<T>& src, uint64_t offset, uint32_t rows,
                              uint32_t bytes, uint64_t srcStride, uint32_t dstStride,
                              CacheMode mode = CacheMode::CACHE_MODE_NORMAL, bool zeroPad = false)
{
    const uint32_t paddedBytes = (bytes + kDataBlockBytes - 1U) / kDataBlockBytes * kDataBlockBytes;
    DataCopyExtParams copy{static_cast<uint16_t>(rows), bytes,
                           rows > 1U ? static_cast<uint32_t>(srcStride - bytes) : 0U,
                           rows > 1U ? (dstStride - paddedBytes) / kDataBlockBytes : 0U, 0U};
    DataCopyPadExtParams<T> pad{zeroPad, 0U, 0U, T(0)};
    auto input = src[offset];
    input.template SetL2CacheHint<CacheRwMode::READ>(mode);
    DataCopyPad(dst, input, copy, pad);
}

template <typename T>
__aicore__ inline void CopyOut(const GlobalTensor<T>& dst, uint64_t offset, const LocalTensor<T>& src, uint32_t rows,
                               uint32_t bytes, uint64_t dstStride, uint32_t srcStride,
                               CacheMode mode = CacheMode::CACHE_MODE_NORMAL)
{
    const uint32_t paddedBytes = (bytes + kDataBlockBytes - 1U) / kDataBlockBytes * kDataBlockBytes;
    DataCopyExtParams copy{static_cast<uint16_t>(rows), bytes,
                           rows > 1U ? (srcStride - paddedBytes) / kDataBlockBytes : 0U,
                           rows > 1U ? static_cast<uint32_t>(dstStride - bytes) : 0U, 0U};
    auto output = dst[offset];
    output.template SetL2CacheHint<CacheRwMode::WRITE>(mode);
    DataCopyPad(output, src, copy);
}
} // namespace MegaMhc::Streaming
