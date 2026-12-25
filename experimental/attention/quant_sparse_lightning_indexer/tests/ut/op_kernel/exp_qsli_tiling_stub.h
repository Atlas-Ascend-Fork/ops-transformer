/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef EXP_QSLI_TILING_STUB_H
#define EXP_QSLI_TILING_STUB_H

#include <cstdint>
#include <cstring>

namespace optiling {
struct QLIV2TilingDataConsumer {
    uint32_t bSize = 0;
    uint32_t n2Size = 0;
    uint32_t gSize = 0;
    uint32_t s1Size = 0;
    uint32_t s2Size = 0;
    uint32_t sparseCount = 0;
    uint32_t usedCoreNum = 0;
    uint32_t blockSize = 0;
    uint32_t maxBlockNumPerBatch = 0;
    uint32_t sparseMode = 0;
    uint32_t cmpRatio = 0;
    uint32_t returnValue = 0;
    int32_t maxSeqlenQ = -1;
    uint32_t keyStride0 = 0;
    uint32_t keyDequantScaleStride0 = 0;
    uint32_t quantMode = 2;
    uint32_t candidateMode = 2;
    uint32_t candidateTopkBlocks = 2048;
    uint32_t candidateBlockSize = 8;
};
} // namespace optiling

using optiling::QLIV2TilingDataConsumer;

template <typename T>
inline void InitExpQsliTilingData(const uint8_t* tiling, T* tilingData)
{
    std::memcpy(tilingData, tiling, sizeof(T));
}

#ifdef GET_TILING_DATA_WITH_STRUCT
#undef GET_TILING_DATA_WITH_STRUCT
#endif

#define GET_TILING_DATA_WITH_STRUCT(tilingStruct, tilingData, tilingArg) \
    tilingStruct tilingData; \
    InitExpQsliTilingData(reinterpret_cast<const uint8_t*>(tilingArg), &tilingData)

#endif // EXP_QSLI_TILING_STUB_H
