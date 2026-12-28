/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GBSA_FULL_QUANT_UNION_TASK_HPP
#define GBSA_FULL_QUANT_UNION_TASK_HPP

#include "gbsa_arch22_layout_utils.hpp"

namespace GbsaKernelArch22::Int8 {

constexpr uint32_t MAX_UNION_QUERY_TOKENS = 16U;

// Offsets are element counts. Q, Q scale and O share the same logical rows;
// batched LSE always has head-major layout, including when Q is BSND.
struct UnionRowAddress {
    uint64_t qScaleBase;
    uint64_t lseBase;
    uint32_t groupSize;
    uint32_t qTokenStride;
    uint32_t qHeadStride;
    uint32_t lseTokenStride;
    uint32_t lseHeadStride;

    __aicore__ inline bool HasContiguousQRows() const
    {
        return qHeadStride == 1U && qTokenStride == groupSize;
    }

    __aicore__ inline uint64_t QRowOffset(uint32_t row) const
    {
        return qScaleBase + static_cast<uint64_t>(row / groupSize) * qTokenStride +
               static_cast<uint64_t>(row % groupSize) * qHeadStride;
    }

    __aicore__ inline uint64_t LseOffset(uint32_t row) const
    {
        return lseBase + static_cast<uint64_t>(row / groupSize) * lseTokenStride +
               static_cast<uint64_t>(row % groupSize) * lseHeadStride;
    }
};

struct UnionTaskInfo {
    UnionRowAddress rows;
    uint64_t sparseRow;
    uint64_t sparseIdxBase;
    uint64_t exactMaskBase;
    uint64_t kvStorageStart;
    uint32_t kvLength;
    uint32_t batch;
    uint32_t kvHead;
    uint32_t taskRows;
};

__aicore__ inline UnionRowAddress MakeUnionRowAddress(uint32_t layout, uint32_t headCount, uint32_t capacity,
                                                      uint32_t groupSize, uint32_t batch, uint64_t storageStart,
                                                      uint32_t token, uint32_t kvHead)
{
    const uint32_t head = kvHead * groupSize;
    const uint64_t storageToken = storageStart + token;
    return {TensorOffset(layout, batch, token, storageToken, head, headCount, 1U, capacity),
            GbsaKernelArch22::LseOffset(layout, batch, token, storageToken, head, headCount, capacity),
            groupSize,
            layout == 2U ? 1U : headCount,
            layout == 2U ? capacity : 1U,
            layout == 0U ? headCount : 1U,
            layout == 0U ? 1U : capacity};
}

} // namespace GbsaKernelArch22::Int8
#endif // GBSA_FULL_QUANT_UNION_TASK_HPP
