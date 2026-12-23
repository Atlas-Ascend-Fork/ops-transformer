/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GBSA_ARCH22_LAYOUT_UTILS_HPP
#define GBSA_ARCH22_LAYOUT_UTILS_HPP
#include "kernel_operator.h"
namespace GbsaKernelArch22 {
// 0=TND, 1=BSND, 2=BNSD. Storage capacity and effective length are distinct.
// This adapter lets the existing per-core task cursor handle fixed-capacity batches
// without materializing a prefix tensor or rescanning batches for every task.
struct StoragePrefix {
    AscendC::GlobalTensor<int64_t> tensor;
    uint32_t capacity = 0;
    __aicore__ inline void Init(GM_ADDR address, uint32_t seqCapacity)
    {
        capacity = seqCapacity;
        if (address != nullptr) {
            tensor.SetGlobalBuffer((__gm__ int64_t*)address);
        }
    }
    __aicore__ inline int64_t GetValue(uint32_t batch) const
    {
        return capacity != 0U ? static_cast<int64_t>(batch) * capacity : tensor.GetValue(batch);
    }
};
__aicore__ inline uint64_t TensorOffset(uint32_t layout, uint32_t batch, uint32_t token, uint64_t storageToken,
                                        uint32_t head, uint32_t heads, uint32_t dim, uint32_t capacity)
{
    if (layout == 2U) {
        return ((static_cast<uint64_t>(batch) * heads + head) * capacity + token) * dim;
    }
    return (static_cast<uint64_t>(storageToken) * heads + head) * dim;
}
__aicore__ inline uint64_t LseOffset(uint32_t layout, uint32_t batch, uint32_t token, uint32_t storageToken,
                                     uint32_t head, uint32_t heads, uint32_t capacity)
{
    return TensorOffset(layout == 0U ? 0U : 2U, batch, token, storageToken, head, heads, 1U, capacity);
}

// Unified section cursor for Arch22: visits [batch, kvHead, qUnit] monotonically without Arch35 headers.
struct HeadCursorArch22 {
    int64_t qStorageStart = 0;
    uint32_t qStorageLen = 0U;
    uint32_t qActualLen = 0U;
    uint32_t qUnits = 0U;
    uint32_t groupBase = 0U;
    uint32_t nextGroupBase = 0U;
    int64_t kvStorageStart = 0;
    uint32_t kvStorageLen = 0U;
    uint32_t kvActualLen = 0U;
    uint32_t nextBatch = 0U;
    uint32_t rowStart = 0U;
    uint32_t rowEnd = 0U;
    uint32_t head = 0U;
    uint32_t headStart = 0U;
    uint32_t headEnd = 0U;
};

template <bool IsPaged, bool IsUnion = false, class SeqUsedTensor>
__aicore__ inline void AdvanceHeadCursorArch22(uint32_t row, uint32_t kvHeads, bool hasSequsedQ, bool hasSequsedKv,
                                               const StoragePrefix& gCuSeqLengths, const StoragePrefix& gCuSeqLengthsKv,
                                               SeqUsedTensor& gSequsedQ, SeqUsedTensor& gSequsedKv,
                                               HeadCursorArch22& cursor, uint32_t blockShapeX = 1U)
{
    if (row >= cursor.headEnd) {
        if (row >= cursor.rowEnd) {
            do {
                const uint32_t b = cursor.nextBatch;
                cursor.rowStart = cursor.rowEnd;
                cursor.groupBase = cursor.nextGroupBase;
                cursor.qStorageStart = gCuSeqLengths.GetValue(b);
                const int64_t qStorageEnd = gCuSeqLengths.GetValue(b + 1U);
                cursor.qStorageLen = static_cast<uint32_t>(qStorageEnd - cursor.qStorageStart);
                cursor.qActualLen = hasSequsedQ ? static_cast<uint32_t>(gSequsedQ.GetValue(b)) : cursor.qStorageLen;
                if constexpr (IsUnion) {
                    cursor.qUnits = (cursor.qActualLen + blockShapeX - 1U) / blockShapeX;
                } else {
                    cursor.qUnits = cursor.qActualLen;
                }
                cursor.nextGroupBase += cursor.qUnits;
                cursor.rowEnd += cursor.qUnits * kvHeads;
                ++cursor.nextBatch;
            } while (row >= cursor.rowEnd);
            const uint32_t batch = cursor.nextBatch - 1U;
            if constexpr (IsPaged) {
                cursor.kvStorageStart = 0;
                cursor.kvStorageLen = 0U;
                cursor.kvActualLen = static_cast<uint32_t>(gSequsedKv.GetValue(batch));
            } else {
                cursor.kvStorageStart = gCuSeqLengthsKv.GetValue(batch);
                cursor.kvStorageLen =
                    static_cast<uint32_t>(gCuSeqLengthsKv.GetValue(batch + 1U) - cursor.kvStorageStart);
                cursor.kvActualLen =
                    hasSequsedKv ? static_cast<uint32_t>(gSequsedKv.GetValue(batch)) : cursor.kvStorageLen;
            }
        }
        cursor.head = (row - cursor.rowStart) / cursor.qUnits;
        cursor.headStart = cursor.rowStart + cursor.head * cursor.qUnits;
        cursor.headEnd = cursor.headStart + cursor.qUnits;
    }
}

} // namespace GbsaKernelArch22
#endif
