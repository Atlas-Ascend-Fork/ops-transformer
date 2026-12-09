/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef FIA_ARCH38_STATIC_BUFFER_H
#define FIA_ARCH38_STATIC_BUFFER_H

#include <type_traits>
#include "fia_arch38_static_runtime.h"
#include "flash_attention_score_common_regbase_arch38.h"
#include "fia_arch38_buffers_policy.h"

namespace BaseApi {
static constexpr uint32_t kL1CapacityBytes = 512 * KB_TO_BYTES;

// P 和 BMM 结果沿用 C/V 固定事件，由 FIA 静态策略管理槽位。
using FiaArch38PBuffer =
    fia_arch38_matmul::Buffer<fia_arch38_matmul::BufferType::L1, fia_arch38_matmul::SyncType::CROSS_CORE_SYNC_FORWARD>;
using FiaArch38PBuffers = fia_arch38_matmul::BuffersPolicy3buff<fia_arch38_matmul::BufferType::L1,
                                                                fia_arch38_matmul::SyncType::CROSS_CORE_SYNC_FORWARD>;
using FiaArch38UbResultBuffer =
    fia_arch38_matmul::Buffer<fia_arch38_matmul::BufferType::UB, fia_arch38_matmul::SyncType::CROSS_CORE_SYNC_BOTH>;

template <typename INPUT_T, uint32_t s1Size, uint32_t s2Size, uint32_t dSize, uint32_t dvSize>
struct FiaArch38StaticL1Layout {
    static constexpr uint32_t pSlotBytes = s1Size * s2Size * sizeof(INPUT_T);
    static constexpr uint32_t qSlotBytes = s1Size * dSize * sizeof(INPUT_T);
    static constexpr uint32_t kSlotBytes = s2Size * dSize * sizeof(INPUT_T);
    static constexpr uint32_t vSlotBytes = s2Size * dvSize * sizeof(INPUT_T);
    static constexpr uint32_t qOffset = 3 * pSlotBytes;
    static constexpr uint32_t kOffset = qOffset + 2 * qSlotBytes;
    static constexpr uint32_t vOffset = kOffset + 2 * kSlotBytes;
    static_assert(vOffset + 2 * vSlotBytes <= kL1CapacityBytes);
    static_assert(pSlotBytes % BLOCK_BYTE == 0 && qSlotBytes % BLOCK_BYTE == 0 && kSlotBytes % BLOCK_BYTE == 0 &&
                  vSlotBytes % BLOCK_BYTE == 0);
};

// 所有偏移均为相对 UB 基址 0 的字节数。
template <typename T, typename Stage2T, typename INPUT_T, uint32_t s1Size, uint32_t s2Size, uint32_t dAligned,
          uint32_t bmm2Slots, bool singleBufStage1, bool hasAtten>
struct FiaArch38StaticUbLayout {
    static constexpr uint32_t bmm1SlotBytes = s1Size * s2Size * sizeof(T);
    static constexpr uint32_t bmm2SlotBytes = s1Size * dAligned * sizeof(T) + VfTailReadPadBytes<T, dAligned>();
    static constexpr uint32_t resultBytes = bmm2Slots * bmm2SlotBytes + 2 * bmm1SlotBytes;
    static constexpr uint32_t sumOffset = resultBytes;
    static constexpr uint32_t sumSlotBytes = 512;
    static constexpr uint32_t maxOffset = sumOffset + 3 * sumSlotBytes;
    static constexpr uint32_t maxSlotBytes = s1Size * sizeof(float);
    static constexpr uint32_t expOffset = maxOffset + 3 * maxSlotBytes;
    static constexpr uint32_t expSlotBytes = 512;
    static constexpr uint32_t stage2Offset = expOffset + 3 * expSlotBytes;
    static constexpr uint32_t stage2Bytes =
        s1Size * dAligned * sizeof(Stage2T) + VfTailReadPadBytes<Stage2T, dAligned>();
    static constexpr uint32_t commonOffset = stage2Offset + stage2Bytes;
    static constexpr uint32_t commonBytes = 512;
    static constexpr uint32_t stage1Offset = commonOffset + commonBytes;
    static constexpr uint32_t stage1SlotCount = singleBufStage1 ? 1 : 2;
    static constexpr uint32_t stage1SlotBytes = (s1Size + 1) * s2Size * sizeof(INPUT_T);
    static constexpr uint32_t maskOffset = stage1Offset + stage1SlotCount * stage1SlotBytes;
    static constexpr uint32_t maskBytes = hasAtten ? s1Size * s2Size : 0;
    static constexpr uint32_t lseOffset = maskOffset + maskBytes;
    static constexpr uint32_t lseBytes = s1Size * BLOCK_BYTE;
    static constexpr uint32_t totalBytes = lseOffset + lseBytes;

    static_assert(bmm1SlotBytes % BLOCK_BYTE == 0 && bmm2SlotBytes % BLOCK_BYTE == 0 &&
                  sumSlotBytes % BLOCK_BYTE == 0 && maxSlotBytes % BLOCK_BYTE == 0 && expSlotBytes % BLOCK_BYTE == 0 &&
                  stage2Bytes % BLOCK_BYTE == 0 && commonBytes % BLOCK_BYTE == 0);
    static_assert(sumSlotBytes % sizeof(float) == 0 && expSlotBytes % sizeof(float) == 0 &&
                  maxSlotBytes % sizeof(T) == 0 && stage2Bytes % sizeof(Stage2T) == 0);
    static_assert(stage1SlotBytes % BLOCK_BYTE == 0 && maskBytes % BLOCK_BYTE == 0 && lseBytes % BLOCK_BYTE == 0);
};

template <typename T, typename U>
__aicore__ inline LocalTensor<T> FiaArch38TensorView(const LocalTensor<U>& tensor)
{
    if constexpr (std::is_same_v<T, U>) {
        return tensor;
    } else {
        return tensor.template ReinterpretCast<T>();
    }
}
} // namespace BaseApi

#endif // FIA_ARCH38_STATIC_BUFFER_H
