/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MEGA_MOE_EXPERT_COUNT_H
#define MEGA_MOE_EXPERT_COUNT_H

#include "../common/mega_moe_sync.h"
#include "kernel_operator.h"
#include "../common/mega_moe_constants.h"
#include "../mega_moe_vf/mega_moe_expert_count_vf.h"

namespace MegaMoeImpl {

// count 整表检查失败后的重试间隔。
constexpr int64_t COUNT_TABLE_POLL_BACKOFF_CYCLES = 500;

// MTE 在 GM 中为每个计数分配 512 字节的槽，搬入 UB 后计数紧密排列。
// pending 为独立、32B 对齐的 UB 暂存区（至少一个 int32）。
// 首次立即读取；失败后等待 500 cycle，再重读整表。成功快照直接交给后续 VF cumsum。
// 调用方保证在 AIV 上执行，且 elementCount > 0。
template <uint32_t EpochShift = MTE_COUNT_TAG_SHIFT>
__aicore__ inline void WaitForCountTable(__gm__ int32_t* countGm, __ubuf__ int32_t* counts, __ubuf__ int32_t* pending,
                                         uint32_t elementCount, uint32_t expectedSyncRoundTag)
{
    // 首次搬运前保护此前的 Vector 访问；重试时上一轮 V_S 和 Scalar 判断已保证 VF 完成。
    PipeFence<PIPE_V, PIPE_MTE2, SYNC_EVENT_ID2>();
    while (true) {
        // Compact 将每个 GM 槽首部的 4B 紧密排入 UB，保持后续 epoch 校验和前缀和布局不变。
        CopyGmToUb(
            counts, countGm,
            CopyRows{static_cast<uint16_t>(elementCount), sizeof(int32_t), MTE_COUNT_SLOT_BYTES, sizeof(int32_t)},
            GmLoadCacheMode::NORMAL_FIRST_VICTIM, true);
        PipeFence<PIPE_MTE2, PIPE_V, SYNC_EVENT_ID2>();
        CheckCountRoundTagsVF<EpochShift>(reinterpret_cast<__ubuf__ uint32_t*>(counts),
                                          reinterpret_cast<__ubuf__ uint32_t*>(pending), elementCount,
                                          expectedSyncRoundTag);
        PipeFence<PIPE_V, PIPE_S, SYNC_EVENT_ID2>();
        if (pending[0U] == 0) {
            return;
        }
        int64_t startCycle = GetDeviceCycle();
        while (GetDeviceCycle() - startCycle < COUNT_TABLE_POLL_BACKOFF_CYCLES) {
        }
    }
}

} // namespace MegaMoeImpl

#endif // MEGA_MOE_EXPERT_COUNT_H
