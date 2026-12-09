/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef FIA_ARCH38_STATIC_RUNTIME_H
#define FIA_ARCH38_STATIC_RUNTIME_H

#include "kernel_operator.h"

namespace BaseApi {
struct FiaArch38EmptyResource {};

// 事件号按 HardEvent 方向独立编号，基准值后的连续编号对应各缓冲槽。
struct FiaArch38FixedEvents {
    static constexpr uint32_t doubleBufferSlots = 2;

    static constexpr AscendC::TEventID q = 0; // MTE2_MTE1 / MTE1_MTE2
    static constexpr AscendC::TEventID k = q + doubleBufferSlots;
    static constexpr AscendC::TEventID v = k + doubleBufferSlots;
    static constexpr AscendC::TEventID l0aReady = 0; // MTE1_M
    static constexpr AscendC::TEventID l0bReady = l0aReady + doubleBufferSlots;
    static constexpr AscendC::TEventID l0aFree = 0; // M_MTE1
    static constexpr AscendC::TEventID l0bFree = l0aFree + doubleBufferSlots;
    static constexpr AscendC::TEventID l0c = 0; // M_FIX / FIX_M

    static constexpr AscendC::TEventID c1 = 0; // FIX_V / V_FIX
    static constexpr AscendC::TEventID c2 = c1 + doubleBufferSlots;
    static constexpr AscendC::TEventID p = 0;    // MTE3_MTE1
    static constexpr AscendC::TEventID vec2 = 0; // MTE3_V / V_MTE3
    static constexpr AscendC::TEventID stage1 = vec2 + doubleBufferSlots;
    static constexpr AscendC::TEventID lse = stage1 + doubleBufferSlots;
    static constexpr AscendC::TEventID initOutput = lse + 1; // V_MTE3
    static constexpr AscendC::TEventID mask = 0;             // V_MTE2 / MTE2_V
};

template <AscendC::TEventID Base>
struct FiaArch38FixedEventSlots {
    __aicore__ inline constexpr AscendC::TEventID operator[](uint32_t slot) const
    {
        return static_cast<AscendC::TEventID>(Base + slot);
    }
};

__aicore__ inline void InitFiaArch38StaticRuntime()
{
    AscendC::InitSocState();
}

__aicore__ inline void FinishFiaArch38StaticRuntime()
{
    using Events = FiaArch38FixedEvents;
    // 按实际绑定的槽位回收 L0A 和 L0B 的可写事件。
    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(Events::l0aFree);
    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(Events::l0aFree + 1);
    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(Events::l0bFree);
    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(Events::l0bFree + 1);
    AscendC::PipeBarrier<PIPE_ALL>();
}

template <typename T>
__aicore__ inline AscendC::LocalTensor<T> FiaArch38TensorAt(AscendC::TPosition position, uint32_t offsetBytes,
                                                            uint32_t sizeBytes)
{
    return AscendC::LocalTensor<T>(position, offsetBytes, sizeBytes / sizeof(T));
}

template <typename T>
__aicore__ inline void InitFiaArch38OutputStatic(AscendC::GlobalTensor<T> output, int64_t size, T value)
{
    if (size <= 0) {
        return;
    }
    // CleanOutput 在主缓冲区使用前执行，沿用 SDK InitOutput 的分块大小。
    constexpr uint32_t scratchBytes = 8192;
    constexpr uint32_t chunkBytes = 255 * 32;
    constexpr uint32_t chunkElements = chunkBytes / sizeof(T);
    static_assert(chunkBytes <= scratchBytes && chunkBytes % sizeof(T) == 0);
    auto scratch = FiaArch38TensorAt<T>(AscendC::TPosition::LCM, 0, scratchBytes);
    AscendC::Duplicate(scratch, value, chunkElements);
    constexpr auto ready = FiaArch38FixedEvents::initOutput;
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ready);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ready);
    // GM 总长度和偏移使用 64 位，单次搬运长度受固定分块大小限制。
    int64_t offset = 0;
    const int64_t rounds = size / chunkElements;
    const int64_t tail = size % chunkElements;
    const AscendC::DataCopyExtParams chunkParams{1, chunkBytes, 0, 0, 0};
    for (int64_t round = 0; round < rounds; ++round) {
        AscendC::DataCopyPad(output[offset], scratch, chunkParams);
        offset += chunkElements;
    }
    if (tail != 0) {
        const AscendC::DataCopyExtParams tailParams{1, static_cast<uint32_t>(tail * sizeof(T)), 0, 0, 0};
        AscendC::DataCopyPad(output[offset], scratch, tailParams);
    }
}
} // namespace BaseApi

#endif // FIA_ARCH38_STATIC_RUNTIME_H
