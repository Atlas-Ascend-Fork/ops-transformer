/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include "basic_api/kernel_basic_intf.h"

namespace ChunkGatedDeltaRuleArch92 {

// 核间同步描述谁完成了什么；枚举值为 slot 0 的 mode-2 flag ID。
// 一个 AIC 与一个 AIV 共享计数握手：每个 head 的 Notify/Wait 必须成对收尾。
// Kernel entry must select MIX_AIC_1_1. Event IDs are retained, but each complete
// matrix is published by the single physical AIV, not once per logical 32-row slice.
// Cross-core credits and per-core Mutex ownership protect different resources.
enum class CubeToVectorEvent : uint16_t {
    PrefixScoresReady = 0,   // FIX: KKT/QKT 已从 L0C 搬到一个 AIV 的 UB；slot 1 使用 flag 10。
    StateDeltaReady = 2,     // FIX: delta=R.T()@Kg 已从 L0C 搬到 UB。
    StateBufferFree = 9,     // MTE1: L1 S is reusable; L0B S remains live through MMAD 6/7.
    ChunkSlotFree = 11,      // MTE1: L1 slot may be reused after the last P/Z read; slot1 uses 12.
    ResidualReady = 14,      // P3 only, FIX: Z in BF16 L1. P4 reserves ID14 for all-AIV mode0.
    PeerPacketReadDone = 15, // MTE2: peer GM half-package is completely read into THIS Cube's L1.
};

enum class VectorToCubeEvent : uint16_t {
    PrefixScoresBufferFree = 1, // V: KKT/QKT 消费完毕，Cube 可以复用 UB；slot 1 使用 flag 13。
    StateDeltaBufferFree = 3,   // MTE3: aliased S source read done; final chunk: finalState source done.
    InverseInputsReady = 4,     // MTE3: 求逆/状态投影所需数据已到 L1；slot 1 使用 flag 5。
    CausalScoresReady = 6,      // MTE3: maskedQkt 已到 L1；slot 1 使用 flag 7。
    StateReady = 8,             // MTE3: BF16 状态副本已到 L1。
    // flag 15 原为 AIV 回传 R 的完成通知；R 直达 L1 后不再使用，其他 flag 编号保持不变。
};

// P4, AIV only: all groups have exactly one B1 paired task and the same N.
// Flag 14 is exclusively mode-0 here: both ends of ResidualReady(mode-2)
// are disabled. StateDeltaReady already implies the earlier Z FIX completed.
// Entry/exit SyncAll<false> uses 11/12/13, outside all per-chunk lifetimes.
// MTE3 publication is the release point; scalar wait does NOT insert an
// unrelated PIPE_ALL fence that would drain the next raw-input MTE2 prefetch.
__aicore__ inline void PublishPairedHardwarePhase()
{
    AscendC::CrossCoreSetFlag<0x0, PIPE_MTE3>(14);
    AscendC::CrossCoreWaitFlag<0x0>(14);
}

template <CubeToVectorEvent event>
__aicore__ inline constexpr uint16_t CrossCoreEventId(uint32_t slot = 0)
{
    static_assert(event == CubeToVectorEvent::PrefixScoresReady || event == CubeToVectorEvent::StateDeltaReady ||
                      event == CubeToVectorEvent::StateBufferFree || event == CubeToVectorEvent::ChunkSlotFree ||
                      event == CubeToVectorEvent::ResidualReady || event == CubeToVectorEvent::PeerPacketReadDone,
                  "unsupported A6 Cube-to-Vector event");
    if constexpr (event == CubeToVectorEvent::PrefixScoresReady) {
        return slot == 0 ? 0 : 10;
    } else if constexpr (event == CubeToVectorEvent::ChunkSlotFree) {
        return slot == 0 ? 11 : 12;
    } else {
        return static_cast<uint16_t>(event);
    }
}

template <VectorToCubeEvent event>
__aicore__ inline constexpr uint16_t CrossCoreEventId(uint32_t slot = 0)
{
    static_assert(event == VectorToCubeEvent::PrefixScoresBufferFree ||
                      event == VectorToCubeEvent::StateDeltaBufferFree ||
                      event == VectorToCubeEvent::InverseInputsReady || event == VectorToCubeEvent::CausalScoresReady ||
                      event == VectorToCubeEvent::StateReady,
                  "unsupported A6 Vector-to-Cube event");
    if constexpr (event == VectorToCubeEvent::PrefixScoresBufferFree) {
        return slot == 0 ? 1 : 13;
    } else if constexpr (event == VectorToCubeEvent::InverseInputsReady) {
        return slot == 0 ? 4 : 5;
    } else if constexpr (event == VectorToCubeEvent::CausalScoresReady) {
        return slot == 0 ? 6 : 7;
    } else {
        return static_cast<uint16_t>(event);
    }
}

// 事件类型在编译期检查通信方向；slot 为 chunk&1，单槽事件忽略此参数。
// Notify belongs to the producer pipeline and is issued after the protected work.
// No helper seeds extra credits: only Cube's initial ChunkSlotFree notifications
// grant startup permission. ProductFree is consumed by Cube, never also by Vec.
// Wait 沿用 CrossCoreWaitFlag 的默认 scalar wait，不额外插入全流水 barrier。
template <CubeToVectorEvent event>
__aicore__ inline void WaitForCube(uint32_t slot = 0)
{
    AscendC::CrossCoreWaitFlag(CrossCoreEventId<event>(slot));
}

template <VectorToCubeEvent event>
__aicore__ inline void WaitForVector(uint32_t slot = 0)
{
    AscendC::CrossCoreWaitFlag(CrossCoreEventId<event>(slot));
}

template <pipe_t producerPipe, CubeToVectorEvent event>
__aicore__ inline void NotifyVector(uint32_t slot = 0)
{
    if constexpr (event == CubeToVectorEvent::PeerPacketReadDone) {
        static_assert(producerPipe == PIPE_MTE2, "peer packet ACK must follow GM-to-L1 read completion");
    } else if constexpr (event == CubeToVectorEvent::ChunkSlotFree || event == CubeToVectorEvent::StateBufferFree) {
        static_assert(producerPipe == PIPE_MTE1, "L1 reuse must follow the last MTE1 read");
    } else {
        static_assert(producerPipe == PIPE_FIX, "Cube matrix publication/notice must follow FIX completion");
    }
    AscendC::CrossCoreSetFlag<0x2, producerPipe>(CrossCoreEventId<event>(slot));
}

template <pipe_t producerPipe, VectorToCubeEvent event>
__aicore__ inline void NotifyCube(uint32_t slot = 0)
{
    if constexpr (event == VectorToCubeEvent::PrefixScoresBufferFree) {
        static_assert(producerPipe == PIPE_V, "Gram return must follow Vector consumption");
    } else {
        // In particular ProductFree must NOT use the A5 PIPE_V completion point:
        // this version reuses Stage for an S source that MTE3 is still reading.
        static_assert(producerPipe == PIPE_MTE3, "A6 publication and ProductFree must follow MTE3 completion");
    }
    AscendC::CrossCoreSetFlag<0x2, producerPipe>(CrossCoreEventId<event>(slot));
}

} // namespace ChunkGatedDeltaRuleArch92
