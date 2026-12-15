/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#pragma once
#include <cstdint>

#if defined(__CCE_AICORE__)
#define CGDR_PAIRED_DEVICE __aicore__
#else
#define CGDR_PAIRED_DEVICE
#endif

// A6-private user-workspace ABI. No public input, tiling-data structure or A5
// allocation is changed. Keep this header independent of device SDK types so
// Host and the CPU metadata checks use exactly the same byte-count formulas.
namespace ChunkGatedDeltaRuleArch92 {
struct PairedConfig {
    // Host and kernel must agree on the one-wave Dv split, independently of packet buffering.
    static constexpr uint32_t HEAD_DIM = 128;
    static constexpr uint32_t CHUNK_SIZE = 64;
    static constexpr uint32_t VALUE_SLICES = 2;
    static constexpr uint32_t VALUE_ROWS = HEAD_DIM / VALUE_SLICES;

    static constexpr uint32_t SLOTS = 2;
    static constexpr uint32_t EVENTS = 8;
    static constexpr uint32_t ACTIVE_EVENTS = 4;
    static constexpr uint32_t SIGNAL_BYTES = 32;
    static constexpr uint32_t PACKET_BYTES = 32 * 1024;
    // P2 layout reservation only. P3 computes Gram locally and never reads or
    // writes these bytes. Keep packet addresses/allocation stable for this A/B.
    static constexpr uint32_t GRAM_BYTES = 8 * 1024;
    static constexpr uint32_t SYNC_UB_OFFSET = 247 * 1024;
    // IBSet<false>/IBWait<false> use TWO physical-AIV columns per MIX block
    // even for the 1C:1V task type. Do not compress this SDK-owned stride.
    static CGDR_PAIRED_DEVICE constexpr uint64_t SignalBytes(uint32_t groups)
    {
        return static_cast<uint64_t>(EVENTS) * 2 * groups * SIGNAL_BYTES;
    }
    static CGDR_PAIRED_DEVICE constexpr uint64_t PacketOffset(uint32_t groups, uint32_t producer, uint32_t slot)
    {
        return SignalBytes(groups) + (static_cast<uint64_t>(producer) * SLOTS + slot) * PACKET_BYTES;
    }
    static CGDR_PAIRED_DEVICE constexpr uint64_t GramOffset(uint32_t groups, uint32_t head, uint32_t slot)
    {
        return SignalBytes(groups) + static_cast<uint64_t>(groups) * SLOTS * PACKET_BYTES +
               (static_cast<uint64_t>(head) * SLOTS + slot) * GRAM_BYTES;
    }
    static CGDR_PAIRED_DEVICE constexpr uint64_t WorkspaceBytes(uint32_t groups)
    {
        return SignalBytes(groups) + static_cast<uint64_t>(groups) * SLOTS * PACKET_BYTES +
               static_cast<uint64_t>(groups / VALUE_SLICES) * SLOTS * GRAM_BYTES;
    }
};
static_assert(PairedConfig::WorkspaceBytes(64) == 4751360,
              "64 paired groups need 4.53125 MiB, including IB MIX padding");
static_assert(PairedConfig::ACTIVE_EVENTS <= PairedConfig::EVENTS, "active events must fit the workspace ABI");
} // namespace ChunkGatedDeltaRuleArch92
#undef CGDR_PAIRED_DEVICE
