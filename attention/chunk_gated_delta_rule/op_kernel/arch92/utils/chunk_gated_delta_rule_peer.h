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
#include "chunk_gated_delta_rule_layout_arch92.h"
#include "../../chunk_gated_delta_rule_paired_config.h"

namespace ChunkGatedDeltaRuleArch92 {
using namespace AscendC;

// All matrix offsets below are BF16 ELEMENT offsets, not bytes. Each matrix
// has compact NZ [cols/16,32,16] layout; it is not a contiguous slice of the
// destination's fullRows=64/128 NZ layout.
class PairedWorkspace {
public:
    static constexpr uint32_t RAW = 0;
    static constexpr uint32_t QPRIME = 4096;
    static constexpr uint32_t KG = 8192;
    static constexpr uint32_t P = 12288;
    static constexpr uint32_t INVERSE = 14336;
    static constexpr uint32_t PACKET_ELEMENTS = PairedConfig::PACKET_BYTES / sizeof(bfloat16_t);
    __aicore__ inline PairedWorkspace(GM_ADDR base, uint32_t groups)
        : base_(base),
          groups_(groups)
    {}
    __aicore__ inline GlobalTensor<int32_t> Signals() const
    {
        GlobalTensor<int32_t> result;
        result.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(base_),
                               PairedConfig::SignalBytes(groups_) / sizeof(int32_t));
        return result;
    }
    __aicore__ inline GlobalTensor<bfloat16_t> Packet(uint32_t producer, uint32_t slot) const
    {
        GlobalTensor<bfloat16_t> result;
        result.SetGlobalBuffer(
            reinterpret_cast<__gm__ bfloat16_t*>(base_ + PairedConfig::PacketOffset(groups_, producer, slot)),
            PACKET_ELEMENTS);
        return result;
    }

private:
    GM_ADDR base_;
    uint32_t groups_;
};

// Binary software events belong to the SIGNAL PRODUCER's logical group ID.
// Publish writes my ID; Wait consumes peer ID. Ready consumes a notification,
// NOT the payload. Consumed is sent only after the consumer's DMA completes.
enum class PeerEvent : uint32_t {
    PacketReady = 0,    // slots use events 0,1
    PacketConsumed = 2, // slots use events 2,3
};

class PairedSync : private FusedLayout {
public:
    __aicore__ inline PairedSync(GM_ADDR base, uint32_t groups, uint32_t group)
        : workspace_(base, groups),
          groups_(groups),
          group_(group)
    {}
    // Called ONCE per invocation by every logical AIV, BEFORE the entry SyncAll.
    // Only this AIV initializes its own signal columns; no head clears peer data.
    __aicore__ inline void InitSignals()
    {
        constexpr auto signalWords = PairedConfig::SIGNAL_BYTES / sizeof(int32_t);
        auto scratch = Scratch();
        Duplicate(scratch, static_cast<int32_t>(0), signalWords);
        PipeBarrier<PIPE_ALL>();
        auto signals = workspace_.Signals();
        for (uint32_t e = 0; e < PairedConfig::ACTIVE_EVENTS; ++e) {
            const uint64_t index = (static_cast<uint64_t>(e) * 2 * groups_ + group_) * signalWords;
            DataCopy(signals[index], scratch, signalWords);
        }
        PipeBarrier<PIPE_ALL>();
    }
    __aicore__ inline void Publish(PeerEvent event, uint32_t slot)
    {
        IBSet<false>(workspace_.Signals(), Scratch(), static_cast<int32_t>(group_),
                     static_cast<int32_t>(event) + static_cast<int32_t>(slot));
    }
    __aicore__ inline void Wait(PeerEvent event, uint32_t slot)
    {
        IBWait<false>(workspace_.Signals(), Scratch(), static_cast<int32_t>(group_ ^ 1U),
                      static_cast<int32_t>(event) + static_cast<int32_t>(slot));
    }

private:
    __aicore__ inline LocalTensor<int32_t> Scratch() const
    {
        return BufferViews::Ub<int32_t>(PairedConfig::SYNC_UB_OFFSET);
    }
    PairedWorkspace workspace_;
    uint32_t groups_;
    uint32_t group_;
};
static_assert(PairedWorkspace::INVERSE + 32 * 64 == PairedWorkspace::PACKET_ELEMENTS,
              "prepared packet must contain exactly five compact NZ half-matrices");
static_assert(PairedConfig::SYNC_UB_OFFSET >= 246 * 1024 &&
                  PairedConfig::SYNC_UB_OFFSET + PairedConfig::SIGNAL_BYTES < FusedLayout::UB_STAGE1_PUB0_OFFSET,
              "IB scratch must not overlap gates, gather indices or either Stage");
} // namespace ChunkGatedDeltaRuleArch92
