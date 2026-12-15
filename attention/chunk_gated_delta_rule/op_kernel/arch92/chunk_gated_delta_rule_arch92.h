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
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ != 9201 && __NPU_ARCH__ != 9202)
#error "CGDR arch92 requires the dav-9201 or dav-9202 compilation target"
#endif
// Own the declarations used by this entry (TPipe and GetUserWorkspace),
// rather than relying on the compile-smoke wrapper's transitive includes.
#include "kernel_operator.h"
#include "chunk_gated_delta_rule_basic_block_arch92.h"
#include "chunk_gated_delta_rule_scheduler_arch92.h"
#include "utils/chunk_gated_delta_rule_peer.h"
namespace ChunkGatedDeltaRuleArch92 {
// Each head/value-slice keeps its full chunk chain; no per-token streaming path.
// Host launches min(B*Nv*valueSlices,AIC,AIV); see ValueSlicesForLaunch's one-wave contract.
template <typename stateType, bool hasGamma>
class CGDR {
public:
    __aicore__ inline CGDR(const CGDRInitParams& addresses, const ChunkGatedDeltaRuleTilingData& tiling)
        : context_(addresses, tiling, hasGamma)
    {}
    __aicore__ inline void Process()
    {
        // IBSet/IBWait use the public TPipe HardEvent allocator internally.
        // No InitBuffer/TQue is used; all existing fixed Mutex IDs and UB maps
        // remain unchanged. This TPipe lives until both cores have drained.
        TPipe pipe;
        if (context_.valueSlices == 2 && !context_.hardwarePaired) {
            if ASCEND_IS_AIV {
                const uint32_t group = static_cast<uint32_t>(GetBlockIdx()) / static_cast<uint32_t>(GetSubBlockNum());
                PairedSync peer(context_.peerWorkspace, context_.params.aiCoreNum, group);
                peer.InitSignals();
            }
        }
        SyncAll<false>();
        BasicBlock<stateType, hasGamma> block(context_);
        Scheduler<stateType> scheduler(context_);
        WorkItem task;
        while (scheduler.Next(task)) {
            block.Run(task);
        }
        // Task counts can differ. The final SyncAll drains outstanding FIX/MTE3 writes across all groups.
        SyncAll<false>();
    }

private:
    const KernelContext<stateType> context_;
};
} // namespace ChunkGatedDeltaRuleArch92
