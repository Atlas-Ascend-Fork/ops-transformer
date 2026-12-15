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

#include "../../arch35/utils/chunk_gated_delta_rule_context.h"
#include "chunk_gated_delta_rule_layout_arch92.h"

namespace ChunkGatedDeltaRuleArch92 {

using namespace AscendC;
using ChunkGatedDeltaRule::ChunkGatedDeltaRuleTilingData;
using ChunkGatedDeltaRule::ChunkNum;

struct CGDRInitParams : ChunkGatedDeltaRule::CGDRInitParams {
    GM_ADDR peerWorkspace = nullptr;
};

struct WorkItem : ChunkGatedDeltaRule::WorkItem {
    uint32_t valueBegin;
    uint32_t valueCount;
};

// Host launch contract: a D128 two-slice task fits in one wave and launches
// exactly 2*B*Nv groups; an unsplit launch never exceeds B*Nv. This explicit
// equality avoids changing the shared tiling ABI or reusing unrelated fields.
// A future multi-wave split policy must change this contract as well.
__aicore__ inline uint32_t ValueSlicesForLaunch(uint32_t dk, uint32_t dv, uint64_t headTasks, uint32_t launchGroups)
{
    const bool paired = dk == PairedConfig::HEAD_DIM && dv == PairedConfig::HEAD_DIM && headTasks != 0 &&
                        static_cast<uint64_t>(launchGroups) == PairedConfig::VALUE_SLICES * headTasks;
    return paired ? PairedConfig::VALUE_SLICES : 1U;
}

// The shared helper assumes a valid chunk. Keep A6's out-of-range result.
__aicore__ inline uint32_t ChunkValidRows(uint64_t seqLength, uint64_t chunk)
{
    return chunk < ChunkNum(seqLength) ? ChunkGatedDeltaRule::ChunkValidRows(seqLength, chunk) : 0;
}

// GM descriptors, state strides and head addressing are the same on both architectures.
// Only the Dv slice and peer exchange are A6-specific.
template <typename stateType>
struct KernelContext : ChunkGatedDeltaRule::KernelContext<stateType> {
    const uint32_t valueSlices;
    const uint32_t valueTileRows;
    const bool hardwarePaired;
    GM_ADDR peerWorkspace;

    __aicore__ inline KernelContext(const CGDRInitParams& addresses, const ChunkGatedDeltaRuleTilingData& tiling,
                                    bool hasGamma)
        : ChunkGatedDeltaRule::KernelContext<stateType>(addresses, tiling, hasGamma),
          valueSlices(ValueSlicesForLaunch(this->params.dk, this->params.dv, this->params.batchCount * this->params.nv,
                                           this->params.aiCoreNum)),
          valueTileRows(valueSlices == PairedConfig::VALUE_SLICES ? PairedConfig::VALUE_ROWS : FusedLayout::DIM),
          hardwarePaired(valueSlices == PairedConfig::VALUE_SLICES && this->params.batchCount == 1),
          peerWorkspace(addresses.peerWorkspace)
    {}

    // Paired Dv slices occupy adjacent groups; the low bit is the slice index.
    __aicore__ inline uint32_t PairedGroup(const WorkItem& task) const
    {
        const uint64_t head = task.batchId * this->params.nv + task.valueHead;
        return static_cast<uint32_t>(PairedConfig::VALUE_SLICES * head + task.valueBegin / PairedConfig::VALUE_ROWS);
    }
};

} // namespace ChunkGatedDeltaRuleArch92
