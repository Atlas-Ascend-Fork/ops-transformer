/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GBSA_ARCH35_SPAN_PIPELINE_HPP
#define GBSA_ARCH35_SPAN_PIPELINE_HPP

#include "gbsa_layout_utils.hpp"

namespace GbsaKernelArch35 {

// One ordered tile stream per core and span. A task's last PV can run after the
// next two tasks have started, so every pending entry owns its consumer state.
template <class Tile, class BeginTask, class Produce, class Consume>
#if defined(__CCE_AICORE__)
__aicore__
#endif
    inline void
    RunSpanPipeline(Tile& task, const uint32_t& validTokens, uint32_t tileSize, const BeginTask& beginTask,
                    const Produce& produce, const Consume& consume)
{
    Tile pending[SPAN_STAGES];
    uint32_t sequence = 0U;
    uint32_t consumer = 0U;
    uint32_t tileId = 0U;
    bool draining = false;
    while (!draining || consumer < sequence) {
        if (!draining) {
            if (tileId >= task.tileCount) {
                if (!beginTask()) {
                    draining = true;
                    continue;
                }
                tileId = 0U;
            }
            // An empty output still uses GO. Queue a sentinel to order it after
            // earlier consumers, without acquiring a QK, PV or descriptor slot.
            const uint32_t remaining = validTokens - tileId * tileSize;
            task.tileSize = remaining < tileSize ? remaining : tileSize;
            task.tileId = tileId;
            pending[sequence % SPAN_STAGES] = task;
            if (task.tileCount != 0U) {
                produce(sequence, tileId);
            }
            ++tileId;
            ++sequence;
            if (sequence <= SPAN_PRE_LAUNCH) {
                continue;
            }
        }
        // The steady state and the final drain share a single PV/Rescale call site.
        consume(pending[consumer % SPAN_STAGES], consumer);
        ++consumer;
    }
}

} // namespace GbsaKernelArch35
#endif // GBSA_ARCH35_SPAN_PIPELINE_HPP
