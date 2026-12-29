/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ENGRAM_COMM_CONTEXT_H
#define ENGRAM_COMM_CONTEXT_H

#include <stdint.h>

namespace Mc2Kernel {
constexpr uint32_t ENGRAM_CONTEXT_MAX_RANKS = 1024U;
constexpr uint32_t ENGRAM_RAIL_SHARED_JETTY_MAX = 512U;
constexpr uint32_t ENGRAM_FETCH_BLOCK_COUNT_SLOT = 1U;
constexpr uint32_t ENGRAM_WQEBB_BYTES = 64U;
constexpr uint32_t ENGRAM_SQ_WQEBB_BUDGET = 32767U;
// A non-inline single-SGE read uses one WQEBB (48-byte SQE + 16-byte SGE), including multi-channel reads.
constexpr uint32_t ENGRAM_READ_WQEBBS = 1U;
constexpr uint32_t HCOMM_SQ_MAX_PENDING = ENGRAM_SQ_WQEBB_BUDGET / ENGRAM_READ_WQEBBS;
constexpr uint32_t ENGRAM_INFER_SHARED_JETTY_FLAG = 1U << 30U;
constexpr uint32_t ENGRAM_TRAIN_SHARED_JETTY_FLAG = 1U << 31U;

struct EngramCommContext {
    uint32_t rankId;
    uint32_t rankSize;
    uint64_t commBuffer[ENGRAM_CONTEXT_MAX_RANKS];
    // Per-peer channels in direct mode. Only shared inference stores the Fetch block count GM address in slot 1.
    uint64_t hcommHandle[ENGRAM_CONTEXT_MAX_RANKS];
    uint32_t channelsPerRank;
    uint32_t ranksPerMachine;
    uint32_t ranksPerSupernode;
    uint64_t rankSlotStride;
    uint64_t multiChannelHandles[ENGRAM_RAIL_SHARED_JETTY_MAX];
    uint32_t sharedJettyGroupCount;
    uint32_t rankEndpointGroup[ENGRAM_CONTEXT_MAX_RANKS];
    uint32_t rankChannelIndex[ENGRAM_CONTEXT_MAX_RANKS];
};

} // namespace Mc2Kernel

#endif
