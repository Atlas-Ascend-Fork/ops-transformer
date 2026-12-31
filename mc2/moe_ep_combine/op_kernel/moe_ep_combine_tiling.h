/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file moe_ep_combine_tiling.h
 * \brief Host-to-kernel tiling data for MoE EP Combine.
 */

#ifndef MOE_EP_COMBINE_TILING_H
#define MOE_EP_COMBINE_TILING_H

#include "../../common/moe/op_kernel/moe_ep_exception_dump_defs.h"

struct MoeEpCommonTilingData {
    uint32_t epWorldSize;
    uint32_t epRankId;
    uint32_t numExperts;
    uint32_t numLocalExperts;
    uint32_t numTokens;
    uint32_t hidden;
    uint32_t topK;
    uint32_t numMaxTokensPerRank;
    uint32_t scalesBytes;
    uint32_t perSlotBytes;
    uint32_t expertAlignment;
};

struct MoeEpLocalReduceTiling {
    uint64_t slotEndsOffset;
    uint64_t slotColumnBytes;
    uint32_t planGroups; // Number of groups prefetched together, independent of X queue depth.
    uint32_t planBytes;  // Plan metadata and optional packed weights.
    uint32_t batchGroups;
    uint32_t chunkRows;
    uint32_t memberPitch; // Aligned members per descriptor column, in int32 elements.
    uint32_t bankBytes;
    uint32_t rowBytes;    // UB row pitch including vector padding.
    uint32_t packetBytes; // Bytes per X output queue slot.
};

struct MoeEpCombineInfo {
    MoeEpCommonTilingData cfg;
    MoeEpDumpMetadata dumpMetadata;
    uint32_t hasTopkWeights = 0;
    uint32_t aivNum = 0;
    uint64_t recvCapacity = 0;
    uint64_t totalWinSizeEp = 0;
    uint64_t totalUbSize = 0;
    uint64_t combineStateWinOffset = 0;
    uint64_t combineDataWinOffset = 0;
    uint64_t combineFlagSourceWinOffset = 0;
    uint64_t metadataRankOffsetsOffset = 0; // byte offset of the aligned tail in packed metadata
    uint64_t localRecvIndexOffset = 0;      // byte offset of [num_tokens, top_k] local recv_x reverse index
    uint64_t stageWinOffset = 0;            // Local Reduce send buffer in the Dispatch receive window
    uint32_t weightOffset = 0;
    MoeEpLocalReduceTiling localReduce{};
};

struct MoeEpCombineTilingData {
    MoeEpCombineInfo moeEpCombineInfo;
};

#endif // MOE_EP_COMBINE_TILING_H
