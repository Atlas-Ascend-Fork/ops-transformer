/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ENGRAM_WINDOW_H
#define ENGRAM_WINDOW_H

#include <cstdint>

#ifdef __aicore__
#define ENGRAM_WINDOW_INLINE __aicore__ inline
#else
#define ENGRAM_WINDOW_INLINE inline
#endif

namespace Mc2Kernel {
namespace EngramWindow {
constexpr uint32_t COUNTER_BYTES = 32U;
constexpr uint32_t RESERVED_SLOTS = 2U;
constexpr uint32_t INDEX_SLOTS = 4U;
constexpr uint32_t GRAD_SLOTS = 8U;
constexpr uint32_t FETCH_MIN_AIV_CORES = 2U;
constexpr uint32_t FETCH_COUNTER_RESERVE_BLOCKS = 1U;
constexpr uint32_t GRAD_COUNTER_REGIONS = 3U;
constexpr uint32_t GRAD_SEND_JOBS_PER_RANK = 1U;
constexpr uint32_t GRAD_RECV_JOBS_PER_PEER = 1U;
constexpr uint32_t GRAD_SELF_RANK_COUNT = 1U;

ENGRAM_WINDOW_INLINE uint64_t ReservedBytes(uint32_t ranks)
{
    return static_cast<uint64_t>(ranks) * RESERVED_SLOTS * COUNTER_BYTES;
}

ENGRAM_WINDOW_INLINE uint32_t FetchSendCores(uint32_t aivCount)
{
    constexpr uint32_t SEND_CORE_RATIO_DEN = 2U;
    const uint32_t sendCores = aivCount / SEND_CORE_RATIO_DEN;
    return sendCores > 0U ? sendCores : 1U;
}

ENGRAM_WINDOW_INLINE uint32_t FetchGroups(uint32_t sendCores, uint32_t ranks)
{
    const uint32_t groups = sendCores / ranks;
    return groups > 0U ? groups : 1U;
}

struct FetchHeader {
    uint64_t countFlagOffset;
    uint64_t indicesWriteOffset;
    uint64_t indicesReadOffset;
    uint64_t tokenWriteOffset;
    uint64_t tokenReadOffset;
    uint64_t sendCountOffset;
    uint64_t indicesDataOffset;
};

struct FetchSlots {
    FetchHeader header;
    uint64_t indexArea;
    uint64_t indexSlotBytes;
    uint64_t tokenSlotBytes;
    uint32_t indicesPerSlot;
    uint32_t rowsPerSlot;
};

// 容量预算保留一个额外计数块，索引区向上取整后再划分负载槽。
ENGRAM_WINDOW_INLINE FetchSlots FetchLayout(uint64_t window, uint32_t ranks, uint32_t groups, uint64_t rowBytes)
{
    constexpr uint32_t indexAreaRatio = 50U;
    const uint64_t counterBlock = static_cast<uint64_t>(ranks) * COUNTER_BYTES;
    const uint64_t tokenCounterBlock = counterBlock * groups;
    FetchHeader header{};
    header.countFlagOffset = ReservedBytes(ranks) - counterBlock;
    header.indicesWriteOffset = ReservedBytes(ranks);
    header.indicesReadOffset = header.indicesWriteOffset + counterBlock;
    header.tokenWriteOffset = header.indicesReadOffset + counterBlock;
    header.tokenReadOffset = header.tokenWriteOffset + tokenCounterBlock;
    header.sendCountOffset = header.tokenReadOffset + tokenCounterBlock;
    header.indicesDataOffset = header.sendCountOffset + counterBlock;
    const uint64_t budgetHead = header.indicesDataOffset + FETCH_COUNTER_RESERVE_BLOCKS * counterBlock;
    const uint64_t remaining = window > budgetHead ? window - budgetHead : 0U;
    const uint64_t granularity = counterBlock * INDEX_SLOTS;
    const uint64_t rawIndexAreaBytes = remaining / indexAreaRatio;
    const uint64_t indexArea =
        (rawIndexAreaBytes / granularity + (rawIndexAreaBytes % granularity != 0U)) * granularity;
    const uint64_t payload = remaining > indexArea ? remaining - indexArea : 0U;
    const uint64_t rows = rowBytes == 0U ? 0U : payload / ranks / groups / rowBytes;
    const uint64_t indexSlot = indexArea / ranks / INDEX_SLOTS;
    return {header,
            indexArea,
            indexSlot,
            rows * rowBytes,
            static_cast<uint32_t>(indexSlot / sizeof(int32_t)),
            static_cast<uint32_t>(rows)};
}

ENGRAM_WINDOW_INLINE uint32_t GradJobSlots(uint32_t ranks)
{
    return ranks * GRAD_SEND_JOBS_PER_RANK + (ranks - GRAD_SELF_RANK_COUNT) * GRAD_RECV_JOBS_PER_PEER;
}

ENGRAM_WINDOW_INLINE uint32_t GradPipelines(uint32_t jobBudget, uint32_t ranks, uint32_t limit)
{
    const uint32_t pipelines = jobBudget / GradJobSlots(ranks);
    return pipelines == 0U ? 1U : (pipelines < limit ? pipelines : limit);
}

struct GradSlots {
    uint64_t counterRegionBytes;
    uint64_t dataOffset;
    uint64_t tokenSlotBytes;
    uint32_t rowsPerSlot;
};

ENGRAM_WINDOW_INLINE GradSlots GradLayout(uint64_t window, uint32_t ranks, uint32_t pipelines, uint64_t reserve,
                                          uint32_t slots, uint64_t rowBytes)
{
    const uint64_t region = static_cast<uint64_t>(ranks) * pipelines * COUNTER_BYTES;
    const uint64_t head = reserve + GRAD_COUNTER_REGIONS * region;
    const uint64_t payload = window > head ? window - head : 0U;
    const uint64_t area = rowBytes == 0U ? 0U : payload / rowBytes * rowBytes;
    const uint64_t slotBytes = area / ranks / slots;
    return {region, head, slotBytes, rowBytes == 0U ? 0U : static_cast<uint32_t>(slotBytes / rowBytes)};
}
} // namespace EngramWindow
} // namespace Mc2Kernel

#undef ENGRAM_WINDOW_INLINE
#endif
