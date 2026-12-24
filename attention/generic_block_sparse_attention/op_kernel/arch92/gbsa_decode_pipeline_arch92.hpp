/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GBSA_DECODE_PIPELINE_ARCH92_HPP
#define GBSA_DECODE_PIPELINE_ARCH92_HPP

#include "gbsa_layout_utils_arch92.hpp"

namespace GbsaRegularA6 {

// Q capacity is uniform across the mixed launch. TND has no per-sequence
// capacity in tiling data, so it retains its original path even with FD.
__aicore__ inline constexpr bool IsShortQuery(uint32_t capacity)
{
    return capacity >= 1U && capacity <= 4U;
}

// Both sides select the same source from immutable task geometry. Only the AIC
// consumes indices. A short last group is allowed if every block is complete.
constexpr bool ENABLE_DIRECT_KV = true;

// QK(i) runs before PV(i - delay). Keep one extra slot until PV issues its V copies.
// The cache contains only scalar DMA arguments, never K/V payloads or L1 addresses.
constexpr uint32_t DIRECT_KV_SLOTS = 3U;
struct DirectKvTile {
    static constexpr uint32_t MAX_BLOCKS = 4U;
    // One word per block. A two-block group uses [first offset, source stride].
    uint64_t words[MAX_BLOCKS];
};

__aicore__ inline constexpr bool CanReadDirect(uint32_t blockRows, uint32_t groupRows, uint32_t tileRows,
                                               uint32_t blocks, uint32_t tokens)
{
    return ENABLE_DIRECT_KV && blockRows >= 128U && tileRows != 0U && groupRows != 0U &&
           (groupRows == blockRows || groupRows == 2ULL * blockRows) && tileRows % groupRows == 0U &&
           tileRows <= static_cast<uint64_t>(DirectKvTile::MAX_BLOCKS) * blockRows && blocks != 0U &&
           tokens == static_cast<uint64_t>(blocks) * blockRows;
}

struct DirectKv {
    const __gm__ int32_t* indices;
    uint32_t blockRows;
    uint64_t blockStride;
    uint32_t blocksPerTile;
    uint32_t blocksPerGroup;
    DirectKvTile* cache;

    // Index relative to the FD slice. PV uses the output tile, not the current QK issue.
    template <bool LoadKey, class Src, class Dst>
    __aicore__ inline void CopyGroup(const Src& src, const Dst& dst, AscendC::Nd2NzParams& params, uint32_t tile,
                                     uint32_t group, uint32_t rows, uint32_t dstBase, uint32_t dstStride) const
    {
        const uint32_t slot = group * blocksPerGroup;
        auto* words = cache[tile % DIRECT_KV_SLOTS].words + slot;
        if constexpr (LoadKey) {
            const uint32_t first = tile * blocksPerTile + slot;
            words[0] = static_cast<uint64_t>(indices[first]) * blockStride;
            // A final group can contain just one full block. Never read its absent neighbour.
            if (rows > blockRows) {
                words[1] = static_cast<uint64_t>(indices[first + 1U]) * blockStride - words[0];
            }
        }
        const uint64_t offset = words[0];
        params.ndNum = 1U;
        params.nValue = blockRows;
        params.srcNdMatrixStride = 0U;
        params.dstNzMatrixStride = blockRows * dstStride;
        if (rows > blockRows) {
            const uint64_t stride = words[1];
            if (stride == blockStride) {
                params.nValue = rows;
            } else if (stride <= 0xFFFFFFFFULL && stride % 32U == 0U) {
                params.ndNum = 2U;
                params.srcNdMatrixStride = static_cast<uint32_t>(stride);
            } else {
                AscendC::DataCopy(dst[dstBase], src[offset], params);
                AscendC::DataCopy(dst[dstBase + blockRows * dstStride], src[offset + stride], params);
                return;
            }
        }
        AscendC::DataCopy(dst[dstBase], src[offset], params);
    }
};

constexpr uint32_t PRE_LAUNCH = 2U;
constexpr uint32_t OFFSET_PRE_LAUNCH = 2U;
static_assert(DIRECT_KV_SLOTS > PRE_LAUNCH);
// On wrap, AIV can wait for PV(i - 2) before Softmax(i). AIC already has
// descriptor i, and PV returns the old slot before waiting for P.
static_assert(KV_DESCRIPTOR_SLOTS >= PRE_LAUNCH + OFFSET_PRE_LAUNCH);

namespace Decode {
// Only tile zero can use this mode-4 flag. PV releases slot zero after QK has
// consumed both notifications, before another task or M tile can publish it.
constexpr uint32_t FIRST_GROUP_READY = 15U;
static_assert(KV_DESCRIPTOR_FREE_FLAG_BASE + KV_DESCRIPTOR_SLOTS <= FIRST_GROUP_READY);
static_assert(FIRST_GROUP_READY < 16U);

__aicore__ inline constexpr bool PublishFirstGroup(uint32_t tile, uint32_t groups)
{
    return tile == 0U && groups > 1U;
}

} // namespace Decode

// PV and descriptor distances are measured in logical KV tiles.
struct PipelineTiming {
    uint32_t pvDelay;
    uint32_t descriptorLookahead;

    __aicore__ inline constexpr uint32_t DescriptorEnd(uint32_t tile, uint32_t tiles) const
    {
        const uint32_t end = tile + descriptorLookahead + 1U;
        return end < tiles ? end : tiles;
    }
};

template <bool ShortQuery>
__aicore__ inline constexpr PipelineTiming GetPipelineTiming(uint32_t capacity, uint32_t tiles, bool fd)
{
    if constexpr (!ShortQuery) {
        return {OutputDelay(fd, tiles, PRE_LAUNCH), KV_DESCRIPTOR_LOOKAHEAD};
    }
    // Multi-token queries with at most three KV tiles need at most one step of overlap.
    if ((fd && tiles <= 2U) || (capacity > 1U && tiles <= 3U)) {
        const uint32_t delay = tiles <= 1U ? 0U : 1U;
        return {delay, delay};
    }
    return {PRE_LAUNCH, OFFSET_PRE_LAUNCH};
}
} // namespace GbsaRegularA6

#endif // GBSA_DECODE_PIPELINE_ARCH92_HPP
