/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GBSA_LAYOUT_UTILS_ARCH92_HPP
#define GBSA_LAYOUT_UTILS_ARCH92_HPP

#include "gbsa_tensor_layout_arch92.hpp"

namespace GbsaRegularA6 {

constexpr uint32_t UB_CAPACITY_BYTES = 376U * 1024U;
#if defined(__CCE_AICORE__)
// For packed non-Union batches every sequence is bounded by capacity. Equality
// of total tasks implies that every sequence is full, even with seqused_q.
__aicore__ inline constexpr bool FullBatch(uint32_t tasks, uint32_t batch, uint32_t capacity, uint32_t kvHeads)
{
    return capacity > 0U && static_cast<uint64_t>(batch) * capacity * kvHeads == tasks;
}

// FD Combine keeps its short-query fast path.
__aicore__ inline constexpr bool FullShortBatch(uint32_t tasks, uint32_t batch, uint32_t capacity, uint32_t kvHeads)
{
    return capacity <= 4U && FullBatch(tasks, batch, capacity, kvHeads);
}

__aicore__ inline void DecodeFullBatch(uint32_t token, uint32_t capacity, uint32_t& batch, uint32_t& local,
                                       GbsaKernelArch92::BatchSeqInfo& seq)
{
    batch = token / capacity;
    local = token % capacity;
    seq = {static_cast<uint64_t>(batch) * capacity, capacity, capacity};
}
#endif

constexpr uint32_t STATS_ROWS = 64U;
constexpr uint32_t P_L1_STAGES = 3U;
// Mode-4 IDs 0 through 6 are used by the score, probability and output stages.
constexpr uint32_t KV_DESCRIPTOR_SLOTS = 4U;
// Set to zero and rebuild the kernel for just-in-time descriptor publication.
constexpr uint32_t KV_DESCRIPTOR_LOOKAHEAD = 1U;

#if defined(__CCE_AICORE__)
// Exclusive publication limit in logical KV tiles, independent of the number of Q halves.
__aicore__ inline constexpr uint32_t DescriptorEnd(uint32_t kv, uint32_t tiles)
{
    const uint32_t end = kv + 1U + KV_DESCRIPTOR_LOOKAHEAD;
    return end < tiles ? end : tiles;
}
#endif

constexpr uint32_t KV_DESCRIPTOR_READY_FLAG_BASE = 7U; // AIV -> AIC.
constexpr uint32_t KV_DESCRIPTOR_FREE_FLAG_BASE = 11U; // AIC -> AIV.
constexpr uint32_t KV_DESCRIPTOR_FLAG_OFFSET[KV_DESCRIPTOR_SLOTS] = {0U, 1U, 2U, 3U};
static_assert(KV_DESCRIPTOR_READY_FLAG_BASE + KV_DESCRIPTOR_SLOTS <= KV_DESCRIPTOR_FREE_FLAG_BASE);
static_assert(KV_DESCRIPTOR_FREE_FLAG_BASE + KV_DESCRIPTOR_SLOTS <= 16U);

// Set to false for the compact register-Gather baseline. Rebuild both host and kernel.
constexpr bool UNION_PADDED_P16 = true;
constexpr bool UNION_PADDED_P8 = true;
constexpr uint32_t UNION_FP8_STRIPES = 4U;
constexpr uint32_t UNION_P_ROWS = 64U;
constexpr uint32_t UNION_P_PAD_BLOCKS = 1U;

// Independent host A/B switches. The kernel detects the schedule from the Q allocation.
constexpr bool ENABLE_STEP5_UNION_V2 = true;
constexpr bool ENABLE_D128_BF16_UNION_V2 = true;
constexpr bool ENABLE_D128_FP8_UNION_V2 = true;
constexpr uint32_t UNION_HALF_TOKENS = 4U;
constexpr uint32_t SPLIT_UNION_SIZE = 2U * UNION_HALF_TOKENS;

#if defined(__CCE_AICORE__)
__aicore__
#endif
    inline constexpr bool
    IsSplitUnion(uint32_t qRows, uint32_t residentRows)
{
    return qRows == UNION_P_ROWS && residentRows == 2U * UNION_P_ROWS;
}

#if defined(__CCE_AICORE__)
__aicore__ inline constexpr uint32_t PartialBatch(uint32_t dim, uint32_t stride, uint32_t rows, uint32_t capacity)
{
    return dim == stride && rows > 0U && stride > 0U && rows * stride <= capacity ? capacity / (rows * stride) : 1U;
}

// With one FD tile the same issue can consume its P immediately. Buffer
// ownership still follows the normal slot IDs and all ready/free handshakes.
__aicore__ inline constexpr uint32_t OutputDelay(bool fd, uint32_t issues, uint32_t normal)
{
    return fd && issues == 1U ? 0U : normal;
}

// One issue per Q half. Only KV residency and descriptor ownership use the logical tile index.
struct UnionIssue {
    uint32_t kv;
    uint32_t token;
    uint32_t tokens;
    bool lastHalf;
};

__aicore__ inline UnionIssue DecodeIssue(uint32_t issue, uint32_t tokenCount, bool paired)
{
    const uint32_t token = paired ? (issue & 1U) * UNION_HALF_TOKENS : 0U;
    const uint32_t count = paired && token == 0U ? UNION_HALF_TOKENS : tokenCount - token;
    return {paired ? issue / 2U : issue, token, count, token + count == tokenCount};
}
#endif

struct UbLayout {
    uint32_t qRows;
    uint32_t statsRows;
    uint32_t kvRows;
    uint32_t dim;
    uint32_t p;
    uint32_t lo;
    uint32_t go;
    uint32_t lm;
    uint32_t gm;
    uint32_t dm;
    uint32_t ll;
    uint32_t gl;
    uint32_t lse;
    uint32_t descriptors;
    uint32_t loBuffers;
    uint32_t descriptorBuffers;
    uint32_t end;
};

#if defined(__CCE_AICORE__)
__aicore__
#endif
    inline UbLayout
    MakeUbLayout(uint32_t m, uint32_t n, uint32_t d, uint32_t l1Kv, uint32_t blockY, bool isPaged, bool union16 = false,
                 bool splitUnion = false, bool unionFp8 = false)
{
    UbLayout layout{};
    layout.qRows = GbsaKernelArch92::AlignUp(m, 16U);
    layout.kvRows = GbsaKernelArch92::AlignUp(n, 32U);
    // A single pair of S/P/LO rings serves both halves. GO and online state persist per half.
    const uint32_t states = splitUnion ? 2U : 1U;
    layout.dim = GbsaKernelArch92::AlignUp(d, 32U);
    layout.p = 2U * layout.qRows * layout.kvRows * sizeof(float);
    // A paired store covers both KV halves of 64 rows, even on the last partial Q group.
    // Each half has one extra 32-byte block per 16 rows.
    const bool padded = UNION_PADDED_P16 && union16;
    const uint32_t pRows = padded ? GbsaKernelArch92::AlignUp(layout.qRows, UNION_P_ROWS) : layout.qRows;
    const uint32_t pCols = padded ? layout.kvRows + 2U * UNION_P_PAD_BLOCKS : layout.kvRows;
    uint32_t pSlotBytes = pRows * pCols * sizeof(uint16_t);
    if (UNION_PADDED_P8 && unionFp8) {
        // Each FP8 store writes both 32-row planes, even when M <= 32.
        // Reuse the existing 16-bit reservation wherever it already covers the padded tile.
        const uint32_t fp8Bytes = GbsaKernelArch92::AlignUp(layout.qRows, UNION_P_ROWS) *
                                  (layout.kvRows + UNION_FP8_STRIPES * UNION_P_PAD_BLOCKS);
        pSlotBytes = pSlotBytes < fp8Bytes ? fp8Bytes : pSlotBytes;
    }
    layout.lo = layout.p + 2U * pSlotBytes;

    const uint32_t outBytes = layout.qRows * layout.dim * sizeof(float);
    layout.statsRows = layout.qRows > STATS_ROWS ? layout.qRows : STATS_ROWS;
    layout.statsRows *= states;
    const uint32_t statRowBytes = layout.statsRows * sizeof(float);
    const uint32_t statsBytes = (4U + P_L1_STAGES) * statRowBytes + layout.statsRows * 32U;
    const uint32_t descriptorWords = isPaged ? GbsaKernelArch92::CalcKvOffsetGroupWords<true>(l1Kv, blockY) :
                                               GbsaKernelArch92::CalcKvOffsetGroupWords<false>(l1Kv, blockY);
    const uint32_t descriptorBytes = descriptorWords * sizeof(uint64_t);

    // Prefer two resident LO slots as long as at least one descriptor scratch slot fits.
    const uint32_t withTwoLo = layout.lo + (2U + states) * outBytes + statsBytes + descriptorBytes;
    layout.loBuffers = withTwoLo <= UB_CAPACITY_BYTES ? 2U : 1U;
    layout.go = layout.lo + layout.loBuffers * outBytes;
    layout.lm = layout.go + states * outBytes;
    layout.gm = layout.lm + statRowBytes;
    layout.dm = layout.gm + statRowBytes;
    layout.ll = layout.dm + P_L1_STAGES * statRowBytes;
    layout.gl = layout.ll + statRowBytes;
    layout.lse = layout.gl + statRowBytes;
    layout.descriptors = layout.lse + layout.statsRows * 32U;
    layout.descriptorBuffers = layout.descriptors + 2U * descriptorBytes <= UB_CAPACITY_BYTES ? 2U : 1U;
    layout.end = layout.descriptors + layout.descriptorBuffers * descriptorBytes;
    return layout;
}

constexpr uint32_t UNION_MASK_VECTOR_LANES = 64U;

#if defined(__CCE_AICORE__)
__aicore__
#endif
    inline uint32_t
    UnionMaskOffset(const UbLayout& layout)
{
    return GbsaKernelArch92::AlignUp(layout.end, 32U);
}

#if defined(__CCE_AICORE__)
__aicore__
#endif
    inline uint32_t
    UnionMaskEnd(const UbLayout& layout, bool splitUnion = false)
{
    return UnionMaskOffset(layout) +
           (splitUnion ? 2U : 1U) * GbsaKernelArch92::AlignUp(layout.kvRows, UNION_MASK_VECTOR_LANES) * sizeof(int32_t);
}

#if !defined(__CCE_AICORE__)
// Host tiling and FD scheduling share the logical attention tile. A single
// KV tile can span several K loads into L1 (mm1L1TileN).
struct RegularTile {
    uint32_t qRows;
    uint32_t kvTokens;
};

constexpr RegularTile GetRegularTile(int64_t groupSize)
{
    if (groupSize <= 16) {
        return {16U, 512U};
    }
    if (groupSize <= 32) {
        return {32U, 512U};
    }
    return {64U, 256U};
}

// Both schedules keep the full Q group and one complete K group per L1 slot.
// Use the same conservative 16-bit L1 reservation as CheckArch92TileCapacity for FP8.
inline uint32_t SplitUnionKvTile(uint32_t dim, uint32_t blockY, bool fp8, uint64_t ubLimit, uint64_t l1Limit)
{
    const bool d128 = dim == 128U && blockY == 128U && (fp8 ? ENABLE_D128_FP8_UNION_V2 : ENABLE_D128_BF16_UNION_V2);
    const bool step5 = ENABLE_STEP5_UNION_V2 && !fp8 && dim == 192U && blockY == 8U;
    if (!d128 && !step5) {
        return 0U;
    }
    constexpr uint32_t m = UNION_P_ROWS;
    const uint32_t n = d128 ? 256U : 128U;
    const uint32_t depth = d128 ? 128U : 256U;
    const uint32_t l1 = ((2U * m + 4U * n) * depth + P_L1_STAGES * m * n) * sizeof(uint16_t);
    const auto ub = MakeUbLayout(m, n, dim, n, blockY, false, !fp8, true, fp8);
    const uint32_t bytes = UnionMaskEnd(ub, true);
    return bytes <= UB_CAPACITY_BYTES && bytes <= ubLimit && l1 <= l1Limit && ub.loBuffers == 2U &&
                   ub.descriptorBuffers == 2U ?
               n :
               0U;
}
#endif

} // namespace GbsaRegularA6
#endif // GBSA_LAYOUT_UTILS_ARCH92_HPP
