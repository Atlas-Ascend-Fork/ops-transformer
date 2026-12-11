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

#include "../arch35/gbsa_layout_utils.hpp"

namespace GbsaRegularA6 {

constexpr uint32_t UB_CAPACITY_BYTES = 376U * 1024U;
constexpr uint32_t STATS_ROWS = 64U;
constexpr uint32_t P_L1_STAGES = 3U;
// Mode-4 IDs 0 through 6 are used by the score, probability and output stages.
constexpr uint32_t KV_DESCRIPTOR_SLOTS = 4U;
constexpr uint32_t KV_DESCRIPTOR_READY_FLAG_BASE = 7U; // AIV -> AIC.
constexpr uint32_t KV_DESCRIPTOR_FREE_FLAG_BASE = 11U; // AIC -> AIV.
constexpr uint32_t KV_DESCRIPTOR_FLAG_OFFSET[KV_DESCRIPTOR_SLOTS] = {0U, 1U, 2U, 3U};
static_assert(KV_DESCRIPTOR_READY_FLAG_BASE + KV_DESCRIPTOR_SLOTS <= KV_DESCRIPTOR_FREE_FLAG_BASE);
static_assert(KV_DESCRIPTOR_FREE_FLAG_BASE + KV_DESCRIPTOR_SLOTS <= 16U);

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

GBSA_LAYOUT_INLINE UbLayout MakeUbLayout(uint32_t m, uint32_t n, uint32_t d, uint32_t l1Kv, uint32_t blockY,
                                         bool isPaged)
{
    UbLayout layout{};
    layout.qRows = GbsaKernelArch35::AlignUp(m, 16U);
    layout.kvRows = GbsaKernelArch35::AlignUp(n, 32U);
    layout.dim = GbsaKernelArch35::AlignUp(d, 32U);
    layout.p = 2U * layout.qRows * layout.kvRows * sizeof(float);
    layout.lo = layout.p + 2U * layout.qRows * layout.kvRows * sizeof(uint16_t);

    const uint32_t outBytes = layout.qRows * layout.dim * sizeof(float);
    layout.statsRows = layout.qRows > STATS_ROWS ? layout.qRows : STATS_ROWS;
    const uint32_t statRowBytes = layout.statsRows * sizeof(float);
    const uint32_t statsBytes = (4U + P_L1_STAGES) * statRowBytes + layout.statsRows * 32U;
    const uint32_t descriptorWords = isPaged ? GbsaKernelArch35::CalcKvOffsetGroupWords<true>(l1Kv, blockY) :
                                               GbsaKernelArch35::CalcKvOffsetGroupWords<false>(l1Kv, blockY);
    const uint32_t descriptorBytes = descriptorWords * sizeof(uint64_t);

    // Prefer two resident LO slots as long as at least one descriptor scratch slot fits.
    const uint32_t withTwoLo = layout.lo + 3U * outBytes + statsBytes + descriptorBytes;
    layout.loBuffers = withTwoLo <= UB_CAPACITY_BYTES ? 2U : 1U;
    layout.go = layout.lo + layout.loBuffers * outBytes;
    layout.lm = layout.go + outBytes;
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

constexpr uint32_t UNION_SIZE = 8U;
constexpr uint32_t UNION_MASK_VECTOR_LANES = 64U;

GBSA_LAYOUT_INLINE uint32_t UnionMaskOffset(const UbLayout& layout)
{
    return GbsaKernelArch35::AlignUp(layout.end, 32U);
}

GBSA_LAYOUT_INLINE uint32_t UnionMaskEnd(const UbLayout& layout)
{
    return UnionMaskOffset(layout) +
           GbsaKernelArch35::AlignUp(layout.kvRows, UNION_MASK_VECTOR_LANES) * sizeof(int32_t);
}

} // namespace GbsaRegularA6
#endif // GBSA_LAYOUT_UTILS_ARCH92_HPP
