/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MOE_EP_METADATA_LAYOUT_H
#define MOE_EP_METADATA_LAYOUT_H

#include <cstdint>

namespace Mc2Tiling {

constexpr uint64_t MOE_EP_PACKED_METADATA_ALIGN = 512U;

struct MoeEpMetadataLayout {
    uint64_t rankOffsetsOffset;
    uint64_t localRecvIndexOffset;
    uint64_t slotEndsOffset;
    uint64_t slotRecvXIdsOffset;
    uint64_t slotTopkIdsOffset;
    uint64_t slotTokenIdsOffset;
    uint64_t packedBytes;

    bool IsValidLength(int64_t elements) const
    {
        return elements == static_cast<int64_t>(packedBytes / sizeof(int32_t));
    }
};

// Offsets are in bytes. Each column starts at a 512-byte boundary.
inline MoeEpMetadataLayout MakeMoeEpMetadataLayout(uint64_t capacity, uint64_t epWorldSize, uint64_t routeSlots)
{
    constexpr uint64_t metadataFields = 4U;
    const auto alignedBytes = [](uint64_t elements) {
        const uint64_t bytes = elements * sizeof(int32_t);
        return (bytes + MOE_EP_PACKED_METADATA_ALIGN - 1U) / MOE_EP_PACKED_METADATA_ALIGN *
               MOE_EP_PACKED_METADATA_ALIGN;
    };
    const uint64_t columnBytes = alignedBytes(capacity);
    MoeEpMetadataLayout layout{};
    layout.rankOffsetsOffset = alignedBytes(capacity * metadataFields);
    layout.localRecvIndexOffset = layout.rankOffsetsOffset + alignedBytes(epWorldSize + 1U);
    layout.slotEndsOffset = layout.localRecvIndexOffset + alignedBytes(routeSlots);
    layout.slotRecvXIdsOffset = layout.slotEndsOffset + columnBytes;
    layout.slotTopkIdsOffset = layout.slotRecvXIdsOffset + columnBytes;
    layout.slotTokenIdsOffset = layout.slotTopkIdsOffset + columnBytes;
    layout.packedBytes = layout.slotTokenIdsOffset + columnBytes;
    return layout;
}

} // namespace Mc2Tiling
#endif // MOE_EP_METADATA_LAYOUT_H
