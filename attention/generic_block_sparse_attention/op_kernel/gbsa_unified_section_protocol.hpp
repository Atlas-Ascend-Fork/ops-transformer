/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GBSA_UNIFIED_SECTION_PROTOCOL_HPP
#define GBSA_UNIFIED_SECTION_PROTOCOL_HPP

#include "generic_block_sparse_attention_fd_utils.h"

// Architecture-agnostic device-side parsers for unified L1/L2 metadata sections.
// Must not depend on any arch-specific layout headers (e.g. arch35/gbsa_layout_utils.hpp).
namespace GbsaUnified {

// Rows are [firstRow, rowEnd). Nonzero block offsets trim the first or last visited row.
struct CoreRange {
    uint32_t firstRow = 0U;
    uint32_t rowEnd = 0U;
    uint32_t firstBlock = 0U;
    uint32_t lastBlock = 0U;

    __aicore__ inline bool HasBlockStart(uint32_t row) const
    {
        return row == firstRow && firstBlock != 0U;
    }

    __aicore__ inline bool HasBlockEnd(uint32_t row) const
    {
        return row + 1U == rowEnd && lastBlock != 0U;
    }
};

__aicore__ inline uint32_t LowerBoundU32(__gm__ const int32_t* ids, uint32_t count, uint32_t target)
{
    uint32_t lo = 0U;
    uint32_t hi = count;
    while (lo < hi) {
        const uint32_t mid = lo + (hi - lo) / 2U;
        if (static_cast<uint32_t>(ids[mid]) < target) {
            lo = mid + 1U;
        } else {
            hi = mid;
        }
    }
    return lo;
}

struct L1Section {
    __gm__ const int32_t* data;

    __aicore__ inline uint32_t RowStart() const
    {
        return static_cast<uint32_t>(data[GbsaMetadata::L1_ROW_START]);
    }
    __aicore__ inline uint32_t RowEnd() const
    {
        return static_cast<uint32_t>(data[GbsaMetadata::L1_ROW_END]);
    }
    __aicore__ inline uint32_t Cores() const
    {
        return static_cast<uint32_t>(data[GbsaMetadata::L1_CORE_COUNT]);
    }
    __aicore__ inline uint32_t GBegin() const
    {
        return static_cast<uint32_t>(data[GbsaMetadata::L1_GBEGIN]);
    }
    __aicore__ inline uint32_t GEnd() const
    {
        return static_cast<uint32_t>(data[GbsaMetadata::L1_GEND]);
    }
    __aicore__ inline uint32_t SplitIdx() const
    {
        return static_cast<uint32_t>(data[GbsaMetadata::L1_SPLIT_IDX]);
    }
    __aicore__ inline uint32_t SplitNum() const
    {
        return static_cast<uint32_t>(data[GbsaMetadata::L1_SPLIT_NUM]);
    }

    __aicore__ inline CoreRange ReadCoreRange(uint32_t core) const
    {
        const uint32_t cores = Cores();
        if (core >= cores) {
            return {};
        }
        CoreRange range{RowStart(), RowEnd(), 0U, 0U};
        if (core != 0U) {
            range.firstRow = static_cast<uint32_t>(data[GbsaMetadata::L1_HEADER_SIZE + core - 1U]);
        }
        if (core + 1U != cores) {
            range.rowEnd = static_cast<uint32_t>(data[GbsaMetadata::L1_HEADER_SIZE + core]);
        }
        return range;
    }

    __aicore__ inline __gm__ const int32_t* Next() const
    {
        const uint32_t cores = Cores();
        return data + GbsaMetadata::L1_HEADER_SIZE + (cores > 0U ? cores - 1U : 0U);
    }
};

struct L2Section {
    __gm__ const int32_t* data;

    __aicore__ inline uint32_t RowStart() const
    {
        return static_cast<uint32_t>(data[GbsaMetadata::HS2_ROW_START]);
    }
    __aicore__ inline uint32_t RowEnd() const
    {
        return static_cast<uint32_t>(data[GbsaMetadata::HS2_ROW_END]);
    }
    __aicore__ inline uint32_t Cores() const
    {
        return static_cast<uint32_t>(data[GbsaMetadata::HS2_CORE_COUNT]);
    }
    __aicore__ inline uint32_t Combines() const
    {
        return static_cast<uint32_t>(data[GbsaMetadata::HS2_COMBINE_COUNT]);
    }

    __aicore__ inline __gm__ const int32_t* Cut(uint32_t core, uint32_t stride) const
    {
        return data + GbsaMetadata::HS2_HEADER_SIZE + (core - 1U) * stride;
    }

    __aicore__ inline CoreRange ReadCoreRange(uint32_t core) const
    {
        const uint32_t cores = Cores();
        if (core >= cores) {
            return {};
        }
        CoreRange range{RowStart(), RowEnd(), 0U, 0U};
        const uint32_t stride = Combines() == 0U ? 1U : GbsaMetadata::S2_CUT_SIZE;
        if (core != 0U) {
            const auto* left = Cut(core, stride);
            range.firstRow = static_cast<uint32_t>(left[0]);
            range.firstBlock = stride == 1U ? 0U : static_cast<uint32_t>(left[1]);
        }
        if (core + 1U != cores) {
            const auto* right = Cut(core + 1U, stride);
            range.lastBlock = stride == 1U ? 0U : static_cast<uint32_t>(right[1]);
            range.rowEnd = static_cast<uint32_t>(right[0]) + static_cast<uint32_t>(range.lastBlock != 0U);
        }
        return range;
    }

    __aicore__ inline __gm__ const GbsaMetadata::CombineSchedule* Records() const
    {
        return reinterpret_cast<__gm__ const GbsaMetadata::CombineSchedule*>(Cut(Cores(), GbsaMetadata::S2_CUT_SIZE));
    }

    __aicore__ inline bool ValidateRecord(uint32_t index, int32_t baseTasks, int32_t partialLimit) const
    {
        const auto* records = Records();
        int64_t expectedStart = 0;
        if (index != 0U) {
            const auto& prev = records[index - 1U];
            expectedStart = static_cast<int64_t>(prev.partialStart) + prev.partialCount;
        }
        return GbsaFd::ValidateCombineRecord(records[index], expectedStart, baseTasks, Cores(), partialLimit);
    }

    __aicore__ inline __gm__ const int32_t* Next() const
    {
        return data + GbsaMetadata::HybridS2SectionSize(Cores(), Combines());
    }
};

struct UnifiedSpan {
    __gm__ const int32_t* data = nullptr;
    __gm__ const int32_t* end = nullptr;
    uint32_t l1RowStart = 0U;
    uint32_t l1GBegin = 0U;
    uint32_t l1GEnd = 0U;
    uint32_t l1SplitIdx = 0U;
    uint32_t l1SplitNum = 0U;
};

} // namespace GbsaUnified

#endif // GBSA_UNIFIED_SECTION_PROTOCOL_HPP
