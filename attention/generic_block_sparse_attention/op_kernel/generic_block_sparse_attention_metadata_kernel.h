/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GENERIC_BLOCK_SPARSE_ATTENTION_METADATA_KERNEL_H
#define GENERIC_BLOCK_SPARSE_ATTENTION_METADATA_KERNEL_H

#include <cstdint>
#include <cstddef>

#include "gbsa_schedule_profile.h"

// Wire layout shared by the AICPU encoder, Host tiling and attention kernels.
namespace GbsaMetadata {

using MetadataType = int32_t;

constexpr bool IsSupportedUnionSize(int64_t size)
{
    return size >= 2 && size <= 16 && size % 2 == 0;
}

constexpr uint32_t METADATA_TOTAL_SIZE = 1024U; // Legacy length and minimum output capacity, in INT32 slots.

inline bool IsValidMetadataCapacity(int64_t slots)
{
    return slots >= METADATA_TOTAL_SIZE && slots <= INT64_MAX / static_cast<int64_t>(sizeof(MetadataType));
}
constexpr uint32_t MAX_AIC_CORE_NUM = GbsaSchedule::LEGACY_MAX_AIC_CORES;
// Storage capacity is independent of the number of cores used for a launch.
constexpr uint32_t FD_SCHEDULE_SLOTS = 40U;
constexpr uint32_t FD_PARTIAL_SLOTS = 2U * FD_SCHEDULE_SLOTS;
constexpr uint32_t MAX_FD_ACTIVE_CORE_NUM = 32U; // Non-unified FD kernels.
constexpr uint32_t MAX_FD_PARTIAL_PER_BASE_TASK = MAX_FD_ACTIVE_CORE_NUM;
constexpr uint32_t ARCH92_MAX_DECODE_CORES = 64U;
constexpr uint32_t ARCH92_MAX_COMBINE_TASKS = 32U;
constexpr uint32_t UNIFIED_MAX_DECODE_CORES = GbsaSchedule::UNIFIED_MAX_CORES;
constexpr MetadataType METADATA_MAGIC = 0x5341534D;
constexpr MetadataType METADATA_VERSION = 11;
// Optional packed-count hint in the reserved header. When the tag is absent,
// the kernel uses the bounded worst-case plan.
constexpr MetadataType PACKED_COUNT_RANGE_TAG = 0x4D584343;

enum FdScheduleFlag : uint32_t {
    FD_SCHEDULE_ENABLED = 1U << 0,
    FD_ACTUAL_BLOCK_PREFIX = 1U << 1,
    MXFP8_CONTIGUOUS_SCHEDULE = 1U << 2,
    MXFP8_HYBRID_SECTIONS = 1U << 6,
};

enum SectionLevel : int32_t {
    LEVEL_L1 = 1,
    LEVEL_L2 = 2,
};

enum HeaderIndex : uint32_t {
    MAGIC_INDEX = 0U,
    VERSION_INDEX = 1U,
    METADATA_USED_SIZE_INDEX = 2U,
    SA_USED_CORE_NUM_INDEX = 3U,
    SA_TOTAL_TASK_NUM_INDEX = 4U,
    FD_ACTIVE_CORE_NUM_INDEX = 5U,
    DECODE_PER_CORE_TASK_NUM_INDEX = 6U,
    COMBINE_TASK_NUM_INDEX = 7U,
    FD_SCHEDULE_FLAGS_INDEX = 8U,
    FD_TOTAL_FLAT_TASK_NUM_INDEX = 9U,
    FD_PARTIAL_TASK_NUM_INDEX = 10U,
    CONFIG_SIGNATURE_INDEX = 11U,
    PACKED_COUNT_RANGE_TAG_INDEX = 12U,
    MIN_SPARSE_COUNT_INDEX = 13U,
    MAX_SPARSE_COUNT_INDEX = 14U,
    HEADER_SIZE = 16U,
};

enum DecodeScheduleIndex : uint32_t {
    DECODE_BASE_TASK_START_INDEX = 0U,
    DECODE_BASE_TASK_END_INDEX = 1U,
    DECODE_FIRST_BLOCK_START_INDEX = 2U,
    DECODE_LAST_BLOCK_END_INDEX = 3U,
    DECODE_SCHEDULE_FIELD_NUM = 4U,
};

enum CombineScheduleIndex : uint32_t {
    COMBINE_BASE_TASK_INDEX = 0U,
    COMBINE_FIRST_CORE_INDEX = 1U,
    COMBINE_PARTIAL_START_INDEX = 2U,
    COMBINE_PARTIAL_COUNT_INDEX = 3U,
    COMBINE_SCHEDULE_FIELD_NUM = 4U,
};

constexpr uint32_t DECODE_SCHEDULE_OFFSET = HEADER_SIZE;
constexpr uint32_t COMBINE_SCHEDULE_OFFSET = DECODE_SCHEDULE_OFFSET + FD_SCHEDULE_SLOTS * DECODE_SCHEDULE_FIELD_NUM;
constexpr uint32_t METADATA_USED_SIZE = COMBINE_SCHEDULE_OFFSET + FD_SCHEDULE_SLOTS * COMBINE_SCHEDULE_FIELD_NUM;

// Unified section stream (bit 6) uses one compact section stream. Mix its revision into both ends' signature:
// old hybrid tables used two words even for whole-row cuts.
constexpr uint32_t UNIFIED_SECTION_REVISION = 1U;
constexpr uint32_t S2_CUT_SIZE = 2U;

enum L1SectionIndex : uint32_t {
    L1_LEVEL = 0U,
    L1_ROW_START = 1U,
    L1_ROW_END = 2U,
    L1_CORE_COUNT = 3U,
    L1_GBEGIN = 4U,
    L1_GEND = 5U,
    L1_SPLIT_IDX = 6U,
    L1_SPLIT_NUM = 7U,
    L1_BATCH_IDX = 8U,
    L1_KV_HEAD = 9U,
    L1_HEADER_SIZE = 10U,
};

enum HybridS2SectionIndex : uint32_t {
    HS2_LEVEL = 0U,
    HS2_ROW_START = 1U,
    HS2_ROW_END = 2U,
    HS2_CORE_COUNT = 3U,
    HS2_COMBINE_COUNT = 4U,
    HS2_HEADER_SIZE = 5U,
};

inline constexpr uint32_t L1SectionSize(uint32_t cores)
{
    return L1_HEADER_SIZE + (cores > 0U ? cores - 1U : 0U);
}

#if defined(__CCE_AICORE__)
__aicore__
#endif
    inline constexpr uint32_t
    HybridS2SectionSize(uint32_t cores, uint32_t combines)
{
    const uint32_t stride = combines == 0U ? 1U : S2_CUT_SIZE;
    return HS2_HEADER_SIZE + (cores > 0U ? cores - 1U : 0U) * stride + combines * COMBINE_SCHEDULE_FIELD_NUM;
}

constexpr uint32_t UNIFIED_MAX_L2_WHOLE_SECTION_SIZE = HybridS2SectionSize(UNIFIED_MAX_DECODE_CORES, 0U);
constexpr uint32_t UNIFIED_MAX_L1_SPLIT = GbsaSchedule::UNIFIED_MAX_L1_SPLIT;
constexpr uint32_t UNIFIED_MAX_L1_SECTION_SIZE = L1SectionSize(UNIFIED_MAX_DECODE_CORES);
constexpr uint32_t UNIFIED_MAX_HYBRID_S2_SECTION_SIZE =
    HybridS2SectionSize(UNIFIED_MAX_DECODE_CORES, UNIFIED_MAX_DECODE_CORES - 1U);
constexpr uint32_t UNIFIED_MAX_HYBRID_HEAD_SLOTS =
    UNIFIED_MAX_L1_SPLIT * UNIFIED_MAX_L1_SECTION_SIZE > UNIFIED_MAX_HYBRID_S2_SECTION_SIZE ?
        UNIFIED_MAX_L1_SPLIT* UNIFIED_MAX_L1_SECTION_SIZE :
        UNIFIED_MAX_HYBRID_S2_SECTION_SIZE;
static_assert(UNIFIED_MAX_L2_WHOLE_SECTION_SIZE == 42U && UNIFIED_MAX_HYBRID_S2_SECTION_SIZE == 227U);
static_assert(UNIFIED_MAX_HYBRID_S2_SECTION_SIZE <= METADATA_TOTAL_SIZE - METADATA_USED_SIZE);

using GbsaSchedule::CalcPartialBudgetCapSlots;
using GbsaSchedule::CalcPartialCapacity;
using GbsaSchedule::UnifiedMinPartialSlots;

// Equal tile weights: the remaining-average greedy gives shorter ranges to the first cores.
// When rows run out, the unused cores have empty ranges at the end.
#if defined(__CCE_AICORE__)
__aicore__
#endif
    inline uint32_t
    UniformHeadSectionBoundary(uint32_t rows, uint32_t cores, uint32_t boundary)
{
    if (rows <= cores) {
        return boundary < rows ? boundary : rows;
    }
    const uint32_t firstLong = cores - rows % cores;
    return boundary * (rows / cores) + (boundary > firstLong ? boundary - firstLong : 0U);
}

// Arch92 does not use unified sections. Its remaining producers follow the v11 fixed prefix.
constexpr uint32_t ARCH92_USED_SIZE =
    METADATA_USED_SIZE + (ARCH92_MAX_DECODE_CORES - FD_SCHEDULE_SLOTS) * DECODE_SCHEDULE_FIELD_NUM;
static_assert(ARCH92_USED_SIZE <= METADATA_TOTAL_SIZE);

inline constexpr uint32_t GetDecodeScheduleIndex(uint32_t coreIdx, uint32_t fieldIdx)
{
    if (coreIdx >= FD_SCHEDULE_SLOTS) {
        return METADATA_USED_SIZE + (coreIdx - FD_SCHEDULE_SLOTS) * DECODE_SCHEDULE_FIELD_NUM + fieldIdx;
    }
    return DECODE_SCHEDULE_OFFSET + coreIdx * DECODE_SCHEDULE_FIELD_NUM + fieldIdx;
}

inline constexpr uint32_t GetCombineScheduleIndex(uint32_t combineTaskIdx, uint32_t fieldIdx)
{
    return COMBINE_SCHEDULE_OFFSET + combineTaskIdx * COMBINE_SCHEDULE_FIELD_NUM + fieldIdx;
}

// Wire records in the fixed prefix of an AICPU metadata tensor.
struct DecodeSchedule {
    MetadataType baseTaskStart;
    MetadataType baseTaskEnd;
    MetadataType firstBlockStart;
    MetadataType lastBlockEnd;
};

struct CombineSchedule {
    MetadataType baseTask;
    MetadataType firstCore;
    MetadataType partialStart;
    MetadataType partialCount;
};

struct Metadata {
    MetadataType magic;
    MetadataType version;
    MetadataType metadataUsedSize;
    MetadataType saUsedCoreNum;
    MetadataType saTotalTaskNum;
    MetadataType fdActiveCoreNum;
    MetadataType decodePerCoreTaskNum;
    MetadataType combineTaskNum;
    MetadataType fdScheduleFlags;
    MetadataType fdTotalFlatTaskNum;
    MetadataType fdPartialTaskNum;
    MetadataType configSignature;
    MetadataType packedCountRangeTag;
    MetadataType minSparseCount;
    MetadataType maxSparseCount;
    MetadataType headerReserved[HEADER_SIZE - 15U];
    DecodeSchedule decodeSchedules[FD_SCHEDULE_SLOTS];
    CombineSchedule combineSchedules[FD_SCHEDULE_SLOTS];
};

static_assert(MAX_FD_ACTIVE_CORE_NUM <= FD_SCHEDULE_SLOTS && UNIFIED_MAX_DECODE_CORES <= FD_SCHEDULE_SLOTS);
static_assert(METADATA_USED_SIZE == 336U && METADATA_USED_SIZE <= METADATA_TOTAL_SIZE);
static_assert(offsetof(Metadata, decodeSchedules) == DECODE_SCHEDULE_OFFSET * sizeof(MetadataType));
static_assert(offsetof(Metadata, combineSchedules) == COMBINE_SCHEDULE_OFFSET * sizeof(MetadataType));
// The variable section table starts immediately after this fixed prefix.
static_assert(sizeof(Metadata) == METADATA_USED_SIZE * sizeof(MetadataType));
static_assert(sizeof(DecodeSchedule) == DECODE_SCHEDULE_FIELD_NUM * sizeof(MetadataType),
              "DecodeSchedule layout mismatch");
static_assert(sizeof(CombineSchedule) == COMBINE_SCHEDULE_FIELD_NUM * sizeof(MetadataType),
              "CombineSchedule layout mismatch");

} // namespace GbsaMetadata

#endif // GENERIC_BLOCK_SPARSE_ATTENTION_METADATA_KERNEL_H
