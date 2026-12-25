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

#include <cstddef>
#include <cstdint>

#include "gbsa_schedule_profile.h"

// Kernel-side view of the INT32[1024] metadata protocol.
// Keep layout / indices / used-size in sync with AICPU EncodeMetadata.
namespace GbsaMetadata {

using MetadataType = int32_t;

constexpr bool IsSupportedUnionSize(int64_t size)
{
    return size >= 2 && size <= 16 && size % 2 == 0;
}

constexpr uint32_t METADATA_TOTAL_SIZE = 1024U;
constexpr uint32_t MAX_AIC_CORE_NUM = 36U;
constexpr uint32_t FD_SCHEDULE_SLOTS = 40U;
constexpr uint32_t FD_PARTIAL_SLOTS = 2U * FD_SCHEDULE_SLOTS;
constexpr uint32_t MAX_DECODE_CORE_NUM = 32U;
constexpr uint32_t MAX_COMBINE_TASK_NUM = 32U;
// FD scheduling capacity is independent from sparseBlockIdx.shape[-1].
constexpr uint32_t MAX_FD_ACTIVE_CORE_NUM = MAX_DECODE_CORE_NUM;
constexpr uint32_t MAX_FD_PARTIAL_PER_BASE_TASK = MAX_DECODE_CORE_NUM;
constexpr uint32_t ARCH92_MAX_DECODE_CORES = 64U;
constexpr uint32_t ARCH92_MAX_COMBINE_TASKS = 32U;
constexpr MetadataType METADATA_MAGIC = 0x5341534D;
constexpr MetadataType METADATA_VERSION = 11;
// Optional optimization hint in the reserved header. Older producers leave it
// zero; the kernel then uses the bounded worst-case plan.
constexpr MetadataType PACKED_COUNT_RANGE_TAG = 0x4D584343;

enum FdScheduleFlag : uint32_t {
    FD_SCHEDULE_ENABLED = 1U << 0,
    FD_ACTUAL_BLOCK_PREFIX = 1U << 1,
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

// Arch92 stores producers beyond FD_SCHEDULE_SLOTS immediately after the fixed prefix.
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

// Wire records in the fixed prefix of the AICPU INT32[1024] metadata buffer.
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

static_assert(MAX_DECODE_CORE_NUM <= FD_SCHEDULE_SLOTS && MAX_COMBINE_TASK_NUM <= FD_SCHEDULE_SLOTS);
static_assert(METADATA_USED_SIZE == 336U && METADATA_USED_SIZE <= METADATA_TOTAL_SIZE);
static_assert(offsetof(Metadata, decodeSchedules) == DECODE_SCHEDULE_OFFSET * sizeof(MetadataType));
static_assert(offsetof(Metadata, combineSchedules) == COMBINE_SCHEDULE_OFFSET * sizeof(MetadataType));
// Arch92 extended decode entries start immediately after this fixed prefix (meta + 1).
static_assert(sizeof(Metadata) == METADATA_USED_SIZE * sizeof(MetadataType));
static_assert(sizeof(DecodeSchedule) == DECODE_SCHEDULE_FIELD_NUM * sizeof(MetadataType),
              "DecodeSchedule layout mismatch");
static_assert(sizeof(CombineSchedule) == COMBINE_SCHEDULE_FIELD_NUM * sizeof(MetadataType),
              "CombineSchedule layout mismatch");

} // namespace GbsaMetadata

#endif // GENERIC_BLOCK_SPARSE_ATTENTION_METADATA_KERNEL_H
