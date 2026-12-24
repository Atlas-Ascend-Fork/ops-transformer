/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GBSA_FD_UTILS_ARCH92_H
#define GBSA_FD_UTILS_ARCH92_H

#include "../generic_block_sparse_attention_fd_utils.h"

namespace GbsaFd {

__aicore__ inline const __gm__ GbsaMetadata::DecodeSchedule& DecodeEntry(const __gm__ GbsaMetadata::Metadata* meta,
                                                                         uint32_t core)
{
    if (core < GbsaMetadata::FD_SCHEDULE_SLOTS) {
        return meta->decodeSchedules[core];
    }
    const auto* extra = reinterpret_cast<const __gm__ GbsaMetadata::DecodeSchedule*>(meta + 1);
    return extra[core - GbsaMetadata::FD_SCHEDULE_SLOTS];
}

__aicore__ inline bool ValidDecodeEntry(const __gm__ GbsaMetadata::DecodeSchedule& entry, int32_t tasks,
                                        int64_t maxBlocks)
{
    return entry.baseTaskStart >= 0 && entry.baseTaskEnd >= entry.baseTaskStart && entry.baseTaskEnd <= tasks &&
           entry.firstBlockStart >= 0 && entry.firstBlockStart <= maxBlocks && entry.lastBlockEnd >= 0 &&
           entry.lastBlockEnd <= maxBlocks;
}

template <bool isCausal>
__aicore__ inline bool ValidateArch92Metadata(
    __gm__ const GbsaMetadata::Metadata* meta,
    const GenericBlockSparseAttn::GenericBlockSparseAttentionTilingData* tilingData, uint32_t physicalAicNum,
    uint32_t* validatedFlags = nullptr)
{
    const uint32_t signature = CalculateConfigSignature<isCausal>(tilingData);
    if (meta == nullptr || meta->magic != GbsaMetadata::METADATA_MAGIC ||
        meta->version != GbsaMetadata::METADATA_VERSION || meta->configSignature != static_cast<int32_t>(signature) ||
        meta->saTotalTaskNum < 0) {
        return false;
    }

    constexpr int32_t coreLimit = GbsaMetadata::ARCH92_MAX_DECODE_CORES;
    const bool extended = meta->fdActiveCoreNum > static_cast<int32_t>(GbsaMetadata::FD_SCHEDULE_SLOTS);
    const int32_t used = extended ? GbsaMetadata::ARCH92_USED_SIZE : GbsaMetadata::METADATA_USED_SIZE;
    if (meta->metadataUsedSize != used) {
        return false;
    }
    const uint32_t flags = static_cast<uint32_t>(meta->fdScheduleFlags);
    constexpr uint32_t KNOWN_FLAGS = GbsaMetadata::FD_SCHEDULE_ENABLED | GbsaMetadata::FD_ACTUAL_BLOCK_PREFIX;
    if ((flags & ~KNOWN_FLAGS) != 0U || (flags & GbsaMetadata::FD_ACTUAL_BLOCK_PREFIX) == 0U) {
        return false;
    }
    // The caller may reuse these flags after successful validation instead
    // of issuing a second scalar GM read solely to select its execution path.
    if (validatedFlags != nullptr) {
        *validatedFlags = flags;
    }
    if ((flags & GbsaMetadata::FD_SCHEDULE_ENABLED) == 0U) {
        return meta->fdActiveCoreNum == 0 && meta->combineTaskNum == 0 && meta->fdPartialTaskNum == 0;
    }
    if (meta->fdActiveCoreNum <= 0 || meta->fdActiveCoreNum > coreLimit ||
        meta->fdActiveCoreNum > static_cast<int32_t>(physicalAicNum) || meta->decodePerCoreTaskNum <= 0 ||
        meta->fdTotalFlatTaskNum <= 0 || meta->combineTaskNum < 0 ||
        meta->combineTaskNum > static_cast<int32_t>(GbsaMetadata::ARCH92_MAX_COMBINE_TASKS) ||
        meta->fdPartialTaskNum < 0 ||
        (tilingData->fdStaticEnabled != 0U &&
         meta->fdPartialTaskNum > static_cast<int32_t>(tilingData->fdPartialCapacity))) {
        return false;
    }

    // Each producer checks its own entry. Only uniform checks may return before SyncAll.
    uint32_t scheduledPartialTaskNum = 0U;
    for (int32_t combineIdx = 0; combineIdx < meta->combineTaskNum; ++combineIdx) {
        const __gm__ GbsaMetadata::CombineSchedule& combine = meta->combineSchedules[combineIdx];
        if (combine.baseTask < 0 || combine.baseTask >= meta->saTotalTaskNum || combine.firstCore < 0 ||
            combine.partialCount <= 1 || combine.partialCount > coreLimit ||
            combine.partialCount > meta->fdActiveCoreNum ||
            combine.firstCore > meta->fdActiveCoreNum - combine.partialCount || combine.partialStart < 0 ||
            combine.partialCount > meta->fdPartialTaskNum ||
            combine.partialStart > meta->fdPartialTaskNum - combine.partialCount ||
            combine.partialStart != static_cast<int32_t>(scheduledPartialTaskNum)) {
            return false;
        }
        scheduledPartialTaskNum += static_cast<uint32_t>(combine.partialCount);
    }
    return scheduledPartialTaskNum == static_cast<uint32_t>(meta->fdPartialTaskNum);
}

__aicore__ inline bool FindArch92PartialTask(__gm__ const GbsaMetadata::Metadata* meta, uint32_t baseTask,
                                             uint32_t coreIdx, uint32_t& partialTaskId, uint32_t& partialCount,
                                             int32_t firstEntry = 0)
{
    partialTaskId = 0U;
    partialCount = 0U;
    // Callers may pass the expected combine table index for the current task.
    // Fall back to the full table when the table is not indexed as expected.
    if (firstEntry > 0 && (firstEntry >= meta->combineTaskNum ||
                           meta->combineSchedules[firstEntry].baseTask != static_cast<int32_t>(baseTask))) {
        firstEntry = 0;
    }
    for (int32_t combineIdx = firstEntry; combineIdx < meta->combineTaskNum; ++combineIdx) {
        const __gm__ GbsaMetadata::CombineSchedule& combine = meta->combineSchedules[combineIdx];
        if (combine.baseTask != static_cast<int32_t>(baseTask)) {
            continue;
        }
        partialCount = static_cast<uint32_t>(combine.partialCount);
        const uint32_t firstCore = static_cast<uint32_t>(combine.firstCore);
        if (coreIdx < firstCore || coreIdx >= firstCore + partialCount) {
            return false;
        }
        partialTaskId = static_cast<uint32_t>(combine.partialStart) + coreIdx - firstCore;
        return true;
    }
    return false;
}

} // namespace GbsaFd
#endif
