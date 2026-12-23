/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GENERIC_BLOCK_SPARSE_ATTENTION_FD_UTILS_H
#define GENERIC_BLOCK_SPARSE_ATTENTION_FD_UTILS_H

#include "generic_block_sparse_attention_metadata_kernel.h"
#include "kernel_common.hpp"

namespace GbsaFd {

#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 310) && \
    !(defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202))
constexpr GbsaSchedule::ScheduleArch CURRENT_ARCH = GbsaSchedule::ScheduleArch::ARCH35;
#elif defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220)
constexpr GbsaSchedule::ScheduleArch CURRENT_ARCH = GbsaSchedule::ScheduleArch::ARCH22;
#else
constexpr GbsaSchedule::ScheduleArch CURRENT_ARCH = GbsaSchedule::ScheduleArch::LEGACY;
#endif

__aicore__ inline uint32_t HashConfigValue(uint32_t hash, uint32_t value)
{
    constexpr uint32_t FNV_PRIME = 16777619U;
    for (uint32_t shift = 0; shift < 32U; shift += 8U) {
        hash ^= (value >> shift) & 0xFFU;
        hash *= FNV_PRIME;
    }
    return hash;
}

template <bool isCausal = true, uint32_t QuantType = 0U, uint32_t MaskType = 0U>
__aicore__ inline uint32_t CalculateConfigSignature(
    const GenericBlockSparseAttn::GenericBlockSparseAttentionTilingData* tilingData)
{
    uint32_t hash = 2166136261U;
    hash = HashConfigValue(hash, tilingData->batch);
    hash = HashConfigValue(hash, tilingData->numHeads);
    hash = HashConfigValue(hash, tilingData->kvHeads);
    hash = HashConfigValue(hash, tilingData->embeddingSize);
    hash = HashConfigValue(hash, tilingData->blockShapeX);
    hash = HashConfigValue(hash, tilingData->blockShapeY);
    hash = HashConfigValue(hash, tilingData->topK);
    hash = HashConfigValue(hash, tilingData->qBlockNum);
    hash = HashConfigValue(hash, 1U); // Generic kernel currently supports packed GQA only.
    // Must stay in sync with the metadata scheduler's CalculateConfigSignature.
    hash = HashConfigValue(hash, tilingData->residualBlockMode);
    hash = HashConfigValue(hash, tilingData->isConsistentTopk);
    // Preserve the existing causal signature; tag non-causal configurations.
    // On A2, both maskType=0 (non-causal) and maskType=3 (union/exactMask) share
    // the same non-causal signature tag used by the metadata scheduler.
#if (__CCE_AICORE__ == 220)
    if (tilingData->maskType == 0U || tilingData->maskType == 3U) {
#else
    if constexpr (!isCausal || MaskType == GbsaSchedule::MASK_UNION) {
#endif
        hash = HashConfigValue(hash, 0U);
    }
    if constexpr (GbsaSchedule::UsesUnifiedSections(QuantType, MaskType, CURRENT_ARCH)) {
        hash = HashConfigValue(hash, QuantType);
    }
    return hash;
}

// Partial slots start at zero again in each unified section. The fixed table spans the whole FD launch.
__aicore__ inline bool ValidateCombineRecord(__gm__ const GbsaMetadata::CombineSchedule& record, int64_t expectedStart,
                                             int32_t baseTasks, int32_t cores, int32_t partialLimit)
{
    return record.baseTask >= 0 && record.baseTask < baseTasks && record.firstCore >= 0 && record.partialCount >= 2 &&
           record.partialCount <= cores - record.firstCore && record.partialStart >= 0 &&
           record.partialStart == expectedStart && record.partialStart <= partialLimit - record.partialCount;
}

template <bool isCausal = true, uint32_t QuantType = 0U, uint32_t MaskType = 0U>
__aicore__ inline bool ValidateMetadata(__gm__ const GbsaMetadata::Metadata* meta,
                                        const GenericBlockSparseAttn::GenericBlockSparseAttentionTilingData* tilingData,
                                        uint32_t physicalAicNum, uint32_t* validatedFlags = nullptr)
{
    uint32_t signature = CalculateConfigSignature<isCausal, QuantType, MaskType>(tilingData);
    if (meta == nullptr) {
        return false;
    }
    const uint32_t flags = static_cast<uint32_t>(meta->fdScheduleFlags);
    const bool fd = (flags & GbsaMetadata::FD_SCHEDULE_ENABLED) != 0U;
    constexpr bool unified = GbsaSchedule::UsesUnifiedSections(QuantType, MaskType, CURRENT_ARCH);
    constexpr uint32_t required =
        GbsaMetadata::FD_ACTUAL_BLOCK_PREFIX | (unified ? GbsaMetadata::MXFP8_CONTIGUOUS_SCHEDULE : 0U);
    constexpr uint32_t known =
        required | GbsaMetadata::FD_SCHEDULE_ENABLED | (unified ? GbsaMetadata::MXFP8_HYBRID_SECTIONS : 0U);
    if constexpr (unified) {
        signature = HashConfigValue(signature, GbsaMetadata::UNIFIED_SECTION_REVISION);
    }
    constexpr int32_t fixedWords = static_cast<int32_t>(GbsaMetadata::METADATA_USED_SIZE);
    const bool sections = unified && (flags & GbsaMetadata::MXFP8_HYBRID_SECTIONS) != 0U;
    if (meta->magic != GbsaMetadata::METADATA_MAGIC || meta->version != GbsaMetadata::METADATA_VERSION ||
        meta->metadataUsedSize < fixedWords ||
        static_cast<uint64_t>(meta->metadataUsedSize) >
            (sections ? tilingData->metadataCapacity : GbsaMetadata::METADATA_USED_SIZE) ||
        meta->configSignature != static_cast<int32_t>(signature) || meta->saTotalTaskNum < 0) {
        return false;
    }
    if ((flags & ~known) != 0U || (flags & required) != required) {
        return false;
    }
    if (validatedFlags != nullptr) {
        *validatedFlags = flags;
    }
    if constexpr (unified) {
        if (meta->saTotalTaskNum == 0) {
            return !sections && !fd && meta->metadataUsedSize == fixedWords && meta->fdActiveCoreNum == 0 &&
                   meta->combineTaskNum == 0 && meta->fdPartialTaskNum == 0;
        }
        if (!sections || meta->metadataUsedSize == fixedWords || tilingData->kvHeads == 0U ||
            fd != (meta->fdPartialTaskNum > 0) || (!fd && meta->combineTaskNum != 0)) {
            return false;
        }
        if (fd && tilingData->fdStaticEnabled == 0U) {
            return false;
        }
    } else if (!fd) {
        return meta->fdActiveCoreNum == 0 && meta->combineTaskNum == 0 && meta->fdPartialTaskNum == 0;
    }
    constexpr uint32_t coreLimit =
        unified ? GbsaSchedule::GetScheduleProfile(QuantType, 1U, 128U, MaskType, CURRENT_ARCH).maxCores :
                  GbsaMetadata::MAX_FD_ACTIVE_CORE_NUM;
    const int32_t maxPartials = unified ? static_cast<int32_t>(tilingData->fdPartialCapacity) :
                                          static_cast<int32_t>(GbsaMetadata::FD_PARTIAL_SLOTS);
    if (meta->fdActiveCoreNum <= 0 || meta->fdActiveCoreNum > static_cast<int32_t>(coreLimit) ||
        meta->fdActiveCoreNum > static_cast<int32_t>(physicalAicNum) || meta->decodePerCoreTaskNum < (fd ? 1 : 0) ||
        meta->fdTotalFlatTaskNum < (fd ? 1 : 0) || meta->combineTaskNum < 0 ||
        meta->combineTaskNum > static_cast<int32_t>(GbsaMetadata::FD_SCHEDULE_SLOTS) || meta->fdPartialTaskNum < 0 ||
        meta->fdPartialTaskNum > maxPartials ||
        (tilingData->fdStaticEnabled != 0U &&
         meta->fdPartialTaskNum > static_cast<int32_t>(tilingData->fdPartialCapacity))) {
        return false;
    }
    if constexpr (unified) {
        return true;
    }
    // FD block ranges include the implicit residual block, unlike the sparse index storage.
    const int64_t maxBlockNum = static_cast<int64_t>(tilingData->topK) + (tilingData->residualBlockMode == 1U ? 1 : 0);
    for (int32_t core = 0; core < meta->fdActiveCoreNum; ++core) {
        const __gm__ GbsaMetadata::DecodeSchedule& schedule = meta->decodeSchedules[core];
        if (schedule.baseTaskStart < 0 || schedule.baseTaskEnd < schedule.baseTaskStart ||
            schedule.baseTaskEnd > meta->saTotalTaskNum || schedule.firstBlockStart < 0 ||
            schedule.firstBlockStart > maxBlockNum || schedule.lastBlockEnd < 0 ||
            schedule.lastBlockEnd > maxBlockNum) {
            return false;
        }
    }
    int32_t partialEnd = 0;
    for (int32_t i = 0; i < meta->combineTaskNum; ++i) {
        const auto& record = meta->combineSchedules[i];
        if (!ValidateCombineRecord(record, partialEnd, meta->saTotalTaskNum, meta->fdActiveCoreNum,
                                   meta->fdPartialTaskNum)) {
            return false;
        }
        partialEnd += record.partialCount;
    }
    return partialEnd == meta->fdPartialTaskNum;
}

__aicore__ inline bool FindPartialTask(__gm__ const GbsaMetadata::CombineSchedule* records, int32_t tasks,
                                       uint32_t baseTask, uint32_t coreIdx, uint32_t& partialTaskId,
                                       uint32_t& partialCount)
{
    partialTaskId = 0U;
    partialCount = 0U;
    for (int32_t combineIdx = 0; combineIdx < tasks; ++combineIdx) {
        const __gm__ GbsaMetadata::CombineSchedule& combine = records[combineIdx];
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

__aicore__ inline bool FindPartialTask(__gm__ const GbsaMetadata::Metadata* meta, uint32_t baseTask, uint32_t coreIdx,
                                       uint32_t& partialTaskId, uint32_t& partialCount)
{
    return FindPartialTask(meta->combineSchedules, meta->combineTaskNum, baseTask, coreIdx, partialTaskId,
                           partialCount);
}

template <class CuSeqTensor, class SeqUsedTensor>
__aicore__ inline bool DecodeTaskStorage(uint32_t taskIdx, uint32_t kvHeads, uint32_t batch, CuSeqTensor& gCuSeqLengths,
                                         SeqUsedTensor& gSeqUsedQ, bool hasSeqUsedQ, uint32_t& qStorageToken,
                                         uint32_t& qTokenInBatch, uint32_t& batchIdx, uint32_t& kvHeadIdx)
{
    if (kvHeads == 0U) {
        return false;
    }
    const uint32_t qToken = taskIdx / kvHeads;
    kvHeadIdx = taskIdx % kvHeads;
    uint32_t actualPrefix = 0U;
    for (uint32_t batchLoop = 0; batchLoop < batch; ++batchLoop) {
        const uint32_t storageStart = static_cast<uint32_t>(gCuSeqLengths.GetValue(batchLoop));
        const uint32_t storageEnd = static_cast<uint32_t>(gCuSeqLengths.GetValue(batchLoop + 1U));
        const uint32_t storageLen = storageEnd - storageStart;
        const uint32_t actualLen = hasSeqUsedQ ? static_cast<uint32_t>(gSeqUsedQ.GetValue(batchLoop)) : storageLen;
        if (qToken < actualPrefix + actualLen) {
            batchIdx = batchLoop;
            qTokenInBatch = qToken - actualPrefix;
            qStorageToken = storageStart + qTokenInBatch;
            return true;
        }
        actualPrefix += actualLen;
    }
    return false;
}

} // namespace GbsaFd

#endif // GENERIC_BLOCK_SPARSE_ATTENTION_FD_UTILS_H
