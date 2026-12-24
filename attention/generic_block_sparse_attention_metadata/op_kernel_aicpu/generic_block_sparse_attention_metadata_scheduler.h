/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GENERIC_BLOCK_SPARSE_ATTENTION_METADATA_SCHEDULER_H
#define GENERIC_BLOCK_SPARSE_ATTENTION_METADATA_SCHEDULER_H

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <utility>
#include <vector>

#include "../generic_block_sparse_attention_metadata_tiling.h"
#include "gbsa_schedule_policy.h"
#include "../../generic_block_sparse_attention/op_kernel/arch92/gbsa_layout_utils_arch92.hpp"

namespace aicpu {
namespace generic_block_sparse_attention_metadata {

constexpr int64_t GBSA_QUANT_TYPE_A4C4 = GbsaSchedule::QUANT_A4C4;
constexpr int64_t GBSA_QUANT_TYPE_MXFP8 = GbsaSchedule::QUANT_MXFP8;

inline bool IsPhysicalCoreCountValid(int64_t cores, bool unified, int64_t quantType, GbsaSchedule::ScheduleArch arch)
{
    // Legacy scheduling only caps the serialized FD table, not the platform core count.
    const int64_t limit = unified ? GbsaSchedule::UnifiedMaxCores(quantType, arch) : INT32_MAX;
    return cores > 0 && cores <= limit;
}

enum class BSAScheduleStatus : uint32_t {
    BSA_SUCCESS = 0U,
    BSA_INVALID_PARAM = 1U,
    BSA_OVERFLOW = 2U,
    BSA_METADATA_TOO_SMALL = 3U,
    BSA_SCHEDULE_TOO_LARGE = 4U,
};

using RangeWork = std::function<void(int64_t, int64_t)>;
using ParallelForFn = std::function<bool(int64_t, int64_t, const RangeWork&)>;

// Both passes write disjoint slots by index. A failed synchronous dispatch can be replayed serially.
inline void RunParallelFor(const ParallelForFn& parallelFor, int64_t total, int64_t grain, const RangeWork& work)
{
    if (total > grain && parallelFor && parallelFor(total, grain, work)) {
        return;
    }
    work(0, total);
}

struct ScheduleInput {
    int64_t batchSize = 0;
    int64_t numQHeads = 0;
    int64_t numKvHeads = 0;
    int64_t maxQSeqLen = 0; // Optional Q-unit bound for pre-grouped input.
    int64_t headDim = 0;
    int64_t blockShapeX = 1;
    int64_t blockShapeY = 0;
    int64_t blockIndexStride = 0;
    int64_t qBlockStorageNum = 0;
    int64_t isPackedGQA = 1;
    int64_t residualBlockMode = 0;
    int64_t isConsistentTopk = 0;
    int64_t maskType = 1;
    int64_t quantType = 0;
    int64_t softmaxPrecision = 0;
    GbsaSchedule::ScheduleArch arch = GbsaSchedule::ScheduleArch::LEGACY;
    int64_t aicCoreNum = 0;
    size_t metadataCapacity = GbsaMetadata::METADATA_TOTAL_SIZE; // Output tensor elements.
    std::vector<int64_t> qSeqLens;  // Effective tokens for Regular, packed groups for Union.
    std::vector<int64_t> kvSeqLens; // Full effective KV lengths for unified whole-head grouping.
    // qUnit-major, sparseHead-minor logical order.
    bool isTnd = false;
    std::vector<int64_t> validBlockNums;
    const int32_t* sparseBlockIdx = nullptr;
    // Regular may have padded sparse storage. Union indexes the packed logical prefix directly.
    std::vector<int64_t> qStorageBlockStarts;
    // Static single-batch Q capacity shared with Host tiling (TND: totalQTokens, batched: qSeqCapacity).
    int64_t maxSingleBatchQ = 0;
    ParallelForFn parallelFor;
};

struct DecodeSchedule {
    int64_t baseTaskStart = 0;
    int64_t baseTaskEnd = 0;
    int64_t firstBlockStart = 0;
    int64_t lastBlockEnd = 0;
};

struct CombineSchedule {
    int64_t baseTask = 0;
    int64_t firstCore = 0;
    int64_t partialStart = 0;
    int64_t partialCount = 0;
};

struct ScheduleResult {
    int64_t saUsedCoreNum = 0;
    int64_t saTotalTaskNum = 0;
    int64_t totalQTokenNum = 0;
    int64_t sparseHeadNum = 0;
    int64_t groupSize = 0;
    bool isArch92 = false;
    int64_t fdActiveCoreNum = 0;
    int64_t decodePerCoreTaskNum = 0;
    int64_t combineTaskNum = 0;
    int64_t fdScheduleFlags = 0;
    int64_t fdTotalFlatTaskNum = 0;
    int64_t fdPartialTaskNum = 0;
    int64_t configSignature = 0;
    bool hasPackedCountRange = false;
    bool unified = false;
    int64_t minSparseCount = 0;
    int64_t maxSparseCount = 0;
    int64_t maxPartialCapacity = GbsaMetadata::FD_PARTIAL_SLOTS;
    std::vector<int64_t> qLogicalStarts;
    std::vector<int64_t> blockPrefix;
    std::vector<int32_t> sectionData;
    std::array<DecodeSchedule, GbsaMetadata::ARCH92_MAX_DECODE_CORES> decodeSchedules{};
    std::array<CombineSchedule, GbsaMetadata::FD_SCHEDULE_SLOTS> combineSchedules{};
};

struct TaskInfo {
    int64_t qUnit = 0;
    int64_t sparseHeadIdx = 0;
    int64_t batchIdx = 0;
    int64_t qTokenInBatch = 0;
    int64_t kvHeadIdx = 0;
    int64_t qHeadStart = 0;
    int64_t qHeadCount = 0;
};

inline BSAScheduleStatus BuildSchedule(const ScheduleInput& input, ScheduleResult& result);
inline BSAScheduleStatus DecodeTask(const ScheduleInput& input, const ScheduleResult& result, int64_t taskIdx,
                                    TaskInfo& taskInfo);
inline BSAScheduleStatus EncodeMetadata(const ScheduleResult& result,
                                        optiling::generic_block_sparse_attention_metadata::MetadataType* metadata,
                                        size_t metadataElementNum);

namespace {

using optiling::generic_block_sparse_attention_metadata::MetadataType;

constexpr uint64_t FD_COST_M16 = 125U;
constexpr uint64_t FD_COST_N = 740U;
constexpr uint64_t FD_COST_M16_N = 35U;
constexpr uint64_t FD_LAUNCH_COST = 278U;

inline uint32_t HashConfigValue(uint32_t hash, uint32_t value)
{
    constexpr uint32_t FNV_PRIME = 16777619U;
    for (uint32_t shift = 0; shift < 32U; shift += 8U) {
        hash ^= (value >> shift) & 0xFFU;
        hash *= FNV_PRIME;
    }
    return hash;
}

inline uint32_t CalculateConfigSignature(const ScheduleInput& input)
{
    uint32_t hash = 2166136261U;
    hash = HashConfigValue(hash, static_cast<uint32_t>(input.batchSize));
    hash = HashConfigValue(hash, static_cast<uint32_t>(input.numQHeads));
    hash = HashConfigValue(hash, static_cast<uint32_t>(input.numKvHeads));
    hash = HashConfigValue(hash, static_cast<uint32_t>(input.headDim));
    hash = HashConfigValue(hash, static_cast<uint32_t>(input.blockShapeX));
    hash = HashConfigValue(hash, static_cast<uint32_t>(input.blockShapeY));
    hash = HashConfigValue(hash, static_cast<uint32_t>(input.blockIndexStride));
    hash = HashConfigValue(hash, static_cast<uint32_t>(input.qBlockStorageNum));
    hash = HashConfigValue(hash, static_cast<uint32_t>(input.isPackedGQA));
    // residual_block_mode / is_consistent_topk do not change the schedule itself, but they must
    // participate in the signature so the main op rejects metadata generated with other settings.
    hash = HashConfigValue(hash, static_cast<uint32_t>(input.residualBlockMode));
    hash = HashConfigValue(hash, static_cast<uint32_t>(input.isConsistentTopk));
    // Keep legacy causal metadata compatible; tag non-causal metadata separately.
    if (input.maskType == 0 || input.maskType == 3) {
        hash = HashConfigValue(hash, 0U);
    }
    // Keep legacy signatures stable and tag each unified scheduling mode.
    if (GbsaSchedule::UsesUnifiedSections(input.quantType, input.maskType, input.arch)) {
        hash = HashConfigValue(hash, static_cast<uint32_t>(input.quantType));
        hash = HashConfigValue(hash, GbsaMetadata::UNIFIED_SECTION_REVISION);
    }
    return hash;
}

inline bool AddOverflow(int64_t lhs, int64_t rhs, int64_t& result)
{
    if (lhs < 0 || rhs < 0 || lhs > std::numeric_limits<int64_t>::max() - rhs) {
        return true;
    }
    result = lhs + rhs;
    return false;
}

inline bool MulOverflow(int64_t lhs, int64_t rhs, int64_t& result)
{
    if (lhs < 0 || rhs < 0 || (lhs != 0 && rhs > std::numeric_limits<int64_t>::max() / lhs)) {
        return true;
    }
    result = lhs * rhs;
    return false;
}

inline bool AddOverflow(uint64_t lhs, uint64_t rhs, uint64_t& result)
{
    if (lhs > std::numeric_limits<uint64_t>::max() - rhs) {
        return true;
    }
    result = lhs + rhs;
    return false;
}

inline bool MulOverflow(uint64_t lhs, uint64_t rhs, uint64_t& result)
{
    if (lhs != 0U && rhs > std::numeric_limits<uint64_t>::max() / lhs) {
        return true;
    }
    result = lhs * rhs;
    return false;
}

inline bool FitsMetadataType(int64_t value)
{
    return value >= static_cast<int64_t>(std::numeric_limits<MetadataType>::min()) &&
           value <= static_cast<int64_t>(std::numeric_limits<MetadataType>::max());
}

inline int64_t CeilDiv(int64_t lhs, int64_t rhs)
{
    return lhs == 0 ? 0 : (lhs - 1) / rhs + 1;
}

inline uint32_t CalcFdBestCore(uint64_t totalCost, uint64_t launchCost, uint32_t maxCore)
{
    if (totalCost == 0U || launchCost == 0U || maxCore == 0U) {
        return 0U;
    }
    const double ratio = static_cast<double>(totalCost) / static_cast<double>(launchCost);
    const double root = (std::sqrt(1.0 + 4.0 * ratio) - 1.0) / 2.0;
    const uint32_t bestCore = static_cast<uint32_t>(std::ceil(root));
    return std::max(1U, std::min(bestCore, maxCore));
}

inline BSAScheduleStatus AccumulateFdCost(int64_t m16, int64_t validBlockNum, uint64_t& totalCost,
                                          uint64_t& totalValidBlockNum)
{
    uint64_t mCost = 0U;
    uint64_t nCost = 0U;
    uint64_t mn = 0U;
    uint64_t mnCost = 0U;
    uint64_t taskCost = 0U;
    if (MulOverflow(FD_COST_M16, static_cast<uint64_t>(m16), mCost) ||
        MulOverflow(FD_COST_N, static_cast<uint64_t>(validBlockNum), nCost) ||
        MulOverflow(static_cast<uint64_t>(m16), static_cast<uint64_t>(validBlockNum), mn) ||
        MulOverflow(FD_COST_M16_N, mn, mnCost) || AddOverflow(mCost, nCost, taskCost) ||
        AddOverflow(taskCost, mnCost, taskCost) || AddOverflow(totalCost, taskCost, totalCost) ||
        AddOverflow(totalValidBlockNum, static_cast<uint64_t>(validBlockNum), totalValidBlockNum)) {
        return BSAScheduleStatus::BSA_OVERFLOW;
    }
    return BSAScheduleStatus::BSA_SUCCESS;
}

inline bool IsUnionQuantTypeSupported(int64_t quantType)
{
    return quantType == 0 || quantType == 5;
}

inline bool IsScheduleInputValid(const ScheduleInput& input)
{
    using namespace optiling::generic_block_sparse_attention_metadata;
    // Regular modes keep X=1. Union (maskType=3) feeds the runtime union size so
    // CalculateConfigSignature stays aligned with the attention kernel's tiling->blockShapeX.
    // qSeqLens are already converted to group counts before BuildSchedule for Union.
    const bool blockShapeXOk = input.maskType == 3 ? IsSupportedUnionSize(input.blockShapeX) : input.blockShapeX == 1;
    if (!blockShapeXOk || input.numQHeads <= 0 || input.numKvHeads <= 0) {
        return false;
    }
    const bool unified = GbsaSchedule::UsesUnifiedSections(input.quantType, input.maskType, input.arch);
    if (unified) {
        const auto maxGroup =
            GbsaSchedule::UnifiedMaxGroupSize(input.quantType, static_cast<uint32_t>(input.blockShapeX));
        if (input.numQHeads % input.numKvHeads != 0 || input.numQHeads / input.numKvHeads > maxGroup) {
            return false;
        }
    }
    return input.batchSize >= 0 && input.headDim > 0 && input.blockShapeY > 0 && input.blockIndexStride > 0 &&
           input.qBlockStorageNum > 0 && (input.isPackedGQA == 0 || input.isPackedGQA == 1) &&
           (input.residualBlockMode == 0 || input.residualBlockMode == 1) &&
           (input.maskType == 0 || input.maskType == 1 || input.maskType == 3) &&
           (input.maskType != 3 || IsUnionQuantTypeSupported(input.quantType)) &&
           IsPhysicalCoreCountValid(input.aicCoreNum, unified, input.quantType, input.arch) &&
           input.qSeqLens.size() == static_cast<size_t>(input.batchSize);
}

inline BSAScheduleStatus BuildSaTaskInfo(const ScheduleInput& input, ScheduleResult& result)
{
    result = {};
    if (!IsScheduleInputValid(input)) {
        return BSAScheduleStatus::BSA_INVALID_PARAM;
    }
    result.groupSize = input.numQHeads / input.numKvHeads;
    result.sparseHeadNum = input.isPackedGQA == 1 ? input.numKvHeads : input.numQHeads;
    result.qLogicalStarts.resize(static_cast<size_t>(input.batchSize) + 1U, 0);

    int64_t totalQTokenNum = 0;
    for (int64_t batchIdx = 0; batchIdx < input.batchSize; ++batchIdx) {
        const int64_t qSeqLen = input.qSeqLens[static_cast<size_t>(batchIdx)];
        if (qSeqLen < 0 || (input.maxQSeqLen > 0 && qSeqLen > input.maxQSeqLen)) {
            return BSAScheduleStatus::BSA_INVALID_PARAM;
        }
        result.qLogicalStarts[static_cast<size_t>(batchIdx)] = totalQTokenNum;
        if (AddOverflow(totalQTokenNum, qSeqLen, totalQTokenNum) || !FitsMetadataType(totalQTokenNum)) {
            return BSAScheduleStatus::BSA_OVERFLOW;
        }
    }
    result.qLogicalStarts[static_cast<size_t>(input.batchSize)] = totalQTokenNum;
    result.totalQTokenNum = totalQTokenNum;
    if (MulOverflow(totalQTokenNum, result.sparseHeadNum, result.saTotalTaskNum) ||
        !FitsMetadataType(result.saTotalTaskNum)) {
        return BSAScheduleStatus::BSA_OVERFLOW;
    }
    if (input.maskType == GbsaSchedule::MASK_UNION &&
        (totalQTokenNum == 0 || totalQTokenNum > input.qBlockStorageNum)) {
        return BSAScheduleStatus::BSA_INVALID_PARAM;
    }
    result.saUsedCoreNum = std::min(result.saTotalTaskNum, input.aicCoreNum);
    return BSAScheduleStatus::BSA_SUCCESS;
}

inline BSAScheduleStatus BuildBlockPrefix(const ScheduleInput& input, ScheduleResult& result, uint64_t& totalCost,
                                          uint64_t& totalValidBlockNum)
{
    result.blockPrefix.resize(static_cast<size_t>(result.saTotalTaskNum) + 1U, 0);
    const int64_t qHeadCount = input.isPackedGQA == 1 ? result.groupSize : 1;
    const int64_t m16 = CeilDiv(qHeadCount, 16);
    for (int64_t task = 0; task < result.saTotalTaskNum; ++task) {
        const int64_t validBlockNum = input.validBlockNums[static_cast<size_t>(task)];
        const int64_t maxValidBlockNum = input.blockIndexStride + (input.residualBlockMode == 1 ? 1 : 0);
        if (validBlockNum < 0 || validBlockNum > maxValidBlockNum) {
            return BSAScheduleStatus::BSA_INVALID_PARAM;
        }
        // Keep empty tasks in the flat FD range so the kernel writes zero O and empty LSE.
        // This is only a scheduling slot; the actual sparse block count stays zero.
        const int64_t scheduledBlocks = validBlockNum > 0 ? validBlockNum : 1;
        int64_t prefix = 0;
        if (AddOverflow(result.blockPrefix[static_cast<size_t>(task)], scheduledBlocks, prefix) ||
            !FitsMetadataType(prefix)) {
            return BSAScheduleStatus::BSA_OVERFLOW;
        }
        result.blockPrefix[static_cast<size_t>(task) + 1U] = prefix;
        if (validBlockNum > 0) {
            const BSAScheduleStatus status = AccumulateFdCost(m16, validBlockNum, totalCost, totalValidBlockNum);
            if (status != BSAScheduleStatus::BSA_SUCCESS) {
                return status;
            }
        }
    }
    return BSAScheduleStatus::BSA_SUCCESS;
}

inline bool ShouldBuildDecodeSchedule(const ScheduleInput& input, const ScheduleResult& result, uint64_t totalCost,
                                      uint64_t totalValidBlockNum)
{
    const int64_t totalSplitTaskNum = result.blockPrefix.back();
    // Decode scheduling partitions sparse-list block ranges. The kernel resolves each range with the runtime
    // blockShapeY, so the schedule is independent of the sparse block's token width.
    const bool fdShapeSupported =
        input.headDim > 0 && input.headDim <= 512 && input.blockIndexStride >= 12 && result.groupSize > 0 &&
        result.groupSize <= 128 && result.saTotalTaskNum > 0 &&
        static_cast<uint64_t>(result.saTotalTaskNum) * 10U < static_cast<uint64_t>(input.aicCoreNum) * 3U;
    if (input.maskType == 3 || !fdShapeSupported || totalSplitTaskNum <= result.saUsedCoreNum || totalCost == 0U ||
        totalValidBlockNum == 0U) {
        return false;
    }
    return true;
}

inline BSAScheduleStatus BuildDecodeCoreSchedules(ScheduleResult& result, int64_t totalSplitTaskNum)
{
    for (int64_t coreIdx = 0; coreIdx < result.fdActiveCoreNum; ++coreIdx) {
        auto& schedule = result.decodeSchedules[static_cast<size_t>(coreIdx)];
        const int64_t flatStart = std::min(coreIdx * result.decodePerCoreTaskNum, totalSplitTaskNum);
        const int64_t flatEnd = std::min(flatStart + result.decodePerCoreTaskNum, totalSplitTaskNum);
        if (flatStart == flatEnd) {
            continue;
        }
        const auto firstIt = std::upper_bound(result.blockPrefix.begin(), result.blockPrefix.end(), flatStart);
        const auto lastIt = std::upper_bound(result.blockPrefix.begin(), result.blockPrefix.end(), flatEnd - 1);
        if (firstIt == result.blockPrefix.begin() || lastIt == result.blockPrefix.begin()) {
            return BSAScheduleStatus::BSA_INVALID_PARAM;
        }
        const int64_t firstTask = static_cast<int64_t>(firstIt - result.blockPrefix.begin()) - 1;
        const int64_t lastTask = static_cast<int64_t>(lastIt - result.blockPrefix.begin()) - 1;
        schedule.baseTaskStart = firstTask;
        schedule.baseTaskEnd = lastTask + 1;
        schedule.firstBlockStart = flatStart - result.blockPrefix[static_cast<size_t>(firstTask)];
        schedule.lastBlockEnd = flatEnd - result.blockPrefix[static_cast<size_t>(lastTask)];
    }
    return BSAScheduleStatus::BSA_SUCCESS;
}

inline BSAScheduleStatus BuildCombineSchedules(ScheduleResult& result)
{
    using namespace optiling::generic_block_sparse_attention_metadata;
    int64_t partialTaskNum = 0;
    for (int64_t task = 0; task < result.saTotalTaskNum; ++task) {
        const int64_t taskStart = result.blockPrefix[static_cast<size_t>(task)];
        const int64_t taskEnd = result.blockPrefix[static_cast<size_t>(task) + 1U];
        if (taskStart == taskEnd) {
            continue;
        }
        const int64_t firstCore = taskStart / result.decodePerCoreTaskNum;
        const int64_t lastCore = (taskEnd - 1) / result.decodePerCoreTaskNum;
        const int64_t partialCount = lastCore - firstCore + 1;
        if (partialCount <= 1) {
            continue;
        }
        if (partialCount > result.fdActiveCoreNum ||
            partialCount >
                static_cast<int64_t>(result.isArch92 ? ARCH92_MAX_DECODE_CORES : MAX_FD_PARTIAL_PER_BASE_TASK) ||
            firstCore < 0 || firstCore + partialCount > result.fdActiveCoreNum) {
            return BSAScheduleStatus::BSA_SCHEDULE_TOO_LARGE;
        }
        if (result.combineTaskNum >= (result.isArch92 ? ARCH92_MAX_COMBINE_TASKS : FD_SCHEDULE_SLOTS)) {
            return BSAScheduleStatus::BSA_SCHEDULE_TOO_LARGE;
        }
        auto& combine = result.combineSchedules[static_cast<size_t>(result.combineTaskNum++)];
        combine.baseTask = task;
        combine.firstCore = firstCore;
        combine.partialStart = partialTaskNum;
        combine.partialCount = partialCount;
        if (AddOverflow(partialTaskNum, partialCount, partialTaskNum) || !FitsMetadataType(partialTaskNum)) {
            return BSAScheduleStatus::BSA_OVERFLOW;
        }
    }
    result.fdPartialTaskNum = partialTaskNum;
    return BSAScheduleStatus::BSA_SUCCESS;
}

} // namespace

// Core ranges use [batch, KV head, Q unit] order. Combine and output IDs retain
// [logical Q unit, KV head] order, including batches with padded Q storage.
inline int64_t UnifiedBaseTask(const ScheduleResult& result, int64_t row)
{
    const auto& starts = result.qLogicalStarts;
    const auto next = std::upper_bound(starts.begin(), starts.end(), row / result.sparseHeadNum);
    const int64_t first = *(next - 1) * result.sparseHeadNum;
    const int64_t length = *next - *(next - 1);
    const int64_t local = row - first;
    return first + (local % length) * result.sparseHeadNum + local / length;
}

struct UnifiedHybridHeadMeta {
    int64_t batch = 0;
    int64_t kvHead = 0;
    int64_t kvSeqLen = 0;
    int64_t rowStart = 0;
    int64_t rowEnd = 0;
    int64_t tileStart = 0;
    int64_t tileEnd = 0;
    int64_t equalTilesFrom = 0;
    Policy::L1SplitParams l1;
    int64_t qStart = 0;
    int64_t batchQSeqLen = 0;
    int64_t effectiveKvLen = 0;
    bool isStripe = false;
};

inline uint32_t ResolveUnifiedMaxPartialSlots(const GbsaSchedule::PathScheduleProfile& profile,
                                              const ScheduleInput& input, uint32_t groupSize, uint64_t maxSingleBatchKv)
{
    const uint64_t unit = profile.qUnitTokens > 0U ? static_cast<uint64_t>(profile.qUnitTokens) : 1ULL;
    const uint64_t maxSingleBatchQ = input.maxSingleBatchQ > 0 ?
                                         static_cast<uint64_t>(input.maxSingleBatchQ) :
                                         (input.maxQSeqLen > 0 ? static_cast<uint64_t>(input.maxQSeqLen) :
                                                                 static_cast<uint64_t>(input.qBlockStorageNum)) *
                                             unit;
    return GbsaMetadata::CalcPartialCapacity(
        profile, maxSingleBatchQ, maxSingleBatchKv, groupSize, static_cast<uint32_t>(input.headDim),
        static_cast<uint32_t>(input.aicCoreNum), static_cast<uint32_t>(input.blockShapeY));
}

struct UnifiedL1SamplePlan {
    const int64_t* counts;  // Logical [qLocal, kvHead], already clipped to visible KV.
    const int32_t* indices; // Physical [kvHead, storageQ, topK].
    UnifiedHybridHeadMeta head;
    int64_t stride;
    int64_t buckets;
    int64_t taskStart;
    size_t blockOffset;
    size_t s2Offset; // Offset in the compact L2 records preceding this L1 head.
};

inline UnifiedL1SamplePlan MakeUnifiedL1SamplePlan(const ScheduleInput& input, const ScheduleResult& result,
                                                   const UnifiedHybridHeadMeta& head, int64_t taskStart,
                                                   size_t blockOffset, size_t s2Offset)
{
    const int64_t targetSamples = head.isStripe ? 128 : 256;
    constexpr int64_t maxStride = 16;
    const int64_t rows = head.rowEnd - head.rowStart;
    const int64_t stride = std::clamp<int64_t>(rows / targetSamples, 1, maxStride);
    const int64_t logical = result.qLogicalStarts[head.batch] + head.qStart;
    const int64_t storage = (input.qStorageBlockStarts.empty() ? result.qLogicalStarts[head.batch] :
                                                                 input.qStorageBlockStarts[head.batch]) +
                            head.qStart;
    return {input.validBlockNums.data() + logical * input.numKvHeads + head.kvHead,
            input.sparseBlockIdx + (head.kvHead * input.qBlockStorageNum + storage) * input.blockIndexStride,
            head,
            stride,
            CeilDiv(rows, stride),
            taskStart,
            blockOffset,
            s2Offset};
}

inline uint32_t UnifiedBlockBoundary(const int32_t* row, uint32_t pos, uint32_t count, int32_t end)
{
    if (pos == count || row[pos] >= end) {
        return pos;
    }
    if (row[count - 1U] < end) {
        return count;
    }
    return static_cast<uint32_t>(std::lower_bound(row + pos + 1U, row + count, end) - row);
}

// Each caller supplies zeroed output. The implicit tail belongs to its logical chunk even with no explicit IDs.
inline void CountUnifiedRowChunks(const ScheduleInput& input, const UnifiedL1SamplePlan& plan, int64_t q,
                                  uint32_t firstChunk, uint32_t endChunk, uint32_t* blocks, size_t pitch)
{
    const auto& head = plan.head;
    const int64_t batchRows = head.batchQSeqLen;
    const int64_t visible = input.maskType == 1 ? head.kvSeqLen - batchRows + (head.qStart + q) + 1 : head.kvSeqLen;
    if (visible <= 0 || (input.maskType == 1 && head.kvSeqLen < batchRows)) {
        return;
    }
    const bool residual = input.residualBlockMode == 1 && visible % input.blockShapeY != 0;
    const int64_t tail = visible / input.blockShapeY;
    const uint32_t count = static_cast<uint32_t>(std::max<int64_t>(0, plan.counts[q * input.numKvHeads] - residual));
    const int32_t* row = plan.indices + q * input.blockIndexStride;
    const int64_t begin = static_cast<int64_t>(firstChunk) * head.l1.splitLen;
    if (visible <= begin * input.blockShapeY) {
        return;
    }
    uint32_t pos = firstChunk == 0U ? 0U : UnifiedBlockBoundary(row, 0U, count, static_cast<int32_t>(begin));
    for (uint32_t s = firstChunk; s < endChunk; ++s) {
        const int64_t gBegin = static_cast<int64_t>(s) * head.l1.splitLen;
        if (visible <= gBegin * input.blockShapeY) {
            break;
        }
        const int64_t gEnd = std::min<int64_t>(gBegin + head.l1.splitLen, head.l1.fullBlocks);
        const uint32_t next =
            s + 1U == head.l1.splitNum ? count : UnifiedBlockBoundary(row, pos, count, static_cast<int32_t>(gEnd));
        blocks[(s - firstChunk) * pitch] = next - pos + (residual && tail >= gBegin && tail < gEnd);
        pos = next;
    }
}

inline void SampleUnifiedL1Head(const ScheduleInput& input, const UnifiedL1SamplePlan& plan, int64_t begin, int64_t end,
                                uint32_t* blocks)
{
    const int64_t rows = plan.head.rowEnd - plan.head.rowStart;
    for (int64_t b = begin; b < end; ++b) {
        const int64_t first = b * plan.stride;
        const int64_t q = first + std::min(plan.stride, rows - first) / 2;
        if (b + 1 < end) {
            const int64_t next = first + plan.stride;
            const int64_t nextQ = next + std::min(plan.stride, rows - next) / 2;
            __builtin_prefetch(plan.indices + nextQ * input.blockIndexStride, 0, 0);
        }
        CountUnifiedRowChunks(input, plan, q, 0U, plan.head.l1.splitNum, blocks + b, plan.buckets);
    }
}

struct UnifiedL1CutScratch {
    std::vector<int32_t> nonzeroRows;
    std::vector<uint64_t> prefix; // Selected blocks, including bucket width; prefix[0] == 0.
};

inline void EmitUnifiedL1HeadSections(const GbsaSchedule::PathScheduleProfile& profile, const ScheduleInput& input,
                                      const UnifiedL1SamplePlan& plan, const uint32_t* blocks,
                                      UnifiedL1CutScratch& scratch, std::vector<int32_t>& data,
                                      std::array<int64_t, GbsaMetadata::UNIFIED_MAX_DECODE_CORES>& coreBlocks,
                                      int32_t& peakCores, int32_t& peakPartials)
{
    using namespace GbsaMetadata;
    const auto& head = plan.head;
    const int64_t rows = head.rowEnd - head.rowStart;
    const uint32_t maxCores = static_cast<uint32_t>(input.aicCoreNum);
    const uint32_t tile = profile.kvTileTokens;
    const uint64_t baseTol = tile / 2U;
    auto& nonzero = scratch.nonzeroRows;
    auto& prefix = scratch.prefix;
    const auto append = [&](int64_t row, uint64_t weight) {
        if (weight != 0U) {
            nonzero.push_back(static_cast<int32_t>(head.rowStart + row));
            prefix.push_back(prefix.back() + weight);
        }
    };
    for (uint32_t s = 0U; s < head.l1.splitNum; ++s) {
        nonzero.clear();
        prefix.assign(1, 0);
        const uint32_t* sample = blocks + s * plan.buckets;
        uint32_t minBlocks = sample[0], maxBlocks = sample[0];
        for (int64_t b = 0; b < plan.buckets; ++b) {
            const int64_t row = b * plan.stride;
            append(row, static_cast<uint64_t>(sample[b]) * std::min(plan.stride, rows - row));
            minBlocks = std::min(minBlocks, sample[b]);
            maxBlocks = std::max(maxBlocks, sample[b]);
        }
        const bool sparseFallback = plan.stride > 1 && nonzero.size() < 2U * maxCores;
        if (sparseFallback) {
            // Rare rows may all fall between the sampled midpoints. Recover their exact owners for this chunk only.
            nonzero.clear();
            prefix.resize(1);
            for (int64_t q = 0; q < rows; ++q) {
                uint32_t exact = 0U;
                CountUnifiedRowChunks(input, plan, q, s, s + 1U, &exact, 1U);
                append(q, exact);
            }
        }
        const uint32_t n = static_cast<uint32_t>(nonzero.size());
        const uint32_t cores = n == 0U ? std::min<uint32_t>(rows, maxCores) : std::min(n, maxCores);
        // At a dense chunk boundary a sampled row can differ by one sparse block but cost the same
        // number of compute tiles. Avoid moving an entire Q row between cores for that sampling noise.
        const uint32_t tileBlocks = std::max<uint32_t>(1U, tile / static_cast<uint32_t>(input.blockShapeY));
        const bool equalTileRows = plan.stride > 1 && !sparseFallback && minBlocks >= tileBlocks &&
                                   maxBlocks == minBlocks + 1U &&
                                   CeilDiv(minBlocks, tileBlocks) == CeilDiv(maxBlocks, tileBlocks);
        const int64_t gBegin = static_cast<int64_t>(s) * head.l1.splitLen;
        data.insert(data.end(), {LEVEL_L1, static_cast<int32_t>(head.rowStart), static_cast<int32_t>(head.rowEnd),
                                 static_cast<int32_t>(cores), static_cast<int32_t>(gBegin),
                                 static_cast<int32_t>(std::min<int64_t>(gBegin + head.l1.splitLen, head.l1.fullBlocks)),
                                 static_cast<int32_t>(s), static_cast<int32_t>(head.l1.splitNum),
                                 static_cast<int32_t>(head.batch), static_cast<int32_t>(head.kvHead)});
        const uint64_t tokens = prefix.back() * input.blockShapeY;
        const uint64_t tol = std::min(baseTol, tokens / (2U * cores));
        uint32_t prev = 0U;
        uint64_t previousBlocks = 0U;
        for (uint32_t c = 1U; c < cores; ++c) {
            if (n == 0U) {
                data.push_back(static_cast<int32_t>(head.rowStart + UniformHeadSectionBoundary(rows, cores, c)));
                continue;
            }
            uint64_t limit = (tokens * c / cores + tol) / input.blockShapeY;
            if (equalTileRows) {
                const uint32_t row = UniformHeadSectionBoundary(rows, cores, c);
                const int64_t bucket = row / plan.stride;
                limit = prefix[bucket] + (row % plan.stride) * sample[bucket];
            }
            uint32_t cut = c;
            if (n > cores) {
                const uint32_t fit =
                    static_cast<uint32_t>(std::upper_bound(prefix.begin(), prefix.end(), limit) - prefix.begin() - 1);
                cut = std::clamp(fit, prev + 1U, n - (cores - c));
            }
            int32_t cutRow = nonzero[cut];
            uint64_t cutBlocks = prefix[cut];
            if (plan.stride > 1 && !sparseFallback && limit > cutBlocks) {
                // The estimated cost is per row. Rounding every cut down to a bucket boundary
                // can shift a whole bucket onto the slowest core, even for almost uniform work.
                const int64_t local = cutRow - head.rowStart;
                const uint32_t weight = sample[local / plan.stride];
                const uint64_t width = std::min(plan.stride, rows - local);
                const uint64_t extra = std::min(width - 1U, (limit - cutBlocks) / weight);
                cutRow += static_cast<int32_t>(extra);
                cutBlocks += extra * weight;
            }
            data.push_back(cutRow);
            coreBlocks[c - 1U] += cutBlocks - previousBlocks;
            previousBlocks = cutBlocks;
            prev = cut;
        }
        coreBlocks[cores - 1U] += prefix.back() - previousBlocks;
        peakCores = std::max(peakCores, static_cast<int32_t>(cores));
    }
    peakPartials = std::max(peakPartials, static_cast<int32_t>(rows));
}

inline int64_t NextWholeRowCut(const std::vector<int64_t>& tilePrefix, int64_t cur, int64_t rowEnd, int64_t maxLoad,
                               int64_t rowFixedQuarterTiles = 0)
{
    if (rowFixedQuarterTiles <= 0) {
        const int64_t limitTile = tilePrefix[cur] + maxLoad;
        auto it = std::upper_bound(tilePrefix.begin() + cur + 1, tilePrefix.begin() + rowEnd + 1, limitTile);
        return static_cast<int64_t>(it - tilePrefix.begin()) - 1;
    }
    const int64_t baseCost = tilePrefix[cur] * 4 + cur * rowFixedQuarterTiles;
    const int64_t limitCost = baseCost + maxLoad;
    int64_t lo = cur + 1;
    int64_t hi = rowEnd + 1;
    while (lo < hi) {
        const int64_t mid = lo + (hi - lo) / 2;
        const int64_t midCost = tilePrefix[mid] * 4 + mid * rowFixedQuarterTiles;
        if (midCost <= limitCost) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return lo - 1;
}

inline bool CanPackWholeRows(const std::vector<int64_t>& tilePrefix, int64_t rowStart, int64_t rowEnd, int32_t cores,
                             int64_t maxLoad, int64_t rowFixedQuarterTiles = 0)
{
    int64_t cur = rowStart;
    for (int32_t c = 0; c < cores && cur < rowEnd; ++c) {
        const int64_t next = NextWholeRowCut(tilePrefix, cur, rowEnd, maxLoad, rowFixedQuarterTiles);
        if (next <= cur) {
            return false;
        }
        cur = next;
    }
    return cur >= rowEnd;
}

inline int64_t FindMinWholeRowLoad(const std::vector<int64_t>& tilePrefix, int64_t rowStart, int64_t rowEnd,
                                   int32_t cores, int64_t lo, int64_t hi, int64_t rowFixedQuarterTiles = 0)
{
    while (lo < hi) {
        const int64_t mid = lo + (hi - lo) / 2;
        if (CanPackWholeRows(tilePrefix, rowStart, rowEnd, cores, mid, rowFixedQuarterTiles)) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    return lo;
}

inline bool EmitUnifiedL2Section(const GbsaSchedule::PathScheduleProfile& profile, const ScheduleInput& input,
                                 const ScheduleResult& result, int64_t rowStart, int64_t rowEnd, int64_t tileStart,
                                 int64_t tileEnd, int64_t equalTilesFrom, const std::vector<int64_t>& tilePrefix,
                                 int64_t blocksPerTile, int64_t uniformBlocks, size_t limit, std::vector<int32_t>& data,
                                 std::array<int64_t, GbsaMetadata::UNIFIED_MAX_DECODE_CORES>& coreBlocks,
                                 int32_t& peakCores, int32_t& peakCombines, int32_t& peakPartials)
{
    using namespace GbsaMetadata;
    const int64_t tiles = tileEnd - tileStart;
    const int64_t rows = rowEnd - rowStart;
    const int32_t cores = tiles == 0 ? 1 : static_cast<int32_t>(std::min(input.aicCoreNum, tiles));
    if (data.size() > limit || HybridS2SectionSize(cores, 0) > limit - data.size()) {
        return false;
    }
    const bool equalTiles = equalTilesFrom <= rowStart;
    const int64_t rowFixedQuarterTiles = profile.l2WholeRowFixedQuarterTiles;
    int32_t activeCores = cores;
    bool useSplit = true;
    int64_t wholeRowMaxLoad = 0;
    if (tiles > 0 && activeCores > 1 && rows > 0) {
        const int64_t splitPeak = CeilDiv(tiles, activeCores);
        const int32_t wholeCores = static_cast<int32_t>(std::min<int64_t>(activeCores, rows));
        const int64_t noSplitLimit = Policy::L2NoSplitMaxLoad(profile, splitPeak);
        if (equalTiles) {
            const int64_t weight = tiles / rows;
            const int64_t wholePeak = CeilDiv(rows, wholeCores) * weight;
            if (wholePeak <= noSplitLimit) {
                useSplit = false;
                activeCores = wholeCores;
            }
        } else if (static_cast<size_t>(rowEnd) < tilePrefix.size() &&
                   CanPackWholeRows(tilePrefix, rowStart, rowEnd, wholeCores, noSplitLimit)) {
            useSplit = false;
            activeCores = wholeCores;
            if (rowFixedQuarterTiles > 0) {
                const int64_t totalCost = tiles * 4 + rows * rowFixedQuarterTiles;
                wholeRowMaxLoad = FindMinWholeRowLoad(tilePrefix, rowStart, rowEnd, activeCores,
                                                      CeilDiv(totalCost, activeCores), totalCost, rowFixedQuarterTiles);
            } else {
                wholeRowMaxLoad =
                    FindMinWholeRowLoad(tilePrefix, rowStart, rowEnd, activeCores, splitPeak, noSplitLimit);
            }
        }
    }
    const auto blockStart = [&](int64_t row) {
        return uniformBlocks >= 0 ? row * uniformBlocks : result.blockPrefix[row];
    };
    std::array<int32_t, UNIFIED_MAX_DECODE_CORES> cutRows{}, offsets{};
    std::array<GbsaMetadata::CombineSchedule, UNIFIED_MAX_DECODE_CORES> combines{};
    int32_t records = 0, partials = 0;
    int64_t row = rowStart, prevBlock = blockStart(row);
    for (int32_t i = 1; i <= activeCores; ++i) {
        int64_t offset = 0;
        if (i == activeCores) {
            row = rowEnd; // The last core also owns any trailing empty rows.
        } else if (useSplit) {
            const int64_t cut = i * (tiles / activeCores) + std::min<int64_t>(i, tiles % activeCores);
            if (equalTiles) {
                const int64_t weight = tiles / rows;
                row = rowStart + cut / weight;
                offset = (cut % weight) * blocksPerTile;
            } else {
                const int64_t target = tileStart + cut;
                while (tilePrefix[row + 1] <= target) {
                    ++row;
                }
                offset = (target - tilePrefix[row]) * blocksPerTile;
            }
            if (offset != 0) {
                const int32_t base = static_cast<int32_t>(UnifiedBaseTask(result, row));
                if (records != 0 && combines[records - 1].baseTask == base) {
                    ++combines[records - 1].partialCount;
                    ++partials;
                } else {
                    combines[records++] = {base, i - 1, partials, 2};
                    partials += 2;
                }
            }
        } else if (equalTiles) {
            row = rowStart + UniformHeadSectionBoundary(rows, activeCores, i);
        } else if (wholeRowMaxLoad > 0 && row < rowEnd) {
            row = NextWholeRowCut(tilePrefix, row, rowEnd, wholeRowMaxLoad, rowFixedQuarterTiles);
        }
        cutRows[i - 1] = static_cast<int32_t>(row);
        offsets[i - 1] = static_cast<int32_t>(offset);
        const int64_t block = blockStart(row) + offset;
        coreBlocks[i - 1] += block - prevBlock;
        prevBlock = block;
        if (!useSplit && row == rowEnd) {
            activeCores = i;
            break;
        }
    }
    if (HybridS2SectionSize(activeCores, records) > limit - data.size()) {
        return false;
    }
    data.insert(data.end(),
                {LEVEL_L2, static_cast<int32_t>(rowStart), static_cast<int32_t>(rowEnd), activeCores, records});
    for (int32_t i = 0; i < activeCores - 1; ++i) {
        data.push_back(cutRows[i]);
        if (records != 0) {
            data.push_back(offsets[i]);
        }
    }
    for (int32_t i = 0; i < records; ++i) {
        const auto& c = combines[i];
        data.insert(data.end(), {c.baseTask, c.firstCore, c.partialStart, c.partialCount});
    }
    peakCores = std::max(peakCores, activeCores);
    peakCombines = std::max(peakCombines, records);
    peakPartials = std::max(peakPartials, partials);
    return true;
}

inline BSAScheduleStatus BuildUnifiedSections(const GbsaSchedule::PathScheduleProfile& profile,
                                              const ScheduleInput& input,
                                              const std::vector<UnifiedHybridHeadMeta>& headMetas,
                                              const std::vector<int64_t>& tilePrefix, int64_t blocksPerTile,
                                              ScheduleResult& result, int64_t uniformBlocks, int64_t totalTiles,
                                              int64_t equalTilesFrom)
{
    using namespace GbsaMetadata;
    const size_t cap = std::min<size_t>(input.metadataCapacity, INT32_MAX);
    if (cap < METADATA_TOTAL_SIZE) {
        return BSAScheduleStatus::BSA_METADATA_TOO_SMALL;
    }
    const size_t limit = cap - METADATA_USED_SIZE;
    const int64_t l2BudgetBytes = static_cast<int64_t>(profile.l2BudgetBytes);
    const int64_t maxSkvInL2Budget = static_cast<int64_t>(GbsaSchedule::MaxSkvInL2Budget(profile));

    std::vector<int32_t> s2Data;
    std::array<int64_t, UNIFIED_MAX_DECODE_CORES> coreBlocks{};
    int32_t peakCores = 0;
    int32_t peakCombines = 0;
    int32_t peakPartials = 0;
    std::vector<UnifiedL1SamplePlan> plans;
    int64_t tasks = 0;
    size_t slots = 0;
    size_t reservedWords = 0;

    size_t idx = 0U;
    const bool singleSection = headMetas.empty();
    while (idx < headMetas.size()) {
        const UnifiedHybridHeadMeta& cur = headMetas[idx];
        if (cur.l1.Enabled()) {
            const size_t perChunkMax = L1SectionSize(static_cast<uint32_t>(input.aicCoreNum));
            const size_t neededWords = static_cast<size_t>(cur.l1.splitNum) * perChunkMax;
            if (neededWords > limit - s2Data.size() - reservedWords) {
                return BSAScheduleStatus::BSA_METADATA_TOO_SMALL;
            }
            plans.push_back(MakeUnifiedL1SamplePlan(input, result, cur, tasks, slots, s2Data.size()));
            tasks += plans.back().buckets;
            slots += plans.back().buckets * cur.l1.splitNum;
            reservedWords += neededWords;
            ++idx;
            continue;
        }

        // L2 run: pack consecutive non-L1, non-stripe heads within profile.l2BudgetBytes, never crossing L1 or stripes.
        const size_t startIdx = idx;
        int64_t sectionBytes = 0;
        while (idx < headMetas.size() && !headMetas[idx].l1.Enabled()) {
            const auto& head = headMetas[idx];
            if (idx > startIdx && (cur.isStripe || head.isStripe)) {
                break;
            }
            const int64_t headBytes = Policy::HeadKvL2Bytes(profile, head.effectiveKvLen, maxSkvInL2Budget);
            if (idx > startIdx && sectionBytes + headBytes > l2BudgetBytes) {
                break;
            }
            sectionBytes += headBytes;
            ++idx;
        }
        const auto& first = headMetas[startIdx];
        const auto& last = headMetas[idx - 1U];
        if (!EmitUnifiedL2Section(profile, input, result, first.rowStart, last.rowEnd, first.tileStart, last.tileEnd,
                                  last.equalTilesFrom, tilePrefix, blocksPerTile, uniformBlocks, limit - reservedWords,
                                  s2Data, coreBlocks, peakCores, peakCombines, peakPartials)) {
            return BSAScheduleStatus::BSA_METADATA_TOO_SMALL;
        }
    }

    if (singleSection) {
        if (!EmitUnifiedL2Section(profile, input, result, 0, result.saTotalTaskNum, 0, totalTiles, equalTilesFrom,
                                  tilePrefix, blocksPerTile, uniformBlocks, limit, s2Data, coreBlocks, peakCores,
                                  peakCombines, peakPartials)) {
            return BSAScheduleStatus::BSA_METADATA_TOO_SMALL;
        }
    }
    if (plans.empty()) {
        result.sectionData.swap(s2Data);
    } else {
        // All heads have final chunk boundaries. Shard their sampling buckets in one dispatch.
        std::vector<uint32_t> samples(slots, 0U);
        RunParallelFor(input.parallelFor, tasks, 64, [&](int64_t first, int64_t end) {
            auto it =
                std::upper_bound(plans.begin(), plans.end(), first,
                                 [](int64_t task, const UnifiedL1SamplePlan& plan) { return task < plan.taskStart; }) -
                1;
            while (first < end) {
                const int64_t stop = std::min(end, it->taskStart + it->buckets);
                SampleUnifiedL1Head(input, *it, first - it->taskStart, stop - it->taskStart,
                                    samples.data() + it->blockOffset);
                first = stop;
                ++it;
            }
        });

        std::vector<int32_t> data;
        data.reserve(s2Data.size() + reservedWords);
        UnifiedL1CutScratch scratch;
        size_t prevS2 = 0;
        for (const auto& plan : plans) {
            data.insert(data.end(), s2Data.begin() + prevS2, s2Data.begin() + plan.s2Offset);
            EmitUnifiedL1HeadSections(profile, input, plan, samples.data() + plan.blockOffset, scratch, data,
                                      coreBlocks, peakCores, peakPartials);
            prevS2 = plan.s2Offset;
        }
        data.insert(data.end(), s2Data.begin() + prevS2, s2Data.end());
        result.sectionData.swap(data);
    }
    result.fdActiveCoreNum = peakCores;
    result.combineTaskNum = peakCombines;
    result.fdPartialTaskNum = peakPartials;
    // Sampling estimates per-core load; the exact total is the upper bound for the INT32 wire hint.
    result.decodePerCoreTaskNum = std::clamp<int64_t>(*std::max_element(coreBlocks.begin(), coreBlocks.end()),
                                                      peakPartials > 0 ? 1 : 0, result.fdTotalFlatTaskNum);
    result.fdScheduleFlags |= MXFP8_HYBRID_SECTIONS;
    if (peakPartials > 0) {
        result.fdScheduleFlags |= FD_SCHEDULE_ENABLED;
    }
    return BSAScheduleStatus::BSA_SUCCESS;
}

struct RawUnifiedHead {
    int64_t batch = 0;
    int64_t kvHead = 0;
    int64_t rowStart = 0;
    int64_t rowEnd = 0;
    int64_t equalTilesFrom = 0;
    bool wantsStripe = false;
};

inline void BuildStripeRanges(int64_t begin, int64_t end, int64_t width, int64_t maxCap,
                              std::vector<std::pair<int64_t, int64_t>>& out)
{
    const int64_t step = std::max<int64_t>(1, std::min(width, maxCap));
    int64_t pos = begin;
    while (pos < end) {
        const int64_t rem = end - pos;
        int64_t next = end;
        if (rem > step && (rem >= step + step / 2 || rem > maxCap)) {
            next = pos + step;
        }
        out.emplace_back(pos, next);
        pos = next;
    }
}

inline void ExpandUnifiedHeads(const GbsaSchedule::PathScheduleProfile& profile, const ScheduleInput& input,
                               const ScheduleResult& result, const std::vector<RawUnifiedHead>& rawHeads,
                               const std::vector<int64_t>& tilePrefix, int64_t uniformBlocks, int64_t uniformWeight,
                               uint32_t maxPartialSlots, bool canChunk, std::vector<UnifiedHybridHeadMeta>& heads)
{
    const int64_t l2Width = Policy::ComputeL2StripeUnits(profile);

    auto sliceBlocksFor = [&](const RawUnifiedHead& raw, int64_t qStart, int64_t qEnd) -> int64_t {
        if (uniformBlocks >= 0) {
            return (qEnd - qStart) * uniformBlocks;
        }
        return result.blockPrefix[static_cast<size_t>(raw.rowStart + qEnd)] -
               result.blockPrefix[static_cast<size_t>(raw.rowStart + qStart)];
    };
    auto tileAt = [&](int64_t row) {
        return uniformBlocks >= 0 ? row * uniformWeight : tilePrefix[static_cast<size_t>(row)];
    };

    std::vector<std::pair<int64_t, int64_t>> ranges;
    for (const auto& raw : rawHeads) {
        const int64_t sq = raw.rowEnd - raw.rowStart;
        const int64_t kvLen = input.kvSeqLens[raw.batch];
        auto emitSlice = [&](int64_t qStart, int64_t qEnd, bool isStripe) {
            auto& head = heads.emplace_back();
            head.batch = raw.batch;
            head.kvHead = raw.kvHead;
            head.kvSeqLen = kvLen;
            head.rowStart = raw.rowStart + qStart;
            head.rowEnd = raw.rowStart + qEnd;
            head.tileStart = tileAt(head.rowStart);
            head.tileEnd = tileAt(head.rowEnd);
            head.equalTilesFrom = raw.equalTilesFrom;
            head.qStart = qStart;
            head.batchQSeqLen = sq;
            head.effectiveKvLen = input.maskType == 1 ? std::clamp<int64_t>(kvLen - sq + qEnd, 0, kvLen) : kvLen;
            head.isStripe = isStripe;
            if (canChunk) {
                head.l1 = Policy::ComputeL1SplitParams(profile, input.blockShapeY, input.aicCoreNum, qEnd - qStart,
                                                       head.effectiveKvLen, sliceBlocksFor(raw, qStart, qEnd),
                                                       maxPartialSlots);
            }
        };

        if (!raw.wantsStripe) {
            emitSlice(0, sq, false);
            continue;
        }
        int64_t frontEnd = Policy::CausalPrefixBoundary(profile, input.maskType, sq, kvLen);
        if (frontEnd > 0 && frontEnd < 2 * input.aicCoreNum && sq - frontEnd > 0) {
            frontEnd = 0;
        }
        const int64_t rearRows = sq - frontEnd;
        const bool rearUseL1 =
            canChunk && rearRows > 0 &&
            Policy::ProbeRearL1Split(profile, input.blockShapeY, input.aicCoreNum, input.maskType, rearRows, kvLen,
                                     sliceBlocksFor(raw, frontEnd, sq), maxPartialSlots);
        if (frontEnd == 0 && !rearUseL1) {
            emitSlice(0, sq, false);
            continue;
        }

        ranges.clear();
        // An L2-only head has no seam at the causal prefix boundary.
        BuildStripeRanges(0, rearUseL1 ? frontEnd : sq, l2Width, std::numeric_limits<int64_t>::max(), ranges);
        if (rearUseL1) {
            const int64_t rearWidth = Policy::ComputeL1StripeUnits(profile, input.blockShapeY, rearRows, kvLen,
                                                                   sliceBlocksFor(raw, frontEnd, sq), maxPartialSlots);
            BuildStripeRanges(frontEnd, sq, rearWidth, static_cast<int64_t>(maxPartialSlots), ranges);
        }
        const bool multiStripe = ranges.size() > 1U;
        for (const auto& [sBegin, sEnd] : ranges) {
            emitSlice(sBegin, sEnd, multiStripe);
        }
    }
}

inline BSAScheduleStatus BuildUnifiedSchedule(const GbsaSchedule::PathScheduleProfile& profile,
                                              const ScheduleInput& input, ScheduleResult& result)
{
    using namespace GbsaMetadata;
    if (!Policy::IsUnifiedShapeSupported(input.quantType, input.maskType, input.isPackedGQA, input.headDim,
                                         input.blockShapeY, input.arch)) {
        return BSAScheduleStatus::BSA_INVALID_PARAM;
    }
    result.fdScheduleFlags |= MXFP8_CONTIGUOUS_SCHEDULE;
    result.hasPackedCountRange = profile.supportsPackedCountRange && input.residualBlockMode == 0;
    if (result.saTotalTaskNum == 0) {
        return BSAScheduleStatus::BSA_SUCCESS;
    }
    if (input.metadataCapacity < METADATA_TOTAL_SIZE) {
        return BSAScheduleStatus::BSA_METADATA_TOO_SMALL;
    }
    const int64_t blocksPerTile = std::max<int64_t>(1, static_cast<int64_t>(profile.kvTileTokens) / input.blockShapeY);
    int64_t maxKv = 0;
    bool hasNegativeKv = false;
    for (int64_t kv : input.kvSeqLens) {
        maxKv = std::max(maxKv, kv);
        hasNegativeKv |= kv < 0;
    }
    const uint32_t maxPartialSlots = ResolveUnifiedMaxPartialSlots(
        profile, input, static_cast<uint32_t>(result.groupSize), static_cast<uint64_t>(maxKv));
    result.maxPartialCapacity = maxPartialSlots;
    const bool singleSection = Policy::ShouldUseSingleSection(input.qSeqLens, input.kvSeqLens, input.aicCoreNum);
    if (hasNegativeKv || (!input.kvSeqLens.empty() && input.kvSeqLens.size() != input.qSeqLens.size())) {
        return BSAScheduleStatus::BSA_INVALID_PARAM;
    }
    const bool packedRows =
        input.maskType == GbsaSchedule::MASK_UNION || input.qBlockStorageNum == result.totalQTokenNum;
    const bool hasStorageLayout =
        input.qStorageBlockStarts.empty() ? packedRows : input.qStorageBlockStarts.size() == input.qSeqLens.size();
    const bool canChunk = !singleSection && profile.allowL1 && input.sparseBlockIdx != nullptr && hasStorageLayout;
    const int64_t first = input.validBlockNums.front();
    const bool uniform = std::all_of(input.validBlockNums.begin() + 1, input.validBlockNums.end(),
                                     [first](int64_t n) { return n == first; });
    const int64_t uniformBlocks = uniform ? first : -1;
    std::vector<RawUnifiedHead> rawHeads;
    std::vector<UnifiedHybridHeadMeta> heads;
    std::vector<int64_t> tilePrefix;
    int64_t totalTiles = 0, equalTilesFrom = 0;
    int64_t uniformWeight = 0;
    if (uniform) {
        if (first < 0 || first - input.residualBlockMode > input.blockIndexStride) {
            return BSAScheduleStatus::BSA_INVALID_PARAM;
        }
        if (MulOverflow(result.saTotalTaskNum, first, result.fdTotalFlatTaskNum) ||
            !FitsMetadataType(result.fdTotalFlatTaskNum)) {
            return BSAScheduleStatus::BSA_OVERFLOW;
        }
        if (result.hasPackedCountRange) {
            result.minSparseCount = result.maxSparseCount = first;
        }
        uniformWeight = CeilDiv(first, blocksPerTile);
        totalTiles = result.saTotalTaskNum * uniformWeight;
        if (!singleSection) {
            int64_t row = 0;
            for (size_t b = 0; b < input.qSeqLens.size(); ++b) {
                const int64_t sq = input.qSeqLens[b];
                if (sq == 0) {
                    continue;
                }
                const bool wantsStripe = Policy::ShouldStripeHead(profile, input.maskType, sq, input.kvSeqLens[b],
                                                                  maxPartialSlots, canChunk, input.blockShapeY);
                for (int64_t h = 0; h < input.numKvHeads; ++h) {
                    rawHeads.push_back({static_cast<int64_t>(b), h, row, row + sq, 0, wantsStripe});
                    row += sq;
                }
            }
        }
    } else {
        result.blockPrefix.reserve(static_cast<size_t>(result.saTotalTaskNum) + 1U);
        result.blockPrefix.push_back(0);
        tilePrefix.reserve(static_cast<size_t>(result.saTotalTaskNum) + 1U);
        tilePrefix.push_back(0);
        int64_t previousTiles = -1;
        for (size_t b = 0; b < input.qSeqLens.size(); ++b) {
            const int64_t sq = input.qSeqLens[b];
            if (sq == 0) {
                continue;
            }
            const bool wantsStripe =
                !singleSection && Policy::ShouldStripeHead(profile, input.maskType, sq, input.kvSeqLens[b],
                                                           maxPartialSlots, canChunk, input.blockShapeY);
            for (int64_t h = 0; h < input.numKvHeads; ++h) {
                const int64_t rowStart = static_cast<int64_t>(result.blockPrefix.size() - 1U);
                for (int64_t q = result.qLogicalStarts[b]; q < result.qLogicalStarts[b + 1]; ++q) {
                    const int64_t blocks = input.validBlockNums[q * input.numKvHeads + h];
                    if (blocks < 0 || blocks - input.residualBlockMode > input.blockIndexStride) {
                        return BSAScheduleStatus::BSA_INVALID_PARAM;
                    }
                    int64_t end = 0;
                    if (AddOverflow(result.blockPrefix.back(), blocks, end) || !FitsMetadataType(end)) {
                        return BSAScheduleStatus::BSA_OVERFLOW;
                    }
                    if (result.hasPackedCountRange) {
                        result.minSparseCount =
                            result.blockPrefix.size() == 1 ? blocks : std::min(result.minSparseCount, blocks);
                        result.maxSparseCount = std::max(result.maxSparseCount, blocks);
                    }
                    const int64_t tiles = CeilDiv(blocks, blocksPerTile);
                    if (tiles != previousTiles) {
                        equalTilesFrom = static_cast<int64_t>(result.blockPrefix.size() - 1U);
                        previousTiles = tiles;
                    }
                    result.blockPrefix.push_back(end);
                    totalTiles += tiles;
                    tilePrefix.push_back(totalTiles);
                }
                if (!singleSection) {
                    rawHeads.push_back({static_cast<int64_t>(b), h, rowStart,
                                        static_cast<int64_t>(result.blockPrefix.size() - 1U), equalTilesFrom,
                                        wantsStripe});
                }
            }
        }
        result.fdTotalFlatTaskNum = result.blockPrefix.back();
    }
    if (!rawHeads.empty()) {
        ExpandUnifiedHeads(profile, input, result, rawHeads, tilePrefix, uniformBlocks, uniformWeight, maxPartialSlots,
                           canChunk, heads);
    }
    return BuildUnifiedSections(profile, input, heads, tilePrefix, blocksPerTile, result, uniformBlocks, totalTiles,
                                equalTilesFrom);
}

// Compare KV tile work on the busiest producer and FP32 partial O/LSE traffic.
// Each intersection of a core slice and a query starts its own QK/PV loop.
struct Arch92FdCost {
    int64_t peakTiles = 0;
    int64_t bytes = 0;
    int64_t maxFanIn = 0;
    int64_t partials = 0;
};

inline Arch92FdCost EstimateArch92Fd(const ScheduleInput& input, const ScheduleResult& result, int64_t width)
{
    const int64_t tile = GbsaRegularA6::GetRegularTile(result.groupSize).kvTokens;
    int64_t peak = 0;
    int64_t tiles = 0;
    int64_t partials = 0;
    int64_t maxFanIn = 0;
    for (int64_t task = 0; task < result.saTotalTaskNum; ++task) {
        const int64_t begin = result.blockPrefix[task];
        const int64_t end = result.blockPrefix[task + 1];
        const int64_t pieces = (end - 1) / width - begin / width + 1;
        if (pieces > 1) {
            partials += pieces;
            maxFanIn = std::max(maxFanIn, pieces);
        }
        for (int64_t pos = begin; pos < end;) {
            if (pos % width == 0) {
                tiles = 0;
            }
            const int64_t count = std::min(end - pos, width - pos % width);
            if (input.validBlockNums[task] > 0) {
                tiles += CeilDiv(count * input.blockShapeY, tile);
            }
            peak = std::max(peak, tiles);
            pos += count;
        }
    }
    // Traffic proxy: full KV tiles plus longest merge chain and mean partial rows per AIV.
    const int64_t kvBytes = 2 * tile * input.headDim * (input.quantType == 5 ? 1 : 2);
    const int64_t rows = maxFanIn + CeilDiv(partials * result.groupSize, input.aicCoreNum);
    return {peak, peak * kvBytes + rows * 8 * (input.headDim + 1), maxFanIn, partials};
}

// Round down only when every producer can own whole KV tiles within one query.
// The original first slice spans more tokens than the aligned width, so the
// busiest producer loses at least one tile without adding a merge input.
inline int64_t AlignArch92ShortFdWidth(const ScheduleInput& input, const ScheduleResult& result, int64_t width,
                                       int64_t coreLimit)
{
    // An implicit residual has no exact token count in the regular schedule.
    if (input.isPackedGQA != 1 || input.headDim > 256 || input.residualBlockMode != 0 ||
        (input.quantType != 0 && input.quantType != 5)) {
        return width;
    }
    const int64_t tile = GbsaRegularA6::GetRegularTile(result.groupSize).kvTokens;
    if (tile % input.blockShapeY != 0) {
        return width;
    }
    const int64_t blocksPerTile = tile / input.blockShapeY;
    const int64_t aligned = width - width % blocksPerTile;
    if (aligned == 0 || aligned == width || CeilDiv(result.blockPrefix.back(), aligned) > coreLimit) {
        return width;
    }
    for (int64_t task = 0; task < result.saTotalTaskNum; ++task) {
        const int64_t blocks = input.validBlockNums[task];
        const int64_t begin = result.blockPrefix[task];
        const int64_t end = result.blockPrefix[task + 1];
        const int64_t originalSplits = (end - 1) / width - begin / width + 1;
        if (blocks == 0 || blocks % aligned != 0 || blocks / aligned > originalSplits) {
            return width;
        }
    }
    return aligned;
}

// A short producer cannot overlap the final merge with QK/PV. Compare the
// aligned schedule with one that pairs producers, limiting growth to one
// KV tile when the current slice fits in one. Keep the original on ties.
inline int64_t SelectArch92ShortFdWidth(const ScheduleInput& input, const ScheduleResult& result, int64_t width)
{
    if (input.isPackedGQA != 1 || input.headDim > 256 || input.blockShapeY > 512 ||
        (input.quantType != 0 && input.quantType != 5)) {
        return width;
    }
    const int64_t total = result.blockPrefix.back();
    const int64_t active = CeilDiv(total, width);
    const int64_t tile = GbsaRegularA6::GetRegularTile(result.groupSize).kvTokens;
    const int64_t blocksPerTile = tile / input.blockShapeY;
    int64_t candidate = CeilDiv(total, CeilDiv(active, 2));
    if (width <= blocksPerTile) {
        candidate = std::min(candidate, blocksPerTile);
    }
    // A residual is conservatively charged as a whole sparse block. Never
    // trade more producer iterations or a longer merge chain for fewer bytes.
    const auto current = EstimateArch92Fd(input, result, width);
    // FD eligibility guarantees fewer queries than cores. If a whole query
    // already fits the producer depth, SA avoids all partials and the barrier.
    const int64_t longest = *std::max_element(input.validBlockNums.begin(), input.validBlockNums.end());
    if (CeilDiv(longest * input.blockShapeY, tile) <= current.peakTiles) {
        return 0;
    }
    // Two equally sized producers per MTP query, each with only two KV tiles,
    // drain before QK and PV can overlap. Keep the full query on one core to
    // overlap those stages and avoid partial O/LSE, the barrier and Combine.
    constexpr int64_t shortPipelineTiles = 2;
    if (input.maxQSeqLen > 1 && input.residualBlockMode == 0 && current.peakTiles == shortPipelineTiles &&
        std::all_of(input.qSeqLens.begin(), input.qSeqLens.end(),
                    [&input](int64_t length) { return length == input.maxQSeqLen; }) &&
        std::all_of(input.validBlockNums.begin(), input.validBlockNums.end(),
                    [width](int64_t count) { return count == 2 * width; })) {
        return 0;
    }
    if (candidate <= width) {
        return width;
    }
    const auto paired = EstimateArch92Fd(input, result, candidate);
    if (paired.peakTiles > current.peakTiles || paired.maxFanIn > current.maxFanIn ||
        paired.partials >= current.partials || paired.bytes >= current.bytes) {
        return width;
    }
    return candidate;
}

inline int64_t SelectArch92FdWidth(const ScheduleInput& input, const ScheduleResult& result, int64_t bestCores)
{
    using namespace optiling::generic_block_sparse_attention_metadata;
    const int64_t total = result.blockPrefix.back();
    const int64_t baselineWidth = CeilDiv(total, MAX_FD_ACTIVE_CORE_NUM);
    const auto baseline = EstimateArch92Fd(input, result, baselineWidth);
    int64_t width = baselineWidth;
    auto best = baseline;

    // Try equal cores per query first. Rounding the model width up to whole
    // KV tiles keeps the aligned schedule within the same core limit.
    const int64_t tasks = result.saTotalTaskNum;
    const int64_t queryCores = bestCores / tasks * tasks;
    const int64_t queryWidth = queryCores > MAX_FD_ACTIVE_CORE_NUM ? CeilDiv(total, queryCores) : baselineWidth;
    const int64_t modelWidth = CeilDiv(total, bestCores);
    const int64_t tile = GbsaRegularA6::GetRegularTile(result.groupSize).kvTokens;
    const int64_t blocksPerTile = tile % input.blockShapeY == 0 ? tile / input.blockShapeY : 1;
    const int64_t alignedWidth = CeilDiv(modelWidth, blocksPerTile) * blocksPerTile;
    const std::array<int64_t, 3> candidates{queryWidth, modelWidth, alignedWidth};
    for (auto it = candidates.begin(); it != candidates.end(); ++it) {
        const int64_t candidate = *it;
        if (candidate == baselineWidth || std::find(candidates.begin(), it, candidate) != it) {
            continue;
        }
        const auto cost = EstimateArch92Fd(input, result, candidate);
        if (cost.peakTiles < baseline.peakTiles && cost.bytes < best.bytes) {
            width = candidate;
            best = cost;
        }
    }
    return width;
}

// The AICPU count scan and the scheduler share the logical prefix built by BuildSaTaskInfo.
inline BSAScheduleStatus ScheduleTasks(const ScheduleInput& input, ScheduleResult& result)
{
    using namespace optiling::generic_block_sparse_attention_metadata;
    if (input.validBlockNums.size() != static_cast<size_t>(result.saTotalTaskNum)) {
        return BSAScheduleStatus::BSA_INVALID_PARAM;
    }
    const auto profile = GbsaSchedule::GetScheduleProfile(
        input.quantType, static_cast<uint32_t>(input.numQHeads / input.numKvHeads),
        static_cast<uint32_t>(input.headDim), input.maskType, input.arch, static_cast<uint32_t>(input.numKvHeads),
        static_cast<uint32_t>(input.blockShapeX), input.softmaxPrecision);
    result.unified = profile.usesUnifiedSections;
    result.isArch92 = input.arch == GbsaSchedule::ScheduleArch::ARCH92 && !result.unified;
    result.configSignature = static_cast<int64_t>(CalculateConfigSignature(input));
    result.fdScheduleFlags = static_cast<int64_t>(FD_ACTUAL_BLOCK_PREFIX);
    if (result.unified) {
        return BuildUnifiedSchedule(profile, input, result);
    }
    uint64_t totalCost = 0U;
    uint64_t totalValidBlockNum = 0U;
    BSAScheduleStatus status = BuildBlockPrefix(input, result, totalCost, totalValidBlockNum);
    if (status != BSAScheduleStatus::BSA_SUCCESS) {
        return status;
    }
    const int64_t totalSplitTaskNum = result.blockPrefix.back();
    result.fdTotalFlatTaskNum = totalSplitTaskNum;
    if (!ShouldBuildDecodeSchedule(input, result, totalCost, totalValidBlockNum)) {
        return BSAScheduleStatus::BSA_SUCCESS;
    }
    const uint32_t tableLimit = result.isArch92 ? ARCH92_MAX_DECODE_CORES : MAX_FD_ACTIVE_CORE_NUM;
    const uint64_t maxCoreLimit =
        std::min<uint64_t>(std::min<uint64_t>(static_cast<uint64_t>(input.aicCoreNum), tableLimit), totalValidBlockNum);
    const int64_t bestCoreNum = CalcFdBestCore(totalCost, FD_LAUNCH_COST, static_cast<uint32_t>(maxCoreLimit));
    if (bestCoreNum == 0) {
        return BSAScheduleStatus::BSA_SUCCESS;
    }
    result.decodePerCoreTaskNum = CeilDiv(totalSplitTaskNum, bestCoreNum);
    if (result.isArch92) {
        const bool shortBatched = !input.isTnd && input.maxQSeqLen >= 1 && input.maxQSeqLen <= 4;
        if (shortBatched) {
            const int64_t width = AlignArch92ShortFdWidth(input, result, result.decodePerCoreTaskNum, maxCoreLimit);
            result.decodePerCoreTaskNum = SelectArch92ShortFdWidth(input, result, width);
            if (result.decodePerCoreTaskNum == 0) {
                return BSAScheduleStatus::BSA_SUCCESS;
            }
        } else if (bestCoreNum > MAX_FD_ACTIVE_CORE_NUM && input.isPackedGQA == 1 && input.headDim <= 256 &&
                   input.blockShapeY <= 512 && (input.quantType == 0 || input.quantType == 5) &&
                   std::all_of(input.qSeqLens.begin(), input.qSeqLens.end(), [](int64_t len) { return len <= 4; })) {
            result.decodePerCoreTaskNum = SelectArch92FdWidth(input, result, bestCoreNum);
        }
    }
    result.fdActiveCoreNum = CeilDiv(totalSplitTaskNum, result.decodePerCoreTaskNum);
    status = BuildDecodeCoreSchedules(result, totalSplitTaskNum);
    if (status != BSAScheduleStatus::BSA_SUCCESS) {
        return status;
    }
    status = BuildCombineSchedules(result);
    if (status == BSAScheduleStatus::BSA_SUCCESS) {
        // for codecheck pass.
        result.fdScheduleFlags = static_cast<int64_t>(static_cast<uint32_t>(result.fdScheduleFlags) |
                                                      static_cast<uint32_t>(FD_SCHEDULE_ENABLED));
    }
    return status;
}

inline BSAScheduleStatus BuildSchedule(const ScheduleInput& input, ScheduleResult& result)
{
    const auto status = BuildSaTaskInfo(input, result);
    return status == BSAScheduleStatus::BSA_SUCCESS ? ScheduleTasks(input, result) : status;
}

inline BSAScheduleStatus DecodeTask(const ScheduleInput& input, const ScheduleResult& result, int64_t taskIdx,
                                    TaskInfo& taskInfo)
{
    if (taskIdx < 0 || taskIdx >= result.saTotalTaskNum || result.sparseHeadNum <= 0 ||
        result.qLogicalStarts.size() != static_cast<size_t>(input.batchSize) + 1U) {
        return BSAScheduleStatus::BSA_INVALID_PARAM;
    }
    taskInfo = {};
    taskInfo.qUnit = taskIdx / result.sparseHeadNum;
    taskInfo.sparseHeadIdx = taskIdx % result.sparseHeadNum;
    if (input.isPackedGQA == 1) {
        taskInfo.kvHeadIdx = taskInfo.sparseHeadIdx;
        taskInfo.qHeadStart = taskInfo.sparseHeadIdx * result.groupSize;
        taskInfo.qHeadCount = result.groupSize;
    } else {
        taskInfo.qHeadStart = taskInfo.sparseHeadIdx;
        taskInfo.qHeadCount = 1;
        if (result.groupSize <= 0) {
            return BSAScheduleStatus::BSA_INVALID_PARAM;
        }
        taskInfo.kvHeadIdx = taskInfo.sparseHeadIdx / result.groupSize;
    }
    const auto batchIt = std::upper_bound(result.qLogicalStarts.begin(), result.qLogicalStarts.end(), taskInfo.qUnit);
    if (batchIt == result.qLogicalStarts.begin()) {
        return BSAScheduleStatus::BSA_INVALID_PARAM;
    }
    taskInfo.batchIdx = static_cast<int64_t>(batchIt - result.qLogicalStarts.begin()) - 1;
    if (taskInfo.batchIdx >= input.batchSize) {
        return BSAScheduleStatus::BSA_INVALID_PARAM;
    }
    taskInfo.qTokenInBatch = taskInfo.qUnit - result.qLogicalStarts[static_cast<size_t>(taskInfo.batchIdx)];
    return BSAScheduleStatus::BSA_SUCCESS;
}

inline BSAScheduleStatus EncodeMetadata(const ScheduleResult& result, MetadataType* metadata, size_t metadataElementNum)
{
    using namespace optiling::generic_block_sparse_attention_metadata;
    const size_t limit = std::min<size_t>(metadataElementNum, INT32_MAX);
    const bool hybrid = (result.fdScheduleFlags & MXFP8_HYBRID_SECTIONS) != 0;
    const uint32_t coreLimit = result.isArch92 ? ARCH92_MAX_DECODE_CORES :
                                                 (result.unified ? UNIFIED_MAX_DECODE_CORES : MAX_FD_ACTIVE_CORE_NUM);
    const uint32_t combineLimit = result.isArch92 ? ARCH92_MAX_COMBINE_TASKS : FD_SCHEDULE_SLOTS;
    const bool extended = result.isArch92 && result.fdActiveCoreNum > FD_SCHEDULE_SLOTS;
    const int64_t partialLimit = result.isArch92 ? ARCH92_MAX_DECODE_CORES + ARCH92_MAX_COMBINE_TASKS - 1 :
                                 hybrid          ? result.maxPartialCapacity :
                                                   static_cast<int64_t>(FD_PARTIAL_SLOTS);
    if (metadata == nullptr || limit < METADATA_TOTAL_SIZE || result.sectionData.size() > limit - METADATA_USED_SIZE ||
        result.fdActiveCoreNum < 0 || result.fdActiveCoreNum > coreLimit ||
        (result.isArch92 && (result.unified || !result.sectionData.empty())) || result.combineTaskNum < 0 ||
        result.combineTaskNum > combineLimit || result.fdPartialTaskNum < 0 || result.fdPartialTaskNum > partialLimit ||
        result.fdTotalFlatTaskNum < 0) {
        return BSAScheduleStatus::BSA_METADATA_TOO_SMALL;
    }
    // Zero only the fixed prefix (unified: 336, legacy: 1024) so oversized buffers stay O(usedSize) and preserve tail.
    std::fill_n(metadata,
                result.unified ? static_cast<size_t>(METADATA_USED_SIZE) : static_cast<size_t>(METADATA_TOTAL_SIZE), 0);
    metadata[MAGIC_INDEX] = METADATA_MAGIC;
    metadata[VERSION_INDEX] = METADATA_VERSION;
    metadata[METADATA_USED_SIZE_INDEX] =
        static_cast<MetadataType>(extended ? ARCH92_USED_SIZE : METADATA_USED_SIZE + result.sectionData.size());
    metadata[SA_USED_CORE_NUM_INDEX] = static_cast<MetadataType>(result.saUsedCoreNum);
    metadata[SA_TOTAL_TASK_NUM_INDEX] = static_cast<MetadataType>(result.saTotalTaskNum);
    metadata[FD_ACTIVE_CORE_NUM_INDEX] = static_cast<MetadataType>(result.fdActiveCoreNum);
    metadata[DECODE_PER_CORE_TASK_NUM_INDEX] = static_cast<MetadataType>(result.decodePerCoreTaskNum);
    metadata[COMBINE_TASK_NUM_INDEX] = static_cast<MetadataType>(result.combineTaskNum);
    metadata[FD_SCHEDULE_FLAGS_INDEX] = static_cast<MetadataType>(result.fdScheduleFlags);
    metadata[FD_TOTAL_FLAT_TASK_NUM_INDEX] = static_cast<MetadataType>(result.fdTotalFlatTaskNum);
    metadata[FD_PARTIAL_TASK_NUM_INDEX] = static_cast<MetadataType>(result.fdPartialTaskNum);
    metadata[CONFIG_SIGNATURE_INDEX] = static_cast<MetadataType>(result.configSignature);
    if (result.hasPackedCountRange) {
        metadata[PACKED_COUNT_RANGE_TAG_INDEX] = PACKED_COUNT_RANGE_TAG;
        metadata[MIN_SPARSE_COUNT_INDEX] = static_cast<MetadataType>(result.minSparseCount);
        metadata[MAX_SPARSE_COUNT_INDEX] = static_cast<MetadataType>(result.maxSparseCount);
    }

    if (result.unified) {
        std::copy(result.sectionData.begin(), result.sectionData.end(), metadata + METADATA_USED_SIZE);
        return BSAScheduleStatus::BSA_SUCCESS;
    }
    for (uint32_t coreIdx = 0; coreIdx < static_cast<uint32_t>(result.fdActiveCoreNum); ++coreIdx) {
        const auto& schedule = result.decodeSchedules[coreIdx];
        metadata[GetDecodeScheduleIndex(coreIdx, DECODE_BASE_TASK_START_INDEX)] =
            static_cast<MetadataType>(schedule.baseTaskStart);
        metadata[GetDecodeScheduleIndex(coreIdx, DECODE_BASE_TASK_END_INDEX)] =
            static_cast<MetadataType>(schedule.baseTaskEnd);
        metadata[GetDecodeScheduleIndex(coreIdx, DECODE_FIRST_BLOCK_START_INDEX)] =
            static_cast<MetadataType>(schedule.firstBlockStart);
        metadata[GetDecodeScheduleIndex(coreIdx, DECODE_LAST_BLOCK_END_INDEX)] =
            static_cast<MetadataType>(schedule.lastBlockEnd);
    }
    for (uint32_t combineIdx = 0; combineIdx < static_cast<uint32_t>(result.combineTaskNum); ++combineIdx) {
        const CombineSchedule& schedule = result.combineSchedules[combineIdx];
        metadata[GetCombineScheduleIndex(combineIdx, COMBINE_BASE_TASK_INDEX)] =
            static_cast<MetadataType>(schedule.baseTask);
        metadata[GetCombineScheduleIndex(combineIdx, COMBINE_FIRST_CORE_INDEX)] =
            static_cast<MetadataType>(schedule.firstCore);
        metadata[GetCombineScheduleIndex(combineIdx, COMBINE_PARTIAL_START_INDEX)] =
            static_cast<MetadataType>(schedule.partialStart);
        metadata[GetCombineScheduleIndex(combineIdx, COMBINE_PARTIAL_COUNT_INDEX)] =
            static_cast<MetadataType>(schedule.partialCount);
    }
    return BSAScheduleStatus::BSA_SUCCESS;
}

} // namespace generic_block_sparse_attention_metadata
} // namespace aicpu

#endif // GENERIC_BLOCK_SPARSE_ATTENTION_METADATA_SCHEDULER_H
