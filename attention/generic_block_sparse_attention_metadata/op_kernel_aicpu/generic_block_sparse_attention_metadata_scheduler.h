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
#include <limits>
#include <vector>

#include "../generic_block_sparse_attention_metadata_tiling.h"
#include "../../generic_block_sparse_attention/op_kernel/arch35/gbsa_layout_utils.hpp"
#include "../../generic_block_sparse_attention/op_kernel/arch92/gbsa_layout_utils_arch92.hpp"

namespace aicpu {
namespace generic_block_sparse_attention_metadata {

constexpr int64_t GBSA_QUANT_TYPE_A4C4 = 4;
constexpr int64_t GBSA_QUANT_TYPE_MXFP8 = 6;
constexpr int64_t GBSA_QUANT_TYPE_INT8 = 7;
constexpr int64_t GBSA_MASK_TYPE_UNION = 3;

inline bool IsAicCoreNumSupported(int64_t coreNum)
{
    // The API supplies the platform core count. Only the serialized FD table is capped by MAX_FD_ACTIVE_CORE_NUM.
    return coreNum > 0 && coreNum <= std::numeric_limits<int32_t>::max();
}

inline bool IsMxQuantType(int64_t quantType)
{
    return quantType == GBSA_QUANT_TYPE_A4C4 || quantType == GBSA_QUANT_TYPE_MXFP8;
}

enum class BSAScheduleStatus : uint32_t {
    BSA_SUCCESS = 0U,
    BSA_INVALID_PARAM = 1U,
    BSA_OVERFLOW = 2U,
    BSA_METADATA_TOO_SMALL = 3U,
    BSA_SCHEDULE_TOO_LARGE = 4U,
};

struct ScheduleInput {
    int64_t batchSize = 0;
    int64_t numQHeads = 0;
    int64_t numKvHeads = 0;
    int64_t maxQSeqLen = 0;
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
    GbsaSchedule::ScheduleArch arch = GbsaSchedule::ScheduleArch::LEGACY;
    int64_t aicCoreNum = 0;
    std::vector<int64_t> qSeqLens; // seqUsed/cuQLens/maxQLen
    // qUnit-major, sparseHead-minor logical order.
    bool isTnd = false;
    std::vector<int64_t> validBlockNums;
    // Scheduler-only correction: virtual residual blocks are shorter than Y.
    // Never serialized into the public Metadata ABI.
    uint64_t residualPaddingTokens = 0U;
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
    int64_t minSparseCount = 0;
    int64_t maxSparseCount = 0;
    std::vector<int64_t> qLogicalStarts;
    std::vector<int64_t> blockPrefix;
    std::array<DecodeSchedule, optiling::generic_block_sparse_attention_metadata::ARCH92_MAX_DECODE_CORES>
        decodeSchedules{};
    std::array<CombineSchedule, optiling::generic_block_sparse_attention_metadata::FD_SCHEDULE_SLOTS>
        combineSchedules{};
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
    // Keep non-quant/FP8 signatures stable and tag each full MX quantization mode.
    if (IsMxQuantType(input.quantType)) {
        hash = HashConfigValue(hash, static_cast<uint32_t>(input.quantType));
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
    return quantType == 0 || quantType == GBSA_QUANT_TYPE_A4C4 || quantType == 5 ||
           quantType == GBSA_QUANT_TYPE_MXFP8 || quantType == GBSA_QUANT_TYPE_INT8;
}

inline bool IsMxfp4UnionInputValid(const ScheduleInput& input)
{
    constexpr int64_t MAX_GROUP_SIZE = 16;
    constexpr int64_t HEAD_DIM_192 = 192;
    constexpr int64_t HEAD_DIM_256 = 256;
    constexpr int64_t MIN_BLOCK_SHAPE_Y = 4;
    constexpr int64_t MAX_BLOCK_SHAPE_Y = 128;
    if (input.isPackedGQA != 1 || input.numKvHeads <= 0) {
        return false;
    }
    if (input.numQHeads % input.numKvHeads != 0 || input.numQHeads / input.numKvHeads > MAX_GROUP_SIZE) {
        return false;
    }
    if (input.headDim != HEAD_DIM_192 && input.headDim != HEAD_DIM_256) {
        return false;
    }
    const int64_t y = input.blockShapeY;
    return y >= MIN_BLOCK_SHAPE_Y && y <= MAX_BLOCK_SHAPE_Y && (y & (y - 1)) == 0;
}

inline bool HasValidScheduleDimensions(const ScheduleInput& input)
{
    return input.batchSize >= 0 && input.numQHeads > 0 && input.numKvHeads > 0 && input.headDim > 0;
}

inline bool HasValidScheduleStorage(const ScheduleInput& input)
{
    return input.blockShapeY > 0 && input.blockIndexStride > 0 && input.qBlockStorageNum > 0 &&
           input.qSeqLens.size() == static_cast<size_t>(input.batchSize);
}

inline bool HasValidScheduleMode(const ScheduleInput& input)
{
    const bool isUnion = input.maskType == 3;
    const bool validFlags = (input.isPackedGQA == 0 || input.isPackedGQA == 1) &&
                            (input.residualBlockMode == 0 || input.residualBlockMode == 1);
    const bool validMask =
        isUnion ? IsUnionQuantTypeSupported(input.quantType) : (input.maskType == 0 || input.maskType == 1);
    // Keep the scheduler's config signature aligned with the attention kernel.
    const bool validX = isUnion ?
                            optiling::generic_block_sparse_attention_metadata::IsSupportedUnionSize(input.blockShapeX) :
                            input.blockShapeX == 1;
    if (!validFlags || !validMask || !validX) {
        return false;
    }

    if (isUnion && input.quantType == GBSA_QUANT_TYPE_INT8) {
        return input.isPackedGQA == 1 && input.residualBlockMode == 0 && input.isConsistentTopk == 0 &&
               input.numQHeads % input.numKvHeads == 0;
    }
    return input.quantType != GBSA_QUANT_TYPE_MXFP8 ||
           (input.numQHeads % input.numKvHeads == 0 &&
            input.numQHeads / input.numKvHeads <= GbsaKernelArch35::Mxfp8Descriptor::MAX_GROUP_SIZE);
}

inline bool IsScheduleInputValid(const ScheduleInput& input)
{
    if (input.quantType == GBSA_QUANT_TYPE_A4C4 && input.maskType == GBSA_MASK_TYPE_UNION &&
        !IsMxfp4UnionInputValid(input)) {
        return false;
    }
    return HasValidScheduleDimensions(input) && HasValidScheduleStorage(input) && HasValidScheduleMode(input) &&
           IsAicCoreNumSupported(input.aicCoreNum);
}

inline BSAScheduleStatus BuildSaTaskInfo(const ScheduleInput& input, ScheduleResult& result)
{
    result.groupSize = input.numQHeads / input.numKvHeads;
    result.sparseHeadNum = input.isPackedGQA == 1 ? input.numKvHeads : input.numQHeads;
    result.qLogicalStarts.resize(static_cast<size_t>(input.batchSize) + 1U, 0);

    int64_t totalQTokenNum = 0;
    for (int64_t batchIdx = 0; batchIdx < input.batchSize; ++batchIdx) {
        const int64_t qSeqLen = input.qSeqLens[static_cast<size_t>(batchIdx)];
        if (qSeqLen < 0 || (input.maxQSeqLen > 0 && qSeqLen > input.maxQSeqLen)) {
            return BSAScheduleStatus::BSA_INVALID_PARAM;
        }
        result.qLogicalStarts[static_cast<size_t>(batchIdx)] = totalQTokenNum; // the Q tokens start position in  batch.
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
    if (input.validBlockNums.size() != static_cast<size_t>(result.saTotalTaskNum)) {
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
    result.hasPackedCountRange = IsMxQuantType(input.quantType) && input.residualBlockMode == 0;
    for (int64_t task = 0; task < result.saTotalTaskNum; ++task) {
        const int64_t validBlockNum = input.validBlockNums[static_cast<size_t>(task)];
        const int64_t maxValidBlockNum = input.blockIndexStride + (input.residualBlockMode == 1 ? 1 : 0);
        if (validBlockNum < 0 || validBlockNum > maxValidBlockNum) {
            return BSAScheduleStatus::BSA_INVALID_PARAM;
        }
        // Reuse the existing validation pass over actual queries. Padding and
        // empty batches never enter this range; index row capacity is unrelated.
        if (result.hasPackedCountRange) {
            result.minSparseCount = task == 0 ? validBlockNum : std::min(result.minSparseCount, validBlockNum);
            result.maxSparseCount = std::max(result.maxSparseCount, validBlockNum);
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
    // A4C4 aligns FD partials to its descriptor groups; MXFP8 keeps the upstream block schedule.
    const bool mxfp4ShapeSupported =
        input.quantType != GBSA_QUANT_TYPE_A4C4 ||
        ((input.headDim == 64 || input.headDim == 128 || input.headDim == 192 || input.headDim == 256) &&
         input.blockShapeX == 1 && input.blockShapeY >= 2 && input.blockShapeY <= 128 &&
         (input.blockShapeY & (input.blockShapeY - 1)) == 0);
    const bool mxfp8ShapeSupported =
        input.quantType != 6 || ((input.headDim == 192 || input.headDim == 256) && input.blockShapeX == 1 &&
                                 (input.blockShapeY == 4 || input.blockShapeY == 8 || input.blockShapeY == 16 ||
                                  input.blockShapeY == 32 || input.blockShapeY == 64 || input.blockShapeY == 128));
    if (input.quantType == GBSA_QUANT_TYPE_A4C4 && result.groupSize <= 16 &&
        (input.headDim == 128 || input.headDim == 256) && input.blockIndexStride <= 64 &&
        input.qBlockStorageNum * input.numKvHeads < input.aicCoreNum) {
        return false;
    }
    const bool fdShapeSupported =
        mxfp4ShapeSupported && mxfp8ShapeSupported && input.headDim > 0 && input.headDim <= 512 &&
        input.blockIndexStride >= 12 && result.groupSize > 0 && result.groupSize <= 128 && result.saTotalTaskNum > 0 &&
        static_cast<uint64_t>(result.saTotalTaskNum) * 10U < static_cast<uint64_t>(input.aicCoreNum) * 3U;
    if (input.maskType == 3 || !fdShapeSupported || totalSplitTaskNum <= result.saUsedCoreNum || totalCost == 0U ||
        totalValidBlockNum == 0U) {
        return false;
    }
    if (IsMxQuantType(input.quantType)) {
        // The complete MXFP8 pipeline computes KV512/KV256 tiles rather than one
        // micro-block per tile. Do not pay the global barrier/combine cost
        // when the existing base tasks already cover this amount of work.
        // Use effective counts, never the physical sparse-index capacity.
        const uint64_t tileTokens = input.quantType == GBSA_QUANT_TYPE_MXFP8 ?
                                        GbsaKernelArch35::Mxfp8Descriptor::KvTile(result.groupSize) :
                                        (result.groupSize <= 32 ? 512U : (result.groupSize <= 64 ? 256U : 128U));
        uint64_t selectedTokens = 0U;
        if (MulOverflow(totalValidBlockNum, static_cast<uint64_t>(input.blockShapeY), selectedTokens) ||
            (input.quantType == GBSA_QUANT_TYPE_MXFP8 && input.residualPaddingTokens > selectedTokens)) {
            return false;
        }
        if (input.quantType == GBSA_QUANT_TYPE_MXFP8) {
            selectedTokens -= input.residualPaddingTokens;
        }
        const uint64_t tileWork = (selectedTokens + tileTokens - 1U) / tileTokens;
        if (tileWork <= static_cast<uint64_t>(result.saUsedCoreNum)) {
            return false;
        }
    }
    return true;
}

inline BSAScheduleStatus BuildDecodeCoreSchedules(ScheduleResult& result, int64_t totalSplitTaskNum)
{
    for (int64_t coreIdx = 0; coreIdx < result.fdActiveCoreNum; ++coreIdx) {
        DecodeSchedule& schedule = result.decodeSchedules[static_cast<size_t>(coreIdx)];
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
        if (result.combineTaskNum >=
            static_cast<int64_t>(result.isArch92 ? ARCH92_MAX_COMBINE_TASKS : MAX_COMBINE_TASK_NUM)) {
            return BSAScheduleStatus::BSA_SCHEDULE_TOO_LARGE;
        }
        CombineSchedule& combine = result.combineSchedules[static_cast<size_t>(result.combineTaskNum++)];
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

// MXFP4 keeps group32 quantization and PA pair ordering within descriptor
// groups. Partition these units, but encode the same sparse-list block coordinates
// as the other kernels. The protocol capacity is independent of physical cores.
inline BSAScheduleStatus BuildMxfp4DecodeSchedule(const ScheduleInput& input, ScheduleResult& result)
{
    using namespace optiling::generic_block_sparse_attention_metadata;
    if (input.headDim > 256 || result.saTotalTaskNum > MAX_COMBINE_TASK_NUM) {
        return BSAScheduleStatus::BSA_SUCCESS;
    }
    const int64_t kvTile = result.groupSize <= 32 ? 512 : (result.groupSize <= 64 ? 256 : 128);
    // Metadata is shared by dense and PA inputs. The conservative PA group
    // boundary is 256 tokens for D128/256, otherwise 128; never exceed KV tile.
    const int64_t descriptorRows = input.headDim == 128 || input.headDim == 256 ? 256 : 128;
    const int64_t blocksPerGroup = std::max<int64_t>(std::min(kvTile, descriptorRows) / input.blockShapeY, 1);
    std::vector<int64_t> groupPrefix(static_cast<size_t>(result.saTotalTaskNum) + 1U, 0);
    for (int64_t task = 0; task < result.saTotalTaskNum; ++task) {
        groupPrefix[task + 1] =
            groupPrefix[task] + CeilDiv(std::max<int64_t>(input.validBlockNums[task], 1), blocksPerGroup);
    }
    const int64_t coreLimit = std::min<int64_t>(input.aicCoreNum, MAX_FD_ACTIVE_CORE_NUM);
    const int64_t groupsPerCore = CeilDiv(groupPrefix.back(), coreLimit);
    const int64_t activeCores = CeilDiv(groupPrefix.back(), groupsPerCore);
    if (activeCores <= result.saUsedCoreNum) {
        return BSAScheduleStatus::BSA_SUCCESS;
    }
    result.fdActiveCoreNum = activeCores;
    for (int64_t core = 0; core < activeCores; ++core) {
        const int64_t first = core * groupsPerCore;
        const int64_t end = std::min(first + groupsPerCore, groupPrefix.back());
        const int64_t firstTask =
            std::upper_bound(groupPrefix.begin(), groupPrefix.end(), first) - groupPrefix.begin() - 1;
        const int64_t lastTask =
            std::upper_bound(groupPrefix.begin(), groupPrefix.end(), end - 1) - groupPrefix.begin() - 1;
        auto& schedule = result.decodeSchedules[core];
        schedule.baseTaskStart = firstTask;
        schedule.baseTaskEnd = lastTask + 1;
        schedule.firstBlockStart = (first - groupPrefix[firstTask]) * blocksPerGroup;
        schedule.lastBlockEnd = std::min((end - groupPrefix[lastTask]) * blocksPerGroup,
                                         std::max<int64_t>(input.validBlockNums[lastTask], 1));
        // This header is a maximum raw-block budget; consumers use the exact
        // per-core ranges, including variable topk and empty tasks.
        result.decodePerCoreTaskNum =
            std::max(result.decodePerCoreTaskNum, result.blockPrefix[lastTask] + schedule.lastBlockEnd -
                                                      result.blockPrefix[firstTask] - schedule.firstBlockStart);
    }
    for (int64_t task = 0; task < result.saTotalTaskNum; ++task) {
        const int64_t firstCore = groupPrefix[task] / groupsPerCore;
        const int64_t lastCore = (groupPrefix[task + 1] - 1) / groupsPerCore;
        if (firstCore == lastCore) {
            continue;
        }
        auto& combine = result.combineSchedules[result.combineTaskNum++];
        combine.baseTask = task;
        combine.firstCore = firstCore;
        combine.partialStart = result.fdPartialTaskNum;
        combine.partialCount = lastCore - firstCore + 1;
        result.fdPartialTaskNum += combine.partialCount;
    }
    result.fdScheduleFlags |= FD_SCHEDULE_ENABLED;
    return BSAScheduleStatus::BSA_SUCCESS;
}

} // namespace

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

inline BSAScheduleStatus BuildMxfp8DecodeSchedule(const ScheduleInput& input, ScheduleResult& result)
{
    using namespace optiling::generic_block_sparse_attention_metadata;
    if (input.headDim > 256 || result.saTotalTaskNum > MAX_COMBINE_TASK_NUM) {
        return BSAScheduleStatus::BSA_SUCCESS;
    }
    const int64_t kvTile = GbsaKernelArch35::Mxfp8Descriptor::KvTile(result.groupSize);
    // Metadata is shared by dense and PA inputs. The conservative PA group
    // boundary is 128 tokens for KV256; KV512 uses 256 for D256, otherwise 128.
    const int64_t descriptorRows = GbsaKernelArch35::Mxfp8Descriptor::Rows(input.headDim, true, kvTile);
    const int64_t blocksPerGroup = std::max<int64_t>(std::min(kvTile, descriptorRows) / input.blockShapeY, 1);
    std::vector<int64_t> groupPrefix(static_cast<size_t>(result.saTotalTaskNum) + 1U, 0);
    for (int64_t task = 0; task < result.saTotalTaskNum; ++task) {
        groupPrefix[task + 1] =
            groupPrefix[task] + CeilDiv(std::max<int64_t>(input.validBlockNums[task], 1), blocksPerGroup);
    }
    const int64_t coreLimit = std::min<int64_t>(input.aicCoreNum, MAX_FD_ACTIVE_CORE_NUM);
    const int64_t groupsPerCore = CeilDiv(groupPrefix.back(), coreLimit);
    const int64_t activeCores = CeilDiv(groupPrefix.back(), groupsPerCore);
    if (activeCores <= result.saUsedCoreNum) {
        return BSAScheduleStatus::BSA_SUCCESS;
    }
    result.fdActiveCoreNum = activeCores;
    for (int64_t core = 0; core < activeCores; ++core) {
        const int64_t first = core * groupsPerCore;
        const int64_t end = std::min(first + groupsPerCore, groupPrefix.back());
        const int64_t firstTask =
            std::upper_bound(groupPrefix.begin(), groupPrefix.end(), first) - groupPrefix.begin() - 1;
        const int64_t lastTask =
            std::upper_bound(groupPrefix.begin(), groupPrefix.end(), end - 1) - groupPrefix.begin() - 1;
        auto& schedule = result.decodeSchedules[core];
        schedule.baseTaskStart = firstTask;
        schedule.baseTaskEnd = lastTask + 1;
        schedule.firstBlockStart = (first - groupPrefix[firstTask]) * blocksPerGroup;
        schedule.lastBlockEnd = std::min((end - groupPrefix[lastTask]) * blocksPerGroup,
                                         std::max<int64_t>(input.validBlockNums[lastTask], 1));
        // This header is a maximum raw-block budget; consumers use the exact
        // per-core ranges, including variable topk and empty tasks.
        result.decodePerCoreTaskNum =
            std::max(result.decodePerCoreTaskNum, result.blockPrefix[lastTask] + schedule.lastBlockEnd -
                                                      result.blockPrefix[firstTask] - schedule.firstBlockStart);
    }
    for (int64_t task = 0; task < result.saTotalTaskNum; ++task) {
        const int64_t firstCore = groupPrefix[task] / groupsPerCore;
        const int64_t lastCore = (groupPrefix[task + 1] - 1) / groupsPerCore;
        if (firstCore == lastCore) {
            continue;
        }
        auto& combine = result.combineSchedules[result.combineTaskNum++];
        combine.baseTask = task;
        combine.firstCore = firstCore;
        combine.partialStart = result.fdPartialTaskNum;
        combine.partialCount = lastCore - firstCore + 1;
        result.fdPartialTaskNum += combine.partialCount;
    }
    result.fdScheduleFlags |= FD_SCHEDULE_ENABLED;
    return BSAScheduleStatus::BSA_SUCCESS;
}

inline BSAScheduleStatus BuildSchedule(const ScheduleInput& input, ScheduleResult& result)
{
    using namespace optiling::generic_block_sparse_attention_metadata;
    result = {};
    if (!IsScheduleInputValid(input)) {
        return BSAScheduleStatus::BSA_INVALID_PARAM;
    }
    result.isArch92 = input.arch == GbsaSchedule::ScheduleArch::ARCH92;
    result.configSignature = static_cast<int64_t>(CalculateConfigSignature(input));
    result.fdScheduleFlags = static_cast<int64_t>(FD_ACTUAL_BLOCK_PREFIX);
    BSAScheduleStatus status = BuildSaTaskInfo(input, result);
    if (status != BSAScheduleStatus::BSA_SUCCESS) {
        return status;
    }
    uint64_t totalCost = 0U;
    uint64_t totalValidBlockNum = 0U;
    status = BuildBlockPrefix(input, result, totalCost, totalValidBlockNum);
    if (status != BSAScheduleStatus::BSA_SUCCESS) {
        return status;
    }
    const int64_t totalSplitTaskNum = result.blockPrefix.back();
    result.fdTotalFlatTaskNum = totalSplitTaskNum;
    if (!ShouldBuildDecodeSchedule(input, result, totalCost, totalValidBlockNum)) {
        return BSAScheduleStatus::BSA_SUCCESS;
    }
    if (input.quantType == GBSA_QUANT_TYPE_A4C4) {
        return BuildMxfp4DecodeSchedule(input, result);
    }
    if (input.quantType == GBSA_QUANT_TYPE_MXFP8) {
        return BuildMxfp8DecodeSchedule(input, result);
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
    const uint32_t coreLimit = result.isArch92 ? ARCH92_MAX_DECODE_CORES : MAX_DECODE_CORE_NUM;
    const uint32_t combineLimit = result.isArch92 ? ARCH92_MAX_COMBINE_TASKS : MAX_COMBINE_TASK_NUM;
    const bool extended = result.isArch92 && result.fdActiveCoreNum > static_cast<int64_t>(FD_SCHEDULE_SLOTS);
    const int64_t partialLimit = result.isArch92 ? ARCH92_MAX_DECODE_CORES + ARCH92_MAX_COMBINE_TASKS - 1 :
                                                   static_cast<int64_t>(FD_PARTIAL_SLOTS);
    if (metadata == nullptr || metadataElementNum < METADATA_TOTAL_SIZE || result.fdActiveCoreNum < 0 ||
        result.fdActiveCoreNum > static_cast<int64_t>(coreLimit) || result.combineTaskNum < 0 ||
        result.combineTaskNum > static_cast<int64_t>(combineLimit) || result.fdPartialTaskNum < 0 ||
        result.fdPartialTaskNum > partialLimit || result.fdTotalFlatTaskNum < 0) {
        return BSAScheduleStatus::BSA_METADATA_TOO_SMALL;
    }
    std::fill(metadata, metadata + METADATA_TOTAL_SIZE, 0);
    metadata[MAGIC_INDEX] = METADATA_MAGIC;
    metadata[VERSION_INDEX] = METADATA_VERSION;
    metadata[METADATA_USED_SIZE_INDEX] = static_cast<MetadataType>(extended ? ARCH92_USED_SIZE : METADATA_USED_SIZE);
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

    for (uint32_t coreIdx = 0; coreIdx < static_cast<uint32_t>(result.fdActiveCoreNum); ++coreIdx) {
        const DecodeSchedule& schedule = result.decodeSchedules[coreIdx];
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
