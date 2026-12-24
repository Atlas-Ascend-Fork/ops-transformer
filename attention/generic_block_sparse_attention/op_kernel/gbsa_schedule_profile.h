/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GBSA_SCHEDULE_PROFILE_H
#define GBSA_SCHEDULE_PROFILE_H

#include <cstdint>

#if defined(__CCE_AICORE__)
#define GBSA_SCHEDULE_INLINE __aicore__ inline
#else
#define GBSA_SCHEDULE_INLINE inline
#endif

// Zero-dependency scheduling profile shared by Host tiling, ACLNN, AICPU scheduler, and device kernels.
namespace GbsaSchedule {

constexpr int64_t QUANT_NONE = 0;
constexpr int64_t QUANT_A4C4 = 4;
constexpr int64_t QUANT_FP8 = 5;
constexpr int64_t QUANT_MXFP8 = 6;
constexpr int64_t QUANT_INT8 = 7;
constexpr int64_t QUANT_A8C4 = 8;

constexpr int64_t MASK_UNION = 3;

enum class ScheduleArch : int64_t {
    LEGACY = 0, // Unspecified non-unified target.
    ARCH22 = 1, // Atlas A2/A3 (DAV_2201: Ascend 910B / 910_93).
    ARCH35 = 2, // Ascend 950 (DAV_3510).
    ARCH92 = 3, // Ascend 960, legacy FD with up to 64 producers.
};

// Note: Updating core counts, L1 split limits, Q-stripe thresholds, partial workspace budget, or expanding
// supported headDim (> 256) / groupSize (> 128) requires re-verifying both the Torch extension's
// _metadata_capacity() and the ACLNN recommended metadata formula max(1024, 1024 * numKvHeads * (B + ceil(Tq / 4096))).
constexpr uint32_t LEGACY_MAX_AIC_CORES = 36U;
constexpr uint32_t ARCH35_NONQUANT_MAX_HEAD_DIM = 256U;
constexpr uint32_t UNIFIED_MAX_CORES = 38U;
constexpr uint32_t UNIFIED_MAX_L1_SPLIT = 8U;
constexpr int64_t UNIFIED_L1_MIN_REUSE = 8;
constexpr uint64_t UNIFIED_L1_STRIPE_TARGET_REUSE = 64ULL;
constexpr uint32_t UNIFIED_Q_STRIPE_MIN_UNITS = 4096U;
constexpr uint32_t UNIFIED_L2_SYNC_MIN_ROWS = 2048U;
constexpr uint32_t UNIFIED_L2_STRIPE_MAX_UNITS = 8192U;
constexpr uint64_t UNIFIED_L1_MIN_KV_TO_PARTIAL_RATIO = 6ULL;
constexpr uint64_t UNIFIED_KV_L2_BUDGET_BYTES = 32ULL * 1024ULL * 1024ULL;
constexpr uint64_t UNIFIED_MQA_KV_L2_BUDGET_BYTES = 64ULL * 1024ULL * 1024ULL;
constexpr uint64_t UNIFIED_MAX_L1_PARTIAL_WORKSPACE_BYTES = 256ULL * 1024ULL * 1024ULL;

// Arch22 scheduling thresholds: MQA (numKvHeads=1) shares one KV head across cores
// and uses a larger KV working-set budget than multi-head GQA.
constexpr uint64_t ARCH22_KV_L2_BUDGET_BYTES = 64ULL * 1024ULL * 1024ULL;
constexpr uint64_t ARCH22_MQA_KV_L2_BUDGET_BYTES = 128ULL * 1024ULL * 1024ULL;
constexpr int64_t ARCH22_L2_NO_SPLIT_SLACK_DIV = 10;
constexpr int64_t ARCH22_L2_NO_SPLIT_FIXED_TILES = 4;
constexpr int64_t ARCH22_L2_WHOLE_ROW_FIXED_QUARTER_TILES = 3;
constexpr int64_t ARCH22_UNION_L2_WHOLE_ROW_FIXED_QUARTER_TILES = 4;
constexpr int64_t ARCH22_INT8_L2_WHOLE_ROW_FIXED_QUARTER_TILES = 8;
constexpr uint32_t ARCH22_INT8_MAX_GROUP_SIZE = 16U;
constexpr uint32_t ARCH22_Q_STRIPE_MIN_UNITS = 8192U;
constexpr uint32_t ARCH22_L2_SYNC_MIN_ROWS = 4096U;
constexpr uint32_t ARCH22_L2_STRIPE_MAX_UNITS = 16384U;
// Arch22 Regular (FP16/BF16) L1 streaming-merge thresholds.
// Enable L1 KV chunking for larger head dimensions (D > 128) where KV traffic dominates per-query compute.
constexpr uint32_t ARCH22_L1_AUTO_MIN_HEAD_DIM = 129U;
constexpr uint32_t ARCH22_L1_MAX_SPLIT = 8U;
constexpr uint64_t ARCH22_L1_STRIPE_TARGET_REUSE = 64ULL;
constexpr uint64_t ARCH22_L1_MAX_PARTIAL_WORKSPACE_BYTES = 256ULL * 1024ULL * 1024ULL;

struct PathScheduleProfile {
    bool usesUnifiedSections = false;
    bool allowL1 = false;
    bool supportsPackedCountRange = false;
    uint32_t maxCores = LEGACY_MAX_AIC_CORES;
    uint32_t maxGroupSize = 128U;
    uint32_t kvTileTokens = 128U;
    uint32_t qUnitTokens = 1U;
    uint32_t l1MaxBlockShapeY = 0U;
    uint32_t l1MaxSplit = UNIFIED_MAX_L1_SPLIT;
    uint64_t l1StripeTargetReuse = UNIFIED_L1_STRIPE_TARGET_REUSE;
    uint64_t l1MaxPartialWorkspaceBytes = UNIFIED_MAX_L1_PARTIAL_WORKSPACE_BYTES;
    uint64_t l2BudgetBytes = UNIFIED_KV_L2_BUDGET_BYTES;
    int64_t l2NoSplitSlackDiv = 0;
    int64_t l2NoSplitFixedTiles = 0;
    // Per-row fixed overhead in quarter KV-tiles for whole-row L2 load balancing (0 => pure KV tile count).
    int64_t l2WholeRowFixedQuarterTiles = 0;
    uint32_t qStripeMinUnits = UNIFIED_Q_STRIPE_MIN_UNITS;
    uint32_t l2SyncMinRows = UNIFIED_L2_SYNC_MIN_ROWS;
    uint32_t l2StripeMaxUnits = UNIFIED_L2_STRIPE_MAX_UNITS;
    uint64_t kvTokenBytes = 0ULL;
    uint64_t partialOBytesPerUnit = 0ULL;
};

GBSA_SCHEDULE_INLINE constexpr int64_t QUnitsForRows(const PathScheduleProfile& profile, int64_t rows)
{
    const int64_t unit = profile.qUnitTokens > 0U ? static_cast<int64_t>(profile.qUnitTokens) : 1;
    return rows == 0 ? 0 : (rows - 1) / unit + 1;
}

// Keep the profile's trigger width unless a positive partial-slot bound is smaller.
GBSA_SCHEDULE_INLINE constexpr int64_t MinQStripeUnits(const PathScheduleProfile& profile, uint64_t partialSlots = 0ULL)
{
    const int64_t units = QUnitsForRows(profile, profile.qStripeMinUnits);
    if (partialSlots > 0ULL && partialSlots < static_cast<uint64_t>(units)) {
        return static_cast<int64_t>(partialSlots);
    }
    return units;
}

GBSA_SCHEDULE_INLINE constexpr bool AllowsL1BlockShapeY(const PathScheduleProfile& profile, uint64_t blockShapeY)
{
    return blockShapeY == 0ULL || profile.l1MaxBlockShapeY == 0U ||
           blockShapeY <= static_cast<uint64_t>(profile.l1MaxBlockShapeY);
}

GBSA_SCHEDULE_INLINE constexpr bool IsArch35OnlyQuant(int64_t quantType)
{
    return quantType == QUANT_A4C4 || quantType == QUANT_MXFP8 || quantType == QUANT_A8C4;
}

GBSA_SCHEDULE_INLINE constexpr bool UsesUnifiedSections(int64_t quantType, int64_t maskType = 0,
                                                        ScheduleArch arch = ScheduleArch::LEGACY)
{
    if (IsArch35OnlyQuant(quantType)) {
        return maskType != MASK_UNION;
    }
    if (arch == ScheduleArch::ARCH35) {
        return quantType == QUANT_FP8 || quantType == QUANT_NONE;
    }
    if (arch == ScheduleArch::ARCH22) {
        // Arch22 unified paths: Regular (FP16/BF16), Union (maskType=3, FP16/BF16), and INT8 Full-Quant (non-Union).
        return quantType == QUANT_NONE || (quantType == QUANT_INT8 && maskType != MASK_UNION);
    }
    return false;
}

GBSA_SCHEDULE_INLINE constexpr bool UsesArch22Profile(int64_t quantType, ScheduleArch arch)
{
    return arch == ScheduleArch::ARCH22 && !IsArch35OnlyQuant(quantType);
}

GBSA_SCHEDULE_INLINE constexpr uint32_t UnifiedMaxCores(int64_t quantType, ScheduleArch arch)
{
    return UsesArch22Profile(quantType, arch) ? LEGACY_MAX_AIC_CORES : UNIFIED_MAX_CORES;
}

// Regular uses one Q token per unit. Union shares the 128 rows across the tokens in a unit.
GBSA_SCHEDULE_INLINE constexpr uint32_t UnifiedMaxGroupSize(int64_t quantType, uint32_t qUnitTokens)
{
    switch (quantType) {
        case QUANT_INT8:
            return ARCH22_INT8_MAX_GROUP_SIZE;
        case QUANT_MXFP8:
            return 64U;
        case QUANT_A4C4:
            return 16U;
        case QUANT_A8C4:
            return 32U;
        default:
            return qUnitTokens > 1U ? 128U / qUnitTokens : 128U;
    }
}

GBSA_SCHEDULE_INLINE constexpr uint32_t CalcArch35BaseKvTileTokens(uint32_t tileGroupSize, uint32_t headDim)
{
    if (headDim <= 256U) {
        return tileGroupSize <= 32U ? 512U : (tileGroupSize <= 64U ? 256U : 128U);
    }
    return tileGroupSize <= 16U ? 384U : (tileGroupSize <= 32U ? 256U : 128U);
}

// Arch35 non-quant and FP8 use G query rows for Regular and G * blockShapeX for Union.
GBSA_SCHEDULE_INLINE constexpr uint32_t CalcArch35KvTileTokens(uint32_t tileGroupSize, uint32_t headDim,
                                                               int64_t maskType, int64_t quantType,
                                                               int64_t softmaxPrecision)
{
    if (maskType == MASK_UNION && quantType == QUANT_FP8) {
        return tileGroupSize > 64U ? 256U : 128U;
    }
    const uint32_t tile = CalcArch35BaseKvTileTokens(tileGroupSize, headDim);
    // SoftmaxUnion needs extra UB for the exact mask at large head dimensions.
    if (maskType == MASK_UNION && headDim > 128U && tile > 256U) {
        return tile / 2U;
    }
    // Low-precision Regular Softmax supports at most 256 columns.
    return softmaxPrecision == 1 && tile > 256U ? 256U : tile;
}

GBSA_SCHEDULE_INLINE constexpr bool IsArch22Int8HeadDimSupported(int64_t headDim)
{
    return headDim == 128 || headDim == 256;
}

GBSA_SCHEDULE_INLINE constexpr bool IsArch22Int8BlockYSupported(int64_t blockShapeY)
{
    return blockShapeY >= 4 && blockShapeY <= 128 && (blockShapeY & (blockShapeY - 1)) == 0;
}

GBSA_SCHEDULE_INLINE constexpr uint32_t CalcArch22RegularKvTileTokens(uint32_t groupSize, uint32_t headDim)
{
    return (groupSize <= 16U && headDim <= 256U) ? 512U : 256U;
}

GBSA_SCHEDULE_INLINE constexpr uint32_t CalcArch22UnionKvTileTokens(uint32_t headDim)
{
    // At D=256 the Arch22 union kernel shares the second K buffer with P.
    return (headDim <= 128U || headDim == 256U) ? 512U : 256U;
}

GBSA_SCHEDULE_INLINE constexpr PathScheduleProfile GetScheduleProfile(int64_t quantType, uint32_t groupSize,
                                                                      uint32_t headDim, int64_t maskType = 0,
                                                                      ScheduleArch arch = ScheduleArch::LEGACY,
                                                                      uint32_t numKvHeads = 0U,
                                                                      uint32_t blockShapeX = 0U,
                                                                      int64_t softmaxPrecision = 0)
{
    PathScheduleProfile profile{};
    if (!UsesUnifiedSections(quantType, maskType, arch)) {
        return profile;
    }
    const bool isUnion = maskType == MASK_UNION;
    profile.usesUnifiedSections = true;
    profile.qUnitTokens = isUnion ? (blockShapeX > 0U ? blockShapeX : 8U) : 1U;
    profile.maxCores = UnifiedMaxCores(quantType, arch);
    profile.maxGroupSize = UnifiedMaxGroupSize(quantType, profile.qUnitTokens);
    profile.partialOBytesPerUnit = static_cast<uint64_t>(groupSize) * profile.qUnitTokens * headDim * sizeof(float);
    if (UsesArch22Profile(quantType, arch)) {
        profile.allowL1 = false;
        profile.l2BudgetBytes = numKvHeads == 1U ? ARCH22_MQA_KV_L2_BUDGET_BYTES : ARCH22_KV_L2_BUDGET_BYTES;
        profile.l2NoSplitSlackDiv = ARCH22_L2_NO_SPLIT_SLACK_DIV;
        profile.l2NoSplitFixedTiles = ARCH22_L2_NO_SPLIT_FIXED_TILES;
        profile.l2WholeRowFixedQuarterTiles = ARCH22_L2_WHOLE_ROW_FIXED_QUARTER_TILES;
        profile.qStripeMinUnits = ARCH22_Q_STRIPE_MIN_UNITS;
        profile.l2SyncMinRows = ARCH22_L2_SYNC_MIN_ROWS;
        profile.l2StripeMaxUnits = ARCH22_L2_STRIPE_MAX_UNITS;
        if (quantType == QUANT_INT8) {
            profile.kvTileTokens = 512U;
            profile.l2WholeRowFixedQuarterTiles = ARCH22_INT8_L2_WHOLE_ROW_FIXED_QUARTER_TILES;
            profile.kvTokenBytes = 2ULL * headDim;
        } else if (isUnion) {
            profile.kvTileTokens = CalcArch22UnionKvTileTokens(headDim);
            profile.l2WholeRowFixedQuarterTiles = ARCH22_UNION_L2_WHOLE_ROW_FIXED_QUARTER_TILES;
            profile.kvTokenBytes = 4ULL * headDim;
        } else {
            profile.allowL1 = (headDim >= ARCH22_L1_AUTO_MIN_HEAD_DIM);
            profile.l1MaxSplit = ARCH22_L1_MAX_SPLIT;
            profile.l1StripeTargetReuse = ARCH22_L1_STRIPE_TARGET_REUSE;
            profile.l1MaxPartialWorkspaceBytes = ARCH22_L1_MAX_PARTIAL_WORKSPACE_BYTES;
            profile.kvTileTokens = CalcArch22RegularKvTileTokens(groupSize, headDim);
            profile.kvTokenBytes = 4ULL * headDim;
        }
        return profile;
    }
    profile.l2BudgetBytes = numKvHeads == 1U ? UNIFIED_MQA_KV_L2_BUDGET_BYTES : UNIFIED_KV_L2_BUDGET_BYTES;
    if (quantType == QUANT_MXFP8) {
        profile.allowL1 = true;
        profile.supportsPackedCountRange = true;
        profile.kvTileTokens = groupSize <= 32U ? 512U : 256U;
        profile.l1MaxBlockShapeY = 16U;
        // FP8 K (D) + FP8 V (D) + E8M0 K scale (D/32).
        profile.kvTokenBytes = 2ULL * headDim + headDim / 32U;
    } else if (quantType == QUANT_A4C4) {
        profile.allowL1 = true;
        profile.supportsPackedCountRange = true;
        profile.kvTileTokens = 512U;
        profile.l1MaxBlockShapeY = 8U;
        // FP4 K (D/2) + FP4 V (D/2) + E8M0 K scale (D/32) + E8M0 V scale (D/32 per 64-token pair).
        profile.kvTokenBytes = static_cast<uint64_t>(headDim) + headDim / 16U;
    } else if (quantType == QUANT_A8C4) {
        profile.allowL1 = false;
        profile.kvTileTokens = 512U;
        // FP4 K (D/2) + FP4 V (D/2) + BF16 K/V group-16 scales (2 * (D/16) * 2 = D/4).
        profile.kvTokenBytes = static_cast<uint64_t>(headDim) + headDim / 4U;
    } else {
        const bool isFp8 = quantType == QUANT_FP8;
        profile.allowL1 = true;
        profile.l1MaxBlockShapeY = isUnion ? 8U : (isFp8 ? 16U : 32U);
        profile.kvTileTokens =
            CalcArch35KvTileTokens(groupSize * profile.qUnitTokens, headDim, maskType, quantType, softmaxPrecision);
        profile.kvTokenBytes = (isFp8 ? 2ULL : 4ULL) * headDim;
    }
    return profile;
}

GBSA_SCHEDULE_INLINE constexpr uint64_t MaxSkvInL2Budget(const PathScheduleProfile& profile)
{
    if (profile.kvTokenBytes == 0ULL) {
        return 0ULL;
    }
    return profile.l2BudgetBytes / profile.kvTokenBytes;
}

// Within one unified L2/L3 section, each core touches at most 2 split-row boundaries
// (exact maximum 2 * (aicNum - 1)); reserve 2 * aicNum slots per physical core count.
GBSA_SCHEDULE_INLINE constexpr uint32_t UnifiedMinPartialSlots(uint32_t aicNum)
{
    return 2U * aicNum;
}

// Two Vector sub-blocks share the slot. Union uses SPLIT32, regular paths split rows in half.
GBSA_SCHEDULE_INLINE constexpr uint64_t CalcPartialLseSubStride(uint64_t partialRows, bool split32)
{
    const uint64_t split32Half = ((partialRows + 31ULL) / 32ULL) * 16ULL;
    const uint64_t bank0Rows =
        split32 ? (partialRows < split32Half ? partialRows : split32Half) : (partialRows + 1ULL) / 2ULL;
    return (bank0Rows + 7ULL) / 8ULL * 8ULL;
}

GBSA_SCHEDULE_INLINE constexpr uint64_t CalcPartialBudgetCapSlots(const PathScheduleProfile& profile,
                                                                  uint32_t groupSize, uint32_t headDim)
{
    if (groupSize == 0U || headDim == 0U) {
        return 0ULL;
    }
    const uint64_t unit = profile.qUnitTokens > 0U ? static_cast<uint64_t>(profile.qUnitTokens) : 1ULL;
    const uint64_t partialRows = static_cast<uint64_t>(groupSize) * unit;
    const uint64_t oStride = (static_cast<uint64_t>(headDim) + 15ULL) / 16ULL * 16ULL;
    const uint64_t lseSubStride = CalcPartialLseSubStride(partialRows, unit > 1ULL);
    const uint64_t bytesPerSlot = partialRows * oStride * sizeof(float) + 2ULL * lseSubStride * sizeof(float);
    return bytesPerSlot == 0ULL ? 0ULL : (profile.l1MaxPartialWorkspaceBytes / bytesPerSlot);
}

// Shared static partial-slot capacity for Host tiling and AICPU L1 admission.
// Monotonically non-decreasing in both maxSingleBatchQ and maxSingleBatchKv so
// AICPU runtime max(q, kv) never exceeds Host static capacity.
GBSA_SCHEDULE_INLINE uint32_t CalcPartialCapacity(const PathScheduleProfile& profile, uint64_t maxSingleBatchQ,
                                                  uint64_t maxSingleBatchKv, uint32_t groupSize, uint32_t headDim,
                                                  uint32_t aicNum, uint32_t blockShapeY = 0U)
{
    if (!profile.usesUnifiedSections) {
        return 0U;
    }
    const uint32_t minPartialSlots = UnifiedMinPartialSlots(aicNum);
    const uint64_t unit = profile.qUnitTokens > 0U ? static_cast<uint64_t>(profile.qUnitTokens) : 1ULL;
    const uint64_t maxSingleBatchQUnits = (maxSingleBatchQ + unit - 1ULL) / unit;
    const uint64_t maxSkvInL2 = MaxSkvInL2Budget(profile);
    if (!profile.allowL1 || !AllowsL1BlockShapeY(profile, blockShapeY) || aicNum == 0U || groupSize == 0U ||
        headDim == 0U || maxSkvInL2 == 0ULL || maxSingleBatchQUnits < 2ULL * aicNum || maxSingleBatchKv <= maxSkvInL2) {
        return minPartialSlots;
    }
    const uint64_t maxRawSplits = (maxSingleBatchKv + maxSkvInL2 - 1ULL) / maxSkvInL2;
    const uint64_t maxSplits = maxRawSplits < profile.l1MaxSplit ? maxRawSplits : profile.l1MaxSplit;
    if (maxSplits < 2ULL) {
        return minPartialSlots;
    }
    const uint64_t budgetCapSlots = CalcPartialBudgetCapSlots(profile, groupSize, headDim);
    if (budgetCapSlots == 0ULL) {
        return minPartialSlots;
    }
    // Streaming 2-way L1 merge keeps one accumulator slot per query unit across all KV chunks.
    const uint64_t capped = maxSingleBatchQUnits < budgetCapSlots ? maxSingleBatchQUnits : budgetCapSlots;
    const uint64_t finalSlots = capped > minPartialSlots ? capped : minPartialSlots;
    return finalSlots > static_cast<uint64_t>(INT32_MAX) ? static_cast<uint32_t>(INT32_MAX) :
                                                           static_cast<uint32_t>(finalSlots);
}

} // namespace GbsaSchedule

#undef GBSA_SCHEDULE_INLINE

#endif // GBSA_SCHEDULE_PROFILE_H
