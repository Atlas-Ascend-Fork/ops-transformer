/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GBSA_SCHEDULE_POLICY_H
#define GBSA_SCHEDULE_POLICY_H

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "../../generic_block_sparse_attention/op_kernel/gbsa_schedule_profile.h"

namespace aicpu {
namespace generic_block_sparse_attention_metadata {

namespace Policy {

// Suppress intra-row L2/L3 split when whole-row assignment already keeps peak core load
// within splitPeak (+ profile slack/fixed-tile tolerance on Arch22). On Arch35 both slack
// fields are 0, so splitting triggers whenever it saves at least 1 kvBaseTile on the peak core.
inline int64_t L2NoSplitMaxLoad(const GbsaSchedule::PathScheduleProfile& profile, int64_t splitPeak)
{
    const int64_t slack = profile.l2NoSplitSlackDiv > 0 ? (splitPeak / profile.l2NoSplitSlackDiv) : 0;
    return splitPeak + slack + profile.l2NoSplitFixedTiles;
}

inline int64_t CeilDivI64(int64_t lhs, int64_t rhs)
{
    return lhs == 0 ? 0 : (lhs - 1) / rhs + 1;
}

inline bool IsUnifiedShapeSupported(int64_t quantType, int64_t maskType, int64_t isPackedGQA, int64_t headDim,
                                    int64_t blockShapeY, GbsaSchedule::ScheduleArch arch)
{
    if (isPackedGQA != 1) {
        return false;
    }
    if (quantType == GbsaSchedule::QUANT_MXFP8 || quantType == GbsaSchedule::QUANT_A4C4) {
        return maskType != GbsaSchedule::MASK_UNION && (headDim == 192 || headDim == 256) && blockShapeY >= 4 &&
               blockShapeY <= 128 && (blockShapeY & (blockShapeY - 1)) == 0;
    }
    if (quantType == GbsaSchedule::QUANT_A8C4) {
        return maskType != GbsaSchedule::MASK_UNION && headDim == 128 && blockShapeY == 128;
    }
    if (quantType == GbsaSchedule::QUANT_FP8) {
        return arch == GbsaSchedule::ScheduleArch::ARCH35 && headDim >= 1 && headDim <= 512 && blockShapeY >= 1 &&
               blockShapeY <= 128;
    }
    if (quantType == GbsaSchedule::QUANT_INT8) {
        return arch == GbsaSchedule::ScheduleArch::ARCH22 && (maskType == 0 || maskType == 1) &&
               GbsaSchedule::IsArch22Int8HeadDimSupported(headDim) &&
               GbsaSchedule::IsArch22Int8BlockYSupported(blockShapeY);
    }
    if (quantType == GbsaSchedule::QUANT_NONE) {
        if (arch == GbsaSchedule::ScheduleArch::ARCH35) {
            return headDim >= 1 && headDim <= GbsaSchedule::ARCH35_NONQUANT_MAX_HEAD_DIM && blockShapeY >= 1 &&
                   blockShapeY <= 128;
        }
        if (arch == GbsaSchedule::ScheduleArch::ARCH22) {
            return headDim >= 1 && headDim <= 256 && blockShapeY >= 1 && blockShapeY <= 128 &&
                   (blockShapeY & (blockShapeY - 1)) == 0;
        }
    }
    return false;
}

inline int64_t ShortQUnitsLimit(int64_t aicCoreNum)
{
    return std::max<int64_t>(1, aicCoreNum / 2);
}

inline bool ShouldUseSingleSection(const std::vector<int64_t>& qSeqLens, const std::vector<int64_t>& kvSeqLens,
                                   int64_t aicCoreNum)
{
    if (qSeqLens.empty() || kvSeqLens.empty()) {
        return true;
    }
    return *std::max_element(qSeqLens.begin(), qSeqLens.end()) <= ShortQUnitsLimit(aicCoreNum);
}

inline int64_t HeadKvL2Bytes(const GbsaSchedule::PathScheduleProfile& profile, int64_t kvSeqLen, int64_t maxSkvInBudget)
{
    if (kvSeqLen > maxSkvInBudget) {
        return static_cast<int64_t>(profile.l2BudgetBytes);
    }
    return kvSeqLen * static_cast<int64_t>(profile.kvTokenBytes);
}

struct L1SplitParams {
    uint32_t fullBlocks = 0U;
    uint32_t splitNum = 0U;
    uint32_t splitLen = 0U;

    bool Enabled() const
    {
        return splitNum != 0U;
    }
};

inline L1SplitParams ComputeL1SplitParams(const GbsaSchedule::PathScheduleProfile& profile, int64_t blockShapeY,
                                          int64_t aicCoreNum, int64_t qUnits, int64_t kvSeqLen, int64_t totalBlocks,
                                          uint32_t maxPartialSlots)
{
    const int64_t maxSkvInL2 = static_cast<int64_t>(GbsaSchedule::MaxSkvInL2Budget(profile));
    if (!profile.allowL1 || maxSkvInL2 <= 0 || totalBlocks <= 0 ||
        !GbsaSchedule::AllowsL1BlockShapeY(profile, blockShapeY > 0 ? static_cast<uint64_t>(blockShapeY) : 0ULL) ||
        kvSeqLen <= maxSkvInL2 || qUnits < 2 * aicCoreNum) {
        return {};
    }
    const int64_t fullBlocks64 = CeilDivI64(kvSeqLen, blockShapeY);
    if (fullBlocks64 < 2 || fullBlocks64 > INT32_MAX) {
        return {};
    }
    if (static_cast<uint64_t>(totalBlocks) <
        static_cast<uint64_t>(GbsaSchedule::UNIFIED_L1_MIN_REUSE) * static_cast<uint64_t>(fullBlocks64)) {
        return {};
    }
    const uint32_t fullBlocks = static_cast<uint32_t>(fullBlocks64);
    const uint64_t rawSplits = static_cast<uint64_t>(CeilDivI64(kvSeqLen, maxSkvInL2));
    if (qUnits <= 0 || static_cast<uint64_t>(qUnits) > static_cast<uint64_t>(maxPartialSlots)) {
        return {};
    }
    uint32_t splitNum =
        static_cast<uint32_t>(std::min<uint64_t>({rawSplits, fullBlocks, static_cast<uint64_t>(profile.l1MaxSplit)}));
    // Align chunk length to PA pageSize=128 tokens when blockShapeY divides 128.
    const uint32_t blocksPerPage =
        (128U % static_cast<uint32_t>(blockShapeY) == 0U) ? (128U / static_cast<uint32_t>(blockShapeY)) : 1U;
    uint32_t splitLen = static_cast<uint32_t>(CeilDivI64(fullBlocks, splitNum));
    const uint64_t alignedLen =
        ((static_cast<uint64_t>(splitLen) + blocksPerPage - 1ULL) / blocksPerPage) * blocksPerPage;
    if (alignedLen < fullBlocks) {
        const uint32_t alignedSplits = static_cast<uint32_t>(CeilDivI64(fullBlocks, static_cast<int64_t>(alignedLen)));
        if (alignedSplits >= 2U) {
            splitLen = static_cast<uint32_t>(alignedLen);
            splitNum = alignedSplits;
        }
    }
    // Gate L1 when bypassed partialO HBM roundtrip traffic outweighs KV savings.
    if (profile.partialOBytesPerUnit > 0ULL) {
        __extension__ using Uint128 = unsigned __int128;
        const Uint128 kvAccessBytes = static_cast<Uint128>(static_cast<uint64_t>(totalBlocks)) *
                                      static_cast<uint64_t>(blockShapeY) * profile.kvTokenBytes;
        const Uint128 minKvBytes = static_cast<Uint128>(GbsaSchedule::UNIFIED_L1_MIN_KV_TO_PARTIAL_RATIO) *
                                   static_cast<uint64_t>(qUnits) * (2ULL * profile.partialOBytesPerUnit) *
                                   static_cast<uint64_t>(splitNum - 1U);
        if (kvAccessBytes < minKvBytes) {
            return {};
        }
    }
    return {fullBlocks, splitNum, splitLen};
}

inline int64_t CausalPrefixBoundary(const GbsaSchedule::PathScheduleProfile& profile, int64_t maskType, int64_t qUnits,
                                    int64_t kvSeqLen)
{
    if (maskType != 1 || qUnits <= 0 || kvSeqLen <= 0) {
        return 0;
    }
    const int64_t maxSkvInL2 = static_cast<int64_t>(GbsaSchedule::MaxSkvInL2Budget(profile));
    return std::clamp<int64_t>(maxSkvInL2 - (kvSeqLen - qUnits), 0, qUnits);
}

inline bool ShouldStripeHead(const GbsaSchedule::PathScheduleProfile& profile, int64_t maskType, int64_t qUnits,
                             int64_t kvSeqLen, uint32_t maxPartialSlots, bool canChunk, int64_t blockShapeY = 0)
{
    if (qUnits <= GbsaSchedule::MinQStripeUnits(profile)) {
        return false;
    }
    const int64_t maxSkvInL2 = static_cast<int64_t>(GbsaSchedule::MaxSkvInL2Budget(profile));
    const int64_t prefixBoundary = CausalPrefixBoundary(profile, maskType, qUnits, kvSeqLen);
    const bool needsCausalPrefix = kvSeqLen > maxSkvInL2 / 2 && prefixBoundary > 0;
    const bool exceedsPartialCap =
        canChunk && maxPartialSlots > 0U && static_cast<uint64_t>(qUnits) > static_cast<uint64_t>(maxPartialSlots);
    const bool allowL1 = profile.allowL1 && GbsaSchedule::AllowsL1BlockShapeY(
                                                profile, blockShapeY > 0 ? static_cast<uint64_t>(blockShapeY) : 0ULL);
    const bool needsL1Stripe = exceedsPartialCap && allowL1 && kvSeqLen > maxSkvInL2;
    return needsCausalPrefix || needsL1Stripe;
}

inline int64_t ComputeL2StripeUnits(const GbsaSchedule::PathScheduleProfile& profile)
{
    const int64_t maxSkvInL2 = static_cast<int64_t>(GbsaSchedule::MaxSkvInL2Budget(profile));
    return std::clamp(GbsaSchedule::QUnitsForRows(profile, maxSkvInL2 / 8),
                      GbsaSchedule::QUnitsForRows(profile, profile.l2SyncMinRows),
                      GbsaSchedule::QUnitsForRows(profile, profile.l2StripeMaxUnits));
}

inline int64_t ComputeL1StripeUnits(const GbsaSchedule::PathScheduleProfile& profile, int64_t blockShapeY,
                                    int64_t qUnits, int64_t kvSeqLen, int64_t totalBlocks, uint32_t maxPartialSlots)
{
    const int64_t cap = std::max<int64_t>(1, static_cast<int64_t>(maxPartialSlots));
    const int64_t minStripe = GbsaSchedule::MinQStripeUnits(profile, static_cast<uint64_t>(cap));
    if (totalBlocks <= 0 || qUnits <= 0 || blockShapeY <= 0 || kvSeqLen <= 0) {
        return minStripe;
    }
    const int64_t fullBlocks = CeilDivI64(kvSeqLen, blockShapeY);
    __extension__ using Uint128 = unsigned __int128;
    const Uint128 num = static_cast<Uint128>(profile.l1StripeTargetReuse) *
                        static_cast<Uint128>(static_cast<uint64_t>(fullBlocks)) *
                        static_cast<Uint128>(static_cast<uint64_t>(qUnits));
    const Uint128 den = static_cast<Uint128>(static_cast<uint64_t>(totalBlocks));
    const Uint128 raw = (num + den - 1U) / den;
    if (raw >= static_cast<Uint128>(cap)) {
        return cap;
    }
    return std::max<int64_t>(static_cast<int64_t>(raw), minStripe);
}

// Probe whether the rear Q-stripe region [frontEnd, sq) can enter L1 using the exact same
// admission gates as ComputeL1SplitParams (avoiding planning/emission divergence).
inline bool ProbeRearL1Split(const GbsaSchedule::PathScheduleProfile& profile, int64_t blockShapeY, int64_t aicCoreNum,
                             int64_t maskType, int64_t rearRows, int64_t kvSeqLen, int64_t rearBlocks,
                             uint32_t maxPartialSlots)
{
    if (rearRows <= 0 || maxPartialSlots == 0U) {
        return false;
    }
    const int64_t probeUnits = std::min<int64_t>(rearRows, static_cast<int64_t>(maxPartialSlots));
    int64_t probeBlocks = rearBlocks;
    if (probeUnits < rearRows && rearBlocks > 0) {
        __extension__ using Uint128 = unsigned __int128;
        const Uint128 scaled = (static_cast<Uint128>(static_cast<uint64_t>(rearBlocks)) *
                                    static_cast<Uint128>(static_cast<uint64_t>(probeUnits)) +
                                static_cast<Uint128>(static_cast<uint64_t>(rearRows)) - 1U) /
                               static_cast<Uint128>(static_cast<uint64_t>(rearRows));
        probeBlocks = static_cast<int64_t>(scaled);
    }
    const auto canSplit = [&](int64_t kvLen) {
        return ComputeL1SplitParams(profile, blockShapeY, aicCoreNum, probeUnits, kvLen, probeBlocks, maxPartialSlots)
            .Enabled();
    };
    if (canSplit(kvSeqLen)) {
        return true;
    }
    // For causal prefill, effKv ramps from maxSkvInL2 + 1 up to kvSeqLen; earlier rear stripes
    // have fewer KV chunks (easier partialO / reuse gates) than the tail at kvSeqLen.
    const int64_t maxSkvInL2 = static_cast<int64_t>(GbsaSchedule::MaxSkvInL2Budget(profile));
    return maskType == 1 && kvSeqLen > maxSkvInL2 + 1 && canSplit(maxSkvInL2 + 1);
}

} // namespace Policy

} // namespace generic_block_sparse_attention_metadata
} // namespace aicpu

#endif // GBSA_SCHEDULE_POLICY_H
