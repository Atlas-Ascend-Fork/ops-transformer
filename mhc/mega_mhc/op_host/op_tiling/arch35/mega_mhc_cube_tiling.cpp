/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "mega_mhc_cube_tiling.h"
#include "mega_mhc_tiling_utils.h"

#include <algorithm>
#include <array>

namespace optiling::mega_mhc {
namespace {

// Small batches need enough callbacks to overlap private epilogues.
constexpr uint64_t kSmallBatchRefinementMaxRows = 1024U;
// Uneven two-wave schedules need three progress panels.
constexpr uint64_t kMinShallowUnevenTwoWavePanels = 3U;
// Bound producer rows carried by a single-wave epilogue.
constexpr uint64_t kMaxSingleWaveProducerRows = 4U;
constexpr uint64_t kMAlign = 16;
constexpr uint64_t kPairSize = 2U;
constexpr uint64_t kReadWritePassCount = 2U;
constexpr uint64_t kTilingCostComponentCount = 12U;
constexpr uint64_t kMaxShallowPrologueWaves = 12U;
constexpr uint64_t kMinShallowProloguePanels = 5U;
constexpr uint64_t kMinShallowMultiWavePanels = 7U;
constexpr uint64_t kMaxShallowPrologueRows = 4U;
constexpr uint64_t kMaxShallowRefinementBaseWaves = 6U;
constexpr uint64_t kMaximumBsMTile = 256U;
constexpr uint64_t kMinimumWaveActiveCores = 4U;
constexpr uint64_t kMinimumNativeFp32MTile = 64U;
constexpr uint64_t kMmadLoadKUnitFp32 = 8U;
constexpr uint64_t kMmadLoadKUnitBf16 = 16U;
constexpr uint64_t kCubeNTile = 32;
constexpr uint64_t kKAlign = 256;
constexpr uint64_t kL1KAlign = 128;
constexpr uint64_t kL0KAlign = 32;
constexpr uint64_t kNzNAlign = 16;
constexpr uint64_t kFp32Bytes = sizeof(float);
constexpr uint64_t kBf16Bytes = sizeof(uint16_t);
constexpr uint64_t kThreeBf16Parts = 3U;
constexpr uint64_t kSequentialPartialK = 1024;
constexpr uint64_t kSequentialPartialThreshold = 2048;
constexpr uint64_t kWaveProjectionElements = 8192;
constexpr uint64_t kWaveHandoffElements = kPairSize * kWaveProjectionElements;
constexpr uint64_t kMinimumOverlapWaveL1Tiles = 6U;

/** Return ceil(value/divisor), with zero for an invalid divisor. */
uint64_t CeilDiv(uint64_t value, uint64_t divisor)
{
    return divisor == 0 ? 0 : value / divisor + static_cast<uint64_t>(value % divisor != 0);
}

/** Round a host-selected element count up to the required hardware alignment. */
uint64_t AlignUp(uint64_t value, uint64_t alignment)
{
    return CeilDiv(value, alignment) * alignment;
}

/** Round a host-selected element count down without crossing its capacity. */
uint64_t AlignDown(uint64_t value, uint64_t alignment)
{
    return alignment == 0U ? 0U : (value / alignment) * alignment;
}

uint64_t OperandABytes(ProjectionMode mode)
{
    return mode == ProjectionMode::THREE_BF16 ? kBf16Bytes : kFp32Bytes;
}

uint64_t OperandBL1Bytes(ProjectionMode mode)
{
    return mode == ProjectionMode::THREE_BF16 ? kThreeBf16Parts * kBf16Bytes : kFp32Bytes;
}

uint64_t OperandBL0Bytes(ProjectionMode mode)
{
    return mode == ProjectionMode::THREE_BF16 ? kBf16Bytes : kFp32Bytes;
}

uint64_t LoadKUnitElements(ProjectionMode mode)
{
    return mode == ProjectionMode::THREE_BF16 ? kMmadLoadKUnitBf16 : kMmadLoadKUnitFp32;
}

/** Check both ping-pong operands against their dedicated per-core L1 budgets. */
bool FitsL1(uint64_t m, uint64_t q, uint64_t l1K, const CubeTilingParams& request)
{
    // l1ABytes/l1BBytes are each operand's complete two-slot budget.
    const uint64_t aBytes = OperandABytes(request.mode);
    const uint64_t bBytes = OperandBL1Bytes(request.mode);
    return kDoubleBufferSlots * m * l1K * aBytes <= request.l1ABytes &&
           kDoubleBufferSlots * AlignUp(q, kNzNAlign) * l1K * bBytes <= request.l1BBytes;
}

/** Limit the number of products accumulated before rounding each saved projection partial. */
uint64_t SelectStagedPartialK(uint64_t rawSplitK, const CubeTilingParams& request)
{
    if (request.wavePartialK != 0U) {
        return request.wavePartialK;
    }
    return rawSplitK >= kSequentialPartialThreshold ? kSequentialPartialK : rawSplitK;
}

/** One legal M/K geometry; no execution-template submode is attached to the choice. */
struct CubeTilingCandidate {
    uint64_t mTile = 0U;
    uint64_t mGrid = 0U;
    uint64_t kGrid = 0U;
    uint64_t rawSplitK = 0U;
    uint64_t l1K = 0U;
    uint64_t waves = 0U;
    uint64_t traffic = 0U;
    uint32_t overlapRows = 0U;
    bool privateEpilogue = false;
    bool perCorePartials = false;
};

/** Select the largest 128-aligned L1 K block within a partial; ordered partials cannot cross tile boundaries. */
uint64_t SelectL1K(uint64_t capacity, uint64_t partialK, bool ordered)
{
    uint64_t l1K = AlignDown(std::min(capacity, partialK), kL1KAlign);
    while (ordered && l1K != 0U && partialK % l1K != 0U) {
        l1K -= kL1KAlign;
    }
    return l1K;
}

struct MkSearchState {
    const CubeTilingParams& request;
    uint64_t active = 0U;
    const CubeTilingCandidate* incumbent = nullptr;
    uint64_t nzN = 0U;
    uint64_t transferBudget = 0U;
    uint64_t producerBytes = 0U;
    uint64_t mCapacity = 0U;
    uint64_t shardAlign = 0U;
    std::array<uint64_t, kTilingCostComponentCount> bestCost{};
    bool hasTiling = false;
    CubeTilingCandidate choice{};
};

bool TryEnablePerCorePartials(const CubeTilingParams& request, const MkSearchState& state, uint64_t waves,
                              uint64_t grid, uint64_t& rawSplitK, uint64_t& partialK, uint64_t& units, uint64_t& kGrid)
{
    if (kGrid < grid && request.wavePipeline && request.mode == ProjectionMode::FP32 && state.incumbent != nullptr &&
        state.incumbent->waves == 1U && waves == kPairSize && request.k % kL1KAlign == 0U &&
        request.k / kL1KAlign >= kPairSize * grid) {
        rawSplitK = kL1KAlign;
        partialK = kL1KAlign;
        units = request.k / kL1KAlign;
        kGrid = grid;
        return true;
    }
    return false;
}

bool FitsPrivateInplaceEpilogue(const CubeTilingParams& request, uint64_t mTile, uint64_t kGrid, uint64_t waves,
                                uint64_t l1K, uint64_t producerRows, uint64_t panels, uint64_t partialGroups,
                                const ProjectionUbTilingInfo& ubTiling, uint64_t producerBytes)
{
    const uint64_t rowsPerTick = panels > 1U ? CeilDiv(producerRows, panels - 1U) : producerRows;
    const uint64_t postBatches = CeilDiv(producerRows, rowsPerTick);
    // Reserve shifted-pre capacity conservatively; the final Host plan checks actual inputs again.
    const uint64_t epilogue = CalcInplaceWaveEpilogueUbSize(request.d, partialGroups, AlignUp(request.q, kNzNAlign),
                                                            producerRows, kGrid, true, request.quantOutput);
    const uint64_t singleStage = CalcProjectionUbSize(l1K, CeilDiv(mTile, kPairSize), 1U, ubTiling.rowStride);
    const uint32_t residualSlots = producerBytes + singleStage + epilogue <= request.ubBytes ? 2U : 1U;
    const uint64_t producer = CalcProducerUbSize(request.d, false, true, 0U, residualSlots);
    const uint64_t extraInput = CalcUbAllocSize(CeilDiv(mTile, kPairSize) * l1K * kBf16Bytes);
    const uint64_t projection =
        producer + singleStage + epilogue <= request.ubBytes ? singleStage : singleStage - extraInput;
    const uint64_t minInplacePanels = CalcMinInplaceWavePanels(waves, producerRows, panels, postBatches);
    return epilogue != 0U && producer + projection + epilogue <= request.ubBytes && panels >= minInplacePanels;
}

bool IsNativeFp32Wave(const CubeTilingParams& request)
{
    return request.wavePipeline && request.mode == ProjectionMode::FP32 && request.fixedMidWaveMTile == 0U;
}

void EvaluateMkGridCandidate(MkSearchState& state, uint64_t mTile, uint64_t mGrid, uint64_t waves, uint64_t grid)
{
    const CubeTilingParams& request = state.request;
    const bool nativeFp32Wave = IsNativeFp32Wave(request);
    uint64_t rawSplitK = AlignUp(CeilDiv(request.k, grid), state.shardAlign);
    uint64_t partialK = SelectStagedPartialK(rawSplitK, request);
    uint64_t units = CeilDiv(request.k, partialK);
    uint64_t kGrid = std::min(grid, units);
    const bool perCorePartials =
        nativeFp32Wave && TryEnablePerCorePartials(request, state, waves, grid, rawSplitK, partialK, units, kGrid);
    if (kGrid == 0U) {
        return;
    }
    if (request.fixedMidWaveMTile != 0U &&
        (mTile != request.fixedMidWaveMTile || kGrid != request.fixedMidWaveKGrid ||
         (request.allowPartialMidWaveGrid ?
              mGrid != std::min(CeilDiv(request.rows, mTile), state.active / request.fixedMidWaveKGrid) :
              mGrid * kGrid != state.active))) {
        return;
    }
    const uint64_t minFp32WaveMTile = kPairSize * MegaMhc::kProjectionBuffers * kGrid;
    if (request.wavePipeline &&
        (mTile % (kPairSize * kGrid) != 0U || (request.mode == ProjectionMode::FP32 && mTile < minFp32WaveMTile))) {
        return;
    }
    const uint64_t ownedUnits = CeilDiv(units, kGrid);
    const uint64_t splitK = ownedUnits * partialK;
    const uint64_t largeCount = units % kGrid == 0U ? kGrid : units % kGrid;
    const uint64_t shortK = units / kGrid * partialK;
    const uint64_t largeBeforeLast = std::min(kGrid - 1U, largeCount);
    const uint64_t lastK = request.k - largeBeforeLast * splitK - (kGrid - 1U - largeBeforeLast) * shortK;
    const uint64_t aBytes = OperandABytes(request.mode);
    const uint64_t bL1Bytes = OperandBL1Bytes(request.mode);
    const uint64_t bL0Bytes = OperandBL0Bytes(request.mode);
    uint64_t l1Capacity = std::min({kSequentialPartialK, request.l1ABytes / (kDoubleBufferSlots * mTile * aBytes),
                                    request.l1BBytes / (kDoubleBufferSlots * state.nzN * bL1Bytes)});
    if (request.wavePipeline) {
        // At least two transfers are needed for the producer/consumer tick handshake.
        l1Capacity = std::min({l1Capacity, state.transferBudget / mTile, lastK / kPairSize});
    }
    const bool recoverSmallBatchOverlap = nativeFp32Wave && state.incumbent != nullptr &&
                                          state.incumbent->overlapRows == 0U && request.mode == ProjectionMode::FP32 &&
                                          request.rows <= kSmallBatchRefinementMaxRows;
    if (recoverSmallBatchOverlap) {
        // Retain enough progress callbacks to carry Post and the private epilogue.
        l1Capacity = std::min(l1Capacity, kL1KAlign);
    }
    const uint64_t l1K = SelectL1K(l1Capacity, partialK, true);
    const uint64_t baseK = AlignDown(std::min({l1K, request.l0ABytes / (kDoubleBufferSlots * mTile * aBytes),
                                               request.l0BBytes / (kDoubleBufferSlots * kCubeNTile * bL0Bytes)}),
                                     kL0KAlign);
    if (l1K == 0U || baseK == 0U || !FitsL1(mTile, request.q, l1K, request)) {
        return;
    }
    const uint64_t residentBL1Tiles = CeilDiv(splitK, l1K);
    const uint64_t residentQuadL1Bytes = MegaMhc::kQuadA1Buffers * AlignUp(mTile, kMAlign) * l1K * kFp32Bytes +
                                         residentBL1Tiles * state.nzN * l1K * kFp32Bytes;
    const bool preferQuadA1 = nativeFp32Wave && request.rows >= MegaMhc::kQuadA1MinRows;
    const uint64_t quadPenalty =
        (preferQuadA1 && residentQuadL1Bytes > request.l1ABytes + request.l1BBytes) ? 1ULL : 0ULL;
    const uint64_t stages =
        request.wavePipeline ? 1U :
                               std::max<uint64_t>(1U, std::min({uint64_t(request.maxReuseMStages), waves,
                                                                request.l0CBytes / (mTile * kCubeNTile * kFp32Bytes)}));
    const uint64_t work = mTile * waves * splitK;
    const uint64_t partialGroups = perCorePartials ? kGrid : units;
    const uint64_t traffic = mGrid * CeilDiv(waves, stages) * request.k * state.nzN * kFp32Bytes +
                             kReadWritePassCount * request.rows * partialGroups * (state.nzN + 1U) * kFp32Bytes;
    const uint64_t producerRows = CeilDiv(mTile, kPairSize * kGrid);
    const uint64_t panels = lastK / l1K;
    const bool shallowPanelsOk =
        panels >= kMinShallowMultiWavePanels || (state.incumbent != nullptr && state.incumbent->waves == 1U &&
                                                 waves == kPairSize && panels >= kMinShallowProloguePanels);
    const bool shallowWave = nativeFp32Wave && state.incumbent != nullptr && mTile == state.incumbent->mTile &&
                             residentQuadL1Bytes <= request.l1ABytes + request.l1BBytes &&
                             waves <= kMaxShallowPrologueWaves && shallowPanelsOk && lastK == splitK &&
                             producerRows <= kMaxShallowPrologueRows;
    const bool shallowUnevenTwoWave = perCorePartials && nativeFp32Wave && state.incumbent != nullptr &&
                                      state.incumbent->waves == 1U && waves == kPairSize &&
                                      mTile == state.incumbent->mTile &&
                                      residentQuadL1Bytes <= request.l1ABytes + request.l1BBytes &&
                                      panels >= kMinShallowUnevenTwoWavePanels && producerRows <= kPairSize;
    if (state.incumbent != nullptr && !recoverSmallBatchOverlap && !shallowWave && !shallowUnevenTwoWave &&
        traffic > state.incumbent->traffic) {
        return;
    }
    const uint64_t callsPerPartial = partialK / l1K * CeilDiv(l1K, baseK) + CeilDiv(partialK % l1K, baseK);
    uint32_t overlapRows = 0U;
    bool privateEpilogue = false;
    if (request.wavePipeline && request.d != 0U && request.ubBytes != 0U) {
        const auto ubTiling = CalcProjectionUbTiling(l1K, CeilDiv(mTile, kPairSize), request.ubBytes,
                                                     state.producerBytes, request.packedNz);
        const uint64_t concurrentBytes = state.producerBytes + ubTiling.bytes;
        if (concurrentBytes < request.ubBytes) {
            overlapRows = FitReductionRows(producerRows, request.d, partialGroups, state.nzN, kGrid,
                                           request.ubBytes - concurrentBytes, false, request.quantOutput);
        }
        if (nativeFp32Wave && overlapRows == 0U && request.rows <= kSmallBatchRefinementMaxRows) {
            privateEpilogue = FitsPrivateInplaceEpilogue(request, mTile, kGrid, waves, l1K, producerRows, panels,
                                                         partialGroups, ubTiling, state.producerBytes);
        }
    }
    if (state.incumbent != nullptr && overlapRows == 0U && !privateEpilogue) {
        return;
    }
    // Compare costs lexicographically. Prioritize overlap, projection calls and padded work before traffic.
    const uint64_t refinedPhaseCost =
        producerRows * request.k + waves * kWaveHandoffElements * (recoverSmallBatchOverlap ? kPairSize : 1U);
    const uint64_t phaseCost =
        !request.wavePipeline ?
            partialK :
            (state.incumbent != nullptr ? refinedPhaseCost : splitK + waves * (nativeFp32Wave ? l1K : baseK));
    const uint64_t shortWavePenalty = nativeFp32Wave && request.rows <= kSmallBatchRefinementMaxRows &&
                                              state.incumbent != nullptr && state.incumbent->overlapRows != 0U &&
                                              overlapRows != 0U && waves > 2U &&
                                              splitK / l1K < kMinimumOverlapWaveL1Tiles && !shallowWave ?
                                          1ULL :
                                          0ULL;
    const uint64_t shallowSingleWavePenalty =
        (nativeFp32Wave && request.rows <= kSmallBatchRefinementMaxRows && request.allowSingleWave &&
         state.incumbent != nullptr && !(waves == 1U && producerRows <= kMaxSingleWaveProducerRows) && !shallowWave) ?
            1ULL :
            0ULL;
    const uint64_t shallowRowsKey = shallowWave ? producerRows : (kMaxShallowPrologueRows + 1ULL);
    const uint64_t shallowUnevenKey = (shallowUnevenTwoWave && overlapRows != 0U) ? 0ULL : 1ULL;
    const std::array<uint64_t, kTilingCostComponentCount> cost = {shallowUnevenKey,
                                                                  waves * ownedUnits * callsPerPartial,
                                                                  work,
                                                                  quadPenalty,
                                                                  shallowRowsKey,
                                                                  shortWavePenalty,
                                                                  shallowSingleWavePenalty,
                                                                  phaseCost,
                                                                  traffic,
                                                                  state.active - mGrid * kGrid,
                                                                  waves,
                                                                  state.mCapacity - mTile};
    if (!state.hasTiling || cost < state.bestCost) {
        state.choice = {mTile, mGrid,   kGrid,       rawSplitK,       l1K,
                        waves, traffic, overlapRows, privateEpilogue, perCorePartials};
        state.bestCost = cost;
        state.hasTiling = true;
    }
}

/** Enumerate capacity-limited M tiles and M/K grids, including one-M-lane geometries. */
bool SearchMkTiling(const CubeTilingParams& request, uint64_t active, const CubeTilingCandidate* incumbent,
                    CubeTilingCandidate& choice)
{
    const uint64_t nzN = AlignUp(request.q, kNzNAlign);
    const uint64_t transferBudget = kPairSize * kWaveProjectionElements;
    const uint64_t producerBytes =
        request.wavePipeline && request.d != 0U ? CalcProducerUbSize(request.d, false, true) : 0U;
    const uint64_t aBytes = OperandABytes(request.mode);
    const uint64_t mCapacity = AlignDown(
        std::min({AlignUp(request.rows, kMAlign), request.l1ABytes / (kDoubleBufferSlots * kL1KAlign * aBytes),
                  request.l0ABytes / (kDoubleBufferSlots * kL0KAlign * aBytes),
                  request.l0CBytes / (kDoubleBufferSlots * kCubeNTile * kFp32Bytes),
                  request.wavePipeline ? transferBudget / kL1KAlign : request.rows + kMAlign}),
        kMAlign);
    const uint64_t shardAlign = request.rows >= kPairSize * active ? kL1KAlign : kKAlign;
    MkSearchState state{request, active, incumbent, nzN, transferBudget, producerBytes, mCapacity, shardAlign};
    const uint64_t firstMTile = request.fixedMidWaveMTile != 0U ? request.fixedMidWaveMTile : kMAlign;
    const uint64_t lastMTile =
        request.fixedMidWaveMTile != 0U ? std::min<uint64_t>(mCapacity, request.fixedMidWaveMTile) : mCapacity;
    const bool nativeFp32Wave = IsNativeFp32Wave(request);
    const bool allowSingleWave = nativeFp32Wave && request.allowSingleWave;
    for (uint64_t mTile = firstMTile; mTile <= lastMTile; mTile *= kPairSize) {
        if (allowSingleWave && mTile < kMinimumNativeFp32MTile) {
            continue;
        }
        const uint64_t mBlocks = CeilDiv(request.rows, mTile);
        for (uint64_t mGrid = 1U; mGrid <= std::min(active, mBlocks); ++mGrid) {
            const uint64_t waves = CeilDiv(mBlocks, mGrid);
            if (incumbent != nullptr) {
                const bool allowShallowWaveExpand =
                    nativeFp32Wave && incumbent->waves <= kMaxShallowRefinementBaseWaves;
                const uint64_t maxWaves = allowShallowWaveExpand ? incumbent->waves * kPairSize : incumbent->waves;
                if (waves > maxWaves) {
                    continue;
                }
            }
            if (request.wavePipeline && (waves < (allowSingleWave ? 1U : kPairSize) ||
                                         (request.preferCompleteWaves && request.rows % (kPairSize * active) == 0U &&
                                          request.rows % (mTile * mGrid) != 0U))) {
                continue;
            }
            for (uint64_t grid = 1U; grid <= active / mGrid; ++grid) {
                EvaluateMkGridCandidate(state, mTile, mGrid, waves, grid);
            }
        }
    }
    if (state.hasTiling) {
        choice = state.choice;
    }
    return state.hasTiling;
}

/** Refine wave tilings when overlap or private-epilogue recovery can improve phase balance. */
bool SelectMkTiling(const CubeTilingParams& request, uint64_t active, CubeTilingCandidate& choice)
{
    CubeTilingCandidate incumbent;
    if (!SearchMkTiling(request, active, nullptr, incumbent)) {
        return false;
    }
    choice = incumbent;
    if (request.wavePipeline &&
        (incumbent.overlapRows != 0U ||
         (IsNativeFp32Wave(request) && request.rows <= kSmallBatchRefinementMaxRows && !incumbent.privateEpilogue) ||
         (IsNativeFp32Wave(request) && request.rows <= kSmallBatchRefinementMaxRows &&
          CeilDiv(incumbent.mTile, kPairSize * incumbent.kGrid) > kPairSize))) {
        CubeTilingCandidate refined;
        if (SearchMkTiling(request, active, &incumbent, refined)) {
            choice = refined;
        }
    }
    return true;
}

/** Validate the required dimensions and per-core capacities before any tiling division. */
bool IsValidCubeRequest(const CubeTilingParams& request)
{
    return (request.schedule == ScheduleMode::MK || request.schedule == ScheduleMode::BS) && request.rows != 0U &&
           request.k != 0U && request.q != 0U && request.aicCount != 0U && request.aivCount >= kPairSize &&
           request.l1ABytes != 0U && request.l1BBytes != 0U && request.l0ABytes != 0U && request.l0BBytes != 0U &&
           request.l0CBytes >= kFp32Bytes * kCubeNTile * kCubeNTile;
}

} // namespace

/** Calculate MK ownership from one generic grid search; BS retains pair-local complete-K ownership.
 * A shard below 2048 stays intact; larger shards use ordered 1024-element partials.
 * All L1/L0 loops, tails and physical strides are serialized by the host.
 */
bool CalcCubeTiling(const CubeTilingParams& request, CubeTilingInfo& tiling)
{
    if (!IsValidCubeRequest(request)) {
        return false;
    }

    const uint64_t active = std::min(request.aicCount, request.aivCount / kPairSize);
    if (active == 0 ||
        (request.wavePipeline && (active < kMinimumWaveActiveCores || request.schedule == ScheduleMode::BS))) {
        return false;
    }

    bool perCorePartials = false;
    uint64_t selectedMTile = 0U;
    uint64_t selectedMGrid = 0U;
    uint64_t selectedKGrid = 1U;
    uint64_t rawSplitK = 0U;
    uint64_t l1K = 0U;
    if (request.schedule == ScheduleMode::MK) {
        CubeTilingCandidate choice;
        if (!SelectMkTiling(request, active, choice)) {
            return false;
        }
        selectedMTile = choice.mTile;
        selectedMGrid = choice.mGrid;
        selectedKGrid = choice.kGrid;
        rawSplitK = choice.rawSplitK;
        perCorePartials = choice.perCorePartials;
        l1K = choice.l1K;
    } else {
        const uint64_t aBytes = OperandABytes(request.mode);
        const uint64_t bL1Bytes = OperandBL1Bytes(request.mode);
        // BS divides tokens between paired AIVs, with a two-row ownership grain.
        const uint64_t mCapacity = AlignDown(
            std::min<uint64_t>({kMaximumBsMTile, request.l0CBytes / (kDoubleBufferSlots * kCubeNTile * kFp32Bytes),
                                request.l1ABytes / (kDoubleBufferSlots * kL1KAlign * aBytes)}),
            kMAlign);
        if (mCapacity == 0U) {
            return false;
        }
        selectedMTile = std::min(mCapacity, AlignUp(CeilDiv(request.rows, active), kPairSize));
        selectedMGrid = std::min(active, CeilDiv(request.rows, selectedMTile));
        rawSplitK = AlignUp(request.k, kKAlign);
        const uint64_t partialK = SelectStagedPartialK(rawSplitK, request);
        const uint64_t l1Capacity = std::min<uint64_t>(
            {kSequentialPartialK, request.l1ABytes / (kDoubleBufferSlots * AlignUp(selectedMTile, kMAlign) * aBytes),
             request.l1BBytes / (kDoubleBufferSlots * AlignUp(request.q, kNzNAlign) * bL1Bytes)});
        l1K = SelectL1K(l1Capacity, partialK, partialK < rawSplitK);
    }
    const uint64_t partialGroupK = SelectStagedPartialK(rawSplitK, request);
    const bool useSequentialPartials = request.schedule == ScheduleMode::MK || partialGroupK < rawSplitK;
    const uint64_t ownershipUnits = CeilDiv(request.k, partialGroupK);
    const uint64_t splitK = useSequentialPartials ? CeilDiv(ownershipUnits, selectedKGrid) * partialGroupK : rawSplitK;
    const uint64_t remainder = useSequentialPartials ? ownershipUnits % selectedKGrid : 0U;
    const uint64_t largeKCoreCount = remainder == 0U ? selectedKGrid : remainder;
    const uint64_t shortSplitK = useSequentialPartials ? ownershipUnits / selectedKGrid * partialGroupK : splitK;
    const uint64_t selectedActive = selectedMGrid * selectedKGrid;
    const uint64_t rowsPerWave = selectedMGrid * selectedMTile;
    const uint64_t mWaveCount = CeilDiv(request.rows, rowsPerWave);
    if (l1K == 0U || !FitsL1(AlignUp(selectedMTile, kMAlign), request.q, l1K, request)) {
        return false;
    }

    const uint64_t baseM =
        AlignDown(std::min<uint64_t>(AlignUp(selectedMTile, kMAlign),
                                     request.l0CBytes / (kDoubleBufferSlots * kCubeNTile * kFp32Bytes)),
                  kMAlign);
    constexpr uint64_t baseN = kCubeNTile;
    // Both L0C slots hold a complete M tile. Reject a smaller
    // hardware footprint instead of silently introducing an unplanned M loop.
    if (baseM == 0U || baseM < AlignUp(selectedMTile, kMAlign) ||
        kDoubleBufferSlots * baseM * baseN * kFp32Bytes > request.l0CBytes) {
        return false;
    }
    const uint64_t aBytes = OperandABytes(request.mode);
    const uint64_t bL0Bytes = OperandBL0Bytes(request.mode);
    const uint64_t kLoadUnit = LoadKUnitElements(request.mode);
    const uint64_t l0AK = request.l0ABytes / (kDoubleBufferSlots * baseM * aBytes);
    const uint64_t l0BK = request.l0BBytes / (kDoubleBufferSlots * baseN * bL0Bytes);
    const uint64_t baseK = AlignDown(std::min({l0AK, l0BK, l1K}), kL0KAlign);
    if (baseK == 0) {
        return false;
    }
    const uint64_t nzM = AlignUp(selectedMTile, kMAlign);
    const uint64_t nzN = AlignUp(request.q, kNzNAlign);
    const uint64_t aL1SlotElements = nzM * l1K;
    const uint64_t bL1SlotElements = nzN * l1K;
    const uint64_t l1BOffsetElements = kDoubleBufferSlots * aL1SlotElements;
    const uint64_t l0ASlotElements = baseM * baseK;
    const uint64_t l0BSlotElements = baseN * baseK;
    const uint64_t l0CSlotElements = baseM * baseN;

    const uint64_t lastWaveRows = request.rows - (mWaveCount - 1) * rowsPerWave;
    const uint64_t lastWaveMGrid = CeilDiv(lastWaveRows, selectedMTile);
    const uint64_t lastMRows = lastWaveRows - (lastWaveMGrid - 1) * selectedMTile;
    const uint64_t largeBeforeLast = std::min(selectedKGrid - 1U, largeKCoreCount);
    const uint64_t lastKElements =
        request.k - largeBeforeLast * splitK - (selectedKGrid - 1U - largeBeforeLast) * shortSplitK;
    const uint64_t l1FullLoops = splitK / l1K;
    const uint64_t l1Tail = splitK % l1K;
    const uint64_t lastCoreL1FullLoops = lastKElements / l1K;
    const uint64_t lastCoreL1Tail = lastKElements % l1K;
    const uint64_t l0FullLoops = l1K / baseK;
    const uint64_t l0Tail = l1K % baseK;
    const uint64_t tailL1K = l1Tail == 0 ? l1K : l1Tail;
    const uint64_t tailL1L0FullLoops = tailL1K / baseK;
    const uint64_t tailL1L0Tail = tailL1K % baseK;
    const uint64_t lastCoreTailL1K = lastCoreL1Tail == 0 ? l1K : lastCoreL1Tail;
    const uint64_t lastCoreTailL1L0FullLoops = lastCoreTailL1K / baseK;
    const uint64_t lastCoreTailL1L0Tail = lastCoreTailL1K % baseK;
    const uint64_t mL0FullLoops = selectedMTile / baseM;
    const uint64_t mL0TailRows = selectedMTile % baseM;
    const uint64_t lastMCoreL0FullLoops = lastMRows / baseM;
    const uint64_t lastMCoreL0TailRows = lastMRows % baseM;
    const uint64_t fullMmadKStep = baseK;
    const uint64_t l0TailMmadKStep = l0Tail;
    const uint64_t tailL1TailMmadKStep = tailL1L0Tail;
    const uint64_t lastCoreTailMmadKStep = lastCoreTailL1L0Tail;
    const uint64_t l0TailMmadFinalKStep = l0Tail;
    const uint64_t tailL1TailMmadFinalKStep = tailL1L0Tail;
    const uint64_t lastCoreTailMmadFinalKStep = lastCoreTailL1L0Tail;

    tiling.activeAic = static_cast<uint32_t>(selectedActive);
    tiling.activeAiv = static_cast<uint32_t>(kPairSize * selectedActive);
    tiling.mGrid = static_cast<uint32_t>(selectedMGrid);
    tiling.kGrid = static_cast<uint32_t>(selectedKGrid);
    tiling.mWaveCount = static_cast<uint32_t>(mWaveCount);
    tiling.rowsPerWave = static_cast<uint32_t>(rowsPerWave);
    tiling.lastWaveMGrid = static_cast<uint32_t>(lastWaveMGrid);
    tiling.lastWaveRows = static_cast<uint32_t>(lastWaveRows);
    tiling.mTile = static_cast<uint32_t>(selectedMTile);
    tiling.splitK = static_cast<uint32_t>(splitK);
    tiling.largeKCoreCount = static_cast<uint32_t>(largeKCoreCount);
    tiling.shortSplitK = static_cast<uint32_t>(shortSplitK);
    tiling.shortKCoreL1FullLoops = static_cast<uint32_t>(shortSplitK / l1K);
    tiling.l1K = static_cast<uint32_t>(l1K);
    tiling.l1KFullLoops = static_cast<uint32_t>(l1FullLoops);
    tiling.l1KTail = static_cast<uint32_t>(l1Tail);
    tiling.lastKCoreL1FullLoops = static_cast<uint32_t>(lastCoreL1FullLoops);
    tiling.lastKCoreL1Tail = static_cast<uint32_t>(lastCoreL1Tail);
    tiling.lastMCoreRows = static_cast<uint32_t>(lastMRows);
    tiling.lastKCoreElements = static_cast<uint32_t>(lastKElements);
    tiling.mL0FullLoops = static_cast<uint32_t>(mL0FullLoops);
    tiling.mL0TailRows = static_cast<uint32_t>(mL0TailRows);
    tiling.lastMCoreL0FullLoops = static_cast<uint32_t>(lastMCoreL0FullLoops);
    tiling.lastMCoreL0TailRows = static_cast<uint32_t>(lastMCoreL0TailRows);
    tiling.loadMStride = static_cast<uint32_t>(nzM / kMAlign);
    tiling.loadNStride = static_cast<uint32_t>(nzN / kMAlign);
    tiling.fullL0LoadKStep = static_cast<uint32_t>(baseK / kLoadUnit);
    tiling.l0TailLoadKStep = static_cast<uint32_t>(l0Tail / kLoadUnit);
    tiling.tailL1TailLoadKStep = static_cast<uint32_t>(tailL1L0Tail / kLoadUnit);
    tiling.lastCoreTailLoadKStep = static_cast<uint32_t>(lastCoreTailL1L0Tail / kLoadUnit);
    tiling.baseM = static_cast<uint32_t>(baseM);
    tiling.baseN = static_cast<uint32_t>(baseN);
    tiling.baseK = static_cast<uint32_t>(baseK);
    tiling.nzM = static_cast<uint32_t>(nzM);
    tiling.nzN = static_cast<uint32_t>(nzN);
    tiling.l1ASlotElements = static_cast<uint32_t>(aL1SlotElements);
    tiling.l1BOffsetElements = static_cast<uint32_t>(l1BOffsetElements);
    tiling.l1BSlotElements = static_cast<uint32_t>(bL1SlotElements);
    tiling.l0ASlotElements = static_cast<uint32_t>(l0ASlotElements);
    tiling.l0BSlotElements = static_cast<uint32_t>(l0BSlotElements);
    tiling.l0CSlotElements = static_cast<uint32_t>(l0CSlotElements);
    // Fixpipe stores the padded Cube N tile. Keep Q=24's valid coefficients in
    // the first columns and reserve the full 32-column destination stride.
    tiling.fixpipeRowStride = static_cast<uint32_t>(nzN);
    tiling.fullMmadKStep = static_cast<uint32_t>(fullMmadKStep);
    tiling.fullMmadKLoopCount = 1U;
    tiling.l0TailMmadKStep = static_cast<uint32_t>(l0TailMmadKStep);
    tiling.l0TailMmadKLoopCount = static_cast<uint32_t>(l0Tail != 0);
    tiling.l0TailMmadFinalKStep = static_cast<uint32_t>(l0Tail == 0 ? 0 : l0TailMmadFinalKStep);
    tiling.tailL1TailMmadKStep = static_cast<uint32_t>(tailL1TailMmadKStep);
    tiling.tailL1TailMmadKLoopCount = static_cast<uint32_t>(tailL1L0Tail != 0);
    tiling.tailL1TailMmadFinalKStep = static_cast<uint32_t>(tailL1L0Tail == 0 ? 0 : tailL1TailMmadFinalKStep);
    tiling.lastCoreTailMmadKStep = static_cast<uint32_t>(lastCoreTailMmadKStep);
    tiling.lastCoreTailMmadKLoopCount = static_cast<uint32_t>(lastCoreTailL1L0Tail != 0);
    tiling.lastCoreTailMmadFinalKStep =
        static_cast<uint32_t>(lastCoreTailL1L0Tail == 0 ? 0 : lastCoreTailMmadFinalKStep);
    tiling.l0KLoops = static_cast<uint32_t>(l0FullLoops);
    tiling.l0KTail = static_cast<uint32_t>(l0Tail);
    tiling.tailL1L0FullLoops = static_cast<uint32_t>(tailL1L0FullLoops);
    tiling.tailL1L0Tail = static_cast<uint32_t>(tailL1L0Tail);
    tiling.lastCoreTailL1L0FullLoops = static_cast<uint32_t>(lastCoreTailL1L0FullLoops);
    tiling.lastCoreTailL1L0Tail = static_cast<uint32_t>(lastCoreTailL1L0Tail);
    tiling.partialGroupK = static_cast<uint32_t>(perCorePartials ? splitK : partialGroupK);
    tiling.partialGroupCount =
        static_cast<uint32_t>(perCorePartials ? selectedKGrid : CeilDiv(request.k, tiling.partialGroupK));
    return true;
}

} // namespace optiling::mega_mhc
