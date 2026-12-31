/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "mega_mhc_tiling.h"
#include "mega_mhc_tiling_utils.h"
#include "../../../op_kernel/arch35/mega_mhc_tiling_key.h"
#include "producer_resident_external_mix_ub.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include "err/ops_err.h"
#include "log/log.h"
#include "op_host/tiling_templates_registry.h"
#include "platform/platform_infos_def.h"
#include "register/op_def_registry.h"

namespace optiling {
namespace {
constexpr float kDefaultEpsilon = 1.0e-6f;
constexpr float kDefaultHcPostScale = 2.0f;
constexpr uint32_t kHeadCount = mega_mhc::kHeadCount;
constexpr uint32_t kProjectionQ = MegaMhc::kProjectionColumns;
constexpr uint32_t kKiB = 1024U;
constexpr uint32_t kWorkspaceAlign = 512;
constexpr uint64_t kRuntimeWorkspaceBytes = 20ULL * kKiB * kKiB;
constexpr uint32_t kQuadA1MinWaves = 4U;
constexpr uint32_t kDualX2TradeStageMinRows = 4U;
constexpr uint32_t kSingleWaveMaxRows = 1024U;
constexpr uint32_t kSingleWaveMaxD = 5120U;
constexpr uint32_t kSlotCount = MegaMhc::kProjectionSlots;
constexpr uint32_t kPrefetchInputSlotCount = 3;
constexpr uint32_t kFp32RegisterElements = mega_mhc::kFp32VectorElements;
constexpr uint32_t kMmadBlockSize = 16U;
constexpr uint32_t kMmadBarrierRepeatLimit = 10U;

// Positions in the public operator prototype; each position is fixed explicitly.
constexpr size_t kXInputIndex = 0U;
constexpr size_t kResidualInputIndex = 1U;
constexpr size_t kPostMixInputIndex = 2U;
constexpr size_t kFnInputIndex = 3U;
constexpr size_t kMixScalesInputIndex = 4U;
constexpr size_t kMixBasesInputIndex = 5U;
constexpr size_t kRmsNorm1WeightInputIndex = 6U;
constexpr size_t kCombResMixInputIndex = 7U;
constexpr size_t kShiftedPrevMixInputIndex = 8U;
constexpr size_t kRmsNorm0WeightInputIndex = 9U;
constexpr size_t kRmsNormMidWeightInputIndex = 10U;
constexpr size_t kFirstOptionalInputIndex = 7U;

constexpr uint32_t kNewCombResMixOutputIndex = 2U;
constexpr uint32_t kNewPrevMixOutputIndex = 3U;
constexpr uint32_t kYOutputIndex = 4U;
constexpr uint32_t kYQuantOutputIndex = 5U;
constexpr uint32_t kYScaleOutputIndex = 6U;
constexpr uint32_t kOutputCount = kYScaleOutputIndex + 1U;
// OCP uses one scale per 32 values; the output stores two scales per pair.
constexpr int64_t kQuantGroupElements = MegaMhc::QuantOutput::kGroupElements;
constexpr int64_t kQuantScalesPerPair = MegaMhc::QuantOutput::kScalesPerPair;
constexpr int64_t kQuantPairElements = kQuantGroupElements * kQuantScalesPerPair;
constexpr int64_t kOutputModeUnquantized = 0;
constexpr int64_t kOutputModeMxFp8 = 1;
constexpr int64_t kOutputModeDual = 2;
constexpr int64_t kPackedTwoBf16Parts = 2;
constexpr int64_t kPackedThreeBf16Parts = 3;
constexpr uint32_t kThreeBf16Parts = 3U;

constexpr size_t kNormEpsAttrIndex = 0U;
constexpr size_t kHcNormEpsAttrIndex = 1U;
constexpr int64_t kNormalizedSinkhornIters = 20;
constexpr float kSupportedRmsNormScale = 1.0f;
constexpr size_t kHcEpsAttrIndex = 2U;
constexpr size_t kOpImplModeAttrIndex = 3U;
constexpr size_t kHcMultAttrIndex = 4U;
constexpr size_t kPostScaleAttrIndex = 5U;
constexpr size_t kSinkhornEpsAttrIndex = 6U;
constexpr size_t kSinkhornItersAttrIndex = 7U;
constexpr size_t kRmsNormScaleAttrIndex = 8U;
constexpr size_t kOutputModeAttrIndex = 9U;

constexpr uint32_t kUnbatchedXRank = 2U;
constexpr size_t kMatrixRank = 2U;
constexpr size_t kTrailingDimensionCount = 2U;
constexpr uint32_t kBatchedXRank = 3U;
constexpr uint32_t kDAlignment = 16U;
constexpr uint32_t kMaximumD = 16384U;
constexpr uint32_t kMinimumAivCount = 2U;
constexpr uint32_t kAivPerAic = 2U;
constexpr uint32_t kMinimumWaveCorePairs = 4U;
constexpr uint32_t kMinimumWaveCount = 2U;
constexpr uint32_t kMinimumHf32WaveCount = 4U;
constexpr uint32_t kMinimumWaveKLoops = 2U;
constexpr uint32_t kWaveCandidateCount = 2U;
constexpr uint32_t kWithMidHf32BsRows = 1024U;
constexpr uint32_t kOtherBsRows = 1536U;
constexpr uint32_t kHf32WaveRows = 6144U;
constexpr uint32_t kHf32WaveMinD = 2560U;
constexpr uint32_t kHf32WaveMaxD = 2560U;
constexpr uint32_t kHf32WaveWideRows = 8192U;
constexpr uint32_t kHf32WaveWideD = 7168U;
constexpr uint32_t kWithMidPrefetchMinRows = 512U;
constexpr uint32_t kWavePrefixBytesPerAiv = 128U;
constexpr uint32_t kAlphaElements = 3U;
constexpr uint32_t kRequiredHcMultiplier = kHeadCount;
constexpr uint32_t kTilingTemplatePriority = 1000U;
constexpr uint32_t kCachedGammaResidualSlots = 2U;
constexpr uint32_t kL1HalfDivisor = 2U;
constexpr uint32_t kMinRowsPerAiv = 2U;
constexpr uint32_t kReductionAlignmentOffset = mega_mhc::kReductionRowAlignment - 1U;
constexpr uint32_t kEpiloguePrefetchInput = 2U;
constexpr uint32_t kMultipleMidResidualSlots = 2U;
constexpr uint32_t kResidentBSlots = 2U;
constexpr uint32_t kRmsScalarScratchBytes = 8U;
constexpr uint32_t kInputStorageBytes = sizeof(uint16_t);
constexpr uint32_t kPostCoefParts = 3U;

constexpr uint64_t kFused256PartialBytes = 262144ULL * sizeof(float);
constexpr uint32_t kMidPanelK = 128U;
constexpr uint32_t kMidMaxTileM = 128U;
constexpr uint32_t kMidMaxPartialK = 1024U;

constexpr const char* kInputNames[] = {"x",
                                       "residual",
                                       "post_mix",
                                       "fn",
                                       "mix_scales",
                                       "mix_bases",
                                       "rms_norm_1_weight",
                                       "comb_res_mix",
                                       "shifted_prev_mix",
                                       "rms_norm_0_weight",
                                       "rms_norm_mid_weight"};
constexpr const char* kOutputNames[] = {"new_residual", "new_post_mix", "new_comb_res_mix", "new_prev_mix", "y",
                                        "y_quant",      "y_scale"};

// These dimensions mirror streaming/mega_mhc_streaming_layout.h. Host accounting
// uses element sizes and buffer lifetimes, without depending on device API types.
namespace streaming {
constexpr uint32_t kHiddenTile = 128U;
constexpr uint32_t kProjectionK = kHeadCount * kHiddenTile;
constexpr uint32_t kProjectionStepK = 64U;
constexpr uint32_t kPaddedProjectionColumns = (kProjectionQ + kMmadBlockSize - 1U) / kMmadBlockSize * kMmadBlockSize;
constexpr uint32_t kSmallMainRows = kMmadBlockSize;
constexpr uint32_t kLargeMainRows = kAivPerAic * kSmallMainRows;
constexpr uint32_t kSmallEpilogueRows = kSmallMainRows / kAivPerAic;
constexpr uint32_t kLargeEpilogueRows = kLargeMainRows / kAivPerAic;
constexpr uint32_t kSmallEpilogueRowLimit = 96U; // Prefer M8 while the independent epilogue workload is small.
constexpr uint32_t kBufferStages = mega_mhc::kDoubleBufferSlots;
constexpr uint32_t kInputStages = 4U;
constexpr uint32_t kResidualStages = 5U;
constexpr uint32_t kMaximumCoefficientStages = 8U;
constexpr uint32_t kMaximumKGrid = 8U;
constexpr uint32_t kKGridGrowthFactor = 2U; // Preserve a power-of-two K grid dividing the available AICs.
constexpr uint32_t kNzPaddingRows = 1U;
constexpr uint32_t kPostBf16Parts = 3U;
constexpr uint32_t kPostSourceCount = 2U; // Residual K16 and X K16 in each Post MMAD.
constexpr uint32_t kPostMadK = kPostSourceCount * kMmadBlockSize;
constexpr uint32_t kPostTokensPerMad = kMmadBlockSize / kHeadCount;
constexpr uint32_t kCoeffBytesPerToken =
    kPostBf16Parts * kMmadBlockSize * kPostMadK * kInputStorageBytes / kPostTokensPerMad;
constexpr uint32_t kResidualBytesPerToken = kProjectionK * kInputStorageBytes;
constexpr uint32_t kActivationBytesPerToken = kProjectionK * sizeof(float);
constexpr uint32_t kXL1Bytes = kAivPerAic * kMmadBlockSize * kHiddenTile * kInputStorageBytes;
constexpr uint32_t kWeightL1Bytes = kHeadCount * kPaddedProjectionColumns * kHiddenTile * sizeof(float);
constexpr uint32_t kVectorBytes = kFp32RegisterElements * sizeof(float);
constexpr uint32_t kHcStatsStrideBytes = 2U * kVectorBytes; // Two registers reserved per coefficient stage.
constexpr uint32_t kRmsStatsStrideBytes = kVectorBytes;
constexpr uint32_t kMixWorkspaceRows = 64U;
constexpr uint32_t kMixParameterBuffers = 2U; // Immutable alpha and bias arrays, one register each.
constexpr uint32_t kMainUbAlignment = kKiB;
// Capacity eligibility floors for the current fixed Post/Pre buffer windows.
constexpr uint32_t kMinimumUbBytes = 192U * kKiB;
constexpr uint32_t kMinimumL0ABytes = 48U * kKiB;
constexpr uint32_t kMinimumL0BBytes = 64U * kKiB;
constexpr uint32_t kMinimumL0CBytes = 48U * kKiB;
// Scheduling policies: start with D1024, balance moderate D over roughly four
// H128-aligned tiles, and allow D2048 for aligned large dimensions.
constexpr uint32_t kInitialDTile = 1024U;
constexpr uint32_t kBalancedDTileDimensionLimit = 8192U;
constexpr uint32_t kPreferredDTileCount = 4U;
constexpr uint32_t kLargeDTile = 2048U;
constexpr uint32_t kCoefficientRowsTarget = 1024U;
constexpr uint32_t kTailMixWeightStages = 3U;
constexpr uint32_t kChunkedPartialLayout = 2U; // compactPartials ABI value for chunked streaming workspaces.
// Preserve the existing conservative MX scratch bound; these are reservations,
// not an assertion that every tile physically allocates this many bytes.
constexpr uint32_t kQuantReserveBytesPerElement = 8U;
constexpr uint32_t kQuantFixedReserveBytes = 4U * kKiB;

uint32_t CalcMainUbBytes(uint32_t mainRows)
{
    const uint32_t rows = mainRows / kAivPerAic;
    const uint32_t postBytes = kBufferStages * rows * kProjectionK * kInputStorageBytes;
    const uint32_t xBytes = kInputStages * rows * kHiddenTile * kInputStorageBytes;
    const uint32_t xNzBytes = kBufferStages * (rows + kNzPaddingRows) * kHiddenTile * kInputStorageBytes;
    const uint32_t combAndPostBytes = kInputStages * rows * (kHeadCount * kHeadCount + kHeadCount) * sizeof(float);
    const uint32_t coefficientBytes = kBufferStages * rows * kCoeffBytesPerToken;
    const uint32_t packedPreBytes = kBufferStages * (rows + kNzPaddingRows) * kProjectionK * sizeof(float);
    const uint32_t yBytes = kBufferStages * rows * kHiddenTile * kInputStorageBytes;
    const uint32_t statsBytes = kMaximumCoefficientStages * (kHcStatsStrideBytes + kRmsStatsStrideBytes);
    const uint32_t premixBytes = kInputStages * rows * kHeadCount * sizeof(float);
    const uint32_t bytes = postBytes + xBytes + xNzBytes + combAndPostBytes + coefficientBytes + packedPreBytes +
                           yBytes + statsBytes + premixBytes;
    return (bytes + kMainUbAlignment - 1U) / kMainUbAlignment * kMainUbAlignment;
}

uint64_t CalcEpilogueUbBytes(uint32_t tile, uint32_t kGrid, uint32_t rows, bool quantOutput)
{
    const uint64_t inputAndGammaBytes = uint64_t(tile) * (kInputStages * kInputStorageBytes + sizeof(float));
    const uint64_t partialBytes =
        uint64_t(kBufferStages) * (uint64_t(kGrid) * rows * kProjectionQ + kFp32RegisterElements) * sizeof(float);
    const uint64_t rmsBytes = uint64_t(kBufferStages) * kGrid * (rows + kFp32RegisterElements) * sizeof(float);
    const uint64_t coefficientBytes = uint64_t(kBufferStages) * rows * kProjectionQ * sizeof(float);
    const uint64_t parameterBytes = kMixParameterBuffers * kVectorBytes;
    const uint64_t quantBytes =
        quantOutput ? uint64_t(kQuantReserveBytesPerElement) * tile + kQuantFixedReserveBytes : 0U;
    return inputAndGammaBytes + partialBytes + rmsBytes + coefficientBytes + parameterBytes + quantBytes;
}

struct BalancedMainPlan {
    uint32_t kGrid = 0U;
    uint32_t mainRows = 0U;
    uint32_t residentRows = 0U;
};

// Keep the original compute pipeline. Estimate its busiest core using complete
// H128/M16 work units, and use fewer K partials when two grids have equal work.
// Chunk capacity follows the resident L0C/L1 budget; live coefficients follow M.
bool SelectBalancedMainPlan(uint32_t rows, uint32_t d, uint32_t cores, uint32_t hiddenBlocks, uint32_t minimumKGrid,
                            uint64_t ubBytes, uint64_t l1Bytes, bool quantOutput, BalancedMainPlan& plan)
{
    const auto ceilDiv = [](uint64_t value, uint32_t divisor) {
        return static_cast<uint32_t>((value + divisor - 1U) / divisor);
    };
    uint32_t kGrid = minimumKGrid;
    uint32_t selectedMainM = kLargeMainRows;
    uint32_t selectedResidentRows = 0U;
    const uint32_t epilogueRows = rows <= kSmallEpilogueRowLimit ? kSmallEpilogueRows : kLargeEpilogueRows;
    const uint32_t mixBlocks = ceilDiv(rows, epilogueRows);
    uint32_t normTile = std::min(d, kInitialDTile);
    if (uint64_t(mixBlocks) * (ceilDiv(d, kInitialDTile) + 1U) > cores * kAivPerAic) {
        normTile = d <= kBalancedDTileDimensionLimit ?
                       std::min<uint32_t>(d, ceilDiv(d, kPreferredDTileCount * kHiddenTile) * kHiddenTile) :
                       (d % kLargeDTile == 0U ? kLargeDTile : kInitialDTile);
    }
    const bool normOneWave = uint64_t(mixBlocks) * ceilDiv(d, normTile) <= cores * kAivPerAic;
    uint64_t bestWork = UINT64_MAX;
    for (uint32_t candidateK = cores; candidateK >= minimumKGrid; --candidateK) {
        if (cores % candidateK != 0U) {
            continue;
        }
        const uint32_t candidateMGrid = cores / candidateK;
        const auto rowLoad = [&](uint32_t blockRows) {
            const uint32_t span = candidateMGrid * blockRows;
            return rows / span * blockRows + std::min<uint64_t>(rows % span, blockRows);
        };
        for (uint32_t candidateM : {kLargeMainRows, kSmallMainRows}) {
            if (candidateM == kSmallMainRows && ((!normOneWave && rows > candidateMGrid * kSmallMainRows) ||
                                                 rowLoad(kSmallMainRows) >= rowLoad(kLargeMainRows))) {
                continue;
            }
            // Bound each chunk by both the 1024-row target and 32KiB Prenorm L0C per AIC.
            const uint32_t residentRows =
                std::min<uint32_t>(32U * kKiB / (kPaddedProjectionColumns * sizeof(float)),
                                   kCoefficientRowsTarget / (candidateMGrid * kLargeMainRows) * kLargeMainRows);
            uint32_t capacity = residentRows / candidateM;
            const uint32_t coeff = candidateM * kCoeffBytesPerToken;
            const uint32_t fixed = kResidualStages * candidateM * kResidualBytesPerToken + kInputStages * kXL1Bytes;
            const uint32_t activation = candidateM * kActivationBytesPerToken;
            while (capacity && std::max<uint64_t>(uint64_t(capacity) * coeff + fixed, l1Bytes / kL1HalfDivisor) +
                                       activation + kWeightL1Bytes >
                                   l1Bytes) {
                --capacity;
            }
            if (capacity == 0U) {
                continue;
            }
            const uint32_t liveStages =
                ceilDiv(std::min<uint64_t>(rows, uint64_t(candidateMGrid) * candidateM * capacity),
                        candidateMGrid * candidateM);
            if (liveStages > kMaximumCoefficientStages) {
                continue;
            }
            const uint32_t tile = std::min(d, kDAlignment);
            if (CalcMainUbBytes(candidateM) + CalcEpilogueUbBytes(tile, candidateK, epilogueRows, quantOutput) >
                ubBytes) {
                continue;
            }
            const uint64_t work = uint64_t(ceilDiv(hiddenBlocks, candidateK)) *
                                  ceilDiv(ceilDiv(rows, candidateM), candidateMGrid) * (candidateM / kSmallMainRows);
            if (work < bestWork || (work == bestWork && candidateK < kGrid)) {
                bestWork = work;
                kGrid = candidateK;
                selectedMainM = candidateM;
                selectedResidentRows = capacity * candidateM;
            }
        }
    }
    if (bestWork == UINT64_MAX) {
        return false;
    }
    plan = {kGrid, selectedMainM, selectedResidentRows};
    return true;
}
} // namespace streaming

/** Inputs absent from the public call may omit their descriptor and shape. */
bool MayOmitInput(size_t index)
{
    return index == kShiftedPrevMixInputIndex || index == kRmsNorm0WeightInputIndex ||
           index == kRmsNormMidWeightInputIndex;
}

/** Check dimensions only after establishing the tensor rank. */
bool HasVectorShape(const gert::Shape& shape, int64_t width)
{
    return shape.GetDimNum() == 1U && shape.GetDim(0) == width;
}

bool HasMatrixShape(const gert::Shape& shape, int64_t rows, int64_t columns)
{
    return shape.GetDimNum() == kMatrixRank && shape.GetDim(0) == rows && shape.GetDim(1) == columns;
}

bool HasTrailingShape(const gert::Shape& shape, size_t expectedRank, int64_t penultimate, int64_t last)
{
    return expectedRank >= kTrailingDimensionCount && shape.GetDimNum() == expectedRank &&
           shape.GetDim(expectedRank - kTrailingDimensionCount) == penultimate &&
           shape.GetDim(expectedRank - 1U) == last;
}

/** Format storage dimensions for shape diagnostics without accessing invalid axes. */
std::string ShapeToString(const gert::Shape& shape)
{
    std::string result = "[";
    for (size_t axis = 0; axis < shape.GetDimNum(); ++axis) {
        result += (axis == 0 ? "" : ", ") + std::to_string(shape.GetDim(axis));
    }
    return result + "]";
}

/** Ceiling division with overflow protection. */
uint64_t CeilDiv(uint64_t value, uint64_t divisor)
{
    return divisor == 0 ? 0 : value / divisor + static_cast<uint64_t>(value % divisor != 0);
}

/** Align a workspace region while rejecting uint64 overflow. */
bool AlignWorkspace(uint64_t value, uint64_t alignment, uint64_t& aligned)
{
    if (alignment == 0) {
        return false;
    }
    const uint64_t blocks = CeilDiv(value, alignment);
    if (blocks > std::numeric_limits<uint64_t>::max() / alignment) {
        return false;
    }
    aligned = blocks * alignment;
    return true;
}

/** Multiply workspace extents while rejecting uint64 overflow. */
bool CheckedBytes(uint64_t first, uint64_t second, uint64_t third, uint64_t elementBytes, uint64_t& bytes)
{
    if (first != 0 && second > std::numeric_limits<uint64_t>::max() / first) {
        return false;
    }
    const uint64_t firstTwo = first * second;
    if (firstTwo != 0 && third > std::numeric_limits<uint64_t>::max() / firstTwo) {
        return false;
    }
    const uint64_t elements = firstTwo * third;
    if (elements != 0 && elementBytes > std::numeric_limits<uint64_t>::max() / elements) {
        return false;
    }
    bytes = elements * elementBytes;
    return true;
}

/** Screen no-Mid HF32 candidates for fallback wave scheduling. */
bool IsHf32WaveRange(uint64_t rows, uint32_t d)
{
    return (rows >= kHf32WaveRows && d >= kHf32WaveMinD && d <= kHf32WaveMaxD) ||
           (rows >= kHf32WaveWideRows && d >= kHf32WaveMinD && d <= kHf32WaveWideD);
}

/** Keep schedule eligibility separate from the geometry and UB checks for a wave candidate. */
bool CanTryWaveTiling(const mega_mhc::CubeTilingParams& request, bool hasMid, bool tiledRows)
{
    const bool waveMode = request.mode == mega_mhc::ProjectionMode::FP32 ||
                          (request.mode == mega_mhc::ProjectionMode::HF32 && IsHf32WaveRange(request.rows, request.d));
    return !tiledRows && !hasMid && waveMode &&
           std::min(request.aicCount, request.aivCount / kAivPerAic) >= kMinimumWaveCorePairs;
}

/** Reject wave geometries that cannot overlap two producer slots or exceed baseline work or UB. */
bool CanUseWaveCandidate(const mega_mhc::CubeTilingInfo& baseline, const mega_mhc::CubeTilingInfo& wave, uint32_t d,
                         uint64_t availableUb, uint32_t minimumWaveCount, bool roundNativeWork = false)
{
    if (wave.kGrid == 0U || wave.mTile % (uint64_t(kAivPerAic) * wave.kGrid) != 0U ||
        wave.mWaveCount < minimumWaveCount || wave.lastKCoreL1FullLoops < kMinimumWaveKLoops ||
        wave.mTile < uint64_t(kAivPerAic) * kSlotCount * wave.kGrid) {
        return false;
    }
    const uint64_t waveWork = uint64_t(wave.mTile) * wave.mWaveCount * wave.splitK;
    const uint64_t baselineWork = uint64_t(baseline.mTile) * baseline.mWaveCount * baseline.splitK;
    const uint64_t quantum = uint64_t(wave.mTile) * wave.splitK;
    const uint64_t workLimit = roundNativeWork ? CeilDiv(baselineWork, quantum) * quantum : baselineWork;
    return waveWork <= workLimit && mega_mhc::CalcProducerUbSize(d, false, true) +
                                            mega_mhc::CalcProjectionUbSize(wave.l1K, wave.mTile / kAivPerAic) <=
                                        availableUb;
}

/** Prefer two prefetched residual slots when a complete Mid gamma fits; allow one when needed. */
uint32_t SelectCachedGammaResidualSlots(uint32_t d, uint64_t availableUb)
{
    if (mega_mhc::CalcCachedGammaProducerUbSize(d, kCachedGammaResidualSlots) <= availableUb) {
        return kCachedGammaResidualSlots;
    }
    return mega_mhc::CalcCachedGammaProducerUbSize(d, 1U) <= availableUb ? 1U : 0U;
}

/** Keep one Post wave in M16SplitK. Each pair owns eight tokens and splits D across spare pairs. */
uint32_t SelectPostDGrid(uint32_t rows, uint32_t d)
{
    namespace M16 = MegaMhc::Schedule::M16SplitK;
    const uint32_t jobs = (rows + M16::MixRows - 1U) / M16::MixRows;
    for (uint32_t grid = M16::MaxFrontShards; grid > 1U; --grid) {
        const uint32_t span = (d / grid + M16::ColumnAlignment - 1U) / M16::ColumnAlignment * M16::ColumnAlignment;
        if (jobs * grid <= M16::CoreCount && (grid - 1U) * span < d) {
            return grid;
        }
    }
    return 1U;
}

/** Plan L2 clean-wave flags for ResidentMid windows on large widths. */
uint32_t PlanResidentMidCleanFlags(uint64_t totalRows, uint32_t d, uint32_t k, bool useResidentMid, bool threePhase,
                                   mega_mhc::ProjectionMode mode, bool phiPrePacked, bool hasRms0,
                                   uint32_t numSinkhornIters, uint32_t outputMode)
{
    using FusedPolicy = MegaMhc::Fused256Policy;
    if (!useResidentMid || k == 0U) {
        return 0U;
    }
    const uint64_t totalX2Bytes = totalRows * static_cast<uint64_t>(k) * sizeof(uint16_t);
    const bool exceedsL2 = totalX2Bytes > FusedPolicy::Ascend950L2Bytes;
    const bool packedThree = mode == mega_mhc::ProjectionMode::THREE_BF16 && exceedsL2 && phiPrePacked && hasRms0 &&
                             numSinkhornIters == kNormalizedSinkhornIters &&
                             (outputMode == kOutputModeUnquantized || outputMode == kOutputModeDual);
    const bool hf32 = mode == mega_mhc::ProjectionMode::HF32 && d >= FusedPolicy::ResidentCleanMinD;
    if (!hf32 && !packedThree) {
        return 0U;
    }
    const uint64_t x2WaveBytes = FusedPolicy::WaveTokens * static_cast<uint64_t>(k) * sizeof(uint16_t);
    const uint64_t budget =
        threePhase ? FusedPolicy::ThreePhaseX2BudgetBytes : FusedPolicy::ResidentX2WindowBudgetBytes;
    const uint64_t maxPairsPerWindow = budget / (2ULL * x2WaveBytes);
    if (maxPairsPerWindow == 0ULL) {
        return 0U;
    }
    const uint64_t totalWaves = CeilDiv(totalRows, FusedPolicy::WaveTokens);
    const uint64_t totalPairs = CeilDiv(totalWaves, 2ULL);
    if (totalPairs <= maxPairsPerWindow) {
        return 0U;
    }
    const uint64_t windowCount = CeilDiv(totalPairs, maxPairsPerWindow);
    if (windowCount == 0ULL) {
        return 0U;
    }
    const uint64_t firstWindowPairs =
        totalPairs / windowCount + static_cast<uint64_t>(totalPairs % windowCount != 0ULL);
    const uint64_t firstWindowX2Bytes = firstWindowPairs * 2ULL * x2WaveBytes;
    const bool fullBudgetWindow = firstWindowX2Bytes >= budget;
    if (!exceedsL2 && !fullBudgetWindow) {
        return 0U;
    }
    const bool compactPairBatchMid = FusedPolicy::FitsResidentMid(d, false);
    const uint32_t nonFinalCleanWaves = !compactPairBatchMid ? 2U : (exceedsL2 ? 6U : 4U);
    return nonFinalCleanWaves << MegaMhc::kResidentNonFinalCleanShift;
}

uint64_t MidProjectionBytes(uint32_t mTile)
{
    const uint32_t rows = mTile / kAivPerAic;
    return mega_mhc::CalcProjectionUbSize(kMidPanelK, rows, 1U, rows + 1U, 1U);
}

void SetReductionRows(MegaMhcTilingData& data, uint32_t reduceRows)
{
    data.set_reduceRows(reduceRows);
    data.set_reduceRowsAligned((reduceRows + kReductionAlignmentOffset) / mega_mhc::kReductionRowAlignment *
                               mega_mhc::kReductionRowAlignment);
}

} // namespace

REGISTER_OPS_TILING_TEMPLATE(MegaMhc, MegaMhcTiling, kTilingTemplatePriority);

/** Select Ascend 950. */
bool MegaMhcTiling::IsCapable()
{
    return context_ != nullptr && context_->GetPlatformInfo() != nullptr;
}

/** Read platform capacities. */
ge::graphStatus MegaMhcTiling::GetPlatformInfo()
{
    auto* platformInfo = context_->GetPlatformInfo();
    if (platformInfo == nullptr) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "platformInfo", "nullptr",
                                              "platform information is required for Ascend 950 tiling");
        return ge::GRAPH_FAILED;
    }
    platform_ascendc::PlatformAscendC platform(platformInfo);
    aicCount_ = platform.GetCoreNumAic();
    aivCount_ = platform.GetCoreNumAiv();
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubBytes_);
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, l1Bytes_);
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_A, l0ABytes_);
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_B, l0BBytes_);
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_C, l0CBytes_);
    libWorkspaceBytes_ = platform.GetLibApiWorkSpaceSize();
    if (aicCount_ == 0 || aivCount_ < kMinimumAivCount || ubBytes_ == 0 || l1Bytes_ == 0 || l0ABytes_ == 0 ||
        l0BBytes_ == 0 || l0CBytes_ == 0) {
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
            context_->GetNodeName(), "aicCount, aivCount, UB, L1, L0A, L0B, L0C",
            (std::to_string(aicCount_) + ", " + std::to_string(aivCount_) + ", " + std::to_string(ubBytes_) + ", " +
             std::to_string(l1Bytes_) + ", " + std::to_string(l0ABytes_) + ", " + std::to_string(l0BBytes_) + ", " +
             std::to_string(l0CBytes_))
                .c_str(),
            "AIC count and memory capacities must be positive; AIV count must be at least 2");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

/** Parse shapes and attributes. */
ge::graphStatus MegaMhcTiling::GetShapeAttrsInfo()
{
    return ParseInputsAndAttributes();
}

/** Validate the supported input contract. */
ge::graphStatus MegaMhcTiling::ParseInputsAndAttributes()
{
    hasShiftedPrevMix_ = context_->GetDynamicInputTensor(kShiftedPrevMixInputIndex, 0) != nullptr;
    constexpr size_t kInputCount = sizeof(kInputNames) / sizeof(kInputNames[0]);
    for (size_t index = 0; index < kInputCount; ++index) {
        // comb_res_mix is declared optional, but must be present in this version.
        const bool mayBeAbsent = MayOmitInput(index);
        // Optional inputs are indexed by their prototype position even when earlier options are absent.
        const bool declaredOptional = index >= kFirstOptionalInputIndex;
        const auto* desc = declaredOptional ? context_->GetOptionalInputDesc(index) : context_->GetInputDesc(index);
        const auto* shapeContext =
            declaredOptional ? context_->GetOptionalInputShape(index) : context_->GetInputShape(index);
        const auto* tensor = context_->GetDynamicInputTensor(index, 0);
        const bool missingRequiredTensor = !mayBeAbsent && tensor == nullptr;
        const bool missingMetadata = tensor != nullptr && (desc == nullptr || shapeContext == nullptr);
        if (missingRequiredTensor || missingMetadata) {
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), kInputNames[index],
                                                  "missing descriptor, shape or tensor",
                                                  "required inputs need a descriptor, shape and tensor; present "
                                                  "optional inputs need a descriptor and shape");
            return ge::GRAPH_FAILED;
        }
    }

    const auto* xShapeContext = context_->GetInputShape(kXInputIndex);
    const auto& xShape = xShapeContext->GetStorageShape();
    if ((xShape.GetDimNum() != kUnbatchedXRank && xShape.GetDimNum() != kBatchedXRank) ||
        xShape.GetDim(xShape.GetDimNum() - 1) <= 0) {
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context_->GetNodeName(), "x", ShapeToString(xShape).c_str(),
                                              "shape must be [T, D] or [B, S, D], with positive D");
        return ge::GRAPH_FAILED;
    }
    const int64_t d = xShape.GetDim(xShape.GetDimNum() - 1);
    if (d > kMaximumD || d % kDAlignment != 0) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "D", std::to_string(d).c_str(),
                                              "D must be in [16, 16384] and divisible by 16");
        return ge::GRAPH_FAILED;
    }
    d_ = static_cast<uint32_t>(d);
    totalRows_ = 1;
    for (int64_t axis = 0; axis < xShape.GetDimNum() - 1; ++axis) {
        const int64_t dimension = xShape.GetDim(axis);
        if (dimension <= 0 || totalRows_ > std::numeric_limits<uint32_t>::max() / static_cast<uint64_t>(dimension)) {
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                context_->GetNodeName(), ("x dimension " + std::to_string(axis)).c_str(),
                std::to_string(dimension).c_str(),
                "dimension must be positive and the product of leading dimensions must fit uint32");
            return ge::GRAPH_FAILED;
        }
        totalRows_ *= static_cast<uint64_t>(dimension);
    }
    if (totalRows_ == 0 || totalRows_ > std::numeric_limits<uint32_t>::max()) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "total token count",
                                              std::to_string(totalRows_).c_str(),
                                              "total token count must be in [1, UINT32_MAX]");
        return ge::GRAPH_FAILED;
    }

    const gert::Shape& residual = context_->GetInputShape(kResidualInputIndex)->GetStorageShape();
    if (!HasTrailingShape(residual, xShape.GetDimNum() + 1U, kHeadCount, d_)) {
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context_->GetNodeName(), "residual", ShapeToString(residual).c_str(),
                                              "shape must be [T, 4, D] or [B, S, 4, D], matching x layout and D");
        return ge::GRAPH_FAILED;
    }
    for (int64_t axis = 0; axis < xShape.GetDimNum() - 1; ++axis) {
        if (residual.GetDim(axis) != xShape.GetDim(axis)) {
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context_->GetNodeName(), "residual", ShapeToString(residual).c_str(),
                                                  ("leading dimensions must match x " + ShapeToString(xShape)).c_str());
            return ge::GRAPH_FAILED;
        }
    }

    const auto* attrs = context_->GetAttrs();
    if (attrs == nullptr) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "attrs", "nullptr",
                                              "operator attributes must be available");
        return ge::GRAPH_FAILED;
    }
    const int64_t* opImplMode = attrs->GetAttrPointer<int64_t>(kOpImplModeAttrIndex);
    constexpr int64_t kFp32Mode = static_cast<int64_t>(mega_mhc::ProjectionMode::FP32);
    constexpr int64_t kHf32Mode = static_cast<int64_t>(mega_mhc::ProjectionMode::HF32);
    constexpr int64_t kThreeBf16Mode = static_cast<int64_t>(mega_mhc::ProjectionMode::THREE_BF16);
    const int64_t mode = opImplMode == nullptr ? kFp32Mode : *opImplMode;
    if (mode != kFp32Mode && mode != kHf32Mode && mode != kThreeBf16Mode) {
        OP_LOGE_FOR_INVALID_VALUE(context_->GetNodeName(), "op_impl_mode", std::to_string(mode).c_str(),
                                  "0 (FP32), 1 (HF32/2BF16), or 2 (3BF16)");
        return ge::GRAPH_FAILED;
    }
    projectionMode_ = mode == kFp32Mode ? mega_mhc::ProjectionMode::FP32 :
                      mode == kHf32Mode ? mega_mhc::ProjectionMode::HF32 :
                                          mega_mhc::ProjectionMode::THREE_BF16;

    inputType_ = context_->GetInputDesc(kXInputIndex)->GetDataType();
    if ((inputType_ != ge::DT_FLOAT16 && inputType_ != ge::DT_BF16) ||
        context_->GetInputDesc(kResidualInputIndex)->GetDataType() != inputType_) {
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
            context_->GetNodeName(), "x dtype, residual dtype",
            (ge::TypeUtils::DataTypeToSerialString(inputType_) + ", " +
             ge::TypeUtils::DataTypeToSerialString(context_->GetInputDesc(kResidualInputIndex)->GetDataType()))
                .c_str(),
            "x and residual must have the same FLOAT16 or BFLOAT16 dtype");
        return ge::GRAPH_FAILED;
    }
    weightType_ = context_->GetInputDesc(kRmsNorm1WeightInputIndex)->GetDataType();
    if (weightType_ != ge::DT_FLOAT && weightType_ != inputType_) {
        OP_LOGE_FOR_INVALID_DTYPE(context_->GetNodeName(), "rms_norm_1_weight",
                                  ge::TypeUtils::DataTypeToSerialString(weightType_).c_str(),
                                  "the same dtype as x, or FLOAT");
        return ge::GRAPH_FAILED;
    }
    if (projectionMode_ == mega_mhc::ProjectionMode::THREE_BF16 &&
        (inputType_ != ge::DT_BF16 || weightType_ != ge::DT_FLOAT)) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "op_impl_mode", "2",
                                              "3BF16 mode requires BF16 activations and FP32 RMS weights");
        return ge::GRAPH_FAILED;
    }

    const auto& hPost = context_->GetInputShape(kPostMixInputIndex)->GetStorageShape();
    const auto& hRes = context_->GetOptionalInputShape(kCombResMixInputIndex)->GetStorageShape();
    const auto& phi = context_->GetInputShape(kFnInputIndex)->GetStorageShape();
    const auto& alpha = context_->GetInputShape(kMixScalesInputIndex)->GetStorageShape();
    const auto& bias = context_->GetInputShape(kMixBasesInputIndex)->GetStorageShape();
    const auto& gamma1 = context_->GetInputShape(kRmsNorm1WeightInputIndex)->GetStorageShape();
    const uint64_t q = kProjectionQ;
    k_ = kHeadCount * d_;
    const auto fnDtype = context_->GetInputDesc(kFnInputIndex)->GetDataType();
    phiPrePacked_ = (projectionMode_ == mega_mhc::ProjectionMode::HF32 ||
                     projectionMode_ == mega_mhc::ProjectionMode::THREE_BF16) &&
                    inputType_ == ge::DT_BF16 && weightType_ == ge::DT_FLOAT && fnDtype == ge::DT_BF16 &&
                    phi.GetDimNum() == 3U;
    const int64_t expectedPackedParts =
        projectionMode_ == mega_mhc::ProjectionMode::HF32 ? kPackedTwoBf16Parts : kPackedThreeBf16Parts;
    const bool phiShapeValid =
        phiPrePacked_ ? (phi.GetDimNum() == 3U && phi.GetDim(0) == expectedPackedParts &&
                         phi.GetDim(1) == static_cast<int64_t>(q) && phi.GetDim(2) == static_cast<int64_t>(k_)) :
                        HasMatrixShape(phi, static_cast<int64_t>(q), k_);
    const bool stateShapesValid = HasTrailingShape(hPost, xShape.GetDimNum() + 1U, kHeadCount, 1U) &&
                                  HasTrailingShape(hRes, xShape.GetDimNum() + 1U, kHeadCount, kHeadCount);
    const bool parameterShapesValid = phiShapeValid && HasVectorShape(alpha, kAlphaElements) &&
                                      HasVectorShape(bias, static_cast<int64_t>(q)) && HasVectorShape(gamma1, d_);
    if (!stateShapesValid || !parameterShapesValid) {
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
            context_->GetNodeName(), "post_mix, comb_res_mix, fn, mix_scales, mix_bases, rms_norm_1_weight",
            (ShapeToString(hPost) + ", " + ShapeToString(hRes) + ", " + ShapeToString(phi) + ", " +
             ShapeToString(alpha) + ", " + ShapeToString(bias) + ", " + ShapeToString(gamma1))
                .c_str(),
            ("expected post_mix [..., 4, 1], comb_res_mix [..., 4, 4], fn [24, " + std::to_string(k_) +
             "] or packed [2/3, 24, " + std::to_string(k_) + "], mix_scales [3], mix_bases [24], rms_norm_1_weight [" +
             std::to_string(d_) + "]")
                .c_str());
        return ge::GRAPH_FAILED;
    }
    for (int64_t axis = 0; axis < xShape.GetDimNum() - 1; ++axis) {
        if (hPost.GetDim(axis) != xShape.GetDim(axis) || hRes.GetDim(axis) != xShape.GetDim(axis)) {
            OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                context_->GetNodeName(), "post_mix, comb_res_mix",
                (ShapeToString(hPost) + ", " + ShapeToString(hRes)).c_str(),
                ("leading dimensions must match x " + ShapeToString(xShape)).c_str());
            return ge::GRAPH_FAILED;
        }
    }

    if (hasShiftedPrevMix_) {
        const auto* mixShape = context_->GetOptionalInputShape(kShiftedPrevMixInputIndex);
        if (mixShape == nullptr || mixShape->GetStorageShape() != hPost) {
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                context_->GetNodeName(), "shifted_prev_mix",
                (mixShape == nullptr ? std::string("nullptr") : ShapeToString(mixShape->GetStorageShape())).c_str(),
                ("expected the same shape as post_mix " + ShapeToString(hPost)).c_str());
            return ge::GRAPH_FAILED;
        }
    }

    for (size_t index = kPostMixInputIndex; index < kInputCount; ++index) {
        if (MayOmitInput(index) && context_->GetDynamicInputTensor(index, 0) == nullptr) {
            continue;
        }
        const auto* desc =
            (index >= kFirstOptionalInputIndex) ? context_->GetOptionalInputDesc(index) : context_->GetInputDesc(index);
        const bool rmsWeight = index == kRmsNorm1WeightInputIndex || index == kRmsNorm0WeightInputIndex ||
                               index == kRmsNormMidWeightInputIndex;
        const auto expectedType =
            (index == kFnInputIndex && phiPrePacked_) ? ge::DT_BF16 : (rmsWeight ? weightType_ : ge::DT_FLOAT);
        if (desc->GetDataType() != expectedType) {
            OP_LOGE_FOR_INVALID_DTYPE(context_->GetNodeName(), kInputNames[index],
                                      ge::TypeUtils::DataTypeToSerialString(desc->GetDataType()).c_str(),
                                      ge::TypeUtils::DataTypeToSerialString(expectedType).c_str());
            return ge::GRAPH_FAILED;
        }
    }

    hasRms0_ = context_->GetDynamicInputTensor(kRmsNorm0WeightInputIndex, 0) != nullptr;
    hasMid_ = context_->GetDynamicInputTensor(kRmsNormMidWeightInputIndex, 0) != nullptr;
    if (hasRms0_) {
        const auto* gamma0Context = context_->GetOptionalInputShape(kRmsNorm0WeightInputIndex);
        if (gamma0Context == nullptr || !HasVectorShape(gamma0Context->GetStorageShape(), d_)) {
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                context_->GetNodeName(), "rms_norm_0_weight",
                (gamma0Context == nullptr ? std::string("nullptr") : ShapeToString(gamma0Context->GetStorageShape()))
                    .c_str(),
                ("expected [" + std::to_string(d_) + "]").c_str());
            return ge::GRAPH_FAILED;
        }
    }
    if (hasMid_) {
        const auto& gamma2 = context_->GetOptionalInputShape(kRmsNormMidWeightInputIndex)->GetStorageShape();
        if (!HasVectorShape(gamma2, k_)) {
            OP_LOGE_FOR_INVALID_SHAPE(context_->GetNodeName(), "rms_norm_mid_weight", ShapeToString(gamma2).c_str(),
                                      ("[" + std::to_string(k_) + "]").c_str());
            return ge::GRAPH_FAILED;
        }
    }

    const float* normEps = attrs->GetAttrPointer<float>(kNormEpsAttrIndex);
    const float* mhcPreNormEps = attrs->GetAttrPointer<float>(kHcNormEpsAttrIndex);
    const float* hcEps = attrs->GetAttrPointer<float>(kHcEpsAttrIndex);
    const auto* hcMult = attrs->GetAttrPointer<int64_t>(kHcMultAttrIndex);
    const auto* postScale = attrs->GetAttrPointer<float>(kPostScaleAttrIndex);
    const auto* sinkhornEps = attrs->GetAttrPointer<float>(kSinkhornEpsAttrIndex);
    const auto* sinkhornIters = attrs->GetAttrPointer<int64_t>(kSinkhornItersAttrIndex);
    const auto* rmsScale = attrs->GetAttrPointer<float>(kRmsNormScaleAttrIndex);
    const auto* outputModeAttr = attrs->GetAttrPointer<int64_t>(kOutputModeAttrIndex);
    const int64_t outputMode = outputModeAttr == nullptr ? kOutputModeUnquantized : *outputModeAttr;
    if (outputMode < kOutputModeUnquantized || outputMode > kOutputModeDual) {
        OP_LOGE_FOR_INVALID_VALUE(context_->GetNodeName(), "output_mode", std::to_string(outputMode).c_str(),
                                  "0, 1 or 2");
        return ge::GRAPH_FAILED;
    }
    outputMode_ = static_cast<uint32_t>(outputMode);
    tilingData_.set_outputMode(outputMode_);
    auto scaleShape = xShape;
    scaleShape.SetDim(xShape.GetDimNum() - 1U, (d_ + kQuantPairElements - 1U) / kQuantPairElements);
    scaleShape.AppendDim(kQuantScalesPerPair);
    const gert::Shape* expectedShapes[] = {&residual,
                                           &hPost,
                                           &hRes,
                                           &hPost,
                                           HasUnquantizedOutput() ? &xShape : nullptr,
                                           HasMxFp8Output() ? &xShape : nullptr,
                                           HasMxFp8Output() ? &scaleShape : nullptr};
    const ge::DataType outputTypes[] = {inputType_, ge::DT_FLOAT,         ge::DT_FLOAT,      ge::DT_FLOAT,
                                        inputType_, ge::DT_FLOAT8_E4M3FN, ge::DT_FLOAT8_E8M0};
    // GE's compiler removes absent optional outputs from the tiling context.
    // ACLNN retains all seven slots, with empty tensors for inactive outputs.
    const size_t outputCount = context_->GetComputeNodeOutputNum();
    const size_t yActiveCount =
        static_cast<size_t>(HasUnquantizedOutput()) + (HasMxFp8Output() ? (kOutputCount - kYQuantOutputIndex) : 0U);
    const size_t activeOutputCount = kNewPrevMixOutputIndex + static_cast<size_t>(hasShiftedPrevMix_) + yActiveCount;
    const bool compactOutputs = outputCount != kOutputCount;
    if (compactOutputs && outputCount != activeOutputCount) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "output count",
                                              std::to_string(outputCount).c_str(),
                                              "outputs must contain all seven slots or exactly the active outputs");
        return ge::GRAPH_FAILED;
    }
    size_t physicalOutput = 0U;
    for (uint32_t index = 0U; index < kOutputCount; ++index) {
        const auto* expected = index == kNewPrevMixOutputIndex && !hasShiftedPrevMix_ ? nullptr : expectedShapes[index];
        const bool absent = compactOutputs && expected == nullptr;
        const size_t outputIndex = compactOutputs ? physicalOutput : index;
        const auto* desc = absent ? nullptr : context_->GetOutputDesc(outputIndex);
        const auto* shape = absent ? nullptr : context_->GetOutputShape(outputIndex);
        physicalOutput += absent ? 0U : 1U;
        if (expected == nullptr) {
            // Launchers may retain inactive slots as an empty tensor of the declared dtype.
            if (desc == nullptr ||
                (shape != nullptr && desc->GetDataType() == outputTypes[index] &&
                 shape->GetStorageShape().GetDimNum() == 1U && shape->GetStorageShape().GetDim(0) == 0)) {
                continue;
            }
        } else if (desc != nullptr && shape != nullptr && desc->GetDataType() == outputTypes[index] &&
                   shape->GetStorageShape() == *expected) {
            continue;
        }
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            context_->GetNodeName(), kOutputNames[index], "invalid output shape or dtype",
            expected == nullptr ? "inactive output must be absent or empty with its declared dtype" :
                                  "active output must match the mode-dependent shape and dtype");
        return ge::GRAPH_FAILED;
    }
    hcPostScale_ = postScale == nullptr ? kDefaultHcPostScale : *postScale;
    sinkhornEps_ = sinkhornEps == nullptr ? kDefaultEpsilon : *sinkhornEps;
    const int64_t iterations = sinkhornIters == nullptr ? 0 : *sinkhornIters;
    if ((hcMult != nullptr && *hcMult != kRequiredHcMultiplier) || !std::isfinite(hcPostScale_) ||
        !std::isfinite(sinkhornEps_) || sinkhornEps_ <= 0.0f ||
        (iterations != 0 && iterations != kNormalizedSinkhornIters) ||
        (rmsScale != nullptr && *rmsScale != kSupportedRmsNormScale)) {
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
            context_->GetNodeName(), "hc_mult, hc_post_scale, sinkhorn_eps, num_sinkhorn_iters, rms_norm_scale",
            (std::to_string(hcMult == nullptr ? kRequiredHcMultiplier : *hcMult) + ", " + std::to_string(hcPostScale_) +
             ", " + std::to_string(sinkhornEps == nullptr ? kDefaultEpsilon : *sinkhornEps) + ", " +
             std::to_string(sinkhornIters == nullptr ? 0 : *sinkhornIters) + ", " +
             std::to_string(rmsScale == nullptr ? kSupportedRmsNormScale : *rmsScale))
                .c_str(),
            "hc_mult must be 4, hc_post_scale finite, sinkhorn_eps finite and positive, "
            "num_sinkhorn_iters must be 0 or 20, and rms_norm_scale must be 1");
        return ge::GRAPH_FAILED;
    }
    numSinkhornIters_ = static_cast<uint32_t>(iterations);
    normEps_ = normEps == nullptr ? kDefaultEpsilon : *normEps;
    mhcPreNormEps_ = mhcPreNormEps == nullptr ? kDefaultEpsilon : *mhcPreNormEps;
    hcEps_ = hcEps == nullptr ? kDefaultEpsilon : *hcEps;
    if (!std::isfinite(normEps_) || normEps_ <= 0.0f || !std::isfinite(mhcPreNormEps_) || mhcPreNormEps_ <= 0.0f ||
        !std::isfinite(hcEps_) || hcEps_ <= 0.0f) {
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
            context_->GetNodeName(), "rms_norm_eps, hc_norm_eps, hc_pre_eps",
            (std::to_string(normEps_) + ", " + std::to_string(mhcPreNormEps_) + ", " + std::to_string(hcEps_)).c_str(),
            "all epsilon values must be finite and greater than zero");
        return ge::GRAPH_FAILED;
    }
    if (projectionMode_ == mega_mhc::ProjectionMode::THREE_BF16) {
        scheduleMode_ = mega_mhc::ScheduleMode::MK;
    } else {
        const uint64_t bsThreshold = hasMid_ && mode == kHf32Mode ? kWithMidHf32BsRows : kOtherBsRows;
        scheduleMode_ = (hasMid_ || mode == kHf32Mode) && totalRows_ >= bsThreshold ? mega_mhc::ScheduleMode::BS :
                                                                                      mega_mhc::ScheduleMode::MK;
    }
    return ge::GRAPH_SUCCESS;
}

bool MegaMhcTiling::SupportsFullPipeline() const
{
    using Limits = MegaMhc::PipelineLimits;
    return aicCount_ >= Limits::CoreCount && aivCount_ >= kAivPerAic * Limits::CoreCount &&
           ubBytes_ >= Limits::UbBytes && l1Bytes_ >= Limits::L1Bytes && l0ABytes_ >= Limits::L0ABytes &&
           l0BBytes_ >= Limits::L0BBytes;
}

bool MegaMhcTiling::HasUnquantizedOutput() const
{
    return outputMode_ == kOutputModeUnquantized || outputMode_ == kOutputModeDual;
}

bool MegaMhcTiling::HasMxFp8Output() const
{
    return outputMode_ == kOutputModeMxFp8 || outputMode_ == kOutputModeDual;
}

void MegaMhcTiling::FillCommonTilingData()
{
    tilingData_.set_totalRows(static_cast<uint32_t>(totalRows_));
    tilingData_.set_d(d_);
    tilingData_.set_k(k_);
    tilingData_.set_normEps(normEps_);
    tilingData_.set_mhcPreNormEps(mhcPreNormEps_);
    tilingData_.set_hcEps(hcEps_);
    tilingData_.set_hcPostScale(hcPostScale_);
    tilingData_.set_sinkhornEps(sinkhornEps_);
    tilingData_.set_numSinkhornIters(numSinkhornIters_);
    tilingData_.set_outputMode(outputMode_);
    tilingData_.set_projectionMode(static_cast<uint32_t>(projectionMode_));
    tilingData_.set_reservedPad(0U);
    tilingData_.set_waveEpilogueInplace(0U);
    tilingData_.set_waveProducerResidualSlots(kSlotCount);
    tilingData_.set_phiPrePacked(phiPrePacked_ ? 1U : 0U);
    tilingData_.set_packedPhiOffset(0ULL);
}

/** Serialize the host-selected M/K grid and all Cube loop/tail decisions into TilingData. */
void MegaMhcTiling::FillCubeTilingData()
{
    tilingData_.set_activeAiv(cubeTiling_.activeAiv);
    tilingData_.set_kGrid(cubeTiling_.kGrid);
    tilingData_.set_mWaveCount(cubeTiling_.mWaveCount);
    tilingData_.set_rowsPerWave(cubeTiling_.rowsPerWave);
    tilingData_.set_lastWaveMGrid(cubeTiling_.lastWaveMGrid);
    tilingData_.set_mTile(cubeTiling_.mTile);
    tilingData_.set_splitK(cubeTiling_.splitK);
    tilingData_.set_largeKCoreCount(cubeTiling_.largeKCoreCount);
    tilingData_.set_shortSplitK(cubeTiling_.shortSplitK);
    tilingData_.set_shortKCoreL1FullLoops(cubeTiling_.shortKCoreL1FullLoops);
    tilingData_.set_l1K(cubeTiling_.l1K);
    tilingData_.set_l1KFullLoops(cubeTiling_.l1KFullLoops);
    tilingData_.set_l1KTail(cubeTiling_.l1KTail);
    tilingData_.set_lastKCoreL1FullLoops(cubeTiling_.lastKCoreL1FullLoops);
    tilingData_.set_lastKCoreL1Tail(cubeTiling_.lastKCoreL1Tail);
    tilingData_.set_lastMCoreRows(cubeTiling_.lastMCoreRows);
    tilingData_.set_loadMStride(cubeTiling_.loadMStride);
    tilingData_.set_loadNStride(cubeTiling_.loadNStride);
    tilingData_.set_fullL0LoadKStep(cubeTiling_.fullL0LoadKStep);
    tilingData_.set_l0TailLoadKStep(cubeTiling_.l0TailLoadKStep);
    tilingData_.set_tailL1TailLoadKStep(cubeTiling_.tailL1TailLoadKStep);
    tilingData_.set_lastCoreTailLoadKStep(cubeTiling_.lastCoreTailLoadKStep);
    tilingData_.set_baseK(cubeTiling_.baseK);
    // Mmad API requires PIPE_M when (m/16)*(n/16)<10; decide once on Host.
    tilingData_.set_mmadNeedsBarrier(
        (cubeTiling_.nzM / kMmadBlockSize) * (cubeTiling_.nzN / kMmadBlockSize) < kMmadBarrierRepeatLimit ? 1U : 0U);
    tilingData_.set_nzM(cubeTiling_.nzM);
    tilingData_.set_nzN(cubeTiling_.nzN);
    tilingData_.set_l1ASlotElements(cubeTiling_.l1ASlotElements);
    tilingData_.set_l1BOffsetElements(cubeTiling_.l1BOffsetElements);
    tilingData_.set_l1BSlotElements(cubeTiling_.l1BSlotElements);
    tilingData_.set_l0ASlotElements(cubeTiling_.l0ASlotElements);
    tilingData_.set_l0BSlotElements(cubeTiling_.l0BSlotElements);
    tilingData_.set_l0CSlotElements(cubeTiling_.l0CSlotElements);

    tilingData_.set_l0KFullLoops(cubeTiling_.l0KLoops);
    tilingData_.set_l0KTail(cubeTiling_.l0KTail);
    tilingData_.set_tailL1L0FullLoops(cubeTiling_.tailL1L0FullLoops);
    tilingData_.set_tailL1L0Tail(cubeTiling_.tailL1L0Tail);
    tilingData_.set_lastCoreTailL1L0FullLoops(cubeTiling_.lastCoreTailL1L0FullLoops);
    tilingData_.set_lastCoreTailL1L0Tail(cubeTiling_.lastCoreTailL1L0Tail);
    tilingData_.set_partialGroupK(cubeTiling_.partialGroupK);
    tilingData_.set_partialGroupCount(cubeTiling_.partialGroupCount);
}

/** Plan the small-batch 2BF16/3BF16 M16SplitK / M16SplitKCompact / M16SplitKPaired schedules. */
bool MegaMhcTiling::TryM16SplitK()
{
    using namespace MegaMhc::Schedule::M16SplitK;
    constexpr uint32_t groupRows = MaxPanels * PanelRows;
    // Leave BS=256 to Fused256/ResidentMid.
    if (totalRows_ == 256U) {
        return false;
    }
    const bool isTwoParts = projectionMode_ == mega_mhc::ProjectionMode::HF32;
    const bool isThreeParts = projectionMode_ == mega_mhc::ProjectionMode::THREE_BF16;
    const bool hasResidentPhi = phiPrePacked_ || isTwoParts;
    if ((!hasRms0_ && (hasMid_ || !hasResidentPhi)) || hasShiftedPrevMix_ || inputType_ != ge::DT_BF16 ||
        weightType_ != ge::DT_FLOAT || (!isTwoParts && !isThreeParts) || totalRows_ > 2U * groupRows ||
        d_ % (2U * ColumnAlignment) != 0U) {
        return false;
    }

    const uint64_t runtimeBytes = std::max<uint64_t>(libWorkspaceBytes_, kRuntimeWorkspaceBytes);
    const uint32_t rows = static_cast<uint32_t>(totalRows_);
    const bool hasMxFp8 = HasMxFp8Output();
    const bool fixed = hasRms0_ && hasMxFp8 && numSinkhornIters_ == kNormalizedSinkhornIters;

    // Two rows per AIV let readout overlap the two halves of Sinkhorn at D=5120.
    const bool usePaired = hasResidentPhi && d_ == PairedHidden && rows > kAivPerAic * CoreCount;
    if (usePaired && l0CBytes_ >= MegaMhc::PipelineLimits::PairedL0CBytes && (!hasMid_ || fixed)) {
        const uint32_t groups = rows > groupRows ? 2U : 1U;
        if (groups == 2U && !fixed) {
            return false;
        }
        tilingData_.set_phiPrePacked(phiPrePacked_ ? 1U : 0U);
        tilingData_.set_activeAiv(kAivPerAic * CoreCount);
        tilingData_.set_kGrid(CoreCount);
        tilingData_.set_baseK(PreBaseK);
        tilingData_.set_mTile(PanelRows);
        tilingData_.set_mainUbBytes(MegaMhc::PipelineLimits::UbBytes);
        tilingData_.set_l1PeakBytes(MegaMhc::PipelineLimits::L1Bytes);
        const uint64_t userBytes = static_cast<uint64_t>(groups) * groupRows * CoreCount * PacketFloats * sizeof(float);
        workspaceBytes_ = userBytes + runtimeBytes;
        const uint64_t mode = rows == groupRows ? MEGA_MHC_M16_SPLIT_K_PAIRED : MEGA_MHC_M16_SPLIT_K_PAIRED_TAIL;
        tilingKey_ = GET_TPL_TILING_KEY(mode, hasMid_, isTwoParts, !hasRms0_, fixed);
        blockDim_ = CoreCount;
        return true;
    }

    if (rows > groupRows) {
        return false;
    }
    const uint32_t panels = (rows + PanelRows - 1U) / PanelRows;
    const uint32_t grid = SelectPostDGrid(rows, d_);
    if (grid == 0U) {
        return false;
    }
    const uint32_t span = (d_ / grid + ColumnAlignment - 1U) / ColumnAlignment * ColumnAlignment;
    // Mid reuses gamma0 and x storage for four gamma slices and the cross-shard sum.
    uint32_t tileLimit = MaxColumnTile;
    if (hasMid_) {
        const uint64_t inputs = static_cast<uint64_t>(span) * sizeof(float) +
                                static_cast<uint64_t>(StageRows) * d_ * sizeof(uint16_t) + UbAlign;
        const uint64_t mid = static_cast<uint64_t>(kHeadCount) * span * sizeof(float) +
                             static_cast<uint64_t>(grid) * StageRows * GramFloats * sizeof(float);
        const uint64_t fixedBytes = PostMetaBytes + inputs + static_cast<uint64_t>(Diagonal) * span * sizeof(uint16_t);
        constexpr uint64_t fixAlignBytes = 2ULL * Diagonal * ColumnAlignment * sizeof(float);
        if (mid > inputs || fixedBytes + fixAlignBytes > ubBytes_) {
            return false;
        }
        tileLimit = std::min<uint64_t>(MaxColumnTile, (ubBytes_ - fixedBytes) / fixAlignBytes * ColumnAlignment);
    }
    const uint32_t steps = (span + tileLimit - 1U) / tileLimit;
    const uint32_t tile = (span / ColumnAlignment + steps - 1U) / steps * ColumnAlignment;
    const uint32_t splitK = k_ / CoreCount;
    const bool compact = hasResidentPhi && CanUseCompact(rows, d_);
    const uint32_t baseK = compact ? CompactBaseK : PreBaseK;
    const uint32_t kSteps = (splitK + baseK - 1U) / baseK;
    const uint32_t cols = isTwoParts ? PhiColumns2 : PhiColumns3;
    const uint32_t phiStep = baseK * cols * sizeof(uint16_t);
    const uint32_t phiBytes = kSteps * phiStep;
    const uint32_t panelBytes = PanelRows * splitK * sizeof(uint16_t);
    if (phiBytes >= l1Bytes_ || 2U * phiStep > l0BBytes_) {
        return false;
    }
    const uint64_t l1Panels = (l1Bytes_ - phiBytes) / panelBytes;
    const uint64_t l0aPanels = l0ABytes_ / (2ULL * PanelRows * baseK * sizeof(uint16_t));
    const uint64_t l0cPanels = l0CBytes_ / (static_cast<uint64_t>(PanelRows) * cols * sizeof(float));
    const uint64_t capacity = std::min(l1Panels, std::min(l0aPanels, l0cPanels));
    if (panels > capacity) {
        return false;
    }

    // Reserve enough AIVs for the residual gates. The remaining AIVs own the readout rows.
    constexpr uint32_t lanes = kAivPerAic * CoreCount;
    const bool splitSinkhorn = rows > CoreCount && numSinkhornIters_ != 0U;
    const uint32_t minSinkLanes = splitSinkhorn ? (rows + SinkBatch - 1U) / SinkBatch : 0U;
    const uint32_t readRows = (rows + lanes - minSinkLanes - 1U) / (lanes - minSinkLanes);
    const uint32_t freeLanes = lanes - (rows + readRows - 1U) / readRows;
    const uint32_t sinkRows = splitSinkhorn ? (rows + freeLanes - 1U) / freeLanes : 0U;

    const uint32_t groups = (rows + MixRows - 1U) / MixRows;
    const uint32_t tailTiles = steps / (grid + 1U);
    const bool splitPostTail = !hasMid_ && groups > 1U && grid < MaxFrontShards &&
                               groups * grid + groups - 1U <= CoreCount && tailTiles > 0U &&
                               tailTiles * grid <= GramFloats && grid * span == d_;
    const uint32_t gramPlanes = grid + static_cast<uint32_t>(splitPostTail);

    // Two Post residual buffers, two FIX buffers, and three 16x16 coefficient planes per AIV.
    const uint32_t bufBytes = kAivPerAic * Diagonal * tile * sizeof(uint16_t);
    const uint32_t coefBytes = kAivPerAic * kPostCoefParts * Diagonal * Diagonal * sizeof(uint16_t);
    const uint32_t postBytes = coefBytes + 2U * bufBytes;
    const uint32_t l1Peak = phiBytes + std::max(postBytes, panels * panelBytes);
    if (l1Peak > l1Bytes_ || coefBytes > l0ABytes_ || 2U * bufBytes > l0BBytes_ || 4U * bufBytes > l0CBytes_ ||
        !mega_mhc::M16SplitKFitsUb(d_, span, tile, panels, gramPlanes, readRows, sinkRows, ubBytes_, hasMid_, compact,
                                   hasRms0_)) {
        return false;
    }

    tilingData_.set_phiPrePacked(phiPrePacked_ ? 1U : 0U);
    tilingData_.set_activeAiv(kAivPerAic * CoreCount);
    tilingData_.set_mWaveCount(1U);
    tilingData_.set_rowsPerWave(CoreCount / grid * MixRows);
    tilingData_.set_kGrid(CoreCount);
    tilingData_.set_baseK(baseK);
    tilingData_.set_mTile(PanelRows);
    tilingData_.set_mainUbBytes(MegaMhc::PipelineLimits::UbBytes);
    tilingData_.set_l1PeakBytes(l1Peak);

    // Gram starts at workspace byte zero. Projection partials follow the padded Gram planes.
    const uint32_t padded = panels * PanelRows;
    const uint32_t gramBytes = gramPlanes * padded * GramFloats * sizeof(float);
    auto& m16 = tilingData_.m16SplitK;
    m16.set_postGrid(grid);
    m16.set_postSpan(span);
    m16.set_postTile(tile);
    m16.set_postSteps(steps);
    m16.set_postMainCols(splitPostTail ? (steps - tailTiles) * tile : 0U);
    m16.set_postTailTiles(splitPostTail ? tailTiles : 0U);
    m16.set_readRows(readRows);
    m16.set_sinkRows(sinkRows);
    m16.set_preKSpan(splitK);
    m16.set_preKSteps(kSteps);
    m16.set_panels(panels);
    m16.set_reserved(0U);
    m16.set_partialMmOffset(gramBytes);

    const uint64_t userBytes =
        static_cast<uint64_t>(gramBytes) + static_cast<uint64_t>(padded) * CoreCount * PacketFloats * sizeof(float);
    workspaceBytes_ = userBytes + runtimeBytes;
    const uint64_t mode = compact ? MEGA_MHC_M16_SPLIT_K_COMPACT : MEGA_MHC_M16_SPLIT_K;
    const bool compiledWidth = MegaMhc::Fused256Policy::CompiledWidths::Contains(d_);
    tilingKey_ = GET_TPL_TILING_KEY(mode, hasMid_, isTwoParts, !hasRms0_, compiledWidth);
    blockDim_ = CoreCount;
    return true;
}

/** Plan the 2BF16/3BF16 256-token wave or windowed ResidentMid schedule. */
ge::graphStatus MegaMhcTiling::DoFused256Tiling()
{
    using FusedPolicy = MegaMhc::Fused256Policy;
    constexpr uint64_t minRowsForTwoPairs = (FusedPolicy::MinInterleavedWaves - 1U) * FusedPolicy::WaveTokens + 1U;
    const bool isTwoParts = projectionMode_ == mega_mhc::ProjectionMode::HF32;
    const bool isThreeParts = projectionMode_ == mega_mhc::ProjectionMode::THREE_BF16;
    const bool wideHf32 = isTwoParts && hasMid_ && hasRms0_ && d_ > 5120U;
    const bool widerThree = isThreeParts && hasRms0_ && FusedPolicy::UsesCompactThreePlaneMid(d_);
    const uint64_t minRows = (wideHf32 || widerThree) ? 1ULL : minRowsForTwoPairs;
    const bool useResidentMid =
        hasMid_ && totalRows_ >= minRows && (widerThree || FusedPolicy::FitsResidentMid(d_, isTwoParts));
    // Staging needs a third wave and enough readout work to hide the extra synchronization.
    const bool dual = outputMode_ == kOutputModeDual;
    const bool threePhase = useResidentMid && widerThree && !hasShiftedPrevMix_ &&
                            totalRows_ > 2U * FusedPolicy::WaveTokens && (dual || numSinkhornIters_ != 0U);

    tilingData_.set_phiPrePacked(phiPrePacked_ ? 1U : 0U);
    tilingData_.set_partialMmOffset(0ULL);
    tilingData_.set_activeAiv(kAivPerAic * FusedPolicy::CoreCount);
    tilingData_.set_mainUbBytes(FusedPolicy::UbBytes);
    tilingData_.set_l1PeakBytes(FusedPolicy::L1Bytes);
    tilingData_.set_reservedPad(PlanResidentMidCleanFlags(totalRows_, d_, k_, useResidentMid, threePhase,
                                                          projectionMode_, phiPrePacked_, hasRms0_, numSinkhornIters_,
                                                          outputMode_) |
                                (threePhase ? MegaMhc::kResidentThreePhaseFlag : 0U));

    const uint64_t schedule = useResidentMid ? MEGA_MHC_HF32_RESIDENT_MID : MEGA_MHC_HF32_FUSED256;
    // Fused256 and ResidentMid handle optional RMS0 at runtime via gamma0 != nullptr.
    tilingKey_ = GET_TPL_TILING_KEY(schedule, hasMid_, isTwoParts, false, false);
    blockDim_ = FusedPolicy::CoreCount;
    const uint64_t runtimeBytes = std::max<uint64_t>(libWorkspaceBytes_, kRuntimeWorkspaceBytes);
    const uint64_t userBytes =
        threePhase ? kFused256PartialBytes / 2U * FusedPolicy::ThreePhaseSlots : kFused256PartialBytes;
    workspaceBytes_ = userBytes + runtimeBytes;
    return ge::GRAPH_SUCCESS;
}

/** Reserve concurrent producer and projection buffers before sizing the MidWave epilogue. */
bool MegaMhcTiling::FitMidWaveBuffers(const mega_mhc::CubeTilingInfo& c, uint64_t availableUb, bool scaleOnProjection,
                                      MidWavePlan& midWave) const
{
    const bool quantOutput = HasMxFp8Output();
    const uint32_t rows = c.mTile / kAivPerAic;
    const uint32_t tokens = rows / c.kGrid;
    const uint64_t producer = scaleOnProjection ? mega_mhc::CalcCachedGammaProducerUbSize(d_, 1U, c.splitK) :
                                                  mega_mhc::CalcProducerUbSize(d_, true, true, k_, 1U);
    uint64_t live = producer + MidProjectionBytes(c.mTile);
    if (scaleOnProjection) {
        if (rows > mega_mhc::kFp32VectorElements || c.l1KTail != 0U || c.lastKCoreL1Tail != 0U ||
            c.shortSplitK % c.l1K != 0U || tokens == 0U || rows % c.kGrid != 0U || tokens > MegaMhc::kMidStatsStride) {
            return false;
        }
        // Mid uses the original row-statistics buffer for scales and one vector per panel for Pre sums.
        live += mega_mhc::CalcUbAllocSize(static_cast<uint64_t>(c.l1KFullLoops) * mega_mhc::kFp32VectorElements *
                                          sizeof(float));
        live += mega_mhc::CalcUbAllocSize(static_cast<uint64_t>(MegaMhc::MidPartialElements(d_)) * sizeof(float));
    }
    const uint64_t epilogue = mega_mhc::CalcInplaceWaveEpilogueUbSize(d_, c.partialGroupCount, c.fixpipeRowStride,
                                                                      tokens, c.kGrid, hasShiftedPrevMix_, quantOutput);
    if (scaleOnProjection) {
        if (epilogue == 0U) {
            return false;
        }
        if (live + epilogue > availableUb) {
            if (tokens == kSlotCount &&
                live + epilogue - mega_mhc::CalcUbAllocSize(d_ * kInputStorageBytes) <= availableUb) {
                live -= mega_mhc::CalcUbAllocSize(d_ * kInputStorageBytes);
                midWave.singleProducerInput = true;
            } else {
                return false;
            }
        }
    }
    if (live > availableUb) {
        return false;
    }
    midWave.enabled = true;
    midWave.scaleOnProjection = scaleOnProjection;
    midWave.residualSlots = 1U;
    midWave.inputSlots = 1U;
    midWave.stageSlots = 1U;
    midWave.epilogueRows = 0U;
    uint64_t available = availableUb - live;
    uint64_t used = live;
    if (epilogue != 0U && epilogue <= available) {
        available -= epilogue;
        used += epilogue;
        midWave.epilogueRows = tokens;
    } else if (scaleOnProjection) {
        return false;
    }
    const uint64_t input = mega_mhc::CalcUbAllocSize(static_cast<uint64_t>(c.l1K) * rows * kInputStorageBytes);
    const uint64_t stage = mega_mhc::CalcUbAllocSize(static_cast<uint64_t>(c.l1K) * (rows + 1U) * sizeof(float));
    if (!scaleOnProjection) {
        const uint64_t extraPost = mega_mhc::CalcProducerUbSize(d_, true, true, k_, kSlotCount) - producer;
        if (extraPost + input <= available) {
            midWave.residualSlots = kSlotCount;
            available -= extraPost;
            used += extraPost;
        }
    }
    if (input <= available) {
        midWave.inputSlots = kSlotCount;
        used += input;
        available -= input;
        if (stage <= available) {
            midWave.stageSlots = kSlotCount;
            used += stage;
        }
    }
    midWave.ubPeak = used;
    return true;
}

/** Validate a fixed MidWave (mTile, kGrid) geometry and concurrent UB budget. */
bool MegaMhcTiling::TryMidGrid(uint32_t mTile, uint32_t kGrid, bool scaleOnProjection,
                               mega_mhc::CubeTilingParams& outRequest, mega_mhc::CubeTilingInfo& outCube,
                               MidWavePlan& outMidWave) const
{
    if (kGrid == 0U || k_ == 0U) {
        return false;
    }
    const uint64_t availableUb = ubBytes_;
    const bool quantOutput = HasMxFp8Output();
    mega_mhc::CubeTilingParams request{};
    request.rows = totalRows_;
    request.schedule = mega_mhc::ScheduleMode::MK;
    request.wavePipeline = true;
    request.preferCompleteWaves = false;
    request.k = k_;
    request.q = kProjectionQ;
    request.d = d_;
    request.ubBytes = availableUb;
    request.packedNz = MegaMhc::ProjectionTraits<MegaMhc::kWithMidProjectionTransport>::kPackedNz;
    request.aicCount = aicCount_;
    request.aivCount = aivCount_;
    request.l1ABytes = l1Bytes_ / kL1HalfDivisor;
    request.l1BBytes = l1Bytes_ - request.l1ABytes;
    request.l0ABytes = l0ABytes_;
    request.l0BBytes = l0BBytes_;
    request.l0CBytes = l0CBytes_;
    request.mode = projectionMode_;
    request.maxReuseMStages = 1U;
    request.fixedMidWaveKGrid = kGrid;
    request.fixedMidWaveMTile = mTile;
    request.quantOutput = quantOutput;

    const uint64_t panelBytes = static_cast<uint64_t>(mTile) * kMidPanelK * sizeof(float);
    request.l1ABytes = std::min(request.l1ABytes, static_cast<uint64_t>(kSlotCount) * panelBytes);
    // Keep a single partial per owner when the last shard still feeds two projection callbacks.
    const uint32_t stripe = kGrid * kMidPanelK;
    const uint32_t shard = static_cast<uint32_t>(CeilDiv(k_, stripe)) * kMidPanelK;
    if (shard > kMidMaxPartialK || k_ < (kGrid - 1U) * shard + kMinimumWaveKLoops * kMidPanelK) {
        const uint32_t pairs = static_cast<uint32_t>(CeilDiv(k_, 2U * stripe));
        if (pairs == 0U) {
            return false;
        }
        const uint32_t triples = static_cast<uint32_t>(CeilDiv(k_, 3U * stripe));
        const uint32_t tail = (k_ / kMidPanelK) % pairs;
        const bool balanced = 3U * triples <= 2U * pairs || (tail != 0U && tail < kMinimumWaveKLoops);
        const bool useThree = scaleOnProjection && k_ % (2U * stripe) != 0U && balanced;
        request.wavePartialK = static_cast<uint64_t>(useThree ? triples : pairs) * kMidPanelK;
    }

    mega_mhc::CubeTilingInfo cube{};
    if (!request.packedNz || !mega_mhc::CalcCubeTiling(request, cube) || cube.mWaveCount < kMinimumWaveCount ||
        cube.l1K != kMidPanelK || cube.lastKCoreL1FullLoops < kMinimumWaveKLoops ||
        cube.partialGroupK > kMidMaxPartialK ||
        (cube.mWaveCount == kMinimumWaveCount && cube.lastWaveRows * 2U < cube.rowsPerWave)) {
        return false;
    }
    MidWavePlan midWave{};
    if (!FitMidWaveBuffers(cube, availableUb, scaleOnProjection, midWave)) {
        return false;
    }
    outRequest = request;
    outCube = cube;
    outMidWave = midWave;
    return true;
}

/** Try the FP32 MidWave schedule for BF16 5-op inputs on full Ascend 950 hardware. */
bool MegaMhcTiling::TryMidWave(mega_mhc::CubeTilingParams& outRequest, mega_mhc::CubeTilingInfo& outCube,
                               MidWavePlan& outMidWave) const
{
    if (inputType_ != ge::DT_BF16 || !hasMid_ || !hasRms0_ || projectionMode_ != mega_mhc::ProjectionMode::FP32 ||
        hasShiftedPrevMix_ || !SupportsFullPipeline()) {
        return false;
    }
    using Limits = MegaMhc::PipelineLimits;
    constexpr uint32_t halfGrid = Limits::CoreCount / 2U;
    constexpr uint32_t narrowGrid = halfGrid / 2U;
    constexpr uint32_t longWave = kMidMaxTileM * Limits::CoreCount / narrowGrid;
    constexpr uint32_t minPanels = 5U;
    if (d_ % kMidPanelK == 0U) {
        constexpr uint32_t stripe = halfGrid * kMidPanelK;
        const bool uneven = k_ % stripe != 0U && k_ <= halfGrid * kMidMaxPartialK;
        const bool widenM = (k_ <= minPanels * stripe || uneven) && totalRows_ >= kMinimumWaveCount * longWave;
        const uint32_t grid = widenM ? narrowGrid : halfGrid;
        const uint32_t step = grid * kAivPerAic;
        // Balance whole AIV groups across waves, then shrink M to fit UB. Keep at least two tokens per AIV.
        constexpr uint32_t groupRows = Limits::CoreCount * kAivPerAic;
        const uint64_t groups = CeilDiv(totalRows_, groupRows);
        const uint64_t waves = std::max<uint64_t>(kMinimumWaveCount, CeilDiv(groups, kMidMaxTileM / step));
        const uint32_t maxTile = static_cast<uint32_t>(CeilDiv(groups, waves)) * step;
        for (uint32_t m = maxTile; m >= kSlotCount * step; m -= step) {
            if (TryMidGrid(m, grid, true, outRequest, outCube, outMidWave)) {
                return true;
            }
        }
    }
    // The legacy producer normalizes Post in place and may use Cube readout without MXFP8 output.
    if (HasMxFp8Output()) {
        return false;
    }
    constexpr uint32_t compactM = kMidMaxTileM / 2U;
    constexpr uint32_t compactWave = compactM * Limits::CoreCount / halfGrid;
    const bool shortShard = k_ / halfGrid < (minPanels + 1U) * kMidPanelK;
    const uint32_t compactLimit = (shortShard ? kMinimumWaveCount : kQuadA1MinWaves) * compactWave;
    mega_mhc::CubeTilingParams compactReq{};
    mega_mhc::CubeTilingInfo compactCube{};
    MidWavePlan compactMid{};
    if (totalRows_ <= compactLimit && TryMidGrid(compactM, halfGrid, false, compactReq, compactCube, compactMid) &&
        compactMid.epilogueRows != 0U) {
        outRequest = compactReq;
        outCube = compactCube;
        outMidWave = compactMid;
        return true;
    }
    const bool fillK = k_ / Limits::CoreCount >= minPanels * kMidPanelK;
    const bool fillM = shortShard && totalRows_ >= kMinimumWaveCount * longWave;
    const uint32_t grid = fillK ? Limits::CoreCount : (fillM ? narrowGrid : halfGrid);
    const uint64_t single = mega_mhc::CalcProducerUbSize(d_, true, true, k_, 1U);
    if (single + MidProjectionBytes(kMidMaxTileM) <= ubBytes_) {
        return TryMidGrid(kMidMaxTileM, grid, false, outRequest, outCube, outMidWave);
    }
    // Drop one complete row per AIV so the resident Mid weights and padded projection tile still fit.
    return TryMidGrid(kMidMaxTileM - halfGrid * kAivPerAic, halfGrid, false, outRequest, outCube, outMidWave);
}

/** Check whether the MidWave tail can reuse the Post Cube ring for BF16 readout. */
bool MegaMhcTiling::FitsCubeReadout(const mega_mhc::CubeTilingInfo& c, uint64_t availableUb) const
{
    using FusedPolicy = MegaMhc::Fused256Policy;
    if (HasMxFp8Output() || !FusedPolicy::CompiledWidths::Contains(d_) ||
        c.activeAiv != kAivPerAic * MegaMhc::PipelineLimits::CoreCount || l0CBytes_ < FusedPolicy::L0CBytes) {
        return false;
    }
    const uint64_t epilogue =
        mega_mhc::CalcEpilogueUbSize(d_, c.partialGroupCount, c.fixpipeRowStride, FusedPolicy::ReadoutRows, c.kGrid);
    const uint64_t x2Row = mega_mhc::CalcUbAllocSize(static_cast<uint64_t>(k_) * kInputStorageBytes);
    const uint64_t packed = mega_mhc::CalcUbAllocSize(FusedPolicy::ReadoutPackBytes);
    const uint64_t fix = mega_mhc::CalcUbAllocSize(FusedPolicy::ReadoutBufferBytes(d_));
    return epilogue - x2Row + packed + fix <= availableUb;
}

/** Plan L1 resident-B and quad-A1 expansion for generic MK/Wave/MidWave execution. */
void MegaMhcTiling::PlanGenericL1(bool isMidWave, bool tiledRows, bool residentExternalMix, bool wavePipeline)
{
    const uint32_t maxL1Tiles = cubeTiling_.l1KFullLoops + (cubeTiling_.l1KTail != 0U ? 1U : 0U);
    const uint64_t residentL1Bytes =
        (cubeTiling_.l1BOffsetElements + static_cast<uint64_t>(maxL1Tiles) * cubeTiling_.l1BSlotElements) *
        sizeof(float);
    const bool isGeneral3Bf16 = projectionMode_ == mega_mhc::ProjectionMode::THREE_BF16;
    const bool l1BResident =
        !residentExternalMix && !isGeneral3Bf16 && projectionMode_ == mega_mhc::ProjectionMode::FP32 &&
        (!hasMid_ || isMidWave) && dispatchMode_ == mega_mhc::ScheduleMode::MK && !tiledRows &&
        tilingData_.get_projectionMStages() == 1U && maxL1Tiles > 0U && residentL1Bytes <= l1Bytes_;
    if (l1BResident) {
        tilingData_.set_reservedPad(tilingData_.get_reservedPad() | MegaMhc::kL1BResidentFlag);
        tilingData_.set_l1PeakBytes(residentL1Bytes);
    } else if (isGeneral3Bf16) {
        const uint64_t l1Elements = cubeTiling_.l1BOffsetElements + static_cast<uint64_t>(kResidentBSlots) *
                                                                        kThreeBf16Parts * cubeTiling_.l1BSlotElements;
        tilingData_.set_l1PeakBytes(l1Elements * sizeof(uint16_t));
    } else {
        const uint64_t l1Elements =
            cubeTiling_.l1BOffsetElements + static_cast<uint64_t>(kResidentBSlots) * cubeTiling_.l1BSlotElements;
        tilingData_.set_l1PeakBytes(l1Elements * sizeof(float));
    }

    // Preserve the two-A1 resident-B decision above before spending spare L1 on A staging.
    const auto projectionTransport = static_cast<MegaMhc::ProjectionTransport>(tilingData_.get_projectionTransport());
    const bool fp32MkWave = !residentExternalMix && projectionMode_ == mega_mhc::ProjectionMode::FP32 && wavePipeline &&
                            dispatchMode_ == mega_mhc::ScheduleMode::MK && !tiledRows &&
                            projectionTransport == MegaMhc::ProjectionTransport::UbToL1;
    const bool wantsQuadA1 =
        totalRows_ >= MegaMhc::kQuadA1MinRows || cubeTiling_.mWaveCount >= kQuadA1MinWaves ||
        (tilingData_.get_waveEpilogueInplace() != 0U && cubeTiling_.mWaveCount >= kMinimumWaveCount);
    if (fp32MkWave && wantsQuadA1) {
        const uint64_t l1ABufferBytes = static_cast<uint64_t>(cubeTiling_.l1ASlotElements) * sizeof(float);
        const uint64_t currentL1Bytes = tilingData_.get_l1PeakBytes();
        const uint32_t flags = tilingData_.get_reservedPad() | MegaMhc::kL1QuadABuffersFlag;
        const uint32_t aBufCount = MegaMhc::L1ABuffers(flags);
        const uint64_t expandedBytes = currentL1Bytes + (aBufCount - MegaMhc::kProjectionBuffers) * l1ABufferBytes;
        if (expandedBytes <= l1Bytes_) {
            tilingData_.set_reservedPad(flags);
            tilingData_.set_l1BOffsetElements(aBufCount * cubeTiling_.l1ASlotElements);
            tilingData_.set_l1PeakBytes(expandedBytes);
        }
    }
}

/** Plan Cube/UB tiles and workspace from platform capacities. */
ge::graphStatus MegaMhcTiling::DoOpTiling()
{
    FillCommonTilingData();
    useStreaming_ = inputType_ == ge::DT_BF16 && !hasRms0_ && !hasMid_ && hasShiftedPrevMix_ &&
                    projectionMode_ != mega_mhc::ProjectionMode::THREE_BF16 && !phiPrePacked_;
    if (!useStreaming_) {
        const bool fullPipeline = SupportsFullPipeline();
        const bool fusedOrM16Mode = projectionMode_ == mega_mhc::ProjectionMode::HF32 ||
                                    projectionMode_ == mega_mhc::ProjectionMode::THREE_BF16;
        if (inputType_ == ge::DT_BF16 && fusedOrM16Mode && fullPipeline &&
            l0CBytes_ >= MegaMhc::Fused256Policy::L0CBytes) {
            if (weightType_ == ge::DT_FLOAT && !hasShiftedPrevMix_ && TryM16SplitK()) {
                return ge::GRAPH_SUCCESS;
            }
            if (MegaMhc::Fused256Policy::CompiledWidths::Contains(d_) &&
                (!phiPrePacked_ || weightType_ == ge::DT_FLOAT)) {
                return DoFused256Tiling();
            }
        }
        // Packed 2BF16 fn requires M16SplitK or Fused256/ResidentMid; reject unsupported fallback shapes cleanly.
        if (phiPrePacked_ && projectionMode_ == mega_mhc::ProjectionMode::HF32) {
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                context_->GetNodeName(), "fn", "3D packed BF16",
                "packed 2BF16 fn requires Ascend 950 M16SplitK or Fused256/ResidentMid compiled widths");
            return ge::GRAPH_FAILED;
        }
        return DoStandardTiling();
    }
    using namespace streaming;
    // Each K shard owns H128 blocks of all four routes, rather than a contiguous 4D slice.
    const uint32_t hiddenBlocks = CeilDiv(d_, kHiddenTile);
    const uint32_t cores = std::min<uint64_t>(aicCount_, aivCount_ / kAivPerAic);
    if (cores == 0U || ubBytes_ < kMinimumUbBytes || l0ABytes_ < kMinimumL0ABytes || l0BBytes_ < kMinimumL0BBytes ||
        l0CBytes_ < kMinimumL0CBytes) {
        OP_LOGE(context_->GetNodeName(), "insufficient resources for MegaMhc streaming tiles");
        return ge::GRAPH_FAILED;
    }
    uint32_t kGrid = 1U;
    while (kGrid * kKGridGrowthFactor <= std::min(hiddenBlocks, kMaximumKGrid) &&
           cores % (kGrid * kKGridGrowthFactor) == 0U) {
        kGrid *= kKGridGrowthFactor;
    }
    BalancedMainPlan balancedPlan;
    // Balance K/M work only on 28-core external-premix streaming with nonempty H128 shards.
    constexpr uint32_t kBalancedAicCount = 28U;
    const bool balancedStreaming = hasShiftedPrevMix_ && cores == kBalancedAicCount && hiddenBlocks >= cores &&
                                   SelectBalancedMainPlan(totalRows_, d_, cores, hiddenBlocks, kGrid, ubBytes_,
                                                          l1Bytes_, HasMxFp8Output(), balancedPlan);
    if (balancedStreaming) {
        kGrid = balancedPlan.kGrid;
    }
    // For smaller batches, assign more cores to K if the corresponding partial buffers fit UB.
    constexpr uint32_t kSmallBatchRows = kSmallMainRows;
    if (!balancedStreaming && totalRows_ <= kSmallBatchRows) {
        const uint32_t maximumKGrid = std::min(cores, hiddenBlocks);
        const uint32_t minimumTile = std::min(d_, kDAlignment);
        const uint32_t mainUb = CalcMainUbBytes(kLargeMainRows);
        for (uint32_t candidate = maximumKGrid; candidate > kGrid; --candidate) {
            const uint64_t minimumUb =
                mainUb + CalcEpilogueUbBytes(minimumTile, candidate, kSmallEpilogueRows, HasMxFp8Output());
            if (cores % candidate == 0U && minimumUb <= ubBytes_) {
                kGrid = candidate;
                break;
            }
        }
    }
    const uint32_t epilogueM = totalRows_ <= kSmallEpilogueRowLimit ? kSmallEpilogueRows : kLargeEpilogueRows;
    const uint32_t mixTasks = CeilDiv(totalRows_, epilogueM);
    const uint32_t activeAiv = cores * kAivPerAic;
    uint32_t dTile = std::min(d_, kInitialDTile);
    if (uint64_t(mixTasks) * (CeilDiv(d_, kInitialDTile) + 1U) > activeAiv) {
        dTile = d_ <= kBalancedDTileDimensionLimit ?
                    std::min<uint32_t>(d_, CeilDiv(d_, kPreferredDTileCount * kHiddenTile) * kHiddenTile) :
                    (d_ % kLargeDTile == 0U ? kLargeDTile : kInitialDTile);
    }
    const uint32_t mGrid = cores / kGrid;
    const auto busiest = [&](uint32_t mainRows) {
        const uint32_t chunk = mGrid * mainRows;
        return totalRows_ / chunk * mainRows + std::min<uint64_t>(totalRows_ % chunk, mainRows);
    };
    const bool oneWave = uint64_t(mixTasks) * CeilDiv(d_, dTile) <= activeAiv;
    const uint32_t mainM = balancedStreaming ? balancedPlan.mainRows :
                           oneWave && busiest(kLargeMainRows) >= busiest(kSmallMainRows) + kSmallMainRows ?
                                               kSmallMainRows :
                                               kLargeMainRows;
    const uint32_t rows = mainM / kAivPerAic;
    const uint32_t mainUb = CalcMainUbBytes(mainM);
    // Use the capacity reported by the platform, including chips with larger UB.
    const uint64_t availableUb = ubBytes_;
    const auto epilogueBytes = [&](uint32_t tile) {
        return CalcEpilogueUbBytes(tile, kGrid, epilogueM, HasMxFp8Output());
    };
    while (dTile > kDAlignment && mainUb + epilogueBytes(dTile) > availableUb) {
        dTile -= dTile > kHiddenTile ? kHiddenTile : kDAlignment;
    }
    if (mainUb + epilogueBytes(dTile) > availableUb) {
        return ge::GRAPH_FAILED;
    }
    cubeTiling_ = {};
    cubeTiling_.activeAic = cores;
    cubeTiling_.activeAiv = activeAiv;
    cubeTiling_.kGrid = kGrid;
    cubeTiling_.mGrid = mGrid;
    cubeTiling_.mTile = kMaximumCoefficientStages * mainM;
    cubeTiling_.nzM = mainM;
    cubeTiling_.nzN = kProjectionQ;
    cubeTiling_.l1K = kProjectionK;
    cubeTiling_.baseK = kProjectionStepK;
    cubeTiling_.rowsPerWave = mGrid * cubeTiling_.mTile;
    cubeTiling_.mWaveCount = CeilDiv(totalRows_, cubeTiling_.rowsPerWave);
    const uint32_t tail = totalRows_ - (cubeTiling_.mWaveCount - 1U) * cubeTiling_.rowsPerWave;
    cubeTiling_.lastWaveMGrid = CeilDiv(tail, cubeTiling_.mTile);
    cubeTiling_.lastMCoreRows = tail - (cubeTiling_.lastWaveMGrid - 1U) * cubeTiling_.mTile;
    cubeTiling_.partialGroupCount = kGrid;
    cubeTiling_.fixpipeRowStride = kProjectionQ;
    FillCubeTilingData();
    tilingData_.set_rowTileMode(1U);
    tilingData_.set_dTile(dTile);
    tilingData_.set_dTileCount(CeilDiv(d_, dTile));
    tilingData_.set_dTileTail(d_ - (CeilDiv(d_, dTile) - 1U) * dTile);
    tilingData_.set_reduceRows(1U);
    tilingData_.set_reduceRowsAligned(mega_mhc::kReductionRowAlignment);
    tilingData_.set_projectionRows(rows);
    tilingData_.set_projectionMStages(kMaximumCoefficientStages);
    tilingData_.set_quantBatchRows(1U);
    tilingData_.set_compactPartials(kChunkedPartialLayout);
    tilingData_.set_hiddenTile(kHiddenTile);
    const uint32_t coeffBytes = mainM * kCoeffBytesPerToken;
    const uint32_t fixedPost = kResidualStages * mainM * kResidualBytesPerToken + kInputStages * kXL1Bytes;
    const uint32_t aBytes = mainM * kActivationBytesPerToken;
    const uint32_t plannedChunkRows = balancedStreaming ? mGrid * balancedPlan.residentRows : kCoefficientRowsTarget;
    uint32_t stages =
        balancedStreaming ?
            CeilDiv(std::min<uint64_t>(totalRows_, plannedChunkRows), mGrid * mainM) :
            std::min<uint32_t>(kMaximumCoefficientStages,
                               CeilDiv(std::min<uint64_t>(totalRows_, kCoefficientRowsTarget), mGrid * mainM));
    uint32_t aBase = 0U, bBase = 0U;
    while (stages != 0U) {
        const uint32_t postEnd = stages * coeffBytes + fixedPost;
        aBase = std::max<uint64_t>(postEnd, l1Bytes_ / kL1HalfDivisor);
        bBase = aBase + aBytes;
        if (bBase + kWeightL1Bytes <= l1Bytes_) {
            break;
        }
        --stages;
    }
    if (stages == 0U) {
        return ge::GRAPH_FAILED;
    }
    const bool tailMix = uint64_t(mixTasks) * (CeilDiv(d_, dTile) + 1U) <= activeAiv;
    const uint32_t desiredWeightStages =
        mainM == kSmallMainRows ? kBufferStages : (tailMix ? kTailMixWeightStages : 1U);
    const uint32_t weightStages = std::min<uint32_t>(desiredWeightStages, (l1Bytes_ - bBase) / kWeightL1Bytes);
    tilingData_.set_coefficientStages(stages);
    tilingData_.set_mainBlockM(mainM);
    fullMBlocks_ = totalRows_ % mainM == 0U;
    smallMBlock_ = mainM == kSmallMainRows;
    tilingData_.set_epilogueBlockM(epilogueM);
    tilingData_.set_l1ActivationOffset(aBase);
    tilingData_.set_l1WeightOffset(bBase);
    tilingData_.set_weightStages(weightStages);
    tilingData_.set_mainUbBytes(mainUb);
    // Preserve resident capacity independently of the live coefficient stages.
    cubeTiling_.mTile = balancedStreaming ? balancedPlan.residentRows : stages * mainM;
    cubeTiling_.rowsPerWave = mGrid * cubeTiling_.mTile;
    cubeTiling_.mWaveCount = CeilDiv(totalRows_, cubeTiling_.rowsPerWave);
    const uint32_t finalRows = totalRows_ - (cubeTiling_.mWaveCount - 1U) * cubeTiling_.rowsPerWave;
    cubeTiling_.lastWaveMGrid = CeilDiv(finalRows, cubeTiling_.mTile);
    cubeTiling_.lastMCoreRows = finalRows - (cubeTiling_.lastWaveMGrid - 1U) * cubeTiling_.mTile;
    FillCubeTilingData();
    tilingData_.set_projectionMStages(stages);
    tilingData_.set_l1PeakBytes(bBase + weightStages * kWeightL1Bytes);
    tilingKey_ = GET_TPL_TILING_KEY(uint64_t(smallMBlock_ ? MEGA_MHC_STREAMING_SMALL : MEGA_MHC_STREAMING), false,
                                    false, true, fullMBlocks_);
    blockDim_ = cubeTiling_.activeAic;
    return CalcWorkspaceSize();
}

/** All regions are disjoint; dimensions were bounded before reaching this plan. */
ge::graphStatus MegaMhcTiling::CalcWorkspaceSize()
{
    uint64_t cursor = 0U;
    auto reserve = [&cursor](uint64_t bytes) {
        const uint64_t result = (cursor + kWorkspaceAlign - 1U) / kWorkspaceAlign * kWorkspaceAlign;
        cursor = result + bytes;
        return result;
    };
    const uint64_t mixRows = CeilDiv(totalRows_, streaming::kMixWorkspaceRows) * streaming::kMixWorkspaceRows;
    const uint64_t rmsBlock = std::max(tilingData_.get_epilogueBlockM(), tilingData_.get_mainBlockM() / kAivPerAic);
    const uint64_t rmsRows = (totalRows_ + rmsBlock - 1U) / rmsBlock * rmsBlock;
    tilingData_.set_partialMmOffset(reserve(uint64_t(cubeTiling_.kGrid) * mixRows * kProjectionQ * sizeof(float)));
    tilingData_.set_partialRmsOffset(reserve(uint64_t(cubeTiling_.kGrid) * mixRows * sizeof(float)));
    tilingData_.set_partialRms1Offset(reserve(uint64_t(cubeTiling_.kGrid) * rmsRows * sizeof(float)));
    tilingData_.set_projectionWeightOffset(reserve(0U));
    tilingData_.set_normalizedInputOffset(reserve(hasRms0_ ? totalRows_ * d_ * sizeof(uint16_t) : 0U));
    tilingData_.set_rms1InputOffset(reserve(HasMxFp8Output() ? totalRows_ * d_ * sizeof(uint16_t) : 0U));
    tilingData_.set_stageOffset(cursor);
    workspaceBytes_ = cursor + kRuntimeWorkspaceBytes;
    return ge::GRAPH_SUCCESS;
}

/** Plan the generic MK/BS/Wave/MidWave/ResidentExternalMix producer, projection and epilogue. */
ge::graphStatus MegaMhcTiling::DoStandardTiling()
{
    const bool quantOutput = HasMxFp8Output();
    const bool isGeneral3Bf16 = projectionMode_ == mega_mhc::ProjectionMode::THREE_BF16;
    const uint64_t availableUb = ubBytes_;
    const bool residentExternalMix = !isGeneral3Bf16 && hasShiftedPrevMix_ && !hasMid_ && !hasRms0_;

    // Try FP32 MidWave first for BF16 5-op inputs on full Ascend 950 hardware.
    mega_mhc::CubeTilingParams midRequest{};
    mega_mhc::CubeTilingInfo midCube{};
    MidWavePlan midWave{};
    if (!residentExternalMix && !isGeneral3Bf16 && TryMidWave(midRequest, midCube, midWave)) {
        cubeTiling_ = midCube;
        dispatchMode_ = mega_mhc::ScheduleMode::MK;
        tilingData_.set_rowTileMode(0U);
        tilingData_.set_dTile(d_);
        tilingData_.set_dTileCount(1U);
        tilingData_.set_dTileTail(d_);
        FillCubeTilingData();

        const uint32_t waveProducerRows = cubeTiling_.mTile / (cubeTiling_.kGrid * kAivPerAic);
        const uint32_t waveTileCount = cubeTiling_.lastKCoreL1FullLoops;
        const uint32_t rowsPerTick = static_cast<uint32_t>(CeilDiv(waveProducerRows, waveTileCount - 1U));
        const uint32_t tickCount = static_cast<uint32_t>(CeilDiv(waveProducerRows, rowsPerTick));
        tilingData_.set_waveProducerRowsPerTick(rowsPerTick);
        tilingData_.set_wavePipeline(1U);
        tilingData_.set_waveProducerRows(waveProducerRows);
        tilingData_.set_lastWaveFullProducers(cubeTiling_.lastWaveRows / waveProducerRows);
        tilingData_.set_lastWaveProducerTailRows(cubeTiling_.lastWaveRows % waveProducerRows);
        tilingData_.set_waveProducerTileStride((waveTileCount - 1U) / tickCount);
        tilingData_.set_waveGroupSize(cubeTiling_.kGrid * kAivPerAic);

        const uint32_t projectionRows = static_cast<uint32_t>(CeilDiv(cubeTiling_.mTile, kAivPerAic));
        tilingData_.set_producerPrefetch(1U);
        tilingData_.set_projectionRows(projectionRows);
        tilingData_.set_projectionTransport(static_cast<uint32_t>(MegaMhc::ProjectionTransport::UbToL1));
        tilingData_.set_stageRowStride(projectionRows + 1U);
        tilingData_.set_projectionMStages(1U);
        tilingData_.set_projectionBResident(0U);
        tilingData_.set_projectionStatsStride((projectionRows + kFp32RegisterElements - 1U) / kFp32RegisterElements *
                                              kFp32RegisterElements);
        tilingData_.set_projectionInputSlots(midWave.inputSlots);
        tilingData_.set_stageUbSlots(midWave.stageSlots);
        tilingData_.set_waveProducerResidualSlots(midWave.residualSlots);
        tilingData_.set_waveEpilogueRows(midWave.epilogueRows);
        tilingData_.set_waveEpilogueInplace(midWave.epilogueRows != 0U ? 1U : 0U);
        tilingData_.set_withMidProducerResidualSlots(0U);
        tilingData_.set_compactPartials(0U);
        tilingData_.set_bsEpilogueBatch(0U);
        tilingData_.set_bsEpilogueInputBytes(0U);
        tilingData_.set_quantBatchRows(1U);
        if (midWave.scaleOnProjection) {
            const uint32_t inputFlag = midWave.singleProducerInput ? MegaMhc::kMidSingleInputFlag : 0U;
            tilingData_.set_reservedPad(tilingData_.get_reservedPad() | MegaMhc::kMidOnProjectionFlag | inputFlag);
        }
        tilingData_.set_midGammaTile(midWave.scaleOnProjection ? cubeTiling_.splitK : k_);
        tilingData_.set_midGammaTileCount(midWave.scaleOnProjection ? cubeTiling_.kGrid : 1U);
        tilingData_.set_midGammaLastTile(midWave.scaleOnProjection ? cubeTiling_.lastKCoreElements : k_);

        uint64_t ubPeak = midWave.ubPeak;
        if (midWave.epilogueRows == 0U) {
            if (FitsCubeReadout(cubeTiling_, availableUb)) {
                SetReductionRows(tilingData_, MegaMhc::Fused256Policy::ReadoutRows);
                tilingData_.set_epiloguePrefetch(0U);
                tilingData_.set_reservedPad(tilingData_.get_reservedPad() | MegaMhc::kCubeReadoutFlag);
            } else {
                const uint32_t reductionRowLimit = static_cast<uint32_t>(CeilDiv(totalRows_, cubeTiling_.activeAiv));
                const uint32_t capacityRows = mega_mhc::FitReductionRows(
                    reductionRowLimit, d_, cubeTiling_.partialGroupCount, cubeTiling_.fixpipeRowStride,
                    cubeTiling_.kGrid, availableUb, hasShiftedPrevMix_, quantOutput);
                const uint32_t reduceRows = mega_mhc::BalanceReductionRows(reductionRowLimit, capacityRows);
                if (reduceRows == 0U) {
                    return ge::GRAPH_FAILED;
                }
                SetReductionRows(tilingData_, reduceRows);
                const bool partialHoldsInput = static_cast<uint64_t>(reduceRows) * cubeTiling_.partialGroupCount *
                                                   cubeTiling_.fixpipeRowStride * sizeof(float) >=
                                               static_cast<uint64_t>(k_) * kInputStorageBytes;
                const bool reserveEpilogueInput =
                    !partialHoldsInput &&
                    mega_mhc::CalcEpilogueUbSize(d_, cubeTiling_.partialGroupCount, cubeTiling_.fixpipeRowStride,
                                                 reduceRows, cubeTiling_.kGrid, true, hasShiftedPrevMix_,
                                                 quantOutput) <= availableUb;
                tilingData_.set_epiloguePrefetch(
                    partialHoldsInput ? 1U : (reserveEpilogueInput ? kEpiloguePrefetchInput : 0U));
                const uint32_t quantBatchRows =
                    quantOutput ?
                        mega_mhc::CalcQuantBatchRows(d_, cubeTiling_.partialGroupCount, cubeTiling_.fixpipeRowStride,
                                                     reduceRows, cubeTiling_.kGrid, availableUb, hasShiftedPrevMix_) :
                        1U;
                tilingData_.set_quantBatchRows(quantBatchRows);
                if (quantBatchRows > 1U) {
                    tilingData_.set_epiloguePrefetch(kEpiloguePrefetchInput);
                }
                const uint64_t epiloguePeak =
                    quantBatchRows > 1U ?
                        mega_mhc::CalcBatchedQuantEpilogueUbSize(
                            d_, cubeTiling_.partialGroupCount, cubeTiling_.fixpipeRowStride, reduceRows,
                            cubeTiling_.kGrid, hasShiftedPrevMix_, quantBatchRows) :
                        mega_mhc::CalcEpilogueUbSize(d_, cubeTiling_.partialGroupCount, cubeTiling_.fixpipeRowStride,
                                                     reduceRows, cubeTiling_.kGrid,
                                                     tilingData_.get_epiloguePrefetch() == kEpiloguePrefetchInput,
                                                     hasShiftedPrevMix_, quantOutput);
                ubPeak = std::max(ubPeak, epiloguePeak);
            }
        } else {
            SetReductionRows(tilingData_, midWave.epilogueRows);
            tilingData_.set_epiloguePrefetch(0U);
        }
        tilingData_.set_mainUbBytes(static_cast<uint32_t>(ubPeak));
        PlanGenericL1(true, false, false, true);
        tilingKey_ = GET_TPL_TILING_KEY(MEGA_MHC_FP32_WAVE, true, false, false, false);
        blockDim_ = cubeTiling_.activeAic;
        return CalcStandardWorkspaceSize(true, midWave.scaleOnProjection);
    }

    const bool packedNz =
        !isGeneral3Bf16 && ((hasMid_ ? MegaMhc::kWithMidProjectionTransport : MegaMhc::kNoMidProjectionTransport) ==
                            MegaMhc::ProjectionTransport::UbToL1);
    mega_mhc::CubeTilingParams request;
    request.rows = totalRows_;
    request.schedule = scheduleMode_;
    request.wavePipeline = false;
    request.k = k_;
    request.q = kProjectionQ;
    request.d = d_;
    request.ubBytes = availableUb;
    request.packedNz = packedNz;
    request.aicCount = aicCount_;
    request.aivCount = aivCount_;
    request.l1ABytes = l1Bytes_ / kL1HalfDivisor;
    request.l1BBytes = l1Bytes_ - request.l1ABytes;
    request.l0ABytes = l0ABytes_;
    request.l0BBytes = l0BBytes_;
    request.l0CBytes = l0CBytes_;
    request.mode = projectionMode_;
    request.quantOutput = quantOutput && !residentExternalMix;
    request.maxReuseMStages =
        !isGeneral3Bf16 && hasMid_ && scheduleMode_ == mega_mhc::ScheduleMode::MK ? MegaMhc::kMaxProjectionMStages : 1U;
    if (!mega_mhc::CalcCubeTiling(request, cubeTiling_)) {
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
            context_->GetNodeName(), "T, K, L1, L0A, L0B, L0C",
            (std::to_string(totalRows_) + ", " + std::to_string(k_) + ", " + std::to_string(l1Bytes_) + ", " +
             std::to_string(l0ABytes_) + ", " + std::to_string(l0BBytes_) + ", " + std::to_string(l0CBytes_))
                .c_str(),
            "no legal M/K Cube tiling fits the reported capacities");
        return ge::GRAPH_FAILED;
    }

    const bool residentSingleRow =
        request.schedule == mega_mhc::ScheduleMode::MK && totalRows_ <= cubeTiling_.activeAiv;
    // Resident produces HIn/RMS1 in place and has no D-dependent epilogue buffers.
    // Test its own allocations before the generic complete-row/D-tile planner.
    const auto rowTiling =
        residentExternalMix ?
            mega_mhc::producer_resident_external_mix::CalcResidentRowTiling(d_, availableUb, quantOutput,
                                                                            residentSingleRow) :
            mega_mhc::CalcRowTiling(d_, hasMid_, cubeTiling_.partialGroupCount, cubeTiling_.fixpipeRowStride,
                                    cubeTiling_.kGrid, availableUb, hasShiftedPrevMix_, quantOutput);
    if (rowTiling.count == 0U) {
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(context_->GetNodeName(), "D, UB bytes",
                                               (std::to_string(d_) + ", " + std::to_string(ubBytes_)).c_str(),
                                               "no legal D tile fits the producer and epilogue UB requirements");
        return ge::GRAPH_FAILED;
    }
    const bool tiledRows = rowTiling.enabled != 0U;
    const uint64_t residentQuantScratch =
        residentExternalMix ? mega_mhc::CalcQuantOutputUbSize(rowTiling.tile, rowTiling.tail, quantOutput) : 0U;
    const bool epilogueQuant = quantOutput && !residentExternalMix;

    // Try waves only when every producer owns complete rows and all live buffers fit.
    if (!isGeneral3Bf16 && !(residentExternalMix && residentSingleRow) &&
        CanTryWaveTiling(request, hasMid_, tiledRows)) {
        auto waveBaseRequest = request;
        auto waveBaseline = cubeTiling_;
        bool baselineReady = true;
        if (request.schedule != mega_mhc::ScheduleMode::MK) {
            if (residentExternalMix) {
                baselineReady = false;
            } else {
                waveBaseRequest.schedule = mega_mhc::ScheduleMode::MK;
                baselineReady = mega_mhc::CalcCubeTiling(waveBaseRequest, waveBaseline);
            }
        }
        const bool singleWaveRange = !residentExternalMix && projectionMode_ == mega_mhc::ProjectionMode::FP32 &&
                                     hasRms0_ && totalRows_ <= kSingleWaveMaxRows && d_ <= kSingleWaveMaxD;
        const uint32_t minimumWaveCount =
            singleWaveRange ?
                1U :
                (projectionMode_ == mega_mhc::ProjectionMode::HF32 ? kMinimumHf32WaveCount : kMinimumWaveCount);
        if (baselineReady) {
            for (uint32_t candidate = 0U; candidate < kWaveCandidateCount; ++candidate) {
                auto waveRequest = waveBaseRequest;
                waveRequest.wavePipeline = true;
                waveRequest.packedNz = MegaMhc::ProjectionTraits<MegaMhc::kNoMidProjectionTransport>::kPackedNz;
                waveRequest.ubBytes = availableUb - residentQuantScratch;
                waveRequest.allowSingleWave = singleWaveRange;
                waveRequest.preferCompleteWaves = candidate == 0U;
                waveRequest.quantOutput = epilogueQuant;
                mega_mhc::CubeTilingInfo waveTiling;
                if (!mega_mhc::CalcCubeTiling(waveRequest, waveTiling) ||
                    !CanUseWaveCandidate(waveBaseline, waveTiling, d_, availableUb - residentQuantScratch,
                                         minimumWaveCount, projectionMode_ == mega_mhc::ProjectionMode::FP32)) {
                    continue;
                }
                request = waveRequest;
                cubeTiling_ = waveTiling;
                break;
            }
        }
    }
    dispatchMode_ = tiledRows ? mega_mhc::ScheduleMode::MK : request.schedule;
    tilingData_.set_rowTileMode(rowTiling.enabled);
    tilingData_.set_dTile(rowTiling.tile);
    tilingData_.set_dTileCount(rowTiling.count);
    tilingData_.set_dTileTail(rowTiling.tail);
    FillCubeTilingData();

    const uint32_t waveProducerRows = request.wavePipeline ? cubeTiling_.mTile / (cubeTiling_.kGrid * kAivPerAic) : 0U;
    const uint32_t waveTileCount = cubeTiling_.lastKCoreL1FullLoops;
    const uint32_t rowsPerTick =
        request.wavePipeline ? static_cast<uint32_t>(CeilDiv(waveProducerRows, waveTileCount - 1U)) : 0U;
    const uint32_t tickCount =
        request.wavePipeline ? static_cast<uint32_t>(CeilDiv(waveProducerRows, rowsPerTick)) : 0U;
    tilingData_.set_waveProducerRowsPerTick(rowsPerTick);
    tilingData_.set_wavePipeline(request.wavePipeline ? 1U : 0U);
    tilingData_.set_waveProducerRows(waveProducerRows);
    tilingData_.set_lastWaveFullProducers(request.wavePipeline ? cubeTiling_.lastWaveRows / waveProducerRows : 0U);
    tilingData_.set_lastWaveProducerTailRows(request.wavePipeline ? cubeTiling_.lastWaveRows % waveProducerRows : 0U);
    tilingData_.set_waveProducerTileStride(request.wavePipeline ? (waveTileCount - 1U) / tickCount : 0U);
    tilingData_.set_waveGroupSize(request.wavePipeline ? cubeTiling_.kGrid * kAivPerAic : 0U);

    // Exact simultaneous allocations, each padded like Kernel::InitUbBuffer.
    const uint32_t projectionRows = static_cast<uint32_t>(CeilDiv(cubeTiling_.mTile, kAivPerAic));
    tilingData_.set_projectionRows(projectionRows);

    // Producer UB planning: support streamed Mid gamma and single-residual Mid when beneficial.
    const bool streamBand = !residentExternalMix && !isGeneral3Bf16 && !tiledRows && hasMid_ &&
                            mega_mhc::CanUseSingleResidualForMid(d_, availableUb);
    const uint32_t streamGammaTile = streamBand ?
                                         mega_mhc::CalcMidGammaTile(d_, availableUb, mega_mhc::kFp32VectorElements,
                                                                    MegaMhc::kMidGammaStreamBuffers) :
                                         0U;
    const uint32_t streamGammaCount = streamGammaTile == 0U ? 0U : static_cast<uint32_t>(CeilDiv(k_, streamGammaTile));
    const bool streamWithinRows = request.schedule == mega_mhc::ScheduleMode::BS ?
                                      totalRows_ >= kWithMidPrefetchMinRows :
                                      totalRows_ >= static_cast<uint64_t>(kMinRowsPerAiv) * cubeTiling_.activeAiv;
    bool streamGamma = streamBand && streamGammaCount > 1U && streamWithinRows;
    if (streamGamma && request.schedule == mega_mhc::ScheduleMode::BS &&
        mega_mhc::CalcCachedGammaProducerUbSize(d_, MegaMhc::kMidGammaStreamBuffers,
                                                MegaMhc::kMidGammaStreamBuffers * streamGammaTile) > availableUb) {
        streamGamma = false;
    }
    const bool singleMidResidual = !residentExternalMix && !streamGamma && !tiledRows && hasMid_ &&
                                   request.schedule != mega_mhc::ScheduleMode::BS &&
                                   totalRows_ >= static_cast<uint64_t>(kMinRowsPerAiv) * cubeTiling_.activeAiv &&
                                   mega_mhc::CanUseSingleResidualForMid(d_, availableUb);
    tilingData_.set_producerPrefetch(singleMidResidual ? 0U : 1U);

    const bool needsGammaCacheLayout = !residentExternalMix && !isGeneral3Bf16 && !tiledRows && hasMid_ &&
                                       request.schedule == mega_mhc::ScheduleMode::BS &&
                                       totalRows_ >= kWithMidPrefetchMinRows &&
                                       mega_mhc::CalcProducerUbSize(d_, true, false, k_) > availableUb;
    const uint32_t cachedResidualSlots =
        streamGamma && needsGammaCacheLayout ?
            MegaMhc::kMidGammaStreamBuffers :
            (needsGammaCacheLayout ? SelectCachedGammaResidualSlots(d_, availableUb) : 0U);
    const bool cacheFullGamma = cachedResidualSlots != 0U && !streamGamma;
    tilingData_.set_withMidProducerResidualSlots(cachedResidualSlots);
    uint32_t gammaTile = k_;
    if (tiledRows) {
        gammaTile = rowTiling.tile;
    } else if (streamGamma) {
        gammaTile = streamGammaTile;
    } else if (hasMid_ && !cacheFullGamma && !singleMidResidual) {
        gammaTile = mega_mhc::CalcMidGammaTile(d_, availableUb);
    }
    if (gammaTile == 0U) {
        return ge::GRAPH_FAILED;
    }
    const uint32_t gammaCount = static_cast<uint32_t>(CeilDiv(k_, gammaTile));
    tilingData_.set_midGammaTile(gammaTile);
    tilingData_.set_midGammaTileCount(gammaCount);
    tilingData_.set_midGammaLastTile(k_ - (gammaCount - 1U) * gammaTile);
    if (streamGamma) {
        tilingData_.set_reservedPad(tilingData_.get_reservedPad() | MegaMhc::kMidGammaStreamFlag);
    }
    const uint32_t gammaUbElements = streamGamma ? MegaMhc::kMidGammaStreamBuffers * gammaTile : gammaTile;

    // Projection UB planning.
    const auto residentProducerUb = mega_mhc::producer_resident_external_mix::CalcResidentUbSizes(d_, k_);
    uint64_t liveProducer =
        request.wavePipeline ?
            (residentExternalMix ? residentProducerUb.wave : mega_mhc::CalcProducerUbSize(d_, false, true)) +
                residentQuantScratch :
            0U;
    const auto projectionUbTiling =
        mega_mhc::CalcProjectionUbTiling(cubeTiling_.l1K, projectionRows, availableUb, liveProducer, request.packedNz);
    const uint32_t stageRowStride = projectionUbTiling.rowStride;
    tilingData_.set_stageRowStride(stageRowStride);
    tilingData_.set_projectionTransport(static_cast<uint32_t>(projectionUbTiling.transport));
    uint32_t stageUbSlots = projectionUbTiling.stageSlots;
    tilingData_.set_stageUbSlots(stageUbSlots);
    uint64_t projectionPeak = isGeneral3Bf16 ?
                                  (mega_mhc::CalcUbAllocSize(projectionRows * sizeof(float)) +
                                   2ULL * mega_mhc::CalcUbAllocSize(static_cast<uint64_t>(projectionRows) *
                                                                    cubeTiling_.l1K * kInputStorageBytes)) :
                                  projectionUbTiling.bytes;

    // Wave projection rows do not constrain the independent epilogue lifetime or token ownership.
    const uint32_t reductionRowLimit =
        (request.wavePipeline || isGeneral3Bf16) ?
            static_cast<uint32_t>(CeilDiv(totalRows_, cubeTiling_.activeAiv)) :
            std::min(projectionRows, static_cast<uint32_t>(CeilDiv(totalRows_, cubeTiling_.activeAiv)));
    const uint32_t capacityRows =
        tiledRows           ? 1U :
        residentExternalMix ? mega_mhc::producer_resident_external_mix::FitResidentReductionRows(
                                  reductionRowLimit, cubeTiling_.partialGroupCount, cubeTiling_.fixpipeRowStride,
                                  cubeTiling_.kGrid, availableUb) :
                              mega_mhc::FitReductionRows(reductionRowLimit, d_, cubeTiling_.partialGroupCount,
                                                         cubeTiling_.fixpipeRowStride, cubeTiling_.kGrid, availableUb,
                                                         hasShiftedPrevMix_, epilogueQuant);
    const uint32_t reduceRows = tiledRows ? 1U : mega_mhc::BalanceReductionRows(reductionRowLimit, capacityRows);
    if (reduceRows == 0U) {
        return ge::GRAPH_FAILED;
    }
    SetReductionRows(tilingData_, reduceRows);
    const bool partialHoldsInput = static_cast<uint64_t>(reduceRows) * cubeTiling_.partialGroupCount *
                                       cubeTiling_.fixpipeRowStride * sizeof(float) >=
                                   static_cast<uint64_t>(k_) * kInputStorageBytes;
    const bool reserveEpilogueInput =
        !partialHoldsInput && hasMid_ && request.schedule == mega_mhc::ScheduleMode::BS &&
        totalRows_ >= kWithMidPrefetchMinRows &&
        mega_mhc::CalcEpilogueUbSize(d_, cubeTiling_.partialGroupCount, cubeTiling_.fixpipeRowStride, reduceRows,
                                     cubeTiling_.kGrid, true, hasShiftedPrevMix_, epilogueQuant) <= availableUb;
    tilingData_.set_epiloguePrefetch(
        tiledRows || residentExternalMix ?
            0U :
            (partialHoldsInput ? 1U : (reserveEpilogueInput ? kEpiloguePrefetchInput : 0U)));

    const uint64_t baseProducerPeak =
        tiledRows ? mega_mhc::CalcRowTileProducerUbSize(rowTiling.tile) :
                    (cacheFullGamma ? mega_mhc::CalcCachedGammaProducerUbSize(d_, cachedResidualSlots) :
                                      mega_mhc::CalcProducerUbSize(d_, hasMid_, false, gammaUbElements,
                                                                   singleMidResidual ? 1U : kMultipleMidResidualSlots));
    const uint64_t producerPeak = residentExternalMix ?
                                      (tiledRows         ? mega_mhc::CalcRowTileProducerUbSize(rowTiling.tile) :
                                       residentSingleRow ? residentProducerUb.single :
                                                           residentProducerUb.staged) +
                                          residentQuantScratch :
                                      baseProducerPeak;

    const uint32_t statsStride =
        (projectionRows + kFp32RegisterElements - 1U) / kFp32RegisterElements * kFp32RegisterElements;
    tilingData_.set_projectionStatsStride(statsStride);
    const uint64_t singleStageStatsBytes = mega_mhc::CalcUbAllocSize(projectionRows * sizeof(float));
    if (projectionPeak > availableUb) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            context_->GetNodeName(), "projection UB bytes", std::to_string(projectionPeak).c_str(),
            ("required bytes must not exceed available UB " + std::to_string(availableUb)).c_str());
        return ge::GRAPH_FAILED;
    }
    const uint64_t ubStatsCapacity =
        (availableUb - projectionPeak + singleStageStatsBytes) / (statsStride * sizeof(float));
    const uint32_t mStages =
        !isGeneral3Bf16 && hasMid_ && request.schedule == mega_mhc::ScheduleMode::MK ?
            static_cast<uint32_t>(std::max<uint64_t>(
                1U, std::min<uint64_t>({request.maxReuseMStages, cubeTiling_.mWaveCount, ubStatsCapacity,
                                        l0CBytes_ / (cubeTiling_.l0CSlotElements * sizeof(float))}))) :
            1U;
    const uint64_t extraStats =
        mStages > 1U ? mega_mhc::CalcUbAllocSize(static_cast<uint64_t>(mStages) * statsStride * sizeof(float)) -
                           singleStageStatsBytes :
                       0U;
    tilingData_.set_projectionMStages(mStages);
    const bool residentB =
        mStages > 1U &&
        static_cast<uint64_t>(kResidentBSlots) * cubeTiling_.l1BSlotElements * sizeof(float) <= l0BBytes_;
    tilingData_.set_projectionBResident(residentB ? 1U : 0U);
    if (residentB) {
        tilingData_.set_l0BSlotElements(cubeTiling_.l1BSlotElements);
    }
    const uint64_t extraInput =
        mega_mhc::CalcUbAllocSize(static_cast<uint64_t>(projectionRows) * cubeTiling_.l1K * sizeof(uint16_t));
    const uint64_t projectionWithStatsPeak = projectionPeak + (mStages > 1U ? extraStats : 0U);
    const uint32_t inputSlots =
        mStages > 1U && projectionWithStatsPeak + extraInput <= availableUb ? kPrefetchInputSlotCount : kSlotCount;
    tilingData_.set_projectionInputSlots(inputSlots);
    uint64_t batchedProjectionPeak =
        projectionWithStatsPeak + (inputSlots == kPrefetchInputSlotCount ? extraInput : 0U);

    // Wave epilogue overlap + single-stage trade + inplace private epilogue.
    const auto singleStageProjection = [&]() {
        return mega_mhc::CalcProjectionUbSize(cubeTiling_.l1K, projectionRows, 1U, stageRowStride);
    };
    const auto useSingleStage = [&](uint64_t bytes) {
        stageUbSlots = 1U;
        tilingData_.set_stageUbSlots(1U);
        projectionPeak = bytes;
        batchedProjectionPeak = bytes;
    };

    uint32_t waveEpilogueRows = 0U;
    tilingData_.set_waveProducerResidualSlots(kSlotCount);
    tilingData_.set_waveEpilogueInplace(0U);
    if (!residentExternalMix && request.wavePipeline && (cubeTiling_.mWaveCount > 1U || request.allowSingleWave)) {
        const uint64_t concurrentUb = projectionPeak + liveProducer;
        if (concurrentUb < availableUb) {
            waveEpilogueRows = mega_mhc::FitReductionRows(
                waveProducerRows, d_, tilingData_.get_partialGroupCount(), cubeTiling_.fixpipeRowStride,
                cubeTiling_.kGrid, availableUb - concurrentUb, hasShiftedPrevMix_, epilogueQuant);
        }
        const bool fp32NoMid = request.mode == mega_mhc::ProjectionMode::FP32 && !hasMid_;
        if (fp32NoMid && waveEpilogueRows > 0U && waveEpilogueRows < waveProducerRows && stageUbSlots == kSlotCount) {
            const uint64_t singleProj = singleStageProjection();
            const uint64_t singleConcurrent = singleProj + liveProducer;
            if (singleConcurrent < availableUb) {
                const uint32_t fullRows = mega_mhc::FitReductionRows(
                    waveProducerRows, d_, tilingData_.get_partialGroupCount(), cubeTiling_.fixpipeRowStride,
                    cubeTiling_.kGrid, availableUb - singleConcurrent, hasShiftedPrevMix_, epilogueQuant);
                if (fullRows == waveProducerRows) {
                    useSingleStage(singleProj);
                    waveEpilogueRows = fullRows;
                }
            }
        }
        // Trade a UB stage for a private inplace epilogue only if callbacks do not collide.
        if (fp32NoMid && waveEpilogueRows == 0U && rowsPerTick != 0U) {
            const uint64_t singleProj = singleStageProjection();
            const uint32_t postBatches = static_cast<uint32_t>(CeilDiv(waveProducerRows, rowsPerTick));
            const uint64_t inplaceEpilogue = mega_mhc::CalcInplaceWaveEpilogueUbSize(
                d_, cubeTiling_.partialGroupCount, cubeTiling_.fixpipeRowStride, waveProducerRows, cubeTiling_.kGrid,
                hasShiftedPrevMix_, epilogueQuant);
            const uint32_t residualSlots = liveProducer + singleProj + inplaceEpilogue <= availableUb ? kSlotCount : 1U;
            const uint64_t producerBytes = mega_mhc::CalcProducerUbSize(d_, false, true, 0U, residualSlots);
            const bool singleInput = producerBytes + singleProj + inplaceEpilogue > availableUb;
            const uint64_t waveProjection = singleInput ? singleProj - extraInput : singleProj;
            const uint64_t minInplacePanels = mega_mhc::CalcMinInplaceWavePanels(
                cubeTiling_.mWaveCount, waveProducerRows, cubeTiling_.lastKCoreL1FullLoops, postBatches);
            if (inplaceEpilogue != 0U && producerBytes + waveProjection + inplaceEpilogue <= availableUb &&
                cubeTiling_.lastKCoreL1FullLoops >= minInplacePanels) {
                liveProducer = producerBytes;
                tilingData_.set_waveProducerResidualSlots(residualSlots);
                useSingleStage(waveProjection);
                tilingData_.set_projectionInputSlots(singleInput ? 1U : kSlotCount);
                tilingData_.set_waveEpilogueInplace(1U);
                waveEpilogueRows = waveProducerRows;
            }
        }
    }
    tilingData_.set_waveEpilogueRows(waveEpilogueRows);
    if (waveEpilogueRows != 0U) {
        SetReductionRows(tilingData_, waveEpilogueRows);
        tilingData_.set_epiloguePrefetch(0U);
    }

    // Compact output retains the existing workspace and stage offsets.
    const bool compactPartials = !tiledRows && !hasMid_ && request.schedule == mega_mhc::ScheduleMode::BS &&
                                 projectionMode_ == mega_mhc::ProjectionMode::HF32 && cubeTiling_.kGrid == 1U;
    tilingData_.set_compactPartials(compactPartials ? 1U : 0U);

    // Batch only the independent full-row epilogue.
    const uint32_t quantBatchRows =
        epilogueQuant && !tiledRows && !compactPartials && waveEpilogueRows == 0U ?
            mega_mhc::CalcQuantBatchRows(d_, cubeTiling_.partialGroupCount, cubeTiling_.fixpipeRowStride, reduceRows,
                                         cubeTiling_.kGrid, availableUb, hasShiftedPrevMix_) :
            1U;
    tilingData_.set_quantBatchRows(quantBatchRows);
    if (quantBatchRows > 1U) {
        tilingData_.set_epiloguePrefetch(kEpiloguePrefetchInput);
    }

    const auto bsEpilogue =
        compactPartials && !residentExternalMix ?
            mega_mhc::CalcBsHfEpilogueTiling(totalRows_, d_, tilingData_.get_reduceRows(),
                                             tilingData_.get_reduceRowsAligned(), cubeTiling_.fixpipeRowStride,
                                             cubeTiling_.kGrid, availableUb, hasShiftedPrevMix_, epilogueQuant) :
            mega_mhc::BsHfEpilogueTiling{};
    tilingData_.set_bsEpilogueBatch(bsEpilogue.batch);
    tilingData_.set_bsEpilogueInputBytes(bsEpilogue.inputBytes);
    const uint64_t epiloguePeak =
        residentExternalMix ? mega_mhc::producer_resident_external_mix::CalcResidentEpilogueUbSize(
                                  cubeTiling_.partialGroupCount, cubeTiling_.fixpipeRowStride,
                                  tilingData_.get_reduceRows(), cubeTiling_.kGrid) :
        quantBatchRows > 1U ? mega_mhc::CalcBatchedQuantEpilogueUbSize(
                                  d_, cubeTiling_.partialGroupCount, cubeTiling_.fixpipeRowStride, reduceRows,
                                  cubeTiling_.kGrid, hasShiftedPrevMix_, quantBatchRows) :
        bsEpilogue.batch != 0U ? bsEpilogue.ubBytes :
        tiledRows              ? mega_mhc::CalcRowTileEpilogueUbSize(rowTiling.tile, cubeTiling_.partialGroupCount,
                                                                     cubeTiling_.fixpipeRowStride, cubeTiling_.kGrid,
                                                                     hasShiftedPrevMix_, epilogueQuant, rowTiling.tail) :
                    mega_mhc::CalcEpilogueUbSize(d_, cubeTiling_.partialGroupCount, cubeTiling_.fixpipeRowStride,
                                                 reduceRows, cubeTiling_.kGrid,
                                                 tilingData_.get_epiloguePrefetch() == kEpiloguePrefetchInput,
                                                 hasShiftedPrevMix_, epilogueQuant);
    const uint64_t rms0Peak =
        mega_mhc::CalcUbAllocSize(d_ * kInputStorageBytes) + mega_mhc::CalcUbAllocSize(kRmsScalarScratchBytes);

    const bool inplaceWaveEpilogue = tilingData_.get_waveEpilogueInplace() != 0U;
    const uint64_t waveEpiloguePeak =
        inplaceWaveEpilogue ?
            mega_mhc::CalcInplaceWaveEpilogueUbSize(d_, cubeTiling_.partialGroupCount, cubeTiling_.fixpipeRowStride,
                                                    waveEpilogueRows, cubeTiling_.kGrid, hasShiftedPrevMix_,
                                                    epilogueQuant) :
        waveEpilogueRows != 0U ?
            (residentExternalMix ?
                 mega_mhc::producer_resident_external_mix::CalcResidentEpilogueUbSize(
                     cubeTiling_.partialGroupCount, cubeTiling_.fixpipeRowStride, waveEpilogueRows, cubeTiling_.kGrid) :
                 mega_mhc::CalcEpilogueUbSize(d_, cubeTiling_.partialGroupCount, cubeTiling_.fixpipeRowStride,
                                              waveEpilogueRows, cubeTiling_.kGrid, false, hasShiftedPrevMix_,
                                              epilogueQuant)) :
            0U;
    uint64_t pipelinePeak = request.wavePipeline ? liveProducer + projectionPeak + waveEpiloguePeak : 0U;

    // Use spare UB for x2 prefetch in FP32 multi-row wave epilogue.
    if (request.wavePipeline && !residentExternalMix && !inplaceWaveEpilogue && !hasMid_ &&
        projectionMode_ == mega_mhc::ProjectionMode::FP32 &&
        (waveEpilogueRows == waveProducerRows || (waveEpilogueRows & 1U) == 0U) && waveEpilogueRows >= 2U) {
        const uint64_t extraX2Bytes = mega_mhc::CalcUbAllocSize(static_cast<uint64_t>(k_) * kInputStorageBytes);
        if (pipelinePeak + extraX2Bytes <= availableUb) {
            tilingData_.set_reservedPad(tilingData_.get_reservedPad() | MegaMhc::kWaveEpilogueDualX2Flag);
            pipelinePeak += extraX2Bytes;
        } else if (waveEpilogueRows >= kDualX2TradeStageMinRows && stageUbSlots == kSlotCount) {
            const uint64_t singleProj = singleStageProjection();
            const uint64_t tradedPipelinePeak = liveProducer + singleProj + waveEpiloguePeak + extraX2Bytes;
            if (tradedPipelinePeak <= availableUb) {
                useSingleStage(singleProj);
                pipelinePeak = tradedPipelinePeak;
                tilingData_.set_reservedPad(tilingData_.get_reservedPad() | MegaMhc::kWaveEpilogueDualX2Flag);
            }
        }
    }

    if (residentExternalMix &&
        !mega_mhc::producer_resident_external_mix::VerifyResidentUb(
            d_, k_, availableUb, producerPeak, projectionPeak, waveEpiloguePeak, pipelinePeak, request.wavePipeline,
            residentQuantScratch, residentSingleRow, tiledRows ? rowTiling.tile : 0U)) {
        return ge::GRAPH_FAILED;
    }
    const uint64_t phiPackPeak = isGeneral3Bf16 ? (120ULL * 1024ULL) : 0ULL;
    const uint64_t ubPeak =
        std::max({producerPeak, batchedProjectionPeak, epiloguePeak, rms0Peak, pipelinePeak, phiPackPeak});
    if (ubPeak > availableUb) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            context_->GetNodeName(), "stage peak UB bytes", std::to_string(ubPeak).c_str(),
            ("required bytes must not exceed available UB " + std::to_string(availableUb)).c_str());
        return ge::GRAPH_FAILED;
    }
    tilingData_.set_mainUbBytes(static_cast<uint32_t>(ubPeak));

    PlanGenericL1(false, tiledRows, residentExternalMix, request.wavePipeline);

    // Select generic/wave/lean/3BF16_GEN tiling key.
    if (isGeneral3Bf16) {
        tilingKey_ = GET_TPL_TILING_KEY(MEGA_MHC_3BF16_GEN, hasMid_, false, !hasRms0_, false);
    } else if (residentExternalMix) {
        tilingKey_ = GET_TPL_TILING_KEY(static_cast<uint64_t>(dispatchMode_), false,
                                        projectionMode_ == mega_mhc::ProjectionMode::HF32, true, false);
    } else {
        const auto projectionTransport =
            static_cast<MegaMhc::ProjectionTransport>(tilingData_.get_projectionTransport());
        const bool staticDoubleResidual = request.wavePipeline && projectionMode_ == mega_mhc::ProjectionMode::FP32 &&
                                          tilingData_.get_waveProducerResidualSlots() == kSlotCount &&
                                          projectionTransport == MegaMhc::ProjectionTransport::UbToL1 &&
                                          waveEpilogueRows != 0U;
        const bool compactWaveEntry =
            (cubeTiling_.mWaveCount <= 2U && !inplaceWaveEpilogue && waveEpilogueRows != 0U) ||
            tilingData_.get_waveProducerResidualSlots() == 1U;
        const uint64_t kernelMode =
            projectionMode_ == mega_mhc::ProjectionMode::FP32 && !hasMid_ && request.wavePipeline &&
                    projectionTransport == MegaMhc::ProjectionTransport::UbToL1 && compactWaveEntry ?
                MEGA_MHC_FP32_WAVE :
                static_cast<uint64_t>(dispatchMode_);
        // Specialize only the ordinary BF16 four-op FP32 wave; keep all optional paths on their original keys.
        if (inputType_ == ge::DT_BF16 && projectionMode_ == mega_mhc::ProjectionMode::FP32 && hasRms0_ && !hasMid_ &&
            !quantOutput && !hasShiftedPrevMix_ && numSinkhornIters_ == 0U &&
            (kernelMode == MEGA_MHC_FP32_WAVE || staticDoubleResidual)) {
            const uint64_t leanMode = kernelMode == MEGA_MHC_FP32_WAVE ? MEGA_MHC_LEAN_WAVE : MEGA_MHC_LEAN_MK;
            tilingKey_ = GET_TPL_TILING_KEY(leanMode, false, false, false, staticDoubleResidual);
        } else {
            tilingKey_ = GET_TPL_TILING_KEY(kernelMode, hasMid_, projectionMode_ == mega_mhc::ProjectionMode::HF32,
                                            !hasRms0_, staticDoubleResidual);
        }
    }
    blockDim_ = cubeTiling_.activeAic;
    return CalcStandardWorkspaceSize(false, false);
}

/** Compute disjoint FP32 partial and optional GM-staging workspace regions with 64-bit offsets. */
ge::graphStatus MegaMhcTiling::CalcStandardWorkspaceSize(bool isMidWave, bool scaleOnProjection)
{
    // Retain the no_mid prefix so partial and staging offsets remain unchanged.
    uint64_t prefixBytes = 0;
    if (!CheckedBytes(totalRows_, 1, 1, sizeof(float), prefixBytes)) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "totalRows", std::to_string(totalRows_).c_str(),
                                              "workspace size arithmetic and alignment must not overflow uint64");
        return ge::GRAPH_FAILED;
    }
    const bool isGeneral3Bf16 = projectionMode_ == mega_mhc::ProjectionMode::THREE_BF16;
    if ((hasMid_ && !isMidWave) || isGeneral3Bf16) {
        prefixBytes = 0; // Staged WithMid and general 3BF16 partials start at offset zero.
    } else if (tilingData_.get_wavePipeline() != 0U) {
        // Retain the wave prefix used by the workspace layout (and MidWave scale storage).
        prefixBytes =
            std::max<uint64_t>(prefixBytes, static_cast<uint64_t>(cubeTiling_.activeAiv) * kWavePrefixBytesPerAiv);
    }
    uint64_t partialMmBytes = 0;
    uint64_t partialRmsBytes = 0;
    if (!CheckedBytes(cubeTiling_.partialGroupCount, totalRows_, cubeTiling_.fixpipeRowStride, sizeof(float),
                      partialMmBytes) ||
        !CheckedBytes(cubeTiling_.kGrid, totalRows_, 1, sizeof(float), partialRmsBytes)) {
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
            context_->GetNodeName(), "partialGroupCount, totalRows, fixpipeRowStride, kGrid",
            (std::to_string(cubeTiling_.partialGroupCount) + ", " + std::to_string(totalRows_) + ", " +
             std::to_string(cubeTiling_.fixpipeRowStride) + ", " + std::to_string(cubeTiling_.kGrid))
                .c_str(),
            "workspace size arithmetic and alignment must not overflow uint64");
        return ge::GRAPH_FAILED;
    }
    uint64_t partialMmOffset = 0;
    if (!AlignWorkspace(prefixBytes, kWorkspaceAlign, partialMmOffset)) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "RMS0 workspace bytes",
                                              std::to_string(prefixBytes).c_str(),
                                              "workspace size arithmetic and alignment must not overflow uint64");
        return ge::GRAPH_FAILED;
    }
    if (partialMmBytes > std::numeric_limits<uint64_t>::max() - partialMmOffset) {
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
            context_->GetNodeName(), "partialMmOffset, partialMmBytes",
            (std::to_string(partialMmOffset) + ", " + std::to_string(partialMmBytes)).c_str(),
            "workspace size arithmetic and alignment must not overflow uint64");
        return ge::GRAPH_FAILED;
    }
    uint64_t partialRmsOffset = 0;
    if (!AlignWorkspace(partialMmOffset + partialMmBytes, kWorkspaceAlign, partialRmsOffset)) {
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
            context_->GetNodeName(), "partialMmOffset, partialMmBytes",
            (std::to_string(partialMmOffset) + ", " + std::to_string(partialMmBytes)).c_str(),
            "workspace size arithmetic and alignment must not overflow uint64");
        return ge::GRAPH_FAILED;
    }
    if (partialRmsBytes > std::numeric_limits<uint64_t>::max() - partialRmsOffset) {
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
            context_->GetNodeName(), "partialRmsOffset, partialRmsBytes",
            (std::to_string(partialRmsOffset) + ", " + std::to_string(partialRmsBytes)).c_str(),
            "workspace size arithmetic and alignment must not overflow uint64");
        return ge::GRAPH_FAILED;
    }
    uint64_t stageOffset = 0;
    if (!AlignWorkspace(partialRmsOffset + partialRmsBytes, kWorkspaceAlign, stageOffset)) {
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
            context_->GetNodeName(), "partialRmsOffset, partialRmsBytes",
            (std::to_string(partialRmsOffset) + ", " + std::to_string(partialRmsBytes)).c_str(),
            "workspace size arithmetic and alignment must not overflow uint64");
        return ge::GRAPH_FAILED;
    }
    uint64_t stageBytes = 0;
    uint64_t packedPhiOffset = 0;
    if (isGeneral3Bf16) {
        if (!CheckedBytes(kThreeBf16Parts, kProjectionQ, k_, kInputStorageBytes, stageBytes) ||
            stageBytes > std::numeric_limits<uint64_t>::max() - stageOffset) {
            OP_LOGE(context_->GetNodeName(), "packedPhi workspace size overflow");
            return ge::GRAPH_FAILED;
        }
        packedPhiOffset = stageOffset;
        stageOffset = 0;
    } else if (scaleOnProjection) {
        // UB-to-L1 MidWave projection needs no GM stage tile.
        stageOffset = 0;
    } else {
        uint64_t stageElementsBase = 0;
        if (!CheckedBytes(cubeTiling_.activeAic, kSlotCount, cubeTiling_.mTile, 1, stageElementsBase)) {
            OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                context_->GetNodeName(), "activeAic, slotCount, mTile",
                (std::to_string(cubeTiling_.activeAic) + ", " + std::to_string(kSlotCount) + ", " +
                 std::to_string(cubeTiling_.mTile))
                    .c_str(),
                "workspace size arithmetic and alignment must not overflow uint64");
            return ge::GRAPH_FAILED;
        }
        if (cubeTiling_.l1K != 0 && stageElementsBase > std::numeric_limits<uint64_t>::max() / cubeTiling_.l1K) {
            OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                context_->GetNodeName(), "stageElementsBase, l1K",
                (std::to_string(stageElementsBase) + ", " + std::to_string(cubeTiling_.l1K)).c_str(),
                "workspace size arithmetic and alignment must not overflow uint64");
            return ge::GRAPH_FAILED;
        }
        const uint64_t stageElements = stageElementsBase * cubeTiling_.l1K;
        if (stageElements > std::numeric_limits<uint64_t>::max() / sizeof(float)) {
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "stageElements",
                                                  std::to_string(stageElements).c_str(),
                                                  "workspace size arithmetic and alignment must not overflow uint64");
            return ge::GRAPH_FAILED;
        }
        stageBytes = stageElements * sizeof(float);
        if (stageBytes > std::numeric_limits<uint64_t>::max() - stageOffset) {
            OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                context_->GetNodeName(), "stageOffset, stageBytes",
                (std::to_string(stageOffset) + ", " + std::to_string(stageBytes)).c_str(),
                "workspace size arithmetic and alignment must not overflow uint64");
            return ge::GRAPH_FAILED;
        }
    }
    uint64_t userBytes = isGeneral3Bf16    ? (packedPhiOffset + stageBytes) :
                         scaleOnProjection ? (partialRmsOffset + partialRmsBytes) :
                                             (stageOffset + stageBytes);
    uint64_t rms1InputOffset = 0;
    if (HasMxFp8Output() && tilingData_.get_rowTileMode() != 0U) {
        uint64_t rms1InputBytes = 0;
        if (!AlignWorkspace(userBytes, kWorkspaceAlign, rms1InputOffset) ||
            !CheckedBytes(totalRows_, d_, 1U, kInputStorageBytes, rms1InputBytes) ||
            rms1InputBytes > std::numeric_limits<uint64_t>::max() - rms1InputOffset) {
            OP_LOGE(context_->GetNodeName(), "tiled RMS1 input workspace size overflow");
            return ge::GRAPH_FAILED;
        }
        userBytes = rms1InputOffset + rms1InputBytes;
    }
    tilingData_.set_rms1InputOffset(rms1InputOffset);
    tilingData_.set_packedPhiOffset(packedPhiOffset);
    const uint64_t runtimeBytes = std::max<uint64_t>(libWorkspaceBytes_, kRuntimeWorkspaceBytes);
    if (userBytes > std::numeric_limits<uint64_t>::max() - runtimeBytes) {
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
            context_->GetNodeName(), "userBytes, runtimeWorkspaceBytes",
            (std::to_string(userBytes) + ", " + std::to_string(runtimeBytes)).c_str(),
            "workspace size arithmetic and alignment must not overflow uint64");
        return ge::GRAPH_FAILED;
    }
    workspaceBytes_ = userBytes + runtimeBytes;
    tilingData_.set_partialMmOffset(partialMmOffset);
    tilingData_.set_partialRmsOffset(partialRmsOffset);
    tilingData_.set_stageOffset(stageOffset);
    return ge::GRAPH_SUCCESS;
}

/** Basic/RegBase kernels require no library tiling. */
ge::graphStatus MegaMhcTiling::DoLibApiTiling()
{
    return ge::GRAPH_SUCCESS;
}

/** Return the tiling key selected during DoOpTiling. */
uint64_t MegaMhcTiling::GetTilingKey() const
{
    static_assert(static_cast<uint32_t>(mega_mhc::ScheduleMode::MK) == MEGA_MHC_SPLIT_M_K);
    static_assert(static_cast<uint32_t>(mega_mhc::ScheduleMode::BS) == MEGA_MHC_SPLIT_BS);
    return tilingKey_;
}

/** Workspace is sized in DoOpTiling. */
ge::graphStatus MegaMhcTiling::GetWorkspaceSize()
{
    return ge::GRAPH_SUCCESS;
}

/** Serialize TilingData, launch the planned AIC count, and publish its workspace requirement. */
ge::graphStatus MegaMhcTiling::PostTiling()
{
    OP_CHECK_NULL_WITH_CONTEXT(context_, context_->GetRawTilingData());
    if (tilingData_.GetDataSize() > context_->GetRawTilingData()->GetCapacity() ||
        tilingData_.GetDataSize() % sizeof(uint64_t) != 0) {
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
            context_->GetNodeName(), "tilingData bytes, buffer capacity",
            (std::to_string(tilingData_.GetDataSize()) + ", " +
             std::to_string(context_->GetRawTilingData()->GetCapacity()))
                .c_str(),
            "TilingData must fit the buffer capacity and be aligned to sizeof(uint64_t)");
        return ge::GRAPH_FAILED;
    }
    tilingData_.SaveToBuffer(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity());
    context_->GetRawTilingData()->SetDataSize(tilingData_.GetDataSize());
    context_->SetBlockDim(blockDim_);
    context_->SetScheduleMode(1U);
    size_t* workspaces = context_->GetWorkspaceSizes(1);
    OP_CHECK_IF(workspaces == nullptr,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "workspace sizes", "nullptr",
                                                      "GetWorkspaceSizes(1) must return a valid array"),
                return ge::GRAPH_FAILED);
    if (workspaceBytes_ > std::numeric_limits<size_t>::max()) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "workspace bytes",
                                              std::to_string(workspaceBytes_).c_str(),
                                              "workspace bytes must fit size_t");
        return ge::GRAPH_FAILED;
    }
    workspaces[0] = static_cast<size_t>(workspaceBytes_);
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling
