/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#pragma once
#include "../mega_mhc_common.h"

namespace MegaMhc::Streaming {
// HC coefficient row: pre[4], post[4], combination[4][4].
constexpr uint32_t kRoutes = 4U;
constexpr uint32_t kCombElements = kRoutes * kRoutes;
constexpr uint32_t kGateGroups = 2U;
constexpr uint32_t kPostCoeffOffset = kRoutes;
constexpr uint32_t kCombCoeffOffset = kGateGroups * kRoutes;
constexpr uint32_t kProjectionColumns = kCombCoeffOffset + kCombElements;
constexpr uint32_t kPreScaleIndex = 0U;
constexpr uint32_t kPostScaleIndex = 1U;
constexpr uint32_t kCombScaleIndex = 2U;
constexpr uint32_t kMixScaleCount = kCombScaleIndex + 1U;

// DAV_3510 data-copy blocks and NZ fractals. Byte sizes use the Bytes suffix;
// matrix dimensions and LocalTensor indexing count elements.
constexpr uint32_t kDataBlockBytes = 32U;
constexpr uint32_t kFractalRows = 16U;
constexpr uint32_t kVectorBytes = sizeof(AscendC::Reg::RegTensor<float>);
constexpr uint32_t kFloatBytes = sizeof(float);
constexpr uint32_t kB16Bytes = sizeof(bfloat16_t);
constexpr uint32_t kFp32VectorElements = kVectorBytes / kFloatBytes;
constexpr uint32_t kB16VectorElements = kVectorBytes / kB16Bytes;
constexpr uint32_t kFp32FractalK = kDataBlockBytes / kFloatBytes;
constexpr uint32_t kB16FractalK = kDataBlockBytes / kB16Bytes;
constexpr uint32_t kWidenParts = kFloatBytes / kB16Bytes;
constexpr uint32_t kDeinterleaveParts = 2U;
constexpr uint32_t kNormSliceElements = kDeinterleaveParts * kB16VectorElements;
constexpr uint32_t kAivPerAic = 2U;
constexpr uint32_t kSmallBlockRows = kFractalRows;
constexpr uint32_t kLargeBlockRows = kAivPerAic * kSmallBlockRows;
constexpr uint32_t kSmallEpilogueRows = kSmallBlockRows / kAivPerAic;
constexpr uint32_t kLargeEpilogueRows = kLargeBlockRows / kAivPerAic;
constexpr uint32_t kUbAllocationAlignment = 1024U;

// One K shard processes H128 for all four routes. Pre uses native FP32/HF32
// K64 steps; Post uses M16/K32 and three BF16 remainder terms.
constexpr uint32_t kHiddenTile = 128U;
constexpr uint32_t kProjectionK = kRoutes * kHiddenTile;
constexpr uint32_t kProjectionPaddedN = (kProjectionColumns + kFractalRows - 1U) / kFractalRows * kFractalRows;
constexpr uint32_t kProjectionStepK = 64U;
constexpr uint32_t kPostMadM = kFractalRows;
constexpr uint32_t kPostResidualK = kB16FractalK;
constexpr uint32_t kPostMadK = kPostResidualK * 2U; // Residual K16 followed by X K16.
constexpr uint32_t kPostBf16Parts = 3U;
constexpr uint32_t kPostCoeffSources = 2U; // Combination and post coefficients.
constexpr uint32_t kPostTokensPerMad = kPostMadM / kRoutes;
constexpr uint32_t kPostCoeffElements = kPostBf16Parts * kPostMadM * kPostMadK;
constexpr uint32_t kPostCoeffBytes = kPostCoeffElements * kB16Bytes;
constexpr uint32_t kCoeffBytesPerToken = kPostCoeffBytes / kPostTokensPerMad;
constexpr uint32_t kResidualBytesPerToken = kRoutes * kHiddenTile * kB16Bytes;
constexpr uint32_t kPostBElements = kPostMadK * kHiddenTile;
constexpr uint32_t kPostBBytes = kPostBElements * kB16Bytes;
constexpr uint32_t kPostOutputElements = kPostMadM * kHiddenTile;
constexpr uint32_t kPostOutputBytes = kPostOutputElements * kB16Bytes;
constexpr uint32_t kPostAccumulatorBytes = kPostOutputElements * kFloatBytes;
constexpr uint32_t kXL1Rows = kAivPerAic * kPostResidualK;
constexpr uint32_t kXL1Elements = kXL1Rows * kHiddenTile;
constexpr uint32_t kXL1Bytes = kXL1Elements * kB16Bytes;
constexpr uint32_t kXL1SubblockBytes = kPostResidualK * kB16FractalK * kB16Bytes;
constexpr uint32_t kWeightRouteElements = kProjectionPaddedN * kHiddenTile;
constexpr uint32_t kWeightL1Elements = kRoutes * kWeightRouteElements;
constexpr uint32_t kWeightL1Bytes = kWeightL1Elements * kFloatBytes;
constexpr uint32_t kWeightHalfElements = kWeightL1Elements / 2U;
// Upper L0A/B/C starts at 32 KiB. Post L0B aliases the upper Pre FN half.
constexpr uint32_t kPostL0OffsetBytes = kWeightHalfElements * kFloatBytes;

constexpr uint32_t kBufferStages = 2U;
constexpr uint32_t kInputStages = 4U;
constexpr uint32_t kResidualStages = 5U;
constexpr uint32_t kL0Slots = 4U;
constexpr uint32_t kL0AccumulatorSlots = kBufferStages;
constexpr uint32_t kMaxCoefficientStages = 8U;
constexpr uint32_t kNzPaddingRows = 1U;
constexpr uint32_t kPostNotifyRows = kFp32VectorElements / kFp32FractalK;
constexpr uint32_t kPostMadsPerNotify = kPostNotifyRows / kPostTokensPerMad;
constexpr uint32_t kChunkAdmissionDelay = 4U;
constexpr uint32_t kMixWorkspaceRows = 64U;
// Preserve existing per-stage reservations. Only the Rows FP32 prefix is live;
// HC reserves two vector widths and RMS reserves one. This is not row count.
constexpr uint32_t kHcStatsStrideBytes = 2U * kVectorBytes;
constexpr uint32_t kRmsStatsStrideBytes = kVectorBytes;

// Mode 4 is paired AIC/AIV intra-block notification; mode 0 covers all shards.
constexpr uint8_t kPairSyncMode = 4U;
constexpr uint8_t kGlobalSyncMode = 0U;
constexpr uint32_t kPairFlagsPerSubblock = 16U;
constexpr uint32_t kWeightMutexId = 31U;
constexpr uint32_t kHf32ProjectionMode = 1U;
constexpr uint8_t kUnitKeep = 2U;
constexpr uint8_t kUnitUpdate = 3U;

struct PairFlag {
    static constexpr uint32_t kCoeffFree = 0U;
    static constexpr uint32_t kXReady = 1U;
    static constexpr uint32_t kXFree = 2U;
    static constexpr uint32_t kPostFirstReady = 3U;
    static constexpr uint32_t kPostFree = 4U;
    static constexpr uint32_t kActivationReady = 5U;
    static constexpr uint32_t kActivationFree = 6U;
    static constexpr uint32_t kPostSecondFree = 7U;
    static constexpr uint32_t kChunkReadyBase = 8U;
    static constexpr uint32_t kBuffersInitialized = 14U;
    static constexpr uint32_t kPostSecondReady = 15U;
};
struct GlobalFlag {
    static constexpr uint32_t kChunkReadyBase = PairFlag::kChunkReadyBase;
    static constexpr uint32_t kMainVectorDone = 11U;
};
struct CubeEvent {
    static constexpr uint32_t kSharedWeightBase = kL0Slots;
    static constexpr uint32_t kL0EventCount = kL0Slots * 2U;
    static constexpr uint32_t kWeightL1Base = kResidualStages;
    static constexpr uint32_t kFixDrain = 0U;
};
struct VectorEvent {
    static constexpr uint32_t kTransient = 0U;
    static constexpr uint32_t kCoeffFreeBase = 1U;
    static constexpr uint32_t kXPackedFreeBase = kCoeffFreeBase + kBufferStages;
    static constexpr uint32_t kOutputFreeBase = kXPackedFreeBase + kBufferStages;
    static constexpr uint32_t kStatsFree = kOutputFreeBase + kBufferStages;
    static constexpr uint32_t kInputBase = 2U;
};
struct EpilogueMutex {
    static constexpr uint32_t kInputBase = 0U;
    static constexpr uint32_t kRmsBase = kInputStages;
    static constexpr uint32_t kGamma = kRmsBase + kBufferStages;
    static constexpr uint32_t kMixInputBase = kGamma + 1U;
    static constexpr uint32_t kMixOutputBase = kMixInputBase + kBufferStages;
    static constexpr uint32_t kQuantOutputBase = kMixOutputBase + kBufferStages;
    static constexpr uint32_t kBlockInput = kQuantOutputBase + kBufferStages;
};

template <typename T, uint32_t BlockRows>
struct MainUbLayout {
    static_assert(sizeof(T) == kB16Bytes);
    static constexpr uint32_t kRows = BlockRows / kAivPerAic;
    static constexpr uint32_t kPostBytes = kRows * kProjectionK * sizeof(T);
    static constexpr uint32_t kX = kBufferStages * kPostBytes;
    static constexpr uint32_t kXBytes = kRows * kHiddenTile * sizeof(T);
    static constexpr uint32_t kXNz = kX + kInputStages * kXBytes;
    static constexpr uint32_t kXNzBytes = (kRows + kNzPaddingRows) * kHiddenTile * sizeof(T);
    static constexpr uint32_t kComb = kXNz + kBufferStages * kXNzBytes;
    static constexpr uint32_t kCombBytes = kRows * kCombElements * kFloatBytes;
    static constexpr uint32_t kPost = kComb + kInputStages * kCombBytes;
    static constexpr uint32_t kMixBytes = kRows * kRoutes * kFloatBytes;
    static constexpr uint32_t kCoeff = kPost + kInputStages * kMixBytes;
    static constexpr uint32_t kCoeffBytes = kRows * kCoeffBytesPerToken;
    static constexpr uint32_t kPacked = kCoeff + kBufferStages * kCoeffBytes;
    static constexpr uint32_t kPackedBytes = (kRows + kNzPaddingRows) * kProjectionK * kFloatBytes;
    static constexpr uint32_t kY = kPacked + kBufferStages * kPackedBytes;
    static constexpr uint32_t kStats = kY + kBufferStages * kXBytes;
    static constexpr uint32_t kMix = kStats + kMaxCoefficientStages * kHcStatsStrideBytes;
    static constexpr uint32_t kRms = kMix + kInputStages * kMixBytes;
    static constexpr uint32_t kEnd = kRms + kMaxCoefficientStages * kRmsStatsStrideBytes;
    static constexpr uint32_t kBytes =
        (kEnd + kUbAllocationAlignment - 1U) / kUbAllocationAlignment * kUbAllocationAlignment;
};
} // namespace MegaMhc::Streaming
