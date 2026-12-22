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

#include <cstdint>
#include <type_traits>
#include "kernel_operator.h"
#include "../../chunk_kda_fwd_struct.h"

namespace KdaPrepare::Arch22 {
using namespace AscendC;

using InputT = DTYPE_Q;
constexpr auto kOutputQuantMode = std::is_same<InputT, half>::value ? QuantMode_t::F322F16 : QuantMode_t::F322BF16;

// Fixed tile and concurrency geometry for Arch22 C=64 BF16 mix-core Prepare.
namespace Shape {
constexpr uint32_t kChunkRows = 64;
constexpr uint32_t kHeadDim = 128;
constexpr uint32_t kBandRows = 16;
constexpr uint32_t kBandCount = 4;
constexpr uint32_t kBandMidpointDivisor = 2;
constexpr uint32_t kFractalSize = 16;
constexpr uint32_t kDataBlockBytes = 32;
constexpr uint32_t kHalfChunkRows = 32;
constexpr uint32_t kHalfHeadDim = 64;
constexpr uint32_t kHeadHalves = 2;
constexpr uint32_t kChunkMatrixElems = kChunkRows * kChunkRows;
constexpr uint32_t kTileMatrixElems = kChunkRows * kHeadDim;
constexpr uint32_t kQuadrantElems = kHalfChunkRows * kHalfChunkRows;
constexpr uint32_t kFp32Bytes = sizeof(float);
constexpr uint32_t kVectorBlockFp32 = 8;
constexpr uint32_t kPrefixBlockRows = 8;
constexpr uint32_t kPrefixCarryRows = 7;
constexpr uint8_t kPrefixBlockStride = 128;
constexpr uint8_t kRowFp32BlockStride = 16;
constexpr uint32_t kInverseStepBatch = 16;
constexpr uint32_t kFullInverseMaxSteps = kChunkRows - 1;
constexpr uint32_t kL0cRawBarrierMinFractals = 10;
constexpr uint32_t kLoadQRepeatTimes = kHeadDim / kFractalSize;
constexpr uint32_t kLoadQSrcStride = kChunkRows / kFractalSize;
constexpr uint32_t kStackedGramRows = 2 * kBandRows;
constexpr uint32_t kLanesPerGroup = 2;
constexpr uint32_t kSlotsPerGroup = 2;
} // namespace Shape

// Cross-core AIC/AIV flag IDs (2 double-buffered slots per channel, mode 0x2).
// Outer SyncAll reserves IDs 11-13; Prepare channels stay within [0, 9].
namespace SyncProtocol {
constexpr uint32_t kMode = 0x2;
constexpr uint32_t kScorePayloadReadyBase = 0;     // AIV -> AIC: Q+, K+, K- payload ready in GM workspace
constexpr uint32_t kRawScoreReadyBase = 2;         // AIC -> AIV: raw banded Gram scores ready in GM workspace
constexpr uint32_t kTriangularSystemReadyBase = 4; // AIV -> AIC: masked L and solved diagonal inverse X ready
constexpr uint32_t kSlotReusableBase = 6;          // AIC -> AIV: W/U finished, GM workspace slot reusable
constexpr uint32_t kRhsReadyBase = 8;              // AIV -> AIC: RhsK and RhsV_hi ready in GM workspace
} // namespace SyncProtocol

// Per-lane GM scratch layout (two lanes per slot, two double-buffered slots per core group).
namespace WorkspaceLayout {
constexpr uint32_t kPayload = 0;              // Score payload (Q+, K+, K-), reused for solved diagonal inverse X
constexpr uint32_t kKPlusOffset = 0x4000;     // K+ byte offset inside kPayload
constexpr uint32_t kKMinusBase = 0x8000;      // Banded K- byte base inside kPayload
constexpr uint32_t kRawScore = 0x12000;       // FP32 raw banded Gram products from Cube
constexpr uint32_t kLowerMatrix = 0x1A000;    // Strict lower triangular matrix L = -beta * (K+ K-^T)
constexpr uint32_t kIdentityMatrix = 0x1C000; // Immutable 64x64 identity matrix I
constexpr uint32_t kRhsK = 0x1E000;           // R^K = beta * k * exp2(G)
constexpr uint32_t kRhsV = 0x22000;           // R^{V,hi} = cast(beta * v)
constexpr uint32_t kLaneBytes = 0x26000;
constexpr uint32_t kSlotBytes = Shape::kLanesPerGroup * kLaneBytes;
constexpr uint32_t kGroupBytes = Shape::kSlotsPerGroup * kSlotBytes;

__aicore__ inline uint32_t KMinusBandOffset(uint32_t band)
{
    return kKMinusBase + band * (band + 1) * 0x800;
}
} // namespace WorkspaceLayout

// Per-lane L1 matrix byte offsets (two lanes per AIC).
// Score operands occupy [0, 0x12000); after score retirement, L1 holds L, X, scratch/residual, and RHS.
namespace L1Layout {
constexpr uint32_t kLaneBytes = 0x18000;
constexpr uint32_t kTotalBytes = Shape::kLanesPerGroup * kLaneBytes;
constexpr uint32_t kLowerMatrix = 0;        // L (64x64)
constexpr uint32_t kInverseMatrix = 0x2000; // X = (I + L)^{-1} (64x64)
constexpr uint32_t kScratchMatrix = 0x4000; // T = X11 * L10 during merge, then R^{V,lo} during WY
constexpr uint32_t kRhsK = 0xC000;          // R^K (64x128)
constexpr uint32_t kRhsV = 0x10000;         // R^{V,hi} (64x128)
} // namespace L1Layout

// Per-AIV UB byte partition (190 KiB total).
namespace UbLayout {
constexpr uint32_t kTotalBytes = 0x2F800;
constexpr uint32_t kQ = 0;
constexpr uint32_t kK = 0x8000;
constexpr uint32_t kG = 0x10000;
constexpr uint32_t kWork = 0x18000;
constexpr uint32_t kV = 0x28000;
constexpr uint32_t kSmall = 0x2C000;
constexpr uint32_t kMask = 0x2F000;
constexpr uint32_t kZeroSelectMaskBytes = 640; // Zero CMPMASK bytes inside kMask
constexpr uint32_t kInclusiveMaskWordOffset = 160;
constexpr uint32_t kZeroSelectMaskWords = 8;
// Sub-regions inside kSmall (byte offsets/sizes and FP32 element indices).
constexpr uint32_t kBetaByteOffset = 512;
constexpr uint32_t kBetaBytes = 256;
constexpr uint32_t kBiasByteOffset = 1024;
constexpr uint32_t kBiasBytes = 512;
constexpr uint32_t kBlocksByteOffset = 4096;
constexpr uint32_t kBlocksBytes = 2048;
constexpr uint32_t kNegBetaSmall = 256;
constexpr uint32_t kALogSingleSmall = 384;
constexpr uint32_t kBetaRawSmall = 2048;
constexpr uint32_t kBetaRawClearFp32 = 544;
// Float/uint32 element indices inside kSmall (FP32 beta DMA ends at 2560, packed BF16 at 2592).
constexpr uint32_t kALogCacheSmall = 2688;
constexpr uint32_t kALogCacheMaxHeads = 128;
constexpr uint32_t kInverseGatherIndexSmall = 2944;
} // namespace UbLayout

struct PrepareWorkItem {
    uint32_t batch = 0;
    uint32_t token = 0;
    uint32_t rows = 0;
    uint32_t head[Shape::kLanesPerGroup] = {0, 0};
    uint32_t qkHead[Shape::kLanesPerGroup] = {0, 0};
    bool active[Shape::kLanesPerGroup] = {false, false};
    bool owner[Shape::kLanesPerGroup] = {false, false};
};

__aicore__ inline uint64_t TotalWorkItems(const PrepareRuntimeTiling& tiling)
{
    const uint64_t chunks = tiling.isVarLen ? static_cast<uint64_t>(tiling.totalChunks) :
                                              static_cast<uint64_t>(tiling.batch) * tiling.totalChunks;
    return chunks * ((tiling.valueHeadNum + 1) / Shape::kLanesPerGroup);
}

__aicore__ inline PrepareWorkItem DecodeWorkItem(const PrepareKernelArgs& args, uint64_t job)
{
    const auto& tiling = args.tiling;
    PrepareWorkItem work;
    const uint32_t headPairs = (tiling.valueHeadNum + 1) / Shape::kLanesPerGroup;
    const uint32_t chunk = static_cast<uint32_t>(job / headPairs);
    const uint32_t pair = static_cast<uint32_t>(job % headPairs);
    if (tiling.isVarLen) {
        const KdaForward::VarLenChunkLoc loc = KdaForward::LocateVarLenChunk<Shape::kChunkRows>(
            args.cuSeqlens, args.chunkIndices, tiling.seqNum, tiling.seqLen, chunk);
        work.token = loc.tokenBegin;
        work.rows = loc.validRows;
    } else {
        work.batch = chunk / tiling.totalChunks;
        work.token = (chunk % tiling.totalChunks) * Shape::kChunkRows;
        work.rows = tiling.seqLen - work.token < Shape::kChunkRows ? tiling.seqLen - work.token : Shape::kChunkRows;
    }
    const uint32_t gvaRatio = tiling.valueHeadNum / tiling.qkHeadNum;
    for (uint32_t lane = 0; lane < Shape::kLanesPerGroup; ++lane) {
        work.head[lane] = Shape::kLanesPerGroup * pair + lane;
        work.active[lane] = work.head[lane] < tiling.valueHeadNum;
        work.qkHead[lane] = work.active[lane] ? work.head[lane] / gvaRatio : 0;
        work.owner[lane] = work.active[lane] && work.head[lane] % gvaRatio == 0;
    }
    return work;
}

__aicore__ inline int64_t HeadMajorOffset(const PrepareRuntimeTiling& tiling, const PrepareWorkItem& work,
                                          uint32_t head, uint32_t heads, uint32_t width)
{
    return ((static_cast<int64_t>(work.batch) * heads + head) * tiling.seqLen + work.token) * width;
}

__aicore__ inline int64_t QkvInputOffset(const PrepareRuntimeTiling& tiling, const PrepareWorkItem& work, uint32_t head,
                                         uint32_t heads, uint32_t width)
{
    return tiling.inputSequenceMajor ?
               ((static_cast<int64_t>(work.batch) * tiling.seqLen + work.token) * heads + head) * width :
               HeadMajorOffset(tiling, work, head, heads, width);
}

// Raw g follows q/k/v layout; ACLNN canonicalizes lightweight beta to head-major separately.
__aicore__ inline int64_t GateInputOffset(const PrepareRuntimeTiling& tiling, const PrepareWorkItem& work,
                                          uint32_t head, uint32_t width)
{
    return QkvInputOffset(tiling, work, head, tiling.valueHeadNum, width);
}

__aicore__ inline int64_t BetaInputOffset(const PrepareRuntimeTiling& tiling, const PrepareWorkItem& work,
                                          uint32_t head)
{
    return HeadMajorOffset(tiling, work, head, tiling.valueHeadNum, 1);
}

__aicore__ inline int64_t WorkspaceLaneOffset(uint32_t core, uint32_t slot, uint32_t lane)
{
    return static_cast<int64_t>(core) * WorkspaceLayout::kGroupBytes +
           static_cast<int64_t>(slot) * WorkspaceLayout::kSlotBytes +
           static_cast<int64_t>(lane) * WorkspaceLayout::kLaneBytes;
}

__aicore__ inline void SyncVBarrier()
{
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void SyncVToMte3()
{
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
}

__aicore__ inline void SyncMte2ToV()
{
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
}

__aicore__ inline void SyncVToS()
{
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
}

__aicore__ inline void SyncSToV()
{
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
}
} // namespace KdaPrepare::Arch22
