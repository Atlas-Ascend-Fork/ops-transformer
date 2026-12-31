/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef OPS_TRANSFORMER_MHC_MEGA_MHC_TILING_KEY_H
#define OPS_TRANSFORMER_MHC_MEGA_MHC_TILING_KEY_H

#include <cstddef>
#include <cstdint>
#include "ascendc/host_api/tiling/template_argument.h"

#if defined(__NPU_ARCH__) || defined(__CCE_AICORE__)
#define MEGA_MHC_HOST_DEVICE __aicore__ inline
#else
#define MEGA_MHC_HOST_DEVICE inline
#endif

namespace MegaMhc {
/** Compile-time transport selection shared by host planning and the scheduling templates. */
enum class ProjectionTransport : uint32_t {
    GmStage = 0U,
    UbToL1 = 1U
};
template <ProjectionTransport TRANSPORT>
struct ProjectionTraits {
    static_assert(TRANSPORT == ProjectionTransport::GmStage || TRANSPORT == ProjectionTransport::UbToL1);
    static constexpr bool kPackedNz = (TRANSPORT == ProjectionTransport::UbToL1);
    static constexpr bool kReturnAfterLoad = (TRANSPORT == ProjectionTransport::GmStage);
};

constexpr uint32_t kProjectionColumns = 24U;
constexpr uint32_t kProjectionSlots = 2U;
constexpr uint32_t kProjectionBuffers = kProjectionSlots;
constexpr uint32_t kCoefficientTileElements = 256U;
constexpr uint32_t kNativeCoefficientTileElements = 64U;
/** Maximum simultaneously live M accumulators; the local FIX_M budget limits the number of slots. */
constexpr uint32_t kLocalHardEventCount = 6U;
constexpr uint32_t kMaxProjectionMStages = kLocalHardEventCount;
constexpr ProjectionTransport kNoMidProjectionTransport = ProjectionTransport::UbToL1;
constexpr ProjectionTransport kWithMidProjectionTransport = ProjectionTransport::UbToL1;

// Per-core AIV/AIC hardware thresholds shared by host routing and kernel layouts.
struct PipelineLimits {
    static constexpr uint32_t CoreCount = 32U;
    static constexpr uint32_t VectorCount = 64U;
    static constexpr uint32_t UbBytes = 248U * 1024U;
    static constexpr uint32_t L1Bytes = 512U * 1024U;
    static constexpr uint32_t L0ABytes = 64U * 1024U;
    static constexpr uint32_t L0BBytes = 64U * 1024U;
    static constexpr uint32_t L0CBytes = 128U * 1024U;
    static constexpr uint32_t PairedL0CBytes = 256U * 1024U;
};

// Bit flags packed into MegaMhcTilingData::reservedPad.
constexpr uint32_t kL1BResidentFlag = 1U << 0;
constexpr uint32_t kL1QuadABuffersFlag = 1U << 1;
constexpr uint32_t kMidGammaStreamFlag = 1U << 2;
constexpr uint32_t kMidGammaStreamBuffers = 2U;
constexpr uint32_t kWaveEpilogueDualX2Flag = 1U << 3;
constexpr uint32_t kMidOnProjectionFlag = 1U << 4;
constexpr uint32_t kMidSingleInputFlag = 1U << 5;
constexpr uint32_t kCubeReadoutFlag = 1U << 6;
constexpr uint32_t kResidentThreePhaseFlag = 1U << 7;
constexpr uint32_t kResidentCleanWaveMask = 0xFU;
constexpr uint32_t kResidentNonFinalCleanShift = 8U;
constexpr uint32_t kResidentFinalCleanShift = 12U;

// One DMA-aligned block per D segment. Pad the last vector load with a full FP32 register.
constexpr uint32_t kMidStatsStride = 8U;
constexpr uint32_t kMidBlockWidth = 1024U;
constexpr uint32_t kQuadA1Buffers = 4U;
constexpr uint32_t kQuadA1MinRows = 2048U;

// Host/Kernel shared helper: number of L1 A slots for generic projection.
MEGA_MHC_HOST_DEVICE constexpr uint32_t L1ABuffers(uint32_t reservedPad)
{
    return (reservedPad & kL1QuadABuffersFlag) != 0U ? kQuadA1Buffers : kProjectionBuffers;
}

// Host/Kernel shared helper: max elements of Mid-on-projection scale scratch.
MEGA_MHC_HOST_DEVICE constexpr uint32_t MidPartialElements(uint32_t d)
{
    return (d + kMidBlockWidth - 1U) / kMidBlockWidth * kMidStatsStride + 64U;
}

// Compile-time width list and UB/L1 budget checks for Fused256 & ResidentMid.
template <int Value_>
struct WidthConstant {
    static constexpr int Value = Value_;
};

template <int... Widths>
struct WidthList {
    static constexpr bool Contains(uint32_t width)
    {
        return ((static_cast<uint32_t>(Widths) == width) || ...);
    }

    // Keep volatile comparisons on device. AIC jump-table offsets can be invalidated by PipeTimeline instrumentation.
    template <typename Fn>
    MEGA_MHC_HOST_DEVICE static void Dispatch(uint32_t width, Fn&& fn)
    {
#if defined(__CCE_AICORE__)
        const volatile uint32_t selected = width;
        (void)((selected == static_cast<uint32_t>(Widths) && (fn(WidthConstant<Widths>{}), true)) || ...);
#else
        ((static_cast<uint32_t>(Widths) == width ? (fn(WidthConstant<Widths>{}), true) : false) || ...);
#endif
    }
};

struct Fused256Policy {
    using CompiledWidths = WidthList<2560, 3584, 5120, 6144, 7168>;

    static constexpr uint32_t CoreCount = PipelineLimits::CoreCount;
    static constexpr uint32_t VectorCount = PipelineLimits::VectorCount;
    static constexpr uint32_t WaveTokens = 256U;
    static constexpr uint32_t MinInterleavedWaves = 4U;
    static constexpr uint32_t ResidentCleanMinD = 5120U;
    static constexpr uint32_t Splits = 16U;
    static constexpr uint32_t Step = 128U;
    static constexpr uint32_t ReadoutRows = WaveTokens / (2U * CoreCount);
    static constexpr uint32_t UbBytes = PipelineLimits::UbBytes;
    static constexpr uint32_t L1Bytes = PipelineLimits::L1Bytes;
    static constexpr uint32_t L0CBytes = PipelineLimits::L0CBytes;
    static constexpr uint32_t PackedCoeffBytes = 3072U;
    static constexpr uint32_t WaveOutputBufferBytes = 16U * 512U * sizeof(uint16_t);
    static constexpr uint32_t MidStatsBytes = 1024U;
    static constexpr uint32_t WorkspaceAlignBytes = 512U;
    static constexpr uint64_t Ascend950L2Bytes = 192ULL * 1024ULL * 1024ULL;
    static constexpr uint64_t ResidentX2WindowBudgetBytes = 80ULL * 1024ULL * 1024ULL;
    static constexpr uint64_t ThreePhaseX2BudgetBytes = 84ULL * 1024ULL * 1024ULL;
    static constexpr uint32_t ThreePhaseSlots = 8U;

    // Cube readout (used by MidWave when waveEpilogueRows == 0 and outputMode == 0).
    static constexpr uint32_t ReadoutPackBytes = PackedCoeffBytes / 2U;

    static constexpr uint64_t PartialBytes(uint32_t slots = 2U)
    {
        return static_cast<uint64_t>(slots) * Splits * WaveTokens * 32ULL * sizeof(float);
    }

    /** UB footprint of the resident five-stage layout, including its two input buffers. */
    static constexpr uint64_t ResidentMidUbBytes(uint64_t d, bool useHf32 = false)
    {
        if (useHf32) {
            constexpr uint64_t topMetaBytes = 512U + 1024U + 512U + MidStatsBytes + PackedCoeffBytes;
            constexpr uint64_t frontCvBytes = 4U * 16640U;
            const uint64_t houtDoubleBytes = 16U * d;
            const uint64_t frontEnd = frontCvBytes + 4U * d + 2U * WaveOutputBufferBytes + houtDoubleBytes;
            const uint64_t preCvBytes = 16384U;
            const uint64_t midGammaBytes =
                (d >= 6144U) ? (16U * d + 1024U + (d == 6144U ? 4U * d + 1024U : 1024U)) : (8U * d);
            const uint64_t preActiveBytes = (d <= 5120U) ?
                                                (24U * d + 9216U + 1024U) :
                                                ((d == 6144U) ? (12U * d + 9216U + 1024U) : (8U * d + 1024U));
            const uint64_t phaseBBody = midGammaBytes > preActiveBytes ? midGammaBytes : preActiveBytes;
            const uint64_t preEnd = preCvBytes + phaseBBody + houtDoubleBytes;
            return (frontEnd > preEnd ? frontEnd : preEnd) + topMetaBytes;
        }
        const uint64_t workBase = 4U * 16640U + 24576U + 2U * d * sizeof(float) + 512U + 1024U + 1536U;
        const uint64_t bf16RowBytes = d * sizeof(uint16_t);
        const uint64_t postEnd = workBase + 4U * bf16RowBytes + 40960U + 2U * WaveOutputBufferBytes;
        const uint64_t preEnd = workBase + 10U * bf16RowBytes + 8192U + 1024U;
        return (postEnd > preEnd ? postEnd : preEnd) + MidStatsBytes + PackedCoeffBytes;
    }

    static constexpr bool FitsResidentMid(uint32_t d, bool useHf32 = false)
    {
        return CompiledWidths::Contains(d) && ResidentMidUbBytes(d, useHf32) <= UbBytes;
    }

    static constexpr bool FitsThreePlaneResident(uint32_t d)
    {
        constexpr uint64_t meta = 512U + 1024U + 512U + MidStatsBytes + PackedCoeffBytes;
        constexpr uint64_t cv = 64U * 96U * sizeof(float);
        const uint64_t front = 4U * 16640U + 4U * d + 2U * WaveOutputBufferBytes;
        const uint64_t mid = cv + 16U * d + 3U * 4U * d;
        const uint64_t readout = cv + 8U * d + 9216U + 1024U;
        return CompiledWidths::Contains(d) && front + 16U * d + meta <= UbBytes && mid + meta <= UbBytes &&
               readout + 16U * d + meta <= UbBytes;
    }

    static constexpr bool UsesCompactThreePlaneMid(uint32_t d)
    {
        return !FitsResidentMid(d, false) && FitsThreePlaneResident(d);
    }

    static constexpr uint32_t ReadoutPlanes(uint32_t d)
    {
        return FitsResidentMid(d, false) ? 2U : 1U;
    }

    static constexpr uint32_t ReadoutBufferBytes(uint32_t d)
    {
        return ReadoutPlanes(d) * ReadoutRows * d * static_cast<uint32_t>(sizeof(float));
    }

    static constexpr bool FitsFused256Width(uint32_t d)
    {
        return CompiledWidths::Contains(d);
    }
};

namespace Schedule::M16SplitK {

constexpr uint32_t CoreCount = PipelineLimits::CoreCount;
constexpr uint32_t MixRows = 8U;
constexpr uint32_t MaxFrontShards = 8U;
constexpr uint32_t StageRows = MixRows / 2U;
constexpr uint32_t Diagonal = StageRows * 4U;
constexpr uint32_t PanelRows = 16U;
constexpr uint32_t HalfPanel = PanelRows / 2U;
constexpr uint32_t MaxPanels = 8U;
constexpr uint32_t ColumnAlignment = 128U;
constexpr uint32_t MaxColumnTile = 512U;
constexpr uint32_t PacketFloats = 32U;
constexpr uint32_t GramFloats = 8U;
static_assert((GramFloats & (GramFloats - 1U)) == 0U, "Gram gather uses a power-of-two row stride");
constexpr uint32_t PreUbBase = 128U * 1024U;
constexpr uint32_t UbAlign = 256U;
constexpr uint32_t PreBaseK = 128U;
constexpr uint32_t PhiStride = PreBaseK + 16U; // Odd fractal stride avoids UB bank conflicts.
constexpr uint32_t PhiColumns2 = 48U;
constexpr uint32_t PhiColumns3 = 80U;
constexpr uint32_t PhiBytes = 2U * PreBaseK * PhiColumns3 * sizeof(uint16_t) +
                              kProjectionColumns * PhiStride * (3U * sizeof(uint16_t) + 2U * sizeof(float));
constexpr uint32_t PostMetaBytes = 3072U;
// Double-buffer the BF16 projection in L0B.
constexpr uint32_t CompactBaseK = 160U;
constexpr uint32_t MaxCompactSpan = 2U * MaxColumnTile;

// At most two panels. Each pair owns a full D shard and each AIV packs half a K shard.
constexpr bool CanUseCompact(uint32_t rows, uint32_t d)
{
    return Fused256Policy::CompiledWidths::Contains(d) && rows <= CoreCount &&
           d % (MaxFrontShards * ColumnAlignment) == 0U && d / MaxFrontShards <= MaxCompactSpan;
}

static_assert(CoreCount == 2U * PanelRows);
static_assert((CoreCount / MaxFrontShards) * MixRows >= CoreCount);
static_assert((MaxCompactSpan / 2U * PhiColumns3 + (MaxCompactSpan / 2U + 16U) * 3U * kProjectionColumns) *
                      sizeof(uint16_t) <=
                  PreUbBase + PhiBytes,
              "Packed phi input and NZ output overlap");

constexpr uint32_t GateBytes = 2048U;
constexpr uint32_t ResGateOffset = 1536U;
constexpr uint32_t SinkBatch = (GateBytes - ResGateOffset) / (4U * 4U * sizeof(float));
constexpr uint32_t MixBytes = 512U;
constexpr uint32_t QuantScratchBytes = 2048U;
static_assert(MaxPanels * PanelRows <= CoreCount * 2U * 2U,
              "M16SplitK covers two rows per AIV before reserving Sinkhorn lanes");

constexpr uint32_t PairedHidden = 5120U;
constexpr uint32_t PairedBatch = MaxPanels * PanelRows;

} // namespace Schedule::M16SplitK

} // namespace MegaMhc

#define MEGA_MHC_SPLIT_M_K 0
#define MEGA_MHC_STREAMING 1
#define MEGA_MHC_SPLIT_BS 2
#define MEGA_MHC_STREAMING_SMALL 3
#define MEGA_MHC_HF32_FUSED256 4
#define MEGA_MHC_HF32_RESIDENT_MID 5
#define MEGA_MHC_FP32_WAVE 6
#define MEGA_MHC_M16_SPLIT_K 7
#define MEGA_MHC_M16_SPLIT_K_COMPACT 8
#define MEGA_MHC_LEAN_WAVE 9
#define MEGA_MHC_LEAN_MK 10
#define MEGA_MHC_M16_SPLIT_K_PAIRED 11
#define MEGA_MHC_M16_SPLIT_K_PAIRED_TAIL 12
#define MEGA_MHC_3BF16_GEN 13

ASCENDC_TPL_ARGS_DECL(MegaMhc,
                      ASCENDC_TPL_UINT_DECL(TILING_MODE, ASCENDC_TPL_4_BW, ASCENDC_TPL_UI_LIST, MEGA_MHC_SPLIT_M_K,
                                            MEGA_MHC_SPLIT_BS, MEGA_MHC_STREAMING, MEGA_MHC_STREAMING_SMALL,
                                            MEGA_MHC_HF32_FUSED256, MEGA_MHC_HF32_RESIDENT_MID, MEGA_MHC_FP32_WAVE,
                                            MEGA_MHC_M16_SPLIT_K, MEGA_MHC_M16_SPLIT_K_COMPACT, MEGA_MHC_LEAN_WAVE,
                                            MEGA_MHC_LEAN_MK, MEGA_MHC_M16_SPLIT_K_PAIRED,
                                            MEGA_MHC_M16_SPLIT_K_PAIRED_TAIL, MEGA_MHC_3BF16_GEN),
                      ASCENDC_TPL_BOOL_DECL(WITH_MID, 0, 1), ASCENDC_TPL_BOOL_DECL(USE_HF32, 0, 1),
                      ASCENDC_TPL_BOOL_DECL(SKIP_RMS0, 0, 1), ASCENDC_TPL_BOOL_DECL(FULL_M_BLOCKS, 0, 1));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_1_2),
                                     ASCENDC_TPL_UINT_SEL(TILING_MODE, ASCENDC_TPL_UI_LIST, MEGA_MHC_SPLIT_M_K,
                                                          MEGA_MHC_SPLIT_BS),
                                     ASCENDC_TPL_BOOL_SEL(WITH_MID, 0, 1), ASCENDC_TPL_BOOL_SEL(USE_HF32, 0, 1),
                                     ASCENDC_TPL_BOOL_SEL(SKIP_RMS0, 0, 1), ASCENDC_TPL_BOOL_SEL(FULL_M_BLOCKS, 0)),
                ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_1_2),
                                     ASCENDC_TPL_UINT_SEL(TILING_MODE, ASCENDC_TPL_UI_LIST, MEGA_MHC_SPLIT_M_K),
                                     ASCENDC_TPL_BOOL_SEL(WITH_MID, 0), ASCENDC_TPL_BOOL_SEL(USE_HF32, 0),
                                     ASCENDC_TPL_BOOL_SEL(SKIP_RMS0, 0, 1), ASCENDC_TPL_BOOL_SEL(FULL_M_BLOCKS, 1)),
                ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_1_2),
                                     ASCENDC_TPL_UINT_SEL(TILING_MODE, ASCENDC_TPL_UI_LIST, MEGA_MHC_STREAMING,
                                                          MEGA_MHC_STREAMING_SMALL),
                                     ASCENDC_TPL_BOOL_SEL(WITH_MID, 0), ASCENDC_TPL_BOOL_SEL(USE_HF32, 0),
                                     ASCENDC_TPL_BOOL_SEL(SKIP_RMS0, 1), ASCENDC_TPL_BOOL_SEL(FULL_M_BLOCKS, 0, 1)),
                ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_1_2),
                                     ASCENDC_TPL_UINT_SEL(TILING_MODE, ASCENDC_TPL_UI_LIST, MEGA_MHC_3BF16_GEN),
                                     ASCENDC_TPL_BOOL_SEL(WITH_MID, 0, 1), ASCENDC_TPL_BOOL_SEL(USE_HF32, 0),
                                     ASCENDC_TPL_BOOL_SEL(SKIP_RMS0, 0, 1), ASCENDC_TPL_BOOL_SEL(FULL_M_BLOCKS, 0)),
                ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_1_2),
                                     ASCENDC_TPL_UINT_SEL(TILING_MODE, ASCENDC_TPL_UI_LIST, MEGA_MHC_HF32_FUSED256),
                                     ASCENDC_TPL_BOOL_SEL(WITH_MID, 0, 1), ASCENDC_TPL_BOOL_SEL(USE_HF32, 0, 1),
                                     ASCENDC_TPL_BOOL_SEL(SKIP_RMS0, 0), ASCENDC_TPL_BOOL_SEL(FULL_M_BLOCKS, 0)),
                ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_1_2),
                                     ASCENDC_TPL_UINT_SEL(TILING_MODE, ASCENDC_TPL_UI_LIST, MEGA_MHC_HF32_RESIDENT_MID),
                                     ASCENDC_TPL_BOOL_SEL(WITH_MID, 1), ASCENDC_TPL_BOOL_SEL(USE_HF32, 0, 1),
                                     ASCENDC_TPL_BOOL_SEL(SKIP_RMS0, 0), ASCENDC_TPL_BOOL_SEL(FULL_M_BLOCKS, 0)),
                ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_1_2),
                                     ASCENDC_TPL_UINT_SEL(TILING_MODE, ASCENDC_TPL_UI_LIST, MEGA_MHC_FP32_WAVE),
                                     ASCENDC_TPL_BOOL_SEL(WITH_MID, 0), ASCENDC_TPL_BOOL_SEL(USE_HF32, 0),
                                     ASCENDC_TPL_BOOL_SEL(SKIP_RMS0, 0, 1), ASCENDC_TPL_BOOL_SEL(FULL_M_BLOCKS, 0, 1)),
                ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_1_2),
                                     ASCENDC_TPL_UINT_SEL(TILING_MODE, ASCENDC_TPL_UI_LIST, MEGA_MHC_FP32_WAVE),
                                     ASCENDC_TPL_BOOL_SEL(WITH_MID, 1), ASCENDC_TPL_BOOL_SEL(USE_HF32, 0),
                                     ASCENDC_TPL_BOOL_SEL(SKIP_RMS0, 0), ASCENDC_TPL_BOOL_SEL(FULL_M_BLOCKS, 0)),
                ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_1_2),
                                     ASCENDC_TPL_UINT_SEL(TILING_MODE, ASCENDC_TPL_UI_LIST, MEGA_MHC_LEAN_WAVE),
                                     ASCENDC_TPL_BOOL_SEL(WITH_MID, 0), ASCENDC_TPL_BOOL_SEL(USE_HF32, 0),
                                     ASCENDC_TPL_BOOL_SEL(SKIP_RMS0, 0), ASCENDC_TPL_BOOL_SEL(FULL_M_BLOCKS, 0, 1)),
                ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_1_2),
                                     ASCENDC_TPL_UINT_SEL(TILING_MODE, ASCENDC_TPL_UI_LIST, MEGA_MHC_LEAN_MK),
                                     ASCENDC_TPL_BOOL_SEL(WITH_MID, 0), ASCENDC_TPL_BOOL_SEL(USE_HF32, 0),
                                     ASCENDC_TPL_BOOL_SEL(SKIP_RMS0, 0), ASCENDC_TPL_BOOL_SEL(FULL_M_BLOCKS, 1)),
                ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_1_2),
                                     ASCENDC_TPL_UINT_SEL(TILING_MODE, ASCENDC_TPL_UI_LIST, MEGA_MHC_M16_SPLIT_K,
                                                          MEGA_MHC_M16_SPLIT_K_COMPACT),
                                     ASCENDC_TPL_BOOL_SEL(WITH_MID, 0), ASCENDC_TPL_BOOL_SEL(USE_HF32, 0, 1),
                                     ASCENDC_TPL_BOOL_SEL(SKIP_RMS0, 0, 1), ASCENDC_TPL_BOOL_SEL(FULL_M_BLOCKS, 0, 1)),
                ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_1_2),
                                     ASCENDC_TPL_UINT_SEL(TILING_MODE, ASCENDC_TPL_UI_LIST, MEGA_MHC_M16_SPLIT_K,
                                                          MEGA_MHC_M16_SPLIT_K_COMPACT),
                                     ASCENDC_TPL_BOOL_SEL(WITH_MID, 1), ASCENDC_TPL_BOOL_SEL(USE_HF32, 0, 1),
                                     ASCENDC_TPL_BOOL_SEL(SKIP_RMS0, 0), ASCENDC_TPL_BOOL_SEL(FULL_M_BLOCKS, 0, 1)),
                ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_1_2),
                                     ASCENDC_TPL_UINT_SEL(TILING_MODE, ASCENDC_TPL_UI_LIST, MEGA_MHC_M16_SPLIT_K_PAIRED,
                                                          MEGA_MHC_M16_SPLIT_K_PAIRED_TAIL),
                                     ASCENDC_TPL_BOOL_SEL(WITH_MID, 0, 1), ASCENDC_TPL_BOOL_SEL(USE_HF32, 0, 1),
                                     ASCENDC_TPL_BOOL_SEL(SKIP_RMS0, 0), ASCENDC_TPL_BOOL_SEL(FULL_M_BLOCKS, 1)),
                ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_1_2),
                                     ASCENDC_TPL_UINT_SEL(TILING_MODE, ASCENDC_TPL_UI_LIST, MEGA_MHC_M16_SPLIT_K_PAIRED,
                                                          MEGA_MHC_M16_SPLIT_K_PAIRED_TAIL),
                                     ASCENDC_TPL_BOOL_SEL(WITH_MID, 0), ASCENDC_TPL_BOOL_SEL(USE_HF32, 0, 1),
                                     ASCENDC_TPL_BOOL_SEL(SKIP_RMS0, 0, 1), ASCENDC_TPL_BOOL_SEL(FULL_M_BLOCKS, 0)));

#undef MEGA_MHC_HOST_DEVICE

#endif // OPS_TRANSFORMER_MHC_MEGA_MHC_TILING_KEY_H
