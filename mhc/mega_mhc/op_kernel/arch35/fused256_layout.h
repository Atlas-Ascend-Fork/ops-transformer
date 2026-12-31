/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef OPS_TRANSFORMER_MHC_MEGA_MHC_ARCH35_FUSED256_LAYOUT_H
#define OPS_TRANSFORMER_MHC_MEGA_MHC_ARCH35_FUSED256_LAYOUT_H

#include "mega_mhc_tiling_key.h"
#include "compute/fused256_compute.h"
#include "compute/mega_mhc_mx_quant.h"

namespace MegaMhc::Schedule::Fused256 {

using OnlinePhiT = float;

struct PhiSource {
    GM_ADDR data;
};

using T = Compute::Fused256::T;
constexpr int WaveTokens = Fused256Policy::WaveTokens;
constexpr int kPingPongSlots = 2;
constexpr int Splits = Compute::Fused256::Splits;
constexpr int Step = 128;
constexpr int N = Compute::Fused256::N;
constexpr int CCols = Compute::Fused256::CCols;
constexpr uint32_t kTwoPartPhiColumns = 2 * kProjectionColumns;
constexpr uint32_t kOcpMxGroupSize = 32U;
constexpr uint32_t kOcpMxScaleSlotBytes = 512U;
// Two ping-pong maxExp/scale slots (2 * 512 B) + one halfScale reciprocal slot (512 B) = 1536 B.
constexpr uint32_t kOcpMxMetaBytes = 3U * kOcpMxScaleSlotBytes;

constexpr int PhiInputBytes = 24 * 128 * 4;
constexpr int PhiPackedPlaneBytes = 24 * 128 * 2;
constexpr int PhiOutputBytes = 128 * 72 * 2;
constexpr int PhiOutputPitch = PhiOutputBytes + 256;

template <int D_, bool DeepFront = false, bool WithMid = false, bool Hf32 = false>
struct Layout {
    static constexpr bool TwoParts = Hf32;
    static constexpr int D = D_;
    static constexpr int K = 4 * D;
    static constexpr int FrontTiles = D / 512;
    static constexpr int Steps = D / 512;
    static constexpr int KPerSplit = Steps * Step;
    static constexpr int Sub0Steps = (Steps + 1) / 2;
    static constexpr int Sub1Steps = Steps / 2;
    static constexpr bool Use512FrontPrefetch = (FrontTiles % 2 != 0);
    // Post alternates two ready events even when a third residual panel fits in L1.
    static constexpr int ResidualCount = DeepFront ? 3 : 2;
    static constexpr int PostEvents = 2;
    static constexpr int XBufferEventBase = PostEvents;
    static constexpr int PreBuffers = 4;
    static_assert(XBufferEventBase + PreBuffers <= kLocalHardEventCount && PreBuffers <= Steps);
    static constexpr int kElemBytes = static_cast<int>(sizeof(T));
    static constexpr int kHeadCount = 4;
    static constexpr int kKb = 1024;
    static constexpr int kMb = 1024 * kKb;
    static constexpr int kL2CleanTailBudgetMb = 120;
    static constexpr int kL2CacheHBudgetMb = 100;
    static constexpr int kFrontCvHalfBytes = 32768;
    static constexpr int kFrontCvBufferPitch = kFrontCvHalfBytes + 256;
    static constexpr uint64_t Token0FrontCvAddr =
        (K * 2 > kFrontCvHalfBytes) ? 0ULL : static_cast<uint64_t>(kFrontCvBufferPitch);
    static constexpr int CleanTailWaves = (kL2CleanTailBudgetMb * kMb) / (WaveTokens * K * kElemBytes);
    static constexpr int CacheHWaves = (kL2CacheHBudgetMb * kMb) / (WaveTokens * (K + D) * kElemBytes);
    static constexpr int kUbBytes = PipelineLimits::UbBytes;
    static constexpr int kWaveOutputBuffers = 2;
    static constexpr int kWaveOutputBufferBytes = Fused256Policy::WaveOutputBufferBytes;
    static constexpr int kL1Bytes = PipelineLimits::L1Bytes;
    static constexpr int kL1PhiAlignPad = 256;
    static constexpr int kL1CoefBytes = 3072;
    static constexpr int kL1HalfPanelBytes = 32 * kKb;
    static constexpr int kL1FullPanelBytes = 64 * kKb;
    static constexpr int kThirdResidualBufIdx = 2;

    static_assert(Fused256Policy::CompiledWidths::Contains(D));
    static_assert(K == Splits * KPerSplit);
    static_assert(Sub0Steps >= 2 && Sub1Steps >= 2);

    // Persistent UB layout (248 KB total).
    static constexpr int FrontCvPitch = 16640;
    static constexpr int PreCvBase = 4 * FrontCvPitch;
    static constexpr int PreCvBytes = 24576;
    static constexpr int Gamma0Base = PreCvBase + PreCvBytes;
    static constexpr int Gamma1Base = Gamma0Base + D * 4;
    static constexpr int FrontGammaBase = Gamma0Base;
    static constexpr int AffBase = Gamma1Base + D * 4;
    static constexpr int RawBase = AffBase + 512;
    static constexpr int PackBase = RawBase + 1024;
    static constexpr int FrontRstdBase = PackBase + 1024;
    static constexpr int MidInverseBase = RawBase + 512;
    static constexpr int WorkBase = PackBase + 2048;

    static constexpr int kCollectBytes = 8192;
    static constexpr int kGatesBytes = 1024;
    static constexpr int BufferBytes = K * kElemBytes;
    static constexpr int OutputBytes = kWaveOutputBuffers * kWaveOutputBufferBytes;
    static constexpr int ReadoutBase = WorkBase + kCollectBytes + kGatesBytes + kKb;
    static constexpr int ReadoutBytes = 2 * D * kElemBytes;

    // Front and Readout reuse UB. Each high-water mark must fit independently.
    static constexpr int HoutBase = WorkBase;
    static constexpr int PackedCoefBase = HoutBase + BufferBytes;
    static constexpr int PackedPhiBytes = (kL1CoefBytes + 2 * PhiOutputPitch + kKb - 1) / kKb * kKb;
    static constexpr int DoubleFrontBase = PackedCoefBase + PackedPhiBytes + kKb;
    static constexpr bool UseDoubleX = DoubleFrontBase + OutputBytes <= kUbBytes &&
                                       ReadoutBase + 2 * BufferBytes + ReadoutBytes <= kUbBytes &&
                                       BufferBytes <= PackedPhiBytes + kKb;
    static constexpr int PhiOutputBuffers = UseDoubleX ? 2 : 1;
    static constexpr int OutputBase = UseDoubleX ? DoubleFrontBase : PackedCoefBase + kL1CoefBytes + kKb;
    static constexpr int FrontEnd = OutputBase + OutputBytes;

    // Capacity-driven 5-op Mid/Post retention & streaming layout.
    static constexpr int RetainedPostBase = PackedCoefBase + kL1CoefBytes;
    MEGA_MHC_ARCH35_DEVICE static uint64_t RetainedPostRow(int token)
    {
        return RetainedPostBase + static_cast<uint64_t>(token) * K * kElemBytes;
    }

    static constexpr bool CanRetainAllMid = RetainedPostBase + kHeadCount * BufferBytes <= kUbBytes;
    static constexpr bool CanRetainPost =
        UseDoubleX && (CanRetainAllMid || RetainedPostBase + BufferBytes + OutputBytes <= kUbBytes);
    static constexpr int RetainedFrontOutputBase =
        (CanRetainPost && !CanRetainAllMid) ? (RetainedPostBase + K * kElemBytes) : OutputBase;
    static constexpr int MidStreamHeads =
        (!CanRetainPost && (WorkBase + kWaveOutputBuffers * D * kHeadCount + kHeadCount * D * kElemBytes <= kUbBytes)) ?
            kWaveOutputBuffers :
            1;
    static constexpr bool kRetainFrontFits =
        (RetainedFrontOutputBase + kWaveOutputBuffers * kWaveOutputBufferBytes <= kUbBytes);
    static_assert(!CanRetainPost ||
                  (HoutBase + K * kElemBytes <= RetainedPostBase && (CanRetainAllMid || kRetainFrontFits)));

    // Wave 0 Phi packing UB layout.
    static constexpr int PhiInputBase = PreCvBase;
    static constexpr int PhiOutputBase = UseDoubleX ? (PackedCoefBase + kL1CoefBytes) : Gamma1Base;
    static_assert(PhiInputBase + 2 * PhiInputBytes <= Gamma0Base);
    static_assert(PhiInputBase + 3 * PhiPackedPlaneBytes <= Gamma0Base);

    // Post releases the coefficient buffer before RMS0. Keep X1 there and X0 in the retired Hout slot.
    static constexpr bool ReuseFront = !WithMid && UseDoubleX;
    static constexpr int XBuffers = UseDoubleX ? 2 : 1;
    static constexpr int FrontCollectBase = Token0FrontCvAddr == 0 ? BufferBytes : 0;
    static constexpr int CollectBase = ReuseFront ? FrontCollectBase : WorkBase;
    static constexpr int GatesBase = CollectBase + kCollectBytes;
    static constexpr int XBase = ReuseFront ? HoutBase : GatesBase + kGatesBytes;
    static constexpr int OutBase = ReadoutBase + XBuffers * BufferBytes;
    static_assert(!ReuseFront || (XBase + BufferBytes == PackedCoefBase && XBase + 2 * BufferBytes <= OutputBase));
    static_assert(!ReuseFront ||
                  (GatesBase + kGatesBytes <= PreCvBase &&
                   (GatesBase + kGatesBytes <= Token0FrontCvAddr || Token0FrontCvAddr + BufferBytes <= CollectBase)));
    static constexpr int PreEnd = OutBase + ReadoutBytes;
    static_assert(FrontEnd <= kUbBytes && PreEnd + static_cast<int>(kOcpMxMetaBytes) <= kUbBytes);
    static_assert(K * 2 <= PreCvBase);
    static_assert(HoutBase + K * 2 <= OutBase);
    static_assert(!UseDoubleX ||
                  (XBase + K * 2 >= HoutBase + 4 * D * 2 &&
                   XBase + kPingPongSlots * K * sizeof(uint16_t) <= OutputBase + kWaveOutputBufferBytes));

    MEGA_MHC_ARCH35_DEVICE static uint64_t XBufferBase(int s)
    {
        if constexpr (UseDoubleX) {
            return static_cast<uint64_t>(XBase + s * K * kElemBytes);
        } else {
            return (s == 0) ? static_cast<uint64_t>(XBase) : 0ULL;
        }
    }

    // L1 has two stripes. Keep a compact coefficient/Phi window for half panels when it fits.
    static constexpr int BankBytes = kL1Bytes / 2;
    static constexpr int XPairBytes = 2 * kL1HalfPanelBytes;
    static constexpr int PhiWindow = BankBytes - XPairBytes - kL1FullPanelBytes;
    static constexpr int CoefPitch = kL1CoefBytes + kKb;
    // The two-plane HF32 projection uses 48 BF16 columns per K tile.
    static constexpr int PhiTileBytes = TwoParts ? kTwoPartPhiColumns * Step * sizeof(T) : PhiOutputBytes;
    static constexpr int Phi0Bytes = Sub0Steps * PhiTileBytes;
    static constexpr int Phi1Bytes = Sub1Steps * PhiTileBytes;
    static constexpr int PhiGap = 2 * kL1PhiAlignPad;
    static constexpr bool CompactPhi =
        Use512FrontPrefetch && CoefPitch + Phi0Bytes + PhiGap + Phi1Bytes + kL1PhiAlignPad <= PhiWindow;

    // For a third full Post panel, move X1 to the end of L1 and keep both Phi banks live.
    static constexpr int ThirdBase = BankBytes - kL1HalfPanelBytes;
    static constexpr int LastXBase = kL1Bytes - kL1HalfPanelBytes;
    static constexpr int PhiStart = XPairBytes + kL1FullPanelBytes;
    static constexpr bool MoveX1 = !Use512FrontPrefetch &&
                                   PhiStart + Phi0Bytes + kL1PhiAlignPad + CoefPitch <= ThirdBase &&
                                   BankBytes + PhiStart + Phi1Bytes + kL1PhiAlignPad <= LastXBase;
    static constexpr int BankStride = BankBytes + (!Use512FrontPrefetch && !MoveX1 ? kL1CoefBytes / 2 : 0);
    static constexpr int CoefBase = Use512FrontPrefetch ?
                                        (CompactPhi ? PhiStart + 3 * kL1HalfPanelBytes : PhiStart) :
                                        (MoveX1 ? ThirdBase - CoefPitch : BankBytes - kL1CoefBytes / 2);
    static constexpr int PhiBank0Base = Use512FrontPrefetch ? CoefBase + CoefPitch : PhiStart;
    static constexpr int PhiBank1Base = CompactPhi ? PhiBank0Base + Phi0Bytes + PhiGap : BankStride + PhiStart;
    static constexpr bool CanPrefetchThird = Use512FrontPrefetch || MoveX1;
    static_assert(!DeepFront || CanPrefetchThird);

    MEGA_MHC_ARCH35_DEVICE static uint64_t PhiBankBase(int sub)
    {
        return static_cast<uint64_t>(sub == 0 ? PhiBank0Base : PhiBank1Base);
    }

    MEGA_MHC_ARCH35_DEVICE static int SubSteps(int sub)
    {
        return sub == 0 ? Sub0Steps : Sub1Steps;
    }

    MEGA_MHC_ARCH35_DEVICE static constexpr int XOffset(int s)
    {
        if constexpr (CompactPhi) {
            return s * kL1HalfPanelBytes;
        }
        if constexpr (MoveX1) {
            if (s == 1) {
                return LastXBase;
            }
        }
        return (s % kPingPongSlots) * BankStride + (s / kPingPongSlots) * kL1HalfPanelBytes;
    }

    MEGA_MHC_ARCH35_DEVICE static constexpr uint64_t ResidualBufferBase(int s)
    {
        if constexpr (CompactPhi) {
            return PhiStart + s * kL1HalfPanelBytes;
        }
        if constexpr (Use512FrontPrefetch) {
            return XPairBytes + (s % kPingPongSlots) * BankStride + (s / kPingPongSlots) * kL1HalfPanelBytes;
        }
        if constexpr (MoveX1) {
            if (s == kThirdResidualBufIdx) {
                return ThirdBase;
            }
        }
        return XPairBytes + s * BankStride;
    }

    // Post and Pre can overlap across waves. Test all concurrently addressable slots, including the extra prefetch.
    static constexpr bool FitsL1()
    {
        constexpr int panels = CanPrefetchThird ? 3 : 2;
        constexpr int fixedRegions = 3;
        constexpr int count = PreBuffers + panels + fixedRegions;
        constexpr int panelBytes = Use512FrontPrefetch ? kL1HalfPanelBytes : kL1FullPanelBytes;
        uint64_t begin[count] = {CoefBase, PhiBank0Base, PhiBank1Base};
        uint64_t size[count] = {kL1CoefBytes, Phi0Bytes + kL1PhiAlignPad, Phi1Bytes + kL1PhiAlignPad};
        for (int i = 0; i < PreBuffers; ++i) {
            begin[fixedRegions + i] = XOffset(i);
            size[fixedRegions + i] = kL1HalfPanelBytes;
        }
        for (int i = 0; i < panels; ++i) {
            begin[fixedRegions + PreBuffers + i] = ResidualBufferBase(i);
            size[fixedRegions + PreBuffers + i] = panelBytes;
        }
        for (int i = 0; i < count; ++i) {
            if (begin[i] + size[i] > kL1Bytes) {
                return false;
            }
            for (int j = 0; j < i; ++j) {
                if (begin[i] < begin[j] + size[j] && begin[j] < begin[i] + size[i]) {
                    return false;
                }
            }
        }
        return true;
    }
    static_assert(FitsL1(), "overlapping or out-of-range Post/Pre L1 slots");
};

// Post reserves a suffix of L1 for phi. The standalone readout owns the whole L1.
template <int Width, int Bytes = PipelineLimits::L1Bytes>
struct FrontRing {
    static constexpr int D = Width;
    static constexpr int FrontTiles = D / 512;
    static constexpr bool Use512FrontPrefetch = FrontTiles % 2 != 0;
    static constexpr int FrontPanelBytes = Use512FrontPrefetch ? 32 * 1024 : 64 * 1024;
    static constexpr int FrontCoeffBytes = Fused256Policy::PackedCoeffBytes;
    static constexpr int Capacity = (Bytes - FrontCoeffBytes) / FrontPanelBytes;
    static constexpr int FrontRingCount = Capacity < kLocalHardEventCount ? Capacity : kLocalHardEventCount;
    static constexpr int FrontRingCoefBase = FrontRingCount * FrontPanelBytes;
    static_assert(D % 512 == 0 && FrontRingCount > 0);
};

template <typename Layout>
struct ResidentMidOffsets {
    MEGA_MHC_ARCH35_DEVICE static uint64_t FrontInputBase(int bufIdx)
    {
        return Layout::HoutBase + bufIdx * Layout::FrontHoutBufferBytes;
    }

    MEGA_MHC_ARCH35_DEVICE static uint64_t FrontStatsBase(int64_t wave)
    {
        return Layout::FrontMidStatsBase + wave * Layout::MidStatsStride * sizeof(float);
    }

    MEGA_MHC_ARCH35_DEVICE static uint64_t OutputRowBase(int bufIdx)
    {
        return Layout::SeparatedOutBase + bufIdx * Layout::D * sizeof(T);
    }

    MEGA_MHC_ARCH35_DEVICE static uint64_t XBufferBase(int s)
    {
        return static_cast<uint64_t>(Layout::HoutBase + s * Layout::K * sizeof(T));
    }
};

// With ResidentMid, Front and Pre run in separate windows and reuse L1.
template <int D_, bool TwoParts_ = false, bool Compact = TwoParts_ || !Fused256Policy::FitsResidentMid(D_)>
struct ResidentMidLayout : ResidentMidOffsets<ResidentMidLayout<D_, TwoParts_, Compact>> {
    static_assert(!TwoParts_ && !Compact, "Two-part projection requires compact Mid storage");
    static constexpr bool CompactMid = false;
    static constexpr bool kMidHalfRing = false;
    static constexpr bool TwoParts = false;
    static constexpr int D = D_;
    static constexpr int K = 4 * D;
    static constexpr int FrontTiles = D / 512;
    static constexpr int Steps = D / 512;
    static constexpr int KPerSplit = Steps * Step;
    static constexpr bool UseDoubleX = true;
    static constexpr int MidStatsStride = 8; // One DMA-aligned FP32 block per wave.
    static constexpr int MidStatsBytes = Fused256Policy::MidStatsBytes;
    static constexpr int MidStatsCapacity = MidStatsBytes / (MidStatsStride * sizeof(float));
    static constexpr int PhiColumns = N;
    static constexpr int PackedPhiBytes = Steps * PhiColumns * Step * sizeof(T);
    static constexpr int PanelBytes = 128 * Step * sizeof(T);
    static constexpr int FrontL1Bytes = (PipelineLimits::L1Bytes - PackedPhiBytes) / PanelBytes * PanelBytes;
    using Ring = FrontRing<D, FrontL1Bytes>;
    static constexpr int FrontRingCount = Ring::FrontRingCount;
    static constexpr int FrontRingCoefBase = Ring::FrontRingCoefBase;

    static_assert(Fused256Policy::CompiledWidths::Contains(D));
    static_assert(K == Splits * KPerSplit);

    // Persistent UB layout (248 KB total).
    static constexpr int FrontCvPitch = 16640;
    static constexpr int PreCvBase = 4 * FrontCvPitch;
    static constexpr int PreCvBytes = 24576;
    static constexpr int Gamma0Base = PreCvBase + PreCvBytes;
    static constexpr int Gamma1Base = Gamma0Base + D * 4;
    // ResidentMid reuses the first weight bank for Mid. Front loads gamma0 into bank 1.
    static constexpr int FrontGammaBase = Gamma1Base;
    static constexpr int AffBase = Gamma1Base + D * 4;
    static constexpr int RawBase = AffBase + 512;
    static constexpr int PackBase = RawBase + 1024;
    static constexpr int WorkBase = PackBase + 1536;

    // Front phase UB layout.
    static constexpr int HoutBase = WorkBase;
    static constexpr int PackedCoefBase = HoutBase + 4 * D * 2;
    static constexpr int OutputBase = PackedCoefBase + 40960;
    static constexpr int OutputBufferBytes = Fused256Policy::WaveOutputBufferBytes;
    static constexpr int FrontEnd = OutputBase + 2 * OutputBufferBytes;
    // For separated Front, gamma[0:2] stays resident across the phase boundary.
    static constexpr int kGammaPairHeads = 2;
    static constexpr int SeparatedPreCvBase = 0;
    static constexpr int SeparatedGamma23Base = SeparatedPreCvBase + PreCvBytes;
    static constexpr int SeparatedGamma01Base = PreCvBase;
    static constexpr int SeparatedGamma1Base = SeparatedGamma01Base + kGammaPairHeads * D * sizeof(float);
    // Put the inverses above both phase footprints so Mid can use them in place.
    static constexpr int FrontPackedCoefBase = Fused256Policy::UbBytes - Fused256Policy::PackedCoeffBytes;
    static constexpr int FrontMidStatsBase = FrontPackedCoefBase - MidStatsBytes;
    static constexpr int FrontHoutBufferBytes = 4 * D * sizeof(T);
    static_assert(HoutBase + 2 * FrontHoutBufferBytes <= OutputBase);
    static_assert(SeparatedGamma01Base + kGammaPairHeads * D * sizeof(float) <= Gamma1Base &&
                  SeparatedGamma23Base + kGammaPairHeads * D * sizeof(float) <= SeparatedGamma01Base &&
                  SeparatedGamma1Base + D * sizeof(float) <= AffBase);

    // Pre phase UB layout.
    static constexpr int CollectBase = WorkBase;
    static constexpr int GatesBase = CollectBase + 8192;
    static constexpr int XBase = GatesBase + 1024;
    static constexpr int XBuffers = 2;
    static constexpr int OutBase = XBase + XBuffers * K * 2;
    static constexpr int PreEnd = OutBase + 2 * D * 2;
    static constexpr int SeparatedCollectBytes = 8192;
    static constexpr int SeparatedOutBase = HoutBase + 2 * K * sizeof(T);
    static constexpr int SeparatedCollectBase = SeparatedOutBase + 2 * D * sizeof(T);
    static constexpr int SeparatedQuantBase = SeparatedCollectBase;
    static constexpr int SeparatedGatesBase = FrontMidStatsBase - 1024;
    static_assert(SeparatedCollectBase + SeparatedCollectBytes <= SeparatedGatesBase);
    static_assert(SeparatedQuantBase + static_cast<int>(kOcpMxMetaBytes) <= SeparatedGatesBase);
    static constexpr bool kPersistGamma01AcrossWindows = true;
    static constexpr bool kPersistGamma1AcrossWindows = false;
    static constexpr bool kReloadGamma1AfterMid = false;
    static constexpr bool kPairBatchMid = false;
    static constexpr uint32_t kReloadGamma01Bytes = 0U;
    static constexpr uint32_t kReloadGamma23Bytes = 0U;

    static_assert(SeparatedGatesBase + 1024 <= FrontMidStatsBase);
    static_assert(Fused256Policy::FitsResidentMid(D, false));
    static_assert(Fused256Policy::ResidentMidUbBytes(D, false) == (FrontEnd > PreEnd ? FrontEnd : PreEnd) +
                                                                      Fused256Policy::MidStatsBytes +
                                                                      Fused256Policy::PackedCoeffBytes);
    static_assert(FrontEnd <= FrontMidStatsBase && PreEnd <= FrontMidStatsBase);
    static_assert(K * 2 <= PreCvBase);
    static_assert(XBase + K * 2 >= HoutBase + 4 * D * 2 && XBase + 2 * K * 2 <= OutputBase + OutputBufferBytes);
};

template <int D_, bool TwoParts_>
struct ResidentMidLayout<D_, TwoParts_, true> : ResidentMidOffsets<ResidentMidLayout<D_, TwoParts_, true>> {
    static constexpr bool CompactMid = true;
    static constexpr bool TwoParts = TwoParts_;
    static constexpr int D = D_;
    static constexpr int K = 4 * D;
    static constexpr int FrontTiles = D / 512;
    static constexpr int Steps = D / 512;
    static constexpr int KPerSplit = Steps * Step;
    static constexpr bool UseDoubleX = true;
    static constexpr int MidStatsStride = 8; // One DMA-aligned FP32 block per wave.
    static constexpr int MidStatsBytes = Fused256Policy::MidStatsBytes;
    static constexpr int MidStatsCapacity = MidStatsBytes / (MidStatsStride * sizeof(float));
    static constexpr int PhiColumns = TwoParts ? 48 : N;
    static constexpr int PackedPhiBytes = Steps * PhiColumns * Step * sizeof(T);
    static constexpr int PanelBytes = 128 * Step * sizeof(T);
    static constexpr int FrontL1Bytes = PipelineLimits::L1Bytes - PackedPhiBytes;
    using Ring = FrontRing<D, FrontL1Bytes>;
    static constexpr int FrontRingCount = Ring::FrontRingCount;
    static constexpr int FrontRingCoefBase = Ring::FrontRingCoefBase;

    static_assert(Fused256Policy::CompiledWidths::Contains(D));
    static_assert(K == Splits * KPerSplit);
    static_assert(FrontRingCount >= (TwoParts ? 5 : 3));

    // Top persistent UB metadata (6 KiB in [247808 .. 253952)).
    static constexpr int FrontPackedCoefBase = Fused256Policy::UbBytes - Fused256Policy::PackedCoeffBytes;
    static constexpr int FrontMidStatsBase = FrontPackedCoefBase - MidStatsBytes;
    static constexpr int PackBase = FrontMidStatsBase - 512;
    static constexpr int RawBase = PackBase - 1024;
    static constexpr int AffBase = RawBase - 512;

    // Shared double-buffered Front Hout and Mid/Pre X2 region ([247808 - 16*D .. 247808)).
    static constexpr int FrontHoutBufferBytes = 4 * D * static_cast<int>(sizeof(T));
    static constexpr int HoutBase = AffBase - 2 * FrontHoutBufferBytes;
    static constexpr int XBase = HoutBase;
    static constexpr int XBuffers = 2;

    // Phase A (Front) UB layout inside [0 .. HoutBase).
    static constexpr int FrontCvPitch = 16640;
    static constexpr int FrontGammaBase = 4 * FrontCvPitch;
    static constexpr int OutputBufferBytes = Fused256Policy::WaveOutputBufferBytes;
    static constexpr int OutputBase = FrontGammaBase + D * static_cast<int>(sizeof(float));
    static constexpr int FrontEnd = OutputBase + 2 * OutputBufferBytes;
    static_assert(FrontEnd <= HoutBase);

    // Phase B (Mid + Pre) UB layout inside [0 .. HoutBase).
    static constexpr int kGammaPairHeads = 2;
    static constexpr int kGammaPairBytes = kGammaPairHeads * D * static_cast<int>(sizeof(float));
    static constexpr int SeparatedPreCvBase = 0;
    static constexpr int PreCvBytes = TwoParts ? 16384 : 24576;
    static constexpr int SeparatedCollectBytes = 9216;
    static constexpr bool kPersistGamma01AcrossWindows = (D <= 5120);
    static constexpr bool kPersistGamma1AcrossWindows = (D == 6144);
    static constexpr bool kReloadGamma1AfterMid = (D == 7168);
    static constexpr bool kPairBatchMid = (D >= 6144);

    static constexpr int SeparatedGamma23Base = PreCvBytes;
    static constexpr int SeparatedGatesBase =
        (D <= 5120) ? (PreCvBytes + kGammaPairBytes + 2 * D * static_cast<int>(sizeof(float)) + SeparatedCollectBytes) :
                      (HoutBase - 1024);
    static constexpr int SeparatedGamma1Base =
        (D <= 5120) ? (SeparatedGamma23Base + kGammaPairBytes) :
                      ((D == 6144) ? (SeparatedGatesBase - D * static_cast<int>(sizeof(float))) :
                                     (PreCvBytes + 2 * D * static_cast<int>(sizeof(T))));
    // All Mid stores precede readout when only three half rows fit. Reclaim gamma01 for quantization.
    static constexpr bool kMidHalfRing = PreCvBytes + 2 * kGammaPairBytes > SeparatedGatesBase;
    static constexpr int SeparatedGamma01Base =
        kMidHalfRing ?
            (SeparatedGamma23Base + kGammaPairBytes) :
            ((D <= 5120) ?
                 (HoutBase - kGammaPairBytes) :
                 ((D == 6144) ? (SeparatedGamma1Base - kGammaPairBytes) : (SeparatedGatesBase - kGammaPairBytes)));
    static constexpr int SeparatedOutBase =
        (D <= 5120) ? (SeparatedGamma1Base + D * static_cast<int>(sizeof(float))) : PreCvBytes;
    static constexpr int SeparatedCollectBase =
        (D <= 6144) ? (SeparatedOutBase + 2 * D * static_cast<int>(sizeof(T))) : SeparatedOutBase;
    static constexpr int SeparatedQuantBase = kMidHalfRing ?
                                                  (SeparatedGamma23Base + kGammaPairBytes) :
                                                  ((D <= 6144) ? SeparatedCollectBase : SeparatedGamma01Base);

    // For D == 7168 without half-ring Mid, OCP MXFP8 metadata borrows kOcpMxMetaBytes from SeparatedGamma01Base.
    static constexpr uint32_t kReloadGamma01Bytes = (D == 7168 && !kMidHalfRing) ? kOcpMxMetaBytes : 0U;
    static constexpr uint32_t kReloadGamma23Bytes =
        (D <= 5120) ?
            0U :
            ((D == 6144) ? static_cast<uint32_t>(2 * D * static_cast<int>(sizeof(T)) + SeparatedCollectBytes) :
                           static_cast<uint32_t>(kGammaPairBytes));

    static_assert(!kPersistGamma01AcrossWindows || SeparatedGamma01Base >= FrontEnd);
    static_assert(!kPersistGamma1AcrossWindows || SeparatedGamma1Base >= FrontEnd);
    static_assert(SeparatedGamma23Base + kGammaPairBytes <= SeparatedGamma01Base);
    static_assert(SeparatedGatesBase + 1024 <= HoutBase);
    static_assert((D <= 5120) ? (SeparatedGatesBase + 1024 <= SeparatedGamma01Base) : true);
    static_assert((D == 6144) ? (SeparatedCollectBase + SeparatedCollectBytes <= SeparatedGamma01Base) : true);
    static_assert((D == 7168) ? (SeparatedGamma1Base + D * static_cast<int>(sizeof(float)) <= SeparatedGamma01Base) :
                                true);
    static_assert(SeparatedQuantBase + static_cast<int>(kOcpMxMetaBytes) <= SeparatedGatesBase);
    static constexpr int MidHalfRingBytes = 3 * FrontHoutBufferBytes / 2;
    static_assert(!kMidHalfRing || (!TwoParts && kPairBatchMid && kReloadGamma1AfterMid &&
                                    SeparatedGamma01Base + kGammaPairBytes <= AffBase - MidHalfRingBytes &&
                                    SeparatedQuantBase + SeparatedCollectBytes <= SeparatedGatesBase));
    static_assert(TwoParts ? Fused256Policy::FitsResidentMid(D, true) : Fused256Policy::FitsThreePlaneResident(D));
};

template <int D, bool Hf32 = false>
struct PreL1Layout : ResidentMidLayout<D, Hf32> {
    using Base = ResidentMidLayout<D, Hf32>;
    static constexpr bool TwoParts = Hf32;
    static constexpr int PanelElements = 128 * Step;
    static constexpr int PaddedPhiElements = Base::PhiColumns * Step;
    static constexpr int PackedPhiBytes = Base::PackedPhiBytes;
    static constexpr int MaxPrefetch = 6;
    static constexpr bool FitsMaxPrefetch =
        PackedPhiBytes + MaxPrefetch * PanelElements * sizeof(T) <= PipelineLimits::L1Bytes;
    static constexpr int PreBuffers = FitsMaxPrefetch && Base::Steps >= MaxPrefetch ? MaxPrefetch : 4;
    static constexpr int XBufferEventBase = 0;

    MEGA_MHC_ARCH35_DEVICE static int XOffset(int bufIdx)
    {
        return bufIdx * PanelElements * sizeof(T);
    }
    // Post and X reuse low L1. The packed phi survives window boundaries.
    static constexpr int PackedPhiBase = Base::FrontL1Bytes / sizeof(T);
    static_assert(PackedPhiBase >= PreBuffers * PanelElements);
    static_assert(Base::FrontRingCount > 0);
    static_assert(PackedPhiBase * sizeof(T) >= Base::FrontRingCoefBase + Fused256Policy::PackedCoeffBytes);
    static_assert(PackedPhiBase * sizeof(T) + PackedPhiBytes <= PipelineLimits::L1Bytes);
    static_assert(XBufferEventBase + PreBuffers <= kLocalHardEventCount && PreBuffers <= Base::Steps);
};

template <typename E>
MEGA_MHC_ARCH35_DEVICE auto UbAt(uint64_t byteOffset)
{
    return reinterpret_cast<__ubuf__ E*>(byteOffset);
}

template <int D>
struct MidLayout {
    using L = Layout<D, false, true>;
    static constexpr int GammaBase = 1024;
    static constexpr int GammaBytes = D * sizeof(float);
    static constexpr int Gamma23Base = L::WorkBase;
    static constexpr int Heads = L::MidStreamHeads;
    static constexpr int UnitBytes = Heads * D * sizeof(T);
    static constexpr int TileBase = Gamma23Base + 2 * GammaBytes;
    static_assert(!L::CanRetainAllMid || GammaBase + 4 * GammaBytes <= L::PreCvBase);
    static_assert(!L::CanRetainPost || GammaBase + 3 * GammaBytes <= L::PreCvBase);
    static_assert(!L::CanRetainPost || L::OutBase + GammaBytes <= L::PreEnd);
    static_assert(L::CanRetainPost || GammaBase + 2 * GammaBytes <= L::PreCvBase);
    static_assert(L::CanRetainPost || TileBase + 2 * UnitBytes <= L::kUbBytes);
    static_assert(4 % Heads == 0 && Heads <= 2);

    MEGA_MHC_ARCH35_DEVICE static uint64_t Unit(int bufIdx)
    {
        return TileBase + bufIdx * UnitBytes;
    }

    MEGA_MHC_ARCH35_DEVICE static uint64_t Token(bool retained, int t)
    {
        if (!retained) {
            return L::XBase + t % kPingPongSlots * L::K * sizeof(T);
        }
        if (t == 0) {
            return L::RetainedPostBase;
        }
        if (t == 1) {
            return L::HoutBase;
        }
        return L::XBase + (t == kPingPongSlots ? L::K * sizeof(T) : 0);
    }
};

template <int D>
MEGA_MHC_ARCH35_DEVICE auto PreCv()
{
    return reinterpret_cast<__ubuf__ float*>(uint64_t(Layout<D>::PreCvBase));
}

template <int D>
MEGA_MHC_ARCH35_DEVICE auto RawUb()
{
    return reinterpret_cast<__ubuf__ float*>(uint64_t(Layout<D>::RawBase));
}

template <typename L>
MEGA_MHC_ARCH35_DEVICE auto RawUbFrom()
{
    return reinterpret_cast<__ubuf__ float*>(uint64_t(L::RawBase));
}

template <int D>
MEGA_MHC_ARCH35_DEVICE auto FrontCv(int bufIdx)
{
    static_assert(2 * Layout<D>::kFrontCvHalfBytes + 256 <= Layout<D>::PreCvBase);
    return reinterpret_cast<__ubuf__ float*>(uint64_t(bufIdx * Layout<D>::kFrontCvBufferPitch));
}

template <int D>
MEGA_MHC_ARCH35_DEVICE auto PhiOnlineInput(int bufIdx)
{
    return reinterpret_cast<__ubuf__ OnlinePhiT*>(uint64_t(Layout<D>::PhiInputBase + bufIdx * PhiInputBytes));
}

template <int D>
MEGA_MHC_ARCH35_DEVICE auto PhiPackedInput(int plane)
{
    return reinterpret_cast<__ubuf__ T*>(uint64_t(Layout<D>::PhiInputBase + plane * PhiPackedPlaneBytes));
}

template <int D>
MEGA_MHC_ARCH35_DEVICE auto PhiPackOutput(int bufIdx)
{
    return reinterpret_cast<__ubuf__ T*>(uint64_t(Layout<D>::PhiOutputBase + bufIdx * PhiOutputPitch));
}

template <int D, bool TwoParts = false>
MEGA_MHC_ARCH35_DEVICE auto ResidentPreCv()
{
    return reinterpret_cast<__ubuf__ float*>(uint64_t(ResidentMidLayout<D, TwoParts>::SeparatedPreCvBase));
}

template <int D, bool TwoParts = false>
MEGA_MHC_ARCH35_DEVICE auto ResidentPhiL1(int localStep)
{
    using L = PreL1Layout<D, TwoParts>;
    return reinterpret_cast<__cbuf__ T*>(uint64_t(L::PackedPhiBase + localStep * L::PaddedPhiElements) * sizeof(T));
}

template <int D, bool TwoParts = false>
MEGA_MHC_ARCH35_DEVICE auto PhiL1(int localStep)
{
    using L = Layout<D, false, false, TwoParts>;
    if (localStep < L::Sub0Steps) {
        return reinterpret_cast<__cbuf__ T*>(L::PhiBankBase(0) + uint64_t(localStep) * L::PhiTileBytes);
    }
    return reinterpret_cast<__cbuf__ T*>(L::PhiBankBase(1) + uint64_t(localStep - L::Sub0Steps) * L::PhiTileBytes);
}

template <typename L>
MEGA_MHC_ARCH35_DEVICE auto XPanel(int xBufIdx)
{
    return reinterpret_cast<__cbuf__ T*>(static_cast<uint64_t>(L::XOffset(xBufIdx)));
}

// L0A has two 128 x 128 slots. L0B keeps the Phi panel below the Gram panel.
constexpr int kPrePanelBytes = 16 * Step * sizeof(T);
constexpr int kPreBufferBytes = 8 * kPrePanelBytes;
static_assert(2 * kPreBufferBytes <= PipelineLimits::L0ABytes);
static_assert(2 * kPreBufferBytes <= PipelineLimits::L0BBytes);
constexpr int kFrontL0BBytes = 32 * 512 * sizeof(T);
constexpr int kFrontL0CBytes = 16 * 1024 * sizeof(float);
static_assert(2 * kFrontL0BBytes <= PipelineLimits::L0BBytes);
static_assert(128 * CCols * sizeof(float) <= kFrontL0CBytes);

MEGA_MHC_ARCH35_DEVICE auto PreC()
{
    return reinterpret_cast<__cc__ float*>(uint64_t(0));
}

MEGA_MHC_ARCH35_DEVICE auto PreA(int bufIdx, int panel)
{
    return reinterpret_cast<__ca__ T*>(uint64_t(bufIdx * kPreBufferBytes + panel * kPrePanelBytes));
}

MEGA_MHC_ARCH35_DEVICE auto PhiL0B()
{
    return reinterpret_cast<__cb__ T*>(uint64_t(0));
}

MEGA_MHC_ARCH35_DEVICE auto ResidentGram(int panel)
{
    return reinterpret_cast<__cb__ T*>(uint64_t(kPreBufferBytes + panel * kPrePanelBytes));
}

MEGA_MHC_ARCH35_DEVICE auto FrontB(int bufIdx)
{
    return reinterpret_cast<__cb__ T*>(uint64_t(bufIdx * kFrontL0BBytes));
}

MEGA_MHC_ARCH35_DEVICE auto FrontC(int bufIdx)
{
    return reinterpret_cast<__cc__ float*>(uint64_t((2 * bufIdx + 1) * kFrontL0CBytes));
}

template <int Sub>
MEGA_MHC_ARCH35_DEVICE auto DiagonalC(int bufIdx)
{
    return FrontC(bufIdx) + Sub * 16 * 512;
}

template <int Sub>
MEGA_MHC_ARCH35_DEVICE auto DiagonalA(int part)
{
    return reinterpret_cast<__ca__ T*>(uint64_t(part * 1024 + Sub * 512));
}

} // namespace MegaMhc::Schedule::Fused256

#endif // OPS_TRANSFORMER_MHC_MEGA_MHC_ARCH35_FUSED256_LAYOUT_H
