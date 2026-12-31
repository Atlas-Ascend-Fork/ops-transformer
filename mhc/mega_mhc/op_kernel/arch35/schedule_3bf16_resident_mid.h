/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef OPS_TRANSFORMER_MHC_MEGA_MHC_ARCH35_SCHEDULE_3BF16_RESIDENT_MID_H
#define OPS_TRANSFORMER_MHC_MEGA_MHC_ARCH35_SCHEDULE_3BF16_RESIDENT_MID_H

#include "mega_mhc_common.h"
#include "mega_mhc_tiling_key.h"
#include "schedule_3bf16_common.h"

namespace MegaMhc::Schedule::Fused256 {

template <int D, bool TwoParts>
MEGA_MHC_ARCH35_DEVICE void ResidentPreCubePhase(__gm__ T* x, int wave, int waves, int firstBufIdx,
                                                 const CubeCoreIds& ids, int64_t totalRows)
{
    using L = PreL1Layout<D, TwoParts>;
    PreLoadA<L>(firstBufIdx, firstBufIdx & 1);
    PrefetchPhi<D, true, TwoParts>(0);
    auto prepareB = [&](int j) __aicore__ {
        if (j + 1 < L::Steps) {
            PrefetchPhi<D, true, TwoParts>(j + 1);
        }
    };
    ProjectWave<L, true>(x, wave, waves, firstBufIdx, ids, totalRows, prepareB);
}

/** Stream Post before releasing the L1 residual ring to the Pre projection and Gram. */
template <int D, bool TwoParts, bool OnlinePhi>
__attribute__((noinline)) __aicore__ void RunResidentCube(__gm__ T* residual, __gm__ T* x2Out, __gm__ T* phi,
                                                          int64_t totalRows, bool firstWindow)
{
    using L = ResidentMidLayout<D, TwoParts>;
    using PreL1 = PreL1Layout<D, TwoParts>;
    const int waves = static_cast<int>((totalRows + WaveTokens - 1) / WaveTokens);
    const auto ids = CubeAssignment<L>();
    RunFrontRing<typename L::Ring, false>(residual, waves, ids, totalRows);
    if (firstWindow) {
        if constexpr (OnlinePhi) {
            (void)phi;
            CubeWait<PIPE_MTE1>(CvEvent::PhiReady);
        } else {
            LoadPackedPhiFromGm<D, TwoParts>(phi, ids.xKBase);
        }
    }
    for (int s = 0; s < PreL1::PreBuffers; ++s) {
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(PreL1::XBufferEventBase + s);
    }
    OpenPreOperands(true);

    int waveXBufIdx = 0;
    for (int w = 0; w < waves; ++w) {
        if (w == 0) {
            CubeWait<PIPE_MTE2>(CvEvent::X2PublishedBase + (w & 3));
            for (int step = 0; step < PreL1::PreBuffers; ++step) {
                const int bufIdx = (waveXBufIdx + step) % PreL1::PreBuffers;
                PrefetchX<PreL1Layout<D, TwoParts>, true, false>(x2Out, w, step, bufIdx, ids, totalRows);
            }
        }
        ResidentPreCubePhase<D, TwoParts>(x2Out, w, waves, waveXBufIdx, ids, totalRows);
        waveXBufIdx = (waveXBufIdx + L::Steps) % PreL1::PreBuffers;
    }

    DrainPreOperands(true);
    for (int bufIdx = 0; bufIdx < PreL1::PreBuffers; ++bufIdx) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(PreL1::XBufferEventBase + bufIdx);
    }
    for (int s = 0; s < 2; ++s) {
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(s);
    }
    AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(5);
    for (int s = 0; s < 2; ++s) {
        CubeWait<PIPE_FIX>(CvEvent::FrontBase + s);
    }
    CubeWait<PIPE_FIX>(CvEvent::Pre);
}

template <int D, bool TwoParts>
MEGA_MHC_ARCH35_DEVICE void PackResidentPhiToL1(PhiSource fn)
{
    using L = PreL1Layout<D, TwoParts>;
    constexpr int kInputBuffers = 2;
    constexpr int kOutputBuffers = 2;
    constexpr int kFirstSubSteps = (L::Steps + 1) / 2;
    constexpr int kInputBytes = 24 * Step * static_cast<int>(sizeof(float));
    constexpr int kOutputBytes = L::PaddedPhiElements * static_cast<int>(sizeof(T));
    constexpr int kOutputPitch = kOutputBytes + 256;
    constexpr int kInputBase = 33024;
    // Wave 0 only owns Hout slot 0. The next slot can stage two 80-column panels on the compact layout.
    constexpr int kOutputBase = TwoParts ? L::OutputBase :
                                           (L::CompactMid ? (L::HoutBase + L::FrontHoutBufferBytes) :
                                                            (kInputBase + kInputBuffers * kInputBytes + 256));
    constexpr int kBurstBlocks = kOutputBytes / 32;

    static_assert(L::PhiColumns == (TwoParts ? 48 : 80));
    static_assert(L::Steps / 2 >= kInputBuffers);
    static_assert(kInputBase >= 32768 && kInputBase + kInputBuffers * kInputBytes <= L::FrontGammaBase);
    constexpr int kEnd = kOutputBase + kOutputBuffers * kOutputPitch;
    static_assert(TwoParts ?
                      (kEnd <= L::HoutBase && (!L::kPersistGamma1AcrossWindows || kEnd <= L::SeparatedGamma1Base)) :
                      (L::CompactMid ? kEnd <= L::AffBase : kEnd <= L::FrontGammaBase));

    const int sub = AscendC::GetSubBlockIdx();
    const int split = MixBlockIdx() & 15;
    const int firstStep = sub == 0 ? 0 : kFirstSubSteps;
    const int subSteps = sub == 0 ? kFirstSubSteps : L::Steps - kFirstSubSteps;
    const int kBase = split * L::KPerSplit + firstStep * Step;
    auto* phiOnline = reinterpret_cast<__gm__ OnlinePhiT*>(fn.data);

    auto prefetchPhi = [&](int tile) __aicore__ {
        const int inPingPongIdx = tile & 1;
        auto* input = UbAt<OnlinePhiT>(kInputBase + inPingPongIdx * kInputBytes);
        CopyGmToUb(input, phiOnline + kBase + tile * Step, 24U, static_cast<uint32_t>(Step * sizeof(OnlinePhiT)),
                   static_cast<int64_t>((L::K - Step) * sizeof(OnlinePhiT)), 0);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(inPingPongIdx);
    };

    for (int bufIdx = 0; bufIdx < kOutputBuffers; ++bufIdx) {
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(bufIdx);
    }
    for (int tile = 0; tile < kInputBuffers; ++tile) {
        prefetchPhi(tile);
    }

    for (int tile = 0; tile < subSteps; ++tile) {
        const int inPingPongIdx = tile & 1;
        const int outPingPongIdx = tile & 1;
        const int localStep = firstStep + tile;
        auto* input = UbAt<OnlinePhiT>(kInputBase + inPingPongIdx * kInputBytes);
        auto* packed = UbAt<T>(kOutputBase + outPingPongIdx * kOutputPitch);

        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(inPingPongIdx);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(outPingPongIdx);
        Compute::Fused256::PackProjectionPhi<TwoParts, true>(input, packed);

        if (tile + kInputBuffers < subSteps) {
            FenceId<AscendC::HardEvent::V_MTE2>(inPingPongIdx);
            prefetchPhi(tile + kInputBuffers);
        }

        FenceId<AscendC::HardEvent::V_MTE3>(outPingPongIdx);
        CopyUbToL1(reinterpret_cast<__cbuf__ uint16_t*>(ResidentPhiL1<D, TwoParts>(localStep)),
                   reinterpret_cast<__ubuf__ uint16_t*>(packed), uint16_t(1), static_cast<uint16_t>(kBurstBlocks),
                   uint16_t(0), uint16_t(0));
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(outPingPongIdx);
    }

    AscendC::CrossCoreSetFlag<Kernel::kPairSyncMode, PIPE_MTE3>(static_cast<uint16_t>(CvEvent::PhiReady));
    for (int bufIdx = 0; bufIdx < kOutputBuffers; ++bufIdx) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(bufIdx);
    }
    Fence<AscendC::HardEvent::MTE3_MTE2, 0>();
}

template <int D, bool TwoParts>
MEGA_MHC_ARCH35_DEVICE void PrimeWave0AndPackResidentPhiToL1(__gm__ T* h, __gm__ float* post, __gm__ float* res,
                                                             __gm__ float* gamma0, __gm__ float* affine,
                                                             __gm__ float* bias, __gm__ float* gamma1, PhiSource fn,
                                                             int64_t firstWindowRows)
{
    using L = ResidentMidLayout<D, TwoParts>;
    const int mixId = MixBlockIdx();
    const int sub = AscendC::GetSubBlockIdx();
    const int tokOff = mixId * 8 + sub * 4;
    const int valid = ClampValid4(tokOff, firstWindowRows);
    auto* raw = RawUbFrom<L>();
    auto* packed = UbAt<T>(L::FrontPackedCoefBase);

    AscendC::CrossCoreSetFlag<Kernel::kPairSyncMode, PIPE_V>(static_cast<uint16_t>(CvEvent::FrontBase));
    PrefetchCoef(raw, post, res, tokOff, valid, 2);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(2);
    Compute::Fused256::PackFrontCoefficients<false>(raw, packed, Fused256Policy::ReadoutRows);
    FenceId<AscendC::HardEvent::V_MTE3>(4);
    AscendC::CrossCoreWaitFlag<Kernel::kPairSyncMode, PIPE_MTE3>(static_cast<uint16_t>(CvEvent::CoefFree));
    StorePostCoefficients(packed, L::FrontRingCoefBase, sub);
    AscendC::CrossCoreSetFlag<Kernel::kPairSyncMode, PIPE_MTE3>(static_cast<uint16_t>(CvEvent::CoefReady));
    FenceId<AscendC::HardEvent::MTE3_V>(4);

    const FrontAsyncInitArgs frontParams{gamma0, affine, bias};
    LoadFrontParams<L>(frontParams, true);
    if constexpr (L::kPersistGamma1AcrossWindows) {
        LoadGamma<D>(UbAt<float>(L::SeparatedGamma1Base), gamma1);
    } else {
        (void)gamma1;
    }
    LoadHout<D>(h, tokOff, valid, false, L::HoutBase);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(6);

    PackResidentPhiToL1<D, TwoParts>(fn);
}

template <int D, bool TwoParts, bool ThreePhase>
__attribute__((noinline)) __aicore__ void ResidentFrontVectorPhase(const FrontSources& front, __gm__ T* x2Full,
                                                                   int64_t wave, int64_t waves, int64_t totalRows,
                                                                   bool hasRms0, bool prepared,
                                                                   const VectorCoreIds& ids, float normEps,
                                                                   __gm__ float* gamma1, __gm__ float* gamma2,
                                                                   bool wave0Primed = false)
{
    using L = ResidentMidLayout<D, TwoParts>;
    const int64_t first = wave * WaveTokens + ids.tokOff;
    const int valid = ClampValid4(first, totalRows);
    auto* raw = RawUbFrom<L>();
    auto* packed = UbAt<T>(L::FrontPackedCoefBase);
    const auto inputBufIdx = wave & 1;
    auto* input = UbAt<T>(L::FrontInputBase(inputBufIdx));
    auto* midSums = UbAt<float>(L::PackBase);
    auto* rstdOut = UbAt<float>(L::FrontStatsBase(wave));
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
    if (!wave0Primed) {
        if (!prepared) {
            PrefetchCoef(raw, front.post, front.res, first, valid, 2);
            if (wave == 0) {
                PrefetchHout<D>(front.x, first, valid, false, L::HoutBase);
            }
        }
        PublishPostCoefficients(raw, packed, L::FrontRingCoefBase, ids.sub, prepared);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
    }
    PrepareRms0<D, TwoParts>(input, raw, hasRms0, normEps);
    if (wave == 0) {
        for (int s = 0; s < 2; ++s) {
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(s);
        }
    }
    for (int col = 0; col < L::FrontTiles; ++col) {
        if (!ThreePhase && !L::kMidHalfRing && wave + 1 == waves && (wave & 1) != 0 && col == 0) {
            Fence<AscendC::HardEvent::MTE3_MTE2, 1>();
            const int64_t midFirst = ids.tokOff;
            LoadX2<D>(x2Full, midFirst, L::XBufferBase(0));
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(4);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(2);
        }
        if (col == L::FrontTiles / 2 && wave + 1 < waves) {
            const int64_t next = first + WaveTokens;
            PrefetchHout<D>(front.x, next, ClampValid4(next, totalRows), false,
                            uint64_t(L::HoutBase + (1 - inputBufIdx) * L::FrontHoutBufferBytes));
        }
        const int bufIdx = (wave * L::FrontTiles + col) & 1;
        RunPostColumn<L, true, PostStorage::Gm>(x2Full, first, valid, col, bufIdx, input, midSums);
    }
    Compute::Fused256::FinalizeMidRstd<D>(midSums, rstdOut, normEps);
    if constexpr (!L::CompactMid) {
        if (wave + 1 == waves) {
            Fence<AscendC::HardEvent::V_MTE2, 4>();
            LoadGamma<D, 2>(UbAt<float>(L::SeparatedGamma23Base),
                            reinterpret_cast<__gm__ float*>(reinterpret_cast<__gm__ RmsWt*>(gamma2) + 2 * D));
            LoadGamma<D>(UbAt<float>(L::SeparatedGamma1Base), gamma1);
        }
    } else {
        (void)gamma1;
        (void)gamma2;
    }
    if (wave + 1 == waves) {
        for (int s = 0; s < 2; ++s) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(s);
        }
    }
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);
}

// Initial Mid fills one pair. The join of Pre(w) publishes Mid(w + 2).
struct ResidentWavePlan {
    static constexpr int MidLead = 2;
    int64_t wave;
    int64_t midWave;
    int64_t waves;
    bool carryReadoutPair;

    MEGA_MHC_ARCH35_DEVICE bool HasMid() const
    {
        return midWave >= 0 && midWave < waves;
    }
    MEGA_MHC_ARCH35_DEVICE bool ReceivesReadout() const
    {
        return carryReadoutPair && (wave & 1) != 0;
    }
    MEGA_MHC_ARCH35_DEVICE bool PrefetchReadout() const
    {
        return carryReadoutPair && (wave & 1) == 0 && wave + 1 < waves;
    }
    MEGA_MHC_ARCH35_DEVICE bool PrefetchMid() const
    {
        return ((wave & 1) != 0 || !carryReadoutPair) && wave + MidLead + 1 < waves;
    }
    MEGA_MHC_ARCH35_DEVICE int64_t PrefetchWave() const
    {
        return wave + (PrefetchReadout() ? 1 : MidLead + 1);
    }
};

template <int D, bool Packed, bool TwoParts>
MEGA_MHC_ARCH35_DEVICE void ResidentPreVectorPhase(const FrontSources& front, const ReadoutInputs& inputs,
                                                   const ReadoutOutputs& outputs, const ReadoutParams& params,
                                                   const ResidentWavePlan& plan, int64_t totalRows,
                                                   const VectorCoreIds& ids, int64_t nextWindowRows,
                                                   uint32_t cleanWaves = 0U)
{
    using L = ResidentMidLayout<D, TwoParts>;
    const int64_t wave = plan.wave;
    const bool carriesInputs = plan.PrefetchReadout() || plan.PrefetchMid();
    const bool hasShiftedPrevMix = (inputs.shiftedPrevMix != nullptr);
    const int64_t maxEarlyWaves = plan.waves > 2 ? (plan.waves - 2) : 0;
    const int64_t requestedWaves = static_cast<int64_t>(cleanWaves);
    const int64_t cleanLimitWave = requestedWaves < maxEarlyWaves ? requestedWaves : maxEarlyWaves;
    const bool cleanX2 = (cleanWaves != 0U) && (wave < cleanLimitWave);
    const ResidentReadoutWriter<D, TwoParts> writer{outputs.y, outputs.yQuant, outputs.yScale};
    const int64_t first = wave * WaveTokens + ids.tokOff;
    const int valid = ClampValid4(first, totalRows);
    auto collected = UbAt<float>(L::SeparatedCollectBase);
    auto gates = UbAt<float>(L::SeparatedGatesBase);
    auto aff = UbAt<float>(L::AffBase);
    auto prefetch = [&](int t) __aicore__ {
        const int xPingPongIndex = t & 1;
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(2 + xPingPongIndex);
        if (first + t < totalRows) {
            LoadX2<D>(inputs.x2, first + t, L::XBufferBase(xPingPongIndex));
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(2 + xPingPongIndex);
    };
    for (int rowBufIdx = 0; rowBufIdx < 2; ++rowBufIdx) {
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(2 + rowBufIdx);
    }
    if (!plan.ReceivesReadout()) {
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(2);
        prefetch(0);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(3);
        prefetch(1);
    }
    ReceivePartials<Packed, 0U, TwoParts>(inputs.scratch, static_cast<int>(wave & 1), ids, ResidentPreCv<D, TwoParts>(),
                                          L::SeparatedCollectBase);
    JoinVectors();
    if (plan.HasMid()) {
        Fence<AscendC::HardEvent::MTE2_V, 1>();
        Fence<AscendC::HardEvent::V_MTE3, 0>();
        AscendC::CrossCoreSetFlag<Kernel::kPairSyncMode, PIPE_MTE3>(
            static_cast<uint16_t>(CvEvent::X2PublishedBase + static_cast<int>(plan.midWave & 3)));
    }
    GatherGateInputs<D, L>(collected, inputs, wave, first, valid, ids);
    Fence<AscendC::HardEvent::MTE2_V, 1>();
    const uint16_t deferred = DeferredSinkhornRounds<D>(params.numSinkhornIters);
    WriteGates<D, false, 0U, L>(collected, aff, gates, outputs, first, valid, params, deferred);
    if (deferred == 0U) {
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(1);
    }
    for (int t = 0; t < 4; ++t) {
        const int xPingPongIndex = t & 1;
        auto in = UbAt<uint16_t>(L::XBufferBase(xPingPongIndex));
        auto result = UbAt<uint16_t>(L::OutputRowBase(xPingPongIndex));
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(2 + xPingPongIndex);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(2 + xPingPongIndex);
        if (cleanX2 && first + t < totalRows) {
            Fence<AscendC::HardEvent::V_MTE3, 0>();
            StoreX2<D>(inputs.x2, first + t, in);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(4 + xPingPongIndex);
        }
        auto *rho = ReadoutToken < D, L, 0U,
             !L::CompactMid ? 4 :
                              1 > (in, gates, result, t, hasShiftedPrevMix, params, deferred, outputs, first, valid);
        if (cleanX2 && first + t < totalRows) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(4 + xPingPongIndex);
        }
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(2 + xPingPongIndex);

        if (t == 2 && nextWindowRows > 0) {
            Fence<AscendC::HardEvent::V_MTE2, 4>();
            const int64_t firstNext = totalRows + ids.tokOff;
            const int nextValid = ClampValid4(ids.tokOff, nextWindowRows);
            PrefetchCoef(RawUbFrom<L>(), front.post, front.res, firstNext, nextValid, 5);
            PrefetchHout<D>(front.x, firstNext, nextValid, false, L::HoutBase);
        }

        if (t + 2 < 4) {
            prefetch(t + 2);
        }
        if (t >= 2 && carriesInputs) {
            const int64_t nextWave = plan.PrefetchWave();
            const int64_t nextToken = nextWave * WaveTokens + ids.tokOff + xPingPongIndex;
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(2 + xPingPongIndex);
            if (nextToken < totalRows) {
                LoadX2<D>(inputs.x2, nextToken, L::XBufferBase(xPingPongIndex));
            }
            if (plan.PrefetchMid()) {
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(4 + xPingPongIndex);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(2 + xPingPongIndex);
        }
        writer.Store(first + t, totalRows, xPingPongIndex, result, rho);
    }
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(1);
    for (int rowBufIdx = 0; rowBufIdx < 2; ++rowBufIdx) {
        if (!carriesInputs) {
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(2 + rowBufIdx);
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(2 + rowBufIdx);
    }
    Fence<AscendC::HardEvent::V_MTE2, 4>();
}

template <int D, bool TwoParts>
MEGA_MHC_ARCH35_DEVICE void BeginResidentMid(__gm__ float* gamma1, __gm__ float* gamma2)
{
    using L = ResidentMidLayout<D, TwoParts>;
    Fence<AscendC::HardEvent::MTE3_MTE2, 6>();
    Fence<AscendC::HardEvent::V_MTE2, 4>();
    if constexpr (!L::kPersistGamma01AcrossWindows) {
        LoadGamma<D, 2>(UbAt<float>(L::SeparatedGamma01Base), gamma2);
    }
    LoadGamma<D, 2>(UbAt<float>(L::SeparatedGamma23Base),
                    reinterpret_cast<__gm__ float*>(reinterpret_cast<__gm__ RmsWt*>(gamma2) + 2 * D));
    if constexpr (!L::kPersistGamma1AcrossWindows && !L::kReloadGamma1AfterMid) {
        LoadGamma<D>(UbAt<float>(L::SeparatedGamma1Base), gamma1);
    }
    Fence<AscendC::HardEvent::MTE2_V, 1>();
}

template <int D, bool TwoParts>
__attribute__((noinline)) __aicore__ void NormalizeMidWaves(__gm__ T* x2, int64_t firstWave, int64_t waves,
                                                            int64_t totalRows, const VectorCoreIds& ids,
                                                            bool publishFirstPair, int waveCount, __gm__ float* gamma1,
                                                            __gm__ float* gamma2, bool reloadQuantHead)
{
    using L = ResidentMidLayout<D, TwoParts>;
    constexpr int RowsPerWorker = 4;
    constexpr int HalfElements = 2 * D;
    constexpr uint32_t HalfBytes = HalfElements * sizeof(T);
    const int activeWaves = firstWave + waveCount < waves ? waveCount : static_cast<int>(waves - firstWave);
    const int count = activeWaves * RowsPerWorker;
    auto* gamma01 = UbAt<float>(L::SeparatedGamma01Base);
    auto* gamma23 = UbAt<float>(L::SeparatedGamma23Base);
    auto* rms = UbAt<float>(L::FrontMidStatsBase);

    if (firstWave > 0) {
        if constexpr (L::kReloadGamma01Bytes > 0U || L::kReloadGamma23Bytes > 0U) {
            Fence<AscendC::HardEvent::MTE3_MTE2, 6>();
        }
        if constexpr (L::kReloadGamma01Bytes > 0U) {
            if (reloadQuantHead) {
                CopyGmToUb(
                    reinterpret_cast<__ubuf__ RmsWt*>(gamma01), reinterpret_cast<__gm__ RmsWt*>(gamma2), 1U,
                    L::kReloadGamma01Bytes < 2U * D * sizeof(RmsWt) ? L::kReloadGamma01Bytes : 2U * D * sizeof(RmsWt));
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(6);
            }
        }
        if constexpr (L::kReloadGamma23Bytes > 0U) {
            Fence<AscendC::HardEvent::V_MTE2, 4>();
            CopyGmToUb(
                reinterpret_cast<__ubuf__ RmsWt*>(gamma23), reinterpret_cast<__gm__ RmsWt*>(gamma2) + 2 * D, 1U,
                L::kReloadGamma23Bytes < 2U * D * sizeof(RmsWt) ? L::kReloadGamma23Bytes : 2U * D * sizeof(RmsWt));
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(7);
        }
    }

    auto tokenOf = [&](int i) __aicore__ {
        return (firstWave + i / RowsPerWorker) * WaveTokens + ids.tokOff + i % RowsPerWorker;
    };
    auto refill = [&](int i, int half) __aicore__ {
        const int bufIdx = i & 1;
        const int event = (half == 0 ? 4 : 2) + bufIdx;
        const int64_t token = tokenOf(i);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(event);
        if (token < totalRows) {
            LoadX2<D, HalfElements>(x2, token, L::XBufferBase(bufIdx) + half * HalfBytes, half * HalfElements);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(event);
    };
    if (firstWave < 2 * ResidentWavePlan::MidLead && (firstWave & 1) == 0) {
        const int firstRefillBufIdx = (firstWave == 0 && (waves & 1) == 0) ? 1 : 0;
        for (int bufIdx = firstRefillBufIdx; bufIdx < 2; ++bufIdx) {
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(4 + bufIdx);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(2 + bufIdx);
            refill(bufIdx, 0);
            refill(bufIdx, 1);
        }
    }
    for (int i = 0; i < count; ++i) {
        const int bufIdx = i & 1;
        const int64_t wave = firstWave + i / RowsPerWorker;
        const int64_t token = tokenOf(i);
        auto* local = UbAt<T>(L::XBufferBase(bufIdx));
        auto* inverse = rms + wave * L::MidStatsStride + i % RowsPerWorker;

        if constexpr (L::kReloadGamma01Bytes > 0U) {
            if (reloadQuantHead && i == 0 && firstWave > 0) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(6);
            }
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(4 + bufIdx);
        ApplyAndStoreMid<D, 2>(x2, token, totalRows, local, gamma01, inverse);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(4 + bufIdx);
        if (i + 2 < count) {
            refill(i + 2, 0);
        }

        if constexpr (L::kReloadGamma23Bytes > 0U) {
            if (i == 0 && firstWave > 0) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(7);
            }
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(2 + bufIdx);
        ApplyAndStoreMid<D, 2>(x2, token, totalRows, local + HalfElements, gamma23, inverse, HalfElements);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(2 + bufIdx);
        if (i + 2 < count) {
            refill(i + 2, 1);
        }
        if (publishFirstPair && i % RowsPerWorker == RowsPerWorker - 1) {
            PublishX2ResidentMte3Only(static_cast<int>(wave & 3));
        }
    }
    if constexpr (L::kReloadGamma1AfterMid) {
        Fence<AscendC::HardEvent::V_MTE2, 4>();
        LoadGamma<D>(UbAt<float>(L::SeparatedGamma1Base), gamma1);
        Fence<AscendC::HardEvent::MTE2_V, 6>();
    } else {
        (void)gamma1;
    }
    (void)gamma2;
    (void)reloadQuantHead;
    for (int event = 2; event < 6; ++event) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(event);
    }
}

// x2 = post * inv_rms_mid * gamma2. Three two-head slots overlap DMA and normalization.
// Each completed wave signals Pre separately. Gamma1 replaces gamma23 only after the last VF.
template <int D>
__attribute__((noinline)) __aicore__ void NormalizeMidRing(__gm__ T* x2, int64_t waves, int64_t totalRows,
                                                           const VectorCoreIds& ids, __gm__ float* gamma1)
{
    using L = ResidentMidLayout<D, false>;
    constexpr int RowsPerWorker = Fused256Policy::ReadoutRows;
    constexpr int HalfElements = 2 * D;
    constexpr int HalfBytes = HalfElements * sizeof(T);
    const int count = static_cast<int>(waves) * RowsPerWorker;
    auto* gamma01 = UbAt<float>(L::SeparatedGamma01Base);
    auto* gamma23 = UbAt<float>(L::SeparatedGamma23Base);
    auto* rms = UbAt<float>(L::FrontMidStatsBase);
    auto tokenOf = [&](int i) __aicore__ { return (i / RowsPerWorker) * WaveTokens + ids.tokOff + i % RowsPerWorker; };
    constexpr int Ring = 3;
    constexpr int Base = L::AffBase - Ring * HalfBytes;
    static_assert(Base >= L::SeparatedGamma01Base + L::kGammaPairBytes);
    auto prefetchHalf = [&](int j, int ringBufferIndex) __aicore__ {
        const int64_t token = tokenOf(j / 2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(2 + ringBufferIndex);
        if (token < totalRows) {
            LoadX2<D, HalfElements>(x2, token, Base + ringBufferIndex * HalfBytes, (j & 1) * HalfElements);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(2 + ringBufferIndex);
    };
    for (int k = 0; k < Ring; ++k) {
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(2 + k);
        prefetchHalf(k, k);
    }
    int ringBufferIndex = 0;
    for (int i = 0; i < count; ++i) {
        const int64_t wave = i / RowsPerWorker;
        auto* inverse = rms + wave * L::MidStatsStride + i % RowsPerWorker;
        const int64_t token = tokenOf(i);
        auto consumeHalf = [&](int half) __aicore__ {
            auto* tile = UbAt<T>(Base + ringBufferIndex * HalfBytes);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(2 + ringBufferIndex);
            ApplyAndStoreMid<D, 2>(x2, token, totalRows, tile, half == 0 ? gamma01 : gamma23, inverse,
                                   half * HalfElements);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(2 + ringBufferIndex);
            const int j = 2 * i + half + Ring;
            if (j < 2 * count) {
                prefetchHalf(j, ringBufferIndex);
            }
            ringBufferIndex = ringBufferIndex == Ring - 1 ? 0 : ringBufferIndex + 1;
        };
        consumeHalf(0);
        consumeHalf(1);
        if (i % RowsPerWorker == RowsPerWorker - 1) {
            PublishX2ResidentMte3Only(static_cast<int>(wave & 3));
        }
    }
    Fence<AscendC::HardEvent::V_MTE2, 4>();
    LoadGamma<D>(UbAt<float>(L::SeparatedGamma1Base), gamma1);
    Fence<AscendC::HardEvent::MTE2_V, 6>();
    for (int s = 0; s < Ring; ++s) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(2 + s);
    }
}

// Mid staging follows the live gamma weights. During readout both partial buffers must avoid quantization.
template <int D>
struct ThreePhaseBuffers {
    using L = ResidentMidLayout<D, false>;
    static constexpr int PartialBytes = 8192;
    static constexpr int MidCollect = L::kPersistGamma1AcrossWindows ? (L::SeparatedGamma1Base + D * sizeof(float)) :
                                                                       (L::SeparatedGamma01Base + L::kGammaPairBytes);
    static constexpr int Collect = L::SeparatedQuantBase + L::SeparatedCollectBytes;
    static constexpr int StageCollect = Collect + L::SeparatedCollectBytes;
    static_assert(StageCollect + PartialBytes <= L::SeparatedGatesBase);
    static_assert(!L::kPersistGamma1AcrossWindows || StageCollect + PartialBytes <= L::SeparatedGamma1Base);
};

template <int D, bool Packed>
__attribute__((noinline)) __aicore__ void NormalizeMidRing3Phase(__gm__ T* x2, __gm__ float* scratch, int64_t waves,
                                                                 int64_t totalRows, const VectorCoreIds& ids,
                                                                 __gm__ float* gamma1)
{
    using L = ResidentMidLayout<D, false>;
    using Slots = ThreePhaseBuffers<D>;
    constexpr int RowsPerWorker = Fused256Policy::ReadoutRows;
    constexpr int HalfElements = 2 * D;
    constexpr int HalfBytes = HalfElements * static_cast<int>(sizeof(T));
    constexpr int Ring = 3;
    constexpr int Base = L::AffBase - Ring * HalfBytes;
    static_assert(Base >= Slots::MidCollect + Slots::PartialBytes);
    const int totalHalves = static_cast<int>(waves) * RowsPerWorker * 2;
    auto* gamma01 = UbAt<float>(L::SeparatedGamma01Base);
    auto* gamma23 = UbAt<float>(L::SeparatedGamma23Base);
    auto* rms = UbAt<float>(L::FrontMidStatsBase);

    auto tokenOf = [&](int rowIdx) __aicore__ {
        return (rowIdx / RowsPerWorker) * WaveTokens + ids.tokOff + rowIdx % RowsPerWorker;
    };
    auto prefetchHalf = [&](int h, int slot) __aicore__ {
        const int64_t token = tokenOf(h / 2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(2 + slot);
        if (token < totalRows) {
            LoadX2<D, HalfElements>(x2, token, Base + slot * HalfBytes, (h & 1) * HalfElements);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(2 + slot);
    };

    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(7);
    for (int s = 0; s < Ring; ++s) {
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(2 + s);
        prefetchHalf(s, s);
    }

    int slot = 0;
    for (int h = 0; h < totalHalves; ++h) {
        const int rowIdx = h >> 1;
        const int half = h & 1;
        const int64_t wave = rowIdx / RowsPerWorker;
        const int64_t token = tokenOf(rowIdx);
        auto* tile = UbAt<T>(Base + slot * HalfBytes);
        auto* inverse = rms + wave * L::MidStatsStride + rowIdx % RowsPerWorker;

        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(2 + slot);
        Compute::Fused256::ApplyMid<D, 2>(tile, half == 0 ? gamma01 : gamma23, inverse);
        if constexpr (L::kReloadGamma1AfterMid) {
            if (h + 1 == totalHalves) {
                // gamma23 is now dead; overlap Phase-3 gamma1 load with final half store and publish.
                Fence<AscendC::HardEvent::V_MTE2, 4>();
                LoadGamma<D>(UbAt<float>(L::SeparatedGamma1Base), gamma1);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(7);
            }
        } else {
            (void)gamma1;
        }
        FenceId<AscendC::HardEvent::V_MTE3>(0);
        if (token < totalRows) {
            StoreX2<D, HalfElements, 0U>(x2, token, reinterpret_cast<__ubuf__ uint16_t*>(tile), half * HalfElements);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(2 + slot);
        if (h + Ring < totalHalves) {
            prefetchHalf(h + Ring, slot);
        }
        slot = (slot == Ring - 1) ? 0 : (slot + 1);

        if ((h + 1) % (2 * RowsPerWorker) == 0) {
            const bool isLastWave = (wave + 1 == waves);
            if (isLastWave) {
                for (int s = 0; s < Ring; ++s) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(2 + s);
                }
                for (int s = 0; s < 2; ++s) {
                    if (ids.tokOff + s < totalRows) {
                        LoadX2<D>(x2, ids.tokOff + s, L::XBufferBase(s));
                    }
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(2 + s);
                }
            }
            // Stage Pre(wave - 3) when waves >= 4 so Mid waves 0..2 run unblocked while Cube finishes Pre(0),
            // and X2PublishedBase(0..1) are guaranteed consumed before waves 4..5 reuse them.
            if (waves >= 4 && wave >= 3) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(7);
                const uint64_t collectUb =
                    isLastWave ? static_cast<uint64_t>(Slots::StageCollect) : static_cast<uint64_t>(Slots::MidCollect);
                ReceivePartials<Packed, 0U, false>(scratch, static_cast<int>(wave - 3), ids, ResidentPreCv<D, false>(),
                                                   collectUb);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(7);
            }
            PublishResidentX2(static_cast<int>(wave & 3));
        }
    }
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(7);
    Fence<AscendC::HardEvent::MTE3_MTE2, 4>();
}

// Stage the remaining projections after readout. Join only when the next partial is not yet published.
template <int D, bool Packed>
__attribute__((noinline)) __aicore__ void RunPreReadout3Phase(const FrontSources& front, const ReadoutInputs& inputs,
                                                              const ReadoutOutputs& outputs,
                                                              const ReadoutParams& params, int64_t waves,
                                                              int64_t totalRows, const VectorCoreIds& ids,
                                                              int64_t nextWindowRows, uint32_t cleanWaves = 0U)
{
    using L = ResidentMidLayout<D, false>;
    using Slots = ThreePhaseBuffers<D>;
    int64_t staged = (waves >= 4) ? (waves - 3) : 0;
    int64_t published = staged;
    const bool hasShiftedPrevMix = (inputs.shiftedPrevMix != nullptr);
    const int64_t maxEarlyWaves = waves > 2 ? (waves - 2) : 0;
    const int64_t requestedWaves = static_cast<int64_t>(cleanWaves);
    const int64_t cleanLimitWave = requestedWaves < maxEarlyWaves ? requestedWaves : maxEarlyWaves;
    const ResidentReadoutWriter<D, false> writer{outputs.y, outputs.yQuant, outputs.yScale};
    auto* collected = UbAt<float>(Slots::Collect);
    auto* gates = UbAt<float>(L::SeparatedGatesBase);
    auto* aff = UbAt<float>(L::AffBase);

    for (int rowBufIdx = 0; rowBufIdx < 2; ++rowBufIdx) {
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(2 + rowBufIdx);
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(7);
    auto prefetchTok = [&](int64_t tok, int xPingPongIndex) __aicore__ {
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(2 + xPingPongIndex);
        if (tok < totalRows) {
            LoadX2<D>(inputs.x2, tok, L::XBufferBase(xPingPongIndex));
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(2 + xPingPongIndex);
    };
    auto stageNext = [&]() __aicore__ {
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(7);
        ReceivePartials<Packed, 0U, false>(inputs.scratch, static_cast<int>(staged), ids, ResidentPreCv<D, false>(),
                                           Slots::StageCollect);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(7);
        ++staged;
    };

    for (int64_t wave = 0; wave < waves; ++wave) {
        const int64_t first = wave * WaveTokens + ids.tokOff;
        const int valid = ClampValid4(first, totalRows);
        const bool carryNext = (wave + 1 < waves);
        const bool cleanX2 = (cleanWaves != 0U) && (wave < cleanLimitWave);
        if (wave >= published) {
            if (wave >= staged) {
                stageNext();
            }
            JoinVectors();
            published = staged;
        }
        GatherGateInputs<D, L, Fused256Policy::ThreePhaseSlots - 1>(collected, inputs, wave, first, valid, ids);
        Fence<AscendC::HardEvent::MTE2_V, 1>();
        const uint16_t deferred = DeferredSinkhornRounds<D>(params.numSinkhornIters);
        WriteGates<D, false, 0U, L>(collected, aff, gates, outputs, first, valid, params, deferred);
        if (deferred == 0U) {
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(1);
        }
        for (int t = 0; t < 4; ++t) {
            const int xPingPongIndex = t & 1;
            auto* in = UbAt<uint16_t>(L::XBufferBase(xPingPongIndex));
            auto* result = UbAt<uint16_t>(L::OutputRowBase(xPingPongIndex));
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(2 + xPingPongIndex);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(2 + xPingPongIndex);
            if (cleanX2 && first + t < totalRows) {
                Fence<AscendC::HardEvent::V_MTE3, 0>();
                StoreX2<D>(inputs.x2, first + t, in);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(4 + xPingPongIndex);
            }
            auto* rho = ReadoutToken<D, L, 0U, 1>(in, gates, result, t, hasShiftedPrevMix, params, deferred, outputs,
                                                  first, valid);
            if (cleanX2 && first + t < totalRows) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(4 + xPingPongIndex);
            }
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(2 + xPingPongIndex);

            if (t + 2 < 4) {
                prefetchTok(first + t + 2, xPingPongIndex);
            } else if (carryNext) {
                prefetchTok((wave + 1) * WaveTokens + ids.tokOff + xPingPongIndex, xPingPongIndex);
            } else if (t == 2 && nextWindowRows > 0) {
                Fence<AscendC::HardEvent::V_MTE2, 4>();
                const int64_t firstNext = totalRows + ids.tokOff;
                const int nextValid = ClampValid4(ids.tokOff, nextWindowRows);
                PrefetchCoef(RawUbFrom<L>(), front.post, front.res, firstNext, nextValid, 5);
                PrefetchHout<D>(front.x, firstNext, nextValid, false, L::HoutBase);
            }
            if constexpr (L::kReloadGamma1AfterMid) {
                if (wave == 0 && t == 0) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(7);
                }
            }
            writer.Store(first + t, totalRows, xPingPongIndex, result, rho);
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(1);
        if (staged < waves) {
            stageNext();
        }
    }

    for (int rowBufIdx = 0; rowBufIdx < 2; ++rowBufIdx) {
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(2 + rowBufIdx);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(2 + rowBufIdx);
    }
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(7);
    Fence<AscendC::HardEvent::V_MTE2, 4>();
}

/** Run RMSNorm0 + Post, then overlap normalization of the next pair with readout of the current pair. */
template <int D, bool Packed, bool TwoParts, bool ThreePhase>
__attribute__((noinline)) __aicore__ void RunResidentVector(
    __gm__ T* h, __gm__ float* post, __gm__ float* res, __gm__ float* gamma0, __gm__ float* affine,
    __gm__ float* gamma1, __gm__ float* gamma2, __gm__ float* shiftedPrevMix, __gm__ T* out, __gm__ float* postNew,
    __gm__ float* resNew, __gm__ float* preNew, __gm__ float* scratch, int64_t totalRows, __gm__ float* bias,
    __gm__ T* x2Full, float normEps, float mhcPreNormEps, float hcEps, float hcPostScale, float sinkhornEps,
    uint32_t numSinkhornIters, int64_t nextWindowRows, bool firstWindow, GM_ADDR yQuant, GM_ADDR yScale,
    bool wave0Primed = false, uint32_t cleanWaves = 0U)
{
    using L = ResidentMidLayout<D, TwoParts>;
    const bool hasRms0 = (gamma0 != nullptr);
    const int64_t waves = (totalRows + WaveTokens - 1) / WaveTokens;
    const auto ids = VectorAssignment();
    const FrontSources front{h, post, res};
    if (wave0Primed) {
        AscendC::CrossCoreSetFlag<Kernel::kPairSyncMode, PIPE_V>(static_cast<uint16_t>(CvEvent::FrontBase + 1));
        AscendC::CrossCoreSetFlag<Kernel::kPairSyncMode, PIPE_V>(static_cast<uint16_t>(CvEvent::Pre));
        for (int s = 0; s < 2; ++s) {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(s);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(4 + s);
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(6);
    } else {
        OpenVectorCredits();
        const FrontAsyncInitArgs frontParams{hasRms0 ? gamma0 : nullptr, affine, bias};
        LoadFrontParams<L>(frontParams, firstWindow);
        if constexpr (L::kPersistGamma1AcrossWindows) {
            if (firstWindow) {
                LoadGamma<D>(UbAt<float>(L::SeparatedGamma1Base), gamma1);
            }
        }
        Fence<AscendC::HardEvent::MTE2_V, 1>();
    }
    PrepareFrontParams<L>(hasRms0, firstWindow);

    ResidentFrontVectorPhase<D, TwoParts, ThreePhase>(front, x2Full, 0, waves, totalRows, hasRms0, !firstWindow, ids,
                                                      normEps, gamma1, gamma2, wave0Primed);
    if constexpr (L::kPersistGamma01AcrossWindows) {
        if (firstWindow) {
            LoadGamma<D, 2>(UbAt<float>(L::SeparatedGamma01Base), gamma2);
        }
    }
    for (int64_t w = 1; w < waves; ++w) {
        ResidentFrontVectorPhase<D, TwoParts, ThreePhase>(front, x2Full, w, waves, totalRows, hasRms0, false, ids,
                                                          normEps, gamma1, gamma2);
    }
    if constexpr (L::CompactMid) {
        BeginResidentMid<D, TwoParts>(gamma1, gamma2);
    } else {
        Fence<AscendC::HardEvent::MTE2_V, 1>();
    }

    const ReadoutInputs inputs{scratch, shiftedPrevMix, x2Full};
    const ReadoutOutputs outputs{out, postNew, resNew, shiftedPrevMix != nullptr ? preNew : nullptr, yQuant, yScale};
    const ReadoutParams params{normEps, mhcPreNormEps, hcEps, hcPostScale, sinkhornEps, numSinkhornIters};
    if constexpr (ThreePhase) {
        NormalizeMidRing3Phase<D, Packed>(x2Full, scratch, waves, totalRows, ids, gamma1);
        RunPreReadout3Phase<D, Packed>(front, inputs, outputs, params, waves, totalRows, ids, nextWindowRows,
                                       cleanWaves);
        DrainVectorCredits();
        return;
    }
    const bool hasQuant = (yQuant != nullptr && yScale != nullptr);
    constexpr int PipelineWaves = ResidentWavePlan::MidLead;
    constexpr int InitialWaves = L::kPairBatchMid && !TwoParts ? 2 * PipelineWaves : PipelineWaves;
    if constexpr (L::kMidHalfRing) {
        NormalizeMidRing<D>(x2Full, waves, totalRows, ids, gamma1);
    } else {
        NormalizeMidWaves<D, TwoParts>(x2Full, 0, waves, totalRows, ids, true, InitialWaves, gamma1, gamma2, false);
    }
    for (int64_t pair = 0; pair < waves; pair += PipelineWaves) {
        const int64_t nextMid = pair + PipelineWaves;
        const bool interleaveOddMid = !L::kPairBatchMid && (nextMid + 1 < waves);
        for (int lane = 0; lane < PipelineWaves && pair + lane < waves; ++lane) {
            const int64_t midWave = L::kPairBatchMid ? -1 : (nextMid + lane);
            const ResidentWavePlan plan{pair + lane, midWave, waves, !interleaveOddMid};
            if constexpr (L::kPairBatchMid && !L::kMidHalfRing) {
                if (lane == 0 && nextMid >= InitialWaves && nextMid < waves) {
                    NormalizeMidWaves<D, TwoParts>(x2Full, nextMid, waves, totalRows, ids, true, PipelineWaves, gamma1,
                                                   gamma2, hasQuant);
                }
            } else if (!L::kMidHalfRing && plan.HasMid()) {
                NormalizeMidWaves<D, TwoParts>(x2Full, plan.midWave, waves, totalRows, ids, false, 1, gamma1, gamma2,
                                               hasQuant);
            }
            ResidentPreVectorPhase<D, Packed, TwoParts>(front, inputs, outputs, params, plan, totalRows, ids,
                                                        plan.wave + 1 == waves ? nextWindowRows : 0, cleanWaves);
        }
    }

    DrainVectorCredits();
}

MEGA_MHC_ARCH35_DEVICE GM_ADDR OffsetOptionalRows(GM_ADDR base, int64_t row, int bytesPerRow)
{
    return base == nullptr ? nullptr : base + row * bytesPerRow;
}

struct WindowPlan {
    int64_t pairsPerWindow;
    int64_t extraWindows;
};

template <int D, bool TwoParts, bool ThreePhase>
MEGA_MHC_ARCH35_DEVICE WindowPlan PlanWindows(int64_t waves)
{
    using L = ResidentMidLayout<D, TwoParts>;
    constexpr int64_t X2BudgetBytes =
        ThreePhase ? Fused256Policy::ThreePhaseX2BudgetBytes : Fused256Policy::ResidentX2WindowBudgetBytes;
    constexpr int64_t X2WaveBytes = int64_t(WaveTokens) * L::K * sizeof(T);
    constexpr int64_t PairWaves = 2;
    constexpr int64_t MaxPairsByX2 = X2BudgetBytes / (PairWaves * X2WaveBytes);
    constexpr int64_t MaxPairsByUb = L::MidStatsCapacity / PairWaves;
    constexpr int64_t MaxPairs = MaxPairsByX2 < MaxPairsByUb ? MaxPairsByX2 : MaxPairsByUb;
    static_assert(MaxPairs > 0);
    static_assert(ThreePhase ? MaxPairs * PairWaves <= Fused256Policy::ThreePhaseSlots :
                               (!L::kMidHalfRing || MaxPairs <= 2));
    const int64_t pairs = (waves + PairWaves - 1) / PairWaves;
    const int64_t count = (pairs + MaxPairs - 1) / MaxPairs;
    return {pairs / count, pairs % count};
}

template <int D, bool Packed, bool TwoParts, bool ThreePhase>
MEGA_MHC_ARCH35_DEVICE void DispatchResidentMidD(GM_ADDR x, GM_ADDR residual, GM_ADDR postMix, PhiSource fn,
                                                 GM_ADDR mixScales, GM_ADDR mixBases, GM_ADDR gamma1,
                                                 GM_ADDR combResMix, GM_ADDR shiftedPrevMix, GM_ADDR gamma0,
                                                 GM_ADDR gamma2, GM_ADDR x2Out, GM_ADDR postOut, GM_ADDR resOut,
                                                 GM_ADDR preOut, GM_ADDR y, __gm__ float* partial, int64_t totalRows,
                                                 const MegaMhcTilingData& data, GM_ADDR yQuant, GM_ADDR yScale)
{
    const int64_t waves = (totalRows + WaveTokens - 1) / WaveTokens;
    if (waves == 0) {
        return;
    }
    const auto plan = PlanWindows<D, TwoParts, ThreePhase>(waves);
    constexpr int X2RowBytes = ResidentMidLayout<D, TwoParts>::K * sizeof(T);
#if !defined(__DAV_C310_CUBE__)
    if constexpr (!Packed) {
        const int64_t firstCap = (plan.pairsPerWindow + (0 < plan.extraWindows)) * 2 * WaveTokens;
        const int64_t firstRows = totalRows < firstCap ? totalRows : firstCap;
        PrimeWave0AndPackResidentPhiToL1<D, TwoParts>(
            reinterpret_cast<__gm__ T*>(x), reinterpret_cast<__gm__ float*>(postMix),
            reinterpret_cast<__gm__ float*>(combResMix), reinterpret_cast<__gm__ float*>(gamma0),
            reinterpret_cast<__gm__ float*>(mixScales), reinterpret_cast<__gm__ float*>(mixBases),
            reinterpret_cast<__gm__ float*>(gamma1), fn, firstRows);
    }
#endif
    int64_t row = 0;
    for (int64_t i = 0; row < totalRows; ++i) {
        const int64_t window = (plan.pairsPerWindow + (i < plan.extraWindows)) * 2 * WaveTokens;
        const int64_t rows = totalRows - row < window ? totalRows - row : window;
#if defined(__DAV_C310_CUBE__)
        (void)x;
        (void)postMix;
        (void)mixScales;
        (void)mixBases;
        (void)gamma1;
        (void)combResMix;
        (void)shiftedPrevMix;
        (void)gamma0;
        (void)gamma2;
        (void)postOut;
        (void)resOut;
        (void)preOut;
        (void)y;
        (void)partial;
        (void)data;
        (void)yQuant;
        (void)yScale;
        RunResidentCube<D, TwoParts, !Packed>(reinterpret_cast<__gm__ T*>(residual + row * X2RowBytes),
                                              reinterpret_cast<__gm__ T*>(x2Out + row * X2RowBytes),
                                              reinterpret_cast<__gm__ T*>(fn.data), rows, row == 0);
#else
        (void)residual;
        (void)fn;
        constexpr int XRowBytes = D * sizeof(T);
        constexpr int MixRowBytes = 4 * sizeof(float);
        constexpr int CombRowBytes = 16 * sizeof(float);
        const int64_t remainingRows = totalRows - row - rows;
        const uint32_t nonFinalCleanWaves = (data.reservedPad >> kResidentNonFinalCleanShift) & kResidentCleanWaveMask;
        const uint32_t finalCleanWaves = (data.reservedPad >> kResidentFinalCleanShift) & kResidentCleanWaveMask;
        const uint32_t windowCleanWaves = remainingRows > 0 ? nonFinalCleanWaves : finalCleanWaves;
        RunResidentVector<D, Packed, TwoParts, ThreePhase>(
            reinterpret_cast<__gm__ T*>(x + row * XRowBytes),
            reinterpret_cast<__gm__ float*>(postMix + row * MixRowBytes),
            reinterpret_cast<__gm__ float*>(OffsetOptionalRows(combResMix, row, CombRowBytes)),
            reinterpret_cast<__gm__ float*>(gamma0), reinterpret_cast<__gm__ float*>(mixScales),
            reinterpret_cast<__gm__ float*>(gamma1), reinterpret_cast<__gm__ float*>(gamma2),
            reinterpret_cast<__gm__ float*>(OffsetOptionalRows(shiftedPrevMix, row, MixRowBytes)),
            reinterpret_cast<__gm__ T*>(OffsetOptionalRows(y, row, XRowBytes)),
            reinterpret_cast<__gm__ float*>(OffsetOptionalRows(postOut, row, MixRowBytes)),
            reinterpret_cast<__gm__ float*>(OffsetOptionalRows(resOut, row, CombRowBytes)),
            reinterpret_cast<__gm__ float*>(OffsetOptionalRows(preOut, row, MixRowBytes)), partial, rows,
            reinterpret_cast<__gm__ float*>(mixBases), reinterpret_cast<__gm__ T*>(x2Out + row * X2RowBytes),
            data.normEps, data.mhcPreNormEps, data.hcEps, data.hcPostScale, data.sinkhornEps, data.numSinkhornIters,
            remainingRows, row == 0, OffsetOptionalRows(yQuant, row, D),
            OffsetOptionalRows(yScale, row, D / kOcpMxGroupSize), !Packed && (row == 0), windowCleanWaves);
#endif
        row += rows;
    }
}

/** Dispatch the five-stage resident-mid schedule (2BF16 or 3BF16, online or pre-packed) with windowed Mid/Pre overlap.
 */
template <bool PhiPrePacked = false, bool TwoParts = true>
__aicore__ inline void RunResidentMidSchedule(GM_ADDR hOut, GM_ADDR residual, GM_ADDR hPost, PhiSource phi,
                                              GM_ADDR alpha, GM_ADDR bias, GM_ADDR gamma1, GM_ADDR hRes,
                                              GM_ADDR shiftedPrevMix, GM_ADDR gamma0, GM_ADDR gamma2, GM_ADDR x2Out,
                                              GM_ADDR hPostNew, GM_ADDR hResNew, GM_ADDR hPreNew, GM_ADDR hInPrime,
                                              __gm__ uint8_t* workspace, const MegaMhcTilingData& tiling,
                                              GM_ADDR yQuant, GM_ADDR yScale)
{
    auto* partial = reinterpret_cast<__gm__ float*>(workspace + tiling.partialMmOffset);
    const int64_t totalRows = static_cast<int64_t>(tiling.totalRows);
    const bool hasUnquant = Kernel::HasUnquantizedOutput(tiling.outputMode);
    const bool hasQuant = Kernel::HasMxFp8Output(tiling.outputMode);
    GM_ADDR yOut = hasUnquant ? hInPrime : nullptr;
    GM_ADDR quantOut = hasQuant ? yQuant : nullptr;
    GM_ADDR scaleOut = hasQuant ? yScale : nullptr;
    Fused256Policy::CompiledWidths::Dispatch(tiling.d, [&](auto width) __aicore__ {
        constexpr int d = decltype(width)::Value;
        if constexpr (Fused256Policy::FitsResidentMid(d, TwoParts) ||
                      (!TwoParts && Fused256Policy::FitsThreePlaneResident(d))) {
            if constexpr (!TwoParts && Fused256Policy::UsesCompactThreePlaneMid(d)) {
                if ((tiling.reservedPad & kResidentThreePhaseFlag) != 0U) {
                    DispatchResidentMidD<d, PhiPrePacked, TwoParts, true>(
                        hOut, residual, hPost, phi, alpha, bias, gamma1, hRes, shiftedPrevMix, gamma0, gamma2, x2Out,
                        hPostNew, hResNew, hPreNew, yOut, partial, totalRows, tiling, quantOut, scaleOut);
                    return;
                }
            }
            DispatchResidentMidD<d, PhiPrePacked, TwoParts, false>(
                hOut, residual, hPost, phi, alpha, bias, gamma1, hRes, shiftedPrevMix, gamma0, gamma2, x2Out, hPostNew,
                hResNew, hPreNew, yOut, partial, totalRows, tiling, quantOut, scaleOut);
        }
    });
}

} // namespace MegaMhc::Schedule::Fused256

#endif // OPS_TRANSFORMER_MHC_MEGA_MHC_ARCH35_SCHEDULE_3BF16_RESIDENT_MID_H
