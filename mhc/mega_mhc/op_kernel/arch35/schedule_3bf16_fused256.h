/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef OPS_TRANSFORMER_MHC_MEGA_MHC_ARCH35_SCHEDULE_3BF16_FUSED256_H
#define OPS_TRANSFORMER_MHC_MEGA_MHC_ARCH35_SCHEDULE_3BF16_FUSED256_H

#include "mega_mhc_common.h"
#include "schedule_3bf16_common.h"

namespace MegaMhc::Schedule::Fused256 {

// Pre(w) frees a slot for Front(w + 2). The following Front can then prefetch its x row.
struct FusedWavePlan {
    static constexpr int Lead = 2;
    static constexpr int Prefetch = Lead + 1;
};

template <typename L>
MEGA_MHC_ARCH35_DEVICE void FrontPrefetch(__gm__ T* residual, FrontPrefetchCursor& cur, const CubeCoreIds& ids,
                                          int64_t totalRows)
{
    LoadFrontPanel<L>(residual, cur.wave, cur.colIdx, L::ResidualBufferBase(cur.bufIdx), ids, totalRows);
    NextFrontPanel<L, L::ResidualCount>(cur);
}

template <typename L>
MEGA_MHC_ARCH35_DEVICE void AdvanceFrontPanel(__gm__ T* residual, FrontPrefetchCursor& cur, int& loadBufIdx,
                                              const CubeCoreIds& ids, int64_t totalRows)
{
    if (++loadBufIdx == L::ResidualCount) {
        loadBufIdx = 0;
    }
    const int event = cur.remaining & 1;
    --cur.remaining;
    if (cur.remaining < L::PostEvents) {
        return;
    }
    Fence<AscendC::HardEvent::MTE1_MTE2>();
    if constexpr (L::ResidualCount == 2) {
        FrontPrefetch<L>(residual, cur, ids, totalRows);
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(event);
    if constexpr (L::ResidualCount == 3) {
        if (cur.remaining >= L::ResidualCount) {
            FrontPrefetch<L>(residual, cur, ids, totalRows);
        }
    }
}

template <typename L>
MEGA_MHC_ARCH35_DEVICE void PrepareFrontB0(__gm__ T* residual, FrontPrefetchCursor& cur, int& loadBufIdx,
                                           const CubeCoreIds& ids, int64_t totalRows)
{
    const int ps = loadBufIdx;
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(cur.remaining & 1);
    AscendC::HWaitFlag<AscendC::HardEvent::M_MTE1, AscendC::MemoryT::L0B, false>(EVENT_ID0);
    LoadFrontB(L::ResidualBufferBase(ps), 0, 0);
    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(0);
    if constexpr (L::Use512FrontPrefetch) {
        AdvanceFrontPanel<L>(residual, cur, loadBufIdx, ids, totalRows);
    }
}

template <typename L>
MEGA_MHC_ARCH35_DEVICE void FrontLoadB(__gm__ T* residual, int localTile, int bs, FrontPrefetchCursor& cur,
                                       int& loadBufIdx, const CubeCoreIds& ids, int64_t totalRows)
{
    if (LoadFrontHalf<L>(localTile, bs, L::ResidualBufferBase(loadBufIdx), cur.remaining & 1)) {
        AdvanceFrontPanel<L>(residual, cur, loadBufIdx, ids, totalRows);
    }
}

template <typename L>
MEGA_MHC_ARCH35_DEVICE void PreCubePhase(__gm__ T* x, __gm__ T* residual, int wave, int waves, int beginXBufIdx,
                                         FrontPrefetchCursor& cur, int& loadBufIdx, const CubeCoreIds& ids,
                                         int64_t totalRows)
{
    constexpr int D = L::D;
    const int front = wave + FusedWavePlan::Lead;
    const bool prepareNextFront = front < waves;
    const bool preloadNextPhi = front == waves;
    const bool needInitPhi = (waves == 1);
    OpenPreOperands(needInitPhi);
    PreLoadA<L>(beginXBufIdx, beginXBufIdx & 1);
    if (needInitPhi) {
        PrefetchPhi<D, false, L::TwoParts>(0);
    }
    auto prepareB = [&](int j) __aicore__ {
        if (j + 1 < L::Steps) {
            PrefetchPhi<D, false, L::TwoParts>(j + 1);
        } else if (wave + FusedWavePlan::Lead == waves) {
            PrefetchPhi<D, false, L::TwoParts>(0);
        } else if (prepareNextFront) {
            PrepareFrontB0<L>(residual, cur, loadBufIdx, ids, totalRows);
        }
    };
    ProjectWave<L, false>(x, wave, waves, beginXBufIdx, ids, totalRows, prepareB);
    DrainPreOperands(!prepareNextFront && !preloadNextPhi);
}

template <typename L, bool DirectPhi = false>
__attribute__((noinline)) __aicore__ void FrontCubePhase(__gm__ T* residual, __gm__ T* x2Out, int wave, int waves,
                                                         FrontPrefetchCursor& cur, int& loadBufIdx,
                                                         const CubeCoreIds& ids, int64_t totalRows, bool b0Prepared,
                                                         bool initXPrefetch = false)
{
    constexpr int D = L::D;
    constexpr int phiLoadJ = L::FrontTiles - (L::Use512FrontPrefetch ? 1 : 2);
    for (int s = 0; s < 2; ++s) {
        if (!b0Prepared || s != 0) {
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(s);
        }
    }
    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(4);
    if (!b0Prepared) {
        FrontLoadB<L>(residual, 0, 0, cur, loadBufIdx, ids, totalRows);
    }
    FrontLoadB<L>(residual, 1, 1, cur, loadBufIdx, ids, totalRows);
    ReceivePostCoefficients(L::CoefBase);
    for (int j = 0; j < L::FrontTiles; ++j) {
        const int s = j & 1;
        ComputeFrontPair(s);
        if (wave > 0 && j == phiLoadJ) {
            if constexpr (DirectPhi) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(PhiDirectEvent);
            }
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(0);
            FenceId<AscendC::HardEvent::MTE1_M>(5);
            AscendC::HSetFlag<AscendC::HardEvent::M_MTE1, AscendC::MemoryT::L0B, true>(EVENT_ID0);
            PrefetchPhi<D, false, L::TwoParts>(0);
        }
        if (j + 1 == L::FrontTiles) {
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(4);
        }
        if (j + 2 < L::FrontTiles) {
            FrontLoadB<L>(residual, j + 2, s, cur, loadBufIdx, ids, totalRows);
            if (initXPrefetch && j + 3 == L::FrontTiles) {
                CubeWait<PIPE_MTE2>(CvEvent::X2PublishedBase);
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(L::XBufferEventBase);
                for (int xs = 0; xs < L::PreBuffers; ++xs) {
                    PrefetchX<L, false, false>(x2Out, 0, xs, xs, ids, totalRows);
                }
            }
        }
        PublishFrontPair<D>(s);
    }
    for (int s = 0; s < 2; ++s) {
        if (wave == 0 || s != 0) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(s);
        }
    }
    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(4);
}

template <typename L, bool DirectPhi>
__attribute__((noinline)) __aicore__ void ProcessCubeWaves(__gm__ T* residual, __gm__ T* x2Out, __gm__ T* phi,
                                                           int64_t totalRows)
{
    constexpr int UnitsPerWave = L::Use512FrontPrefetch ? L::FrontTiles : (L::FrontTiles / 2);
    const int waves = static_cast<int>((totalRows + WaveTokens - 1) / WaveTokens);
    const auto ids = CubeAssignment<L>();
    FrontPrefetchCursor cur{0, 0, 0, waves * UnitsPerWave};
    int loadBufIdx = 0;

    for (int s = 0; s < 2; ++s) {
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(s);
    }
    for (int s = (waves >= FusedWavePlan::Lead ? 1 : 0); s < L::PreBuffers; ++s) {
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(L::XBufferEventBase + s);
    }
    CubeNotify<PIPE_MTE1>(CvEvent::CoefFree);
    for (int p = 0; p < L::ResidualCount; ++p) {
        FrontPrefetch<L>(residual, cur, ids, totalRows);
        if (p < L::PostEvents) {
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>((cur.remaining - p) & 1);
        }
    }
    if constexpr (DirectPhi) {
        LoadPhiBanksDirect<L>(phi, ids.xKBase);
    } else {
        (void)phi;
    }
    FrontCubePhase<L>(residual, x2Out, 0, waves, cur, loadBufIdx, ids, totalRows, false);
    if constexpr (DirectPhi) {
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(PhiDirectEvent);
        if (waves == 1) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(PhiDirectEvent);
        }
    } else {
        CubeWait<PIPE_MTE1>(CvEvent::PhiReady);
    }
    if (waves >= FusedWavePlan::Lead) {
        FrontCubePhase<L, DirectPhi>(residual, x2Out, 1, waves, cur, loadBufIdx, ids, totalRows, false, true);
    } else {
        CubeWait<PIPE_MTE2>(CvEvent::X2PublishedBase);
        for (int s = 0; s < L::PreBuffers; ++s) {
            PrefetchX<L, false, false>(x2Out, 0, s, s, ids, totalRows);
        }
    }
    int waveXBufIdx = 0;
    for (int w = 0; w < waves; ++w) {
        PreCubePhase<L>(x2Out, residual, w, waves, waveXBufIdx, cur, loadBufIdx, ids, totalRows);
        waveXBufIdx = (waveXBufIdx + L::Steps) % L::PreBuffers;
        if (w + FusedWavePlan::Lead < waves) {
            FrontCubePhase<L>(residual, x2Out, w + FusedWavePlan::Lead, waves, cur, loadBufIdx, ids, totalRows, true);
        }
    }

    for (int s = 0; s < L::PreBuffers; ++s) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(L::XBufferEventBase + s);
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

template <int D>
MEGA_MHC_ARCH35_DEVICE void PrefetchReadout(__gm__ T* x2Full, int64_t wave, int64_t waves, int64_t totalRows,
                                            bool splitToken0, const VectorCoreIds& ids)
{
    using L = Layout<D>;
    const int64_t token = (wave - FusedWavePlan::Lead) * WaveTokens + ids.tokOff + 1;
    if (token < totalRows) {
        LoadX2<D>(x2Full, token, L::XBufferBase(1));
        if (!splitToken0 && wave - FusedWavePlan::Lead < waves - L::CleanTailWaves) {
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(1);
        }
    }
}

struct FrontHandoff {
    static constexpr int None = 0;
    static constexpr int PrefetchSecond = 1;
    static constexpr int StageReadout = 2;
};

template <int D, bool PackPhi = false, bool PrefetchReadoutEn = true, bool RetainPost = false,
          bool PhiPrePacked = false, bool FusedMidSum = false, bool BypassHout = false, bool AsyncInit = false,
          bool TwoParts = false>
__attribute__((noinline)) __aicore__ void FrontVectorPhase(const FrontSources& front, __gm__ T* x2Full, int64_t wave,
                                                           int64_t waves, int64_t totalRows, bool hasRms0,
                                                           bool prepared, const VectorCoreIds& ids, PhiSource phi = {},
                                                           float normEps = 1.e-6f, int handoff = FrontHandoff::None,
                                                           __gm__ float* scratch = nullptr, int64_t preWave = 0,
                                                           bool splitToken0 = false,
                                                           const FrontAsyncInitArgs* asyncInit = nullptr)
{
    using L = Layout<D>;
    static_assert(!RetainPost || L::CanRetainPost);
    static_assert(!(RetainPost && FusedMidSum));
    static_assert(!PrefetchReadoutEn || L::UseDoubleX);
    static_assert(!(PackPhi && RetainPost));
    constexpr auto storage =
        !RetainPost ? PostStorage::Gm : (L::CanRetainAllMid ? PostStorage::KeepAll : PostStorage::KeepFirst);
    constexpr bool kHasFrontStore = storage != PostStorage::KeepAll;

    const int subSteps = L::SubSteps(ids.sub);
    const int64_t first = wave * WaveTokens + ids.tokOff;
    const int valid = ClampValid4(first, totalRows);
    auto* raw = RawUb<D>();
    auto* packed = UbAt<T>(L::PackedCoefBase);
    auto* input = UbAt<T>(L::HoutBase);
    auto* midSums = UbAt<float>(L::PackBase);
    auto* rstdOut = UbAt<float>(L::FrontRstdBase);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
    if (!prepared) {
        PrefetchCoef(raw, front.post, front.res, first, valid, 2);
        PrefetchHout<D>(front.x, first, valid, PhiPrePacked && !BypassHout && (waves <= L::CacheHWaves));
    }
    if constexpr (AsyncInit) {
        LoadFrontParams<L>(*asyncInit, true);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(1);
    }
    if constexpr (PackPhi) {
        if constexpr (PhiPrePacked) {
            BeginPhiPacked<D>(reinterpret_cast<__gm__ T*>(phi.data));
        } else {
            BeginPhiOnline<D>(phi);
        }
    }
    PublishPostCoefficients(raw, packed, Layout<D, false, false, TwoParts>::CoefBase, ids.sub, prepared);
    if constexpr (PrefetchReadoutEn) {
        if (wave >= FusedWavePlan::Lead) {
            Fence<AscendC::HardEvent::MTE3_MTE2, 5>();
            PrefetchReadout<D>(x2Full, wave, waves, totalRows, splitToken0, ids);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(3);
        }
    }
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
    PrepareRms0<D, TwoParts>(input, raw, hasRms0, normEps);
    if constexpr (AsyncInit) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(1);
        PrepareFrontParams<L>(hasRms0, true);
    }
    if constexpr (kHasFrontStore) {
        for (int s = 0; s < 2; ++s) {
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(s);
        }
    }
    for (int col = 0; col < L::FrontTiles; ++col) {
        if constexpr (PackPhi) {
            if ((col & 1) == 0 && (col >> 1) < subSteps) {
                if constexpr (PhiPrePacked) {
                    SubmitPhiPacked<D>(reinterpret_cast<__gm__ T*>(phi.data), col >> 1);
                } else {
                    SubmitPhiOnline<D, TwoParts>(phi, col >> 1);
                }
            }
        }
        RunPostColumn<L, FusedMidSum, storage>(x2Full, first, valid, col, col & 1, input, midSums);
        if constexpr (PrefetchReadoutEn) {
            if (splitToken0 && col == L::FrontTiles - 2) {
                Fence<AscendC::HardEvent::V_MTE2, 4>();
                const int64_t preTok = preWave * WaveTokens + ids.tokOff;
                if constexpr (L::K * sizeof(T) > L::kFrontCvHalfBytes) {
                    if (preTok < totalRows) {
                        LoadX2<D, L::kFrontCvHalfBytes / sizeof(T)>(x2Full, preTok, 0);
                    }
                } else {
                    if (preTok < totalRows) {
                        LoadX2<D>(x2Full, preTok, L::Token0FrontCvAddr);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(2);
                }
            }
        } else if constexpr (!L::UseDoubleX && !RetainPost && !FusedMidSum) {
            if (handoff == FrontHandoff::StageReadout && col == L::FrontTiles - 2) {
                Fence<AscendC::HardEvent::V_MTE2, 4>();
                const int64_t token1 = preWave * WaveTokens + ids.tokOff + 1;
                if (token1 < totalRows) {
                    LoadX2<D, L::kFrontCvHalfBytes / sizeof(T)>(x2Full, token1, 0);
                }
            }
        }
    }
    if constexpr (FusedMidSum) {
        Compute::Fused256::FinalizeMidRstd<D>(midSums, rstdOut, normEps);
    }
    if (handoff == FrontHandoff::PrefetchSecond) {
        Fence<AscendC::HardEvent::V_MTE2, 4>();
        const int64_t w1First = WaveTokens + ids.tokOff;
        const int w1Valid = ClampValid4(w1First, totalRows);
        PrefetchCoef(RawUb<D>(), front.post, front.res, w1First, w1Valid, 5);
        PrefetchHout<D>(front.x, w1First, w1Valid, PhiPrePacked && !BypassHout && (waves <= L::CacheHWaves));
    } else if (handoff == FrontHandoff::StageReadout) {
        Fence<AscendC::HardEvent::V_MTE2, 2>();
        if constexpr (L::UseDoubleX) {
            const int64_t token = preWave * WaveTokens + ids.tokOff;
            if (splitToken0) {
                if constexpr (L::K * sizeof(T) > L::kFrontCvHalfBytes) {
                    if (token < totalRows) {
                        constexpr int firstPart = L::kFrontCvHalfBytes / sizeof(T);
                        LoadX2<D, L::K - firstPart>(x2Full, token, L::kFrontCvHalfBytes, firstPart);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(2);
                }
            } else {
                if (token < totalRows) {
                    LoadX2<D>(x2Full, token, L::XBufferBase(0));
                    if (preWave < waves - L::CleanTailWaves) {
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(0);
                    }
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(2);
            }
        } else {
            const int64_t token1 = preWave * WaveTokens + ids.tokOff + 1;
            if (token1 < totalRows) {
                constexpr int firstPart = L::kFrontCvHalfBytes / sizeof(T);
                LoadX2<D, L::K - firstPart>(x2Full, token1, L::kFrontCvHalfBytes, firstPart);
                if (preWave < waves - L::CleanTailWaves) {
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(1);
                }
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(3);
        }
        StagePartials<D, PhiPrePacked, false, TwoParts>(scratch, static_cast<int>(preWave & 1), ids);
    }
    if constexpr (kHasFrontStore) {
        for (int s = 0; s < 2; ++s) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(s);
        }
    }
    if constexpr (PackPhi) {
        FinishPhiPack<D>();
    }
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);
    Fence<AscendC::HardEvent::V_MTE2, 4>();
}

template <int D>
MEGA_MHC_ARCH35_DEVICE void MidVectorPhase(__gm__ T* midInput, __gm__ T* x2Out, __gm__ float* gamma2, int64_t wave,
                                           int64_t totalRows, const VectorCoreIds& ids, float eps,
                                           bool overlapStagePartials = false)
{
    using L = Layout<D, false, true>;
    using Mid = MidLayout<D>;
    const int64_t first = wave * WaveTokens + ids.tokOff;

    if constexpr (L::CanRetainAllMid) {
        if (wave != 0) {
            auto* inverse = UbAt<float>(L::MidInverseBase);
            auto* gammaAll = UbAt<float>(Mid::GammaBase);
            LoadGamma<D, 4>(gammaAll, gamma2);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(4);
            for (int t = 0; t < 4; ++t) {
                auto* tile = UbAt<T>(L::RetainedPostRow(t));
                Compute::Fused256::ReduceMid<D>(tile, inverse + t, eps);
                if (t == 0) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(4);
                }
                ApplyAndStoreMid<D, 4>(x2Out, first + t, totalRows, tile, gammaAll, inverse + t, 0, t);
            }
            if (overlapStagePartials) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(1);
            }
            Fence<AscendC::HardEvent::MTE3_MTE2, 2>();
            return;
        }
    }
    if constexpr (L::CanRetainPost) {
        auto* inverse = UbAt<float>(L::MidInverseBase);
        auto* gammaHead012 = UbAt<float>(Mid::GammaBase);
        auto* gammaHead3 = UbAt<float>(L::OutBase);
        const bool retained = wave != 0;
        auto load = [&](int t) __aicore__ {
            const int bufIdx = 2 + t % 2;
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(bufIdx);
            if (first + t < totalRows) {
                LoadX2<D>(midInput, first + t, Mid::Token(retained, t));
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(bufIdx);
        };
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(2);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(3);
        if (retained) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(2);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(2);
        } else {
            load(0);
        }
        LoadGamma<D, 3>(gammaHead012, gamma2);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(4);
        LoadGamma<D>(gammaHead3, reinterpret_cast<__gm__ float*>(reinterpret_cast<__gm__ RmsWt*>(gamma2) + 3 * D));
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(5);
        for (int t = 0; t < 4; ++t) {
            const int bufIdx = 2 + t % 2;
            if (t + 1 < 4) {
                load(t + 1);
            }
            auto* tile = UbAt<T>(Mid::Token(retained, t));
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(bufIdx);
            Compute::Fused256::ReduceMid<D>(tile, inverse + t, eps);
            if (t == 0) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(4);
            }
            ApplyAndStoreMid<D, 3>(x2Out, first + t, totalRows, tile, gammaHead012, inverse + t);
            if (t == 0) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(5);
            }
            ApplyAndStoreMid<D, 1>(x2Out, first + t, totalRows, tile + 3 * D, gammaHead3, inverse + t, 3 * D);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(bufIdx);
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(3);
    } else {
        constexpr int H = Mid::Heads;
        constexpr int unitsPerToken = 4 / H;
        constexpr int totalUnits = 4 * unitsPerToken;
        auto* rstd = UbAt<float>(L::FrontRstdBase);
        auto* gammaHead01 = UbAt<float>(Mid::GammaBase);
        auto* gammaHead23 = UbAt<float>(Mid::Gamma23Base);
        LoadGamma<D, 2>(gammaHead01, gamma2);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(4);
        LoadGamma<D, 2>(gammaHead23, reinterpret_cast<__gm__ float*>(reinterpret_cast<__gm__ RmsWt*>(gamma2) + 2 * D));
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(5);
        auto loadUnit = [&](int unit) __aicore__ {
            const int t = unit / unitsPerToken;
            const int head = (unit % unitsPerToken) * H;
            const int bufIdx = unit & 1;
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(2 + bufIdx);
            if (first + t < totalRows) {
                LoadX2<D, H * D>(midInput, first + t, Mid::Unit(bufIdx), head * D);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(2 + bufIdx);
        };
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(2);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(3);
        loadUnit(0);
        for (int unit = 0; unit < totalUnits; ++unit) {
            const int t = unit / unitsPerToken;
            const int head = (unit % unitsPerToken) * H;
            const int bufIdx = unit & 1;
            if (unit + 1 < totalUnits) {
                loadUnit(unit + 1);
            }
            auto* ub = UbAt<T>(Mid::Unit(bufIdx));
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(2 + bufIdx);
            if (unit == 0) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(4);
            }
            if (unit == (2 / H)) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(5);
            }
            auto* pair = reinterpret_cast<__ubuf__ RmsWt*>(head < 2 ? gammaHead01 : gammaHead23);
            auto* gPtr = reinterpret_cast<__ubuf__ float*>(pair + (head & 1) * D);
            ApplyAndStoreMid<D, H>(x2Out, first + t, totalRows, ub, gPtr, rstd + t, head * D, bufIdx);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(2 + bufIdx);
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(3);
    }
}

template <bool WithMid, bool PhiPrePacked>
MEGA_MHC_ARCH35_DEVICE void PublishNextX2(bool cohortJoin, int cohortGen, const VectorCoreIds& ids, bool hasReadyWave,
                                          int64_t readyWave, bool cleanX2)
{
    // Early-wave writeback reuses the readout buffers, so keep its publication on the original fence chain.
    const bool publishOnStorePipe = !WithMid && PhiPrePacked && hasReadyWave && !cleanX2;
    if (cohortJoin) {
        const uint16_t id = PreCohortJoinIdGen(ids.group, cohortGen);
        AscendC::PipeBarrier<PIPE_MTE3>();
        ArrivePreCohortJoin(id);
        if (publishOnStorePipe) {
            AscendC::CrossCoreWaitFlag<0, PIPE_MTE3>(id);
        } else {
            AscendC::CrossCoreWaitFlag<0, PIPE_MTE2>(id);
        }
    } else if (publishOnStorePipe) {
        JoinVectorsMte3Only();
    } else {
        JoinVectors();
    }
    if (hasReadyWave) {
        if (!publishOnStorePipe) {
            Fence<AscendC::HardEvent::MTE2_V, 4>();
            Fence<AscendC::HardEvent::V_MTE3, 0>();
        }
        AscendC::CrossCoreSetFlag<Kernel::kPairSyncMode, PIPE_MTE3>(
            static_cast<uint16_t>(CvEvent::X2PublishedBase + static_cast<int>(readyWave & 1)));
        if (publishOnStorePipe) {
            Fence<AscendC::HardEvent::MTE3_MTE2, 0>();
        }
    }
}

template <int D, bool WithMid, bool PhiPrePacked = false, bool TwoParts = false>
MEGA_MHC_ARCH35_DEVICE void PreVectorPhase(const FrontSources& front, const ReadoutInputs& inputs,
                                           const ReadoutOutputs& outputs, const ReadoutParams& params, int64_t wave,
                                           int64_t waves, int64_t totalRows, bool partialsStaged, bool cohortJoin,
                                           bool splitToken0, int cohortGen, const VectorCoreIds& ids)
{
    using L = Layout<D, false, WithMid>;
    const int64_t readyWave = wave + FusedWavePlan::Lead;
    const bool hasShiftedPrevMix = (inputs.shiftedPrevMix != nullptr);
    const bool cleanX2 = (!WithMid && (wave < waves - L::CleanTailWaves)) ||
                         (WithMid && !L::CanRetainPost && (wave < waves - kMidCleanTailWaves));
    const int64_t nextFront = wave + FusedWavePlan::Prefetch;
    const bool carriedToken0 = !WithMid && (wave > 0) && (readyWave >= waves);
    const bool carryNextToken0 = !WithMid && (wave + 1 < waves) && (nextFront >= waves);
    const int64_t first = wave * WaveTokens + ids.tokOff;
    const int valid = ClampValid4(first, totalRows);
    auto collected = UbAt<float>(L::CollectBase);
    auto gates = UbAt<float>(L::GatesBase);
    auto aff = UbAt<float>(L::AffBase);
    auto prefetch = [&](int t) __aicore__ {
        const int s = t & 1;
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(2 + s);
        if (first + t < totalRows) {
            LoadX2<D>(inputs.x2, first + t, L::XBufferBase(s));
            if (cleanX2) {
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(s);
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(2 + s);
    };
    const bool prefetchedByFront = !WithMid && partialsStaged && (wave < waves - FusedWavePlan::Lead);
    const bool earlyToken2 = prefetchedByFront && splitToken0;
    const bool earlyCleanNonSplit = !L::UseDoubleX && prefetchedByFront && cleanX2;
    using Writer = ReadoutWriter<D, WithMid>;
    auto prefetchNextHout = [&]() __aicore__ {
        const int64_t nextToken = nextFront * WaveTokens + ids.tokOff;
        PrefetchHout<D>(front.x, nextToken, ClampValid4(nextToken, totalRows),
                        !WithMid && PhiPrePacked && (waves <= L::CacheHWaves));
    };
    Writer::PrimeRows();
    if (prefetchedByFront) {
        if constexpr (!L::UseDoubleX) {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(2);
            prefetch(0);
        }
    } else {
        if (!carriedToken0) {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(2);
            prefetch(0);
        }
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(3);
        prefetch(1);
    }
    if (!partialsStaged) {
        StagePartials<D, PhiPrePacked, WithMid, TwoParts>(inputs.scratch, static_cast<int>(wave & 1), ids);
    }
    const bool hasReadyWave = readyWave >= 0 && readyWave < waves;
    PublishNextX2<WithMid, PhiPrePacked>(cohortJoin, cohortGen, ids, hasReadyWave, readyWave, cleanX2);
    if (hasReadyWave) {
        if (earlyToken2 && cleanX2) {
            if (first < totalRows) {
                StoreX2<D>(inputs.x2, first, UbAt<uint16_t>(L::Token0FrontCvAddr));
            }
            if (first + 1 < totalRows) {
                StoreX2<D>(inputs.x2, first + 1, UbAt<uint16_t>(L::XBufferBase(1)));
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(3);
        } else if constexpr (!L::UseDoubleX) {
            if (earlyCleanNonSplit) {
                if (first < totalRows) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(0);
                    StoreX2<D>(inputs.x2, first, UbAt<uint16_t>(L::XBufferBase(0)));
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(4);
                }
                if (first + 1 < totalRows) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(1);
                    StoreX2<D>(inputs.x2, first + 1, UbAt<uint16_t>(L::XBufferBase(1)));
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(5);
                }
            }
        }
    }
    GatherGateInputs<D>(collected, inputs, wave, first, valid, ids);
    Fence<AscendC::HardEvent::MTE2_V, 4>();
    if (nextFront < waves) {
        const int64_t nextToken = nextFront * WaveTokens + ids.tokOff;
        const int nextValid = ClampValid4(nextToken, totalRows);
        PrefetchCoef(RawUb<D>(), front.post, front.res, nextToken, nextValid, 5);
    }
    if (earlyToken2) {
        if (first + 2 < totalRows) {
            LoadX2<D>(inputs.x2, first + 2, L::XBufferBase(0));
            if (cleanX2) {
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(0);
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(1);
    }
    const Writer writer{outputs.y, outputs.yQuant, outputs.yScale};
    const uint16_t deferred = DeferredSinkhornRounds<D>(params.numSinkhornIters);
    WriteGates<D, !WithMid && PhiPrePacked, 4U>(collected, aff, gates, outputs, first, valid, params, deferred);
    if (deferred == 0U) {
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(1);
    }
    for (int t = 0; t < 4; ++t) {
        const int s = t & 1;
        const bool token0InFrontCv = (t == 0) && earlyToken2;
        const bool holdBuffer0 = token0InFrontCv;
        auto in = UbAt<uint16_t>(token0InFrontCv ? L::Token0FrontCvAddr : L::XBufferBase(s));
        auto result = writer.Result(s);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>((earlyToken2 && t == 2) ? 1 : (2 + s));
        writer.AcquireRow(s);
        if (cleanX2 && first + t < totalRows && ((!earlyToken2 && !earlyCleanNonSplit) || t >= 2)) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(s);
            StoreX2<D>(inputs.x2, first + t, in);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(4 + s);
        }
        auto *rho = ReadoutToken < D, L, 4U,
             L::ReuseFront ? 4 : 1 > (in, gates, result, t, hasShiftedPrevMix, params, deferred, outputs, first, valid);
        if (cleanX2) {
            if (earlyToken2 && t == 1) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(3);
            } else if (first + t < totalRows && (!earlyToken2 || t >= 2)) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(4 + s);
            }
        }
        if (!holdBuffer0) {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(2 + s);
        }

        if (t == 2) {
            if (nextFront < waves) {
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(2);
                if constexpr (!L::ReuseFront) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(1);
                }
                prefetchNextHout();
            } else if (carryNextToken0) {
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(2);
                const int64_t nextTok0 = first + WaveTokens;
                if (nextTok0 < totalRows) {
                    LoadX2<D>(inputs.x2, nextTok0, L::XBufferBase(0));
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(2);
            }
        }

        if (t + 2 < 4 && !holdBuffer0) {
            prefetch(t + 2);
        }
        writer.Store(first + t, totalRows, s, result, rho);
    }
    if (L::ReuseFront || nextFront >= waves) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(1);
    }
    for (int s = 0; s < 2; ++s) {
        if (s != 0 || (nextFront >= waves && !carryNextToken0)) {
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(2 + s);
        }
        writer.DrainRow(s);
    }
    Fence<AscendC::HardEvent::V_MTE2, 4>();
}

template <int D, bool WithMid, bool PhiPrePacked = false, bool TwoParts = false>
__attribute__((noinline)) __aicore__ void RunVector(
    __gm__ T* h, __gm__ float* post, __gm__ float* res, __gm__ float* gamma0, __gm__ float* affine,
    __gm__ float* gamma1, __gm__ float* gamma2, __gm__ float* shiftedPrevMix, __gm__ T* out, __gm__ float* postNew,
    __gm__ float* resNew, __gm__ float* preNew, __gm__ float* scratch, int64_t totalRows, PhiSource phi,
    __gm__ float* bias, __gm__ T* x2Full, float normEps, float mhcPreNormEps, float hcEps, float hcPostScale,
    float sinkhornEps, uint32_t numSinkhornIters, GM_ADDR yQuant, GM_ADDR yScale)
{
    using L = Layout<D>;
    const bool hasRms0 = (gamma0 != nullptr);
    const int64_t waves = (totalRows + WaveTokens - 1) / WaveTokens;
    const bool cohortJoin = (!WithMid) || (waves > kMidCleanTailWaves);
    const auto ids = VectorAssignment();
    OpenVectorCredits();
    const FrontSources front{h, post, res};
    const FrontAsyncInitArgs staticParams{gamma0, affine, bias};
    if constexpr (WithMid) {
        if constexpr (L::UseDoubleX) {
            LoadGamma<D>(UbAt<float>(L::Gamma1Base), gamma1);
        }
        LoadFrontParams<L>(staticParams, true);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(1);
        PrepareFrontParams<L>(hasRms0, true);
    }

    constexpr bool kFusedMidSum = WithMid && !L::CanRetainPost;
    constexpr bool kPrefetchReadout = L::UseDoubleX && !WithMid;
    constexpr bool kRetainPost = L::CanRetainPost && WithMid;

    if constexpr (!WithMid) {
        FrontVectorPhase<D, !PhiPrePacked, false, false, PhiPrePacked, false, false, true, TwoParts>(
            front, x2Full, 0, waves, totalRows, hasRms0, false, ids, phi, normEps,
            waves >= FusedWavePlan::Lead ? FrontHandoff::PrefetchSecond : FrontHandoff::None, nullptr, 0, false,
            &staticParams);
        PublishX2Mte3Only(0);
        LoadGamma<D>(UbAt<float>(L::Gamma1Base), gamma1);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(kPublishFenceEventId);
    } else {
        FrontVectorPhase<D, !PhiPrePacked, false, false, PhiPrePacked, kFusedMidSum, true, false, TwoParts>(
            front, x2Full, 0, waves, totalRows, hasRms0, false, ids, phi, normEps);
        if constexpr (!L::UseDoubleX) {
            Fence<AscendC::HardEvent::MTE3_MTE2, kPublishFenceEventId>();
            LoadGamma<D>(UbAt<float>(L::Gamma1Base), gamma1);
            Fence<AscendC::HardEvent::MTE2_V, kPublishFenceEventId>();
        }
        MidVectorPhase<D>(x2Full, x2Full, gamma2, 0, totalRows, ids, normEps, false);
        if (waves >= FusedWavePlan::Lead) {
            Fence<AscendC::HardEvent::V_MTE2, 4>();
            const int64_t w1First = WaveTokens + ids.tokOff;
            const int w1Valid = ClampValid4(w1First, totalRows);
            PrefetchCoef(RawUb<D>(), post, res, w1First, w1Valid, 5);
            PrefetchHout<D>(h, w1First, w1Valid);
        }
        PublishX2Mte3Only(0);
    }

    if (waves >= FusedWavePlan::Lead) {
        FrontVectorPhase<D, false, kPrefetchReadout, kRetainPost, PhiPrePacked, kFusedMidSum, WithMid, false, TwoParts>(
            front, x2Full, 1, waves, totalRows, hasRms0, true, ids, {}, normEps);
        if constexpr (WithMid) {
            MidVectorPhase<D>(x2Full, x2Full, gamma2, 1, totalRows, ids, normEps, false);
            PublishX2Mte3Only(1);
        } else {
            JoinVectorsMte3Only();
            AscendC::CrossCoreSetFlag<Kernel::kPairSyncMode, PIPE_MTE3>(
                static_cast<uint16_t>(CvEvent::X2PublishedBase + 1));
        }
    }
    constexpr int generations = kCohortWrapGen + 1;
    const int cohortGens = (waves < generations) ? static_cast<int>(waves) : generations;
    if (cohortJoin) {
        for (int gen = 0; gen < cohortGens; ++gen) {
            ArrivePreCohortJoin(PreCohortJoinIdGen(ids.peerGroup, gen));
        }
    }
    if constexpr (!WithMid) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(kPublishFenceEventId);
    }
    int cohortGen = 0;
    const ReadoutInputs inputs{scratch, shiftedPrevMix, x2Full};
    const ReadoutOutputs outputs{out, postNew, resNew, shiftedPrevMix != nullptr ? preNew : nullptr, yQuant, yScale};
    const ReadoutParams params{normEps, mhcPreNormEps, hcEps, hcPostScale, sinkhornEps, numSinkhornIters};
    int prevCohortGen = kCohortWrapGen;
    for (int64_t w = 0; w < waves; ++w) {
        const bool pairedFront = w + FusedWavePlan::Lead < waves;
        const bool splitToken0 = !WithMid && L::UseDoubleX && pairedFront && (w + FusedWavePlan::Prefetch < waves);
        if (pairedFront) {
            if constexpr (!WithMid) {
                FrontVectorPhase<D, false, kPrefetchReadout, false, PhiPrePacked, false, false, false, TwoParts>(
                    front, x2Full, w + FusedWavePlan::Lead, waves, totalRows, hasRms0, w != 0, ids, {}, normEps,
                    FrontHandoff::StageReadout, scratch, w, splitToken0);
            } else {
                FrontVectorPhase<D, false, false, kRetainPost, PhiPrePacked, kFusedMidSum, true, false, TwoParts>(
                    front, x2Full, w + FusedWavePlan::Lead, waves, totalRows, hasRms0, w != 0, ids, {}, normEps);
                StagePartials<D, PhiPrePacked, true, TwoParts>(scratch, static_cast<int>(w & 1), ids);
                if constexpr (L::CanRetainAllMid) {
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(1);
                    MidVectorPhase<D>(x2Full, x2Full, gamma2, w + FusedWavePlan::Lead, totalRows, ids, normEps, true);
                } else {
                    Fence<AscendC::HardEvent::MTE3_V, 0>();
                    Fence<AscendC::HardEvent::MTE3_MTE2, 1>();
                    MidVectorPhase<D>(x2Full, x2Full, gamma2, w + FusedWavePlan::Lead, totalRows, ids, normEps, false);
                }
            }
        }
        PreVectorPhase<D, WithMid, PhiPrePacked, TwoParts>(front, inputs, outputs, params, w, waves, totalRows,
                                                           pairedFront, cohortJoin, splitToken0, cohortGen, ids);
        if (cohortJoin && w >= 1 && w + FusedWavePlan::Lead < waves) {
            const uint16_t id = PreCohortJoinIdGen(ids.peerGroup, prevCohortGen);
            AscendC::CrossCoreWaitFlag<0, PIPE_MTE3>(id);
            ArrivePreCohortJoin(id);
        }
        prevCohortGen = cohortGen;
        if (++cohortGen == generations) {
            cohortGen = 0;
        }
    }
    if (cohortJoin) {
        for (int gen = 0; gen < cohortGens; ++gen) {
            AscendC::CrossCoreWaitFlag<0, PIPE_MTE3>(PreCohortJoinIdGen(ids.peerGroup, gen));
        }
    }

    DrainVectorCredits();
}

template <int D, bool WithMid, bool PhiPrePacked, bool TwoParts>
MEGA_MHC_ARCH35_DEVICE void DispatchFused256D(GM_ADDR x, GM_ADDR residual, GM_ADDR postMix, PhiSource fn,
                                              GM_ADDR mixScales, GM_ADDR mixBases, GM_ADDR gamma1, GM_ADDR combResMix,
                                              GM_ADDR shiftedPrevMix, GM_ADDR gamma0, GM_ADDR gamma2, GM_ADDR x2Out,
                                              GM_ADDR postOut, GM_ADDR resOut, GM_ADDR preOut, GM_ADDR y,
                                              __gm__ float* partial, int64_t totalRows, const MegaMhcTilingData& data,
                                              GM_ADDR yQuant, GM_ADDR yScale)
{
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
    auto* residualGm = reinterpret_cast<__gm__ T*>(residual);
    auto* x2Gm = reinterpret_cast<__gm__ T*>(x2Out);
    auto* phiGm = reinterpret_cast<__gm__ T*>(fn.data);
    constexpr bool deepFront = !WithMid && Layout<D, false, false, TwoParts>::CanPrefetchThird;
    ProcessCubeWaves<Layout<D, deepFront, false, TwoParts>, PhiPrePacked>(residualGm, x2Gm, phiGm, totalRows);
#else
    (void)residual;
    RunVector<D, WithMid, PhiPrePacked, TwoParts>(
        reinterpret_cast<__gm__ T*>(x), reinterpret_cast<__gm__ float*>(postMix),
        reinterpret_cast<__gm__ float*>(combResMix), reinterpret_cast<__gm__ float*>(gamma0),
        reinterpret_cast<__gm__ float*>(mixScales), reinterpret_cast<__gm__ float*>(gamma1),
        reinterpret_cast<__gm__ float*>(gamma2), reinterpret_cast<__gm__ float*>(shiftedPrevMix),
        reinterpret_cast<__gm__ T*>(y), reinterpret_cast<__gm__ float*>(postOut),
        reinterpret_cast<__gm__ float*>(resOut), reinterpret_cast<__gm__ float*>(preOut), partial, totalRows, fn,
        reinterpret_cast<__gm__ float*>(mixBases), reinterpret_cast<__gm__ T*>(x2Out), data.normEps, data.mhcPreNormEps,
        data.hcEps, data.hcPostScale, data.sinkhornEps, data.numSinkhornIters, yQuant, yScale);
#endif
}

/** Process 256-token waves with online/pre-packed 2BF16 or 3BF16 projection. Host tiling selects supported widths. */
template <bool WITH_MID, bool PhiPrePacked = false, bool TwoParts = true>
__aicore__ inline void RunFused256Schedule(GM_ADDR hOut, GM_ADDR residual, GM_ADDR hPost, PhiSource phi, GM_ADDR alpha,
                                           GM_ADDR bias, GM_ADDR gamma1, GM_ADDR hRes, GM_ADDR shiftedPrevMix,
                                           GM_ADDR gamma0, GM_ADDR gamma2, GM_ADDR x2Out, GM_ADDR hPostNew,
                                           GM_ADDR hResNew, GM_ADDR hPreNew, GM_ADDR hInPrime,
                                           __gm__ uint8_t* workspace, const MegaMhcTilingData& tiling, GM_ADDR yQuant,
                                           GM_ADDR yScale)
{
    auto* partial = reinterpret_cast<__gm__ float*>(workspace + tiling.partialMmOffset);
    const int64_t totalRows = static_cast<int64_t>(tiling.totalRows);
    const bool hasUnquant = Kernel::HasUnquantizedOutput(tiling.outputMode);
    const bool hasQuant = Kernel::HasMxFp8Output(tiling.outputMode);
    Fused256Policy::CompiledWidths::Dispatch(tiling.d, [&](auto width) __aicore__ {
        DispatchFused256D<decltype(width)::Value, WITH_MID, PhiPrePacked, TwoParts>(
            hOut, residual, hPost, phi, alpha, bias, gamma1, hRes, shiftedPrevMix, gamma0, gamma2, x2Out, hPostNew,
            hResNew, hPreNew, hasUnquant ? hInPrime : nullptr, partial, totalRows, tiling, hasQuant ? yQuant : nullptr,
            hasQuant ? yScale : nullptr);
    });
}

} // namespace MegaMhc::Schedule::Fused256

#endif // OPS_TRANSFORMER_MHC_MEGA_MHC_ARCH35_SCHEDULE_3BF16_FUSED256_H
