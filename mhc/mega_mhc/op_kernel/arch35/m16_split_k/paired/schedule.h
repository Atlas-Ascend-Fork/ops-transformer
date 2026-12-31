/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#pragma once
#if defined(__DAV_C310_CUBE__)
#include "cube.h"
#elif defined(__DAV_C310_VEC__)
#include "../producer.h"
#include "vector.h"
#endif

namespace MegaMhc::Schedule::M16SplitKPaired {
template <typename FnT, bool PairedTail, bool SkipRms0, bool Fixed, bool WithMid, bool TwoParts>
__aicore__ inline void Run(GM_ADDR x, GM_ADDR residual, GM_ADDR postMix, GM_ADDR fn, GM_ADDR mixScales,
                           GM_ADDR mixBases, GM_ADDR rmsNorm1Weight, GM_ADDR combResMix, GM_ADDR rmsNorm0Weight,
                           GM_ADDR rmsNormMidWeight, GM_ADDR newResidual, GM_ADDR newPostMix, GM_ADDR newCombResMix,
                           GM_ADDR y, GM_ADDR yQuant, GM_ADDR yScale, GM_ADDR workspaceGM, GM_ADDR tilingGM)
{
#if defined(__DAV_C310_CUBE__) || defined(__DAV_C310_VEC__)
    auto* x2 = reinterpret_cast<__gm__ T*>(newResidual);
    const auto* params = reinterpret_cast<__gm__ const MegaMhcTilingData*>(tilingGM);
    constexpr bool OnlinePhi = AscendC::IsSameType<FnT, float>::value;
    constexpr bool EffectiveTwoParts = OnlinePhi || TwoParts;
    constexpr int B = config::Batch;
    constexpr bool syncPhiWithCoef = OnlinePhi && !PairedTail;
    const int batch = PairedTail ? params->totalRows : B;
    const bool paired = PairedTail && Fixed && batch > B;
#if defined(__DAV_C310_CUBE__)
    (void)x;
    (void)postMix;
    (void)mixScales;
    (void)mixBases;
    (void)rmsNorm1Weight;
    (void)combResMix;
    (void)rmsNorm0Weight;
    (void)rmsNormMidWeight;
    (void)newPostMix;
    (void)newCombResMix;
    (void)y;
    (void)yQuant;
    (void)yScale;
    (void)workspaceGM;
    if constexpr (OnlinePhi && !syncPhiWithCoef) {
        wait_vectors<PIPE_MTE1>(event::PhiReady);
    }
    auto* resData = reinterpret_cast<__gm__ T*>(residual);
    auto* weights = reinterpret_cast<__gm__ T*>(fn);
    if (paired) {
        if (batch == 2 * B) {
            cube<true, WithMid, EffectiveTwoParts, OnlinePhi>(resData, weights, x2, 2 * B);
        } else {
            cube<true, WithMid, EffectiveTwoParts, OnlinePhi>(resData, weights, x2, batch);
        }
    } else {
        cube<false, WithMid, EffectiveTwoParts, OnlinePhi>(resData, weights, x2, batch);
    }
#else
    (void)residual;
    if constexpr (OnlinePhi) {
        constexpr int cols = SplitSpan / 2;
        const int firstK = AscendC::GetBlockIdx() * cols;
        const int offset = AscendC::GetSubBlockIdx() * cols * Projection<EffectiveTwoParts>::Columns * sizeof(T);
        M16SplitK::PackTwoPartSlice<false, syncPhiWithCoef>(reinterpret_cast<__gm__ float*>(fn) + firstK, K, cols,
                                                            PhiBase + offset, EVENT_ID0, EVENT_ID0);
        if constexpr (!syncPhiWithCoef) {
            AscendC::CrossCoreSetFlag<PairMode, PIPE_MTE3>(event::PhiReady);
        }
    } else {
        (void)fn;
    }
    const int first = AscendC::GetBlockIdx() * 2;
    auto* scratch = reinterpret_cast<__gm__ float*>(AscendC::GetUserWorkspace(workspaceGM));
    auto* gamma = reinterpret_cast<__gm__ float*>(rmsNorm1Weight);
    auto* prime = reinterpret_cast<__gm__ T*>(yQuant);
    auto* scalesOut = reinterpret_cast<__gm__ uint8_t*>(yScale);
    auto* result = reinterpret_cast<__gm__ T*>(y);
    auto* outPost = reinterpret_cast<__gm__ float*>(newPostMix);
    auto* outRes = reinterpret_cast<__gm__ float*>(newCombResMix);
    auto* h = reinterpret_cast<__gm__ T*>(x);
    auto* postVec = reinterpret_cast<__gm__ float*>(postMix);
    auto* resMix = reinterpret_cast<__gm__ float*>(combResMix);
    auto* g0 = reinterpret_cast<__gm__ float*>(rmsNorm0Weight);
    auto* alpha = reinterpret_cast<__gm__ float*>(mixScales);
    auto* beta = reinterpret_cast<__gm__ float*>(mixBases);
    auto* mid = reinterpret_cast<__gm__ float*>(rmsNormMidWeight);
    using front::Group;
    const auto slice = front_slice<WithMid>();
    auto runPair = [&](int tail) __aicore__ {
        front::vector<false, WithMid, Group::First>(h, postVec, resMix, g0, x2, slice, alpha, beta, B, params->normEps,
                                                    mid, scratch, gamma);
        if (tail != B) {
            AscendC::PipeBarrier<PIPE_ALL>();
        }
        front::vector<false, WithMid, Group::Last>(h + B * D, postVec + B * 4, resMix + B * 16, g0, x2 + B * K, slice,
                                                   alpha, beta, tail, params->normEps, mid,
                                                   scratch + B * Splits * Fields);
        pre::load_x2(x2, first, 0);
        AscendC::CrossCoreSetFlag<PairMode, PIPE_MTE3>(event::Pre);
        pre::vector<true, EffectiveTwoParts, Group::First>(x2, prime, outPost, outRes, scratch, gamma, first, scalesOut,
                                                           B, params, result, tail);
        pre::vector<true, EffectiveTwoParts, Group::Last>(
            x2 + B * K, prime ? prime + B * D / 2 : nullptr, outPost + B * 4, outRes + B * 16,
            scratch + B * Splits * Fields, gamma, first, scalesOut ? scalesOut + B * (D / 32) : nullptr, tail, params,
            result ? result + B * D : nullptr);
    };
    if (paired) {
        if (batch == 2 * B) {
            runPair(B);
        } else {
            runPair(batch - B);
        }
    } else {
        AscendC::CrossCoreSetFlag<PairMode, PIPE_V>(event::Pre);
        front::vector<SkipRms0, WithMid, Group::Single>(h, postVec, resMix, g0, x2, slice, alpha, beta, batch,
                                                        params->normEps, mid, scratch);
        pre::vector<Fixed, EffectiveTwoParts>(x2, prime, outPost, outRes, scratch, gamma, first, scalesOut, batch,
                                              params, result);
    }
#endif
    AscendC::PipeBarrier<PIPE_ALL>();
#endif
}
} // namespace MegaMhc::Schedule::M16SplitKPaired
#undef MHC_MX_DEVICE
#undef MHC_MX_SIMD
#undef MHC_MX_VF
