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
#include "device.h"

namespace MegaMhc::Schedule::M16SplitKPaired {
constexpr int K = config::InputWidth, Splits = config::SplitK;
constexpr int Step = 128, SplitSpan = K / Splits, PreSteps = SplitSpan / Step;
constexpr int Half = config::Batch / 2, PanelTokens = 16, Panels = config::Batch / PanelTokens;
constexpr int FrontTokens = 4, Fields = 32, FrontColumns = 5;
constexpr int IngressK = 256, IngressSlots = 3, FirstMHalfPanels = Half / PanelTokens;
template <bool TwoParts>
using Projection = Compute::Fused256::ProjectionShape<TwoParts>;

namespace event {
constexpr int CoefReady = 0, CoefFree = 2, PhiReady = 3, Pre = 4, FrontBase = 8, X2Published = 12;
constexpr int JoinAllPartials = 8, JoinX2 = 9, JoinX2Prefix = 10, JoinLowerPartials = 11;
constexpr int JoinMid = 12;
constexpr int X2PrefixReady = 13, FirstCubeX2Ready = 15;
constexpr int IngressBase = 4, X2FirstSuffix = 7, SecondMHalfL0AReady = 3;
} // namespace event

// UB offsets are byte addresses within each AIV.
constexpr int FrontCvSlotBytes = 16 * 512 * sizeof(float);
constexpr int FrontCvPitch = FrontCvSlotBytes + 256, PreCvBase = 4 * 16640;
constexpr int PreCvBytes = 24576;
constexpr int Gamma0Base = PreCvBase + PreCvBytes, Gamma1Base = Gamma0Base + D * 4;
constexpr int AffBase = Gamma1Base + D * 4, RawBase = AffBase + 512;
constexpr int HoutBase = RawBase + 1024 + 1536;
constexpr int PackedCoefBase = HoutBase + 2 * D * 4, OutputBase = PackedCoefBase + 2 * 2 * D * 2;
constexpr int TailReadoutBytes = K * sizeof(T);
constexpr int CollectBytes = 8192, GatesBytes = 1024;
constexpr int CollectBase = TailReadoutBytes, GatesBase = CollectBase + CollectBytes;
constexpr int OutBase = HoutBase + CollectBytes + GatesBytes + 2 * TailReadoutBytes;
constexpr int OutputSlotBytes = 16 * 512 * sizeof(T);
static_assert(OutputBase + 2 * OutputSlotBytes <= 248 * 1024);
static_assert(OutBase + 2 * D * sizeof(T) <= 248 * 1024);
static_assert(PreCvBase + OutputSlotBytes <= Gamma0Base);
static_assert(2 * FrontCvPitch <= PreCvBase);
static_assert(FrontCvSlotBytes < CollectBase && GatesBase + GatesBytes <= PreCvBase);
static_assert(HoutBase + TailReadoutBytes == PackedCoefBase);
static_assert(HoutBase + 2 * TailReadoutBytes == OutputBase);
static_assert(2 * Splits * Fields * sizeof(float) <= Gamma1Base - Gamma0Base);

// L1 addresses are byte offsets. Each 64 KiB residual slot becomes an X2 slot.
constexpr int PhiBase = 128 * 1024, CoefBase = 232 * 1024;
constexpr int MaxPhiTileBytes = Step * Projection<false>::Columns * sizeof(T);
static_assert(PhiBase + PreSteps * MaxPhiTileBytes <= CoefBase && CoefBase + 3072 <= 256 * 1024);
static_assert(PreSteps == 5 && IngressK == 2 * Step);

MHC_MX_DEVICE int l1_slot(int slot)
{
    constexpr int bankBytes = 256 * 1024;
    constexpr int firstSlotOffset = 64 * 1024;
    return slot == IngressSlots - 1 ? bankBytes : firstSlotOffset + slot * bankBytes;
}

MHC_MX_DEVICE int valid_rows(int batch, int first, int width)
{
    const int left = batch - first;
    return left <= 0 ? 0 : (left < width ? left : width);
}

struct FrontSlice {
    int token;
    int first_column;
};

template <bool WithMid>
MHC_MX_DEVICE FrontSlice front_slice()
{
    const int core = Fused256::MixBlockIdx();
    if constexpr (WithMid) {
        return {core * FrontTokens, 0};
    }
    return {(core % 16) * 2 * FrontTokens, (core / 16) * FrontColumns};
}

MHC_MX_DEVICE __ubuf__ float* front_cv(int slot)
{
    return reinterpret_cast<__ubuf__ float*>(uint64_t(slot * FrontCvPitch));
}

MHC_MX_DEVICE __ubuf__ float* pre_cv()
{
    return reinterpret_cast<__ubuf__ float*>(uint64_t(PreCvBase));
}

MHC_MX_DEVICE int partial_offset(int split, int token)
{
    const int sub = (token / 8) % 2;
    const int slab = (split / 16 * 2 + sub) * 16 + split % 16;
    const int row = token / PanelTokens * 8 + token % 8;
    return (slab * Half + row) * Fields;
}
} // namespace MegaMhc::Schedule::M16SplitKPaired
