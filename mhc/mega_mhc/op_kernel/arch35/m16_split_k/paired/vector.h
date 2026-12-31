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
#include "add_h0_native.h"
#include "front_vf.h"
#include "mid.h"
#include "fp8_readout.h"
#include "partials_vf.h"
#include "sinkhorn.h"
#include "../../mega_mhc_common.h"
#include "../../compute/mega_mhc_sinkhorn.h"

namespace MegaMhc::Schedule::M16SplitKPaired {
MHC_MX_DEVICE void load_f32(__ubuf__ float* dst, __gm__ float* src, int elements)
{
    Fused256::CopyGmToUb(dst, src, 1, elements * sizeof(float));
}

template <pipe_t Pipe, int Id>
MHC_MX_DEVICE void join()
{
    AscendC::CrossCoreSetFlag<0, Pipe>(Id);
    AscendC::CrossCoreWaitFlag<0, Pipe>(Id);
}

namespace front {
MHC_MX_DEVICE void store_x2(__gm__ T* x2, __ubuf__ T* output, int token, int column, int count)
{
#pragma unroll
    for (int frame = 0; frame < 2; ++frame) {
        const int offset = (column + FrontColumns * frame) * SubTile;
        Fused256::CopyUbToGm(x2 + token * K + offset, output + frame * HalfTile, count * config::Heads,
                             SubTile * sizeof(T), 0, (D - SubTile) * sizeof(T));
    }
}

__simd_vf__ inline void identity_rms0_vf(__ubuf__ float* gamma, __ubuf__ float* rho)
{
    using namespace AscendC;
    Reg::RegTensor<float> ones;
    auto full = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    Reg::Duplicate(ones, 1.f, full);
    Reg::StoreAlign(rho, ones, full);
    for (uint16_t i = 0; i < uint16_t(MidSpan / 64); ++i) {
        Reg::StoreAlign(gamma + i * 64, ones, full);
    }
}

MHC_MX_DEVICE void identity_rms0(__ubuf__ float* gamma, __ubuf__ float* rho)
{
    asc_vf_call<identity_rms0_vf>(gamma, rho);
}

MHC_MX_DEVICE void load_affine(__gm__ float* alpha, __gm__ float* bias)
{
    auto* affine = reinterpret_cast<__ubuf__ float*>(uint64_t(AffBase));
    load_f32(affine, alpha, 3);
    load_f32(affine + 64, bias, 24);
}

MHC_MX_DEVICE void drain_post()
{
    constexpr int postSlots = 3;
    for (int slot = 0; slot < postSlots; ++slot) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(slot);
    }
}

template <pipe_t Pipe, bool Prefix>
MHC_MX_DEVICE void publish_x2()
{
    join<Pipe, Prefix ? event::JoinX2Prefix : event::JoinX2>();
    AscendC::CrossCoreSetFlag<PairMode, Pipe>(Prefix ? event::X2PrefixReady : event::X2Published);
}

template <bool Prefix>
MHC_MX_DEVICE void publish_column(__gm__ T* x2, __ubuf__ T* out, int first, int tile, int valid, int column)
{
    if (valid)
        store_x2(x2, out, first, tile, valid);
    if (Prefix && column == 2) {
        Fused256::FenceId<AscendC::HardEvent::MTE3_MTE2>(7);
        publish_x2<PIPE_MTE2, true>();
    }
}

MHC_MX_DEVICE int column_offset(int column)
{
    constexpr int swapFrameBit = 2;
    return column == FrontColumns - 1 ? column : (column ^ swapFrameBit);
}

enum class Group {
    Single,
    First,
    Last
};

MHC_MX_DEVICE void mid_exchange(__gm__ float* scratch, __ubuf__ float* sums, float eps)
{
    const int lane = AscendC::GetBlockIdx();
    mid_total(sums);
    Fused256::FenceId<AscendC::HardEvent::V_MTE3>(1);
    Fused256::CopyUbToGm(scratch + lane * Fields, sums, 1, FrontTokens * sizeof(float));
    AscendC::CrossCoreSetFlag<1, PIPE_MTE3>(event::JoinMid);
    AscendC::CrossCoreWaitFlag<1, PIPE_MTE2>(event::JoinMid);
    load_f32(sums + SumPitch, scratch + (lane ^ 1) * Fields, FrontTokens);
    Fused256::FenceId<AscendC::HardEvent::MTE2_V>(1);
    mid_inverse(sums, eps);
}

template <bool SkipRms0, bool WithMid, Group Phase>
MHC_MX_DEVICE void vector(__gm__ T* h, __gm__ float* post, __gm__ float* res, __gm__ float* gamma0, __gm__ T* x2,
                          FrontSlice slice, __gm__ float* alpha, __gm__ float* bias, int batch, float normEps,
                          __gm__ float* mid, __gm__ float* scratch, __gm__ float* readoutGamma = nullptr)
{
    constexpr bool reuse = Phase == Group::Last;
    constexpr bool prefix = Phase == Group::Single;
    if (slice.token >= batch) {
        if constexpr (reuse && !WithMid) {
            drain_post();
            Fused256::FenceId<AscendC::HardEvent::MTE3_MTE2>(7);
        }
        if constexpr (prefix) {
            load_affine(alpha, bias);
            publish_x2<PIPE_MTE2, true>();
        }
        publish_x2<PIPE_MTE3, false>();
        return;
    }
    for (int slot = 0; slot < 2; ++slot) {
        AscendC::CrossCoreSetFlag<PairMode, PIPE_V>(event::FrontBase + slot);
    }
    const int sub = AscendC::GetSubBlockIdx();
    const int firstColumn = WithMid ? sub * FrontColumns : slice.first_column;
    const int d = firstColumn * 2 * SubTile;
    auto* gamma = reinterpret_cast<__ubuf__ float*>(uint64_t(Gamma0Base));
    if constexpr (!SkipRms0 && !reuse)
        load_f32(gamma + d, gamma0 + d, D / 2);

    const int logical = slice.token + (WithMid ? 0 : sub * FrontTokens);
    const int valid = batch == config::Batch ? FrontTokens : valid_rows(batch, logical, FrontTokens);
    const int first = valid ? logical : 0;
    const int count = valid ? valid : valid_rows(batch, 0, FrontTokens);
    auto* raw = reinterpret_cast<__ubuf__ float*>(uint64_t(RawBase));
    auto* packed = reinterpret_cast<__ubuf__ T*>(uint64_t(PackedCoefBase));
    auto* input = reinterpret_cast<__ubuf__ T*>(uint64_t(HoutBase));
    load_f32(raw, res + first * 16, count * 16);
    if (!reuse && count < FrontTokens) {
        for (int t = count; t < FrontTokens; ++t) {
            load_f32(raw + t * 16, res + first * 16, 16);
        }
        load_f32(raw + 64, res + first * 16, 16);
        AscendC::PipeBarrier<PIPE_MTE2>();
    }
    load_f32(raw + 64, post + first * 4, count * 4);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
    Fused256::CopyGmToUb<4>(input, h + first * D, 1, count * D * sizeof(T));
    for (int t = count; !reuse && t < FrontTokens; ++t) {
        Fused256::CopyGmToUb<4>(input + t * D, h + first * D, 1, D * sizeof(T));
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    if constexpr (!reuse)
        load_affine(alpha, bias);
    if constexpr (Phase == Group::First) {
        load_f32(reinterpret_cast<__ubuf__ float*>(uint64_t(Gamma1Base)), readoutGamma, D);
    }
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
    pack_hres(raw, packed);
    Fused256::FenceId<AscendC::HardEvent::V_MTE3>(4);
    AscendC::CrossCoreWaitFlag<PairMode, PIPE_MTE3>(event::CoefFree);
    Fused256::CopyUbToL1(reinterpret_cast<__cbuf__ uint16_t*>(uint64_t(CoefBase + sub * 512)),
                         reinterpret_cast<__ubuf__ uint16_t*>(packed), 3, 16, 0, 16);
    AscendC::CrossCoreSetFlag<PairMode, PIPE_MTE3>(event::CoefReady);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    if constexpr (SkipRms0) {
        identity_rms0(gamma + d, raw + 80);
    } else {
        rms0(input, raw + 80, normEps);
    }

    auto* sums = raw + MidSumOffset;
    if constexpr (WithMid)
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);
    if constexpr (!reuse && !WithMid) {
        for (int slot = 0; slot < 3; ++slot) {
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(slot);
        }
    }
#pragma clang loop unroll(disable)
    for (int column = 0; column < FrontColumns; ++column) {
        const int slot = column % 2, output_slot = column + 1 == FrontColumns ? 2 : slot;
        __ubuf__ T* out;
        if constexpr (WithMid) {
            out = mid_tile(column);
        } else {
            const int buffer = output_slot == 2 ? PreCvBase : OutputBase + slot * OutputSlotBytes;
            out = reinterpret_cast<__ubuf__ T*>(uint64_t(buffer));
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(output_slot);
        }
        AscendC::CrossCoreWaitFlag<PairMode, PIPE_V>(event::FrontBase + slot);
        const int d_tile = firstColumn * 2 + column_offset(column);
        const int offset = d_tile * SubTile;
        add_h0(front_cv(slot), input + offset, gamma + offset, raw + 80, raw + 64, out);
        AscendC::CrossCoreSetFlag<PairMode, PIPE_V>(event::FrontBase + slot);
        if constexpr (WithMid) {
            if (column == FrontColumns - 2) {
                Fused256::FenceId<AscendC::HardEvent::V_MTE2>(1);
                Fused256::CopyGmToUb(front_cv(1), mid + d, config::Heads, MidSpan * sizeof(float),
                                     (D - MidSpan) * sizeof(float));
            }
            mid_square(out, sums + column * SumPitch);
        } else {
            Fused256::FenceId<AscendC::HardEvent::V_MTE3>(output_slot);
            publish_column<prefix>(x2, out, first, d_tile, valid, column);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(output_slot);
        }
    }
    if constexpr (WithMid) {
        mid_exchange(scratch, sums, normEps);
#pragma clang loop unroll(disable)
        for (int column = 0; column < FrontColumns; ++column) {
            const int offset = column_offset(column);
            auto* out = mid_tile(column);
            mid_scale(out, front_cv(1) + offset * SubTile, sums);
            Fused256::FenceId<AscendC::HardEvent::V_MTE3>(2);
            publish_column<prefix>(x2, out, first, firstColumn * 2 + offset, valid, column);
        }
        Fused256::FenceId<AscendC::HardEvent::MTE3_V>(2);
    }
    if constexpr (!WithMid && Phase != Group::First) {
        drain_post();
    }
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    Fused256::FenceId<AscendC::HardEvent::V_MTE2>(7);

    AscendC::PipeBarrier<PIPE_MTE3>();
    publish_x2<PIPE_MTE3, Phase == Group::First>();
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    if constexpr (!WithMid)
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);
    AscendC::CrossCoreWaitFlag<PairMode, PIPE_MTE3>(event::CoefFree);
}
} // namespace front

namespace pre {
MHC_MX_DEVICE __ubuf__ uint16_t* x_ub(int slot)
{
    return reinterpret_cast<__ubuf__ uint16_t*>(uint64_t(HoutBase + slot * TailReadoutBytes));
}

MHC_MX_DEVICE void load_x2(__gm__ T* x2, int token, int slot)
{
    Fused256::CopyGmToUb(x_ub(slot), reinterpret_cast<__gm__ uint16_t*>(x2 + token * K), 1, TailReadoutBytes);
}

__simd_vf__ inline void compact_partials_2bf16_vf(__ubuf__ float* src, __ubuf__ float* dst, int sub, uint16_t panels)
{
    constexpr int N = Projection<true>::Columns;
    constexpr int CCols = Projection<true>::Stride;
    using namespace AscendC;
    Reg::MaskReg p = Compute::MaskForCount(Compute::kRegFloatLanes);
    Reg::RegTensor<int32_t> signedLanes;
    Reg::Arange(signedLanes, 0);
    auto& lanes = reinterpret_cast<Reg::RegTensor<uint32_t>&>(signedLanes);
    Reg::RegTensor<uint32_t> mask31, c24, c25, column, row, rowOffset, hIndex, mIndex, diagonalBase;
    Reg::Duplicate(mask31, 31U, p);
    Reg::Duplicate(c24, 24U, p);
    Reg::Duplicate(c25, 25U, p);
    Reg::And(column, lanes, mask31, p);
    Reg::ShiftRights(row, lanes, int16_t(5), p);
    Reg::ShiftLefts(rowOffset, row, int16_t(6), p);
    Reg::Add(hIndex, rowOffset, column, p);
    Reg::Adds(mIndex, hIndex, 24U, p);
    Reg::Add(diagonalBase, rowOffset, row, p);
    Reg::Adds(diagonalBase, diagonalBase, static_cast<uint32_t>(N + sub * 8), p);
    Reg::MaskReg projection, valid;
    Reg::Compare<uint32_t, CMPMODE::LT>(projection, column, c24, p);
    Reg::Compare<uint32_t, CMPMODE::LT>(valid, column, c25, p);
    for (uint16_t pair = 0U; pair < static_cast<uint16_t>(panels * 4U); ++pair) {
        Reg::RegTensor<uint32_t> diagonal, firstIndex;
        Reg::Adds(diagonal, diagonalBase, static_cast<uint32_t>((pair % 4U) * 2U), p);
        Reg::Select(firstIndex, hIndex, diagonal, projection);
        Reg::RegTensor<float> h, m, sum, result;
        Reg::Gather(h, src + pair * 2U * CCols, firstIndex, valid);
        Reg::Gather(m, src + pair * 2U * CCols, mIndex, projection);
        Reg::Muls(m, m, 1.0f / 256.0f, projection);
        Reg::Add(sum, h, m, projection);
        Reg::Select(result, sum, h, projection);
        Reg::StoreAlign(dst + pair * 64U, result, valid);
    }
}

__simd_vf__ inline void compact_partials_3bf16_vf(__ubuf__ float* src, __ubuf__ float* dst, int sub, uint16_t panels)
{
    constexpr int N = Projection<false>::Columns;
    constexpr int CCols = Projection<false>::Stride;
    vector_bool p = pset_b32(PAT_ALL);
    vector_s32 signed_lanes;
    vci(signed_lanes, int32_t(0), INC_ORDER);
    vector_u32 lanes = (vector_u32)signed_lanes, mask31;
    vbr(mask31, uint32_t(31));
    vector_u32 column, row, row_offset, h_index, m_index, l_index, diagonal_base, a, b;
    vand(column, lanes, mask31, p, MODE_ZEROING);
    vshrs(row, lanes, int16_t(5), p, MODE_ZEROING);
    vshls(a, row, int16_t(6), p, MODE_ZEROING);
    vshls(b, row, int16_t(5), p, MODE_ZEROING);
    vadd(row_offset, a, b, p, MODE_ZEROING);
    vadd(h_index, row_offset, column, p, MODE_ZEROING);
    vadds(m_index, h_index, uint32_t(24), p, MODE_ZEROING);
    vadds(l_index, h_index, uint32_t(48), p, MODE_ZEROING);
    vadd(diagonal_base, row_offset, row, p, MODE_ZEROING);
    vadds(diagonal_base, diagonal_base, uint32_t(N + sub * 8), p, MODE_ZEROING);
    vector_bool projection, valid;
    vcmps_lt(projection, column, uint32_t(24), p);
    vcmps_lt(valid, column, uint32_t(25), p);
    vector_f32 midScale, lowScale;
    vbr(midScale, 1.f / 256.f);
    vbr(lowScale, 1.f / 65536.f);
    for (uint16_t pair = 0U; pair < static_cast<uint16_t>(panels * 4U); ++pair) {
        vector_u32 diagonal, first_index;
        vadds(diagonal, diagonal_base, uint32_t((pair % 4U) * 2U), p, MODE_ZEROING);
        vsel(first_index, h_index, diagonal, projection);
        vector_f32 h, m, l, sum, result;
        vgather2(h, src + pair * 2 * CCols, first_index, valid);
        vgather2(m, src + pair * 2 * CCols, m_index, projection);
        vgather2(l, src + pair * 2 * CCols, l_index, projection);
        sum = h;
        vmula(sum, m, midScale, projection, MODE_ZEROING);
        vmula(sum, l, lowScale, projection, MODE_ZEROING);
        vsel(result, sum, h, projection);
        vsts(result, dst + pair * 64, 0, NORM_B32, valid);
    }
}

template <bool TwoParts>
MHC_MX_DEVICE void stage_partials(__gm__ float* scratch, int panels = Panels)
{
    const int sub = AscendC::GetSubBlockIdx(), split = Fused256::MixBlockIdx();
    if (split >= Splits / 2) {
        AscendC::CrossCoreSetFlag<0, PIPE_MTE3>(event::JoinLowerPartials);
    }
    AscendC::CrossCoreWaitFlag<PairMode, PIPE_V>(event::Pre);
    auto* collected = reinterpret_cast<__ubuf__ float*>(uint64_t(CollectBase));
    if constexpr (TwoParts) {
        asc_vf_call<compact_partials_2bf16_vf>(pre_cv(), collected, sub, static_cast<uint16_t>(panels));
    } else {
        asc_vf_call<compact_partials_3bf16_vf>(pre_cv(), collected, sub, static_cast<uint16_t>(panels));
    }
    AscendC::CrossCoreSetFlag<PairMode, PIPE_V>(event::Pre);
    Fused256::FenceId<AscendC::HardEvent::V_MTE3>(6);
    Fused256::CopyUbToGm(scratch + partial_offset(split, sub * 8), collected, 1, panels * (CollectBytes / Panels));
    AscendC::PipeBarrier<PIPE_MTE3>();
    if (split < Splits / 2) {
        AscendC::CrossCoreSetFlag<0, PIPE_MTE3>(event::JoinLowerPartials);
    }
    AscendC::CrossCoreSetFlag<0, PIPE_MTE3>(event::JoinAllPartials);
}

template <int FirstSplit>
MHC_MX_DEVICE void collect(__ubuf__ float* dst, __gm__ float* scratch, int first)
{
    constexpr int RowBytes = 2 * Fields * sizeof(float), SplitBytes = Half * Fields * sizeof(float);
    Fused256::CopyGmToUb(dst + FirstSplit * 2 * Fields, scratch + partial_offset(FirstSplit, first), Splits / 2,
                         RowBytes, SplitBytes - RowBytes);
}

template <bool TwoParts>
MHC_MX_DEVICE void begin_gather(__gm__ float* scratch, __ubuf__ float* mix, int first, bool readRows = true,
                                int panels = Panels)
{
    stage_partials<TwoParts>(scratch, panels);

    AscendC::CrossCoreWaitFlag<0, PIPE_MTE2>(event::JoinLowerPartials);
    if (readRows)
        collect<0>(mix, scratch, first);
    AscendC::CrossCoreWaitFlag<0, PIPE_MTE2>(event::JoinAllPartials);
    if (readRows)
        collect<Splits / 2>(mix, scratch, first);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID7);
}

constexpr int GateStride = 64;
MHC_MX_DEVICE void store_gates(__gm__ float* dst, __ubuf__ float* src, int rows, int fields)
{
    constexpr int blockBytes = 32;
    const int bytes = fields * sizeof(float);
    const int gap = (GateStride * sizeof(float) - bytes) / blockBytes;
    Fused256::CopyUbToGm(dst, src, rows, bytes, gap);
}

template <int Row>
MHC_MX_DEVICE void readout_row(__ubuf__ float* gates, __ubuf__ float* rho, __gm__ const MegaMhcTilingData* params,
                               bool fuse)
{
    auto* result = reinterpret_cast<__ubuf__ T*>(uint64_t(OutBase + Row * D * sizeof(T)));
    auto* input = reinterpret_cast<__ubuf__ T*>(x_ub(Row));
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2 + Row);
    if (fuse) {
        sinkhorn_readout<Row == 0, true>(gates, input, result, rho + Row, params->sinkhornEps, params->normEps);
    } else {
        sinkhorn_readout<Row == 0, false>(gates, input, result, rho + Row, params->sinkhornEps, params->normEps);
    }
}

template <bool Fixed, bool TwoParts, front::Group Phase = front::Group::Single>
MHC_MX_DEVICE void vector(__gm__ T* x2, __gm__ T* prime, __gm__ float* postOut, __gm__ float* resOut,
                          __gm__ float* scratch, __gm__ float* gamma1, int first, __gm__ uint8_t* scales, int batch,
                          __gm__ const MegaMhcTilingData* params, __gm__ T* y, int next = 0)
{
    constexpr bool second = Phase == front::Group::Last;
    constexpr bool prefetch = Phase == front::Group::First;
    const int rows = batch == config::Batch ? 2 : valid_rows(batch, first, 2);
    if (!rows) {
        if constexpr (second) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID7);
            return;
        }
        Fused256::FenceId<AscendC::HardEvent::MTE3_MTE2>(7);
        AscendC::CrossCoreWaitFlag<PairMode, PIPE_MTE2>(event::FirstCubeX2Ready);
        stage_partials<TwoParts>(scratch);
        AscendC::CrossCoreWaitFlag<0, PIPE_MTE2>(event::JoinLowerPartials);
        AscendC::CrossCoreWaitFlag<0, PIPE_MTE2>(event::JoinAllPartials);
        return;
    }
    auto* mix = reinterpret_cast<__ubuf__ float*>(uint64_t(Gamma0Base));
    auto* gates = reinterpret_cast<__ubuf__ float*>(uint64_t(GatesBase));
    auto* affine = reinterpret_cast<__ubuf__ float*>(uint64_t(AffBase));
    auto* rho = reinterpret_cast<__ubuf__ float*>(uint64_t(RawBase + 80 * sizeof(float)));
    auto* gamma = reinterpret_cast<__ubuf__ float*>(uint64_t(Gamma1Base));

    if constexpr (!second) {
        Fused256::FenceId<AscendC::HardEvent::MTE3_MTE2>(7);
        AscendC::CrossCoreWaitFlag<PairMode, PIPE_MTE2>(event::FirstCubeX2Ready);
        if constexpr (!prefetch)
            load_x2(x2, first, 0);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
        if constexpr (!prefetch)
            load_f32(gamma, gamma1, D);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID5);
        begin_gather<TwoParts>(scratch, mix, first);
    }
    load_x2(x2, first + rows - 1, 1);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID3);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID7);
    gates_vf(mix, affine, gates, params->mhcPreNormEps, params->hcEps, params->hcPostScale);
    Fused256::FenceId<AscendC::HardEvent::V_MTE3>(6);
    store_gates(postOut + first * 4, gates + 32, rows, 4);

    const uint32_t iters = params->numSinkhornIters;
    const bool fuse = Fixed || (iters == 20U && params->sinkhornEps <= MegaMhc::Compute::kSinkhornScaleThreshold);
    if (!fuse && iters != 0U) {
        MegaMhc::Compute::ComputeSinkhorn4x4Rows<GateStride>(gates + 8, rows, params->sinkhornEps, iters);
    }
    readout_row<0>(gates, rho, params, fuse);
    if constexpr (!second)
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID5);
    if constexpr (prefetch) {
        Fused256::FenceId<AscendC::HardEvent::V_MTE2>(4);
        AscendC::CrossCoreWaitFlag<PairMode, PIPE_MTE2>(event::FirstCubeX2Ready);
        if (first < next) {
            load_x2(x2 + config::Batch * K, first, 0);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
        }
    }
    readout_row<1>(gates, rho, params, fuse);
    Fused256::FenceId<AscendC::HardEvent::V_MTE3>(6);
    store_gates(resOut + first * 16, gates + 8, rows, 16);
    if constexpr (prefetch) {
        begin_gather<TwoParts>(scratch + config::Batch * Splits * Fields, mix, first, first < next,
                               (next + PanelTokens - 1) / PanelTokens);
    }
    constexpr int Page = FrontCvSlotBytes / 2;
    static_assert(2 * (D + D / 32) <= Page);
    auto* data = reinterpret_cast<__ubuf__ uint8_t*>(uint64_t(second ? Page : 0));
    auto* scale = data + 2 * D;
    auto* values = reinterpret_cast<__ubuf__ uint16_t*>(uint64_t(OutBase));
    const uint32_t mode = params->outputMode;
    const bool writeY = Kernel::HasUnquantizedOutput(mode);
    const bool writeMx = Kernel::HasMxFp8Output(mode);
    if (writeMx) {
        if (writeY) {
            fp8_readout::normalize_and_quantize<true, true>(values, gamma, rho, data, scale);
        } else {
            fp8_readout::normalize_and_quantize<false, true>(values, gamma, rho, data, scale);
        }
        fp8_readout::store(reinterpret_cast<__gm__ uint8_t*>(prime), scales, data, scale, first, rows);
    } else if (writeY) {
        fp8_readout::normalize_and_quantize<true, false>(values, gamma, rho, data, scale);
        Fused256::FenceId<AscendC::HardEvent::V_MTE3>(6);
    }
    if (writeY) {
        Fused256::CopyUbToGm(reinterpret_cast<__gm__ uint16_t*>(y + first * D), values, 1, rows * D * sizeof(T));
    }
    if (!prefetch || writeY) {
        Fused256::FenceId<AscendC::HardEvent::MTE3_V>(3);
        Fused256::FenceId<AscendC::HardEvent::V_MTE2>(7);
    }
}
} // namespace pre
} // namespace MegaMhc::Schedule::M16SplitKPaired
