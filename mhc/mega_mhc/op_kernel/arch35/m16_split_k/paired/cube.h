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
#include "layout.h"

namespace MegaMhc::Schedule::M16SplitKPaired {
MHC_MX_DEVICE void clear_inactive(__cbuf__ T* dst, int bytes)
{
    AscendC::LocalTensor<T> target(AscendC::TPosition::A1, uint64_t(dst), bytes / sizeof(T));
    AscendC::InitConstValueParams<T> zero{};
    zero.repeatTimes = 1;
    zero.blockNum = bytes / 32;
    AscendC::InitConstValue(target, zero);
}

template <int Base>
MHC_MX_DEVICE void drain_ingress()
{
    for (int slot = 0; slot < IngressSlots; ++slot) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(Base + slot);
    }
}

namespace pre {
constexpr int kStepsPerIngress = IngressK / Step;
constexpr int kFracElements = 16;
MHC_MX_DEVICE void prefetch_first(__gm__ T* x2, int batch, bool splitPublish);
} // namespace pre

MHC_MX_DEVICE int post_slot(int slot, bool separate)
{
    constexpr int SlotBytes = PanelTokens * 2 * 2 * 512 * sizeof(T);
    constexpr int firstSeparateSlot = 6;
    return separate ? (slot == 0 ? 0 : (firstSeparateSlot + slot - 1) * SlotBytes) : l1_slot(slot);
}

namespace front {
constexpr int L0CTileBytes = 32 * 512 * sizeof(float);
static_assert(4 * L0CTileBytes == 256 * 1024);

MHC_MX_DEVICE __cb__ T* b(int slot)
{
    return reinterpret_cast<__cb__ T*>(uint64_t(slot * 32768));
}

MHC_MX_DEVICE __cc__ float* c(int slot)
{
    return reinterpret_cast<__cc__ float*>(uint64_t((2 * slot + 1) * L0CTileBytes));
}

template <bool WithMid>
MHC_MX_DEVICE void prefetch_residual(__gm__ T* src, int slot, int first_column, int rows, bool separate)
{
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(slot);
    constexpr int Tile = 256;
    const int width = slot == 2 ? Tile : 2 * Tile;
    const int first = slot == 0 ? 2 : slot == 1 ? 0 : 4;
    auto* base = src + first_column * 512 + first * Tile;
    auto* target = reinterpret_cast<__cbuf__ T*>(uint64_t(post_slot(slot, separate)));
    if (rows < (WithMid ? 16 : 32)) {
        clear_inactive(target, 2 * 32 * width * sizeof(T));
        AscendC::PipeBarrier<PIPE_MTE2>();
    }
    const int dstStride = WithMid ? 16 * 16 : 32 * width;
    constexpr int srcStride = WithMid ? D / 2 : 5 * Tile;
#pragma unroll
    for (int frame = 0; frame < (WithMid ? 2 : 1); ++frame) {
        Fused256::CopyGmToL1Nd2Nz<4>(target + frame * 32 * width, base + frame * 5 * Tile, 2, rows, width, srcStride, D,
                                     32, 1, dstStride);
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(slot);
}

MHC_MX_DEVICE void load_b(int column, bool separate)
{
    constexpr int columnsPerPanel = 2;
    constexpr int frameRows = 32;
    constexpr int halfWidth = 256;
    constexpr int frac = 16;
    constexpr int rowBlocks = frameRows / frac;
    constexpr int halfBlocks = halfWidth / frac;
    constexpr int fullBlocks = columnsPerPanel * halfBlocks;
    const int panel = column / columnsPerPanel;
    const int slot = column % columnsPerPanel;
    if (slot == 0) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(panel);
    }
    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(slot);
    auto* src = reinterpret_cast<__cbuf__ T*>(uint64_t(post_slot(panel, separate)));
    if (panel != FrontColumns / columnsPerPanel) {
        auto* frame = src + slot * frameRows * halfWidth;
        Fused256::LoadL1ToL0<AscendC::TPosition::B2, T>(uint64_t(b(slot)), uint64_t(frame), rowBlocks, halfBlocks,
                                                        rowBlocks, fullBlocks, true);
        Fused256::LoadL1ToL0<AscendC::TPosition::B2, T>(uint64_t(b(slot) + frac * halfWidth),
                                                        uint64_t(frame + frameRows * columnsPerPanel * halfWidth),
                                                        rowBlocks, halfBlocks, rowBlocks, fullBlocks, true);
    } else {
        Fused256::LoadL1ToL0<AscendC::TPosition::B2, T>(uint64_t(b(slot)), uint64_t(src), rowBlocks, fullBlocks,
                                                        rowBlocks, fullBlocks, true);
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(slot);
    if (slot == 1 || column + 1 == FrontColumns) {
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(panel);
    }
}

template <int Sub>
MHC_MX_DEVICE void project(int slot)
{
    auto* bh = b(slot) + Sub * 16 * 512;
    auto* ch = c(slot) + Sub * 16 * 512;
    auto* a0 = reinterpret_cast<__ca__ T*>(uint64_t(Sub * 512));
    Compute::Fused256::DiagonalMad(ch, a0, a0 + 512, a0 + 1024, bh);
}

template <bool TwoParts>
MHC_MX_DEVICE void load_weights(__gm__ T* phi)
{
    constexpr int PhiPackedN = TwoParts ? 48 : 72;
    constexpr int N = Projection<TwoParts>::Columns;
    Fused256::CopyGmToL1Nd2Nz<4>(reinterpret_cast<__cbuf__ T*>(uint64_t(PhiBase)),
                                 phi + Fused256::MixBlockIdx() * SplitSpan, 1, PhiPackedN, SplitSpan, 0, K, N, 1, 0);
}

template <bool WithMid, bool TwoParts, bool OnlinePhi>
MHC_MX_DEVICE void cube(__gm__ T* residual, __gm__ T* phi, FrontSlice slice, int batch, __gm__ T* early = nullptr)
{
    for (int slot = 0; slot < IngressSlots; ++slot) {
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(slot);
    }
    notify_vectors<PIPE_MTE1>(event::CoefFree);
    constexpr int tokens = WithMid ? FrontTokens : 2 * FrontTokens;
    const int rows = (batch == config::Batch ? tokens : valid_rows(batch, slice.token, tokens)) * config::Heads;
    auto* input = residual + slice.token * K;
    for (int slot = 0; slot < IngressSlots; ++slot) {
        prefetch_residual<WithMid>(input, slot, slice.first_column, rows, early != nullptr);
    }
    if constexpr (!OnlinePhi) {
        if (!early) {
            load_weights<TwoParts>(phi);
        }
    }
    if (early) {
        pre::prefetch_first(early, config::Batch, false);
    }

    for (int slot = 0; slot < 2; ++slot) {
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(slot);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(slot);
    }
    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID4);
    load_b(0, early != nullptr);
    load_b(1, early != nullptr);
    wait_vectors<PIPE_MTE1>(event::CoefReady);
    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID4);
    Fused256::LoadL1ToL0<AscendC::TPosition::A2, T>(0, CoefBase, 2, 3, 2, 2, false);
    notify_vectors<PIPE_MTE1>(event::CoefFree);
    Fused256::FenceId<AscendC::HardEvent::MTE1_M>(4);

    for (int column = 0; column < FrontColumns; ++column) {
        const int slot = column % 2;
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(slot);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(slot);
        project<0>(slot);
        project<1>(slot);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(slot);
        if (column + 1 == FrontColumns) {
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID4);
        }
        if (column + 2 < FrontColumns) {
            load_b(column + 2, early != nullptr);
        }
        Fused256::FenceId<AscendC::HardEvent::M_FIX>(slot);
        wait_vectors<PIPE_FIX>(event::FrontBase + slot);
        Fused256::CopyL0cToUbFront(front_cv(slot), c(slot));
        notify_vectors<PIPE_FIX>(event::FrontBase + slot);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(slot);
    }
    for (int slot = 0; slot < 2; ++slot) {
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(slot);
    }
    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID4);
    drain_ingress<0>();
    for (int slot = 0; slot < 2; ++slot) {
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(slot);
        if (!early) {
            wait_vectors<PIPE_FIX>(event::FrontBase + slot);
        }
    }
}
} // namespace front

namespace pre {
MHC_MX_DEVICE __ca__ T* a(int slot, int panel)
{
    return reinterpret_cast<__ca__ T*>(uint64_t(slot * 32768 + panel * 4096));
}

MHC_MX_DEVICE __cb__ T* phi_b()
{
    return reinterpret_cast<__cb__ T*>(uint64_t(0));
}

MHC_MX_DEVICE __cb__ T* gram_b(int panel)
{
    return reinterpret_cast<__cb__ T*>(uint64_t(32768 + panel * 4096));
}

MHC_MX_DEVICE __cbuf__ T* ingress(int slot)
{
    return reinterpret_cast<__cbuf__ T*>(uint64_t(l1_slot(slot)));
}

MHC_MX_DEVICE __cbuf__ T* x2_panel(int step)
{
    return ingress(step / kStepsPerIngress) + (step % kStepsPerIngress) * PanelTokens * Step;
}

template <bool TwoParts>
MHC_MX_DEVICE void load_phi(int step)
{
    constexpr int N = Projection<TwoParts>::Columns, PhiTileBytes = Step * N * sizeof(T);
    auto* dst = phi_b();
    auto* src = reinterpret_cast<__cbuf__ T*>(uint64_t(PhiBase + step * PhiTileBytes));
    AscendC::HWaitFlag<AscendC::HardEvent::M_MTE1, AscendC::MemoryT::L0B, false>(EVENT_ID0);
    AscendC::HSetFlag<AscendC::HardEvent::MTE1_M, AscendC::MemoryT::L0B, false>(EVENT_ID0);
    Fused256::LoadL1ToL0<AscendC::TPosition::B2, T>(uint64_t(dst), uint64_t(src), N / kFracElements,
                                                    Step / kFracElements, N / kFracElements, N / kFracElements, false);
}

MHC_MX_DEVICE void copy_panels(__cbuf__ T* dst, __gm__ T* x, int first, int panels, int width, int batch,
                               bool trim = false)
{
    const int valid = valid_rows(batch, first, panels * PanelTokens);
    const int full = valid / PanelTokens;
    const int tail = valid % PanelTokens;
    if (full) {
        Fused256::CopyGmToL1Nd2Nz(dst, x + first * K, full, PanelTokens, width, PanelTokens * K, K, PanelTokens, 1,
                                  PanelTokens * IngressK);
    }
    if (trim)
        panels = full + (tail != 0);
    if (full == panels)
        return;
    auto* pad = dst + full * PanelTokens * IngressK;
    clear_inactive(pad, (panels - full) * PanelTokens * IngressK * sizeof(T));
    if (tail) {
        AscendC::PipeBarrier<PIPE_MTE2>();
        Fused256::CopyGmToL1Nd2Nz(pad, x + (first + full * PanelTokens) * K, 1, tail, width, 0, K, PanelTokens, 1, 0);
    }
}

template <int Part>
MHC_MX_DEVICE void load_first_x2(__gm__ T* x2, int batch, bool trim = false)
{
    const int k = Fused256::MixBlockIdx() * SplitSpan;
    copy_panels(ingress(0) + Part * Half * IngressK, x2 + k, Part * Half, FirstMHalfPanels, IngressK, batch, trim);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(Part == 0 ? event::IngressBase : event::X2FirstSuffix);
}

MHC_MX_DEVICE void load_x2_tile(__gm__ T* x2, int tile, int batch, bool trim = false)
{
    const int k = Fused256::MixBlockIdx() * SplitSpan + tile * IngressK;
    const int width = tile == 1 ? IngressK : Step;
    copy_panels(ingress(tile), x2 + k, 0, Panels, width, batch, trim);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(event::IngressBase + tile);
    if (tile == IngressSlots - 1) {
        notify_vectors<PIPE_MTE2>(event::FirstCubeX2Ready);
    }
}

MHC_MX_DEVICE void load_a(int step, int panels)
{
    const int slot = step % 2;
    if (slot == 0) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(event::IngressBase + step / kStepsPerIngress);
    }
    AscendC::HWaitFlag<AscendC::HardEvent::M_MTE1, AscendC::MemoryT::L0A, false>(slot);
    AscendC::HSetFlag<AscendC::HardEvent::MTE1_M, AscendC::MemoryT::L0A, false>(slot);
    Fused256::LoadL1ToL0<AscendC::TPosition::A2, T>(uint64_t(a(slot, 0)), uint64_t(x2_panel(step)),
                                                    Step / kFracElements, panels, IngressK / kFracElements,
                                                    Step / kFracElements, false);
}

template <bool First, bool TwoParts>
MHC_MX_DEVICE void step_pre(__cc__ float* c, int step, int panels)
{
    constexpr int N = Projection<TwoParts>::Columns, CCols = Projection<TwoParts>::Stride;
    const int slot = step % 2;
    const bool last = step + 1 == PreSteps;
    AscendC::HWaitFlag<AscendC::HardEvent::MTE1_M, AscendC::MemoryT::L0A, false>(slot);
    AscendC::HWaitFlag<AscendC::HardEvent::MTE1_M, AscendC::MemoryT::L0B, false>(EVENT_ID0);
    for (int panel = 0; panel < panels; ++panel) {
        if constexpr (First) {
            if (panel == FirstMHalfPanels) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(event::SecondMHalfL0AReady);
            }
        }
        if (panel + 1 == panels) {
            AscendC::HSetFlag<AscendC::HardEvent::M_MTE1, AscendC::MemoryT::L0B, false>(EVENT_ID0);
        }
        Compute::Fused256::PrePhiMadPanel<First, TwoParts>(c + panel * CCols * PanelTokens, a(slot, panel), phi_b());
        if (panel == 0) {
            if constexpr (First) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(event::X2FirstSuffix);
                if (panels > FirstMHalfPanels) {
                    Fused256::LoadL1ToL0<AscendC::TPosition::A2, T>(
                        uint64_t(a(0, FirstMHalfPanels)), uint64_t(ingress(0) + Half * IngressK), Step / 16,
                        panels - FirstMHalfPanels, IngressK / 16, Step / 16, false);
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(event::SecondMHalfL0AReady);
                }
            }
            AscendC::HWaitFlag<AscendC::HardEvent::M_MTE1, AscendC::MemoryT::L0B, false>(EVENT_ID2);
            AscendC::HSetFlag<AscendC::HardEvent::MTE1_M, AscendC::MemoryT::L0B, false>(EVENT_ID2);
            Fused256::LoadL1ToL0<AscendC::TPosition::B2, T>(uint64_t(gram_b(0)), uint64_t(x2_panel(step)), Step / 16,
                                                            panels, IngressK / 16, Step / 16, false);
            if (slot == 1 || last) {
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(event::IngressBase + step / 2);
            }
            if (!last) {
                load_a(step + 1, panels);
            }
        }
    }
    if (!last) {
        load_phi<TwoParts>(step + 1);
    }
    AscendC::HWaitFlag<AscendC::HardEvent::MTE1_M, AscendC::MemoryT::L0B, false>(EVENT_ID2);
    for (int panel = 0; panel < panels; ++panel) {
        if (panel + 1 == panels) {
            AscendC::HSetFlag<AscendC::HardEvent::M_MTE1, AscendC::MemoryT::L0A, false>(slot);
            AscendC::HSetFlag<AscendC::HardEvent::M_MTE1, AscendC::MemoryT::L0B, false>(EVENT_ID2);
        }
        Compute::Fused256::PreGramMadPanel<First>(c + (panel * CCols + N) * PanelTokens, a(slot, panel), gram_b(panel));
    }
}

MHC_MX_DEVICE void prefetch_first(__gm__ T* x2, int batch, bool splitPublish)
{
    wait_vectors<PIPE_MTE2>(event::X2PrefixReady);
    load_first_x2<0>(x2, batch);
    load_first_x2<1>(x2, batch);
    if (splitPublish) {
        wait_vectors<PIPE_MTE2>(event::X2Published);
    }
    for (int tile = 1; tile < IngressSlots; ++tile) {
        load_x2_tile(x2, tile, batch);
    }
}

template <bool TwoParts>
MHC_MX_DEVICE void cube(__gm__ T* x2, int batch, bool prefetched = false, bool releaseFront = false, int next = 0,
                        int panels = Panels)
{
    if (!prefetched)
        Fused256::FenceId<AscendC::HardEvent::MTE2_MTE1>(3);
    AscendC::HSetFlag<AscendC::HardEvent::M_MTE1, AscendC::MemoryT::L0B, true>(EVENT_ID0);
    load_phi<TwoParts>(0);
    if (!prefetched)
        prefetch_first(x2, batch, true);
    for (int slot = 0; slot < 2; ++slot) {
        AscendC::HSetFlag<AscendC::HardEvent::M_MTE1, AscendC::MemoryT::L0A, true>(slot);
    }
    AscendC::HSetFlag<AscendC::HardEvent::M_MTE1, AscendC::MemoryT::L0B, true>(EVENT_ID2);
    auto* c = reinterpret_cast<__cc__ float*>(uint64_t(0));
    load_a(0, panels < FirstMHalfPanels ? panels : FirstMHalfPanels);
    step_pre<true, TwoParts>(c, 0, panels);
    for (int step = 1; step < PreSteps; ++step) {
        step_pre<false, TwoParts>(c, step, panels);
        if (next && ((step & 1) || step + 1 == PreSteps)) {
            auto* following = x2 + config::Batch * K;
            const int tile = step / 2;
            if (tile == 0)
                wait_vectors<PIPE_MTE2>(event::X2Published);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(event::IngressBase + tile);
            if (tile == 0) {
                load_first_x2<0>(following, next, true);
                load_first_x2<1>(following, next, true);
            } else {
                load_x2_tile(following, tile, next, true);
            }
        }
    }

    Fused256::FenceId<AscendC::HardEvent::M_FIX>(6);
    if (releaseFront) {
        wait_vectors<PIPE_FIX>(event::FrontBase);
        wait_vectors<PIPE_FIX>(event::FrontBase + 1);
    }
    wait_vectors<PIPE_FIX>(event::Pre);
    Fused256::CopyL0cToUbPre(pre_cv(), c, Projection<TwoParts>::Stride, panels);
    notify_vectors<PIPE_FIX>(event::Pre);
    Fused256::FenceId<AscendC::HardEvent::FIX_M>(6);
    for (int slot = 0; slot < 2; ++slot) {
        AscendC::HWaitFlag<AscendC::HardEvent::M_MTE1, AscendC::MemoryT::L0A, true>(slot);
    }
    AscendC::HWaitFlag<AscendC::HardEvent::M_MTE1, AscendC::MemoryT::L0B, true>(EVENT_ID0);
    AscendC::HWaitFlag<AscendC::HardEvent::M_MTE1, AscendC::MemoryT::L0B, true>(EVENT_ID2);
    if (!next) {
        drain_ingress<event::IngressBase>();
    }
}
} // namespace pre

template <bool Paired, bool WithMid, bool TwoParts, bool OnlinePhi>
MHC_MX_DEVICE void cube(__gm__ T* residual, __gm__ T* phi, __gm__ T* x2, int batch)
{
    const auto slice = front_slice<WithMid>();
    if constexpr (Paired) {
        constexpr int B = config::Batch;
        const int tail = batch - B;
        const bool hasPost = slice.token < tail;
        front::cube<WithMid, TwoParts, OnlinePhi>(residual, phi, slice, B);
        if (tail < B) {
            AscendC::PipeBarrier<PIPE_ALL>();
        } else {
            Fused256::FenceId<AscendC::HardEvent::MTE1_MTE2>(3);
        }
        if (hasPost) {
            front::cube<WithMid, TwoParts, OnlinePhi>(residual + B * K, phi, slice, tail, x2);
        } else {
            pre::prefetch_first(x2, B, false);
        }
        pre::cube<TwoParts>(x2, B, true, hasPost, tail);
        pre::cube<TwoParts>(x2 + B * K, tail, true, false, 0, (tail + PanelTokens - 1) / PanelTokens);
    } else {
        if (slice.token < batch) {
            front::cube<WithMid, TwoParts, OnlinePhi>(residual, phi, slice, batch);
        } else {
            if constexpr (!OnlinePhi) {
                front::load_weights<TwoParts>(phi);
            }
        }
        pre::cube<TwoParts>(x2, batch);
    }
    wait_vectors<PIPE_FIX>(event::Pre);
}
} // namespace MegaMhc::Schedule::M16SplitKPaired
