/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef OPS_TRANSFORMER_MHC_MEGA_MHC_ARCH35_FUSED256_TILES_H
#define OPS_TRANSFORMER_MHC_MEGA_MHC_ARCH35_FUSED256_TILES_H

#include "fused256_layout.h"
#include "compute/fused256_cube.h"

namespace MegaMhc::Schedule::Fused256 {

using RmsWt = Compute::RmsWeightType;
constexpr int kMaxTokensPerAiv = 4;

template <AscendC::HardEvent Event, int Id = 0>
MEGA_MHC_ARCH35_DEVICE void Fence()
{
    AscendC::SetFlag<Event>(Id);
    AscendC::WaitFlag<Event>(Id);
}

template <AscendC::HardEvent Event>
MEGA_MHC_ARCH35_DEVICE void FenceId(int id)
{
    AscendC::SetFlag<Event>(id);
    AscendC::WaitFlag<Event>(id);
}

constexpr AscendC::FixpipeConfig kRowMajorUbFixpipeCfg = {AscendC::CO2Layout::ROW_MAJOR, true};

template <uint16_t Rows = 16U, uint16_t Stride = 512U>
MEGA_MHC_ARCH35_DEVICE void CopyL0cToUbFront(__ubuf__ float* dstUb, __cc__ float* srcL0c)
{
    AscendC::LocalTensor<float> dst(AscendC::TPosition::VECCALC, reinterpret_cast<uint64_t>(dstUb), Rows * Stride);
    AscendC::LocalTensor<float> src(AscendC::TPosition::CO1, reinterpret_cast<uint64_t>(srcL0c), 16U * 1024U);
    AscendC::FixpipeParamsC310<AscendC::CO2Layout::ROW_MAJOR> params(1024U, Rows, 16U, Stride);
    params.dualDstCtl = 2U;
    params.params.ndNum = 1U;
    params.params.srcNdStride = 0U;
    params.params.dstNdStride = 0U;
    AscendC::Fixpipe<float, float, kRowMajorUbFixpipeCfg>(dst, src, params);
}

MEGA_MHC_ARCH35_DEVICE void CopyL0cToUbPre(__ubuf__ float* dstUb, __cc__ float* srcL0c, uint16_t cols,
                                           uint16_t panels = 8U)
{
    AscendC::LocalTensor<float> dst(AscendC::TPosition::VECCALC, reinterpret_cast<uint64_t>(dstUb),
                                    panels * 8U * static_cast<uint32_t>(cols));
    AscendC::LocalTensor<float> src(AscendC::TPosition::CO1, reinterpret_cast<uint64_t>(srcL0c),
                                    panels * 16U * static_cast<uint32_t>(cols));
    AscendC::FixpipeParamsC310<AscendC::CO2Layout::ROW_MAJOR> params(cols, 16U, 16U, cols);
    params.dualDstCtl = 1U;
    params.params.ndNum = panels;
    params.params.srcNdStride = cols;
    params.params.dstNdStride = 8U * static_cast<uint32_t>(cols);
    AscendC::Fixpipe<float, float, kRowMajorUbFixpipeCfg>(dst, src, params);
}

template <typename L, bool Resident>
MEGA_MHC_ARCH35_DEVICE void StoreProjection(__cc__ float* c)
{
    if constexpr (Resident) {
        CopyL0cToUbPre(ResidentPreCv<L::D, L::TwoParts>(), c,
                       uint16_t(Compute::Fused256::ProjectionShape<L::TwoParts>::Stride));
    } else {
        CopyL0cToUbPre(PreCv<L::D>(), c, uint16_t(Compute::Fused256::ProjectionShape<L::TwoParts>::Stride));
    }
}

MEGA_MHC_ARCH35_DEVICE void CopyUbToL1(__cbuf__ uint16_t* dstL1, __ubuf__ uint16_t* srcUb, uint16_t nBurst,
                                       uint16_t lenBurstBlocks, uint16_t srcStrideBlocks, uint16_t dstStrideBlocks)
{
    const uint32_t elems = static_cast<uint32_t>(nBurst) * lenBurstBlocks * 16U;
    AscendC::LocalTensor<uint16_t> dst(AscendC::TPosition::A1, reinterpret_cast<uint64_t>(dstL1), elems);
    AscendC::LocalTensor<uint16_t> src(AscendC::TPosition::VECCALC, reinterpret_cast<uint64_t>(srcUb), elems);
    AscendC::DataCopyParams params(nBurst, lenBurstBlocks, srcStrideBlocks, dstStrideBlocks);
    AscendC::DataCopy(dst, src, params);
}

template <uint8_t CacheMode, typename ElemT>
MEGA_MHC_ARCH35_DEVICE void BindGlobalBuffer(AscendC::GlobalTensor<ElemT>& dst, __gm__ ElemT* ptr)
{
    dst.SetGlobalBuffer(ptr);
    if constexpr (CacheMode == 4U) {
        dst.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    }
}

template <uint8_t CacheMode = 0U, typename ElemT>
MEGA_MHC_ARCH35_DEVICE void CopyGmToUb(__ubuf__ ElemT* dstUb, __gm__ ElemT* srcGm, uint16_t blockCount,
                                       uint32_t blockLenBytes, int64_t srcGapBytes = 0, int64_t dstGapBlocks = 0)
{
    const uint32_t count = blockCount * (blockLenBytes / sizeof(ElemT));
    AscendC::LocalTensor<ElemT> dst(AscendC::TPosition::VECCALC, reinterpret_cast<uint64_t>(dstUb), count);
    AscendC::GlobalTensor<ElemT> src;
    BindGlobalBuffer<CacheMode>(src, srcGm);
    AscendC::DataCopyExtParams extParams(blockCount, blockLenBytes, srcGapBytes, dstGapBlocks, 0U);
    AscendC::DataCopyPadExtParams<ElemT> padParams(false, 0U, 0U, ElemT{});
    AscendC::DataCopyPad(dst, src, extParams, padParams);
}

template <uint8_t CacheMode = 0U, typename ElemT>
MEGA_MHC_ARCH35_DEVICE void CopyUbToGm(__gm__ ElemT* dstGm, __ubuf__ ElemT* srcUb, uint16_t blockCount,
                                       uint32_t blockLenBytes, int64_t srcGapBlocks = 0, int64_t dstGapBytes = 0)
{
    const uint32_t count = blockCount * ((blockLenBytes + sizeof(ElemT) - 1U) / sizeof(ElemT));
    AscendC::GlobalTensor<ElemT> dst;
    BindGlobalBuffer<CacheMode>(dst, dstGm);
    AscendC::LocalTensor<ElemT> src(AscendC::TPosition::VECCALC, reinterpret_cast<uint64_t>(srcUb), count);
    AscendC::DataCopyExtParams extParams(blockCount, blockLenBytes, srcGapBlocks, dstGapBytes, 0U);
    AscendC::DataCopyPad(dst, src, extParams);
}

template <uint8_t CacheMode = 0U, typename ElemT>
MEGA_MHC_ARCH35_DEVICE void CopyGmToL1Nd2Nz(__cbuf__ ElemT* dstL1, __gm__ ElemT* srcGm, uint16_t ndNum, uint16_t nValue,
                                            uint32_t dValue, uint64_t srcNdMatrixStride, uint64_t srcDValue,
                                            uint16_t dstNzC0Stride, uint16_t dstNzNStride, uint32_t dstNzMatrixStride)
{
    const uint32_t elemCount = static_cast<uint32_t>(ndNum) * nValue * dValue;
    AscendC::LocalTensor<ElemT> dst(AscendC::TPosition::A1, reinterpret_cast<uint64_t>(dstL1), elemCount);
    AscendC::GlobalTensor<ElemT> src;
    BindGlobalBuffer<CacheMode>(src, srcGm);
    AscendC::Nd2NzParams params(ndNum, nValue, dValue, srcNdMatrixStride, srcDValue, dstNzC0Stride, dstNzNStride,
                                dstNzMatrixStride);
    AscendC::DataCopy(dst, src, params);
}

template <AscendC::TPosition DstPos, typename ElemT>
MEGA_MHC_ARCH35_DEVICE void LoadL1ToL0(uint64_t dstAddr, uint64_t srcAddr, uint8_t mStep, uint8_t kStep,
                                       uint16_t srcStride, uint16_t dstStride, bool ifTranspose)
{
    const uint32_t elems = static_cast<uint32_t>(mStep) * kStep * 256U;
    AscendC::LocalTensor<ElemT> dst(DstPos, dstAddr, elems);
    AscendC::LocalTensor<ElemT> src(AscendC::TPosition::A1, srcAddr, elems);
    AscendC::LoadData2DParamsV2 params;
    params.mStartPosition = 0U;
    params.kStartPosition = 0U;
    params.mStep = mStep;
    params.kStep = kStep;
    params.srcStride = srcStride;
    params.dstStride = dstStride;
    params.ifTranspose = ifTranspose;
    AscendC::LoadData(dst, src, params);
}

MEGA_MHC_ARCH35_DEVICE int MixBlockIdx()
{
    if ASCEND_IS_AIV {
        return static_cast<int>(AscendC::GetBlockIdx() / AscendC::GetSubBlockNum());
    }
    return static_cast<int>(AscendC::GetBlockIdx());
}

MEGA_MHC_ARCH35_DEVICE int ClampValid4(int64_t first, int64_t totalRows)
{
    if (first >= totalRows) {
        return 0;
    }
    const int64_t rem = totalRows - first;
    return rem < kMaxTokensPerAiv ? static_cast<int>(rem) : kMaxTokensPerAiv;
}

// ============================================================================
// Phi DMA & packing stage (runs overlapped inside Wave 0 Front)
// ============================================================================

template <int D>
MEGA_MHC_ARCH35_DEVICE void PrefetchPhiOnline(PhiSource phi, int tile)
{
    using L = Layout<D>;
    const int sub = AscendC::GetSubBlockIdx();
    const int subKOffset = sub == 0 ? 0 : (L::Sub0Steps * Step);
    const int k = (MixBlockIdx() % 16) * L::KPerSplit + subKOffset + tile * Step;
    CopyGmToUb(PhiOnlineInput<D>(tile % 2), reinterpret_cast<__gm__ OnlinePhiT*>(phi.data) + k, 24U,
               Step * sizeof(OnlinePhiT), static_cast<int64_t>((L::K - Step) * sizeof(OnlinePhiT)), 0);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(3 + tile % 2);
}

template <int D>
MEGA_MHC_ARCH35_DEVICE void BeginPhiOnline(PhiSource phi)
{
    using L = Layout<D>;
    for (int bufIdx = 0; bufIdx < L::PhiOutputBuffers; ++bufIdx) {
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(2 + bufIdx);
    }
    PrefetchPhiOnline<D>(phi, 0);
    PrefetchPhiOnline<D>(phi, 1);
}

template <int D, bool TwoParts, bool Resident = false>
MEGA_MHC_ARCH35_DEVICE void SubmitPhiOnline(PhiSource phi, int tile)
{
    using L = Layout<D, false, false, TwoParts && !Resident>;
    const int sub = AscendC::GetSubBlockIdx();
    const int subSteps = L::SubSteps(sub);
    const int inBufIdx = tile % 2;
    const int outBufIdx = L::PhiOutputBuffers == 2 ? (tile % 2) : 0;
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(3 + inBufIdx);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(2 + outBufIdx);
    auto input = PhiOnlineInput<D>(inBufIdx);
    auto output = PhiPackOutput<D>(outBufIdx);
    Compute::Fused256::PackProjectionPhi<TwoParts>(input, output);
    if (tile + 2 < subSteps) {
        FenceId<AscendC::HardEvent::V_MTE2>(3 + inBufIdx);
        PrefetchPhiOnline<D>(phi, tile + 2);
    }
    FenceId<AscendC::HardEvent::V_MTE3>(2 + outBufIdx);
    __cbuf__ T* dst;
    if constexpr (Resident) {
        dst = ResidentPhiL1<D, TwoParts>(tile + (sub == 0 ? 0 : L::Sub0Steps));
    } else {
        dst = reinterpret_cast<__cbuf__ T*>(L::PhiBankBase(sub) + uint64_t(tile) * L::PhiTileBytes);
    }
    CopyUbToL1(reinterpret_cast<__cbuf__ uint16_t*>(dst),
               reinterpret_cast<__ubuf__ uint16_t*>(PhiPackOutput<D>(outBufIdx)), uint16_t(1),
               uint16_t((TwoParts ? kTwoPartPhiColumns * Step * sizeof(T) :
                                    PhiOutputBytes + (tile == subSteps - 1 ? 256 : 0)) /
                        32),
               uint16_t(0), uint16_t(0));
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(2 + outBufIdx);
}

template <int D>
MEGA_MHC_ARCH35_DEVICE void PrefetchPhiPacked(__gm__ T* phiPacked, int tile)
{
    using L = Layout<D>;
    const int sub = AscendC::GetSubBlockIdx();
    const int subKOffset = sub == 0 ? 0 : (L::Sub0Steps * Step);
    const int k = (MixBlockIdx() % 16) * L::KPerSplit + subKOffset + tile * Step;
    constexpr uint64_t PlaneElems = uint64_t(24) * uint64_t(L::K);
    for (int plane = 0; plane < 3; ++plane) {
        CopyGmToUb(reinterpret_cast<__ubuf__ uint16_t*>(PhiPackedInput<D>(plane)),
                   reinterpret_cast<__gm__ uint16_t*>(phiPacked + uint64_t(plane) * PlaneElems + k), 24U, 256U,
                   static_cast<int64_t>(L::K * 2 - 256), 0);
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(3);
}

template <int D>
MEGA_MHC_ARCH35_DEVICE void BeginPhiPacked(__gm__ T* phiPacked)
{
    using L = Layout<D>;
    for (int bufIdx = 0; bufIdx < L::PhiOutputBuffers; ++bufIdx) {
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(2 + bufIdx);
    }
    PrefetchPhiPacked<D>(phiPacked, 0);
}

template <int D>
MEGA_MHC_ARCH35_DEVICE void SubmitPhiPacked(__gm__ T* phiPacked, int tile)
{
    using L = Layout<D>;
    const int sub = AscendC::GetSubBlockIdx();
    const int subSteps = L::SubSteps(sub);
    const int outBufIdx = L::PhiOutputBuffers == 2 ? (tile % 2) : 0;
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(3);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(2 + outBufIdx);
    Compute::Fused256::PackPhiPrePacked(PhiPackedInput<D>(0), PhiPackedInput<D>(1), PhiPackedInput<D>(2),
                                        PhiPackOutput<D>(outBufIdx));
    if (tile + 1 < subSteps) {
        FenceId<AscendC::HardEvent::V_MTE2>(3);
        PrefetchPhiPacked<D>(phiPacked, tile + 1);
    }
    FenceId<AscendC::HardEvent::V_MTE3>(2 + outBufIdx);
    CopyUbToL1(reinterpret_cast<__cbuf__ uint16_t*>(L::PhiBankBase(sub) + uint64_t(tile) * PhiOutputBytes),
               reinterpret_cast<__ubuf__ uint16_t*>(PhiPackOutput<D>(outBufIdx)), uint16_t(1),
               uint16_t((PhiOutputBytes + (tile == subSteps - 1 ? 256 : 0)) / 32), uint16_t(0), uint16_t(0));
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(2 + outBufIdx);
}

template <int Sub, uint16_t Rows = 16U>
MEGA_MHC_ARCH35_DEVICE void DiagonalMad(int bufIdx)
{
    Compute::Fused256::DiagonalMad<Rows>(DiagonalC<Sub>(bufIdx), DiagonalA<Sub>(Rows == 16U ? 2 : 0), DiagonalA<Sub>(1),
                                         DiagonalA<Sub>(Rows == 16U ? 0 : 2), FrontB(bufIdx) + Sub * 16 * 512);
}

struct CubeCoreIds {
    int resTokenOffset;
    int xTokenOffset;
    int xKBase;
};

template <int D>
MEGA_MHC_ARCH35_DEVICE void StoreSplitN(int bufIdx)
{
    CopyL0cToUbFront(FrontCv<D>(bufIdx), FrontC(bufIdx));
}

template <int D, int UnitCols>
MEGA_MHC_ARCH35_DEVICE void LoadResidualPanel(__cbuf__ T* dst, __gm__ T* residual, int64_t tok0, int colOffset,
                                              int64_t totalRows)
{
    const uint16_t validRows = (tok0 + 8 <= totalRows) ? uint16_t(32) : static_cast<uint16_t>((totalRows - tok0) * 4);
    CopyGmToL1Nd2Nz<4U>(dst, residual + uint64_t(tok0) * 4 * D + colOffset, 1U, validRows,
                        static_cast<uint32_t>(UnitCols), 0ULL, static_cast<uint64_t>(D), 32U, 1U, 0U);
    if (validRows < 32U) {
        const uint16_t clearRows = (validRows <= 16U) ? uint16_t(16) : uint16_t(32);
        if (validRows < clearRows) {
            AscendC::LocalTensor<T> tailDst(AscendC::TPosition::A1,
                                            reinterpret_cast<uint64_t>(dst + static_cast<uint32_t>(validRows) * 16U),
                                            static_cast<uint32_t>(32U - validRows) * static_cast<uint32_t>(UnitCols));
            AscendC::InitConstValueParams<T> zeroParams{};
            zeroParams.repeatTimes = static_cast<uint16_t>(UnitCols / 16);
            zeroParams.blockNum = static_cast<uint16_t>(clearRows - validRows);
            zeroParams.dstGap = static_cast<uint16_t>(32U - zeroParams.blockNum);
            zeroParams.initValue = static_cast<T>(0.0f);
            AscendC::InitConstValue(tailDst, zeroParams);
        }
    }
}

/** Prefetch a residual panel (512 cols for odd FrontTiles, 1024 cols for even FrontTiles) into L1 NZ. */
template <typename L>
MEGA_MHC_ARCH35_DEVICE void LoadFrontPanel(__gm__ T* residual, int wave, int column, uint64_t base,
                                           const CubeCoreIds& ids, int64_t totalRows)
{
    constexpr int D = L::D;
    constexpr int unitCols = L::Use512FrontPrefetch ? 512 : 1024;
    const int64_t tok0 = static_cast<int64_t>(wave) * WaveTokens + ids.resTokenOffset;
    const int colOffset = column * unitCols;

    if (tok0 < totalRows) {
        auto* dst = reinterpret_cast<__cbuf__ T*>(base);
        LoadResidualPanel<D, unitCols>(dst, residual, tok0, colOffset, totalRows);
    }
}

MEGA_MHC_ARCH35_DEVICE void LoadFrontB(uint64_t base, int half, int bs)
{
    const uint64_t srcAddr = base + static_cast<uint64_t>(half) * 32U * 512U * sizeof(T);
    LoadL1ToL0<AscendC::TPosition::B2, T>(reinterpret_cast<uint64_t>(FrontB(bs)), srcAddr, 2U, 32U, 2U, 32U, true);
}

template <int D>
MEGA_MHC_ARCH35_DEVICE void LoadPhiBody(int localStep)
{
    const uint64_t dst = reinterpret_cast<uint64_t>(PhiL0B());
    const uint64_t src = reinterpret_cast<uint64_t>(PhiL1<D, false>(localStep));
    LoadL1ToL0<AscendC::TPosition::B2, T>(dst, src, 4U, 8U, 4U, 5U, false);
    LoadL1ToL0<AscendC::TPosition::B2, T>(dst + 4ULL * 256U * sizeof(T), src + 64ULL * Step * sizeof(T), 1U, 4U, 1U,
                                          10U, false);
}

template <int D>
MEGA_MHC_ARCH35_DEVICE void LoadPhiTail(int localStep)
{
    const uint64_t dst = reinterpret_cast<uint64_t>(PhiL0B());
    const uint64_t src = reinterpret_cast<uint64_t>(PhiL1<D, false>(localStep));
    LoadL1ToL0<AscendC::TPosition::B2, T>(dst + 9ULL * 256U * sizeof(T), src + (64ULL * Step + 128ULL) * sizeof(T), 1U,
                                          4U, 1U, 10U, false);
}

/** Load up to eight 16-row L1 NZ panels from ND x2Out, strictly clamped to totalRows. */
template <int D, bool BatchTail = false>
MEGA_MHC_ARCH35_DEVICE void LoadX2Panel(__cbuf__ T* dst, __gm__ T* x, int64_t token, int k, int64_t totalRows)
{
    constexpr int K = Layout<D>::K;
    if (token + 128 <= totalRows) {
        CopyGmToL1Nd2Nz<0U>(dst, x + uint64_t(token) * K + k, 8U, 16U, 128U, static_cast<uint64_t>(16 * K),
                            static_cast<uint64_t>(K), 16U, 1U, 2048U);
        return;
    }
    if (token >= totalRows) {
        return;
    }
    if constexpr (BatchTail) {
        constexpr int panelRows = 16;
        constexpr int panelCols = 128;
        constexpr int panelsPerTile = 8;
        const int64_t remaining = totalRows - token;
        const auto fullPanels = static_cast<uint16_t>(remaining / panelRows);
        if (fullPanels > 0) {
            CopyGmToL1Nd2Nz<1U>(dst, x + uint64_t(token) * K + k, fullPanels, panelRows, panelCols,
                                uint64_t(panelRows) * K, uint64_t(K), panelRows, 1U, panelRows * panelCols);
        }
        const int tailRows = static_cast<int>(remaining % panelRows);
        if (fullPanels < panelsPerTile && tailRows > 0) {
            const auto offset = fullPanels * panelRows;
            CopyGmToL1Nd2Nz<1U>(dst + offset * panelCols, x + uint64_t(token + offset) * K + k, 1U,
                                static_cast<uint16_t>(tailRows), panelCols, 0ULL, uint64_t(K), panelRows, 1U,
                                panelRows * panelCols);
        }
    } else {
        for (int panel = 0; panel < 8; ++panel) {
            const int64_t pTok = token + panel * 16;
            if (pTok >= totalRows) {
                break;
            }
            const int rows = (pTok + 16 <= totalRows) ? 16 : static_cast<int>(totalRows - pTok);
            CopyGmToL1Nd2Nz<0U>(dst + panel * 16 * 128, x + uint64_t(pTok) * K + k, 1U, static_cast<uint16_t>(rows),
                                128U, 0ULL, static_cast<uint64_t>(K), 16U, 1U, 2048U);
        }
    }
}

template <typename L, bool BatchTail>
MEGA_MHC_ARCH35_DEVICE void LoadXBuffer(__gm__ T* x, int xWave, int xLocalStep, int xBufIdx, const CubeCoreIds& ids,
                                        int64_t totalRows)
{
    constexpr int D = L::D;
    const int k = ids.xKBase + xLocalStep * Step;
    const int64_t token = static_cast<int64_t>(xWave) * WaveTokens + ids.xTokenOffset;
    LoadX2Panel<D, BatchTail>(XPanel<L>(xBufIdx), x, token, k, totalRows);
}

template <typename L>
MEGA_MHC_ARCH35_DEVICE void LoadXToL0(int xBufIdx, int s)
{
    LoadL1ToL0<AscendC::TPosition::A2, T>(reinterpret_cast<uint64_t>(PreA(s, 0)),
                                          reinterpret_cast<uint64_t>(XPanel<L>(xBufIdx)), 8U, 8U, 8U, 8U, false);
}

template <typename L>
MEGA_MHC_ARCH35_DEVICE void LoadGramPanel(int xBufIdx)
{
    LoadL1ToL0<AscendC::TPosition::B2, T>(reinterpret_cast<uint64_t>(ResidentGram(0)),
                                          reinterpret_cast<uint64_t>(XPanel<L>(xBufIdx)), 8U, 8U, 8U, 8U, false);
}

template <bool Init, bool TwoParts = true>
MEGA_MHC_ARCH35_DEVICE void ProjectPanel(__cc__ float* c, int bufIdx, int panel)
{
    using Shape = Compute::Fused256::ProjectionShape<TwoParts>;
    Compute::Fused256::PrePhiMadPanel<Init, TwoParts>(c + panel * Shape::Stride * 16, PreA(bufIdx, panel), PhiL0B());
}

template <bool Init, bool TwoParts = true>
MEGA_MHC_ARCH35_DEVICE void GramPanel(__cc__ float* c, int bufIdx, int panel)
{
    using Shape = Compute::Fused256::ProjectionShape<TwoParts>;
    Compute::Fused256::PreGramMadPanel<Init>(c + (panel * Shape::Stride + Shape::Columns) * 16, PreA(bufIdx, panel),
                                             ResidentGram(panel));
}

/** Convert two or three packed BF16 planes from ND to the projection layout in L1. */
template <typename L>
MEGA_MHC_ARCH35_DEVICE void LoadPhiBanksDirect(__gm__ T* phi, int splitK)
{
    constexpr uint32_t PhiStride = L::PhiTileBytes / sizeof(T);
    for (int sub = 0; sub < 2; ++sub) {
        const auto offset = splitK + (sub == 0 ? 0 : L::Sub0Steps * Step);
        const auto steps = static_cast<uint16_t>(L::SubSteps(sub));
        auto* dst = reinterpret_cast<__cbuf__ T*>(L::PhiBankBase(sub));
        if constexpr (L::TwoParts) {
            CopyGmToL1Nd2Nz(dst, phi + offset, steps, kTwoPartPhiColumns, Step, Step, L::K, kTwoPartPhiColumns, 1U,
                            PhiStride);
        } else {
            CopyGmToL1Nd2Nz(dst, phi + offset, steps, 64U, Step, Step, L::K, 64U, 1U, PhiStride);
            CopyGmToL1Nd2Nz(dst + 64 * Step, phi + 64ULL * L::K + offset, steps, 8U, Step, Step, L::K, 8U, 1U,
                            PhiStride);
        }
        AscendC::LocalTensor<T> guard(AscendC::TPosition::A1, reinterpret_cast<uint64_t>(dst + steps * PhiStride),
                                      128U);
        AscendC::InitConstValueParams<T> zeros{};
        zeros.repeatTimes = 1U;
        zeros.blockNum = 8U;
        zeros.initValue = static_cast<T>(0.0f);
        AscendC::InitConstValue(guard, zeros);
    }
}

struct VectorCoreIds {
    int mixId;
    int group;
    int split;
    int sub;
    int peerGroup;
    int tokOff;
};

template <int D>
MEGA_MHC_ARCH35_DEVICE void LoadHout(__gm__ T* h, int64_t first, int valid, bool cacheH, uint64_t destination)
{
    if (valid > 0) {
        auto* dst = reinterpret_cast<__ubuf__ uint16_t*>(destination);
        auto* src = reinterpret_cast<__gm__ uint16_t*>(h + uint64_t(first) * D);
        const uint32_t bytes = static_cast<uint32_t>(valid * D * 2);
        if (cacheH) {
            CopyGmToUb<0U>(dst, src, 1U, bytes);
        } else {
            CopyGmToUb<4U>(dst, src, 1U, bytes);
        }
    }
}

MEGA_MHC_ARCH35_DEVICE void LoadCoefficients(__ubuf__ float* raw, __gm__ float* post, __gm__ float* res, int64_t first,
                                             int valid)
{
    if (valid > 0) {
        CopyGmToUb(raw, res + uint64_t(first) * 16, 1U, static_cast<uint32_t>(valid * 16 * 4));
        CopyGmToUb(raw + 64, post + uint64_t(first) * 4, 1U, static_cast<uint32_t>(valid * 4 * 4));
    }
}

template <int D>
MEGA_MHC_ARCH35_DEVICE void StoreX2Col(__gm__ T* x2Full, __ubuf__ T* out, int64_t first, int skip, int valid, int col)
{
    using L = Layout<D>;
    if (valid <= skip) {
        return;
    }
    const uint16_t rows = static_cast<uint16_t>((valid - skip) * 4);
    const int srcOff = skip * 2048;
    auto* dst = reinterpret_cast<__gm__ uint16_t*>(x2Full + uint64_t(first + skip) * L::K + col * 512);
    auto* src = reinterpret_cast<__ubuf__ uint16_t*>(out + srcOff);
    const uint32_t lenBytes = static_cast<uint32_t>(512 * sizeof(T));
    const int64_t dstGapBytes = static_cast<int64_t>((D - 512) * sizeof(T));
    CopyUbToGm<0U>(dst, src, rows, lenBytes, 0, dstGapBytes);
}

// ND x2 transfers take an element range within a token. Only the UB base is in bytes.
template <int D, int Elements = 4 * D>
MEGA_MHC_ARCH35_DEVICE void LoadX2(__gm__ T* x2, int64_t token, uint64_t ubBase, int offset = 0)
{
    static_assert(Elements > 0 && Elements <= 4 * D);
    auto* src = reinterpret_cast<__gm__ uint16_t*>(x2 + uint64_t(token) * (4 * D) + offset);
    CopyGmToUb(UbAt<uint16_t>(ubBase), src, 1U, Elements * sizeof(T));
}

template <int D, int Elements = 4 * D, uint8_t CacheMode = 4U>
MEGA_MHC_ARCH35_DEVICE void StoreX2(__gm__ T* x2, int64_t token, __ubuf__ uint16_t* src, int offset = 0)
{
    static_assert(Elements > 0 && Elements <= 4 * D);
    auto* dst = reinterpret_cast<__gm__ uint16_t*>(x2 + uint64_t(token) * (4 * D) + offset);
    CopyUbToGm<CacheMode>(dst, src, 1U, Elements * sizeof(T));
}

template <int D, int Heads = 1>
MEGA_MHC_ARCH35_DEVICE void LoadGamma(__ubuf__ float* dst, __gm__ float* src)
{
    CopyGmToUb(reinterpret_cast<__ubuf__ RmsWt*>(dst), reinterpret_cast<__gm__ RmsWt*>(src), 1U,
               Heads * D * sizeof(RmsWt));
}

// The Mid reduction is over the whole token. Each producer may then normalize and store 1..4 heads.
template <int D, int Heads>
MEGA_MHC_ARCH35_DEVICE void ApplyAndStoreMid(__gm__ T* x2, int64_t token, int64_t totalRows, __ubuf__ T* tile,
                                             __ubuf__ float* gamma, __ubuf__ float* inverse, int offset = 0,
                                             int event = 0)
{
    Compute::Fused256::ApplyMid<D, Heads>(tile, gamma, inverse);
    FenceId<AscendC::HardEvent::V_MTE3>(event);
    if (token < totalRows) {
        StoreX2<D, Heads * D, 0U>(x2, token, reinterpret_cast<__ubuf__ uint16_t*>(tile), offset);
    }
}

MEGA_MHC_ARCH35_DEVICE void LoadPostCoefficients(uint64_t base)
{
    LoadL1ToL0<AscendC::TPosition::A2, T>(0ULL, base, 2U, 3U, 2U, 2U, false);
}

template <typename L, bool MidSum, bool RetainAll = false>
MEGA_MHC_ARCH35_DEVICE void ComputePostColumn(int bufIdx, int col, __ubuf__ T* input, __ubuf__ T* out,
                                              __ubuf__ float* midSums)
{
    auto* raw = RawUbFrom<L>();
    Compute::Fused256::AddH0D256<L::D, MidSum, RetainAll>(FrontCv<L::D>(bufIdx), input, UbAt<float>(L::FrontGammaBase),
                                                          raw + 80, raw + 64, out, col, midSums);
}

template <uint8_t CacheMode>
MEGA_MHC_ARCH35_DEVICE void SavePartials(__gm__ float* scratch, int waveParity, const VectorCoreIds& ids,
                                         __ubuf__ float* collected)
{
    const int waveBase = waveParity * Splits * WaveTokens * 32;
    const int offset = waveBase + (ids.split * 256 + ids.group * 128 + ids.sub * 8) * 32;
    CopyUbToGm<CacheMode>(scratch + offset, collected, 8U, 1024U, 0, 1024);
}

MEGA_MHC_ARCH35_DEVICE void StorePostCoefficients(__ubuf__ T* packed, uint64_t base, int sub)
{
    CopyUbToL1(reinterpret_cast<__cbuf__ uint16_t*>(uint64_t(base + sub * 512)),
               reinterpret_cast<__ubuf__ uint16_t*>(packed), uint16_t(3), uint16_t(16), uint16_t(0), uint16_t(16));
}

template <int D, bool TwoParts = true>
MEGA_MHC_ARCH35_DEVICE void PrepareRms0(__ubuf__ T* input, __ubuf__ float* raw, bool hasRms0, float normEps)
{
    if (hasRms0) {
        Compute::Fused256::Rms0<D, TwoParts>(input, raw + 80, normEps);
    } else {
        Compute::Fused256::FillRhoOnes(raw + 80);
    }
}

struct FrontSources {
    __gm__ T* x;
    __gm__ float* post;
    __gm__ float* res;
};

struct ReadoutInputs {
    __gm__ float* scratch;
    __gm__ float* shiftedPrevMix;
    __gm__ T* x2;
};

struct ReadoutOutputs {
    __gm__ T* y;
    __gm__ float* post;
    __gm__ float* res;
    __gm__ float* pre;
    GM_ADDR yQuant;
    GM_ADDR yScale;
};

struct ReadoutParams {
    float normEps;
    float preNormEps;
    float hcEps;
    float hcPostScale;
    float sinkhornEps;
    uint32_t numSinkhornIters;
};

template <int D, typename L = Layout<D>, int WaveSlotMask = 1>
MEGA_MHC_ARCH35_DEVICE void GatherGateInputs(__ubuf__ float* collected, const ReadoutInputs& inputs, int64_t wave,
                                             int64_t first, int valid, const VectorCoreIds& ids)
{
    const int waveBase = static_cast<int>(wave & WaveSlotMask) * Splits * WaveTokens * 32;
    CopyGmToUb(collected, inputs.scratch + waveBase + ids.tokOff * 32, 16U, 512U, 32256, 0);
    if (inputs.shiftedPrevMix != nullptr && valid > 0) {
        CopyGmToUb(RawUbFrom<L>() + 128, inputs.shiftedPrevMix + uint64_t(first) * 4, 1U,
                   static_cast<uint32_t>(valid * 4 * 4));
    }
}

template <int D, bool Paired, uint8_t CacheMode, typename L = Layout<D>>
MEGA_MHC_ARCH35_DEVICE void WriteGates(__ubuf__ float* collected, __ubuf__ float* aff, __ubuf__ float* gates,
                                       const ReadoutOutputs& outputs, int64_t first, int valid,
                                       const ReadoutParams& params, uint16_t deferred = 0U)
{
    auto* raw = RawUbFrom<L>();
    if constexpr (Paired) {
        Compute::Fused256::GatesVfPaired<D>(collected, aff, gates, raw + 80, params.preNormEps, params.hcEps,
                                            params.hcPostScale);
    } else {
        Compute::Fused256::GatesVf<D>(collected, aff, gates, raw + 80, params.preNormEps, params.hcEps,
                                      params.hcPostScale);
    }
    if (params.numSinkhornIters != 0U) {
        Compute::Fused256::Sinkhorn4Tokens(gates, params.sinkhornEps, params.numSinkhornIters - deferred);
    }
    Fence<AscendC::HardEvent::V_MTE3, 0>();
    if (valid > 0) {
        CopyUbToGm<CacheMode>(outputs.post + uint64_t(first) * 4, gates + 32, static_cast<uint16_t>(valid), 16U, 7, 0);
        if (deferred == 0U) {
            CopyUbToGm<CacheMode>(outputs.res + uint64_t(first) * 16, gates + 8, static_cast<uint16_t>(valid), 64U, 6,
                                  0);
        }
        if (outputs.pre != nullptr) {
            CopyUbToGm<CacheMode>(outputs.pre + uint64_t(first) * 4, gates, static_cast<uint16_t>(valid), 16U, 7, 0);
        }
    }
}

// The first iteration contains softmax. Each 256-column readout can hide one later step.
template <int D>
MEGA_MHC_ARCH35_DEVICE uint16_t DeferredSinkhornRounds(uint32_t rounds)
{
    constexpr uint32_t segments = D / 256;
    return rounds > 1U ? static_cast<uint16_t>(rounds > segments ? segments : rounds - 1U) : 0U;
}

// The last gate occupies the compact tail after the three complete gate rows.
template <int D, typename L, uint8_t CacheMode, int Slots>
MEGA_MHC_ARCH35_DEVICE auto ReadoutToken(__ubuf__ uint16_t* input, __ubuf__ float* gates, __ubuf__ uint16_t* result,
                                         int t, bool shifted, const ReadoutParams& params, uint16_t deferred,
                                         const ReadoutOutputs& outputs, int64_t first, int valid)
{
    auto* raw = RawUbFrom<L>();
    auto* rho = raw + 88 + t;
    auto* gate = shifted ? (raw + 128 + t * 4) : (t == 3 ? raw + 80 : gates + t * 64);
    const int steps = deferred / Slots + (t < deferred % Slots ? 1 : 0);
    if (t < Slots && steps > 0) {
        Compute::Fused256::ReadoutVf<D, true>(input, gate, result, rho, params.normEps, gates + 8,
                                              static_cast<uint16_t>(steps), params.sinkhornEps);
        if (t + 1 == Slots || t + 1 == deferred) {
            if (valid > 0) {
                Fence<AscendC::HardEvent::V_MTE3, 0>();
                CopyUbToGm<CacheMode>(outputs.res + uint64_t(first) * 16, gates + 8, static_cast<uint16_t>(valid), 64U,
                                      6, 0);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(1);
        }
    } else {
        Compute::Fused256::ReadoutVf<D>(input, gate, result, rho, params.normEps);
    }
    return rho;
}

template <int D>
MEGA_MHC_ARCH35_DEVICE void StoreReadoutRow(__gm__ T* dst, __ubuf__ uint16_t* result)
{
    CopyUbToGm<4U>(reinterpret_cast<__gm__ uint16_t*>(dst), result, 1U, static_cast<uint32_t>(D * sizeof(T)));
}

__simd_vf__ inline void ZeroOcpMxScratchVf(__ubuf__ uint16_t* maxScaleAddr, __ubuf__ uint16_t* halfScaleAddr)
{
    using namespace AscendC;
    Reg::MaskReg all16 = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
    Reg::RegTensor<uint16_t> zeros;
    Reg::Duplicate(zeros, uint16_t(0), all16);
    Reg::StoreAlign(maxScaleAddr + 0U, zeros, all16);
    Reg::StoreAlign(maxScaleAddr + 128U, zeros, all16);
    Reg::StoreAlign(halfScaleAddr + 0U, zeros, all16);
    Reg::StoreAlign(halfScaleAddr + 128U, zeros, all16);
}

/** Exact OCP MXFP8 in-place compaction and writeback for one normalized BF16 row of length D (multiple of 512).
 * When out != nullptr (dual outputMode == 2), streams BF16 y first and overlaps its DMA with max-exp/scale
 * computation before synchronizing MTE3->V ahead of in-place FP8 compaction. */
template <int D>
MEGA_MHC_ARCH35_DEVICE void WriteOcpMxRow(__ubuf__ uint16_t* row, __ubuf__ float* gamma, __ubuf__ float* rho,
                                          uint64_t metaBase, __gm__ T* out, GM_ADDR quantGm, GM_ADDR scaleGm,
                                          uint64_t offset, int s)
{
    using namespace AscendC;
    namespace MxQ = Compute::MxQuant;
    constexpr uint32_t kGroups = D / kOcpMxGroupSize;
    constexpr uint16_t kDataLoops = static_cast<uint16_t>(D / MxQ::kInputElementsPerStep);
    constexpr uint16_t kScaleLoops =
        static_cast<uint16_t>((kGroups + MxQ::kB16VectorElements - 1U) / MxQ::kB16VectorElements);
    static_assert(D % MxQ::kInputElementsPerStep == 0U && kGroups * sizeof(uint16_t) <= kOcpMxScaleSlotBytes);

    Compute::Fused256::NormalizeReadout<D>(row, gamma, rho);
    if (out != nullptr) {
        FenceId<HardEvent::V_MTE3>(2 + s);
        StoreReadoutRow<D>(out + offset, row);
        SetFlag<HardEvent::MTE3_V>(2 + s);
    }

    auto* maxScaleAddr = UbAt<uint16_t>(metaBase + static_cast<uint64_t>(s) * kOcpMxScaleSlotBytes);
    auto* halfScaleAddr = UbAt<uint16_t>(metaBase + 2ULL * kOcpMxScaleSlotBytes);
    asc_vf_call<ZeroOcpMxScratchVf>(maxScaleAddr, halfScaleAddr);

    auto* values = reinterpret_cast<__ubuf__ bfloat16_t*>(row);
    auto* output = reinterpret_cast<__ubuf__ int8_t*>(row);
    const int64_t overflow = GetCtrlSpr<60, 60>();
    SetCtrlSpr<60, 60>(0);
    MxQ::ComputeMaxExpOCP<bfloat16_t>(values, maxScaleAddr, static_cast<uint32_t>(D), kDataLoops);
    MxQ::ComputeScaleOCP<bfloat16_t, fp8_e4m3fn_t>(maxScaleAddr, maxScaleAddr, halfScaleAddr, kGroups, kScaleLoops);
    if (out != nullptr) {
        WaitFlag<HardEvent::MTE3_V>(2 + s);
    }
    MxQ::ComputeData<RoundMode::CAST_TRUNC, RoundMode::CAST_RINT, bfloat16_t, fp8_e4m3fn_t>(
        values, halfScaleAddr, output, static_cast<uint32_t>(D), kDataLoops);
    SetCtrlSpr<60, 60>(overflow);

    FenceId<HardEvent::V_MTE3>(2 + s);
    CopyUbToGm<4U>(reinterpret_cast<__gm__ int8_t*>(quantGm) + offset, output, 1U, static_cast<uint32_t>(D));
    CopyUbToGm<4U>(reinterpret_cast<__gm__ uint8_t*>(scaleGm) + offset / kOcpMxGroupSize,
                   reinterpret_cast<__ubuf__ uint8_t*>(maxScaleAddr), 1U, kGroups);
}

template <int D, bool WithMid>
struct ReadoutWriter {
    using L = Layout<D, false, WithMid>;

    __gm__ T* out;
    GM_ADDR yQuant;
    GM_ADDR yScale;

    static constexpr int kRowFree = 2;

    static MEGA_MHC_ARCH35_DEVICE void PrimeRows()
    {
        for (int s = 0; s < kPingPongSlots; ++s) {
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(kRowFree + s);
        }
    }

    MEGA_MHC_ARCH35_DEVICE void AcquireRow(int s) const
    {
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(kRowFree + s);
    }

    MEGA_MHC_ARCH35_DEVICE void DrainRow(int s) const
    {
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(kRowFree + s);
    }

    MEGA_MHC_ARCH35_DEVICE auto Result(int s) const
    {
        return UbAt<uint16_t>(L::OutBase + s * D * sizeof(T));
    }

    MEGA_MHC_ARCH35_DEVICE void Store(int64_t row, int64_t totalRows, int s, __ubuf__ uint16_t* result,
                                      __ubuf__ float* rho) const
    {
        auto* gamma = UbAt<float>(L::Gamma1Base);
        if (row < totalRows && yQuant != nullptr && yScale != nullptr) {
            WriteOcpMxRow<D>(result, gamma, rho, L::PreEnd, out, yQuant, yScale, uint64_t(row) * D, s);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(kRowFree + s);
            return;
        }
        Compute::Fused256::NormalizeReadout<D>(result, gamma, rho);
        FenceId<AscendC::HardEvent::V_MTE3>(2 + s);
        if (out != nullptr && row < totalRows) {
            StoreReadoutRow<D>(out + uint64_t(row) * D, result);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(kRowFree + s);
    }
};

struct FrontAsyncInitArgs {
    __gm__ float* gamma0;
    __gm__ float* affine;
    __gm__ float* bias;
};

template <typename L>
MEGA_MHC_ARCH35_DEVICE void LoadFrontParams(const FrontAsyncInitArgs& init, bool loadAffine)
{
    if (init.gamma0 != nullptr) {
        LoadGamma<L::D>(UbAt<float>(L::FrontGammaBase), init.gamma0);
    }
    if (loadAffine) {
        CopyGmToUb(UbAt<float>(L::AffBase + 96 * 4), init.affine, 1U, 3U * sizeof(float));
        CopyGmToUb(UbAt<float>(L::AffBase + 64 * 4), init.bias, 1U, 24U * sizeof(float));
    }
}

template <typename L>
MEGA_MHC_ARCH35_DEVICE void PrepareFrontParams(bool hasRms0, bool prepareAffine)
{
    if (!hasRms0) {
        Compute::Fused256::FillOnes<L::D>(UbAt<float>(L::FrontGammaBase));
    }
    if (prepareAffine) {
        Compute::Fused256::PrepareAffine(UbAt<float>(L::AffBase));
    }
}

template <int D>
MEGA_MHC_ARCH35_DEVICE void LoadResidentPhiL0B(int localStep)
{
    const uint64_t dst = reinterpret_cast<uint64_t>(PhiL0B());
    const uint64_t src = reinterpret_cast<uint64_t>(ResidentPhiL1<D, false>(localStep));
    LoadL1ToL0<AscendC::TPosition::B2, T>(dst, src, 5U, 8U, 5U, 5U, false);
}

// Read only the active ND rows. Three planes require padding to 80 columns in L1.
template <int D, bool TwoParts>
MEGA_MHC_ARCH35_DEVICE void LoadPackedPhiFromGm(__gm__ T* phi, int kBase)
{
    using L = PreL1Layout<D, TwoParts>;
    constexpr uint16_t rows = TwoParts ? 48U : 72U;
    CopyGmToL1Nd2Nz(ResidentPhiL1<D, TwoParts>(0), phi + kBase, static_cast<uint16_t>(L::Steps), rows, Step, Step, L::K,
                    L::PhiColumns, 1U, L::PaddedPhiElements);
    Fence<AscendC::HardEvent::MTE2_MTE1, 0>();
}

template <int D, bool TwoParts = false>
struct ResidentReadoutWriter {
    using L = ResidentMidLayout<D, TwoParts>;

    __gm__ T* out;
    GM_ADDR yQuant;
    GM_ADDR yScale;

    MEGA_MHC_ARCH35_DEVICE void Store(int64_t row, int64_t totalRows, int s, __ubuf__ uint16_t* result,
                                      __ubuf__ float* rho) const
    {
        auto* gamma = UbAt<float>(L::SeparatedGamma1Base);
        if (row < totalRows && yQuant != nullptr && yScale != nullptr) {
            WriteOcpMxRow<D>(result, gamma, rho, L::SeparatedQuantBase, out, yQuant, yScale, uint64_t(row) * D, s);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(2 + s);
            return;
        }
        Compute::Fused256::NormalizeReadout<D>(result, gamma, rho);
        FenceId<AscendC::HardEvent::V_MTE3>(2 + s);
        if (out != nullptr && row < totalRows) {
            StoreReadoutRow<D>(out + uint64_t(row) * D, result);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(2 + s);
    }
};

} // namespace MegaMhc::Schedule::Fused256

#endif // OPS_TRANSFORMER_MHC_MEGA_MHC_ARCH35_FUSED256_TILES_H
