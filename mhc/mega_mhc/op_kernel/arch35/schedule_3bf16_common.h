/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef OPS_TRANSFORMER_MHC_MEGA_MHC_ARCH35_SCHEDULE_3BF16_COMMON_H
#define OPS_TRANSFORMER_MHC_MEGA_MHC_ARCH35_SCHEDULE_3BF16_COMMON_H

#include "fused256_tiles.h"

namespace MegaMhc::Schedule::Fused256 {

namespace CvEvent {
constexpr int CoefReady = 0;
constexpr int CoefFree = 2;
constexpr int Pre = 4;
constexpr int PhiReady = 6;
constexpr int FrontBase = 8;
constexpr int X2PublishedBase = 12;
} // namespace CvEvent

constexpr int PhiDirectEvent = 0;
constexpr int kPublishFenceEventId = 4;
constexpr int kVectorCreditBase = 4;
constexpr int kPostCoeffEvent = 4;
constexpr int kCohortWrapGen = 2;
constexpr int kCohortBaseOffset = 6;
constexpr int kCohortGenStride = 3;
constexpr int kMidCleanTailWaves = 12;

template <pipe_t Pipe>
MEGA_MHC_ARCH35_DEVICE void CubeNotify(int id)
{
    AscendC::CrossCoreSetFlag<Kernel::kPairSyncMode, Pipe>(static_cast<uint16_t>(id));
    AscendC::CrossCoreSetFlag<Kernel::kPairSyncMode, Pipe>(static_cast<uint16_t>(id + 16));
}

template <pipe_t Pipe>
MEGA_MHC_ARCH35_DEVICE void CubeWait(int id)
{
    AscendC::CrossCoreWaitFlag<Kernel::kPairSyncMode, Pipe>(static_cast<uint16_t>(id));
    AscendC::CrossCoreWaitFlag<Kernel::kPairSyncMode, Pipe>(static_cast<uint16_t>(id + 16));
}

MEGA_MHC_ARCH35_DEVICE void JoinVectors()
{
    AscendC::PipeBarrier<PIPE_MTE3>();
    AscendC::CrossCoreSetFlag<0, PIPE_MTE3>(8U);
    AscendC::CrossCoreWaitFlag<0, PIPE_MTE2>(8U);
}

MEGA_MHC_ARCH35_DEVICE void JoinVectorsMte3Only()
{
    AscendC::PipeBarrier<PIPE_MTE3>();
    AscendC::CrossCoreSetFlag<0, PIPE_MTE3>(8U);
    AscendC::CrossCoreWaitFlag<0, PIPE_MTE3>(8U);
}

MEGA_MHC_ARCH35_DEVICE void PublishX2Mte3Only(int parity)
{
    JoinVectorsMte3Only();
    AscendC::CrossCoreSetFlag<Kernel::kPairSyncMode, PIPE_MTE3>(
        static_cast<uint16_t>(CvEvent::X2PublishedBase + parity));
    Fence<AscendC::HardEvent::MTE3_MTE2, kPublishFenceEventId>();
}

MEGA_MHC_ARCH35_DEVICE void PublishResidentX2(int parity)
{
    JoinVectorsMte3Only();
    AscendC::CrossCoreSetFlag<Kernel::kPairSyncMode, PIPE_MTE3>(
        static_cast<uint16_t>(CvEvent::X2PublishedBase + parity));
}

MEGA_MHC_ARCH35_DEVICE void PublishX2ResidentMte3Only(int parity)
{
    PublishResidentX2(parity);
    Fence<AscendC::HardEvent::MTE3_MTE2, 0>();
}

MEGA_MHC_ARCH35_DEVICE uint16_t PreCohortJoinIdGen(int group, int generation)
{
    const int base = generation == kCohortWrapGen ? 0 : kCohortBaseOffset + kCohortGenStride * generation;
    return static_cast<uint16_t>(base + group);
}

MEGA_MHC_ARCH35_DEVICE void ArrivePreCohortJoin(uint16_t id)
{
    AscendC::CrossCoreSetFlag<0, PIPE_MTE3>(id);
}

template <int D>
MEGA_MHC_ARCH35_DEVICE void FinishPhiPack()
{
    using L = Layout<D>;
    for (int bufIdx = 0; bufIdx < L::PhiOutputBuffers; ++bufIdx) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(2 + bufIdx);
    }
    AscendC::CrossCoreSetFlag<Kernel::kPairSyncMode, PIPE_MTE3>(static_cast<uint16_t>(CvEvent::PhiReady));
}

template <typename L>
MEGA_MHC_ARCH35_DEVICE CubeCoreIds CubeAssignment()
{
    const int mixId = MixBlockIdx();
    return {mixId * 8, (mixId >> 4) * 128, (mixId & 15) * L::KPerSplit};
}

MEGA_MHC_ARCH35_DEVICE VectorCoreIds VectorAssignment()
{
    const int mixId = MixBlockIdx();
    const int group = mixId >> 4;
    const int split = mixId & 15;
    const int sub = AscendC::GetSubBlockIdx();
    return {mixId, group, split, sub, 1 - group, mixId * 8 + sub * 4};
}

MEGA_MHC_ARCH35_DEVICE void OpenVectorCredits()
{
    for (int s = 0; s < kPingPongSlots; ++s) {
        AscendC::CrossCoreSetFlag<Kernel::kPairSyncMode, PIPE_V>(static_cast<uint16_t>(CvEvent::FrontBase + s));
    }
    AscendC::CrossCoreSetFlag<Kernel::kPairSyncMode, PIPE_V>(static_cast<uint16_t>(CvEvent::Pre));
    for (int s = 0; s < kPingPongSlots; ++s) {
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(s);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(kVectorCreditBase + s);
    }
}

MEGA_MHC_ARCH35_DEVICE void DrainVectorCredits()
{
    for (int s = 0; s < kPingPongSlots; ++s) {
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(s);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(kVectorCreditBase + s);
        if (s == 0) {
            AscendC::CrossCoreWaitFlag<Kernel::kPairSyncMode, PIPE_MTE3>(static_cast<uint16_t>(CvEvent::CoefFree + s));
        }
    }
}

struct FrontPrefetchCursor {
    int wave;
    int colIdx;
    int bufIdx;
    int remaining; // Fused counts pending retirements. ResidentMid counts pending loads.
};

template <typename L, int Buffers>
MEGA_MHC_ARCH35_DEVICE void NextFrontPanel(FrontPrefetchCursor& cur)
{
    constexpr int unitsPerWave = L::Use512FrontPrefetch ? L::FrontTiles : (L::FrontTiles / 2);
    if (++cur.colIdx == unitsPerWave) {
        cur.colIdx = 0;
        ++cur.wave;
    }
    if (++cur.bufIdx == Buffers) {
        cur.bufIdx = 0;
    }
}

template <typename L>
MEGA_MHC_ARCH35_DEVICE bool LoadFrontHalf(int localTile, int bs, uint64_t base, int ready)
{
    const int half = L::Use512FrontPrefetch ? 0 : (localTile & 1);
    if (half == 0) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(ready);
    }
    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(bs);
    LoadFrontB(base, half, bs);
    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(bs);
    return L::Use512FrontPrefetch || half == 1;
}

MEGA_MHC_ARCH35_DEVICE void ReceivePostCoefficients(uint64_t base)
{
    CubeWait<PIPE_MTE1>(CvEvent::CoefReady);
    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(kPostCoeffEvent);
    LoadPostCoefficients(base);
    CubeNotify<PIPE_MTE1>(CvEvent::CoefFree);
    Fence<AscendC::HardEvent::MTE1_M, kPostCoeffEvent>();
}

template <uint16_t Rows = 16U>
MEGA_MHC_ARCH35_DEVICE void ComputeFrontPair(int bufIdx)
{
    AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(bufIdx);
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(bufIdx);
    DiagonalMad<0, Rows>(bufIdx);
    DiagonalMad<1, Rows>(bufIdx);
    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(bufIdx);
}

template <int D>
MEGA_MHC_ARCH35_DEVICE void PublishFrontPair(int bufIdx)
{
    FenceId<AscendC::HardEvent::M_FIX>(bufIdx);
    CubeWait<PIPE_FIX>(CvEvent::FrontBase + bufIdx);
    StoreSplitN<D>(bufIdx);
    CubeNotify<PIPE_FIX>(CvEvent::FrontBase + bufIdx);
    AscendC::SetFlag<AscendC::HardEvent::FIX_M>(bufIdx);
}

/** Prefetch one Post or readout panel (512 cols for odd FrontTiles, 1024 cols for even FrontTiles) into L1 NZ. */
template <typename L>
MEGA_MHC_ARCH35_DEVICE void ResidentFrontPrefetch(__gm__ T* residual, FrontPrefetchCursor& cur, const CubeCoreIds& ids,
                                                  int64_t totalRows)
{
    if (cur.remaining <= 0) {
        return;
    }
    const int bufIdx = cur.bufIdx;
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(bufIdx);
    LoadFrontPanel<L>(residual, cur.wave, cur.colIdx, bufIdx * L::FrontPanelBytes, ids, totalRows);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(bufIdx);

    --cur.remaining;
    NextFrontPanel<L, L::FrontRingCount>(cur);
}

template <typename L>
MEGA_MHC_ARCH35_DEVICE void ResidentFrontLoadB(__gm__ T* residual, int localTile, int bufIdx, FrontPrefetchCursor& cur,
                                               int& loadBufIdx, const CubeCoreIds& ids, int64_t totalRows)
{
    const int ps = loadBufIdx;
    if (LoadFrontHalf<L>(localTile, bufIdx, ps * L::FrontPanelBytes, ps)) {
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(ps);
        if (++loadBufIdx == L::FrontRingCount) {
            loadBufIdx = 0;
        }
        ResidentFrontPrefetch<L>(residual, cur, ids, totalRows);
    }
}

// Post releases each tile. Readout must hold all D columns until RMSNorm1 consumes the row.
template <typename L>
MEGA_MHC_ARCH35_DEVICE void PublishReadoutTile(int block, int tile, int bufIdx)
{
    constexpr int planes = Fused256Policy::ReadoutPlanes(L::D);
    constexpr int rows = Fused256Policy::ReadoutRows;
    const int plane = (block / L::FrontTiles) % planes;
    const int ready = CvEvent::FrontBase + plane;
    FenceId<AscendC::HardEvent::M_FIX>(bufIdx);
    if (tile == 0) {
        CubeWait<PIPE_FIX>(ready);
    }
    auto* dst = UbAt<float>(uint64_t(plane * rows * L::D + tile * 512) * sizeof(float));
    CopyL0cToUbFront<rows, L::D>(dst, FrontC(bufIdx));
    if (tile + 1 == L::FrontTiles) {
        CubeNotify<PIPE_FIX>(ready);
    }
    AscendC::SetFlag<AscendC::HardEvent::FIX_M>(bufIdx);
}

// Alternate L0B and L0C slots across wave boundaries. L0A coefficients last one wave.
template <typename L, bool Readout>
__attribute__((noinline)) __aicore__ void RunFrontCubeStream(__gm__ T* residual, int waves, FrontPrefetchCursor& cur,
                                                             int& loadBufIdx, const CubeCoreIds& ids, int64_t totalRows)
{
    const int tiles = waves * L::FrontTiles;
    for (int s = 0; s < kPingPongSlots; ++s) {
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(s);
    }
    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(kPostCoeffEvent);
    ResidentFrontLoadB<L>(residual, 0, 0, cur, loadBufIdx, ids, totalRows);
    ResidentFrontLoadB<L>(residual, 1, 1, cur, loadBufIdx, ids, totalRows);
    for (int block = 0; block < tiles; ++block) {
        const int localTile = block % L::FrontTiles;
        const int bufIdx = block & 1;
        if (localTile == 0) {
            ReceivePostCoefficients(L::FrontRingCoefBase);
        }
        ComputeFrontPair<Readout ? Fused256Policy::ReadoutRows : 16U>(bufIdx);
        if (localTile + 1 == L::FrontTiles) {
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(kPostCoeffEvent);
        }
        if (block + 2 < tiles) {
            ResidentFrontLoadB<L>(residual, (block + 2) % L::FrontTiles, bufIdx, cur, loadBufIdx, ids, totalRows);
        }
        if constexpr (Readout) {
            PublishReadoutTile<L>(block, localTile, bufIdx);
        } else {
            PublishFrontPair<L::D>(bufIdx);
        }
    }
    for (int bufIdx = 0; bufIdx < 2; ++bufIdx) {
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(bufIdx);
    }
    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(kPostCoeffEvent);
}

/** Start the L1 ring and retire all panel DMAs. Post hands its FIX credits to Pre. */
template <typename L, bool Readout>
MEGA_MHC_ARCH35_DEVICE void RunFrontRing(__gm__ T* input, int waves, const CubeCoreIds& ids, int64_t totalRows)
{
    constexpr int panels = L::Use512FrontPrefetch ? L::FrontTiles : L::FrontTiles / 2;
    FrontPrefetchCursor cur{0, 0, 0, waves * panels};
    int loadBufIdx = 0;
    for (int s = 0; s < L::FrontRingCount; ++s) {
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(s);
    }
    for (int s = 0; s < kPingPongSlots; ++s) {
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(s);
    }
    CubeNotify<PIPE_MTE1>(CvEvent::CoefFree);
    for (int p = 0; p < L::FrontRingCount; ++p) {
        ResidentFrontPrefetch<L>(input, cur, ids, totalRows);
    }
    RunFrontCubeStream<L, Readout>(input, waves, cur, loadBufIdx, ids, totalRows);
    for (int s = 0; s < L::FrontRingCount; ++s) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(s);
    }
}

MEGA_MHC_ARCH35_DEVICE void OpenPreOperands(bool initPhi)
{
    for (int s = 0; s < kPingPongSlots; ++s) {
        AscendC::HSetFlag<AscendC::HardEvent::M_MTE1, AscendC::MemoryT::L0A, true>(static_cast<int32_t>(s));
    }
    if (initPhi) {
        AscendC::HSetFlag<AscendC::HardEvent::M_MTE1, AscendC::MemoryT::L0B, true>(EVENT_ID0);
    }
    AscendC::HSetFlag<AscendC::HardEvent::M_MTE1, AscendC::MemoryT::L0B, true>(EVENT_ID2);
}

MEGA_MHC_ARCH35_DEVICE void DrainPreOperands(bool releasePhi)
{
    for (int s = 0; s < kPingPongSlots; ++s) {
        AscendC::HWaitFlag<AscendC::HardEvent::M_MTE1, AscendC::MemoryT::L0A, true>(static_cast<int32_t>(s));
    }
    if (releasePhi) {
        AscendC::HWaitFlag<AscendC::HardEvent::M_MTE1, AscendC::MemoryT::L0B, true>(EVENT_ID0);
    }
    AscendC::HWaitFlag<AscendC::HardEvent::M_MTE1, AscendC::MemoryT::L0B, true>(EVENT_ID2);
}

// Attach the L0B event to the last load, including the contiguous three-plane resident panel.
template <int D, bool Resident, bool TwoParts = false>
MEGA_MHC_ARCH35_DEVICE void PrefetchPhi(int localStep)
{
    AscendC::HWaitFlag<AscendC::HardEvent::M_MTE1, AscendC::MemoryT::L0B, false>(EVENT_ID0);
    if constexpr (!Resident && !TwoParts) {
        LoadPhiBody<D>(localStep);
    }
    AscendC::HSetFlag<AscendC::HardEvent::MTE1_M, AscendC::MemoryT::L0B, false>(EVENT_ID0);
    if constexpr (TwoParts) {
        __cbuf__ T* src;
        if constexpr (Resident) {
            src = ResidentPhiL1<D, TwoParts>(localStep);
        } else {
            src = PhiL1<D, TwoParts>(localStep);
        }
        LoadL1ToL0<AscendC::TPosition::B2, T>(reinterpret_cast<uint64_t>(PhiL0B()), reinterpret_cast<uint64_t>(src), 3U,
                                              8U, 3U, 3U, false);
    } else if constexpr (Resident) {
        LoadResidentPhiL0B<D>(localStep);
    } else {
        LoadPhiTail<D>(localStep);
    }
}

template <typename L>
MEGA_MHC_ARCH35_DEVICE void PreLoadA(int xBufIdx, int s)
{
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(L::XBufferEventBase + xBufIdx);
    AscendC::HWaitFlag<AscendC::HardEvent::M_MTE1, AscendC::MemoryT::L0A, false>(static_cast<int32_t>(s));
    AscendC::HSetFlag<AscendC::HardEvent::MTE1_M, AscendC::MemoryT::L0A, false>(static_cast<int32_t>(s));
    LoadXToL0<L>(xBufIdx, s);
}

template <typename L, bool Resident, bool WaitForWave>
MEGA_MHC_ARCH35_DEVICE void PrefetchX(__gm__ T* x, int wave, int step, int bufIdx, const CubeCoreIds& ids,
                                      int64_t totalRows)
{
    if constexpr (WaitForWave) {
        if (wave > 0 && step == 0) {
            constexpr int ringMask = Resident ? 3 : 1;
            CubeWait<PIPE_MTE2>(CvEvent::X2PublishedBase + (wave & ringMask));
        }
    }
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(L::XBufferEventBase + bufIdx);
    LoadXBuffer<L, Resident>(x, wave, step, bufIdx, ids, totalRows);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(L::XBufferEventBase + bufIdx);
}

// Accumulate X * phi and X * X^T in the same L0A pass. Refill X after panel 4.
template <typename L, bool Init, bool Resident, typename PrepareB>
MEGA_MHC_ARCH35_DEVICE void PrePanelStep(__cc__ float* c, __gm__ T* x, int wave, int j, int xBufIdx, int waves,
                                         const CubeCoreIds& ids, int64_t totalRows, PrepareB prepareB)
{
    static_assert(L::PreBuffers % 2 == 0, "L0A ping-pong must alternate across L1 wrap");
    const int bufIdx = xBufIdx & 1;
    AscendC::HWaitFlag<AscendC::HardEvent::MTE1_M, AscendC::MemoryT::L0A, false>(static_cast<int32_t>(bufIdx));
    AscendC::HWaitFlag<AscendC::HardEvent::MTE1_M, AscendC::MemoryT::L0B, false>(EVENT_ID0);
    for (int panel = 0; panel < 8; ++panel) {
        if (panel == 7) {
            AscendC::HSetFlag<AscendC::HardEvent::M_MTE1, AscendC::MemoryT::L0B, false>(EVENT_ID0);
        }
        ProjectPanel<Init, L::TwoParts>(c, bufIdx, panel);
        if (panel == 0) {
            AscendC::HWaitFlag<AscendC::HardEvent::M_MTE1, AscendC::MemoryT::L0B, false>(EVENT_ID2);
            AscendC::HSetFlag<AscendC::HardEvent::MTE1_M, AscendC::MemoryT::L0B, false>(EVENT_ID2);
            LoadGramPanel<L>(xBufIdx);
            if (j + 1 < L::Steps) {
                PreLoadA<L>((xBufIdx + 1) % L::PreBuffers, bufIdx ^ 1);
            }
        }
        if (panel == 4) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(L::XBufferEventBase + xBufIdx);
            const int nextRaw = j + L::PreBuffers;
            const bool wraps = (nextRaw >= L::Steps);
            const int nextWave = wraps ? (wave + 1) : wave;
            const int nextLocal = wraps ? (nextRaw - L::Steps) : nextRaw;
            if (nextWave < waves) {
                PrefetchX<L, Resident, true>(x, nextWave, nextLocal, xBufIdx, ids, totalRows);
            }
        }
    }
    prepareB(j);
    AscendC::HWaitFlag<AscendC::HardEvent::MTE1_M, AscendC::MemoryT::L0B, false>(EVENT_ID2);
    for (int panel = 0; panel < 8; ++panel) {
        if (panel == 7) {
            AscendC::HSetFlag<AscendC::HardEvent::M_MTE1, AscendC::MemoryT::L0A, false>(static_cast<int32_t>(bufIdx));
            AscendC::HSetFlag<AscendC::HardEvent::M_MTE1, AscendC::MemoryT::L0B, false>(EVENT_ID2);
        }
        GramPanel<Init, L::TwoParts>(c, bufIdx, panel);
    }
}

// The first K panel initializes L0C. All following panels accumulate in the original K order.
template <typename L, bool Resident, typename PrepareB>
MEGA_MHC_ARCH35_DEVICE void ProjectWave(__gm__ T* x, int wave, int waves, int firstBufIdx, const CubeCoreIds& ids,
                                        int64_t totalRows, PrepareB prepareB)
{
    auto* c = PreC();
    if (wave > 0) {
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(5);
    }
    PrePanelStep<L, true, Resident>(c, x, wave, 0, firstBufIdx, waves, ids, totalRows, prepareB);
    int xBufIdx = (firstBufIdx + 1) % L::PreBuffers;
    for (int j = 1; j < L::Steps; ++j) {
        PrePanelStep<L, false, Resident>(c, x, wave, j, xBufIdx, waves, ids, totalRows, prepareB);
        xBufIdx = (xBufIdx + 1) % L::PreBuffers;
    }
    Fence<AscendC::HardEvent::M_FIX, 5>();
    CubeWait<PIPE_FIX>(CvEvent::Pre);
    StoreProjection<L, Resident>(c);
    CubeNotify<PIPE_FIX>(CvEvent::Pre);
    AscendC::SetFlag<AscendC::HardEvent::FIX_M>(5);
}

// Return the FIX slot after compaction. The scratch store reads a different UB region.
template <bool PhiPrePacked, uint8_t CacheMode, bool TwoParts = false>
MEGA_MHC_ARCH35_DEVICE void ReceivePartials(__gm__ float* scratch, int waveParity, const VectorCoreIds& ids,
                                            __ubuf__ float* source, uint64_t collectBase)
{
    auto* collected = UbAt<float>(collectBase);
    AscendC::CrossCoreWaitFlag<Kernel::kPairSyncMode, PIPE_V>(static_cast<uint16_t>(CvEvent::Pre));
    Compute::Fused256::CompactPartials<PhiPrePacked, TwoParts>(source, collected, ids.sub);
    AscendC::CrossCoreSetFlag<Kernel::kPairSyncMode, PIPE_V>(static_cast<uint16_t>(CvEvent::Pre));
    Fence<AscendC::HardEvent::V_MTE3, 0>();
    SavePartials<CacheMode>(scratch, waveParity, ids, collected);
}

template <int D, bool PhiPrePacked, bool WithMid, bool TwoParts>
MEGA_MHC_ARCH35_DEVICE void StagePartials(__gm__ float* scratch, int waveParity, const VectorCoreIds& ids)
{
    using L = Layout<D, false, WithMid>;
    ReceivePartials<PhiPrePacked, 1U, TwoParts>(scratch, waveParity, ids, PreCv<D>(), L::CollectBase);
}

template <int D>
MEGA_MHC_ARCH35_DEVICE void PrefetchHout(__gm__ T* h, int64_t first, int valid, bool cacheH = false,
                                         uint64_t destination = Layout<D>::HoutBase)
{
    LoadHout<D>(h, first, valid, cacheH, destination);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
}

MEGA_MHC_ARCH35_DEVICE void PrefetchCoef(__ubuf__ float* raw, __gm__ float* post, __gm__ float* res, int64_t first,
                                         int valid, int coefLoadEvent)
{
    LoadCoefficients(raw, post, res, first, valid);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(coefLoadEvent);
}

template <bool Readout>
MEGA_MHC_ARCH35_DEVICE void PublishFrontCoefficients(__ubuf__ float* raw, __ubuf__ T* packed, uint64_t base, int sub,
                                                     uint32_t rows)
{
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(4);
    Compute::Fused256::PackFrontCoefficients<Readout>(raw, packed, rows);
    FenceId<AscendC::HardEvent::V_MTE3>(4);
    AscendC::CrossCoreWaitFlag<Kernel::kPairSyncMode, PIPE_MTE3>(static_cast<uint16_t>(CvEvent::CoefFree));
    StorePostCoefficients(packed, base, sub);
    AscendC::CrossCoreSetFlag<Kernel::kPairSyncMode, PIPE_MTE3>(static_cast<uint16_t>(CvEvent::CoefReady));
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(4);
}

MEGA_MHC_ARCH35_DEVICE void PublishPostCoefficients(__ubuf__ float* raw, __ubuf__ T* packed, uint64_t base, int sub,
                                                    bool prepared)
{
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(prepared ? 5 : 2);
    PublishFrontCoefficients<false>(raw, packed, base, sub, Fused256Policy::ReadoutRows);
}

enum class PostStorage {
    Gm,
    KeepFirst,
    KeepAll
};

// AIV returns the FIX credit after reading the column, before the independent x2 writeback.
template <typename L, bool MidSum, PostStorage Storage>
MEGA_MHC_ARCH35_DEVICE void RunPostColumn(__gm__ T* x2, int64_t first, int valid, int col, int bufIdx,
                                          __ubuf__ T* input, __ubuf__ float* midSums)
{
    constexpr bool keepAll = Storage == PostStorage::KeepAll;
    constexpr bool keepFirst = Storage == PostStorage::KeepFirst;
    __ubuf__ T* out;
    if constexpr (keepAll) {
        out = UbAt<T>(L::RetainedPostBase);
    } else {
        int base = L::OutputBase;
        if constexpr (keepFirst) {
            base = L::RetainedFrontOutputBase;
        }
        out = UbAt<T>(base + bufIdx * Fused256Policy::WaveOutputBufferBytes);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(bufIdx);
    }
    const uint16_t ready = static_cast<uint16_t>(CvEvent::FrontBase + bufIdx);
    AscendC::CrossCoreWaitFlag<Kernel::kPairSyncMode, PIPE_V>(ready);
    ComputePostColumn<L, MidSum, keepAll>(bufIdx, col, input, out, midSums);
    AscendC::CrossCoreSetFlag<Kernel::kPairSyncMode, PIPE_V>(ready);
    if constexpr (!keepAll) {
        FenceId<AscendC::HardEvent::V_MTE3>(bufIdx);
        StoreX2Col<L::D>(x2, out, first, keepFirst ? 1 : 0, valid, col);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(bufIdx);
        if constexpr (keepFirst) {
            Compute::Fused256::RetainPostToken<L::D>(out, UbAt<T>(L::RetainedPostBase), col);
        }
    }
}

} // namespace MegaMhc::Schedule::Fused256

#endif // OPS_TRANSFORMER_MHC_MEGA_MHC_ARCH35_SCHEDULE_3BF16_COMMON_H
