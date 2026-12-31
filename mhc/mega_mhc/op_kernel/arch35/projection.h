/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef OPS_TRANSFORMER_MHC_MEGA_MHC_PROJECTION_H
#define OPS_TRANSFORMER_MHC_MEGA_MHC_PROJECTION_H

#include <type_traits>
#include "compute/mega_mhc_pre.h"
#include "compute/projection_cube.h"
#include "transfer.h"

namespace MegaMhc::Schedule {
using namespace AscendC;

constexpr uint32_t kProjectionStageSlots = 2U;

/** Refill a projection slot after its last Vector read or in-place Mid writeback. */
template <typename T, bool MID_ON_LOAD = false>
__aicore__ inline void PrefetchProjectionRows(Kernel::Tensors<T>& tensors, const MegaMhcTilingData& tiling,
                                              uint64_t firstRow, uint32_t rows, uint64_t kStart, uint32_t kCount,
                                              const LocalTensor<T>& input, event_t event)
{
    WaitFlag<MID_ON_LOAD ? HardEvent::MTE3_MTE2 : HardEvent::V_MTE2>(event);
    DataCopyExtParams copyParams{static_cast<uint16_t>(rows), static_cast<uint32_t>(kCount * sizeof(T)),
                                 static_cast<uint32_t>((tiling.k - kCount) * sizeof(T)), 0, 0};
    DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
    DataCopyPad(input, tensors.x2Out[firstRow * tiling.k + kStart], copyParams, padParams);
    SetFlag<HardEvent::MTE2_V>(event);
}

/** Stage packed x2 through UB into FP32 GM or L1 NZ, optionally applying Mid gamma on load. */
template <typename T, typename StageTransfer, bool ASYNC_STAGE = false, bool MID_ON_LOAD = false>
__aicore__ inline void StageProjectionRows(Kernel::Tensors<T>& tensors, const MegaMhcTilingData& tiling,
                                           uint64_t firstRow, uint32_t rows, uint64_t kStart, uint32_t kCount,
                                           uint64_t stageOffset, uint32_t bufIdx, uint32_t rowStart,
                                           const LocalTensor<T>& input0, const LocalTensor<T>& input1,
                                           const LocalTensor<float>& stage, const LocalTensor<float>& squares,
                                           uint32_t tile, uint32_t tileCount, uint32_t kIndex,
                                           const LocalTensor<Compute::RmsWeightType>& midWeight,
                                           const LocalTensor<float>& midScale)
{
    if (rows == 0U) {
        return;
    }
    const bool singleInput = tiling.projectionInputSlots == 1U;
    const bool evenTile = (tile & 1U) == 0U;
    const auto input = singleInput || evenTile ? input0 : input1;
    const auto next = evenTile ? input1 : input0;
    const event_t event = singleInput || evenTile ? EVENT_ID2 : EVENT_ID3;
    const event_t nextEvent = evenTile ? EVENT_ID3 : EVENT_ID2;
    const bool hasNext = tile + 1U < tileCount;
    if (!MID_ON_LOAD && tile == 0U) {
        PrefetchProjectionRows<T, MID_ON_LOAD>(tensors, tiling, firstRow, rows, kStart, kCount, input, event);
    }
    WaitFlag<HardEvent::MTE2_V>(event);
    if (!singleInput && hasNext) {
        PrefetchProjectionRows<T, MID_ON_LOAD>(tensors, tiling, firstRow, rows, kStart + tiling.l1K,
                                               Kernel::PlannedL1TileKCount(tiling, kIndex, tile + 1U), next, nextEvent);
    }
    const event_t stageEvent =
        tiling.stageUbSlots == kProjectionStageSlots && (bufIdx & 1U) == 0U ? EVENT_ID1 : EVENT_ID2;
    if constexpr (ASYNC_STAGE) {
        WaitFlag<HardEvent::MTE3_V>(stageEvent);
    }
    if constexpr (MID_ON_LOAD) {
        auto inputPtr = reinterpret_cast<__ubuf__ T*>(input.GetPhyAddr());
        auto nz = reinterpret_cast<__ubuf__ float*>(stage.GetPhyAddr());
        auto stats = reinterpret_cast<__ubuf__ float*>(squares.GetPhyAddr());
        auto gamma = reinterpret_cast<__ubuf__ Compute::RmsWeightType*>(midWeight.GetPhyAddr()) + tile * tiling.l1K;
        auto scale = reinterpret_cast<__ubuf__ float*>(midScale.GetPhyAddr());
        if (hasNext) {
            Compute::MidProjectionStageTile<T, false>(inputPtr, rows, tiling.stageRowStride, nz, stats, gamma, scale,
                                                      tile);
        } else {
            Compute::MidProjectionStageTile<T, true>(inputPtr, rows, tiling.stageRowStride, nz, stats, gamma, scale,
                                                     tile);
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
        DataCopyExtParams copy{static_cast<uint16_t>(rows), static_cast<uint32_t>(kCount * sizeof(T)), 0U,
                               static_cast<uint32_t>((tiling.k - kCount) * sizeof(T)), 0U};
        DataCopyPad(tensors.x2Out[firstRow * tiling.k + kStart], input, copy);
        SetFlag<HardEvent::MTE3_MTE2>(event);
    } else {
        auto src = reinterpret_cast<__ubuf__ T*>(input.GetPhyAddr());
        auto dst = reinterpret_cast<__ubuf__ float*>(stage.GetPhyAddr());
        auto stats = reinterpret_cast<__ubuf__ float*>(squares.GetPhyAddr());
        const uint32_t stride = StageTransfer::kPackedNz ? tiling.stageRowStride : tiling.l1K;
        Compute::PrepareProjectionTile<T, StageTransfer::kPackedNz>(src, rows, kCount, stride, dst, stats);
        SetFlag<HardEvent::V_MTE2>(event);
    }
    if constexpr (ASYNC_STAGE) {
        StageTransfer::StoreAivRowAsync(tensors.stage, stageOffset, stage, bufIdx, rowStart, rows, tiling, stageEvent);
    } else {
        StageTransfer::StoreAivRow(tensors.stage, stageOffset, stage, bufIdx, rowStart, rows, tiling);
    }
    if (singleInput && hasNext) {
        PrefetchProjectionRows<T, MID_ON_LOAD>(tensors, tiling, firstRow, rows, kStart + tiling.l1K,
                                               Kernel::PlannedL1TileKCount(tiling, kIndex, tile + 1U), input, event);
    }
}

/** Store every ordered K partial in its own FP32 workspace plane. */
struct SeparatePartials {
    static constexpr bool kCompact = false;
    /** Offset(group,row)=group*T*stride+row*stride. */
    __aicore__ inline static uint64_t Offset(const MegaMhcTilingData& tiling, uint32_t group, uint64_t row)
    {
        return static_cast<uint64_t>(group) * tiling.totalRows * tiling.nzN + row * tiling.nzN;
    }
    __aicore__ inline static void BeforeWrite(uint32_t group, bool last) {}
    __aicore__ inline static void AfterWrite(bool last) {}
    __aicore__ inline static void End() {}
};

/** Accumulate ordered FP32 K partials into one BS-owned workspace plane. */
struct CompactPartials {
    static constexpr bool kCompact = true;
    /** Offset(row)=row*stride; one full-K Cube owns the row. */
    __aicore__ inline static uint64_t Offset(const MegaMhcTilingData& tiling, uint32_t group, uint64_t row)
    {
        return row * tiling.nzN;
    }
    /** Overwrite group zero, then add each subsequent complete partial in FP32. */
    __aicore__ inline static void BeforeWrite(uint32_t group, bool last)
    {
        if (last) {
            if (group == 0U) {
                DisableDmaAtomic();
            } else {
                SetAtomicAdd<float>();
            }
        }
    }
    /** Complete FIX before the next group's MMAD to preserve partial addition order. */
    __aicore__ inline static void AfterWrite(bool last)
    {
        if (last) {
            SetFlag<HardEvent::FIX_M>(EVENT_ID2);
            WaitFlag<HardEvent::FIX_M>(EVENT_ID2);
        }
    }
    /** Restore non-atomic output mode after all Cube partial stores. */
    __aicore__ inline static void End()
    {
        DisableDmaAtomic();
    }
};

/** Empty wave policy for projection of already materialized x2 rows. */
struct NoWavePipeline {
    static constexpr bool kPostLookahead = false;
    static constexpr bool kMidOnLoad = false;
};

template <typename P, typename = void>
struct WavePipelineTraits {
    static constexpr bool kPostLookahead = false;
    static constexpr bool kMidOnLoad = false;
};

template <typename P>
struct WavePipelineTraits<P, std::void_t<decltype(P::kPostLookahead), decltype(P::kMidOnLoad)>> {
    static constexpr bool kPostLookahead = P::kPostLookahead;
    static constexpr bool kMidOnLoad = P::kMidOnLoad;
};

/**
 * Run the shared M/K loop: partial[M,Q]=sum_K(FP32(x2[M,K])*phi[Q,K]).
 * StageTransfer owns A handoff; PartialStore owns ordered K-partial writes.
 * Pipeline advances adjacent Post/Pre/RMS1 waves at the schedule progress points.
 */
template <typename T, typename StageTransfer, bool USE_HF32, bool WAVE_PRODUCER = false,
          typename Pipeline = NoWavePipeline, bool ASYNC_STAGE = true, typename PartialStore = SeparatePartials>
__aicore__ inline void RunProjectionScheduleImpl(Kernel::Tensors<T>& tensors, const MegaMhcTilingData& tiling,
                                                 TPipe* pipe)
{
    constexpr bool kPostLookahead = WAVE_PRODUCER && WavePipelineTraits<Pipeline>::kPostLookahead;
    constexpr bool kMidOnLoad = WAVE_PRODUCER && WavePipelineTraits<Pipeline>::kMidOnLoad;
    const uint32_t a1BufCount = L1ABuffers(tiling.reservedPad);
    const uint32_t a1BufferMask = a1BufCount - 1U;
    Cube::ProjectionCube<USE_HF32> cube;
    if ASCEND_IS_AIC {
        cube.Init(pipe, &tiling);
        StageTransfer::SeedPairCredits(a1BufCount, false);
        const uint32_t aicIndex = GetBlockIdx();
        const uint32_t mIndex = aicIndex / tiling.kGrid;
        const uint32_t kIndex = aicIndex % tiling.kGrid;
        const uint32_t l1TileCount = Kernel::PlannedL1TileCount(tiling, kIndex);

        const bool l1ResidentB = (tiling.reservedPad & kL1BResidentFlag) != 0U;
        const uint64_t kStart = Kernel::PlannedKStart(tiling, kIndex);
        const bool preloadAllB =
            l1ResidentB && l1TileCount > 0U && tiling.mWaveCount > 0U && Kernel::GetWaveRows(tiling, mIndex, 0U) != 0U;
        if (preloadAllB) {
            const uint32_t kCount0 = Kernel::PlannedL1TileKCount(tiling, kIndex, 0U);
            cube.EnqueuePreloadB(tensors.phi, static_cast<uint32_t>(kStart), kCount0, 0U);
            cube.SignalPreloadBComplete(Cube::kL1BEvent0);
            if (l1TileCount > 1U) {
                for (uint32_t preloadTile = 1U; preloadTile < l1TileCount; ++preloadTile) {
                    const uint32_t kCountT = Kernel::PlannedL1TileKCount(tiling, kIndex, preloadTile);
                    cube.EnqueuePreloadB(
                        tensors.phi, static_cast<uint32_t>(kStart + static_cast<uint64_t>(preloadTile) * tiling.l1K),
                        kCountT, preloadTile);
                }
                cube.SignalPreloadBComplete(Cube::kL1BEvent1);
            }
        }
        const bool perCorePartial = tiling.partialGroupCount == tiling.kGrid;
        const uint32_t baseGroupIndex = perCorePartial ? kIndex : static_cast<uint32_t>(kStart / tiling.partialGroupK);
        const uint64_t baseGroupStart =
            perCorePartial ? kStart : static_cast<uint64_t>(baseGroupIndex) * tiling.partialGroupK;
        const uint64_t baseGroupSpan =
            perCorePartial ? static_cast<uint64_t>(tiling.k) : static_cast<uint64_t>(tiling.partialGroupK);
        for (uint32_t wave = 0; wave < tiling.mWaveCount; ++wave) {
            uint32_t groupIndex = baseGroupIndex;
            uint64_t groupStart = baseGroupStart;
            uint64_t groupEnd = groupStart + baseGroupSpan;
            uint64_t kTileStart = kStart;
            const uint32_t mRows = Kernel::GetWaveRows(tiling, mIndex, wave);
            const uint64_t mStart =
                static_cast<uint64_t>(wave) * tiling.rowsPerWave + static_cast<uint64_t>(mIndex) * tiling.mTile;
            for (uint32_t tile = 0; tile < l1TileCount; ++tile, kTileStart += tiling.l1K) {
                uint32_t kCount = 0;
                uint32_t l0FullLoops = 0;
                uint32_t l0Tail = 0;
                uint32_t tailLoadKStep = 0;

                Kernel::GetPlannedL1Tile(tiling, kIndex, tile, kCount, l0FullLoops, l0Tail, tailLoadKStep);
                if (!perCorePartial && kTileStart >= groupEnd) {
                    ++groupIndex;
                    groupStart = groupEnd;
                    groupEnd += tiling.partialGroupK;
                }
                const uint32_t activeK = kCount;
                const uint32_t sequence = wave * l1TileCount + tile;
                const uint32_t l1Slot = sequence & a1BufferMask;
                const uint32_t bSlot = l1ResidentB ? tile : (tile & 1U);
                const uint64_t stageSlot =
                    (static_cast<uint64_t>(aicIndex) * kProjectionSlots + (sequence & 1U)) * tiling.mTile * tiling.l1K;

                if (!l1ResidentB) {
                    if (mRows != 0U) {
                        cube.LoadB(tensors.phi, static_cast<uint32_t>(kTileStart), static_cast<uint32_t>(activeK),
                                   bSlot);
                    }
                }
                StageTransfer::WaitPair(l1Slot);
                if (mRows != 0U) {
                    StageTransfer::LoadA1(cube, tensors.stage, stageSlot, mRows, tiling.nzM,
                                          static_cast<uint32_t>(activeK), l1Slot);
                }
                StageTransfer::AfterLoad(l1Slot);
                if (mRows != 0U) {
                    if (preloadAllB && wave == 0U) {
                        if (tile == 0U) {
                            cube.WaitPreloadBComplete(Cube::kL1BEvent0);
                        } else if (tile == 1U) {
                            cube.WaitPreloadBComplete(Cube::kL1BEvent1);
                        }
                    }
                    const bool firstInPartial = perCorePartial ? (tile == 0U) : (kTileStart == groupStart);
                    const bool lastInPartial =
                        perCorePartial ? (tile + 1U == l1TileCount) :
                                         (kTileStart + activeK >= groupEnd || kTileStart + activeK == tiling.k);
                    const uint64_t partialOffset = PartialStore::Offset(tiling, groupIndex, mStart);
                    PartialStore::BeforeWrite(groupIndex, lastInPartial);
                    cube.ComputeL1Tile(mRows, tiling.nzM, l0FullLoops, l0Tail, tailLoadKStep, firstInPartial,
                                       lastInPartial, l1Slot, tensors.partialMm, partialOffset, bSlot, 0U, !l1ResidentB,
                                       false, 0ULL, true);
                    PartialStore::AfterWrite(lastInPartial);
                }
                StageTransfer::AfterConsume(l1Slot);
            }
            if constexpr (WAVE_PRODUCER) {
                Pipeline::PublishProjection(tiling, wave);
            }
        }
        cube.End();
        PartialStore::End();
    }

    if ASCEND_IS_AIV {
        TBuf<TPosition::VECCALC> rmsRowsBuffer;
        TBuf<TPosition::VECCALC> stageTileBuffer;
        TBuf<TPosition::VECCALC> prefetchBuffer;
        const uint32_t statElements =
            kMidOnLoad ? tiling.l1KFullLoops * Compute::kRegFloatLanes : tiling.projectionRows;
        Kernel::InitUbBuffer(pipe, rmsRowsBuffer, statElements * sizeof(float));
        Kernel::InitUbBuffer(pipe, stageTileBuffer,
                             tiling.stageUbSlots * tiling.stageRowStride * tiling.l1K * sizeof(float));
        const bool singleInput = tiling.projectionInputSlots == 1U;
        if (!singleInput) {
            Kernel::InitUbBuffer(pipe, prefetchBuffer, tiling.projectionRows * tiling.l1K * sizeof(T));
        }
        if constexpr (ASYNC_STAGE) {
            SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
            if (tiling.stageUbSlots == kProjectionStageSlots) {
                SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
            }
        }
        constexpr HardEvent inputCredit = kMidOnLoad ? HardEvent::MTE3_MTE2 : HardEvent::V_MTE2;
        SetFlag<inputCredit>(EVENT_ID2);
        if (!singleInput) {
            SetFlag<inputCredit>(EVENT_ID3);
        }
        LocalTensor<float> rmsRows = rmsRowsBuffer.Get<float>();
        LocalTensor<float> stageTile = stageTileBuffer.Get<float>();
        __ubuf__ float* rmsRowsPtr = reinterpret_cast<__ubuf__ float*>(rmsRows.GetPhyAddr());

        const uint32_t aivBlockIndex = GetBlockIdx();
        const uint32_t aicIndex = aivBlockIndex / Kernel::kAivPerAic;
        const uint32_t subblock = GetSubBlockIdx();
        const uint32_t mIndex = aicIndex / tiling.kGrid;
        const uint32_t kIndex = aicIndex % tiling.kGrid;
        const uint32_t firstRows = tiling.projectionRows;
        const uint32_t l1TileCount = Kernel::PlannedL1TileCount(tiling, kIndex);
        const uint64_t kStart = Kernel::PlannedKStart(tiling, kIndex);

        TBuf<TPosition::VECCALC> x2TileBuffer;
        const uint32_t tileElements = tiling.projectionRows * tiling.l1K;
        Kernel::InitUbBuffer(pipe, x2TileBuffer, tileElements * sizeof(T));
        LocalTensor<T> x2Tile = x2TileBuffer.Get<T>();
        LocalTensor<T> prefetchInput = singleInput ? x2Tile : prefetchBuffer.Get<T>();
        TBuf<TPosition::VECCALC> midWeightBuffer, midScaleBuffer;
        LocalTensor<Compute::RmsWeightType> midWeight;
        LocalTensor<float> midScale;
        if constexpr (kMidOnLoad) {
            const uint32_t localK = l1TileCount * tiling.l1K;
            Kernel::InitUbBuffer(pipe, midWeightBuffer, localK * sizeof(float));
            Kernel::InitUbBuffer(pipe, midScaleBuffer, firstRows * sizeof(float));
            midWeight = midWeightBuffer.Get<Compute::RmsWeightType>();
            midScale = midScaleBuffer.Get<float>();
            Kernel::EnqueueGlobalToUb(midWeight, tensors.gamma2, kStart, localK);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID5);
            SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
        }
        Pipeline pipeline;
        if constexpr (WAVE_PRODUCER) {
            pipeline.Init(tensors, tiling, pipe);
        }
        const uint32_t rowStart = subblock == 0U ? 0U : firstRows;
        const uint32_t lastTile = l1TileCount - 1U;
        for (uint32_t wave = 0; wave < tiling.mWaveCount; ++wave) {
            if constexpr (WAVE_PRODUCER) {
                pipeline.BeginWave(wave);
            }
            const uint32_t mRows = Kernel::GetWaveRows(tiling, mIndex, wave);
            const uint64_t waveRowBase = static_cast<uint64_t>(wave) * tiling.rowsPerWave +
                                         static_cast<uint64_t>(mIndex) * tiling.mTile + rowStart;
            const uint64_t rmsGlobalOffset = static_cast<uint64_t>(kIndex) * tiling.totalRows + waveRowBase;
            const uint32_t rowCount =
                subblock == 0U ? (mRows < firstRows ? mRows : firstRows) : (mRows > firstRows ? mRows - firstRows : 0U);
            if (rowCount != 0U) {
                if constexpr (kMidOnLoad) {
                    WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
                    Kernel::EnqueueGlobalToUb(midScale, tensors.stage, waveRowBase, rowCount);
                    // Overlap the first panel load with RMS scratch initialization.
                    PrefetchProjectionRows<T, true>(tensors, tiling, waveRowBase, rowCount, kStart,
                                                    Kernel::PlannedL1TileKCount(tiling, kIndex, 0U), x2Tile, EVENT_ID2);
                    WaitFlag<HardEvent::MTE3_V>(EVENT_ID5);
                    // The final fold reads a full vector, including inactive rows.
                    if (rowCount < Compute::kRegFloatLanes && wave == 0U) {
                        Kernel::ZeroFp32Values(rmsRowsPtr, statElements);
                    }
                } else {
                    Kernel::ZeroFp32Values(rmsRowsPtr, rowCount);
                }
            }

            uint64_t kTileStart = kStart;
            for (uint32_t tile = 0; tile < l1TileCount; ++tile, kTileStart += tiling.l1K) {
                const uint32_t kCount = Kernel::PlannedL1TileKCount(tiling, kIndex, tile);
                const uint32_t activeK = kCount;
                const uint32_t sequence = wave * l1TileCount + tile;
                const uint32_t a1Slot = sequence & a1BufferMask;
                const uint32_t ubSlot = sequence & 1U;
                const uint64_t stageSlot =
                    (static_cast<uint64_t>(aicIndex) * kProjectionSlots + ubSlot) * tiling.mTile * tiling.l1K +
                    static_cast<uint64_t>(rowStart) * tiling.l1K;

                StageTransfer::AcquireBuffer(a1Slot);
                StageProjectionRows<T, StageTransfer, ASYNC_STAGE, kMidOnLoad>(
                    tensors, tiling, waveRowBase, rowCount, kTileStart, activeK, stageSlot, a1Slot, rowStart, x2Tile,
                    prefetchInput,
                    stageTile[tiling.stageUbSlots == kProjectionStageSlots ?
                                  ubSlot * tiling.stageRowStride * tiling.l1K :
                                  0U],
                    rmsRows, tile, l1TileCount, kIndex, midWeight, midScale);
                StageTransfer::PublishReady(a1Slot);
                if constexpr (WAVE_PRODUCER) {
                    if constexpr (kPostLookahead) {
                        // The last K statistic must precede callbacks that can start a later Post wave.
                        if (tile == lastTile && rowCount != 0U) {
                            if constexpr (kMidOnLoad) {
                                // The panel's V_MTE3 event also covers its square-sum fold.
                                SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
                                Kernel::EnqueueUbToGlobal(tensors.partialRms, rmsGlobalOffset, rmsRows, rowCount);
                                SetFlag<HardEvent::MTE3_V>(EVENT_ID5);
                            } else {
                                Kernel::CopyUbToGlobal<float>(tensors.partialRms, rmsGlobalOffset, rmsRows, rowCount);
                            }
                        }
                    }
                    pipeline.AfterTile(tensors, wave, tile);
                }
            }

            if constexpr (!kPostLookahead) {
                if (rowCount != 0U) {
                    Kernel::CopyUbToGlobal<float>(tensors.partialRms, rmsGlobalOffset, rmsRows, rowCount);
                }
            }
            if constexpr (WAVE_PRODUCER) {
                pipeline.EndWave(tensors, wave);
            }
        }
        if constexpr (WAVE_PRODUCER) {
            pipeline.End(tensors);
        }

        if constexpr (kMidOnLoad) {
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID5);
        }
        WaitFlag<inputCredit>(EVENT_ID2);
        if (!singleInput) {
            WaitFlag<inputCredit>(EVENT_ID3);
        }
        StageTransfer::DrainCredits(a1BufCount, false);
        if constexpr (ASYNC_STAGE) {
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
            if (tiling.stageUbSlots == kProjectionStageSlots) {
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
            }
        }
    }
}

/** Dispatch the host-selected transport once; each projection VF remains a compile-time layout specialization. */
template <typename T, typename StageTransfer, bool USE_HF32, bool WAVE_PRODUCER = false,
          typename Pipeline = NoWavePipeline, bool ASYNC_STAGE = true, typename PartialStore = SeparatePartials>
__aicore__ inline void RunProjectionSchedule(Kernel::Tensors<T>& tensors, const MegaMhcTilingData& tiling, TPipe* pipe)
{
    if constexpr (StageTransfer::kPackedNz) {
        if (tiling.projectionTransport == static_cast<uint32_t>(ProjectionTransport::GmStage)) {
            RunProjectionScheduleImpl<T, Transfer::GmStage, USE_HF32, WAVE_PRODUCER, Pipeline, ASYNC_STAGE,
                                      PartialStore>(tensors, tiling, pipe);
            return;
        }
    }
    RunProjectionScheduleImpl<T, StageTransfer, USE_HF32, WAVE_PRODUCER, Pipeline, ASYNC_STAGE, PartialStore>(
        tensors, tiling, pipe);
}

constexpr uint16_t kProjectionInputEventBase = 2;

/** Reuse B[K,Q] across host-selected M waves; partial[M,Q]=sum_K(float(x2)*phi).
 * Each M stage owns an L0C slot. Return B's credit after its final nonempty M consumer.
 */
template <typename T, typename StageTransfer, bool USE_HF32, bool RESIDENT_B>
__aicore__ inline void RunWeightReuseCube(Kernel::Tensors<T>& tensors, const MegaMhcTilingData& tiling, TPipe* pipe)
{
    const uint32_t aicIndex = GetBlockIdx();
    const uint32_t mIndex = aicIndex / tiling.kGrid;
    const uint32_t kIndex = aicIndex % tiling.kGrid;
    const uint32_t tileCount = Kernel::PlannedL1TileCount(tiling, kIndex);
    const uint64_t kStart = Kernel::PlannedKStart(tiling, kIndex);
    uint32_t sequence = 0U;
    Cube::ProjectionCube<USE_HF32> cube;
    cube.Init(pipe, &tiling);
    StageTransfer::SeedPairCredits();
    for (uint32_t waveBase = 0U; waveBase < tiling.mWaveCount; waveBase += tiling.projectionMStages) {
        const uint32_t stages = tiling.mWaveCount - waveBase < tiling.projectionMStages ? tiling.mWaveCount - waveBase :
                                                                                          tiling.projectionMStages;
        const uint32_t lastRows = Kernel::GetWaveRows(tiling, mIndex, waveBase + stages - 1U);
        for (uint32_t tile = 0U; tile < tileCount; ++tile) {
            uint32_t kCount = 0U;
            uint32_t l0FullLoops = 0U;
            uint32_t l0Tail = 0U;
            uint32_t tailLoadKStep = 0U;

            Kernel::GetPlannedL1Tile(tiling, kIndex, tile, kCount, l0FullLoops, l0Tail, tailLoadKStep);
            const uint64_t kOffset = kStart + static_cast<uint64_t>(tile) * tiling.l1K;
            const uint32_t bSlot = tile & 1U;
            if (Kernel::GetWaveRows(tiling, mIndex, waveBase) != 0U) {
                cube.LoadB(tensors.phi, static_cast<uint32_t>(kOffset), kCount, bSlot);
            }
            for (uint32_t stage = 0U; stage < stages; ++stage, ++sequence) {
                const uint32_t wave = waveBase + stage;
                const uint32_t rows = Kernel::GetWaveRows(tiling, mIndex, wave);
                const uint64_t mStart =
                    static_cast<uint64_t>(wave) * tiling.rowsPerWave + static_cast<uint64_t>(mIndex) * tiling.mTile;
                const uint32_t slot = sequence & 1U;
                const uint64_t stageOffset =
                    (static_cast<uint64_t>(aicIndex) * kProjectionSlots + slot) * tiling.mTile * tiling.l1K;
                StageTransfer::WaitPair();
                if (rows != 0U) {
                    StageTransfer::LoadA1(cube, tensors.stage, stageOffset, rows, tiling.nzM, kCount, slot);
                }
                StageTransfer::AfterLoad();
                if (rows != 0U) {
                    const uint32_t group = static_cast<uint32_t>(kOffset / tiling.partialGroupK);
                    const bool first = kOffset == static_cast<uint64_t>(group) * tiling.partialGroupK;
                    const bool last = kOffset + kCount >= static_cast<uint64_t>(group + 1U) * tiling.partialGroupK ||
                                      kOffset + kCount == tiling.k;
                    const uint64_t partialOffset =
                        static_cast<uint64_t>(group) * tiling.totalRows * tiling.nzN + mStart * tiling.nzN;
                    cube.template ComputeL1Tile<true, RESIDENT_B>(
                        rows, tiling.nzM, l0FullLoops, l0Tail, tailLoadKStep, first, last, slot, tensors.partialMm,
                        partialOffset, bSlot, stage, stage + 1U == stages - static_cast<uint32_t>(lastRows == 0U));
                }
                StageTransfer::AfterConsume();
            }
        }
    }
    cube.End();
}

/** Prefetch x2 M/K tiles, cast and pack A, and accumulate squares[M]=sum_K(float(x2)^2).
 * Input slots hide MTE2 behind V; output slots hide UB-to-L1 transfer behind the next V tile.
 */
template <typename T, typename StageTransfer>
__aicore__ inline void RunWeightReuseVector(Kernel::Tensors<T>& tensors, const MegaMhcTilingData& tiling, TPipe* pipe)
{
    const uint32_t aicIndex = GetBlockIdx() / Kernel::kAivPerAic;
    const uint32_t mIndex = aicIndex / tiling.kGrid;
    const uint32_t kIndex = aicIndex % tiling.kGrid;
    const uint32_t tileCount = Kernel::PlannedL1TileCount(tiling, kIndex);
    const uint64_t kStart = Kernel::PlannedKStart(tiling, kIndex);
    uint32_t sequence = 0U;
    TBuf<TPosition::VECCALC> statisticsBuffer;
    TBuf<TPosition::VECCALC> stageBuffer;
    TBuf<TPosition::VECCALC> inputBuffer;
    // Each stage begins at a register boundary, including smaller M l0Tail geometry.
    Kernel::InitUbBuffer(pipe, statisticsBuffer,
                         tiling.projectionMStages * tiling.projectionStatsStride * sizeof(float));
    Kernel::InitUbBuffer(pipe, stageBuffer, tiling.stageUbSlots * tiling.stageRowStride * tiling.l1K * sizeof(float));
    Kernel::InitUbBuffer(pipe, inputBuffer,
                         tiling.projectionInputSlots * tiling.projectionRows * tiling.l1K * sizeof(T));
    auto statistics = statisticsBuffer.Get<float>();
    auto output = stageBuffer.Get<float>();
    auto input = inputBuffer.Get<T>();
    for (uint32_t inSlot = 0U; inSlot < tiling.projectionInputSlots; ++inSlot) {
        SetFlag<HardEvent::V_MTE2>(static_cast<event_t>(kProjectionInputEventBase + inSlot));
    }
    SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
    if (tiling.stageUbSlots == kProjectionStageSlots) {
        SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
    }
    const uint32_t rowStart = GetSubBlockIdx() == 0U ? 0U : tiling.projectionRows;
    for (uint32_t waveBase = 0U; waveBase < tiling.mWaveCount; waveBase += tiling.projectionMStages) {
        const uint32_t stages = tiling.mWaveCount - waveBase < tiling.projectionMStages ? tiling.mWaveCount - waveBase :
                                                                                          tiling.projectionMStages;
        Kernel::ZeroFp32Values(reinterpret_cast<__ubuf__ float*>(statistics.GetPhyAddr()),
                               tiling.projectionMStages * tiling.projectionStatsStride);
        for (uint32_t prime = 0U; prime + 1U < tiling.projectionInputSlots && prime < tileCount * stages; ++prime) {
            const uint32_t primeStage = prime % stages;
            const uint32_t primeTile = prime / stages;
            const uint32_t waveRows = Kernel::GetWaveRows(tiling, mIndex, waveBase + primeStage);
            const uint32_t rows =
                waveRows > rowStart ?
                    (waveRows - rowStart < tiling.projectionRows ? waveRows - rowStart : tiling.projectionRows) :
                    0U;
            if (rows != 0U) {
                const uint64_t row = static_cast<uint64_t>(waveBase + primeStage) * tiling.rowsPerWave +
                                     static_cast<uint64_t>(mIndex) * tiling.mTile + rowStart;
                const uint32_t inSlot = (sequence + prime) % tiling.projectionInputSlots;
                PrefetchProjectionRows(tensors, tiling, row, rows,
                                       kStart + static_cast<uint64_t>(primeTile) * tiling.l1K,
                                       Kernel::PlannedL1TileKCount(tiling, kIndex, primeTile),
                                       input[inSlot * tiling.projectionRows * tiling.l1K],
                                       static_cast<event_t>(kProjectionInputEventBase + inSlot));
            }
        }
        for (uint32_t tile = 0U; tile < tileCount; ++tile) {
            const uint32_t kCount = Kernel::PlannedL1TileKCount(tiling, kIndex, tile);
            for (uint32_t stage = 0U; stage < stages; ++stage, ++sequence) {
                const uint32_t wave = waveBase + stage;
                const uint32_t waveRows = Kernel::GetWaveRows(tiling, mIndex, wave);
                const uint32_t rows =
                    waveRows > rowStart ?
                        (waveRows - rowStart < tiling.projectionRows ? waveRows - rowStart : tiling.projectionRows) :
                        0U;
                const uint32_t slot = sequence & 1U;
                const uint32_t inputSlot = sequence % tiling.projectionInputSlots;
                const event_t inEvent = static_cast<event_t>(kProjectionInputEventBase + inputSlot);
                const event_t outEvent =
                    tiling.stageUbSlots == kProjectionStageSlots && slot == 0U ? EVENT_ID1 : EVENT_ID2;
                const auto source = input[inputSlot * tiling.projectionRows * tiling.l1K];
                const auto destination =
                    output[tiling.stageUbSlots == kProjectionStageSlots ? slot * tiling.stageRowStride * tiling.l1K :
                                                                          0U];
                if (rows != 0U) {
                    WaitFlag<HardEvent::MTE2_V>(inEvent);
                }
                const uint32_t nextIndex = tile * stages + stage + tiling.projectionInputSlots - 1U;
                if (nextIndex < tileCount * stages) {
                    const uint32_t nextStage = nextIndex % stages;
                    const uint32_t nextTile = nextIndex / stages;
                    const uint32_t nextWaveRows = Kernel::GetWaveRows(tiling, mIndex, waveBase + nextStage);
                    const uint32_t nextRows =
                        nextWaveRows > rowStart ?
                            (nextWaveRows - rowStart < tiling.projectionRows ? nextWaveRows - rowStart :
                                                                               tiling.projectionRows) :
                            0U;
                    if (nextRows != 0U) {
                        const uint64_t nextRow = static_cast<uint64_t>(waveBase + nextStage) * tiling.rowsPerWave +
                                                 static_cast<uint64_t>(mIndex) * tiling.mTile + rowStart;
                        const uint32_t nextSlot =
                            (sequence + tiling.projectionInputSlots - 1U) % tiling.projectionInputSlots;
                        PrefetchProjectionRows(tensors, tiling, nextRow, nextRows,
                                               kStart + static_cast<uint64_t>(nextTile) * tiling.l1K,
                                               Kernel::PlannedL1TileKCount(tiling, kIndex, nextTile),
                                               input[nextSlot * tiling.projectionRows * tiling.l1K],
                                               static_cast<event_t>(kProjectionInputEventBase + nextSlot));
                    }
                }
                StageTransfer::AcquireBuffer();
                if (rows != 0U) {
                    WaitFlag<HardEvent::MTE3_V>(outEvent);
                    Compute::PrepareProjectionTile<T, StageTransfer::kPackedNz>(
                        reinterpret_cast<__ubuf__ T*>(source.GetPhyAddr()), rows, kCount,
                        StageTransfer::kPackedNz ? tiling.stageRowStride : tiling.l1K,
                        reinterpret_cast<__ubuf__ float*>(destination.GetPhyAddr()),
                        reinterpret_cast<__ubuf__ float*>(statistics.GetPhyAddr()) +
                            stage * tiling.projectionStatsStride);
                    SetFlag<HardEvent::V_MTE2>(inEvent);
                    const uint64_t stageOffset =
                        (static_cast<uint64_t>(aicIndex) * kProjectionSlots + slot) * tiling.mTile * tiling.l1K +
                        static_cast<uint64_t>(rowStart) * tiling.l1K;
                    StageTransfer::StoreAivRowAsync(tensors.stage, stageOffset, destination, rows * tiling.l1K, tiling,
                                                    outEvent);
                }
                StageTransfer::PublishReady();
            }
        }
        for (uint32_t stage = 0U; stage < stages; ++stage) {
            const uint32_t wave = waveBase + stage;
            const uint32_t waveRows = Kernel::GetWaveRows(tiling, mIndex, wave);
            const uint32_t rows =
                waveRows > rowStart ?
                    (waveRows - rowStart < tiling.projectionRows ? waveRows - rowStart : tiling.projectionRows) :
                    0U;
            if (rows != 0U) {
                const uint64_t row = static_cast<uint64_t>(wave) * tiling.rowsPerWave +
                                     static_cast<uint64_t>(mIndex) * tiling.mTile + rowStart;
                Kernel::CopyUbToGlobal(tensors.partialRms, static_cast<uint64_t>(kIndex) * tiling.totalRows + row,
                                       statistics[stage * tiling.projectionStatsStride], rows);
            }
        }
    }
    for (uint32_t inSlot = 0U; inSlot < tiling.projectionInputSlots; ++inSlot) {
        WaitFlag<HardEvent::V_MTE2>(static_cast<event_t>(kProjectionInputEventBase + inSlot));
    }
    StageTransfer::DrainCredits();
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
    if (tiling.stageUbSlots == kProjectionStageSlots) {
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
    }
}

/** Pair K-major Cube projection with Vector preparation, retaining each M stage's K order. */
template <typename T, typename StageTransfer, bool USE_HF32, bool RESIDENT_B = false>
__aicore__ inline void RunWeightReuseProjection(Kernel::Tensors<T>& tensors, const MegaMhcTilingData& tiling,
                                                TPipe* pipe)
{
    if ASCEND_IS_AIC {
        RunWeightReuseCube<T, StageTransfer, USE_HF32, RESIDENT_B>(tensors, tiling, pipe);
    }
    if ASCEND_IS_AIV {
        RunWeightReuseVector<T, StageTransfer>(tensors, tiling, pipe);
    }
}

template <typename T, typename StageTransfer, bool USE_HF32>
__aicore__ inline void RunPlannedWeightReuseProjection(Kernel::Tensors<T>& tensors, const MegaMhcTilingData& tiling,
                                                       TPipe* pipe)
{
    if (tiling.projectionBResident != 0U) {
        RunWeightReuseProjection<T, StageTransfer, USE_HF32, true>(tensors, tiling, pipe);
    } else {
        RunWeightReuseProjection<T, StageTransfer, USE_HF32, false>(tensors, tiling, pipe);
    }
}

template <typename T, typename StageTransfer, bool USE_HF32>
__aicore__ inline bool TryRunWeightReuseProjection(Kernel::Tensors<T>& tensors, const MegaMhcTilingData& tiling,
                                                   TPipe* pipe)
{
    if (tiling.projectionMStages <= 1U) {
        return false;
    }
    if constexpr (StageTransfer::kPackedNz) {
        if (tiling.projectionTransport == static_cast<uint32_t>(ProjectionTransport::GmStage)) {
            RunPlannedWeightReuseProjection<T, Transfer::GmStage, USE_HF32>(tensors, tiling, pipe);
            return true;
        }
    }
    RunPlannedWeightReuseProjection<T, StageTransfer, USE_HF32>(tensors, tiling, pipe);
    return true;
}

/** Compute partialMm[m,q]=sum_k(float(x2[m,k])*phi[q,k]) and partialRms=sum_k(x2*x2) over each K shard.
 * The wave variant also produces the next Post batch; both share this phase's pipe.
 */
template <typename T, typename StageTransfer, bool USE_HF32, bool WAVE_PRODUCER = false,
          typename Pipeline = NoWavePipeline, bool DIRECT_TRANSFER_ONLY = false>
__aicore__ inline void RunProjectionPhase(Kernel::Tensors<T>& tensors, const MegaMhcTilingData& tiling)
{
    TPipe pipe;
    if constexpr (!WAVE_PRODUCER) {
        if (TryRunWeightReuseProjection<T, StageTransfer, USE_HF32>(tensors, tiling, &pipe)) {
            return;
        }
    }
    if constexpr (WAVE_PRODUCER && DIRECT_TRANSFER_ONLY) {
        RunProjectionScheduleImpl<T, StageTransfer, USE_HF32, true, Pipeline>(tensors, tiling, &pipe);
    } else {
        RunProjectionSchedule<T, StageTransfer, USE_HF32, WAVE_PRODUCER, Pipeline>(tensors, tiling, &pipe);
    }
}

/** Project BS-owned rows with ordered compact FP32 partials and the shared A preparation loop. */
template <typename T, typename StageTransfer, bool USE_HF32>
__aicore__ inline void RunBsCompactProjection(Kernel::Tensors<T>& tensors, const MegaMhcTilingData& tiling, TPipe* pipe)
{
    RunProjectionSchedule<T, StageTransfer, USE_HF32, false, NoWavePipeline, true, CompactPartials>(tensors, tiling,
                                                                                                    pipe);
}

} // namespace MegaMhc::Schedule

#endif // OPS_TRANSFORMER_MHC_MEGA_MHC_PROJECTION_H
