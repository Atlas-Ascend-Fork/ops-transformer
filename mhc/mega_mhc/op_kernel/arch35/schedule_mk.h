/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef OPS_TRANSFORMER_MHC_MEGA_MHC_SCHEDULE_MK_H
#define OPS_TRANSFORMER_MHC_MEGA_MHC_SCHEDULE_MK_H

#include "schedule_staged.h"
#include "projection.h"
#include "producer.h"
#include "epilogue.h"
#include "schedule_3bf16_common.h"

namespace MegaMhc::Schedule {
using namespace AscendC;

constexpr uint8_t kWaveCubeSyncMode = 2U;
constexpr uint32_t kWaveEpiloguePrimeTiles = 2U;

/** Join Cube FIX and AIV stores on MTE3. MTE2 waits just before reading the previous wave. */
__aicore__ inline void PublishWaveProjectionReady(uint32_t wave)
{
    CrossCoreWaitFlag<kWaveCubeSyncMode, PIPE_MTE3>(kMkWaveCubeReadyFlagBase + (wave & 1U));
    CrossCoreSetFlag<0, PIPE_MTE3>(kMkProjectionReadyFlag);
}

__aicore__ inline void WaitWaveProjectionReady(uint32_t wave)
{
    PublishWaveProjectionReady(wave);
    CrossCoreWaitFlag<0, PIPE_MTE2>(kMkProjectionReadyFlag);
}

template <bool INPLACE_EPILOGUE, bool POST_LOOKAHEAD>
__aicore__ inline uint32_t SelectWaveEpiloguePrimeTiles(const MegaMhcTilingData& tiling, uint32_t tiles)
{
    constexpr uint32_t kQuadA1TightPrimeTiles = 3U;
    constexpr uint32_t kInplacePrimeFullMargin = 5U;
    constexpr uint32_t kInplacePrimeTightMargin = 4U;
    constexpr uint32_t kLookaheadMultiWaveMinTiles = 12U;
    uint32_t primeTiles = kWaveEpiloguePrimeTiles;
    if ((tiling.reservedPad & kL1QuadABuffersFlag) != 0U) {
        if constexpr (INPLACE_EPILOGUE) {
            const bool allowTight = !POST_LOOKAHEAD || tiling.mWaveCount == 2U;
            const bool allowFull =
                allowTight || (tiling.projectionInputSlots >= 2U && tiles >= kLookaheadMultiWaveMinTiles);
            if (allowFull && tiles >= tiling.waveEpilogueRows + kInplacePrimeFullMargin) {
                primeTiles = kQuadA1Buffers;
            } else if (allowTight && tiles >= tiling.waveEpilogueRows + kInplacePrimeTightMargin) {
                primeTiles = kQuadA1TightPrimeTiles;
            }
        } else {
            // Prime four A1 slots on long non-inplace waves. EndWave drains remaining epilogue rows.
            if (tiles >= Kernel::kQuadA1MinTiles) {
                primeTiles = kQuadA1Buffers;
            }
        }
    }
    return primeTiles;
}

/** Overlap Post[w+1], projection[w] and Pre/RMS1[w-1]. Each stage owns its local events. */
template <typename T, bool WITH_RMS0, bool INPLACE_EPILOGUE = false, bool POST_LOOKAHEAD = false,
          bool SINGLE_RESIDUAL = false, WaveMid MID = WaveMid::None>
class MkWavePipeline {
public:
    static constexpr bool kPostLookahead = POST_LOOKAHEAD;
    static constexpr bool kMidOnLoad = (MID == WaveMid::Projection);
    static_assert(!kMidOnLoad || (WITH_RMS0 && INPLACE_EPILOGUE && POST_LOOKAHEAD && SINGLE_RESIDUAL));

    __aicore__ inline void Init(Kernel::Tensors<T>& tensors, const MegaMhcTilingData& tiling, TPipe* pipe)
    {
        tiling_ = &tiling;
        producer_.Init(tensors, tiling, pipe);
        producer_.Begin(0U);
        if (tiling.waveEpilogueRows != 0U) {
            const uint32_t kIndex = (GetBlockIdx() / Kernel::kAivPerAic) % tiling.kGrid;
            const uint32_t tiles = Kernel::PlannedL1TileCount(tiling, kIndex);
            tiles_ = tiles;
            // With only two waves, the second has no Post work. Reserve its callbacks for the first readout.
            const uint32_t primeTiles =
                kMidOnLoad && tiling.mWaveCount == 2U ?
                    kWaveEpiloguePrimeTiles :
                    SelectWaveEpiloguePrimeTiles<INPLACE_EPILOGUE, POST_LOOKAHEAD>(tiling, tiles);
            epiloguePrimeTiles_ = primeTiles;
            projectionWaitTile_ = tiles < primeTiles ? tiles - 1U : primeTiles - 1U;
            epilogueParameterTile_ =
                kMidOnLoad ? 0U : (tiles > kWaveEpiloguePrimeTiles ? kWaveEpiloguePrimeTiles : tiles - 1U);
            if constexpr (INPLACE_EPILOGUE) {
                const uint32_t reserved = tiling.waveEpilogueRows + primeTiles;
                if constexpr (POST_LOOKAHEAD) {
                    postBatchBudget_ = tiles >= reserved ? tiles - reserved : 0U;
                } else {
                    const uint32_t postBatches = (tiling.waveProducerRows + tiling.waveProducerRowsPerTick - 1U) /
                                                 tiling.waveProducerRowsPerTick;
                    avoidDoubleRow_ = tiles >= postBatches + reserved;
                }
            }
            epilogue_.Init(tensors, tiling, pipe, true);
        }
        if constexpr (kMidOnLoad) {
            // Panel Mid always owns a resident readout row, unused until the next wave.
            producer_.FillWithReadout(epilogue_.InputRow());
        } else {
            producer_.Fill();
        }
        // Queue the next Post input before MTE2 waits for all producers of the first wave.
        if (kMidOnLoad && tiling.mWaveCount > 1U) {
            producer_.Begin(1U);
        }
    }

    __aicore__ inline void BeginWave(uint32_t wave)
    {
        const auto& tiling = *tiling_;
        producer_.WaitReady(wave);
        if (tiling.waveEpilogueRows != 0U && wave != 0U) {
            if constexpr (kMidOnLoad) {
                // Queue the previous wave's completion before this wave starts writing panels.
                PublishWaveProjectionReady(wave - 1U);
            }
            epilogue_.Begin(wave - 1U);
        }
        if constexpr (POST_LOOKAHEAD) {
            if (wave == 0U) {
                productionWave_ = 1U;
            }
            targetWave_ = wave + 2U < tiling.mWaveCount ? wave + 2U : tiling.mWaveCount - 1U;
            const uint32_t availableRows = producer_.RowsForWave(targetWave_);
            targetRows_ = targetWave_ == wave + 2U && availableRows > 1U ? 1U : availableRows;
            scheduledRows_ = 0U;
            for (uint32_t w = productionWave_; w <= targetWave_; ++w) {
                const uint32_t wanted = w == targetWave_ ? targetRows_ : producer_.RowsForWave(w);
                const uint32_t done = (w == productionWave_ && wave != 0U) ? producer_.Produced() : 0U;
                scheduledRows_ += wanted > done ? wanted - done : 0U;
            }
            const uint32_t window = tiling.lastKCoreL1FullLoops > 1U ? tiling.lastKCoreL1FullLoops - 1U : 1U;
            rowsPerTick_ = (scheduledRows_ + window - 1U) / window;
            if (rowsPerTick_ < tiling.waveProducerRowsPerTick) {
                rowsPerTick_ = tiling.waveProducerRowsPerTick;
            }
            batches_ = (scheduledRows_ + rowsPerTick_ - 1U) / rowsPerTick_;
            if constexpr (INPLACE_EPILOGUE) {
                // The carried Post row can free a callback in steady waves.
                avoidDoubleRow_ = batches_ <= postBatchBudget_;
            }
            completedRows_ = 0U;
            postSchedule_.Init(tiling, batches_, wave == 0U || tiling.projectionInputSlots == 1U, wave == 0U);
        }
    }

    /** Advance adjacent stages only after the current A tile has been published to Cube. */
    __aicore__ inline void AfterTile(Kernel::Tensors<T>& tensors, uint32_t wave, uint32_t tile)
    {
        const auto& tiling = *tiling_;
        producer_.PrefetchPending();
        if (tiling.waveEpilogueRows != 0U) {
            if (wave == 0U && tile == epilogueParameterTile_) {
                epilogue_.PrefetchParameters(tensors);
            }
            if (wave != 0U && tile == projectionWaitTile_) {
                // Prime the selected Cube slots before waiting; a one-tile shard waits after its only publication.
                if constexpr (kMidOnLoad) {
                    CrossCoreWaitFlag<0, PIPE_MTE2>(kMkProjectionReadyFlag);
                } else {
                    WaitWaveProjectionReady(wave - 1U);
                }
                if (wave == 1U) {
                    epilogue_.WaitParameters();
                }
                epilogue_.EnqueueFirstReduction(tensors);
            }
        }
        bool postAdvanced = false;
        if constexpr (POST_LOOKAHEAD) {
            if (!kMidOnLoad && wave == 0U && tile == 0U && tiling.mWaveCount > 1U) {
                producer_.Begin(1U);
            }
            if (postSchedule_.Ready(tile) && completedRows_ < scheduledRows_) {
                postAdvanced = true;
                for (uint32_t row = 0U; row < rowsPerTick_ && completedRows_ < scheduledRows_; ++row) {
                    AdvancePost();
                }
                if (completedRows_ < scheduledRows_) {
                    postSchedule_.Advance();
                }
            }
        } else if (wave + 1U < tiling.mWaveCount) {
            if (tile == 0U) {
                producer_.Begin(wave + 1U);
            } else {
                postAdvanced = producer_.Tick(tile);
            }
        }
        if (tiling.waveEpilogueRows != 0U && wave != 0U && tile >= epiloguePrimeTiles_) {
            // Leave the initial tile callbacks to prime projection and the next Post wave.
            if constexpr (INPLACE_EPILOGUE) {
                if (avoidDoubleRow_ && postAdvanced) {
                    return;
                }
            }
            epilogue_.Tick(tensors);
            if constexpr (!INPLACE_EPILOGUE && !POST_LOOKAHEAD) {
                const uint32_t remainingTiles = tiles_ - tile - 1U;
                if (epilogue_.FirstRowPrefetched() && epilogue_.Remaining() > remainingTiles &&
                    tile > epiloguePrimeTiles_) {
                    epilogue_.Tick(tensors);
                }
            }
        }
    }

    /** Finish the prior wave after this wave's complete K statistic has been stored. */
    __aicore__ inline void EndWave(Kernel::Tensors<T>& tensors, uint32_t wave)
    {
        if constexpr (POST_LOOKAHEAD) {
            if (tiling_->mWaveCount > 1U) {
                while (productionWave_ < targetWave_ || producer_.Produced() < targetRows_) {
                    AdvancePost();
                }
            }
        }
        const auto& tiling = *tiling_;
        if (tiling.waveEpilogueRows != 0U && wave != 0U) {
            epilogue_.Finish(tensors);
        }
    }

    /** Drain producer slots and consume the final wave, which has no successor. */
    __aicore__ inline void End(Kernel::Tensors<T>& tensors)
    {
        const auto& tiling = *tiling_;
        producer_.End();
        if (tiling.waveEpilogueRows != 0U) {
            const uint32_t lastWave = tiling.mWaveCount - 1U;
            epilogue_.Begin(lastWave);
            if (tiling.mWaveCount == 1U) {
                epilogue_.WaitParameters();
            }
            WaitWaveProjectionReady(lastWave);
            epilogue_.Finish(tensors);
        }
    }

    /** Alternate FIX completion slots across waves. */
    __aicore__ inline static void PublishProjection(const MegaMhcTilingData& tiling, uint32_t wave)
    {
        if (tiling.waveEpilogueRows != 0U) {
            CrossCoreSetFlag<kWaveCubeSyncMode, PIPE_FIX>(kMkWaveCubeReadyFlagBase + (wave & 1U));
        }
    }

private:
    /** Keep the producer's prefetched row and ping-pong slots alive across projection waves. */
    __aicore__ inline void AdvancePost()
    {
        while (producer_.Complete() && productionWave_ < targetWave_) {
            producer_.Begin(++productionWave_);
        }
        if (productionWave_ != targetWave_ || producer_.Produced() < targetRows_) {
            producer_.ProduceOne();
            ++completedRows_;
        }
    }

    uint32_t productionWave_ = 0U, targetWave_ = 0U, targetRows_ = 0U;
    uint32_t scheduledRows_ = 0U, completedRows_ = 0U, rowsPerTick_ = 1U, batches_ = 0U;
    PostTickSchedule postSchedule_;
    const MegaMhcTilingData* tiling_;
    uint32_t projectionWaitTile_ = 0U;
    uint32_t tiles_ = 0U;
    uint32_t epiloguePrimeTiles_ = kWaveEpiloguePrimeTiles;
    uint32_t epilogueParameterTile_ = 0U;
    uint32_t postBatchBudget_ = 0U;
    bool avoidDoubleRow_ = false;
    WavePostProducer<T, WITH_RMS0, POST_LOOKAHEAD, SINGLE_RESIDUAL, MID> producer_;
    WaveEpilogue<T, INPLACE_EPILOGUE> epilogue_;
};

/** Release producer UB after Post and optional Mid so projection can reuse it. */
template <typename T, bool WITH_MID, bool WITH_RMS0>
__aicore__ inline void RunMkProducerPhase(Kernel::Tensors<T>& tensors, const MegaMhcTilingData& tiling)
{
    TPipe pipe;
    if (tiling.rowTileMode != 0U) {
        RunTiledProducer<T, WITH_MID, WITH_RMS0>(tensors, tiling, &pipe);
    } else if constexpr (WITH_MID) {
        RunPrefetchedWithMidProducer<T, false, WITH_RMS0>(tensors, tiling, &pipe);
    } else {
        RunNoMidStagedProducer<T, true, WITH_RMS0>(tensors, tiling, &pipe);
    }
}

/** Use shifted Pre when supplied. Drain RMS1 output stores before releasing the pipe. */
template <typename T>
__aicore__ inline void RunMkEpiloguePhase(Kernel::Tensors<T>& tensors, const MegaMhcTilingData& tiling)
{
    TPipe pipe;
    if (tiling.rowTileMode != 0U) {
        RunTiledEpilogue<T>(tensors, tiling, &pipe);
    } else {
        RunEpilogue<T, false, true, true, true>(tensors, tiling, &pipe);
    }
}

template <typename T, bool WITH_MID, bool USE_HF32, bool WITH_RMS0>
__aicore__ inline void RunMkStagedSchedule(Kernel::Tensors<T>& tensors, const MegaMhcTilingData& tiling)
{
    using StageTransfer = Transfer::StagePolicyT<WITH_MID ? kWithMidProjectionTransport : kNoMidProjectionTransport>;
    RunStages<MkHandoff>([&]() __aicore__ { RunMkProducerPhase<T, WITH_MID, WITH_RMS0>(tensors, tiling); },
                         [&]() __aicore__ { RunProjectionPhase<T, StageTransfer, USE_HF32>(tensors, tiling); },
                         [&]() __aicore__ { RunMkEpiloguePhase<T>(tensors, tiling); });
}

/** Overlap Post and projection; drain the epilogue separately when wave epilogue is disabled. */
template <typename T, bool USE_HF32, bool WITH_RMS0, bool SINGLE_RESIDUAL = false, bool SHORT_WAVE = false,
          bool STATIC_DOUBLE_RESIDUAL = false>
__aicore__ inline void RunMkWaveProjection(Kernel::Tensors<T>& tensors, const MegaMhcTilingData& tiling)
{
    using StageTransfer = Transfer::StagePolicyT<kNoMidProjectionTransport>;
    constexpr bool kDirectTransferOnly = SHORT_WAVE || (STATIC_DOUBLE_RESIDUAL && WITH_RMS0 && !USE_HF32);
    constexpr bool kElideShortWave =
        AscendC::IsSameType<T, bfloat16_t>::value && STATIC_DOUBLE_RESIDUAL && !SHORT_WAVE && WITH_RMS0 && !USE_HF32;
    if constexpr (WITH_RMS0 && !USE_HF32 && !SHORT_WAVE) {
        // A third projection wave is required to carry an extra future Post row.
        if (tiling.waveEpilogueRows != 0U && (kElideShortWave || tiling.mWaveCount > 2U)) {
            if (tiling.waveEpilogueInplace != 0U) {
                using Pipeline = MkWavePipeline<T, WITH_RMS0, true, true, SINGLE_RESIDUAL, WaveMid::None>;
                RunProjectionPhase<T, StageTransfer, USE_HF32, true, Pipeline, kDirectTransferOnly>(tensors, tiling);
            } else {
                using Pipeline = MkWavePipeline<T, WITH_RMS0, false, true, SINGLE_RESIDUAL, WaveMid::None>;
                RunProjectionPhase<T, StageTransfer, USE_HF32, true, Pipeline, kDirectTransferOnly>(tensors, tiling);
            }
            return;
        }
    }
    if constexpr (!kElideShortWave) {
        if constexpr (!SHORT_WAVE) {
            if (tiling.waveEpilogueInplace != 0U) {
                using Pipeline = MkWavePipeline<T, WITH_RMS0, true, false, SINGLE_RESIDUAL, WaveMid::None>;
                RunProjectionPhase<T, StageTransfer, USE_HF32, true, Pipeline, kDirectTransferOnly>(tensors, tiling);
                return;
            }
        }
        using Pipeline = MkWavePipeline<T, WITH_RMS0, false, false, SINGLE_RESIDUAL, WaveMid::None>;
        RunProjectionPhase<T, StageTransfer, USE_HF32, true, Pipeline, kDirectTransferOnly>(tensors, tiling);
    }
    if constexpr (!kDirectTransferOnly) {
        if (tiling.waveEpilogueRows == 0U) {
            MkHandoff::WaitProjection();
            RunMkEpiloguePhase<T>(tensors, tiling);
        }
    }
}

/** Stream single-use inputs/output past L2 so reused x2Out and partials remain L2-resident. */
template <typename T>
__aicore__ inline void ApplyWaveL2Hints(Kernel::Tensors<T>& tensors, const MegaMhcTilingData& tiling)
{
    tensors.residual.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    tensors.hOut.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    if (tiling.outputMode == Kernel::kOutputModeUnquantized) {
        tensors.hInPrime.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    }
}

template <typename T, bool USE_HF32, bool WITH_RMS0, bool STATIC_DOUBLE_RESIDUAL = false, bool SHORT_WAVE = false>
__aicore__ inline void RunMkWaveSchedule(Kernel::Tensors<T>& tensors, const MegaMhcTilingData& tiling)
{
    if constexpr (!USE_HF32) {
        if (tiling.waveEpilogueRows != 0U) {
            // Stream the single-use residual while projection and epilogue reuse x2 from adjacent waves.
            ApplyWaveL2Hints(tensors, tiling);
        }
    }
    if constexpr (!USE_HF32 && !STATIC_DOUBLE_RESIDUAL) {
        if (tiling.waveProducerResidualSlots == 1U) {
            RunMkWaveProjection<T, USE_HF32, WITH_RMS0, true, SHORT_WAVE, STATIC_DOUBLE_RESIDUAL>(tensors, tiling);
            return;
        }
    }
    RunMkWaveProjection<T, USE_HF32, WITH_RMS0, false, SHORT_WAVE, STATIC_DOUBLE_RESIDUAL>(tensors, tiling);
}

template <typename T, bool WITH_RMS0>
__aicore__ inline void RunMkSingleInplaceWaveSchedule(Kernel::Tensors<T>& tensors, const MegaMhcTilingData& tiling)
{
    ApplyWaveL2Hints(tensors, tiling);
    using StageTransfer = Transfer::StagePolicyT<kNoMidProjectionTransport>;
    using Pipeline = MkWavePipeline<T, WITH_RMS0, true, true, true, WaveMid::None>;
    RunProjectionPhase<T, StageTransfer, false, true, Pipeline, true>(tensors, tiling);
}

namespace Fused256 {
/** AIC reads x2 directly. Each 4-by-16 gate matrix reduces four heads for each of four tokens. */
template <int D>
__attribute__((noinline)) __aicore__ void RunReadoutCube(__gm__ T* x2, int64_t totalRows)
{
    const int waves = static_cast<int>((totalRows + WaveTokens - 1) / WaveTokens);
    const CubeCoreIds ids{MixBlockIdx() * 8, 0, 0};
    RunFrontRing<FrontRing<D>, true>(x2, waves, ids, totalRows);
    for (int bufIdx = 0; bufIdx < 2; ++bufIdx) {
        WaitFlag<HardEvent::FIX_M>(bufIdx);
    }
    constexpr int planes = Fused256Policy::ReadoutPlanes(D);
    for (int plane = 0; plane < planes; ++plane) {
        CubeWait<PIPE_FIX>(CvEvent::FrontBase + plane);
    }
    PipeBarrier<PIPE_ALL>();
}

/** Issue gates for wave w+1 while Cube handles w. Return the FP32 plane after its last RMSNorm1. */
template <int D>
__attribute__((noinline)) __aicore__ void RunReadoutVector(Kernel::Tensors<T>& tensors, const MegaMhcTilingData& t)
{
    constexpr int planes = Fused256Policy::ReadoutPlanes(D);
    constexpr int rowsPerCore = Fused256Policy::ReadoutRows;
    TPipe pipe;
    // FIX writes from UB address zero. The ordinary x2 input slot holds the packed gates.
    TBuf<TPosition::VECCALC> cv;
    constexpr uint32_t cvBytes = Fused256Policy::ReadoutBufferBytes(D);
    Kernel::InitUbBuffer(&pipe, cv, cvBytes);
    EpilogueBuffers<T> bufs;
    bufs.Init(&pipe, t, Fused256Policy::ReadoutPackBytes, PartialBufferBytes(t));
    PreMixStorage pre;
    pre.Init(&pipe, t, false);
    auto* packed = reinterpret_cast<__ubuf__ T*>(bufs.x2.GetPhyAddr());
    auto* gates = reinterpret_cast<__ubuf__ float*>(bufs.coefficients.GetPhyAddr());
    auto* gamma = reinterpret_cast<__ubuf__ float*>(bufs.gamma1.GetPhyAddr());
    const auto ids = VectorAssignment();
    const int64_t totalRows = t.totalRows;
    const int waves = static_cast<int>((totalRows + WaveTokens - 1) / WaveTokens);
    for (int plane = 0; plane < planes; ++plane) {
        CrossCoreSetFlag<Kernel::kPairSyncMode, PIPE_V>(CvEvent::FrontBase + plane);
    }
    SetFlag<HardEvent::MTE3_V>(EVENT_ID4);
    bufs.template LoadParameters<true>(tensors, t);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
    auto submitGates = [&](int wave) __aicore__ {
        const int64_t first = static_cast<int64_t>(wave) * WaveTokens + ids.tokOff;
        const int rows = ClampValid4(first, totalRows);
        if (rows > 0) {
            if (wave > 0) {
                Fence<HardEvent::V_MTE2, 0>();
            }
            PrepareEpilogueRows<T, true>(tensors, t, first, rows, bufs.partial, bufs.rmsPartials, bufs.coefficients,
                                         bufs.alpha, bufs.bias, pre);
        }
        // Even an empty member must publish the zero coefficient block and consume its FIX credit.
        PublishFrontCoefficients<true>(gates, packed, FrontRing<D>::FrontRingCoefBase, ids.sub, rows);
        if (rows > 0) {
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
        }
    };
    submitGates(0);
    for (int w = 0; w < waves; ++w) {
        if (w + 1 < waves) {
            submitGates(w + 1);
        }
        const int64_t first = static_cast<int64_t>(w) * WaveTokens + ids.tokOff;
        const int rows = ClampValid4(first, totalRows);
        const int plane = w % planes;
        const uint16_t ready = CvEvent::FrontBase + plane;
        CrossCoreWaitFlag<Kernel::kPairSyncMode, PIPE_V>(ready);
        for (int i = 0; i < rows; ++i) {
            const int bufIdx = i & 1;
            auto dst = bufIdx == 0 ? bufs.hIn : bufs.hInPrime;
            WaitFlag<HardEvent::MTE3_V>(bufIdx);
            auto* input = UbAt<float>(uint64_t(plane * rowsPerCore + i) * D * sizeof(float));
            Compute::Fused256::RoundReadoutRms<D>(input, reinterpret_cast<__ubuf__ T*>(dst.GetPhyAddr()), gamma,
                                                  t.normEps);
            FenceId<HardEvent::V_MTE3>(bufIdx);
            Kernel::EnqueueUbToGlobal(tensors.hInPrime, (first + i) * D, dst, D);
            SetFlag<HardEvent::MTE3_V>(bufIdx);
        }
        CrossCoreSetFlag<Kernel::kPairSyncMode, PIPE_V>(ready);
    }
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID4);
    CrossCoreWaitFlag<Kernel::kPairSyncMode, PIPE_MTE3>(CvEvent::CoefFree);
    pre.End();
    PipeBarrier<PIPE_ALL>();
}
} // namespace Fused256

/** Apply Mid in the producer or while preparing the rounded K panel for UB-to-L1 transfer. */
template <typename T>
__aicore__ inline void RunMidWave(Kernel::Tensors<T>& tensors, const MegaMhcTilingData& tiling)
{
    ApplyWaveL2Hints(tensors, tiling);
    using Stage = Transfer::StagePolicyT<kWithMidProjectionTransport>;
    if constexpr (IsSameType<T, bfloat16_t>::value) {
        if ((tiling.reservedPad & kMidOnProjectionFlag) != 0U) {
            using PanelMid = MkWavePipeline<T, true, true, true, true, WaveMid::Projection>;
            RunProjectionPhase<T, Stage, false, true, PanelMid, true>(tensors, tiling);
            return;
        }
    }
    using Single = MkWavePipeline<T, true, true, true, true, WaveMid::Producer>;
    using Double = MkWavePipeline<T, true, true, true, false, WaveMid::Producer>;
    if (tiling.waveProducerResidualSlots == 1U) {
        RunProjectionPhase<T, Stage, false, true, Single, true>(tensors, tiling);
    } else {
        RunProjectionPhase<T, Stage, false, true, Double, true>(tensors, tiling);
    }
    if (tiling.waveEpilogueRows == 0U) {
        MkHandoff::WaitProjection();
        if ((tiling.reservedPad & kCubeReadoutFlag) == 0U) {
            RunMkEpiloguePhase<T>(tensors, tiling);
            return;
        }
        if constexpr (IsSameType<T, bfloat16_t>::value) {
            Fused256Policy::CompiledWidths::Dispatch(tiling.d, [&](auto width) __aicore__ {
                constexpr int d = decltype(width)::Value;
                if ASCEND_IS_AIC {
                    Fused256::RunReadoutCube<d>(const_cast<__gm__ T*>(tensors.x2Out.GetPhyAddr()), tiling.totalRows);
                }
                if ASCEND_IS_AIV {
                    Fused256::RunReadoutVector<d>(tensors, tiling);
                }
            });
        }
    }
}

template <typename T, bool WITH_MID, bool USE_HF32, bool WITH_RMS0, bool STATIC_DOUBLE_RESIDUAL = false>
__aicore__ inline void RunMkSchedule(Kernel::Tensors<T>& tensors, const MegaMhcTilingData& tiling)
{
    if constexpr (WITH_MID) {
        RunMkStagedSchedule<T, true, USE_HF32, WITH_RMS0>(tensors, tiling);
    } else if constexpr (STATIC_DOUBLE_RESIDUAL) {
        RunMkWaveSchedule<T, USE_HF32, WITH_RMS0, true>(tensors, tiling);
    } else if (tiling.wavePipeline != 0U) {
        RunMkWaveSchedule<T, USE_HF32, WITH_RMS0, false>(tensors, tiling);
    } else {
        RunMkStagedSchedule<T, false, USE_HF32, WITH_RMS0>(tensors, tiling);
    }
}

} // namespace MegaMhc::Schedule

#endif // OPS_TRANSFORMER_MHC_MEGA_MHC_SCHEDULE_MK_H
