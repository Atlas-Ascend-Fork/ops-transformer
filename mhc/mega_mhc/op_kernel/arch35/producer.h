/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef OPS_TRANSFORMER_MHC_MEGA_MHC_PRODUCER_H
#define OPS_TRANSFORMER_MHC_MEGA_MHC_PRODUCER_H

#include "compute/mega_mhc_post.h"
#include "compute/rms_norm_0_mhc_post.h"
#include "mega_mhc_common.h"

namespace MegaMhc::Schedule {
using namespace AscendC;

/** Bresenham schedule spacing post-row batches evenly across the remaining L1 projection tiles. */
struct PostTickSchedule {
    uint32_t nextTick = 1U;
    uint32_t step = 0U;
    uint32_t stepRemainder = 0U;
    uint32_t divisor = 0U;
    uint32_t remainder = 0U;

    __aicore__ inline void Init(const MegaMhcTilingData& tiling, uint32_t batches, bool allowQuadPriming,
                                bool isFirstWave)
    {
        remainder = 0U;
        uint32_t startTick = 1U;
        if (allowQuadPriming && (tiling.reservedPad & kL1QuadABuffersFlag) != 0U &&
            tiling.lastKCoreL1FullLoops >= Kernel::kQuadA1MinTiles && tiling.lastKCoreL1FullLoops > batches) {
            const uint32_t preferredStart =
                isFirstWave ? Kernel::kQuadA1FirstWaveStartTick : Kernel::kQuadA1SteadyWaveStartTick;
            const uint32_t maxStart = tiling.lastKCoreL1FullLoops - batches;
            startTick = preferredStart < maxStart ? preferredStart : maxStart;
        }
        nextTick = startTick;
        if (batches > 1U) {
            divisor = batches - 1U;
            const uint32_t lastTile = tiling.lastKCoreL1FullLoops - 1U;
            const uint32_t span = lastTile > startTick ? lastTile - startTick : 0U;
            step = span / divisor;
            stepRemainder = span - step * divisor;
        }
    }

    __aicore__ inline bool Ready(uint32_t tile) const
    {
        return tile >= nextTick;
    }

    /** Increment floor(completedBatches * span / divisor) exactly. */
    __aicore__ inline void Advance()
    {
        nextTick += step;
        remainder += stepRemainder;
        if (remainder >= divisor) {
            remainder -= divisor;
            ++nextTick;
        }
    }
};

// In every producer, x1=RMSNorm0(hOut) when WITH_RMS0=true; otherwise x1=hOut and gamma0 is not read.
// One 32-byte DMA region for hPost and one 64-byte region for hRes in each 128-byte slot.
constexpr uint32_t kProducerCoefficientPlaneOffset = 8U;
constexpr uint32_t kProducerCoefficientSlotStride = 32U;
constexpr uint32_t kProducerCoefficientBufferElements = 32U;
constexpr uint32_t kProducerInputSlots = 2U;
constexpr uint32_t kProducerDoubleResidualSlots = 2U;
constexpr uint32_t kProducerResidualSlots = 3U;
// Fits inside a single 256B-aligned UB slot: [0..3] scalar stats, [4..63] block partials.
constexpr uint32_t kProducerStatsElements = 64U;
constexpr uint32_t kProducerWaveReadyEventBase = 6U;
constexpr uint32_t kProducerRms0CarryIndex = 4U;
constexpr uint32_t kProducerMidSumIndex = 2U;
constexpr uint32_t kProducerMidInverseIndex = 3U;
constexpr uint32_t kProducerMidCarryIndex = 5U;

/** Only streamed Mid gamma uses these ready/free events. */
__aicore__ inline event_t MidGammaReadyEvent(uint32_t buffer)
{
    return buffer == 0U ? EVENT_ID0 : EVENT_ID3;
}

__aicore__ inline event_t MidGammaFreeEvent(uint32_t buffer)
{
    return buffer == 0U ? EVENT_ID1 : EVENT_ID2;
}

template <typename T>
__aicore__ inline void PrefetchMidGammaChunk(Kernel::Tensors<T>& tensors, const MegaMhcTilingData& tiling,
                                             const LocalTensor<Compute::RmsWeightType>& gamma2, uint32_t buffer,
                                             uint32_t chunk)
{
    WaitFlag<HardEvent::V_MTE2>(MidGammaFreeEvent(buffer));
    const uint32_t offset = chunk * tiling.midGammaTile;
    const uint32_t count = chunk + 1U == tiling.midGammaTileCount ? tiling.midGammaLastTile : tiling.midGammaTile;
    Kernel::EnqueueGlobalToUb(gamma2[buffer * tiling.midGammaTile], tensors.gamma2, offset, count);
    SetFlag<HardEvent::MTE2_V>(MidGammaReadyEvent(buffer));
}

/** Prime two gamma chunks before RMS0/Post to hide DMA. */
template <typename T>
__aicore__ inline void PrimeMidGammaRow(Kernel::Tensors<T>& tensors, const MegaMhcTilingData& tiling,
                                        const LocalTensor<Compute::RmsWeightType>& gamma2)
{
    for (uint32_t chunk = 0U; chunk < kMidGammaStreamBuffers && chunk < tiling.midGammaTileCount; ++chunk) {
        PrefetchMidGammaChunk(tensors, tiling, gamma2, chunk % kMidGammaStreamBuffers, chunk);
    }
}

/** Apply the full-K inverse per chunk and prefetch the chunk two positions ahead. */
template <typename T>
__aicore__ inline void ApplyStreamedMidGamma(Kernel::Tensors<T>& tensors, const MegaMhcTilingData& tiling,
                                             const LocalTensor<Compute::RmsWeightType>& gamma2,
                                             const LocalTensor<T>& post, __ubuf__ float* inverse)
{
    for (uint32_t chunk = 0U; chunk < tiling.midGammaTileCount; ++chunk) {
        const uint32_t buffer = chunk % kMidGammaStreamBuffers;
        WaitFlag<HardEvent::MTE2_V>(MidGammaReadyEvent(buffer));
        const uint32_t offset = chunk * tiling.midGammaTile;
        const uint32_t count = chunk + 1U == tiling.midGammaTileCount ? tiling.midGammaLastTile : tiling.midGammaTile;
        auto rowPart = reinterpret_cast<__ubuf__ T*>(post[offset].GetPhyAddr());
        Compute::ApplyRmsNorm<T>(
            rowPart,
            reinterpret_cast<__ubuf__ Compute::RmsWeightType*>(gamma2[buffer * tiling.midGammaTile].GetPhyAddr()),
            count, inverse, rowPart);
        SetFlag<HardEvent::V_MTE2>(MidGammaFreeEvent(buffer));
        const uint32_t nextChunk = chunk + kMidGammaStreamBuffers;
        if (nextChunk < tiling.midGammaTileCount) {
            PrefetchMidGammaChunk(tensors, tiling, gamma2, nextChunk % kMidGammaStreamBuffers, nextChunk);
        }
    }
}

/** Wait for input credit (V_MTE2) or aliased output credit (MTE3_MTE2). MTE2_V publishes the row. */
template <typename T, bool OUTPUT_CREDIT = false, bool LOAD_RESIDUAL = true>
__aicore__ inline void PrefetchStagedProducer(Kernel::Tensors<T>& tensors, uint64_t row,
                                              const MegaMhcTilingData& tiling, const LocalTensor<T>& hOut,
                                              const LocalTensor<T>& residual, const LocalTensor<float>& coefficients,
                                              event_t event)
{
    if constexpr (OUTPUT_CREDIT) {
        WaitFlag<HardEvent::MTE3_MTE2>(event);
    } else {
        WaitFlag<HardEvent::V_MTE2>(event);
    }
    Kernel::EnqueueGlobalToUb(hOut, tensors.hOut, row * tiling.d, tiling.d);
    if constexpr (LOAD_RESIDUAL) {
        Kernel::EnqueueGlobalToUb(residual, tensors.residual, row * tiling.k, tiling.k);
    }
    Kernel::EnqueueGlobalToUb(coefficients, tensors.hPost, row * Kernel::kHeadCount, Kernel::kHeadCount);
    Kernel::EnqueueGlobalToUb(coefficients[kProducerCoefficientPlaneOffset], tensors.hRes,
                              row * Kernel::kHeadMatrixElements, Kernel::kHeadMatrixElements);
    SetFlag<HardEvent::MTE2_V>(event);
}

/** Prefetch no_mid inputs with independent input and aliased residual/output slot credits. */
template <typename T>
__aicore__ inline void PrefetchNoMidStagedProducer(Kernel::Tensors<T>& tensors, uint64_t row,
                                                   const MegaMhcTilingData& tiling, const LocalTensor<T>& hOut,
                                                   const LocalTensor<T>& residual,
                                                   const LocalTensor<float>& coefficients, event_t inputEvent,
                                                   event_t residualEvent)
{
    WaitFlag<HardEvent::V_MTE2>(inputEvent);
    Kernel::EnqueueGlobalToUb(hOut, tensors.hOut, row * tiling.d, tiling.d);
    Kernel::EnqueueGlobalToUb(coefficients, tensors.hPost, row * Kernel::kHeadCount, Kernel::kHeadCount);
    Kernel::EnqueueGlobalToUb(coefficients[kProducerCoefficientPlaneOffset], tensors.hRes,
                              row * Kernel::kHeadMatrixElements, Kernel::kHeadMatrixElements);
    WaitFlag<HardEvent::MTE3_MTE2>(residualEvent);
    Kernel::EnqueueGlobalToUb(residual, tensors.residual, row * tiling.k, tiling.k);
    SetFlag<HardEvent::MTE2_V>(residualEvent);
}

/** x1 = Cast(x * inv_rms(x) * gamma0). */
template <typename T, bool REFINE_MEAN = false>
__aicore__ inline void NormalizeProducerInput(LocalTensor<T> input, LocalTensor<Compute::RmsWeightType> gamma,
                                              const MegaMhcTilingData& tiling)
{
    auto row = reinterpret_cast<__ubuf__ T*>(input.GetPhyAddr());
    auto weight = reinterpret_cast<__ubuf__ Compute::RmsWeightType*>(gamma.GetPhyAddr());
    Compute::ComputeRmsNormInplace<T, REFINE_MEAN>(row, weight, tiling.d, tiling.normEps);
}

/** Overwrite the consumed input with rounded RMS0 before Post. */
template <typename T, bool WITH_RMS0>
__aicore__ inline void ComputeNoMidProducerRow(LocalTensor<T> input, LocalTensor<T> residual,
                                               LocalTensor<Compute::RmsWeightType> gamma,
                                               LocalTensor<float> coefficients, LocalTensor<float> stats,
                                               const MegaMhcTilingData& tiling)
{
    auto inputRow = reinterpret_cast<__ubuf__ T*>(input.GetPhyAddr());
    auto gammaRow = reinterpret_cast<__ubuf__ Compute::RmsWeightType*>(gamma.GetPhyAddr());
    if constexpr (WITH_RMS0) {
        NormalizeProducerInput<T, false>(input, gamma, tiling);
    }
    Compute::ComputeRmsNorm0PostRow<T, false, false, false>(
        inputRow, gammaRow, tiling.normEps, reinterpret_cast<__ubuf__ T*>(residual.GetPhyAddr()),
        reinterpret_cast<__ubuf__ float*>(coefficients.GetPhyAddr()),
        reinterpret_cast<__ubuf__ float*>(coefficients[kProducerCoefficientPlaneOffset].GetPhyAddr()),
        reinterpret_cast<__ubuf__ T*>(residual.GetPhyAddr()), tiling.d,
        reinterpret_cast<__ubuf__ float*>(stats.GetPhyAddr()));
}

/** AIVs with exactly one row need one input/output slot and no slot credits. */
template <typename T, bool WITH_RMS0>
__aicore__ inline void RunNoMidSingleRowProducer(Kernel::Tensors<T>& tensors, const MegaMhcTilingData& tiling,
                                                 TPipe* pipe, uint32_t row)
{
    TBuf<TPosition::VECCALC> inputBuffer, residualBuffer;
    TBuf<TPosition::VECCALC> gammaBuffer, coefficientBuffer, statsBuffer;
    Kernel::InitUbBuffer(pipe, inputBuffer, tiling.d * sizeof(T));
    Kernel::InitUbBuffer(pipe, residualBuffer, tiling.k * sizeof(T));
    Kernel::InitUbBuffer(pipe, gammaBuffer, tiling.d * sizeof(float));
    Kernel::InitUbBuffer(pipe, coefficientBuffer, kProducerCoefficientBufferElements * sizeof(float));
    Kernel::InitUbBuffer(pipe, statsBuffer, kProducerStatsElements * sizeof(float));
    auto input = inputBuffer.Get<T>();
    auto residual = residualBuffer.Get<T>();
    auto gamma = gammaBuffer.Get<Compute::RmsWeightType>();
    auto coefficients = coefficientBuffer.Get<float>();
    auto stats = statsBuffer.Get<float>();
    if constexpr (WITH_RMS0) {
        Kernel::CopyGlobalToUb(gamma, tensors.gamma0, 0U, tiling.d);
    }
    Kernel::EnqueueGlobalToUb(input, tensors.hOut, static_cast<uint64_t>(row) * tiling.d, tiling.d);
    Kernel::EnqueueGlobalToUb(coefficients, tensors.hPost, static_cast<uint64_t>(row) * Kernel::kHeadCount,
                              Kernel::kHeadCount);
    Kernel::EnqueueGlobalToUb(coefficients[kProducerCoefficientPlaneOffset], tensors.hRes,
                              static_cast<uint64_t>(row) * Kernel::kHeadMatrixElements, Kernel::kHeadMatrixElements);
    Kernel::EnqueueGlobalToUb(residual, tensors.residual, static_cast<uint64_t>(row) * tiling.k, tiling.k);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    ComputeNoMidProducerRow<T, WITH_RMS0>(input, residual, gamma, coefficients, stats, tiling);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopyExtParams copy{1U, static_cast<uint32_t>(tiling.k * sizeof(T)), 0U, 0U, 0U};
    DataCopyPad(tensors.x2Out[static_cast<uint64_t>(row) * tiling.k], residual, copy);
    // Drain the x2 write before the caller releases UB.
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
}

/** Post writes rounded x2 using two input and three residual/output slots.
 * WITH_RMS0 uses rounded RMSNorm0(hOut). Bypass uses hOut without reading gamma0. */
template <typename T, bool SKIP_IDLE_AIV, bool WITH_RMS0>
__aicore__ inline void RunNoMidStagedProducer(Kernel::Tensors<T>& tensors, const MegaMhcTilingData& tiling, TPipe* pipe)
{
    if ASCEND_IS_AIV {
        const uint32_t firstRow = GetBlockIdx();
        if constexpr (SKIP_IDLE_AIV) {
            if (firstRow >= tiling.totalRows) {
                return;
            }
        }
        if (firstRow < tiling.totalRows && static_cast<uint64_t>(firstRow) + tiling.activeAiv >= tiling.totalRows) {
            RunNoMidSingleRowProducer<T, WITH_RMS0>(tensors, tiling, pipe, firstRow);
            return;
        }
        TBuf<TPosition::VECCALC> inputBuffer, residualBuffer;
        TBuf<TPosition::VECCALC> gammaBuffer, coefficientBuffer, statsBuffer;
        Kernel::InitUbBuffer(pipe, inputBuffer, kProducerInputSlots * tiling.d * sizeof(T));
        Kernel::InitUbBuffer(pipe, residualBuffer, kProducerResidualSlots * tiling.k * sizeof(T));
        Kernel::InitUbBuffer(pipe, gammaBuffer, tiling.d * sizeof(float));
        Kernel::InitUbBuffer(pipe, coefficientBuffer, Kernel::kNativeCoefficientTileElements * sizeof(float));
        Kernel::InitUbBuffer(pipe, statsBuffer, kProducerStatsElements * sizeof(float));
        auto input = inputBuffer.Get<T>();
        auto residual = residualBuffer.Get<T>();
        auto gamma = gammaBuffer.Get<Compute::RmsWeightType>();
        auto coefficients = coefficientBuffer.Get<float>();
        auto stats = statsBuffer.Get<float>();
        if constexpr (WITH_RMS0) {
            Kernel::CopyGlobalToUb(gamma, tensors.gamma0, 0U, tiling.d);
        }
        // Event IDs are scoped by HardEvent type: input credits use V_MTE2 2/3,
        // residual credits use MTE3_MTE2 4/5/1, and row readiness uses MTE2_V 4/5/1.
        SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID3);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID4);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID5);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
        if (firstRow < tiling.totalRows) {
            PrefetchNoMidStagedProducer(tensors, firstRow, tiling, input, residual, coefficients, EVENT_ID2, EVENT_ID4);
        }
        for (uint32_t iter = 0U;
             static_cast<uint64_t>(firstRow) + static_cast<uint64_t>(iter) * tiling.activeAiv < tiling.totalRows;
             ++iter) {
            const uint64_t row = static_cast<uint64_t>(firstRow) + static_cast<uint64_t>(iter) * tiling.activeAiv;
            const uint32_t inputSlot = iter % kProducerInputSlots;
            const uint32_t residualSlot = iter % kProducerResidualSlots;
            const event_t inputEvent = inputSlot == 0U ? EVENT_ID2 : EVENT_ID3;
            const event_t residualEvent = residualSlot == 0U ? EVENT_ID4 : residualSlot == 1U ? EVENT_ID5 : EVENT_ID1;
            WaitFlag<HardEvent::MTE2_V>(residualEvent);
            if (row + tiling.activeAiv < tiling.totalRows) {
                const uint32_t nextInputSlot = (iter + 1U) % kProducerInputSlots;
                const uint32_t nextResidualSlot = (iter + 1U) % kProducerResidualSlots;
                const event_t nextInputEvent = nextInputSlot == 0U ? EVENT_ID2 : EVENT_ID3;
                const event_t nextResidualEvent = nextResidualSlot == 0U ? EVENT_ID4 :
                                                  nextResidualSlot == 1U ? EVENT_ID5 :
                                                                           EVENT_ID1;
                PrefetchNoMidStagedProducer(tensors, row + tiling.activeAiv, tiling, input[nextInputSlot * tiling.d],
                                            residual[nextResidualSlot * tiling.k],
                                            coefficients[nextInputSlot * kProducerCoefficientSlotStride],
                                            nextInputEvent, nextResidualEvent);
            }
            ComputeNoMidProducerRow<T, WITH_RMS0>(input[inputSlot * tiling.d], residual[residualSlot * tiling.k], gamma,
                                                  coefficients[inputSlot * kProducerCoefficientSlotStride], stats,
                                                  tiling);
            SetFlag<HardEvent::V_MTE2>(inputEvent);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopyExtParams copy{1U, static_cast<uint32_t>(tiling.k * sizeof(T)), 0U, 0U, 0U};
            DataCopyPad(tensors.x2Out[row * tiling.k], residual[residualSlot * tiling.k], copy);
            SetFlag<HardEvent::MTE3_MTE2>(residualEvent);
        }
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID4);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID5);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    }
}

/** BS preserves each paired Cube's token half-tile. M-K assigns complete rows cyclically. */
template <bool BS_OWNERSHIP>
__aicore__ inline uint64_t WithMidProducerRow(const MegaMhcTilingData& tiling, uint64_t ordinal)
{
    if constexpr (BS_OWNERSHIP) {
        return (ordinal / tiling.projectionRows) * tiling.rowsPerWave +
               static_cast<uint64_t>(GetBlockIdx() / Kernel::kAivPerAic) * tiling.mTile +
               static_cast<uint64_t>(GetSubBlockIdx()) * tiling.projectionRows + ordinal % tiling.projectionRows;
    }
    return GetBlockIdx() + ordinal * tiling.activeAiv;
}

/** Separate input credits allow prefetch during in-place Post. */
template <typename T>
__aicore__ inline void PrefetchCachedGammaInput(Kernel::Tensors<T>& tensors, uint64_t row,
                                                const MegaMhcTilingData& tiling, const LocalTensor<T>& input,
                                                const LocalTensor<float>& coefficients, event_t event)
{
    WaitFlag<HardEvent::V_MTE2>(event);
    Kernel::EnqueueGlobalToUb(input, tensors.hOut, row * tiling.d, tiling.d);
    Kernel::EnqueueGlobalToUb(coefficients, tensors.hPost, row * Kernel::kHeadCount, Kernel::kHeadCount);
    Kernel::EnqueueGlobalToUb(coefficients[kProducerCoefficientPlaneOffset], tensors.hRes,
                              row * Kernel::kHeadMatrixElements, Kernel::kHeadMatrixElements);
    SetFlag<HardEvent::MTE2_V>(event);
}

template <typename T>
__aicore__ inline void PrefetchCachedGammaResidual(Kernel::Tensors<T>& tensors, uint64_t row,
                                                   const MegaMhcTilingData& tiling, const LocalTensor<T>& residual,
                                                   event_t event = EVENT_ID1)
{
    WaitFlag<HardEvent::MTE3_MTE2>(event);
    Kernel::EnqueueGlobalToUb(residual, tensors.residual, row * tiling.k, tiling.k);
    SetFlag<HardEvent::MTE2_V>(event);
}

/** Cache gamma2 and optional gamma0. A single residual slot waits for the Post/Mid store before refill. */
template <typename T, bool DOUBLE_RESIDUAL, bool WITH_RMS0>
__aicore__ inline void RunCachedGammaWithMidProducer(Kernel::Tensors<T>& tensors, const MegaMhcTilingData& tiling,
                                                     TPipe* pipe)
{
    if ASCEND_IS_AIV {
        const bool streamGamma =
            DOUBLE_RESIDUAL && ((tiling.reservedPad & kMidGammaStreamFlag) != 0U) && tiling.midGammaTileCount > 1U;
        TBuf<TPosition::VECCALC> inputBuffer, residualBuffer, gammaBuffer, gamma2Buffer, coefficientBuffer, statsBuffer;
        Kernel::InitUbBuffer(pipe, inputBuffer, kProducerInputSlots * tiling.d * sizeof(T));
        Kernel::InitUbBuffer(pipe, residualBuffer,
                             (DOUBLE_RESIDUAL ? kProducerDoubleResidualSlots : 1U) * tiling.k * sizeof(T));
        Kernel::InitUbBuffer(pipe, gammaBuffer, tiling.d * sizeof(float));
        Kernel::InitUbBuffer(pipe, gamma2Buffer,
                             (streamGamma ? kMidGammaStreamBuffers * tiling.midGammaTile : tiling.k) * sizeof(float));
        Kernel::InitUbBuffer(pipe, coefficientBuffer, Kernel::kNativeCoefficientTileElements * sizeof(float));
        Kernel::InitUbBuffer(pipe, statsBuffer, kProducerStatsElements * sizeof(float));
        auto input = inputBuffer.Get<T>();
        auto residual = residualBuffer.Get<T>();
        auto gamma = gammaBuffer.Get<Compute::RmsWeightType>();
        auto gamma2 = gamma2Buffer.Get<Compute::RmsWeightType>();
        auto coefficients = coefficientBuffer.Get<float>();
        auto stats = statsBuffer.Get<float>();
        auto sum = reinterpret_cast<__ubuf__ float*>(stats.GetPhyAddr());
        if constexpr (WITH_RMS0) {
            Kernel::CopyGlobalToUb(gamma, tensors.gamma0, 0U, tiling.d);
        }
        if (!streamGamma) {
            Kernel::CopyGlobalToUb(gamma2, tensors.gamma2, 0U, tiling.k);
        }
        SetFlag<HardEvent::V_MTE2>(EVENT_ID4);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID5);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
        if constexpr (DOUBLE_RESIDUAL) {
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID2);
        }
        if (streamGamma) {
            SetFlag<HardEvent::V_MTE2>(MidGammaFreeEvent(0U));
            SetFlag<HardEvent::V_MTE2>(MidGammaFreeEvent(1U));
        }
        const uint64_t firstRow = WithMidProducerRow<true>(tiling, 0U);
        if (firstRow < tiling.totalRows) {
            PrefetchCachedGammaInput(tensors, firstRow, tiling, input, coefficients, EVENT_ID4);
            PrefetchCachedGammaResidual(tensors, firstRow, tiling, residual);
        }
        uint32_t slot = 0U;
        for (uint64_t ordinal = 0U, row = firstRow; row < tiling.totalRows;
             ++ordinal, row = WithMidProducerRow<true>(tiling, ordinal)) {
            const event_t event = slot == 0U ? EVENT_ID4 : EVENT_ID5;
            const event_t residualEvent = DOUBLE_RESIDUAL && slot == 1U ? EVENT_ID2 : EVENT_ID1;
            auto post = residual[(DOUBLE_RESIDUAL ? slot : 0U) * tiling.k];
            WaitFlag<HardEvent::MTE2_V>(event);
            const uint32_t next = slot ^ 1U;
            const uint64_t nextRow = WithMidProducerRow<true>(tiling, ordinal + 1U);
            if (nextRow < tiling.totalRows) {
                PrefetchCachedGammaInput(tensors, nextRow, tiling, input[next * tiling.d],
                                         coefficients[next * kProducerCoefficientSlotStride],
                                         next == 0U ? EVENT_ID4 : EVENT_ID5);
                if constexpr (DOUBLE_RESIDUAL) {
                    PrefetchCachedGammaResidual(tensors, nextRow, tiling, residual[next * tiling.k],
                                                next == 0U ? EVENT_ID1 : EVENT_ID2);
                }
            }
            if (streamGamma) {
                PrimeMidGammaRow(tensors, tiling, gamma2);
            }
            auto x1 = reinterpret_cast<__ubuf__ T*>(input[slot * tiling.d].GetPhyAddr());
            if constexpr (WITH_RMS0) {
                Compute::ZeroFp32Values(sum, 2U);
                Compute::AccumulateBlockedSquares<T>(x1, tiling.d, sum, sum + 1U);
            }
            // Residual DMA can overlap RMS0; Post needs its completion before reading the aliased row.
            WaitFlag<HardEvent::MTE2_V>(residualEvent);
            Compute::ComputeRmsNorm0PostRow<T, true, true, WITH_RMS0>(
                x1, reinterpret_cast<__ubuf__ Compute::RmsWeightType*>(gamma.GetPhyAddr()), tiling.normEps,
                reinterpret_cast<__ubuf__ T*>(post.GetPhyAddr()),
                reinterpret_cast<__ubuf__ float*>(coefficients[slot * kProducerCoefficientSlotStride].GetPhyAddr()),
                reinterpret_cast<__ubuf__ float*>(
                    coefficients[slot * kProducerCoefficientSlotStride + kProducerCoefficientPlaneOffset].GetPhyAddr()),
                reinterpret_cast<__ubuf__ T*>(post.GetPhyAddr()), tiling.d, sum, sum);
            Compute::FinalizeInverseRms<true>(sum, tiling.k, tiling.normEps, sum + 40U, sum + 1U);
            SetFlag<HardEvent::V_MTE2>(event);
            if (streamGamma) {
                ApplyStreamedMidGamma(tensors, tiling, gamma2, post, sum + 40U);
            } else {
                Compute::ApplyRmsNorm<T>(reinterpret_cast<__ubuf__ T*>(post.GetPhyAddr()),
                                         reinterpret_cast<__ubuf__ Compute::RmsWeightType*>(gamma2.GetPhyAddr()),
                                         tiling.k, sum + 40U, reinterpret_cast<__ubuf__ T*>(post.GetPhyAddr()));
            }
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopyExtParams params{1U, static_cast<uint32_t>(tiling.k * sizeof(T)), 0U, 0U, 0U};
            DataCopyPad(tensors.x2Out[row * tiling.k], post, params);
            SetFlag<HardEvent::MTE3_MTE2>(residualEvent);
            if constexpr (!DOUBLE_RESIDUAL) {
                if (nextRow < tiling.totalRows) {
                    PrefetchCachedGammaResidual(tensors, nextRow, tiling, residual);
                }
            }
            slot = next;
        }
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID4);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID5);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
        if constexpr (DOUBLE_RESIDUAL) {
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID2);
        }
        if (streamGamma) {
            WaitFlag<HardEvent::V_MTE2>(MidGammaFreeEvent(0U));
            WaitFlag<HardEvent::V_MTE2>(MidGammaFreeEvent(1U));
        }
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    }
}

template <typename T, uint32_t STATS_ELEMENTS>
struct MidProducerBuffers {
    __aicore__ inline void Init(TPipe* pipe, const MegaMhcTilingData& tiling, uint32_t residualSlots,
                                uint32_t gammaBufCount)
    {
        Kernel::InitUbBuffer(pipe, inputBuffer, kProducerInputSlots * tiling.d * sizeof(T));
        Kernel::InitUbBuffer(pipe, residualBuffer, residualSlots * tiling.k * sizeof(T));
        Kernel::InitUbBuffer(pipe, gamma2Buffer, gammaBufCount * tiling.midGammaTile * sizeof(float));
        Kernel::InitUbBuffer(pipe, gammaBuffer, tiling.d * sizeof(float));
        Kernel::InitUbBuffer(pipe, coefficientBuffer, Kernel::kNativeCoefficientTileElements * sizeof(float));
        Kernel::InitUbBuffer(pipe, statsBuffer, STATS_ELEMENTS * sizeof(float));
        input = inputBuffer.Get<T>();
        residual = residualBuffer.Get<T>();
        gamma2 = gamma2Buffer.Get<Compute::RmsWeightType>();
        gamma = gammaBuffer.Get<Compute::RmsWeightType>();
        coefficients = coefficientBuffer.Get<float>();
        stats = statsBuffer.Get<float>();
    }

    template <bool WITH_RMS0>
    __aicore__ inline void LoadGamma(Kernel::Tensors<T>& tensors, const MegaMhcTilingData& tiling)
    {
        if constexpr (WITH_RMS0) {
            Kernel::CopyGlobalToUb(gamma, tensors.gamma0, 0U, tiling.d);
        }
        if (tiling.midGammaTileCount == 1U) {
            Kernel::CopyGlobalToUb(gamma2, tensors.gamma2, 0U, tiling.k);
        }
    }

    LocalTensor<T> input, residual;
    LocalTensor<Compute::RmsWeightType> gamma2, gamma;
    LocalTensor<float> coefficients, stats;

private:
    TBuf<TPosition::VECCALC> inputBuffer, residualBuffer, gamma2Buffer;
    TBuf<TPosition::VECCALC> gammaBuffer, coefficientBuffer, statsBuffer;
};

template <typename T, bool BS_OWNERSHIP, bool WITH_RMS0>
__aicore__ inline void RunPrefetchedWithMidProducer(Kernel::Tensors<T>& tensors, const MegaMhcTilingData& tiling,
                                                    TPipe* pipe)
{
    if constexpr (BS_OWNERSHIP) {
        if (tiling.withMidProducerResidualSlots != 0U) {
            if (tiling.withMidProducerResidualSlots == kProducerDoubleResidualSlots) {
                RunCachedGammaWithMidProducer<T, true, WITH_RMS0>(tensors, tiling, pipe);
            } else {
                RunCachedGammaWithMidProducer<T, false, WITH_RMS0>(tensors, tiling, pipe);
            }
            return;
        }
    }
    if ASCEND_IS_AIV {
        const bool prefetchResidual = tiling.producerPrefetch != 0U;
        const bool streamGamma =
            prefetchResidual && ((tiling.reservedPad & kMidGammaStreamFlag) != 0U) && tiling.midGammaTileCount > 1U;
        MidProducerBuffers<T, kProducerStatsElements> buffers;
        buffers.Init(pipe, tiling, prefetchResidual ? kProducerDoubleResidualSlots : 1U,
                     streamGamma ? kMidGammaStreamBuffers : 1U);
        buffers.template LoadGamma<WITH_RMS0>(tensors, tiling);
        const uint64_t firstRow = WithMidProducerRow<BS_OWNERSHIP>(tiling, 0U);
        if (prefetchResidual) {
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID4);
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID5);
        } else {
            SetFlag<HardEvent::V_MTE2>(EVENT_ID4);
            SetFlag<HardEvent::V_MTE2>(EVENT_ID5);
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
        }
        if (streamGamma) {
            SetFlag<HardEvent::V_MTE2>(MidGammaFreeEvent(0U));
            SetFlag<HardEvent::V_MTE2>(MidGammaFreeEvent(1U));
        }
        if (firstRow < tiling.totalRows) {
            if (prefetchResidual) {
                PrefetchStagedProducer<T, true>(tensors, firstRow, tiling, buffers.input, buffers.residual,
                                                buffers.coefficients, EVENT_ID4);
            } else {
                PrefetchStagedProducer<T, false, false>(tensors, firstRow, tiling, buffers.input, buffers.residual,
                                                        buffers.coefficients, EVENT_ID4);
            }
        }
        uint32_t slot = 0U;
        for (uint64_t ordinal = 0U, row = firstRow; row < tiling.totalRows;
             ++ordinal, row = WithMidProducerRow<BS_OWNERSHIP>(tiling, ordinal)) {
            const event_t event = slot == 0U ? EVENT_ID4 : EVENT_ID5;
            WaitFlag<HardEvent::MTE2_V>(event);
            const uint32_t next = slot ^ 1U;
            const uint64_t nextRow = WithMidProducerRow<BS_OWNERSHIP>(tiling, ordinal + 1U);
            if (prefetchResidual) {
                if (nextRow < tiling.totalRows) {
                    PrefetchStagedProducer<T, true>(tensors, nextRow, tiling, buffers.input[next * tiling.d],
                                                    buffers.residual[next * tiling.k],
                                                    buffers.coefficients[next * kProducerCoefficientSlotStride],
                                                    next == 0U ? EVENT_ID4 : EVENT_ID5);
                }
            } else {
                // Residual aliases Post/Mid output. MTE3 must release it before the next row's MTE2 load.
                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
                Kernel::EnqueueGlobalToUb(buffers.residual, tensors.residual, row * tiling.k, tiling.k);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
                if (nextRow < tiling.totalRows) {
                    PrefetchStagedProducer<T, false, false>(tensors, nextRow, tiling, buffers.input[next * tiling.d],
                                                            buffers.residual,
                                                            buffers.coefficients[next * kProducerCoefficientSlotStride],
                                                            next == 0U ? EVENT_ID4 : EVENT_ID5);
                }
            }
            if (streamGamma) {
                PrimeMidGammaRow(tensors, tiling, buffers.gamma2);
            }
            auto post = buffers.residual[(prefetchResidual ? slot : 0U) * tiling.k];
            auto sum = reinterpret_cast<__ubuf__ float*>(buffers.stats.GetPhyAddr());
            auto x1 = reinterpret_cast<__ubuf__ T*>(buffers.input[slot * tiling.d].GetPhyAddr());
            // RMS0 depends only on input, so overlap it completely with residual DMA.
            if constexpr (WITH_RMS0) {
                Compute::ZeroFp32Values(sum, 2U);
                Compute::AccumulateBlockedSquares<T>(x1, tiling.d, sum, sum + 1U);
            }
            if (!prefetchResidual) {
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
            }
            Compute::ComputeRmsNorm0PostRow<T, true, true, WITH_RMS0>(
                x1, reinterpret_cast<__ubuf__ Compute::RmsWeightType*>(buffers.gamma.GetPhyAddr()), tiling.normEps,
                reinterpret_cast<__ubuf__ T*>(post.GetPhyAddr()),
                reinterpret_cast<__ubuf__ float*>(
                    buffers.coefficients[slot * kProducerCoefficientSlotStride].GetPhyAddr()),
                reinterpret_cast<__ubuf__ float*>(
                    buffers.coefficients[slot * kProducerCoefficientSlotStride + kProducerCoefficientPlaneOffset]
                        .GetPhyAddr()),
                reinterpret_cast<__ubuf__ T*>(post.GetPhyAddr()), tiling.d, sum, sum);
            Compute::FinalizeInverseRms<true>(sum, tiling.k, tiling.normEps, sum + 40U, sum + 1U);
            if (streamGamma) {
                ApplyStreamedMidGamma(tensors, tiling, buffers.gamma2, post, sum + 40U);
            } else if (tiling.midGammaTileCount == 1U) {
                Compute::ApplyRmsNorm<T>(
                    reinterpret_cast<__ubuf__ T*>(post.GetPhyAddr()),
                    reinterpret_cast<__ubuf__ Compute::RmsWeightType*>(buffers.gamma2.GetPhyAddr()), tiling.k,
                    sum + 40U, reinterpret_cast<__ubuf__ T*>(post.GetPhyAddr()));
            } else {
                // invRms uses all K elements once; gamma chunks preserve the same rounding point.
                for (uint32_t chunk = 0U; chunk < tiling.midGammaTileCount; ++chunk) {
                    const uint32_t offset = chunk * tiling.midGammaTile;
                    const uint32_t count =
                        chunk + 1U == tiling.midGammaTileCount ? tiling.midGammaLastTile : tiling.midGammaTile;
                    Kernel::CopyGlobalToUb(buffers.gamma2, tensors.gamma2, offset, count);
                    auto rowPart = reinterpret_cast<__ubuf__ T*>(post[offset].GetPhyAddr());
                    Compute::ApplyRmsNorm<T>(
                        rowPart, reinterpret_cast<__ubuf__ Compute::RmsWeightType*>(buffers.gamma2.GetPhyAddr()), count,
                        sum + 40U, rowPart);
                }
            }
            // x2[row,k]=post[k]. Publish slot credit on MTE3; only reuse waits for completion.
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopyExtParams params{1U, static_cast<uint32_t>(tiling.k * sizeof(T)), 0U, 0U, 0U};
            DataCopyPad(tensors.x2Out[row * tiling.k], post, params);
            SetFlag<HardEvent::MTE3_MTE2>(prefetchResidual ? event : EVENT_ID1);
            if (!prefetchResidual) {
                SetFlag<HardEvent::V_MTE2>(event);
            }
            slot = next;
        }
        if (prefetchResidual) {
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID4);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID5);
        } else {
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID4);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID5);
        }
        if (streamGamma) {
            WaitFlag<HardEvent::V_MTE2>(MidGammaFreeEvent(0U));
            WaitFlag<HardEvent::V_MTE2>(MidGammaFreeEvent(1U));
        }
        // Drain both output reads before releasing UB, including unused/empty input slots.
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    }
}

/** Materialize optional RMS0, Post and optional Mid with a bounded D working set.
 * Rounded Post is stored in new_residual; when WITH_MID=true, Mid overwrites it with its rounded result.
 */
template <typename T, bool WITH_MID, bool WITH_RMS0>
__aicore__ inline void RunTiledProducer(Kernel::Tensors<T>& tensors, const MegaMhcTilingData& tiling, TPipe* pipe)
{
    if ASCEND_IS_AIV {
        Kernel::TiledRowBuffers<T> buffer;
        buffer.Init(pipe, tiling);
        auto stats = reinterpret_cast<__ubuf__ float*>(buffer.stats.GetPhyAddr());
        for (uint64_t row = GetBlockIdx(); row < tiling.totalRows; row += tiling.activeAiv) {
            Kernel::ZeroFp32Values(stats, Kernel::kRmsStatElements);
            if constexpr (WITH_RMS0) {
                buffer.template PrefetchNorm<false>(tensors.hOut, row * tiling.d, tensors.gamma0, 0U, 0U);
                for (uint32_t tile = 0U; tile < tiling.dTileCount; ++tile) {
                    buffer.Wait(tile);
                    if (tile + 1U < tiling.dTileCount) {
                        buffer.template PrefetchNorm<false>(tensors.hOut, row * tiling.d, tensors.gamma0, 0U,
                                                            tile + 1U);
                    }
                    auto input = buffer.Input(tile);
                    Compute::AccumulateBlockedSquares<T>(reinterpret_cast<__ubuf__ T*>(input.GetPhyAddr()),
                                                         buffer.Count(tile), stats, stats + kProducerRms0CarryIndex);
                    buffer.Release(tile);
                }
                Compute::FinalizeInverseRms<true>(stats, tiling.d, tiling.normEps, stats + 1U,
                                                  stats + kProducerRms0CarryIndex);
            }
            Kernel::CopyGlobalToUb(buffer.coefficients, tensors.hPost, row * Kernel::kHeadCount, Kernel::kHeadCount);
            Kernel::CopyGlobalToUb(buffer.coefficients[kProducerCoefficientPlaneOffset], tensors.hRes,
                                   row * Kernel::kHeadMatrixElements, Kernel::kHeadMatrixElements);
            buffer.template PrefetchHeads<true, WITH_RMS0>(tensors, row, 0U);
            for (uint32_t tile = 0U; tile < tiling.dTileCount; ++tile) {
                buffer.Wait(tile);
                if (tile + 1U < tiling.dTileCount) {
                    buffer.template PrefetchHeads<true, WITH_RMS0>(tensors, row, tile + 1U);
                }
                auto input = buffer.Input(tile);
                auto heads = buffer.Heads(tile);
                auto gamma = buffer.Gamma(tile);
                if constexpr (WITH_RMS0) {
                    Compute::ApplyRmsNorm<T>(reinterpret_cast<__ubuf__ T*>(input.GetPhyAddr()),
                                             reinterpret_cast<__ubuf__ Compute::RmsWeightType*>(gamma.GetPhyAddr()),
                                             buffer.Count(tile), stats + 1U,
                                             reinterpret_cast<__ubuf__ T*>(input.GetPhyAddr()));
                }
                Compute::ComputePostFourHeads<T>(reinterpret_cast<__ubuf__ T*>(input.GetPhyAddr()),
                                                 reinterpret_cast<__ubuf__ T*>(heads.GetPhyAddr()),
                                                 reinterpret_cast<__ubuf__ float*>(buffer.coefficients.GetPhyAddr()),
                                                 reinterpret_cast<__ubuf__ float*>(
                                                     buffer.coefficients[kProducerCoefficientPlaneOffset].GetPhyAddr()),
                                                 reinterpret_cast<__ubuf__ T*>(heads.GetPhyAddr()), 1U, tiling.dTile,
                                                 0U, buffer.Count(tile));
                for (uint32_t head = 0U; head < Kernel::kHeadCount; ++head) {
                    if constexpr (WITH_MID) {
                        Compute::AccumulateBlockedSquares<T>(
                            reinterpret_cast<__ubuf__ T*>(heads[head * tiling.dTile].GetPhyAddr()), buffer.Count(tile),
                            stats + kProducerMidSumIndex, stats + kProducerMidCarryIndex);
                    }
                }
                buffer.StoreHeads(tensors.x2Out, row * tiling.k + static_cast<uint64_t>(tile) * tiling.dTile, tile);
            }
            if constexpr (WITH_MID) {
                Compute::FinalizeInverseRms<true>(stats + kProducerMidSumIndex, tiling.k, tiling.normEps,
                                                  stats + kProducerMidInverseIndex, stats + kProducerMidCarryIndex);
                for (uint32_t head = 0U; head < Kernel::kHeadCount; ++head) {
                    Kernel::ApplyTiledNormalization(buffer, tiling, tensors.x2Out, tensors.x2Out,
                                                    row * tiling.k + static_cast<uint64_t>(head) * tiling.d,
                                                    tensors.gamma2, static_cast<uint64_t>(head) * tiling.d,
                                                    stats + kProducerMidInverseIndex);
                }
            }
        }
        buffer.End();
    }
}

enum class WaveMid {
    None,
    Producer,
    Projection
};

/** Producer and projection share UB. Mid can scale here or pass its inverse to projection. */
template <typename T, bool WITH_RMS0, bool EARLY_READY = false, bool SINGLE_RESIDUAL = false,
          WaveMid MID = WaveMid::None>
class WavePostProducer {
    static_assert(kProducerStatsElements == Compute::kRegFloatLanes);
    static constexpr bool kWithMid = MID != WaveMid::None;
    static constexpr bool kMidOnLoad = MID == WaveMid::Projection;

public:
    __aicore__ inline void Init(Kernel::Tensors<T>& tensors, const MegaMhcTilingData& tiling, TPipe* pipe)
    {
        tensors_ = &tensors;
        tiling_ = &tiling;
        if constexpr (SINGLE_RESIDUAL && MID != WaveMid::Producer) {
            singleInput_ = (tiling.reservedPad & kMidSingleInputFlag) != 0U;
        }
        const uint32_t inputBuffers =
            (MID == WaveMid::Producer && SINGLE_RESIDUAL) || singleInput_ ? 1U : kProducerInputSlots;
        Kernel::InitUbBuffer(pipe, inputBuffer_, inputBuffers * tiling.d * sizeof(T));
        Kernel::InitUbBuffer(pipe, residualBuffer_,
                             (SINGLE_RESIDUAL ? 1U : kProducerDoubleResidualSlots) * tiling.k * sizeof(T));
        Kernel::InitUbBuffer(pipe, gammaBuffer_, tiling.d * sizeof(float));
        Kernel::InitUbBuffer(pipe, coefficientsBuffer_, Kernel::kNativeCoefficientTileElements * sizeof(float));
        const uint32_t statsSize = kProducerStatsElements + (kMidOnLoad ? MidPartialElements(tiling.d) : 0U);
        Kernel::InitUbBuffer(pipe, statsBuffer_, statsSize * sizeof(float));
        input_ = inputBuffer_.template Get<T>();
        residual_ = residualBuffer_.template Get<T>();
        if constexpr (MID == WaveMid::Producer) {
            Kernel::InitUbBuffer(pipe, midBuffer_, tiling.k * sizeof(float));
            Kernel::EnqueueGlobalToUb(midBuffer_.template Get<Compute::RmsWeightType>(), tensors.gamma2, 0U, tiling.k);
        }
        gamma_ = gammaBuffer_.template Get<Compute::RmsWeightType>();
        coefficients_ = coefficientsBuffer_.template Get<float>();
        stats_ = statsBuffer_.template Get<float>();
        if constexpr (kMidOnLoad) {
            Compute::ZeroFp32Values(reinterpret_cast<__ubuf__ float*>(stats_.GetPhyAddr()), statsSize);
        }
        if constexpr (WITH_RMS0) {
            // The first row's MTE2_V event covers this earlier load on the same pipe.
            Kernel::EnqueueGlobalToUb(gamma_, tensors.gamma0, 0U, tiling.d);
        }
        if constexpr (SINGLE_RESIDUAL) {
            // Mid on load leaves MTE3_MTE2 slots 2/3 to the projection and releases residual halves on 5/4.
            SetFlag<HardEvent::V_MTE2>(EVENT_ID4);
            if constexpr (MID != WaveMid::Producer) {
                SetFlag<HardEvent::V_MTE2>(EVENT_ID5);
            }
            if constexpr (kMidOnLoad) {
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID4);
            } else {
#pragma unroll
                for (uint32_t head = 0U; head < Kernel::kHeadCount; ++head) {
                    SetFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(EVENT_ID2 + head));
                }
            }
        } else {
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID4);
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID5);
        }
    }

    /** Empty tail members skip data access but still publish completion and join the group. */
    __aicore__ inline void Begin(uint32_t wave)
    {
        const auto& t = *tiling_;
        wave_ = wave;
        row_ = static_cast<uint64_t>(wave) * t.rowsPerWave +
               static_cast<uint64_t>(GetBlockIdx() / t.waveGroupSize) * t.mTile +
               (GetBlockIdx() % t.waveGroupSize) * t.waveProducerRows;
        produced_ = 0U;
        slot_ = 0U;
        postSchedule_.nextTick = 1U;
        const uint32_t member = GetBlockIdx();
        rows_ = wave + 1U != t.mWaveCount || member < t.lastWaveFullProducers ?
                    t.waveProducerRows :
                    (member == t.lastWaveFullProducers ? t.lastWaveProducerTailRows : 0U);
        if constexpr (!EARLY_READY) {
            postSchedule_.remainder = 0U;
            if (wave != 0U && t.waveEpilogueRows != 0U && rows_ > 0U) {
                const uint32_t batches = (rows_ + t.waveProducerRowsPerTick - 1U) / t.waveProducerRowsPerTick;
                const bool isFirstWave = wave == 1U;
                const bool allowQuadPriming = isFirstWave || !SINGLE_RESIDUAL || t.projectionInputSlots == 1U ||
                                              (t.mWaveCount == 2U && rows_ <= 2U);
                postSchedule_.Init(t, batches, allowQuadPriming, isFirstWave);
            }
        }
        if (rows_ != 0U) {
            Prefetch(row_, 0U);
        } else if constexpr (EARLY_READY) {
            PublishComplete();
        }
    }

    __aicore__ inline void Prefetch(uint64_t row, uint32_t slot)
    {
        if constexpr (SINGLE_RESIDUAL) {
            PrefetchSingleInput(row, slot);
            PrefetchSingleResidual(row, slot);
            return;
        }
        const event_t event = slot == 0U ? EVENT_ID4 : EVENT_ID5;
        WaitFlag<HardEvent::MTE3_MTE2>(event);
        EnqueueInputAndCoeffs(row, slot);
        SetFlag<HardEvent::MTE2_V>(kSplitReady ? EVENT_ID4 : event);
    }

    /** Enqueue the complete x2 row after Post and optional Mid. Reuse waits for its store. */
    __aicore__ inline void ProduceOne()
    {
        if constexpr (SINGLE_RESIDUAL) {
            ProduceSingleResidualRow();
            return;
        }
        const auto& t = *tiling_;
        const event_t event = slot_ == 0U ? EVENT_ID4 : EVENT_ID5;
        WaitInput(event);
        const uint32_t next = slot_ ^ 1U;
        if (produced_ + 1U < rows_) {
            Prefetch(row_ + 1U, next);
        }
        ComputeRow(residual_[slot_ * t.k]);
        // All four sources for each column are read before stores in the shared Post VF.
        // Return input-slot credit only after MTE3 finishes reading this aliased output.
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopyExtParams copy{1U, static_cast<uint32_t>(t.k * sizeof(T)), 0U, 0U, 0U};
        DataCopyPad(tensors_->x2Out[row_ * t.k], residual_[slot_ * t.k], copy);
        SetFlag<HardEvent::MTE3_MTE2>(event);
        AdvanceProducedRow(next);
    }

    /** Defer residual refill until the next projection tile is published or the producer drains. */
    __aicore__ inline void PrefetchPending()
    {
        if constexpr (SINGLE_RESIDUAL) {
            if (pending_) {
                PrefetchSingleResidual(pendingRow_, pendingBuffer_);
                pending_ = false;
            }
        }
    }

    /** Current batch progress is retained when production crosses a projection-wave boundary. */
    __aicore__ inline bool Complete() const
    {
        return produced_ >= rows_;
    }
    __aicore__ inline uint32_t Produced() const
    {
        return produced_;
    }
    __aicore__ inline uint32_t RowsForWave(uint32_t wave) const
    {
        const auto& t = *tiling_;
        const uint32_t member = GetBlockIdx();
        return wave + 1U != t.mWaveCount || member < t.lastWaveFullProducers ?
                   t.waveProducerRows :
                   (member == t.lastWaveFullProducers ? t.lastWaveProducerTailRows : 0U);
    }

    /** Borrow the unused readout row for double buffering during the first Post wave. */
    __aicore__ inline void FillWithReadout(LocalTensor<T> alternate)
    {
        if (singleInput_) {
            Fill();
            return;
        }
        while (produced_ < rows_) {
            ProduceSingleResidualRow<true>(alternate);
        }
    }

    __aicore__ inline void Fill()
    {
        while (produced_ < rows_) {
            ProduceOne();
        }
    }

    /** Spread next-wave Post batches across K tiles after publishing each tile to Cube. */
    __aicore__ inline bool Tick(uint32_t tile)
    {
        const bool advanced = postSchedule_.Ready(tile) && produced_ < rows_;
        if (advanced) {
            for (uint32_t row = 0U; row < tiling_->waveProducerRowsPerTick && produced_ < rows_; ++row) {
                ProduceOne();
            }
            if (tiling_->waveEpilogueRows != 0U && produced_ < rows_) {
                postSchedule_.Advance();
            } else {
                postSchedule_.nextTick += tiling_->waveProducerTileStride;
            }
        }
        return advanced;
    }

    /** Alternate mode-0 notifications so projection MTE2 waits for all Post stores. */
    __aicore__ inline void WaitReady(uint32_t wave)
    {
        const uint16_t ready = kProducerWaveReadyEventBase + (wave & 1U);
        if constexpr (!EARLY_READY) {
            CrossCoreSetFlag<0, PIPE_MTE3>(ready);
        }
        CrossCoreWaitFlag<0, PIPE_MTE2>(ready);
    }

    __aicore__ inline void End()
    {
        if constexpr (SINGLE_RESIDUAL) {
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID4);
            if constexpr (MID != WaveMid::Producer) {
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID5);
            }
            if constexpr (kMidOnLoad) {
                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID4);
            } else {
#pragma unroll
                for (uint32_t head = 0U; head < Kernel::kHeadCount; ++head) {
                    WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(EVENT_ID2 + head));
                }
            }
        } else {
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID4);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID5);
        }
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    }

private:
    // Events 5 and 4 signal x and the rest of the row separately. Otherwise they identify alternate slots.
    static constexpr bool kEarlyRms0 = WITH_RMS0 && IsSameType<T, bfloat16_t>::value && !kWithMid && EARLY_READY;
    static constexpr bool kSplitReady = kEarlyRms0 || (kWithMid && SINGLE_RESIDUAL);

    __aicore__ inline void WaitInput(event_t slotEvent)
    {
        WaitFlag<HardEvent::MTE2_V>(kSplitReady ? EVENT_ID5 : slotEvent);
        if constexpr (kEarlyRms0) {
            NormalizeProducerInput<T, false>(input_[slot_ * tiling_->d], gamma_, *tiling_);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID4);
        }
    }

    /** Post consumes the rounded RMS0 result. Mid reduces all four rounded heads and reuses their UB row. */
    template <bool ALTERNATE = false>
    __aicore__ inline void ComputeRow(LocalTensor<T> post, LocalTensor<T> spare = {})
    {
        const auto& t = *tiling_;
        auto input = input_[slot_ * t.d];
        auto coeff = coefficients_[slot_ * kProducerCoefficientSlotStride];
        if constexpr (kWithMid) {
            auto x = reinterpret_cast<__ubuf__ T*>(input.GetPhyAddr());
            auto row = reinterpret_cast<__ubuf__ T*>(post.GetPhyAddr());
            auto sum = reinterpret_cast<__ubuf__ float*>(stats_.GetPhyAddr());
            if constexpr (kMidOnLoad) {
                // The residual DMA is still in flight. Round x1 in its original input slot.
                NormalizeProducerInput<T, true>(input, gamma_, t);
            } else {
                Compute::ZeroFp32Values(sum, 2U);
                Compute::AccumulateBlockedSquares<T>(x, t.d, sum, sum + 1U);
            }
            if constexpr (SINGLE_RESIDUAL) {
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID4);
                if constexpr (ALTERNATE) {
                    if (produced_ + 1U < rows_) {
                        PrefetchWholeResidual(row_ + 1U, spare, produced_ != 0U);
                    }
                }
            }
            Compute::ComputeRmsNorm0PostWithMidRow<T, true, !kMidOnLoad, true, kMidOnLoad>(
                x, reinterpret_cast<__ubuf__ Compute::RmsWeightType*>(gamma_.GetPhyAddr()), t.normEps, row,
                reinterpret_cast<__ubuf__ float*>(coeff.GetPhyAddr()),
                reinterpret_cast<__ubuf__ float*>(coeff[kProducerCoefficientPlaneOffset].GetPhyAddr()), row, t.d, sum,
                sum + (kMidOnLoad ? kProducerStatsElements + produced_ : 0U));
            if constexpr (kMidOnLoad) {
                SetFlag<HardEvent::V_MTE2>(slot_ == 0U ? EVENT_ID4 : EVENT_ID5);
                if (produced_ + 1U == rows_) {
                    Compute::ComputeMidWaveScales(t.k, sum, t.normEps, rows_);
                }
            } else {
                if constexpr (SINGLE_RESIDUAL) {
                    // Mid no longer reads x or the coefficients. Refill both during the normalization.
                    SetFlag<HardEvent::V_MTE2>(EVENT_ID4);
                    if (produced_ + 1U < rows_) {
                        PrefetchSingleInput(row_ + 1U, 0U);
                    }
                }
                auto weight = midBuffer_.template Get<Compute::RmsWeightType>();
                Compute::ApplyMidWaveRow<T>(
                    row, reinterpret_cast<__ubuf__ Compute::RmsWeightType*>(weight.GetPhyAddr()), t.k, sum, t.normEps);
            }
        } else {
            ComputeNoMidProducerRow<T, WITH_RMS0 && !kEarlyRms0>(input, post, gamma_, coeff, stats_, t);
        }
    }

    __aicore__ inline void EnqueueInputAndCoeffs(uint64_t row, uint32_t slot)
    {
        const auto& t = *tiling_;
        Kernel::EnqueueGlobalToUb(input_[slot * t.d], tensors_->hOut, row * t.d, t.d);
        if constexpr (kSplitReady) {
            SetFlag<HardEvent::MTE2_V>(EVENT_ID5);
        }
        if constexpr (!SINGLE_RESIDUAL) {
            Kernel::EnqueueGlobalToUb(residual_[slot * t.k], tensors_->residual, row * t.k, t.k);
        }
        Kernel::EnqueueGlobalToUb(coefficients_[slot * kProducerCoefficientSlotStride], tensors_->hPost,
                                  row * Kernel::kHeadCount, Kernel::kHeadCount);
        Kernel::EnqueueGlobalToUb(
            coefficients_[slot * kProducerCoefficientSlotStride + kProducerCoefficientPlaneOffset], tensors_->hRes,
            row * Kernel::kHeadMatrixElements, Kernel::kHeadMatrixElements);
    }

    __aicore__ inline void AdvanceProducedRow(uint32_t nextSlot)
    {
        slot_ = nextSlot;
        ++row_;
        ++produced_;
        if constexpr (EARLY_READY) {
            if (produced_ == rows_) {
                PublishComplete();
            }
        }
    }

    /** hOut and coefficients can be overwritten once their Vector readers finish. */
    __aicore__ inline void PrefetchSingleInput(uint64_t row, uint32_t slot)
    {
        const event_t event = slot == 0U ? EVENT_ID4 : EVENT_ID5;
        WaitFlag<HardEvent::V_MTE2>(event);
        EnqueueInputAndCoeffs(row, slot);
    }

    /** A borrowed readout row has no pending store on first use. */
    __aicore__ inline void PrefetchWholeResidual(uint64_t row, LocalTensor<T> dest, bool waitForStore)
    {
        if (waitForStore) {
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID4);
        }
        Kernel::EnqueueGlobalToUb(dest, tensors_->residual, row * tiling_->k, tiling_->k);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID4);
    }

    /** Refill each aliased range after its Post DMA. Panel Mid releases two heads per event. */
    __aicore__ inline void PrefetchSingleResidual(uint64_t row, uint32_t slot)
    {
        const auto& t = *tiling_;
        if constexpr (kMidOnLoad) {
            if (produced_ == 0U) {
                PrefetchWholeResidual(row, residual_, true);
                return;
            } else {
                const uint32_t halfK = t.k / 2U;
                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID5);
                Kernel::EnqueueGlobalToUb(residual_, tensors_->residual, row * t.k, halfK);
                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID4);
                Kernel::EnqueueGlobalToUb(residual_[halfK], tensors_->residual, row * t.k + halfK, halfK);
            }
        } else {
#pragma unroll
            for (uint32_t head = 0U; head < Kernel::kHeadCount; ++head) {
                WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(EVENT_ID2 + head));
                Kernel::EnqueueGlobalToUb(residual_[head * t.d], tensors_->residual,
                                          row * t.k + static_cast<uint64_t>(head) * t.d, t.d);
            }
        }
        SetFlag<HardEvent::MTE2_V>(kSplitReady || slot == 0U ? EVENT_ID4 : EVENT_ID5);
    }

    /** Retain the shared Post arithmetic and return independent input and head output credits. */
    template <bool ALTERNATE = false>
    __aicore__ inline void ProduceSingleResidualRow(LocalTensor<T> alternate = {})
    {
        const auto& t = *tiling_;
        PrefetchPending();
        const event_t event = slot_ == 0U ? EVENT_ID4 : EVENT_ID5;
        WaitInput(event);
        const bool single = singleInput_;
        const uint32_t next = MID == WaveMid::Producer || single ? 0U : slot_ ^ 1U;
        const bool more = produced_ + 1U < rows_;
        if (MID != WaveMid::Producer && more && !single) {
            PrefetchSingleInput(row_ + 1U, next);
        }
        auto post = ALTERNATE && next == 0U ? alternate : residual_;
        ComputeRow<ALTERNATE>(post, ALTERNATE && next != 0U ? alternate : residual_);
        if constexpr (!kWithMid) {
            SetFlag<HardEvent::V_MTE2>(event);
        }
        if (single && more) {
            PrefetchSingleInput(row_ + 1U, next);
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        if constexpr (kMidOnLoad) {
            if (produced_ + 1U == rows_) {
                // Publish the group scales in the workspace prefix before signaling Post completion.
                Kernel::EnqueueUbToGlobal(tensors_->stage, row_ - produced_, stats_, rows_);
            }
            if (ALTERNATE || !more) {
                Kernel::EnqueueUbToGlobal(tensors_->x2Out, row_ * t.k, post, t.k);
            } else {
                const uint32_t halfK = t.k / 2U;
                Kernel::EnqueueUbToGlobal(tensors_->x2Out, row_ * t.k, residual_, halfK);
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID5);
                Kernel::EnqueueUbToGlobal(tensors_->x2Out, row_ * t.k + halfK, residual_[halfK], halfK);
            }
            // Alternating rows need a credit two rows later. The last store releases both slots.
            if (!ALTERNATE || produced_ + 2U != rows_) {
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID4);
            }
        } else {
            DataCopyExtParams copy{1U, static_cast<uint32_t>(t.d * sizeof(T)), 0U, 0U, 0U};
#pragma unroll
            for (uint32_t head = 0U; head < Kernel::kHeadCount; ++head) {
                DataCopyPad(tensors_->x2Out[row_ * t.k + static_cast<uint64_t>(head) * t.d], residual_[head * t.d],
                            copy);
                SetFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(EVENT_ID2 + head));
            }
        }
        if (!ALTERNATE && more) {
            pendingRow_ = row_ + 1U;
            pendingBuffer_ = next;
            pending_ = true;
        }
        AdvanceProducedRow(next);
    }

    /** Publish exactly once, after this batch's stores and before any future batch's stores. */
    __aicore__ inline void PublishComplete()
    {
        CrossCoreSetFlag<0, PIPE_MTE3>(kProducerWaveReadyEventBase + (wave_ & 1U));
    }

    Kernel::Tensors<T>* tensors_;
    const MegaMhcTilingData* tiling_;
    TBuf<TPosition::VECCALC> inputBuffer_, residualBuffer_;
    TBuf<TPosition::VECCALC> midBuffer_;
    TBuf<TPosition::VECCALC> gammaBuffer_, coefficientsBuffer_, statsBuffer_;
    LocalTensor<T> input_, residual_;
    LocalTensor<Compute::RmsWeightType> gamma_;
    LocalTensor<float> coefficients_, stats_;
    bool singleInput_ = false;
    uint64_t row_;
    uint32_t produced_, slot_, rows_;
    PostTickSchedule postSchedule_;
    uint32_t wave_ = 0U;
    uint64_t pendingRow_ = 0U;
    uint32_t pendingBuffer_ = 0U;
    bool pending_ = false;
};

/** BS keeps the paired Cube's complete K rows. Two input slots overlap three residual/output slots. */
template <typename T, bool WITH_RMS0>
__aicore__ inline void RunBsNoMidProducer(Kernel::Tensors<T>& tensors, const MegaMhcTilingData& tiling, TPipe* pipe)
{
    if ASCEND_IS_AIV {
        constexpr uint32_t kInputSlots = 2U;
        constexpr uint32_t kResidualSlots = 3U;

        TBuf<TPosition::VECCALC> inputBuffer, residualBuffer;
        TBuf<TPosition::VECCALC> gammaBuffer, coefficientBuffer, statsBuffer;
        Kernel::InitUbBuffer(pipe, inputBuffer, kInputSlots * tiling.d * sizeof(T));
        Kernel::InitUbBuffer(pipe, residualBuffer, kResidualSlots * tiling.k * sizeof(T));
        Kernel::InitUbBuffer(pipe, gammaBuffer, tiling.d * sizeof(float));
        Kernel::InitUbBuffer(pipe, coefficientBuffer, Kernel::kNativeCoefficientTileElements * sizeof(float));
        Kernel::InitUbBuffer(pipe, statsBuffer, kProducerStatsElements * sizeof(float));
        auto input = inputBuffer.Get<T>();
        auto residual = residualBuffer.Get<T>();
        auto gamma = gammaBuffer.Get<Compute::RmsWeightType>();
        auto coefficients = coefficientBuffer.Get<float>();
        auto stats = statsBuffer.Get<float>();
        if constexpr (WITH_RMS0) {
            Kernel::CopyGlobalToUb(gamma, tensors.gamma0, 0U, tiling.d);
        }
        // Seed independent input and residual/output credits; all slots start writable.
        SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID3);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID4);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID5);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
        const uint32_t pair = GetBlockIdx() / Kernel::kAivPerAic;
        const uint32_t rowOffset = GetSubBlockIdx() * tiling.projectionRows;
        // Count locally produced rows across waves, independently of their global row indices.
        uint32_t ordinal = 0U;
        for (uint32_t wave = 0U; wave < tiling.mWaveCount; ++wave) {
            const uint32_t mRows = Kernel::GetWaveRows(tiling, pair, wave);
            const uint32_t count =
                mRows > rowOffset ?
                    (mRows - rowOffset < tiling.projectionRows ? mRows - rowOffset : tiling.projectionRows) :
                    0U;
            const uint64_t firstRow = static_cast<uint64_t>(wave) * tiling.rowsPerWave +
                                      static_cast<uint64_t>(pair) * tiling.mTile + rowOffset;
            const uint64_t endRow = firstRow + count;
            if (firstRow < endRow) {
                const uint32_t inputSlot = ordinal & 1U;
                const uint32_t residualSlot = ordinal % kResidualSlots;
                PrefetchNoMidStagedProducer(
                    tensors, firstRow, tiling, input[inputSlot * tiling.d], residual[residualSlot * tiling.k],
                    coefficients[inputSlot * kProducerCoefficientSlotStride], inputSlot == 0U ? EVENT_ID2 : EVENT_ID3,
                    residualSlot == 0U ? EVENT_ID4 :
                    residualSlot == 1U ? EVENT_ID5 :
                                         EVENT_ID1);
            }
            for (uint64_t row = firstRow; row < endRow; ++row, ++ordinal) {
                const uint32_t inputSlot = ordinal & 1U;
                const uint32_t residualSlot = ordinal % kResidualSlots;
                const event_t inputEvent = inputSlot == 0U ? EVENT_ID2 : EVENT_ID3;
                const event_t residualEvent = residualSlot == 0U ? EVENT_ID4 :
                                              residualSlot == 1U ? EVENT_ID5 :
                                                                   EVENT_ID1;
                WaitFlag<HardEvent::MTE2_V>(residualEvent);
                const uint32_t nextInputSlot = inputSlot ^ 1U;
                if (row + 1U < endRow) {
                    const uint32_t nextResidualSlot = (ordinal + 1U) % kResidualSlots;
                    PrefetchNoMidStagedProducer(tensors, row + 1U, tiling, input[nextInputSlot * tiling.d],
                                                residual[nextResidualSlot * tiling.k],
                                                coefficients[nextInputSlot * kProducerCoefficientSlotStride],
                                                nextInputSlot == 0U ? EVENT_ID2 : EVENT_ID3,
                                                nextResidualSlot == 0U ? EVENT_ID4 :
                                                nextResidualSlot == 1U ? EVENT_ID5 :
                                                                         EVENT_ID1);
                }
                ComputeNoMidProducerRow<T, WITH_RMS0>(input[inputSlot * tiling.d], residual[residualSlot * tiling.k],
                                                      gamma, coefficients[inputSlot * kProducerCoefficientSlotStride],
                                                      stats, tiling);
                // Input and coefficients are no longer read; their next load need not wait for MTE3.
                SetFlag<HardEvent::V_MTE2>(inputEvent);
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                DataCopyExtParams copy{1U, static_cast<uint32_t>(tiling.k * sizeof(T)), 0U, 0U, 0U};
                DataCopyPad(tensors.x2Out[row * tiling.k], residual[residualSlot * tiling.k], copy);
                SetFlag<HardEvent::MTE3_MTE2>(residualEvent);
            }
        }
        // Consume final or unused initial credits before the next phase reuses these event IDs.
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID4);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID5);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    }
}

} // namespace MegaMhc::Schedule

#endif // OPS_TRANSFORMER_MHC_MEGA_MHC_PRODUCER_H
