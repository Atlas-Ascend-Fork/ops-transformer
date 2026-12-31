/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef OPS_TRANSFORMER_MHC_MEGA_MHC_RESIDENT_PRODUCER_H
#define OPS_TRANSFORMER_MHC_MEGA_MHC_RESIDENT_PRODUCER_H

#include "../compute/mega_mhc_post.h"
#include "../compute/mega_mhc_pre.h"
#include "../compute/rms_norm_common.h"
#include "../compute/rms_norm_0_mhc_post.h"
#include "../mega_mhc_common.h"

namespace MegaMhc::Schedule::ProducerResidentExternalMix {
using namespace AscendC;

// WITH_RMS0=false bypasses the RMS0 stage in every producer; Post then consumes hOut directly.
constexpr uint32_t kResidentMixOffset = 32U;
constexpr uint32_t kProducerCoefficientPlaneOffset = 64U;
constexpr uint32_t kProducerCoefficientSlotStride = 128U;
constexpr uint32_t kProducerCoefficientBufferElements = 128U;
constexpr uint32_t kProducerInputSlots = 2U;
constexpr uint32_t kProducerDoubleResidualSlots = 2U;
constexpr uint32_t kProducerResidualSlots = 3U;
constexpr uint32_t kProducerStatsElements = 2U;
constexpr uint32_t kProducerWaveReadyEventBase = 6U;

/** Prefetch no_mid inputs with independent input and aliased residual/output slot credits. */
template <typename T>
__aicore__ inline void PrefetchNoMidStagedProducer(Kernel::Tensors<T>& tensors, uint64_t row,
                                                   const MegaMhcTilingData& tiling, const LocalTensor<T>& hOut,
                                                   const LocalTensor<T>& residual,
                                                   const LocalTensor<float>& coefficients, event_t inputEvent,
                                                   event_t residualEvent)
{
    WaitFlag<HardEvent::MTE3_MTE2>(residualEvent);
    Kernel::EnqueueGlobalToUb(residual, tensors.residual, row * tiling.k, tiling.k);
    WaitFlag<HardEvent::MTE3_MTE2>(inputEvent);
    Kernel::EnqueueGlobalToUb(hOut, tensors.hOut, row * tiling.d, tiling.d);
    Kernel::EnqueueGlobalToUb(coefficients, tensors.hPost, row * Kernel::kHeadCount, Kernel::kHeadCount);
    Kernel::EnqueueGlobalToUb(coefficients[kResidentMixOffset], tensors.shiftedPrevMix, row * Kernel::kHeadCount,
                              Kernel::kHeadCount);
    Kernel::EnqueueGlobalToUb(coefficients[kProducerCoefficientPlaneOffset], tensors.hRes,
                              row * Kernel::kHeadMatrixElements, Kernel::kHeadMatrixElements);
    SetFlag<HardEvent::MTE2_V>(residualEvent);
}

/** Compute original rounded Post, HIn and RMS1 using only the current resident slots. */
template <typename T, bool WITH_RMS0>
__aicore__ inline void ComputeNoMidProducerRow(LocalTensor<T> input, LocalTensor<T> residual,
                                               LocalTensor<Compute::RmsWeightType> gamma,
                                               LocalTensor<float> coefficients, LocalTensor<float> stats,
                                               const MegaMhcTilingData& tiling)
{
    Compute::ComputeRmsNorm0PostRow<T, false, false, WITH_RMS0>(
        reinterpret_cast<__ubuf__ T*>(input.GetPhyAddr()),
        reinterpret_cast<__ubuf__ Compute::RmsWeightType*>(gamma.GetPhyAddr()), tiling.normEps,
        reinterpret_cast<__ubuf__ T*>(residual.GetPhyAddr()),
        reinterpret_cast<__ubuf__ float*>(coefficients.GetPhyAddr()),
        reinterpret_cast<__ubuf__ float*>(coefficients[kProducerCoefficientPlaneOffset].GetPhyAddr()),
        reinterpret_cast<__ubuf__ T*>(residual.GetPhyAddr()), tiling.d,
        reinterpret_cast<__ubuf__ float*>(stats.GetPhyAddr()));
    auto statsPtr = reinterpret_cast<__ubuf__ float*>(stats.GetPhyAddr());
    Compute::ComputeHInTile<T>(reinterpret_cast<__ubuf__ float*>(coefficients[kResidentMixOffset].GetPhyAddr()),
                               reinterpret_cast<__ubuf__ T*>(residual.GetPhyAddr()), tiling.d, 0U, tiling.d,
                               reinterpret_cast<__ubuf__ T*>(input.GetPhyAddr()), statsPtr);
    Compute::ComputeRmsNormFromSquares<T>(reinterpret_cast<__ubuf__ T*>(input.GetPhyAddr()),
                                          reinterpret_cast<__ubuf__ Compute::RmsWeightType*>(gamma.GetPhyAddr()),
                                          tiling.d, tiling.normEps, statsPtr,
                                          reinterpret_cast<__ubuf__ T*>(input.GetPhyAddr()));
}

/** Output format does not change resident x2 reuse. The input credit also owns
 * the selected scale slot, and is returned only after every output DMA below.
 */
template <typename T>
__aicore__ inline void StoreResidentOutput(Kernel::Tensors<T>& tensors, const MegaMhcTilingData& tiling, uint64_t row,
                                           const LocalTensor<T>& normalized, uint32_t slot)
{
    if (Kernel::HasUnquantizedOutput(tiling.outputMode)) {
        DataCopyExtParams copy{1U, static_cast<uint32_t>(tiling.d * sizeof(T)), 0U, 0U, 0U};
        DataCopyPad(tensors.hInPrime[row * tiling.d], normalized, copy);
    }
    if (Kernel::HasMxFp8Output(tiling.outputMode)) {
        if (Kernel::HasUnquantizedOutput(tiling.outputMode)) {
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        }
        const uint32_t scalesPerRow =
            (tiling.d + QuantOutput::kPairElements - 1U) / QuantOutput::kPairElements * QuantOutput::kScalesPerPair;
        tensors.quantOutput.Write(normalized, tiling.d, tensors.yQuant, row * tiling.d, tensors.yScale,
                                  row * scalesPerRow, true, slot);
    }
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
    tensors.quantOutput.Init(pipe, Kernel::HasMxFp8Output(tiling.outputMode), tiling.d, tiling.d);
    auto input = inputBuffer.Get<T>();
    auto residual = residualBuffer.Get<T>();

    auto gamma = gammaBuffer.Get<Compute::RmsWeightType>();
    auto coefficients = coefficientBuffer.Get<float>();
    auto stats = statsBuffer.Get<float>();
    static_assert(!WITH_RMS0, "Resident producer requires RMS0 bypass");
    Kernel::CopyGlobalToUb(gamma, tensors.gamma1, 0U, tiling.d);
    Kernel::EnqueueGlobalToUb(input, tensors.hOut, static_cast<uint64_t>(row) * tiling.d, tiling.d);
    Kernel::EnqueueGlobalToUb(coefficients, tensors.hPost, static_cast<uint64_t>(row) * Kernel::kHeadCount,
                              Kernel::kHeadCount);
    Kernel::EnqueueGlobalToUb(coefficients[kProducerCoefficientPlaneOffset], tensors.hRes,
                              static_cast<uint64_t>(row) * Kernel::kHeadMatrixElements, Kernel::kHeadMatrixElements);
    Kernel::EnqueueGlobalToUb(coefficients[kResidentMixOffset], tensors.shiftedPrevMix,
                              static_cast<uint64_t>(row) * Kernel::kHeadCount, Kernel::kHeadCount);
    Kernel::EnqueueGlobalToUb(residual, tensors.residual, static_cast<uint64_t>(row) * tiling.k, tiling.k);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    ComputeNoMidProducerRow<T, WITH_RMS0>(input, residual, gamma, coefficients, stats, tiling);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopyExtParams copy{1U, static_cast<uint32_t>(tiling.k * sizeof(T)), 0U, 0U, 0U};
    DataCopyPad(tensors.x2Out[static_cast<uint64_t>(row) * tiling.k], residual, copy);
    StoreResidentOutput(tensors, tiling, row, input, 0U);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
}

/** Produce x2 and external-mix HIn/RMS1 for complete rows without RMS0 or Mid.
 * Two input slots and three aliased residual/output slots overlap MTE2, Vector and MTE3.
 * Post output retains its input-type rounding before GM publication; the phase barrier remains.
 */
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
        Kernel::InitUbBuffer(pipe, coefficientBuffer, Kernel::kCoefficientTileElements * sizeof(float));
        Kernel::InitUbBuffer(pipe, statsBuffer, kProducerStatsElements * sizeof(float));
        tensors.quantOutput.Init(pipe, Kernel::HasMxFp8Output(tiling.outputMode), tiling.d, tiling.d);
        auto input = inputBuffer.Get<T>();
        auto residual = residualBuffer.Get<T>();

        auto gamma = gammaBuffer.Get<Compute::RmsWeightType>();
        auto coefficients = coefficientBuffer.Get<float>();
        auto stats = statsBuffer.Get<float>();
        static_assert(!WITH_RMS0, "Resident producer requires RMS0 bypass");
        Kernel::CopyGlobalToUb(gamma, tensors.gamma1, 0U, tiling.d);
        // Input/y credits use MTE3_MTE2 2/3; both output DMA readers finish before reuse,
        // residual credits use MTE3_MTE2 4/5/6, and row readiness uses MTE2_V 4/5/6.
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID2);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID3);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID4);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID5);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID6);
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
            const event_t residualEvent = residualSlot == 0U ? EVENT_ID4 : residualSlot == 1U ? EVENT_ID5 : EVENT_ID6;
            WaitFlag<HardEvent::MTE2_V>(residualEvent);
            if (row + tiling.activeAiv < tiling.totalRows) {
                const uint32_t nextInputSlot = (iter + 1U) % kProducerInputSlots;
                const uint32_t nextResidualSlot = (iter + 1U) % kProducerResidualSlots;
                const event_t nextInputEvent = nextInputSlot == 0U ? EVENT_ID2 : EVENT_ID3;
                const event_t nextResidualEvent = nextResidualSlot == 0U ? EVENT_ID4 :
                                                  nextResidualSlot == 1U ? EVENT_ID5 :
                                                                           EVENT_ID6;
                PrefetchNoMidStagedProducer(tensors, row + tiling.activeAiv, tiling, input[nextInputSlot * tiling.d],
                                            residual[nextResidualSlot * tiling.k],
                                            coefficients[nextInputSlot * kProducerCoefficientSlotStride],
                                            nextInputEvent, nextResidualEvent);
            }
            ComputeNoMidProducerRow<T, WITH_RMS0>(input[inputSlot * tiling.d], residual[residualSlot * tiling.k], gamma,
                                                  coefficients[inputSlot * kProducerCoefficientSlotStride], stats,
                                                  tiling);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopyExtParams copy{1U, static_cast<uint32_t>(tiling.k * sizeof(T)), 0U, 0U, 0U};
            DataCopyPad(tensors.x2Out[row * tiling.k], residual[residualSlot * tiling.k], copy);
            StoreResidentOutput(tensors, tiling, row, input[inputSlot * tiling.d], inputSlot);
            SetFlag<HardEvent::MTE3_MTE2>(inputEvent);
            SetFlag<HardEvent::MTE3_MTE2>(residualEvent);
        }
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID2);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID3);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID4);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID5);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID6);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID6);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID6);
    }
}

/** Stateful row producer used only by the outer projection schedule.
 * Original Post/HIn/RMS1 arithmetic stays in shared RegBase functions; input aliases y.
 * Producer buffers coexist with projection buffers; host owns row counts and tick spacing.
 */
template <typename T, bool WITH_RMS0>
class WavePostProducer {
public:
    /** Allocate the host-budgeted two input slots and bind one host-planned AIV M group. */
    __aicore__ inline void Init(Kernel::Tensors<T>& tensors, const MegaMhcTilingData& tiling, TPipe* pipe)
    {
        tensors_ = &tensors;
        tiling_ = &tiling;
        Kernel::InitUbBuffer(pipe, inputBuffer_, kProducerInputSlots * tiling.d * sizeof(T));
        Kernel::InitUbBuffer(pipe, residualBuffer_, kProducerDoubleResidualSlots * tiling.k * sizeof(T));
        Kernel::InitUbBuffer(pipe, gammaBuffer_, tiling.d * sizeof(float));
        Kernel::InitUbBuffer(pipe, coefficientsBuffer_, Kernel::kCoefficientTileElements * sizeof(float));
        Kernel::InitUbBuffer(pipe, statsBuffer_, kProducerStatsElements * sizeof(float));
        tensors.quantOutput.Init(pipe, Kernel::HasMxFp8Output(tiling.outputMode), tiling.d, tiling.d);
        input_ = inputBuffer_.template Get<T>();
        residual_ = residualBuffer_.template Get<T>();
        gamma_ = gammaBuffer_.template Get<Compute::RmsWeightType>();
        coefficients_ = coefficientsBuffer_.template Get<float>();
        stats_ = statsBuffer_.template Get<float>();
        static_assert(!WITH_RMS0, "Resident producer requires RMS0 bypass");
        Kernel::CopyGlobalToUb(gamma_, tensors.gamma1, 0U, tiling.d);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID4);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID5);
    }

    /** Begin a producer batch: full members own R rows; Host supplies the final member count and tail.
     * Empty tail members skip data access but still publish completion and participate in group synchronization.
     */
    __aicore__ inline void Begin(uint32_t wave)
    {
        const auto& t = *tiling_;
        row_ = static_cast<uint64_t>(wave) * t.rowsPerWave +
               static_cast<uint64_t>(GetBlockIdx() / t.waveGroupSize) * t.mTile +
               (GetBlockIdx() % t.waveGroupSize) * t.waveProducerRows;
        produced_ = 0U;
        slot_ = 0U;
        nextTick_ = 1U;
        const uint32_t member = GetBlockIdx();
        rows_ = wave + 1U != t.mWaveCount || member < t.lastWaveFullProducers ?
                    t.waveProducerRows :
                    (member == t.lastWaveFullProducers ? t.lastWaveProducerTailRows : 0U);
        if (rows_ != 0U) {
            Prefetch(row_, 0U);
        }
    }

    /** Prefetch hOut, residual and coefficients for one row into a free input slot. */
    __aicore__ inline void Prefetch(uint64_t row, uint32_t slot)
    {
        const auto& t = *tiling_;
        const event_t event = slot == 0U ? EVENT_ID4 : EVENT_ID5;
        WaitFlag<HardEvent::MTE3_MTE2>(event);
        Kernel::EnqueueGlobalToUb(input_[slot * t.d], tensors_->hOut, row * t.d, t.d);
        Kernel::EnqueueGlobalToUb(residual_[slot * t.k], tensors_->residual, row * t.k, t.k);
        Kernel::EnqueueGlobalToUb(coefficients_[slot * kProducerCoefficientSlotStride], tensors_->hPost,
                                  row * Kernel::kHeadCount, Kernel::kHeadCount);
        Kernel::EnqueueGlobalToUb(coefficients_[slot * kProducerCoefficientSlotStride + kResidentMixOffset],
                                  tensors_->shiftedPrevMix, row * Kernel::kHeadCount, Kernel::kHeadCount);
        Kernel::EnqueueGlobalToUb(
            coefficients_[slot * kProducerCoefficientSlotStride + kProducerCoefficientPlaneOffset], tensors_->hRes,
            row * Kernel::kHeadMatrixElements, Kernel::kHeadMatrixElements);
        SetFlag<HardEvent::MTE2_V>(event);
    }

    /** Compute Post, external-mix HIn/RMS1 and enqueue x2/y; slot reuse waits for both stores. */
    __aicore__ inline void ProduceOne()
    {
        const auto& t = *tiling_;
        const event_t event = slot_ == 0U ? EVENT_ID4 : EVENT_ID5;
        WaitFlag<HardEvent::MTE2_V>(event);
        const uint32_t next = slot_ ^ 1U;
        if (produced_ + 1U < rows_) {
            Prefetch(row_ + 1U, next);
        }
        ComputeNoMidProducerRow<T, WITH_RMS0>(input_[slot_ * t.d], residual_[slot_ * t.k], gamma_,
                                              coefficients_[slot_ * kProducerCoefficientSlotStride], stats_, t);
        // All four sources for each column are read before stores in the shared Post VF.
        // Return input-slot credit only after MTE3 finishes reading this aliased output.
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopyExtParams copy{1U, static_cast<uint32_t>(t.k * sizeof(T)), 0U, 0U, 0U};
        DataCopyPad(tensors_->x2Out[row_ * t.k], residual_[slot_ * t.k], copy);
        StoreResidentOutput(*tensors_, t, row_, input_[slot_ * t.d], slot_);
        SetFlag<HardEvent::MTE3_MTE2>(event);
        slot_ = next;
        ++row_;
        ++produced_;
    }

    /** Fill the prologue batch completely before the first projection tile can read it. */
    __aicore__ inline void Fill()
    {
        while (produced_ < rows_) {
            ProduceOne();
        }
    }

    /** Interleave a host-sized next-wave row batch after a tile is published to Cube.
     * The spacing is host planned; no tiling search or arithmetic VF branching occurs here.
     */
    __aicore__ inline void Tick(uint32_t tile)
    {
        if (tile >= nextTick_ && produced_ < rows_) {
            for (uint32_t row = 0U; row < tiling_->waveProducerRowsPerTick && produced_ < rows_; ++row) {
                ProduceOne();
            }
            nextTick_ += tiling_->waveProducerTileStride;
        }
    }

    /** Publish completed Post stores, then wait for all active AIV producers before reloading rows.
     * Alternating mode-0 notifications order each wave MTE3 store before projection MTE2 loads.
     */
    __aicore__ inline void WaitReady(uint32_t wave)
    {
        // Alternating hardware notifications; every AIV participates, including empty tail members.
        // MTE3 publishes completed Post stores; MTE2 gates all subsequent projection loads.
        const uint16_t ready = kProducerWaveReadyEventBase + (wave & 1U);
        CrossCoreSetFlag<0, PIPE_MTE3>(ready);
        CrossCoreWaitFlag<0, PIPE_MTE2>(ready);
    }

    /** Consume both input-slot credits after the final producer batch to close event lifetimes. */
    __aicore__ inline void End()
    {
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID4);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID5);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID6);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID6);
    }

private:
    Kernel::Tensors<T>* tensors_;
    const MegaMhcTilingData* tiling_;
    TBuf<TPosition::VECCALC> inputBuffer_, residualBuffer_;
    TBuf<TPosition::VECCALC> gammaBuffer_, coefficientsBuffer_, statsBuffer_;
    LocalTensor<T> input_, residual_;
    LocalTensor<Compute::RmsWeightType> gamma_;
    LocalTensor<float> coefficients_, stats_;
    uint64_t row_;
    uint32_t produced_, slot_, nextTick_, rows_;
};

/** Prefetch two input slots independently of the three aliased residual/output slots.
 * BS retains full K. Each AIV produces the rows owned by its paired Cube, unlike MK cyclic ownership.
 */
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
        Kernel::InitUbBuffer(pipe, coefficientBuffer, Kernel::kCoefficientTileElements * sizeof(float));
        Kernel::InitUbBuffer(pipe, statsBuffer, kProducerStatsElements * sizeof(float));
        tensors.quantOutput.Init(pipe, Kernel::HasMxFp8Output(tiling.outputMode), tiling.d, tiling.d);
        auto input = inputBuffer.Get<T>();
        auto residual = residualBuffer.Get<T>();

        auto gamma = gammaBuffer.Get<Compute::RmsWeightType>();
        auto coefficients = coefficientBuffer.Get<float>();
        auto stats = statsBuffer.Get<float>();
        static_assert(!WITH_RMS0, "Resident producer requires RMS0 bypass");
        Kernel::CopyGlobalToUb(gamma, tensors.gamma1, 0U, tiling.d);
        // Seed independent input and residual/output credits; all slots start writable.
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID2);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID3);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID4);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID5);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID6);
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
                                         EVENT_ID6);
            }
            for (uint64_t row = firstRow; row < endRow; ++row, ++ordinal) {
                const uint32_t inputSlot = ordinal & 1U;
                const uint32_t residualSlot = ordinal % kResidualSlots;
                const event_t inputEvent = inputSlot == 0U ? EVENT_ID2 : EVENT_ID3;
                const event_t residualEvent = residualSlot == 0U ? EVENT_ID4 :
                                              residualSlot == 1U ? EVENT_ID5 :
                                                                   EVENT_ID6;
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
                                                                         EVENT_ID6);
                }
                ComputeNoMidProducerRow<T, WITH_RMS0>(input[inputSlot * tiling.d], residual[residualSlot * tiling.k],
                                                      gamma, coefficients[inputSlot * kProducerCoefficientSlotStride],
                                                      stats, tiling);
                // The current input now stores y; release it only after both output DMA reads.
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                DataCopyExtParams copy{1U, static_cast<uint32_t>(tiling.k * sizeof(T)), 0U, 0U, 0U};
                DataCopyPad(tensors.x2Out[row * tiling.k], residual[residualSlot * tiling.k], copy);
                StoreResidentOutput(tensors, tiling, row, input[inputSlot * tiling.d], inputSlot);
                SetFlag<HardEvent::MTE3_MTE2>(inputEvent);
                SetFlag<HardEvent::MTE3_MTE2>(residualEvent);
            }
        }
        // Consume final or unused initial credits before the next phase reuses these event IDs.
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID2);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID3);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID4);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID5);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID6);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID6);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID6);
    }
}

} // namespace MegaMhc::Schedule::ProducerResidentExternalMix

#endif // OPS_TRANSFORMER_MHC_MEGA_MHC_RESIDENT_PRODUCER_H
