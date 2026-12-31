/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef OPS_TRANSFORMER_MHC_MEGA_MHC_EPILOGUE_H
#define OPS_TRANSFORMER_MHC_MEGA_MHC_EPILOGUE_H

#include "compute/mega_mhc_pre.h"
#include "compute/rms_norm_common.h"
#include "mega_mhc_common.h"

namespace MegaMhc::Schedule {
using namespace AscendC;

constexpr uint64_t kMaxDmaGapBytes = 0xFFFFFFFFULL;
constexpr uint32_t kNzRowAlignment = 8U;
constexpr uint32_t kPackedHResPlaneOffset = 8U;
constexpr uint32_t kRmsGridElements = 8U;
constexpr uint32_t kNzRowRounding = 7U;
constexpr uint32_t kPartialBufferGuardElements = 64U;
constexpr uint32_t kAlphaElements = 3U;
constexpr uint32_t kAlphaBufferElements = 4U;
constexpr uint32_t kBiasBufferElements = 32U;
constexpr uint32_t kEpilogueStatsElements = 4U;
constexpr uint32_t kEpiloguePrefetchFull = 2U;
constexpr uint32_t kEpilogueRmsInverseIndex = 1U;
constexpr uint32_t kEpilogueRmsCarryIndex = 2U;

// The caller's reduction DMA fence also covers the external Pre input.
constexpr event_t kCurrentPreOutputEvent = EVENT_ID2;

/** Prefetch shifted coefficients separately. Drain current Pre stores before reusing their plane or releasing UB. */
class PreMixStorage {
public:
    __aicore__ inline void Init(TPipe* pipe, const MegaMhcTilingData& tiling, bool enabled,
                                event_t outputEvent = kCurrentPreOutputEvent)
    {
        enabled_ = enabled;
        outputEvent_ = outputEvent;
        outputPending_ = false;
        if (enabled_) {
            Kernel::InitUbBuffer(pipe, shiftedBuffer_, tiling.reduceRowsAligned * Kernel::kHeadCount * sizeof(float));
            shifted_ = shiftedBuffer_.template Get<float>();
        }
    }

    /** V_MTE2 protects external coefficients until all Vector readers from the previous batch finish. */
    template <typename T>
    __aicore__ inline void Prefetch(Kernel::Tensors<T>& tensors, uint64_t row, uint32_t rows)
    {
        if (enabled_) {
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            Kernel::EnqueueGlobalToUb(shifted_, tensors.shiftedPrevMix, row * Kernel::kHeadCount,
                                      rows * Kernel::kHeadCount);
        }
    }

    /** The current pre plane may be regenerated only after its previous MTE3 reader completes. */
    __aicore__ inline void BeforeOverwrite()
    {
        if (outputPending_) {
            WaitFlag<HardEvent::MTE3_V>(outputEvent_);
            outputPending_ = false;
        }
    }

    template <typename T>
    __aicore__ inline void StoreCurrent(Kernel::Tensors<T>& tensors, uint64_t row, uint32_t rows,
                                        const LocalTensor<float>& current, bool asyncCoefficients = false)
    {
        if (enabled_) {
            // The batch's V_MTE3 fence already covers Pre. Its single completion covers all three planes.
            if (asyncCoefficients && outputEvent_ == EVENT_ID3) {
                Kernel::EnqueueUbToGlobal(tensors.hPreNew, row * Kernel::kHeadCount, current,
                                          rows * Kernel::kHeadCount);
                return;
            }
            SetFlag<HardEvent::V_MTE3>(outputEvent_);
            WaitFlag<HardEvent::V_MTE3>(outputEvent_);
            DataCopyExtParams copy{1U, static_cast<uint32_t>(rows * Kernel::kHeadCount * sizeof(float)), 0U, 0U, 0U};
            DataCopyPad(tensors.hPreNew[row * Kernel::kHeadCount], current, copy);
            SetFlag<HardEvent::MTE3_V>(outputEvent_);
            outputPending_ = true;
        }
    }

    __aicore__ inline const LocalTensor<float>& Select(const LocalTensor<float>& current) const
    {
        return enabled_ ? shifted_ : current;
    }

    __aicore__ inline void End()
    {
        BeforeOverwrite();
    }

private:
    TBuf<TPosition::VECCALC> shiftedBuffer_;
    LocalTensor<float> shifted_;
    event_t outputEvent_ = kCurrentPreOutputEvent;
    bool enabled_ = false;
    bool outputPending_ = false;
};

/** Projection partials use [group, planned rows, stride]. */
__aicore__ inline void EnqueuePrePartialGroups(const GlobalTensor<float>& source, const MegaMhcTilingData& tiling,
                                               uint64_t baseRow, uint64_t strideRows, uint32_t rows,
                                               const LocalTensor<float>& partialBuffer)
{
    const uint64_t gap = static_cast<uint64_t>(strideRows - rows) * tiling.nzN * sizeof(float);
    if (gap <= kMaxDmaGapBytes) {
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        DataCopyExtParams copyParams{
            static_cast<uint16_t>(tiling.partialGroupCount), static_cast<uint32_t>(rows * tiling.nzN * sizeof(float)),
            static_cast<uint32_t>(gap), (tiling.reduceRows - rows) * tiling.nzN / kNzRowAlignment, 0};
        DataCopyPadExtParams<float> padParams{false, 0, 0, 0};
        DataCopyPad(partialBuffer, source[baseRow * tiling.nzN], copyParams, padParams);
    } else {
        for (uint32_t group = 0; group < tiling.partialGroupCount; ++group) {
            Kernel::CopyGlobalToUb<float>(partialBuffer[group * tiling.reduceRows * tiling.nzN], source,
                                          (static_cast<uint64_t>(group) * strideRows + baseRow) * tiling.nzN,
                                          rows * tiling.nzN);
        }
    }
}

/** The caller signals MTE2 readiness for all RMS shards. */
__aicore__ inline void EnqueueRmsPartialGroups(const GlobalTensor<float>& source, const MegaMhcTilingData& tiling,
                                               uint64_t baseRow, uint64_t strideRows, uint32_t rows, uint32_t shards,
                                               const LocalTensor<float>& rms)
{
    const uint64_t gap = static_cast<uint64_t>(strideRows - rows) * sizeof(float);
    if (gap <= kMaxDmaGapBytes) {
        // One DMA covers all K shards; destination rows retain the host-planned aligned stride.
        const uint32_t paddedRows = (rows + kNzRowRounding) / kNzRowAlignment * kNzRowAlignment;
        DataCopyExtParams params{static_cast<uint16_t>(shards), static_cast<uint32_t>(rows * sizeof(float)),
                                 static_cast<uint32_t>(gap), (tiling.reduceRowsAligned - paddedRows) / kNzRowAlignment,
                                 0U};
        DataCopyPadExtParams<float> padding{true, 0U, static_cast<uint8_t>(paddedRows - rows), 0.0f};
        DataCopyPad(rms, source[baseRow], params, padding);
    } else {
        for (uint32_t shard = 0; shard < shards; ++shard) {
            Kernel::CopyGlobalToUb<float>(rms[shard * tiling.reduceRowsAligned], source,
                                          static_cast<uint64_t>(shard) * strideRows + baseRow, rows);
        }
    }
}

/** Enqueue the two disjoint gate planes under the caller's MTE3 credit. */
template <typename T>
__aicore__ inline void EnqueuePostResCoefficients(Kernel::Tensors<T>& tensors, const MegaMhcTilingData& tiling,
                                                  uint64_t row, uint32_t rows, const LocalTensor<float>& coefficients)
{
    DataCopyExtParams postParams{1U, static_cast<uint32_t>(rows * Kernel::kHeadCount * sizeof(float)), 0U, 0U, 0U};
    DataCopyExtParams resParams{1U, static_cast<uint32_t>(rows * Kernel::kHeadMatrixElements * sizeof(float)), 0U, 0U,
                                0U};
    DataCopyPad(tensors.hPostNew[row * Kernel::kHeadCount], coefficients[tiling.reduceRowsAligned * Kernel::kHeadCount],
                postParams);
    DataCopyPad(tensors.hResNew[row * Kernel::kHeadMatrixElements],
                coefficients[tiling.reduceRowsAligned * kPackedHResPlaneOffset], resParams);
}

struct NoReadoutPrefetch {
    __aicore__ inline void operator()() const {}
};

/** Publish the current gates before consuming the selected Pre plane. */
template <bool ASYNC_COEFFICIENTS, typename T, typename Prefetch = NoReadoutPrefetch>
__aicore__ inline void ComputeAndStoreEpilogueGates(Kernel::Tensors<T>& tensors, const MegaMhcTilingData& tiling,
                                                    uint64_t row, uint32_t rows, uint32_t columns,
                                                    const LocalTensor<float>& partial,
                                                    const LocalTensor<float>& coefficients,
                                                    const LocalTensor<float>& alpha, const LocalTensor<float>& bias,
                                                    PreMixStorage& preMix, Prefetch prefetch = {})
{
    preMix.BeforeOverwrite();
    Compute::ComputeGateRows(
        reinterpret_cast<__ubuf__ float*>(partial.GetPhyAddr()), reinterpret_cast<__ubuf__ float*>(alpha.GetPhyAddr()),
        reinterpret_cast<__ubuf__ float*>(bias.GetPhyAddr()), tiling.hcEps, tiling.hcPostScale, rows, columns,
        tiling.reduceRowsAligned, reinterpret_cast<__ubuf__ float*>(coefficients.GetPhyAddr()));
    prefetch();
    auto* res = reinterpret_cast<__ubuf__ float*>(coefficients.GetPhyAddr()) +
                tiling.reduceRowsAligned * kPackedHResPlaneOffset;
    Compute::ComputeSinkhorn4x4Rows(res, rows, tiling.sinkhornEps, tiling.numSinkhornIters);
    if constexpr (ASYNC_COEFFICIENTS) {
        SetFlag<HardEvent::V_MTE3>(EVENT_ID3);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID3);
        EnqueuePostResCoefficients(tensors, tiling, row, rows, coefficients);
    } else {
        Kernel::CopyUbToGlobal<float>(tensors.hPostNew, row * Kernel::kHeadCount,
                                      coefficients[tiling.reduceRowsAligned * Kernel::kHeadCount],
                                      rows * Kernel::kHeadCount);
        Kernel::CopyUbToGlobal<float>(tensors.hResNew, row * Kernel::kHeadMatrixElements,
                                      coefficients[tiling.reduceRowsAligned * kPackedHResPlaneOffset],
                                      rows * Kernel::kHeadMatrixElements);
    }
    preMix.StoreCurrent(tensors, row, rows, coefficients, ASYNC_COEFFICIENTS);
    if constexpr (ASYNC_COEFFICIENTS) {
        SetFlag<HardEvent::MTE3_V>(EVENT_ID3);
    }
}

template <typename T>
__aicore__ inline void EnqueueEpilogueReductionInputs(Kernel::Tensors<T>& tensors, const MegaMhcTilingData& tiling,
                                                      uint64_t row, uint32_t rows, const LocalTensor<float>& partial,
                                                      const LocalTensor<float>& rms, PreMixStorage& preMix)
{
    const bool blocked = tiling.compactPartials == 2U;
    const uint64_t strideRows = blocked ? 32U : tiling.totalRows;
    const uint64_t baseRow = blocked ? ((row / 32U) * tiling.kGrid * 32U + row % 32U) : row;
    preMix.Prefetch(tensors, row, rows);
    EnqueuePrePartialGroups(tensors.partialMm, tiling, baseRow, strideRows, rows, partial);
    EnqueueRmsPartialGroups(tensors.partialRms, tiling, baseRow, strideRows, rows, tiling.kGrid, rms);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
}

template <typename T, bool ASYNC_COEFFICIENTS = false, bool KEEP_ORDER = false, typename Prefetch = NoReadoutPrefetch>
__aicore__ inline void PrepareEpilogueRows(Kernel::Tensors<T>& tensors, const MegaMhcTilingData& tiling, uint64_t row,
                                           uint32_t rows, const LocalTensor<float>& partial,
                                           const LocalTensor<float>& rms, const LocalTensor<float>& coefficients,
                                           const LocalTensor<float>& alpha, const LocalTensor<float>& bias,
                                           PreMixStorage& preMix, bool reductionInputsQueued = false,
                                           Prefetch prefetch = {})
{
    if (!reductionInputsQueued) {
        EnqueueEpilogueReductionInputs<T>(tensors, tiling, row, rows, partial, rms, preMix);
    }
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Compute::NormalizeProjectionRows<KEEP_ORDER>(
        reinterpret_cast<__ubuf__ float*>(partial.GetPhyAddr()), reinterpret_cast<__ubuf__ float*>(rms.GetPhyAddr()),
        rows, tiling.nzN, tiling.reduceRows * tiling.nzN, tiling.partialGroupCount, tiling.reduceRowsAligned,
        tiling.kGrid, tiling.k, tiling.mhcPreNormEps);
    ComputeAndStoreEpilogueGates<ASYNC_COEFFICIENTS>(tensors, tiling, row, rows, tiling.nzN, partial, coefficients,
                                                     alpha, bias, preMix, prefetch);
}

__aicore__ inline uint32_t PartialBufferBytes(const MegaMhcTilingData& t)
{
    return (t.partialGroupCount * t.reduceRows * t.nzN + kPartialBufferGuardElements) * sizeof(float);
}

// The caller may prefetch between mixing and RMS1. The rounded result can alias head zero.
template <typename T>
__aicore__ inline void MixReadoutRow(const LocalTensor<float>& coefficients, uint32_t row, const LocalTensor<T>& input,
                                     const LocalTensor<T>& output, uint32_t d, __ubuf__ float* squares)
{
    auto* pre = reinterpret_cast<__ubuf__ float*>(coefficients.GetPhyAddr()) + row * Kernel::kHeadCount;
    Compute::ComputeHInTile<T>(pre, reinterpret_cast<__ubuf__ T*>(input.GetPhyAddr()), d, 0U, d,
                               reinterpret_cast<__ubuf__ T*>(output.GetPhyAddr()), squares);
}

/** Prefetch a contiguous row batch into one input bank; output completion has a separate credit. */
template <typename T>
__aicore__ inline void PrefetchQuantEpilogueRows(Kernel::Tensors<T>& tensors, const MegaMhcTilingData& tiling,
                                                 uint64_t row, uint32_t rows, const LocalTensor<T>& input,
                                                 event_t event)
{
    WaitFlag<HardEvent::V_MTE2>(event);
    DataCopyExtParams copy{1U, static_cast<uint32_t>(rows * tiling.k * sizeof(T)), 0U, 0U, 0U};
    DataCopyPadExtParams<T> padding{false, 0U, 0U, 0};
    DataCopyPad(input, tensors.x2Out[row * tiling.k], copy, padding);
    SetFlag<HardEvent::MTE2_V>(event);
}

/** Output credits live across reduction batches. Input/partial buffers retire independently.
 * Slot selection is continuous even when a reduction batch has an odd row count.
 */
class EpilogueOutputSlots {
public:
    __aicore__ inline void Begin(bool hfBatch = false)
    {
        first_ = hfBatch ? EVENT_ID6 : EVENT_ID4;
        second_ = hfBatch ? EVENT_ID7 : EVENT_ID5;
        slot_ = 0U;
        SetFlag<HardEvent::MTE3_V>(first_);
        SetFlag<HardEvent::MTE3_V>(second_);
    }

    __aicore__ inline uint32_t Slot() const
    {
        return slot_;
    }
    __aicore__ inline event_t Event() const
    {
        return slot_ == 0U ? first_ : second_;
    }
    __aicore__ inline void Publish()
    {
        SetFlag<HardEvent::MTE3_V>(Event());
        slot_ ^= 1U;
    }
    __aicore__ inline void End()
    {
        WaitFlag<HardEvent::MTE3_V>(first_);
        WaitFlag<HardEvent::MTE3_V>(second_);
    }

private:
    event_t first_, second_;
    uint32_t slot_;
};

/** HIn and RMS1 each loop over rows inside one VF; the three quant VFs traverse the complete batch.
 * One B16 compute bank plus two FP8 banks use the original two B16 allocations.
 * Input retires after HIn; only quantization waits for the FP8/scale slot credit.
 */
template <typename T>
__aicore__ inline void FinalizeQuantEpilogueBatches(Kernel::Tensors<T>& tensors, const MegaMhcTilingData& tiling,
                                                    uint64_t start, uint32_t rows, const LocalTensor<T>& x2,
                                                    const LocalTensor<T>& hIn, const LocalTensor<T>& hInPrime,
                                                    const LocalTensor<Compute::RmsWeightType>& gamma,
                                                    const LocalTensor<float>& partial,
                                                    const LocalTensor<float>& coefficients,
                                                    const LocalTensor<float>& statsBuffer, EpilogueOutputSlots& outputs)
{
    const uint32_t batch = tiling.quantBatchRows;
    const auto alternate = partial.template ReinterpretCast<T>();
    auto stats = reinterpret_cast<__ubuf__ float*>(statsBuffer.GetPhyAddr());
    SetFlag<HardEvent::V_MTE2>(EVENT_ID4);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID5);
    PrefetchQuantEpilogueRows(tensors, tiling, start, rows < batch ? rows : batch, x2, EVENT_ID4);
    for (uint32_t done = 0U; done < rows; done += batch) {
        const uint32_t slot = (done / batch) & 1U;
        const event_t event = slot == 0U ? EVENT_ID4 : EVENT_ID5;
        const event_t nextEvent = slot == 0U ? EVENT_ID5 : EVENT_ID4;
        const auto input = slot == 0U ? x2 : alternate;
        const auto next = slot == 0U ? alternate : x2;
        const auto output = hIn;
        const uint32_t outputSlot = outputs.Slot();
        const auto quant = hInPrime.template ReinterpretCast<uint8_t>()[outputSlot * batch * tiling.d];
        const uint32_t count = rows - done < batch ? rows - done : batch;
        WaitFlag<HardEvent::MTE2_V>(event);
        if (done + batch < rows) {
            const uint32_t nextCount = rows - done - batch < batch ? rows - done - batch : batch;
            PrefetchQuantEpilogueRows(tensors, tiling, start + done + batch, nextCount, next, nextEvent);
        }
        Compute::ComputeHInTile<T>(
            reinterpret_cast<__ubuf__ float*>(coefficients.GetPhyAddr()) + done * Kernel::kHeadCount,
            reinterpret_cast<__ubuf__ T*>(input.GetPhyAddr()), tiling.d, 0U, tiling.d,
            reinterpret_cast<__ubuf__ T*>(output.GetPhyAddr()), stats, count);
        SetFlag<HardEvent::V_MTE2>(event);
        Compute::ComputeRmsNormRowsFromSquares<T>(
            reinterpret_cast<__ubuf__ T*>(output.GetPhyAddr()),
            reinterpret_cast<__ubuf__ Compute::RmsWeightType*>(gamma.GetPhyAddr()), tiling.d, count, tiling.normEps,
            stats);
        WaitFlag<HardEvent::MTE3_V>(outputs.Event());
        Kernel::WriteSeparateQuantOutput(tensors, tiling, start + done, output, quant, count * tiling.d, outputSlot);
        outputs.Publish();
    }
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID4);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID5);
}

/** Issue one complete x2 row load into an available ping-pong slot; x2[r,n,d] stays in input dtype. */
template <typename T>
__aicore__ inline void PrefetchEpilogueRow(Kernel::Tensors<T>& tensors, const MegaMhcTilingData& tiling, uint64_t row,
                                           const LocalTensor<T>& buffer, event_t event)
{
    WaitFlag<HardEvent::V_MTE2>(event);
    DataCopyExtParams params{1, static_cast<uint32_t>(tiling.k * sizeof(T)), 0, 0, 0};
    DataCopyPadExtParams<T> padding{false, 0, 0, 0};
    DataCopyPad(buffer, tensors.x2Out[row * tiling.k], params, padding);
    SetFlag<HardEvent::MTE2_V>(event);
}

/** Finalize a selected-coefficient batch while overlapping next-row loads and previous-row output stores. */
template <typename T>
__aicore__ inline void FinalizeMhcRows(Kernel::Tensors<T>& tensors, const MegaMhcTilingData& tiling, uint64_t start,
                                       uint32_t rows, const LocalTensor<T>& x2, const LocalTensor<T>& hIn,
                                       const LocalTensor<T>& hInPrime, const LocalTensor<Compute::RmsWeightType>& gamma,
                                       const LocalTensor<float>& partial, const LocalTensor<float>& coefficients,
                                       const LocalTensor<float>& statsBuffer, EpilogueOutputSlots& outputs)
{
    if (tiling.quantBatchRows > 1U) {
        FinalizeQuantEpilogueBatches(tensors, tiling, start, rows, x2, hIn, hInPrime, gamma, partial, coefficients,
                                     statsBuffer, outputs);
        return;
    }
    const bool doubleInput = tiling.epiloguePrefetch != 0U;
    LocalTensor<T> alternate = partial.template ReinterpretCast<T>();
    SetFlag<HardEvent::V_MTE2>(EVENT_ID4);
    if (doubleInput) {
        SetFlag<HardEvent::V_MTE2>(EVENT_ID5);
    }
    PrefetchEpilogueRow(tensors, tiling, start, x2, EVENT_ID4);
    __ubuf__ float* stats = reinterpret_cast<__ubuf__ float*>(statsBuffer.GetPhyAddr());
    const bool separateQuant = tiling.reduceRows > QuantOutput::kOutputSlots && Kernel::CanSeparateQuantOutput(tiling);
    for (uint32_t row = 0; row < rows; ++row) {
        const uint32_t inputSlot = doubleInput ? row & 1U : 0U;
        const uint32_t outputSlot = outputs.Slot();
        const event_t event = inputSlot == 0U ? EVENT_ID4 : EVENT_ID5;
        const event_t outputEvent = outputs.Event();
        const event_t nextEvent = (row & 1U) == 0U ? EVENT_ID5 : EVENT_ID4;
        const LocalTensor<T> input = inputSlot == 0U ? x2 : alternate;
        const LocalTensor<T> next = (row & 1U) == 0U ? alternate : x2;
        const LocalTensor<T> output = separateQuant || outputSlot == 0U ? hIn : hInPrime;
        WaitFlag<HardEvent::MTE2_V>(event);
        if (doubleInput && row + 1U < rows) {
            PrefetchEpilogueRow(tensors, tiling, start + row + 1U, next, nextEvent);
        }
        if (!separateQuant) {
            WaitFlag<HardEvent::MTE3_V>(outputEvent);
        }
        MixReadoutRow(coefficients, row, input, output, tiling.d, stats);
        SetFlag<HardEvent::V_MTE2>(event);
        if (!doubleInput && row + 1U < rows) {
            PrefetchEpilogueRow(tensors, tiling, start + row + 1U, x2, event);
        }
        Compute::ComputeRmsNormFromSquares<T>(reinterpret_cast<__ubuf__ T*>(output.GetPhyAddr()),
                                              reinterpret_cast<__ubuf__ Compute::RmsWeightType*>(gamma.GetPhyAddr()),
                                              tiling.d, tiling.normEps, stats,
                                              reinterpret_cast<__ubuf__ T*>(output.GetPhyAddr()));
        DataCopyExtParams params{1, static_cast<uint32_t>(tiling.d * sizeof(T)), 0, 0, 0};
        if (separateQuant) {
            WaitFlag<HardEvent::MTE3_V>(outputEvent);
            auto quant = hInPrime.template ReinterpretCast<uint8_t>()[outputSlot * tiling.d];
            Kernel::WriteSeparateQuantOutput(tensors, tiling, start + row, output, quant, tiling.d, outputSlot);
        } else if (Kernel::HasMxFp8Output(tiling.outputMode)) {
            Kernel::WriteFinalOutput(tensors, tiling, start + row, 0U, output, tiling.d, true, outputSlot);
        } else {
            SetFlag<HardEvent::V_MTE3>(outputEvent);
            WaitFlag<HardEvent::V_MTE3>(outputEvent);
            DataCopyPad(tensors.hInPrime[(start + row) * tiling.d], output, params);
        }
        outputs.Publish();
    }
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID4);
    if (doubleInput) {
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID5);
    }
}

/** UB layout shared by epilogues, in host-budgeted allocation order. */
template <typename T>
struct EpilogueBuffers {
    __aicore__ inline void Init(TPipe* pipe, const MegaMhcTilingData& tiling, uint32_t inputBytes,
                                uint32_t partialBytes, uint32_t rowBatch = 1U)
    {
        Kernel::InitUbBuffer(pipe, x2Buffer, inputBytes);
        Kernel::InitUbBuffer(pipe, hInBuffer, rowBatch * tiling.d * sizeof(T));
        Kernel::InitUbBuffer(pipe, hInPrimeBuffer, rowBatch * tiling.d * sizeof(T));
        Kernel::InitUbBuffer(pipe, gamma1Buffer, tiling.d * sizeof(float));
        Kernel::InitUbBuffer(pipe, partialBuffer, partialBytes);
        Kernel::InitUbBuffer(pipe, rmsPartialBuffer, tiling.reduceRowsAligned * tiling.kGrid * sizeof(float));
        Kernel::InitUbBuffer(pipe, coefficientBuffer,
                             tiling.reduceRowsAligned * Compute::kProjectionCoefficientElements * sizeof(float));
        Kernel::InitUbBuffer(pipe, alphaBuffer, kAlphaBufferElements * sizeof(float));
        Kernel::InitUbBuffer(pipe, biasBuffer, kBiasBufferElements * sizeof(float));
        Kernel::InitUbBuffer(pipe, statsBuffer, kEpilogueStatsElements * sizeof(float));
        x2 = x2Buffer.Get<T>();
        hIn = hInBuffer.Get<T>();
        hInPrime = hInPrimeBuffer.Get<T>();
        gamma1 = gamma1Buffer.Get<Compute::RmsWeightType>();
        partial = partialBuffer.Get<float>();
        rmsPartials = rmsPartialBuffer.Get<float>();
        coefficients = coefficientBuffer.Get<float>();
        alpha = alphaBuffer.Get<float>();
        bias = biasBuffer.Get<float>();
        stats = statsBuffer.Get<float>();
    }

    /** Load the immutable RMS weight and gate coefficients with the planned handoff. */
    template <bool MERGE_PARAMETER_LOADS>
    __aicore__ inline void LoadParameters(Kernel::Tensors<T>& tensors, const MegaMhcTilingData& tiling)
    {
        if constexpr (MERGE_PARAMETER_LOADS) {
            Kernel::EnqueueGlobalToUb(gamma1, tensors.gamma1, 0U, tiling.d);
            Kernel::EnqueueGlobalToUb(alpha, tensors.alpha, 0U, kAlphaElements);
            Kernel::EnqueueGlobalToUb(bias, tensors.bias, 0U, kProjectionColumns);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        } else {
            Kernel::CopyGlobalToUb<Compute::RmsWeightType>(gamma1, tensors.gamma1, 0U, tiling.d);
            Kernel::CopyGlobalToUb<float>(alpha, tensors.alpha, 0U, kAlphaElements);
            Kernel::CopyGlobalToUb<float>(bias, tensors.bias, 0U, kProjectionColumns);
        }
    }

    LocalTensor<T> x2, hIn, hInPrime;
    LocalTensor<Compute::RmsWeightType> gamma1;
    LocalTensor<float> partial, rmsPartials, coefficients, alpha, bias, stats;

private:
    TBuf<TPosition::VECCALC> x2Buffer, hInBuffer, hInPrimeBuffer, gamma1Buffer, partialBuffer;
    TBuf<TPosition::VECCALC> rmsPartialBuffer, coefficientBuffer, alphaBuffer, biasBuffer, statsBuffer;
};

/** Assign complete final rows to AIVs after all Cube and statistic partials are globally visible. */
template <typename T, bool BS_OWNERSHIP = false, bool MERGE_PARAMETER_LOADS = false, bool ASYNC_COEFFICIENTS = false,
          bool SKIP_IDLE_AIV = false>
__aicore__ inline void RunEpilogue(Kernel::Tensors<T>& tensors, const MegaMhcTilingData& tiling, TPipe* pipe)
{
    if ASCEND_IS_AIV {
        const uint32_t aivIndex = GetBlockIdx();
        const uint64_t rowsPerAiv = tiling.totalRows / tiling.activeAiv;
        const uint32_t extraRows = tiling.totalRows % tiling.activeAiv;
        const uint64_t balancedFirst = rowsPerAiv * aivIndex + AscendC::Std::min(aivIndex, extraRows);
        const uint64_t balancedRows = rowsPerAiv + static_cast<uint64_t>(aivIndex < extraRows);
        if constexpr (SKIP_IDLE_AIV) {
            if (BS_OWNERSHIP ? static_cast<uint64_t>(aivIndex) * tiling.reduceRows >= tiling.totalRows :
                               balancedRows == 0U) {
                return;
            }
        }
        const uint32_t batch = tiling.quantBatchRows;
        uint32_t partialBytes = PartialBufferBytes(tiling);
        if ((batch > 1U || tiling.epiloguePrefetch == kEpiloguePrefetchFull) &&
            partialBytes < batch * tiling.k * sizeof(T)) {
            partialBytes = batch * tiling.k * sizeof(T);
        }
        EpilogueBuffers<T> buffers;
        buffers.Init(pipe, tiling, batch * tiling.k * sizeof(T), partialBytes, batch);
        PreMixStorage preMix;
        preMix.Init(pipe, tiling, tensors.hasShiftedPrevMix);
        tensors.quantOutput.Init(pipe, Kernel::HasMxFp8Output(tiling.outputMode), batch * tiling.dTile,
                                 batch * tiling.dTileTail);
        buffers.template LoadParameters<MERGE_PARAMETER_LOADS>(tensors, tiling);

        EpilogueOutputSlots outputs;
        outputs.Begin();
        const uint32_t waves = BS_OWNERSHIP ? tiling.mWaveCount : 1U;
        for (uint32_t wave = 0U; wave < waves; ++wave) {
            // BS retains pair ownership. Globally visible MK rows are balanced
            // before batching, so a short final batch cannot double one AIV's work.
            const uint64_t first = BS_OWNERSHIP ?
                                       static_cast<uint64_t>(wave) * tiling.rowsPerWave +
                                           static_cast<uint64_t>(aivIndex / Kernel::kAivPerAic) * tiling.mTile +
                                           static_cast<uint64_t>(GetSubBlockIdx()) * tiling.projectionRows :
                                       balancedFirst;
            const uint64_t ownedEnd = first + (BS_OWNERSHIP ? tiling.projectionRows : balancedRows);
            const uint64_t end = ownedEnd < tiling.totalRows ? ownedEnd : tiling.totalRows;
            for (uint64_t start = first; start < end; start += tiling.reduceRows) {
                const uint32_t rows =
                    end - start < tiling.reduceRows ? static_cast<uint32_t>(end - start) : tiling.reduceRows;
                PrepareEpilogueRows<T, BS_OWNERSHIP || ASYNC_COEFFICIENTS>(
                    tensors, tiling, start, rows, buffers.partial, buffers.rmsPartials, buffers.coefficients,
                    buffers.alpha, buffers.bias, preMix);
                FinalizeMhcRows<T>(tensors, tiling, start, rows, buffers.x2, buffers.hIn, buffers.hInPrime,
                                   buffers.gamma1, buffers.partial, preMix.Select(buffers.coefficients), buffers.stats,
                                   outputs);
                if constexpr (BS_OWNERSHIP || ASYNC_COEFFICIENTS) {
                    // Coefficient storage is independent of the two row-output slots.
                    WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
                }
            }
        }
        outputs.End();
        preMix.End();
    }
}

template <typename T, bool INPLACE_INPUT = false>
class WaveEpilogue {
public:
    /** Allocate the host-budgeted epilogue state before the first projection wave. */
    __aicore__ inline void Init(Kernel::Tensors<T>& tensors, const MegaMhcTilingData& sourceTiling, TPipe* pipe,
                                bool deferParamLoad = false)
    {
        plan_ = &sourceTiling;
        const auto& tiling = *plan_;
        Kernel::InitUbBuffer(pipe, x2Buffer, tiling.k * sizeof(T));
        if constexpr (!INPLACE_INPUT) {
            Kernel::InitUbBuffer(pipe, hInBuffer, tiling.d * sizeof(T));
            Kernel::InitUbBuffer(pipe, hInPrimeBuffer, tiling.d * sizeof(T));
        }
        Kernel::InitUbBuffer(pipe, gamma1Buffer, tiling.d * sizeof(float));
        if constexpr (!INPLACE_INPUT) {
            Kernel::InitUbBuffer(pipe, partialBuffer, PartialBufferBytes(tiling));
            Kernel::InitUbBuffer(pipe, rmsPartialBuffer, tiling.reduceRowsAligned * tiling.kGrid * sizeof(float));
        }
        Kernel::InitUbBuffer(pipe, coefficientBuffer,
                             tiling.reduceRowsAligned * Compute::kProjectionCoefficientElements * sizeof(float));
        Kernel::InitUbBuffer(pipe, scalarPackBuffer, kScalarPackElements * sizeof(float));
        const auto scalarPack = scalarPackBuffer.Get<float>();
        preMix_.Init(pipe, tiling, tensors.hasShiftedPrevMix, EVENT_ID3);
        tensors.quantOutput.Init(pipe, Kernel::HasMxFp8Output(tiling.outputMode), tiling.dTile, tiling.dTileTail);
        if constexpr (!INPLACE_INPUT) {
            dualX2_ = (tiling.reservedPad & kWaveEpilogueDualX2Flag) != 0U;
            if (dualX2_) {
                // Append last: all existing WaveEpilogue UB offsets remain unchanged.
                Kernel::InitUbBuffer(pipe, x2AlternateBuffer, tiling.k * sizeof(T));
                x2Alternate = x2AlternateBuffer.Get<T>();
            }
        }
        x2 = x2Buffer.Get<T>();
        if constexpr (!INPLACE_INPUT) {
            hIn = hInBuffer.Get<T>();
            hInPrime = hInPrimeBuffer.Get<T>();
        }
        gamma1 = gamma1Buffer.Get<Compute::RmsWeightType>();
        if constexpr (INPLACE_INPUT) {
            // These temporaries are consumed before the first x2 row is loaded.
            partial = x2.template ReinterpretCast<float>();
            rmsPartials = partial[PartialBufferBytes(tiling) / sizeof(float)];
        } else {
            partial = partialBuffer.Get<float>();
            rmsPartials = rmsPartialBuffer.Get<float>();
        }
        coefficients = coefficientBuffer.Get<float>();
        // DMA rounds alpha to [0,32); bias occupies [32,128), stats [160,192).
        alpha = scalarPack[kAlphaOffset];
        bias = scalarPack[kBiasOffset];
        stats = scalarPack[kStatsOffset];
        if (!deferParamLoad) {
            PrefetchParameters(tensors);
            WaitParameters();
        }
    }

    /** Prefetch immutable parameters while Cube processes the first wave. */
    __aicore__ inline void PrefetchParameters(Kernel::Tensors<T>& tensors)
    {
        Kernel::EnqueueGlobalToUb(gamma1, tensors.gamma1, 0U, plan_->d);
        Kernel::EnqueueGlobalToUb(alpha, tensors.alpha, 0U, kAlphaElements);
        Kernel::EnqueueGlobalToUb(bias, tensors.bias, 0U, kProjectionColumns);
        SetFlag<HardEvent::MTE2_V>(kParametersReadyEvent);
    }

    __aicore__ inline void WaitParameters()
    {
        WaitFlag<HardEvent::MTE2_V>(kParametersReadyEvent);
    }

    /** Bind complete rows of a globally completed wave; partials are read in host-sized batches. */
    __aicore__ inline void Begin(uint32_t wave)
    {
        const auto& t = *plan_;
        const uint32_t member = GetBlockIdx();
        first_ = static_cast<uint64_t>(wave) * t.rowsPerWave +
                 static_cast<uint64_t>(member / t.waveGroupSize) * t.mTile +
                 (member % t.waveGroupSize) * t.waveProducerRows;
        count_ = wave + 1U != t.mWaveCount || member < t.lastWaveFullProducers ?
                     t.waveProducerRows :
                     (member == t.lastWaveFullProducers ? t.lastWaveProducerTailRows : 0U);
        done_ = 0U;
        batchStart_ = 0U;
        batchRows_ = 0U;
        firstRowPrefetched_ = false;
        firstReductionQueued_ = false;
        if constexpr (INPLACE_INPUT) {
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
        } else {
            SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID4);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID5);
        }
    }

    /** The next projection panel can be built while MTE2 reads the first gate batch. */
    __aicore__ inline void EnqueueFirstReduction(Kernel::Tensors<T>& tensors)
    {
        if (count_ != 0U) {
            EnqueueEpilogueReductionInputs(tensors, *plan_, first_, GetReductionRows(), partial, rmsPartials, preMix_);
            firstReductionQueued_ = true;
        }
    }

    __aicore__ inline uint32_t Remaining() const
    {
        return count_ - done_;
    }
    __aicore__ inline bool FirstRowPrefetched() const
    {
        return firstRowPrefetched_;
    }
    __aicore__ inline LocalTensor<T> InputRow() const
    {
        return x2;
    }

    /** Generate current gates, select external pre coefficients when present, then finish one row with RMSNorm1. */
    __aicore__ inline void Tick(Kernel::Tensors<T>& tensors)
    {
        if (done_ >= count_) {
            return;
        }
        if (done_ == batchStart_ + batchRows_) {
            batchStart_ = done_;
            batchRows_ = GetReductionRows();
            if (dualX2_ && done_ != 0U) {
                WaitFlag<HardEvent::V_MTE2>(kAlternateX2Event);
            }
            // The gate VF is the last partial reader. Refill x2 during Sinkhorn when inplace.
            auto prime = [&]() __aicore__ {
                if constexpr (INPLACE_INPUT) {
                    if (!firstRowPrefetched_) {
                        PrefetchInplaceRow(tensors, first_);
                    }
                }
            };
            PrepareEpilogueRows<T, true>(tensors, *plan_, first_ + done_, batchRows_, partial, rmsPartials,
                                         coefficients, alpha, bias, preMix_, firstReductionQueued_, prime);
            if (dualX2_ && done_ != 0U) {
                SetFlag<HardEvent::V_MTE2>(kAlternateX2Event);
            }
            firstReductionQueued_ = false;
        }
        if (!firstRowPrefetched_) {
            if constexpr (!INPLACE_INPUT) {
                // WaitParameters consumes EVENT_ID0 before the first Tick, including the final wave.
                if (dualX2_) {
                    SetFlag<HardEvent::V_MTE2>(kAlternateX2Event);
                }
                PrefetchX2(tensors, 0U);
            }
            firstRowPrefetched_ = true;
            // Let the next projection callback overlap this initial x2 load before consuming it.
            return;
        }
        if constexpr (INPLACE_INPUT) {
            FinishInplaceRow(tensors);
            return;
        }
        const event_t outputEvent = (done_ & QuantOutput::kOutputSlotMask) == 0U ? EVENT_ID4 : EVENT_ID5;
        const bool separateQuant = count_ > QuantOutput::kOutputSlots && Kernel::CanSeparateQuantOutput(*plan_);
        const auto output = separateQuant || (done_ & QuantOutput::kOutputSlotMask) == 0U ? hIn : hInPrime;
        const event_t inputEvent = X2Event(done_);
        const auto input = dualX2_ && (done_ & 1U) != 0U ? x2Alternate : x2;
        WaitX2(done_);
        if (dualX2_ && done_ + 1U < count_) {
            PrefetchX2(tensors, done_ + 1U);
        }
        if (!separateQuant) {
            WaitFlag<HardEvent::MTE3_V>(outputEvent);
        }
        auto statsPtr = reinterpret_cast<__ubuf__ float*>(stats.GetPhyAddr());
        MixReadoutRow(preMix_.Select(coefficients), done_ - batchStart_, input, output, plan_->d, statsPtr);
        SetFlag<HardEvent::V_MTE2>(inputEvent);
        if (!dualX2_ && done_ + 1U < count_) {
            PrefetchX2(tensors, done_ + 1U);
        }
        Compute::ComputeRmsNormFromSquares<T>(reinterpret_cast<__ubuf__ T*>(output.GetPhyAddr()),
                                              reinterpret_cast<__ubuf__ Compute::RmsWeightType*>(gamma1.GetPhyAddr()),
                                              plan_->d, plan_->normEps, statsPtr,
                                              reinterpret_cast<__ubuf__ T*>(output.GetPhyAddr()));
        DataCopyExtParams copy{1U, static_cast<uint32_t>(plan_->d * sizeof(T)), 0U, 0U, 0U};
        if (separateQuant) {
            WaitFlag<HardEvent::MTE3_V>(outputEvent);
            auto quant =
                hInPrime.template ReinterpretCast<uint8_t>()[(done_ & QuantOutput::kOutputSlotMask) * plan_->d];
            Kernel::WriteSeparateQuantOutput(tensors, *plan_, first_ + done_, output, quant, plan_->d,
                                             done_ & QuantOutput::kOutputSlotMask);
        } else if (Kernel::HasMxFp8Output(plan_->outputMode)) {
            Kernel::WriteFinalOutput(tensors, *plan_, first_ + done_, 0U, output, plan_->d, true,
                                     done_ & QuantOutput::kOutputSlotMask);
        } else {
            SetFlag<HardEvent::V_MTE3>(outputEvent);
            WaitFlag<HardEvent::V_MTE3>(outputEvent);
            DataCopyPad(tensors.hInPrime[(first_ + done_) * plan_->d], output, copy);
        }
        SetFlag<HardEvent::MTE3_V>(outputEvent);
        ++done_;
        if (done_ == batchStart_ + batchRows_) {
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
        }
    }

    /** Drain any remaining rows before reusing the epilogue state or leaving the final wave. */
    __aicore__ inline void Finish(Kernel::Tensors<T>& tensors)
    {
        while (done_ < count_) {
            Tick(tensors);
        }
        if constexpr (INPLACE_INPUT) {
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
            if (firstRowPrefetched_) {
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
            }
        } else {
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
            if (dualX2_ && firstRowPrefetched_) {
                WaitFlag<HardEvent::V_MTE2>(kAlternateX2Event);
            }
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID4);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID5);
        }
        preMix_.End();
    }

private:
    static constexpr uint32_t kScalarPackElements = 64U;
    static constexpr uint32_t kAlphaOffset = 0U;
    static constexpr uint32_t kBiasOffset = 8U;
    static constexpr uint32_t kStatsOffset = 40U;

    // Event ID 0 is shared sequentially: parameters during Init/Begin, then alternate x2 only after WaitParameters().
    static constexpr event_t kParametersReadyEvent = EVENT_ID0;
    static constexpr event_t kAlternateX2Event = EVENT_ID0;

    __aicore__ inline event_t X2Event(uint32_t row) const
    {
        return dualX2_ && (row & 1U) != 0U ? kAlternateX2Event : EVENT_ID1;
    }

    __aicore__ inline void PrefetchX2(Kernel::Tensors<T>& tensors, uint32_t row)
    {
        const auto input = dualX2_ && (row & 1U) != 0U ? x2Alternate : x2;
        PrefetchEpilogueRow(tensors, *plan_, first_ + row, input, X2Event(row));
    }

    __aicore__ inline void WaitX2(uint32_t row)
    {
        WaitFlag<HardEvent::MTE2_V>(X2Event(row));
    }

    __aicore__ inline uint32_t GetReductionRows() const
    {
        const uint32_t remaining = count_ - done_;
        return remaining < plan_->reduceRows ? remaining : plan_->reduceRows;
    }

    __aicore__ inline void PrefetchInplaceRow(Kernel::Tensors<T>& tensors, uint64_t row)
    {
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
        // Begin's credit predates reduction: fence VF readers before overwriting aliased scratch.
        SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
        Kernel::EnqueueGlobalToUb(x2, tensors.x2Out, row * plan_->k, plan_->k);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
    }

    /** All heads are read before overwriting head zero; RMS1 uses that rounded hIn. */
    __aicore__ inline void FinishInplaceRow(Kernel::Tensors<T>& tensors)
    {
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
        auto statsPtr = reinterpret_cast<__ubuf__ float*>(stats.GetPhyAddr());
        const uint32_t d = plan_->d;
        MixReadoutRow(preMix_.Select(coefficients), done_ - batchStart_, x2, x2, d, statsPtr);
        PipeBarrier<PIPE_V>();
        if (done_ + 1U < count_) {
            SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
            Kernel::EnqueueGlobalToUb(x2[d], tensors.x2Out, (first_ + done_ + 1U) * plan_->k + d, plan_->k - d);
        }
        Compute::ComputeRmsNormFromSquares<T>(reinterpret_cast<__ubuf__ T*>(x2.GetPhyAddr()),
                                              reinterpret_cast<__ubuf__ Compute::RmsWeightType*>(gamma1.GetPhyAddr()),
                                              d, plan_->normEps, statsPtr,
                                              reinterpret_cast<__ubuf__ T*>(x2.GetPhyAddr()));
        if (Kernel::HasMxFp8Output(plan_->outputMode)) {
            // WriteFinalOutput compacts x2[0..d) in-place and enqueues FP8 + OCP scale MTE3.
            Kernel::WriteFinalOutput(tensors, *plan_, first_ + done_, 0U, x2, d, true,
                                     done_ & QuantOutput::kOutputSlotMask);
        } else {
            SetFlag<HardEvent::V_MTE3>(EVENT_ID4);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID4);
            Kernel::EnqueueUbToGlobal(tensors.hInPrime, (first_ + done_) * d, x2, d);
        }
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
        if (++done_ < count_) {
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
            Kernel::EnqueueGlobalToUb(x2, tensors.x2Out, (first_ + done_) * plan_->k, d);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
        }
    }

    PreMixStorage preMix_;
    const MegaMhcTilingData* plan_ = nullptr;
    uint64_t first_;
    uint32_t count_, done_, batchStart_, batchRows_;
    bool dualX2_ = false;
    bool firstRowPrefetched_ = false;
    bool firstReductionQueued_ = false;
    TBuf<TPosition::VECCALC> x2Buffer, hInBuffer, hInPrimeBuffer, gamma1Buffer, partialBuffer;
    TBuf<TPosition::VECCALC> rmsPartialBuffer, coefficientBuffer, scalarPackBuffer;
    TBuf<TPosition::VECCALC> x2AlternateBuffer;
    LocalTensor<T> x2, hIn, hInPrime, x2Alternate;
    LocalTensor<Compute::RmsWeightType> gamma1;
    LocalTensor<float> partial, rmsPartials, coefficients, alpha, bias, stats;
};

/** Generate ordered current coefficients, select the internal/external pre plane, then stream hIn through RMS1.
 * Formula: hIn=Cast<T>(sum_n pre[n]*FP32(x2[n,:])); y=RMSNorm1(hIn).
 * Mode 0 temporarily uses y for hIn; mode 1 uses an input-only workspace.
 * After the complete-D statistic is known, normalized tiles are quantized directly from UB.
 */
template <typename T>
__aicore__ inline void RunTiledEpilogue(Kernel::Tensors<T>& tensors, const MegaMhcTilingData& tiling, TPipe* pipe,
                                        uint64_t firstRow = 0U, uint64_t lastRow = 0xFFFFFFFFULL)
{
    if ASCEND_IS_AIV {
        Kernel::TiledRowBuffers<T> buffer;
        buffer.Init(pipe, tiling);
        TBuf<TPosition::VECCALC> partialBuffer, rmsBuffer, alphaBuffer, biasBuffer;
        Kernel::InitUbBuffer(pipe, partialBuffer,
                             (tiling.partialGroupCount * tiling.nzN + kPartialBufferGuardElements) * sizeof(float));
        Kernel::InitUbBuffer(pipe, rmsBuffer, kRmsGridElements * tiling.kGrid * sizeof(float));
        Kernel::InitUbBuffer(pipe, alphaBuffer, kAlphaBufferElements * sizeof(float));
        Kernel::InitUbBuffer(pipe, biasBuffer, kBiasBufferElements * sizeof(float));
        auto partial = partialBuffer.Get<float>();
        auto rms = rmsBuffer.Get<float>();
        auto alpha = alphaBuffer.Get<float>();
        auto bias = biasBuffer.Get<float>();
        PreMixStorage preMix;
        preMix.Init(pipe, tiling, tensors.hasShiftedPrevMix);
        tensors.quantOutput.Init(pipe, Kernel::HasMxFp8Output(tiling.outputMode), tiling.dTile, tiling.dTileTail);
        const auto& rms1Input = Kernel::HasMxFp8Output(tiling.outputMode) ? tensors.rms1Input : tensors.hInPrime;
        auto stats = reinterpret_cast<__ubuf__ float*>(buffer.stats.GetPhyAddr());
        Kernel::CopyGlobalToUb(alpha, tensors.alpha, 0U, kAlphaElements);
        Kernel::CopyGlobalToUb(bias, tensors.bias, 0U, kProjectionColumns);
        for (uint64_t row = firstRow + GetBlockIdx(); row < AscendC::Std::min(uint64_t(tiling.totalRows), lastRow);
             row += tiling.activeAiv) {
            PrepareEpilogueRows<T, true>(tensors, tiling, row, 1U, partial, rms, buffer.coefficients, alpha, bias,
                                         preMix);
            // The generic Producer stores Post only; both pre planes need HIn and full-D RMS statistics here.
            Kernel::ZeroFp32Values(stats, 1U);
            buffer.template PrefetchHeads<false>(tensors, row, 0U);
            for (uint32_t tile = 0U; tile < tiling.dTileCount; ++tile) {
                buffer.Wait(tile);
                if (tile + 1U < tiling.dTileCount) {
                    buffer.template PrefetchHeads<false>(tensors, row, tile + 1U);
                }
                auto input = buffer.Input(tile);
                auto heads = buffer.Heads(tile);
                Compute::ComputeHInTile<T>(
                    reinterpret_cast<__ubuf__ float*>(preMix.Select(buffer.coefficients).GetPhyAddr()),
                    reinterpret_cast<__ubuf__ T*>(heads.GetPhyAddr()), tiling.dTile, 0U, buffer.Count(tile),
                    reinterpret_cast<__ubuf__ T*>(input.GetPhyAddr()), stats + kEpilogueRmsCarryIndex);
                Compute::AddFp32Scalar(stats, stats + kEpilogueRmsCarryIndex);
                buffer.Store(rms1Input, row * tiling.d + static_cast<uint64_t>(tile) * tiling.dTile, tile);
            }
            Compute::FinalizeInverseRms(stats, tiling.d, tiling.normEps, stats + kEpilogueRmsInverseIndex);
            if (tiling.outputMode == Kernel::kOutputModeUnquantized) {
                Kernel::ApplyTiledNormalization(buffer, tiling, rms1Input, tensors.hInPrime, row * tiling.d,
                                                tensors.gamma1, 0U, stats + kEpilogueRmsInverseIndex);
            } else {
                buffer.template PrefetchNorm<true>(rms1Input, row * tiling.d, tensors.gamma1, 0U, 0U);
                for (uint32_t tile = 0U; tile < tiling.dTileCount; ++tile) {
                    buffer.Wait(tile);
                    if (tile + 1U < tiling.dTileCount) {
                        buffer.template PrefetchNorm<true>(rms1Input, row * tiling.d, tensors.gamma1, 0U, tile + 1U);
                    }
                    auto normalized = buffer.Input(tile);
                    auto gamma = buffer.Gamma(tile);
                    Compute::ApplyRmsNorm<T>(reinterpret_cast<__ubuf__ T*>(normalized.GetPhyAddr()),
                                             reinterpret_cast<__ubuf__ Compute::RmsWeightType*>(gamma.GetPhyAddr()),
                                             buffer.Count(tile), stats + kEpilogueRmsInverseIndex,
                                             reinterpret_cast<__ubuf__ T*>(normalized.GetPhyAddr()));
                    Kernel::WriteFinalOutput(tensors, tiling, row, tile * tiling.dTile, normalized, buffer.Count(tile),
                                             true, tile & QuantOutput::kOutputSlotMask);
                    buffer.ReleaseOutput(tile);
                }
            }
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
        }
        preMix.End();
        buffer.End();
    }
}

template <typename T>
__aicore__ inline void PrepareBsCompactEpilogueRows(Kernel::Tensors<T>& tensors, const MegaMhcTilingData& tiling,
                                                    uint64_t row, uint32_t rows, const LocalTensor<float>& partial,
                                                    const LocalTensor<float>& rms,
                                                    const LocalTensor<float>& coefficients,
                                                    const LocalTensor<float>& alpha, const LocalTensor<float>& bias,
                                                    PreMixStorage& preMix)
{
    preMix.Prefetch(tensors, row, rows);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    Kernel::EnqueueGlobalToUb(partial, tensors.partialMm, row * tiling.nzN, rows * tiling.nzN);
    EnqueueRmsPartialGroups(tensors.partialRms, tiling, row, tiling.totalRows, rows, tiling.kGrid, rms);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Compute::NormalizeProjectionRows(reinterpret_cast<__ubuf__ float*>(partial.GetPhyAddr()),
                                     reinterpret_cast<__ubuf__ float*>(rms.GetPhyAddr()), rows, tiling.nzN,
                                     tiling.reduceRows * tiling.nzN, 1U, tiling.reduceRowsAligned, tiling.kGrid,
                                     tiling.k, tiling.mhcPreNormEps);
    preMix.BeforeOverwrite();
    Compute::ComputeGateRows(
        reinterpret_cast<__ubuf__ float*>(partial.GetPhyAddr()), reinterpret_cast<__ubuf__ float*>(alpha.GetPhyAddr()),
        reinterpret_cast<__ubuf__ float*>(bias.GetPhyAddr()), tiling.hcEps, tiling.hcPostScale, rows, tiling.nzN,
        tiling.reduceRowsAligned, reinterpret_cast<__ubuf__ float*>(coefficients.GetPhyAddr()), tiling.sinkhornEps,
        tiling.numSinkhornIters);
    // Both disjoint coefficient ranges share one Vector-to-MTE3 handoff and completion.
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    EnqueuePostResCoefficients(tensors, tiling, row, rows, coefficients);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID3);
    preMix.StoreCurrent(tensors, row, rows, coefficients);
}

// Input and output credits are independent; Host owns the batch and UB capacity plan.
namespace BsHfEpilogue {
constexpr event_t kInput0 = EVENT_ID4;
constexpr event_t kInput1 = EVENT_ID5;
constexpr event_t kOutput0 = EVENT_ID6;
constexpr event_t kOutput1 = EVENT_ID7;
} // namespace BsHfEpilogue

/** Prefetch rows*K rounded x2 elements into a Host-sized input slot; MTE2_V publishes readiness. */
template <typename T>
__aicore__ inline void PrefetchBsHfEpilogueBatch(Kernel::Tensors<T>& tensors, const MegaMhcTilingData& t, uint64_t row,
                                                 uint32_t rows, const LocalTensor<T>& input, event_t event)
{
    WaitFlag<HardEvent::V_MTE2>(event);
    DataCopyExtParams copy{1U, static_cast<uint32_t>(rows * t.k * sizeof(T)), 0U, 0U, 0U};
    DataCopyPadExtParams<T> pad{false, 0U, 0U, 0};
    DataCopyPad(input, tensors.x2Out[row * t.k], copy, pad);
    SetFlag<HardEvent::MTE2_V>(event);
}

/** Ping-pong input batches independently of the two row-output buffers. */
template <typename T>
__aicore__ inline void FinalizeBsHfEpilogueBatches(Kernel::Tensors<T>& tensors, const MegaMhcTilingData& t,
                                                   uint64_t start, uint32_t rows, uint32_t batch,
                                                   const LocalTensor<T>& input, const LocalTensor<T>& hIn,
                                                   const LocalTensor<T>& hInPrime,
                                                   const LocalTensor<Compute::RmsWeightType>& gamma,
                                                   const LocalTensor<float>& coefficients,
                                                   const LocalTensor<float>& statsBuffer, EpilogueOutputSlots& outputs)
{
    SetFlag<HardEvent::V_MTE2>(BsHfEpilogue::kInput0);
    SetFlag<HardEvent::V_MTE2>(BsHfEpilogue::kInput1);
    const uint32_t firstCount = rows < batch ? rows : batch;
    PrefetchBsHfEpilogueBatch(tensors, t, start, firstCount, input, BsHfEpilogue::kInput0);
    auto stats = reinterpret_cast<__ubuf__ float*>(statsBuffer.GetPhyAddr());
    const bool separateQuant = t.reduceRows > QuantOutput::kOutputSlots && Kernel::CanSeparateQuantOutput(t);
    for (uint32_t done = 0U; done < rows; done += batch) {
        const uint32_t inputSlot = (done / batch) & 1U;
        const event_t inputEvent = inputSlot == 0U ? BsHfEpilogue::kInput0 : BsHfEpilogue::kInput1;
        const event_t nextInputEvent = inputSlot == 0U ? BsHfEpilogue::kInput1 : BsHfEpilogue::kInput0;
        const uint32_t count = rows - done < batch ? rows - done : batch;
        WaitFlag<HardEvent::MTE2_V>(inputEvent);
        if (done + batch < rows) {
            const uint32_t nextCount = rows - done - batch < batch ? rows - done - batch : batch;
            PrefetchBsHfEpilogueBatch(tensors, t, start + done + batch, nextCount,
                                      input[(inputSlot ^ 1U) * batch * t.k], nextInputEvent);
        }
        for (uint32_t batchRow = 0U; batchRow < count; ++batchRow) {
            const uint32_t row = done + batchRow;
            const uint32_t outputSlot = outputs.Slot();
            const event_t outputEvent = outputs.Event();
            const auto output = separateQuant || outputSlot == 0U ? hIn : hInPrime;
            if (!separateQuant) {
                WaitFlag<HardEvent::MTE3_V>(outputEvent);
            }
            MixReadoutRow(coefficients, row, input[(inputSlot * batch + batchRow) * t.k], output, t.d, stats);
            Compute::ComputeRmsNormFromSquares<T>(
                reinterpret_cast<__ubuf__ T*>(output.GetPhyAddr()),
                reinterpret_cast<__ubuf__ Compute::RmsWeightType*>(gamma.GetPhyAddr()), t.d, t.normEps, stats,
                reinterpret_cast<__ubuf__ T*>(output.GetPhyAddr()));
            DataCopyExtParams copy{1U, static_cast<uint32_t>(t.d * sizeof(T)), 0U, 0U, 0U};
            if (separateQuant) {
                WaitFlag<HardEvent::MTE3_V>(outputEvent);
                auto quant = hInPrime.template ReinterpretCast<uint8_t>()[outputSlot * t.d];
                Kernel::WriteSeparateQuantOutput(tensors, t, start + row, output, quant, t.d, outputSlot);
            } else if (Kernel::HasMxFp8Output(t.outputMode)) {
                Kernel::WriteFinalOutput(tensors, t, start + row, 0U, output, t.d, true, outputSlot);
            } else {
                SetFlag<HardEvent::V_MTE3>(outputEvent);
                WaitFlag<HardEvent::V_MTE3>(outputEvent);
                DataCopyPad(tensors.hInPrime[(start + row) * t.d], output, copy);
            }
            outputs.Publish();
        }
        // All HIn reads from this batch are complete; RMS1 only reads the row-output buffers.
        SetFlag<HardEvent::V_MTE2>(inputEvent);
    }
    WaitFlag<HardEvent::V_MTE2>(BsHfEpilogue::kInput0);
    WaitFlag<HardEvent::V_MTE2>(BsHfEpilogue::kInput1);
}

template <typename Batch>
__aicore__ inline void ForEachBsEpilogueBatch(const MegaMhcTilingData& tiling, Batch runBatch)
{
    const uint32_t pair = GetBlockIdx() / Kernel::kAivPerAic;
    const uint32_t rowOffset = GetSubBlockIdx() * tiling.projectionRows;
    for (uint32_t wave = 0U; wave < tiling.mWaveCount; ++wave) {
        const uint32_t mRows = Kernel::GetWaveRows(tiling, pair, wave);
        const uint32_t count = mRows > rowOffset ? (mRows - rowOffset < tiling.projectionRows ? mRows - rowOffset :
                                                                                                tiling.projectionRows) :
                                                   0U;
        const uint64_t first =
            static_cast<uint64_t>(wave) * tiling.rowsPerWave + static_cast<uint64_t>(pair) * tiling.mTile + rowOffset;
        for (uint32_t done = 0U; done < count; done += tiling.reduceRows) {
            const uint64_t start = first + done;
            const uint32_t rows = count - done < tiling.reduceRows ? count - done : tiling.reduceRows;
            runBatch(start, rows);
        }
    }
}

/** Preserve projection ownership through the epilogue; full K requires only the paired Cube. */
template <typename T, bool COMPACT_PARTIALS = false, bool BATCHED_INPUT = false>
__aicore__ inline void RunBsOwnedEpilogue(Kernel::Tensors<T>& tensors, const MegaMhcTilingData& tiling, TPipe* pipe,
                                          uint32_t batch = 0U)
{
    static_assert(!BATCHED_INPUT || COMPACT_PARTIALS, "Batched input requires the HF32 compact BS no_mid epilogue");
    if ASCEND_IS_AIV {
        EpilogueBuffers<T> buffers;
        const uint32_t partialGroups = BATCHED_INPUT ? 1U : tiling.partialGroupCount;
        buffers.Init(pipe, tiling, BATCHED_INPUT ? tiling.bsEpilogueInputBytes : tiling.k * sizeof(T),
                     (partialGroups * tiling.reduceRows * tiling.nzN + kPartialBufferGuardElements) * sizeof(float));
        PreMixStorage preMix;
        preMix.Init(pipe, tiling, tensors.hasShiftedPrevMix);
        tensors.quantOutput.Init(pipe, Kernel::HasMxFp8Output(tiling.outputMode), tiling.dTile, tiling.dTileTail);
        if constexpr (COMPACT_PARTIALS) {
            // Immutable parameters occupy independent fresh buffers; load them under one handoff.
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            Kernel::EnqueueGlobalToUb<Compute::RmsWeightType>(buffers.gamma1, tensors.gamma1, 0, tiling.d);
            Kernel::EnqueueGlobalToUb<float>(buffers.alpha, tensors.alpha, 0, kAlphaElements);
            Kernel::EnqueueGlobalToUb<float>(buffers.bias, tensors.bias, 0, kProjectionColumns);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        } else {
            Kernel::CopyGlobalToUb<Compute::RmsWeightType>(buffers.gamma1, tensors.gamma1, 0, tiling.d);
            Kernel::CopyGlobalToUb<float>(buffers.alpha, tensors.alpha, 0, kAlphaElements);
            Kernel::CopyGlobalToUb<float>(buffers.bias, tensors.bias, 0, kProjectionColumns);
        }

        EpilogueOutputSlots outputs;
        outputs.Begin(BATCHED_INPUT);
        ForEachBsEpilogueBatch(tiling, [&](uint64_t start, uint32_t rows) __aicore__ {
            if constexpr (COMPACT_PARTIALS) {
                PrepareBsCompactEpilogueRows(tensors, tiling, start, rows, buffers.partial, buffers.rmsPartials,
                                             buffers.coefficients, buffers.alpha, buffers.bias, preMix);
            } else {
                PrepareEpilogueRows<T, true>(tensors, tiling, start, rows, buffers.partial, buffers.rmsPartials,
                                             buffers.coefficients, buffers.alpha, buffers.bias, preMix);
            }
            if constexpr (BATCHED_INPUT) {
                FinalizeBsHfEpilogueBatches(tensors, tiling, start, rows, batch, buffers.x2, buffers.hIn,
                                            buffers.hInPrime, buffers.gamma1, preMix.Select(buffers.coefficients),
                                            buffers.stats, outputs);
            } else {
                FinalizeMhcRows(tensors, tiling, start, rows, buffers.x2, buffers.hIn, buffers.hInPrime, buffers.gamma1,
                                buffers.partial, preMix.Select(buffers.coefficients), buffers.stats, outputs);
            }
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
        });
        outputs.End();
        preMix.End();
    }
}

} // namespace MegaMhc::Schedule

#endif // OPS_TRANSFORMER_MHC_MEGA_MHC_EPILOGUE_H
