/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef OPS_TRANSFORMER_MHC_MEGA_MHC_RESIDENT_EPILOGUE_H
#define OPS_TRANSFORMER_MHC_MEGA_MHC_RESIDENT_EPILOGUE_H

#include "../compute/mega_mhc_pre.h"
#include "../compute/rms_norm_common.h"
#include "../mega_mhc_common.h"

namespace MegaMhc::Schedule::ProducerResidentExternalMix {
using namespace AscendC;

constexpr uint64_t kMaxDmaGapBytes = 0xFFFFFFFFULL;
constexpr uint32_t kNzRowAlignment = 8U;
constexpr uint32_t kPackedHResPlaneOffset = 8U;
constexpr uint32_t kNzRowRounding = 7U;
constexpr uint32_t kPartialBufferGuardElements = 64U;
constexpr uint32_t kAlphaElements = 3U;
constexpr uint32_t kAlphaBufferElements = 4U;
constexpr uint32_t kBiasBufferElements = 32U;
constexpr uint32_t kEpilogueStatsElements = 4U;
constexpr uint32_t kEpiloguePrefetchFull = 2U;

/** Load consecutive rows from each projection group; UB layout is [group, planned rows, stride]. */
template <typename T, bool WAIT_READY = true>
__aicore__ inline void LoadPrePartialRows(Kernel::Tensors<T>& tensors, const MegaMhcTilingData& tiling, uint64_t row,
                                          uint32_t rows, const LocalTensor<float>& partialBuffer)
{
    const uint64_t gap = static_cast<uint64_t>(tiling.totalRows - rows) * tiling.nzN * sizeof(float);
    if (gap <= kMaxDmaGapBytes) {
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        DataCopyExtParams copyParams{
            static_cast<uint16_t>(tiling.partialGroupCount), static_cast<uint32_t>(rows * tiling.nzN * sizeof(float)),
            static_cast<uint32_t>(gap), (tiling.reduceRows - rows) * tiling.nzN / kNzRowAlignment, 0};
        DataCopyPadExtParams<float> padParams{false, 0, 0, 0};
        DataCopyPad(partialBuffer, tensors.partialMm[row * tiling.nzN], copyParams, padParams);
        if constexpr (WAIT_READY) {
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        }
    } else {
        for (uint32_t group = 0; group < tiling.partialGroupCount; ++group) {
            Kernel::CopyGlobalToUb<float>(partialBuffer[group * tiling.reduceRows * tiling.nzN], tensors.partialMm,
                                          (static_cast<uint64_t>(group) * tiling.totalRows + row) * tiling.nzN,
                                          rows * tiling.nzN);
        }
    }
}

/** Load all RMS shards once per row batch; each shard retains its increasing-index ownership. */
template <typename T, bool ASYNC_COEFFICIENTS = false>
__aicore__ inline void PrepareEpilogueRows(Kernel::Tensors<T>& tensors, const MegaMhcTilingData& tiling, uint64_t row,
                                           uint32_t rows, const LocalTensor<float>& partial,
                                           const LocalTensor<float>& rms, const LocalTensor<float>& coefficients,
                                           const LocalTensor<float>& alpha, const LocalTensor<float>& bias)
{
    LoadPrePartialRows<T, false>(tensors, tiling, row, rows, partial);
    const uint64_t gap = static_cast<uint64_t>(tiling.totalRows - rows) * sizeof(float);
    if (gap <= kMaxDmaGapBytes) {
        // One DMA covers all K shards; destination rows retain the host-planned aligned stride.
        const uint32_t paddedRows = (rows + kNzRowRounding) / kNzRowAlignment * kNzRowAlignment;
        DataCopyExtParams params{static_cast<uint16_t>(tiling.kGrid), static_cast<uint32_t>(rows * sizeof(float)),
                                 static_cast<uint32_t>(gap), (tiling.reduceRowsAligned - paddedRows) / kNzRowAlignment,
                                 0U};
        DataCopyPadExtParams<float> padding{true, 0U, static_cast<uint8_t>(paddedRows - rows), 0.0f};
        DataCopyPad(rms, tensors.partialRms[row], params, padding);
    } else {
        for (uint32_t shard = 0; shard < tiling.kGrid; ++shard) {
            Kernel::CopyGlobalToUb<float>(rms[shard * tiling.reduceRowsAligned], tensors.partialRms,
                                          static_cast<uint64_t>(shard) * tiling.totalRows + row, rows);
        }
    }
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Compute::NormalizeProjectionRows(reinterpret_cast<__ubuf__ float*>(partial.GetPhyAddr()),
                                     reinterpret_cast<__ubuf__ float*>(rms.GetPhyAddr()), rows, tiling.nzN,
                                     tiling.reduceRows * tiling.nzN, tiling.partialGroupCount, tiling.reduceRowsAligned,
                                     tiling.kGrid, tiling.k, tiling.mhcPreNormEps);
    Compute::ComputeGateRows(
        reinterpret_cast<__ubuf__ float*>(partial.GetPhyAddr()), reinterpret_cast<__ubuf__ float*>(alpha.GetPhyAddr()),
        reinterpret_cast<__ubuf__ float*>(bias.GetPhyAddr()), tiling.hcEps, tiling.hcPostScale, rows, tiling.nzN,
        tiling.reduceRowsAligned, reinterpret_cast<__ubuf__ float*>(coefficients.GetPhyAddr()), tiling.sinkhornEps,
        tiling.numSinkhornIters);
    if constexpr (ASYNC_COEFFICIENTS) {
        SetFlag<HardEvent::V_MTE3>(EVENT_ID3);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID3);
        DataCopyExtParams postParams{1U, static_cast<uint32_t>(rows * Kernel::kHeadCount * sizeof(float)), 0U, 0U, 0U};
        DataCopyExtParams resParams{1U, static_cast<uint32_t>(rows * Kernel::kHeadMatrixElements * sizeof(float)), 0U,
                                    0U, 0U};
        DataCopyPad(tensors.hPostNew[row * Kernel::kHeadCount],
                    coefficients[tiling.reduceRowsAligned * Kernel::kHeadCount], postParams);
        DataCopyPad(tensors.hResNew[row * Kernel::kHeadMatrixElements],
                    coefficients[tiling.reduceRowsAligned * kPackedHResPlaneOffset], resParams);
        // Resident dispatch requires external mix; return the current HCPre coefficients separately.
        DataCopyPad(tensors.hPreNew[row * Kernel::kHeadCount], coefficients, postParams);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID3);
    } else {
        Kernel::CopyUbToGlobal<float>(tensors.hPostNew, row * Kernel::kHeadCount,
                                      coefficients[tiling.reduceRowsAligned * Kernel::kHeadCount],
                                      rows * Kernel::kHeadCount);
        Kernel::CopyUbToGlobal<float>(tensors.hResNew, row * Kernel::kHeadMatrixElements,
                                      coefficients[tiling.reduceRowsAligned * kPackedHResPlaneOffset],
                                      rows * Kernel::kHeadMatrixElements);
        Kernel::CopyUbToGlobal<float>(tensors.hPreNew, row * Kernel::kHeadCount, coefficients,
                                      rows * Kernel::kHeadCount);
    }
}

template <typename T, bool BS_OWNERSHIP = false, bool MERGE_PARAMETER_LOADS = false, bool ASYNC_COEFFICIENTS = false,
          bool SKIP_IDLE_AIV = false>
__aicore__ inline void RunEpilogue(Kernel::Tensors<T>& tensors, const MegaMhcTilingData& tiling, TPipe* pipe)
{
    if ASCEND_IS_AIV {
        if constexpr (SKIP_IDLE_AIV) {
            if (static_cast<uint64_t>(GetBlockIdx()) * tiling.reduceRows >= tiling.totalRows) {
                return;
            }
        }
        TBuf<TPosition::VECCALC> x2Buffer;
        TBuf<TPosition::VECCALC> hInBuffer;
        TBuf<TPosition::VECCALC> hInPrimeBuffer;
        TBuf<TPosition::VECCALC> gamma1Buffer;
        TBuf<TPosition::VECCALC> partialBuffer;
        TBuf<TPosition::VECCALC> rmsPartialBuffer;
        TBuf<TPosition::VECCALC> coefficientBuffer;
        TBuf<TPosition::VECCALC> alphaBuffer;
        TBuf<TPosition::VECCALC> biasBuffer;
        TBuf<TPosition::VECCALC> statsBuffer;
        Kernel::InitUbBuffer(pipe, x2Buffer, tiling.k * sizeof(T));
        Kernel::InitUbBuffer(pipe, hInBuffer, tiling.d * sizeof(T));
        Kernel::InitUbBuffer(pipe, hInPrimeBuffer, tiling.d * sizeof(T));
        Kernel::InitUbBuffer(pipe, gamma1Buffer, tiling.d * sizeof(float));
        uint32_t partialBytes =
            (tiling.partialGroupCount * tiling.reduceRows * tiling.nzN + kPartialBufferGuardElements) * sizeof(float);
        if (tiling.epiloguePrefetch == kEpiloguePrefetchFull && partialBytes < tiling.k * sizeof(T)) {
            partialBytes = tiling.k * sizeof(T);
        }
        Kernel::InitUbBuffer(pipe, partialBuffer, partialBytes);
        Kernel::InitUbBuffer(pipe, rmsPartialBuffer, tiling.reduceRowsAligned * tiling.kGrid * sizeof(float));
        Kernel::InitUbBuffer(pipe, coefficientBuffer,
                             tiling.reduceRowsAligned * Compute::kProjectionCoefficientElements * sizeof(float));
        Kernel::InitUbBuffer(pipe, alphaBuffer, kAlphaBufferElements * sizeof(float));
        Kernel::InitUbBuffer(pipe, biasBuffer, kBiasBufferElements * sizeof(float));
        Kernel::InitUbBuffer(pipe, statsBuffer, kEpilogueStatsElements * sizeof(float));

        LocalTensor<T> x2 = x2Buffer.Get<T>();
        LocalTensor<T> hIn = hInBuffer.Get<T>();
        LocalTensor<T> hInPrime = hInPrimeBuffer.Get<T>();
        LocalTensor<Compute::RmsWeightType> gamma1 = gamma1Buffer.Get<Compute::RmsWeightType>();
        LocalTensor<float> partial = partialBuffer.Get<float>();
        LocalTensor<float> rmsPartials = rmsPartialBuffer.Get<float>();
        LocalTensor<float> coefficients = coefficientBuffer.Get<float>();
        LocalTensor<float> alpha = alphaBuffer.Get<float>();
        LocalTensor<float> bias = biasBuffer.Get<float>();
        LocalTensor<float> stats = statsBuffer.Get<float>();
        if constexpr (MERGE_PARAMETER_LOADS) {
            Kernel::EnqueueGlobalToUb(alpha, tensors.alpha, 0U, kAlphaElements);
            Kernel::EnqueueGlobalToUb(bias, tensors.bias, 0U, kProjectionColumns);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        } else {
            Kernel::CopyGlobalToUb<float>(alpha, tensors.alpha, 0, kAlphaElements);
            Kernel::CopyGlobalToUb<float>(bias, tensors.bias, 0, kProjectionColumns);
        }

        const uint32_t aivIndex = GetBlockIdx();
        const uint32_t waves = BS_OWNERSHIP ? tiling.mWaveCount : 1U;
        for (uint32_t wave = 0U; wave < waves; ++wave) {
            // BS consumes exactly the rows produced/projected by this paired AIV.
            const uint64_t first = BS_OWNERSHIP ?
                                       static_cast<uint64_t>(wave) * tiling.rowsPerWave +
                                           static_cast<uint64_t>(aivIndex / Kernel::kAivPerAic) * tiling.mTile +
                                           static_cast<uint64_t>(GetSubBlockIdx()) * tiling.projectionRows :
                                       static_cast<uint64_t>(aivIndex) * tiling.reduceRows;
            const uint64_t ownedEnd = first + tiling.projectionRows;
            const uint64_t end = BS_OWNERSHIP && ownedEnd < tiling.totalRows ? ownedEnd : tiling.totalRows;
            const uint64_t stride =
                BS_OWNERSHIP ? tiling.reduceRows : static_cast<uint64_t>(tiling.activeAiv) * tiling.reduceRows;
            for (uint64_t start = first; start < end; start += stride) {
                const uint32_t rows =
                    end - start < tiling.reduceRows ? static_cast<uint32_t>(end - start) : tiling.reduceRows;
                PrepareEpilogueRows<T, BS_OWNERSHIP || ASYNC_COEFFICIENTS>(tensors, tiling, start, rows, partial,
                                                                           rmsPartials, coefficients, alpha, bias);
                if constexpr (BS_OWNERSHIP || ASYNC_COEFFICIENTS) {
                    // Post/Res/Pre DMA remains the coefficient plane last reader after y moves to Producer.
                    WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
                }
            }
        }
    }
}

template <typename T>
class WaveEpilogue {
public:
    /** Allocate the host-budgeted epilogue state and load immutable parameters once. */
    __aicore__ inline void Init(Kernel::Tensors<T>& tensors, const MegaMhcTilingData& sourceTiling, TPipe* pipe)
    {
        plan_ = &sourceTiling;
        const auto& tiling = *plan_;
        Kernel::InitUbBuffer(pipe, x2Buffer, tiling.k * sizeof(T));
        Kernel::InitUbBuffer(pipe, hInBuffer, tiling.d * sizeof(T));
        Kernel::InitUbBuffer(pipe, hInPrimeBuffer, tiling.d * sizeof(T));
        Kernel::InitUbBuffer(pipe, gamma1Buffer, tiling.d * sizeof(float));
        Kernel::InitUbBuffer(
            pipe, partialBuffer,
            (tiling.partialGroupCount * tiling.reduceRows * tiling.nzN + kPartialBufferGuardElements) * sizeof(float));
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
        // Immutable parameters have disjoint destinations: issue all loads before one readiness wait.
        Kernel::EnqueueGlobalToUb(alpha, tensors.alpha, 0U, kAlphaElements);
        Kernel::EnqueueGlobalToUb(bias, tensors.bias, 0U, kProjectionColumns);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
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
    }

    /** Advance one gate row; synchronous coefficient stores complete before buffer reuse. */
    __aicore__ inline void Tick(Kernel::Tensors<T>& tensors)
    {
        if (done_ >= count_) {
            return;
        }
        if (done_ == batchStart_ + batchRows_) {
            batchStart_ = done_;
            batchRows_ = count_ - done_ < plan_->reduceRows ? count_ - done_ : plan_->reduceRows;
            PrepareEpilogueRows(tensors, *plan_, first_ + done_, batchRows_, partial, rmsPartials, coefficients, alpha,
                                bias);
        }
        ++done_;
    }

    /** Drain any remaining rows before reusing the epilogue state or leaving the final wave. */
    __aicore__ inline void Finish(Kernel::Tensors<T>& tensors)
    {
        while (done_ < count_) {
            Tick(tensors);
        }
    }

private:
    const MegaMhcTilingData* plan_ = nullptr;
    uint64_t first_;
    uint32_t count_, done_, batchStart_, batchRows_;
    TBuf<TPosition::VECCALC> x2Buffer, hInBuffer, hInPrimeBuffer, gamma1Buffer, partialBuffer;
    TBuf<TPosition::VECCALC> rmsPartialBuffer, coefficientBuffer, alphaBuffer, biasBuffer, statsBuffer;
    LocalTensor<T> x2, hIn, hInPrime;
    LocalTensor<Compute::RmsWeightType> gamma1;
    LocalTensor<float> partial, rmsPartials, coefficients, alpha, bias, stats;
};

template <typename T>
__aicore__ inline void PrepareBsCompactEpilogueRows(Kernel::Tensors<T>& tensors, const MegaMhcTilingData& tiling,
                                                    uint64_t row, uint32_t rows, const LocalTensor<float>& partial,
                                                    const LocalTensor<float>& rms,
                                                    const LocalTensor<float>& coefficients,
                                                    const LocalTensor<float>& alpha, const LocalTensor<float>& bias)
{
    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    Kernel::EnqueueGlobalToUb(partial, tensors.partialMm, row * tiling.nzN, rows * tiling.nzN);
    const uint64_t gap = static_cast<uint64_t>(tiling.totalRows - rows) * sizeof(float);
    if (gap <= kMaxDmaGapBytes) {
        // One DMA covers all K shards; destination rows retain the host-planned aligned stride.
        const uint32_t paddedRows = (rows + kNzRowRounding) / kNzRowAlignment * kNzRowAlignment;
        DataCopyExtParams params{static_cast<uint16_t>(tiling.kGrid), static_cast<uint32_t>(rows * sizeof(float)),
                                 static_cast<uint32_t>(gap), (tiling.reduceRowsAligned - paddedRows) / kNzRowAlignment,
                                 0U};
        DataCopyPadExtParams<float> padding{true, 0U, static_cast<uint8_t>(paddedRows - rows), 0.0f};
        DataCopyPad(rms, tensors.partialRms[row], params, padding);
    } else {
        for (uint32_t shard = 0; shard < tiling.kGrid; ++shard) {
            Kernel::CopyGlobalToUb<float>(rms[shard * tiling.reduceRowsAligned], tensors.partialRms,
                                          static_cast<uint64_t>(shard) * tiling.totalRows + row, rows);
        }
    }
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Compute::NormalizeProjectionRows(reinterpret_cast<__ubuf__ float*>(partial.GetPhyAddr()),
                                     reinterpret_cast<__ubuf__ float*>(rms.GetPhyAddr()), rows, tiling.nzN,
                                     tiling.reduceRows * tiling.nzN, 1U, tiling.reduceRowsAligned, tiling.kGrid,
                                     tiling.k, tiling.mhcPreNormEps);
    Compute::ComputeGateRows(
        reinterpret_cast<__ubuf__ float*>(partial.GetPhyAddr()), reinterpret_cast<__ubuf__ float*>(alpha.GetPhyAddr()),
        reinterpret_cast<__ubuf__ float*>(bias.GetPhyAddr()), tiling.hcEps, tiling.hcPostScale, rows, tiling.nzN,
        tiling.reduceRowsAligned, reinterpret_cast<__ubuf__ float*>(coefficients.GetPhyAddr()), tiling.sinkhornEps,
        tiling.numSinkhornIters);
    // Post, residual and current pre ranges share one Vector-to-MTE3 handoff and completion.
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopyExtParams postParams{1U, static_cast<uint32_t>(rows * Kernel::kHeadCount * sizeof(float)), 0U, 0U, 0U};
    DataCopyExtParams resParams{1U, static_cast<uint32_t>(rows * Kernel::kHeadMatrixElements * sizeof(float)), 0U, 0U,
                                0U};
    DataCopyPad(tensors.hPostNew[row * Kernel::kHeadCount], coefficients[tiling.reduceRowsAligned * Kernel::kHeadCount],
                postParams);
    DataCopyPad(tensors.hResNew[row * Kernel::kHeadMatrixElements],
                coefficients[tiling.reduceRowsAligned * kPackedHResPlaneOffset], resParams);
    DataCopyPad(tensors.hPreNew[row * Kernel::kHeadCount], coefficients, postParams);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
}

template <typename T, bool COMPACT_PARTIALS = false, bool BATCHED_INPUT = false>
__aicore__ inline void RunBsOwnedEpilogue(Kernel::Tensors<T>& tensors, const MegaMhcTilingData& tiling, TPipe* pipe,
                                          uint32_t batch = 0U)
{
    static_assert(!BATCHED_INPUT || COMPACT_PARTIALS, "Batched input requires the HF32 compact BS no_mid epilogue");
    if ASCEND_IS_AIV {
        TBuf<TPosition::VECCALC> x2Buffer;
        TBuf<TPosition::VECCALC> hInBuffer;
        TBuf<TPosition::VECCALC> hInPrimeBuffer;
        TBuf<TPosition::VECCALC> gamma1Buffer;
        TBuf<TPosition::VECCALC> partialBuffer;
        TBuf<TPosition::VECCALC> rmsPartialBuffer;
        TBuf<TPosition::VECCALC> coefficientBuffer;
        TBuf<TPosition::VECCALC> alphaBuffer;
        TBuf<TPosition::VECCALC> biasBuffer;
        TBuf<TPosition::VECCALC> statsBuffer;
        Kernel::InitUbBuffer(pipe, x2Buffer, BATCHED_INPUT ? tiling.bsEpilogueInputBytes : tiling.k * sizeof(T));
        Kernel::InitUbBuffer(pipe, hInBuffer, tiling.d * sizeof(T));
        Kernel::InitUbBuffer(pipe, hInPrimeBuffer, tiling.d * sizeof(T));
        Kernel::InitUbBuffer(pipe, gamma1Buffer, tiling.d * sizeof(float));
        Kernel::InitUbBuffer(
            pipe, partialBuffer,
            BATCHED_INPUT ? (tiling.reduceRows * tiling.nzN + kPartialBufferGuardElements) * sizeof(float) :
                            (tiling.partialGroupCount * tiling.reduceRows * tiling.nzN + kPartialBufferGuardElements) *
                                sizeof(float));
        Kernel::InitUbBuffer(pipe, rmsPartialBuffer, tiling.reduceRowsAligned * tiling.kGrid * sizeof(float));
        Kernel::InitUbBuffer(pipe, coefficientBuffer,
                             tiling.reduceRowsAligned * Compute::kProjectionCoefficientElements * sizeof(float));
        Kernel::InitUbBuffer(pipe, alphaBuffer, kAlphaBufferElements * sizeof(float));
        Kernel::InitUbBuffer(pipe, biasBuffer, kBiasBufferElements * sizeof(float));
        Kernel::InitUbBuffer(pipe, statsBuffer, kEpilogueStatsElements * sizeof(float));

        LocalTensor<T> x2 = x2Buffer.Get<T>();
        LocalTensor<T> hIn = hInBuffer.Get<T>();
        LocalTensor<T> hInPrime = hInPrimeBuffer.Get<T>();
        LocalTensor<Compute::RmsWeightType> gamma1 = gamma1Buffer.Get<Compute::RmsWeightType>();
        LocalTensor<float> partial = partialBuffer.Get<float>();
        LocalTensor<float> rmsPartials = rmsPartialBuffer.Get<float>();
        LocalTensor<float> coefficients = coefficientBuffer.Get<float>();
        LocalTensor<float> alpha = alphaBuffer.Get<float>();
        LocalTensor<float> bias = biasBuffer.Get<float>();
        LocalTensor<float> stats = statsBuffer.Get<float>();
        if constexpr (COMPACT_PARTIALS) {
            // Immutable parameters occupy independent fresh buffers; load them under one handoff.
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            Kernel::EnqueueGlobalToUb<float>(alpha, tensors.alpha, 0, kAlphaElements);
            Kernel::EnqueueGlobalToUb<float>(bias, tensors.bias, 0, kProjectionColumns);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        } else {
            Kernel::CopyGlobalToUb<float>(alpha, tensors.alpha, 0, kAlphaElements);
            Kernel::CopyGlobalToUb<float>(bias, tensors.bias, 0, kProjectionColumns);
        }

        const uint32_t pair = GetBlockIdx() / Kernel::kAivPerAic;
        const uint32_t rowOffset = GetSubBlockIdx() * tiling.projectionRows;
        for (uint32_t wave = 0U; wave < tiling.mWaveCount; ++wave) {
            const uint32_t mRows = Kernel::GetWaveRows(tiling, pair, wave);
            const uint32_t count =
                mRows > rowOffset ?
                    (mRows - rowOffset < tiling.projectionRows ? mRows - rowOffset : tiling.projectionRows) :
                    0U;
            const uint64_t first = static_cast<uint64_t>(wave) * tiling.rowsPerWave +
                                   static_cast<uint64_t>(pair) * tiling.mTile + rowOffset;
            for (uint32_t done = 0U; done < count; done += tiling.reduceRows) {
                const uint64_t start = first + done;
                const uint32_t rows = count - done < tiling.reduceRows ? count - done : tiling.reduceRows;
                if constexpr (COMPACT_PARTIALS) {
                    PrepareBsCompactEpilogueRows(tensors, tiling, start, rows, partial, rmsPartials, coefficients,
                                                 alpha, bias);
                } else {
                    PrepareEpilogueRows(tensors, tiling, start, rows, partial, rmsPartials, coefficients, alpha, bias);
                }
            }
        }
    }
}

} // namespace MegaMhc::Schedule::ProducerResidentExternalMix

#endif // OPS_TRANSFORMER_MHC_MEGA_MHC_RESIDENT_EPILOGUE_H
