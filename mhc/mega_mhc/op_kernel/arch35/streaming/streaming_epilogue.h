/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#pragma once
#include "../epilogue.h"
#include "streaming_copy.h"
#include "streaming_epilogue_vf.h"

namespace MegaMhc::Streaming {
using namespace AscendC;

/** Independent per-row Y credits and two task-statistic/input stages.
 * A credit is returned on the pipe of the next writer, after the last reader. */
template <typename T>
class CachedEpilogue {
public:
    __aicore__ inline void Init(Kernel::Tensors<T>& tensors, const MegaMhcTilingData& source, TPipe* pipe)
    {
        tensors_ = &tensors;
        t_ = source;
        t_.reduceRows = t_.epilogueBlockM;
        t_.reduceRowsAligned = t_.epilogueBlockM;
        auto& t = t_;
        Kernel::InitUbBuffer(pipe, inputBuffer, kInputStages * t.dTile * sizeof(T));
        Kernel::InitUbBuffer(pipe, gammaBuffer, t.dTile * sizeof(float));
        Kernel::InitUbBuffer(pipe, partialBuffer, kBufferStages * PartialElements() * sizeof(float));
        Kernel::InitUbBuffer(pipe, rmsBuffer, kBufferStages * t.kGrid * kMixStatStride * sizeof(float));
        Kernel::InitUbBuffer(pipe, normRmsBuffer, kBufferStages * t.kGrid * t.reduceRows * sizeof(float));
        Kernel::InitUbBuffer(pipe, coefficientBuffer,
                             kBufferStages * t.reduceRows * kProjectionColumns * sizeof(float));
        Kernel::InitUbBuffer(pipe, alphaBuffer, kFp32VectorElements * sizeof(float));
        Kernel::InitUbBuffer(pipe, biasBuffer, kFp32VectorElements * sizeof(float));
        tensors.quantOutput.Init(pipe, t.outputMode == Kernel::kOutputModeMxFp8, t.dTile, t.dTileTail);
        Kernel::CopyGlobalToUb(alphaBuffer.template Get<float>(), tensors.alpha, 0U, kMixScaleCount);
        Kernel::CopyGlobalToUb(biasBuffer.template Get<float>(), tensors.bias, 0U, kProjectionColumns);
        // Buffer IDs: Y[0..3], RMS[4..5], gamma[6], Mix input[7..8],
        // Mix output[9..10], quant output[11..12], final block Y[13].
        normTask_ = prefetchTask_ = GetBlockIdx();
        const uint64_t mixTasks = (uint64_t(t.totalRows) + t.reduceRows - 1U) / t.reduceRows;
        const bool tail = mixTasks * (t.dTileCount + 1U) <= t.activeAiv;
        mixTask_ = tail ?
                       (GetBlockIdx() >= t.activeAiv - mixTasks ? GetBlockIdx() - (t.activeAiv - mixTasks) : mixTasks) :
                       GetBlockIdx();
        mixPrefetchTask_ = mixTask_;
    }
    __aicore__ inline void Admit(uint64_t first, uint64_t end)
    {
        AdmitNorm(first, end);
        AdmitMix(first, end);
    }
    __aicore__ inline void AdmitNorm(uint64_t, uint64_t end, bool prefetch = true)
    {
        normEnd_ = AscendC::Std::min(end, uint64_t(t_.totalRows));
        normTasks_ = ((normEnd_ + t_.reduceRows - 1U) / t_.reduceRows) * t_.dTileCount;
        if (normTask_ < normTasks_) {
            PrefetchGamma(normTask_);
        }
        if (prefetch) {
            for (uint32_t slot = 0U; slot < kInputStages; ++slot) {
                Prefetch();
            }
        }
    }
    __aicore__ inline void AdmitMix(uint64_t, uint64_t end)
    {
        mixEnd_ = AscendC::Std::min(end, uint64_t(t_.totalRows));
        mixTasks_ = (mixEnd_ + t_.reduceRows - 1U) / t_.reduceRows;
        PrefetchMix();
    }
    __aicore__ inline void Step()
    {
        MixStep();
        PrefetchMix();
        credit_ += t_.projectionRows * kHiddenTile;
        for (;;) {
            const uint32_t cost = normTask_ < normTasks_ ? Count(normTask_) : t_.dTile;
            if (credit_ < cost) {
                break;
            }
            if (normTask_ < normTasks_) {
                NormStep(true);
            }
            credit_ -= cost;
        }
    }
    __aicore__ inline void DrainNorm()
    {
        while (normTask_ < normTasks_) {
            const uint64_t first = Row(normTask_, 0U);
            const bool block = normRow_ == 0U && prefetched_ == consumed_ && normEnd_ - first >= t_.reduceRows &&
                               uint64_t(t_.reduceRows) * Count(normTask_) * sizeof(T) <= t_.mainUbBytes;
            if (block) {
                NormBlock();
            } else {
                // Refill the current task's four-row lookahead without pulling
                // the next full task into row buffers: it may use NormBlock.
                const uint64_t task = normTask_;
                for (uint32_t slot = 0U; slot < kInputStages && prefetchTask_ == task; ++slot) {
                    Prefetch();
                }
                NormStep(false);
                if (normTask_ == task && prefetchTask_ == task) {
                    Prefetch();
                }
            }
        }
    }
    __aicore__ inline void End()
    {
        PrefetchMix();
        while (mixTask_ < mixTasks_) {
            MixStep();
            PrefetchMix();
        }
        for (uint32_t id = 0U; id < EpilogueMutex::kMixOutputBase; ++id) {
            Mutex::Lock<PIPE_MTE2>(static_cast<MutexID>(id));
            Mutex::Unlock<PIPE_MTE2>(static_cast<MutexID>(id));
        }
        for (uint32_t id = EpilogueMutex::kMixOutputBase; id < EpilogueMutex::kQuantOutputBase; ++id) {
            Mutex::Lock<PIPE_V>(static_cast<MutexID>(id));
            Mutex::Unlock<PIPE_V>(static_cast<MutexID>(id));
        }
        if (t_.outputMode == Kernel::kOutputModeMxFp8) {
            for (uint32_t id = EpilogueMutex::kQuantOutputBase; id < EpilogueMutex::kBlockInput; ++id) {
                Mutex::Lock<PIPE_V>(static_cast<MutexID>(id));
                Mutex::Unlock<PIPE_V>(static_cast<MutexID>(id));
            }
        }
        Mutex::Lock<PIPE_MTE2>(static_cast<MutexID>(EpilogueMutex::kBlockInput));
        Mutex::Unlock<PIPE_MTE2>(static_cast<MutexID>(EpilogueMutex::kBlockInput));
    }

private:
    static constexpr uint32_t kMixStatStride = sizeof(Reg::RegTensor<float>) / sizeof(float);
    __aicore__ inline uint32_t Count(uint64_t task) const
    {
        return task % t_.dTileCount + 1U == t_.dTileCount ? t_.dTileTail : t_.dTile;
    }
    __aicore__ inline uint64_t Row(uint64_t task, uint32_t row) const
    {
        return task / t_.dTileCount * t_.reduceRows + row;
    }
    __aicore__ inline uint32_t StatSlot(uint64_t task) const
    {
        return uint32_t(task / t_.activeAiv) % kBufferStages;
    }
    __aicore__ inline uint32_t PartialElements() const
    {
        return t_.partialGroupCount * t_.reduceRows * t_.nzN + Schedule::kPartialBufferGuardElements;
    }
    __aicore__ inline void LoadStats(const GlobalTensor<float>& gm, const LocalTensor<float>& ub, uint64_t row,
                                     uint32_t rows, uint32_t blockRows, uint32_t splitStride = 0U,
                                     CacheMode mode = CacheMode::CACHE_MODE_NORMAL)
    {
        CopyIn(ub, gm, GetWorkspaceRowOffset(row, 0U, t_.kGrid, blockRows), t_.kGrid, rows * kFloatBytes,
               uint64_t(blockRows) * kFloatBytes, (splitStride ? splitStride : t_.reduceRows) * kFloatBytes, mode,
               false);
    }
    __aicore__ inline void PrefetchNormStats(uint64_t task)
    {
        const uint32_t slot = StatSlot(task);
        Mutex::Lock<PIPE_MTE2>(static_cast<MutexID>(EpilogueMutex::kRmsBase + slot));
        const uint64_t first = Row(task, 0U);
        const uint32_t rows = AscendC::Std::min(uint32_t(normEnd_ - first), t_.reduceRows);
        auto rms = normRmsBuffer.template Get<float>()[slot * t_.kGrid * t_.reduceRows];
        LoadStats(tensors_->partialRms1, rms, first, rows,
                  AscendC::Std::max(t_.epilogueBlockM, t_.mainBlockM / kAivPerAic));
        Mutex::Unlock<PIPE_MTE2>(static_cast<MutexID>(EpilogueMutex::kRmsBase + slot));
    }
    __aicore__ inline void PrefetchMix()
    {
        if (mixPrefetchTask_ >= mixTasks_ || mixPrefetched_ - mixSequence_ >= kBufferStages) {
            return;
        }
        const uint32_t slot = mixPrefetched_ % kBufferStages;
        Mutex::Lock<PIPE_MTE2>(static_cast<MutexID>(EpilogueMutex::kMixInputBase + slot));
        const uint64_t row = mixPrefetchTask_ * t_.reduceRows;
        const uint32_t rows = AscendC::Std::min(uint32_t(mixEnd_ - row), t_.reduceRows);
        auto partial = partialBuffer.template Get<float>()[slot * PartialElements()];
        auto rms = rmsBuffer.template Get<float>()[slot * t_.kGrid * kMixStatStride];
        CopyIn(partial, tensors_->partialMm,
               GetWorkspaceRowOffset(row, 0U, t_.kGrid, kMixWorkspaceRows) * kProjectionColumns, t_.partialGroupCount,
               rows * kProjectionColumns * kFloatBytes, uint64_t(kMixWorkspaceRows) * kProjectionColumns * kFloatBytes,
               t_.reduceRows * kProjectionColumns * kFloatBytes, CacheMode::CACHE_MODE_DISABLE);
        LoadStats(tensors_->partialRms, rms, row, rows, kMixWorkspaceRows, kMixStatStride,
                  CacheMode::CACHE_MODE_DISABLE);
        Mutex::Unlock<PIPE_MTE2>(static_cast<MutexID>(EpilogueMutex::kMixInputBase + slot));
        mixPrefetchTask_ += t_.activeAiv;
        ++mixPrefetched_;
    }
    template <uint32_t ROWS>
    __aicore__ inline void ProcessMix(const LocalTensor<float>& partial, const LocalTensor<float>& rms,
                                      const LocalTensor<float>& coefficients)
    {
        auto* projected = reinterpret_cast<__ubuf__ float*>(partial.GetPhyAddr());
        auto* squares = reinterpret_cast<__ubuf__ float*>(rms.GetPhyAddr());
        auto* result = reinterpret_cast<__ubuf__ float*>(coefficients.GetPhyAddr());
        Vf::ReduceSplitPartials<ROWS * kProjectionColumns>(projected, t_.partialGroupCount);
        Vf::ReduceSplitPartials<kMixStatStride>(squares, t_.kGrid);
        Vf::ComputeMixCoefficients<kProjectionColumns, ROWS, kRoutes>(
            t_.d, projected, squares, reinterpret_cast<__ubuf__ float*>(alphaBuffer.template Get<float>().GetPhyAddr()),
            reinterpret_cast<__ubuf__ float*>(biasBuffer.template Get<float>().GetPhyAddr()), result,
            result + ROWS * kPostCoeffOffset, result + ROWS * kCombCoeffOffset, result + ROWS * kCombCoeffOffset,
            t_.mhcPreNormEps, t_.hcEps, t_.hcPostScale, t_.sinkhornEps, t_.numSinkhornIters);
    }
    __aicore__ inline void MixStep()
    {
        if (mixTask_ >= mixTasks_) {
            return;
        }
        const uint32_t inputSlot = mixSequence_ % kBufferStages;
        Mutex::Lock<PIPE_V>(static_cast<MutexID>(EpilogueMutex::kMixInputBase + inputSlot));
        const uint64_t row = mixTask_ * t_.reduceRows;
        const uint32_t rows = AscendC::Std::min(uint32_t(mixEnd_ - row), t_.reduceRows);
        auto partial = partialBuffer.template Get<float>()[inputSlot * PartialElements()];
        auto rms = rmsBuffer.template Get<float>()[inputSlot * t_.kGrid * kMixStatStride];
        const uint32_t outputSlot = mixSequence_++ % kBufferStages;
        Mutex::Lock<PIPE_V>(static_cast<MutexID>(EpilogueMutex::kMixOutputBase + outputSlot));
        auto coefficients = coefficientBuffer.template Get<float>()[outputSlot * t_.reduceRows * kProjectionColumns];
        if (t_.reduceRows == kSmallEpilogueRows) {
            ProcessMix<kSmallEpilogueRows>(partial, rms, coefficients);
        } else {
            ProcessMix<kLargeEpilogueRows>(partial, rms, coefficients);
        }
        Mutex::Unlock<PIPE_V>(static_cast<MutexID>(EpilogueMutex::kMixInputBase + inputSlot));
        mixTask_ += t_.activeAiv;
        Mutex::Unlock<PIPE_V>(static_cast<MutexID>(EpilogueMutex::kMixOutputBase + outputSlot));
        Mutex::Lock<PIPE_MTE3>(static_cast<MutexID>(EpilogueMutex::kMixOutputBase + outputSlot));
        CopyOut(tensors_->hPreNew, row * kRoutes, coefficients, 1U, rows * kRoutes * kFloatBytes,
                rows * kRoutes * kFloatBytes, rows * kRoutes * kFloatBytes, CacheMode::CACHE_MODE_DISABLE);
        CopyOut(tensors_->hPostNew, row * kRoutes, coefficients[t_.reduceRows * kPostCoeffOffset], 1U,
                rows * kRoutes * kFloatBytes, rows * kRoutes * kFloatBytes, rows * kRoutes * kFloatBytes,
                CacheMode::CACHE_MODE_DISABLE);
        CopyOut(tensors_->hResNew, row * kCombElements, coefficients[t_.reduceRows * kCombCoeffOffset], 1U,
                rows * kCombElements * kFloatBytes, rows * kCombElements * kFloatBytes,
                rows * kCombElements * kFloatBytes, CacheMode::CACHE_MODE_DISABLE);
        Mutex::Unlock<PIPE_MTE3>(static_cast<MutexID>(EpilogueMutex::kMixOutputBase + outputSlot));
    }
    __aicore__ inline void Prefetch()
    {
        if (prefetchTask_ >= normTasks_ || prefetched_ - consumed_ >= kInputStages) {
            return;
        }
        const uint32_t slot = prefetched_ % kInputStages;
        Mutex::Lock<PIPE_MTE2>(static_cast<MutexID>(slot));
        if (prefetchRow_ == 0U) {
            PrefetchNormStats(prefetchTask_);
        }
        const auto& gm = t_.outputMode == Kernel::kOutputModeMxFp8 ? tensors_->rms1Input : tensors_->hInPrime;
        const uint64_t row = Row(prefetchTask_, prefetchRow_);
        const uint32_t count = Count(prefetchTask_), h = prefetchTask_ % t_.dTileCount * t_.dTile;
        CopyIn(inputBuffer.template Get<T>()[slot * t_.dTile], gm, row * t_.d + h, 1U, count * sizeof(T),
               count * sizeof(T), count * sizeof(T));
        Mutex::Unlock<PIPE_MTE2>(static_cast<MutexID>(slot));
        ++prefetched_;
        ++prefetchRow_;
        if (prefetchRow_ == t_.reduceRows || Row(prefetchTask_, prefetchRow_) >= normEnd_) {
            prefetchTask_ += t_.activeAiv;
            prefetchRow_ = 0U;
        }
    }
    __aicore__ inline void PrefetchGamma(uint64_t task)
    {
        const uint32_t hTile = task % t_.dTileCount;
        if (cachedH_ == hTile) {
            return;
        }
        Mutex::Lock<PIPE_MTE2>(static_cast<MutexID>(EpilogueMutex::kGamma));
        const uint32_t bytes = Count(task) * sizeof(Compute::RmsWeightType);
        CopyIn(gammaBuffer.template Get<Compute::RmsWeightType>(), tensors_->gamma1, hTile * t_.dTile, 1U, bytes, bytes,
               bytes);
        Mutex::Unlock<PIPE_MTE2>(static_cast<MutexID>(EpilogueMutex::kGamma));
        cachedH_ = hTile;
    }
    __aicore__ inline void PrepareNormTask()
    {
        if (cachedTask_ == normTask_) {
            return;
        }
        const uint32_t slot = StatSlot(normTask_);
        Mutex::Lock<PIPE_V>(static_cast<MutexID>(EpilogueMutex::kRmsBase + slot));
        const uint64_t first = Row(normTask_, 0U);
        const uint32_t rows = AscendC::Std::min(uint32_t(normEnd_ - first), t_.reduceRows);
        auto rms = normRmsBuffer.template Get<float>()[slot * t_.kGrid * t_.reduceRows];
        Vf::ComputeInverseRmsRows(reinterpret_cast<__ubuf__ float*>(rms.GetPhyAddr()),
                                  reinterpret_cast<__ubuf__ float*>(rms.GetPhyAddr()), rows, t_.kGrid, t_.reduceRows,
                                  t_.d, t_.normEps);
        PrefetchGamma(normTask_);
        Mutex::Lock<PIPE_V>(static_cast<MutexID>(EpilogueMutex::kGamma));
        cachedTask_ = normTask_;
    }
    template <uint32_t ROWS>
    __aicore__ inline void ApplyNorm(const LocalTensor<T>& input, uint32_t count, uint32_t row)
    {
        auto* inverse = reinterpret_cast<__ubuf__ float*>(normRmsBuffer.template Get<float>().GetPhyAddr()) +
                        StatSlot(normTask_) * t_.kGrid * t_.reduceRows + row;
        auto* gamma = reinterpret_cast<__ubuf__ Compute::RmsWeightType*>(
            gammaBuffer.template Get<Compute::RmsWeightType>().GetPhyAddr());
        auto* values = reinterpret_cast<__ubuf__ T*>(input.GetPhyAddr());
        if (count % kNormSliceElements == 0U) {
            Vf::ApplyRmsNormRows<ROWS, Compute::RmsWeightType>(values, inverse, gamma, count);
        } else {
            Compute::RmsNormDetail::ApplyRow<T, false>(values, gamma, count, inverse, values, 0.0f, ROWS);
        }
    }
    __aicore__ inline void WriteQuantRow(const LocalTensor<T>& input, uint64_t row, uint32_t h, uint32_t count)
    {
        const uint32_t id = EpilogueMutex::kQuantOutputBase + quantSequence_++ % kBufferStages;
        Mutex::Lock<PIPE_V>(static_cast<MutexID>(id));
        Kernel::WriteFinalOutput(*tensors_, t_, row, h, input, count, true, id - EpilogueMutex::kQuantOutputBase);
        Mutex::Unlock<PIPE_V>(static_cast<MutexID>(id));
        // WriteFinalOutput includes V->MTE3 readiness. This completion marker
        // keeps its output slot live through all previously issued stores.
        Mutex::Lock<PIPE_MTE3>(static_cast<MutexID>(id));
        Mutex::Unlock<PIPE_MTE3>(static_cast<MutexID>(id));
    }
    __aicore__ inline void FinishInput(uint32_t id)
    {
        Mutex::Unlock<PIPE_V>(static_cast<MutexID>(id));
        Mutex::Lock<PIPE_MTE3>(static_cast<MutexID>(id));
        Mutex::Unlock<PIPE_MTE3>(static_cast<MutexID>(id));
    }
    __aicore__ inline void FinishNormTask()
    {
        Mutex::Unlock<PIPE_V>(static_cast<MutexID>(EpilogueMutex::kRmsBase + StatSlot(normTask_)));
        Mutex::Unlock<PIPE_V>(static_cast<MutexID>(EpilogueMutex::kGamma));
    }
    __aicore__ inline void NormStep(bool prefetch)
    {
        const uint32_t slot = consumed_ % kInputStages;
        Mutex::Lock<PIPE_V>(static_cast<MutexID>(slot));
        PrepareNormTask();
        const uint64_t row = Row(normTask_, normRow_);
        const uint32_t h = normTask_ % t_.dTileCount * t_.dTile, count = Count(normTask_);
        auto input = inputBuffer.template Get<T>()[slot * t_.dTile];
        ApplyNorm<1U>(input, count, normRow_);
        if (t_.outputMode == Kernel::kOutputModeMxFp8) {
            WriteQuantRow(input, row, h, count);
            FinishInput(slot);
        } else {
            Mutex::Unlock<PIPE_V>(static_cast<MutexID>(slot));
            Mutex::Lock<PIPE_MTE3>(static_cast<MutexID>(slot));
            CopyOut(tensors_->hInPrime, row * t_.d + h, input, 1U, count * sizeof(T), count * sizeof(T),
                    count * sizeof(T));
            Mutex::Unlock<PIPE_MTE3>(static_cast<MutexID>(slot));
        }
        ++consumed_;
        ++normRow_;
        if (normRow_ == t_.reduceRows || Row(normTask_, normRow_) >= normEnd_) {
            FinishNormTask();
            normTask_ += t_.activeAiv;
            normRow_ = 0U;
        }
        if (prefetch) {
            Prefetch();
        }
    }
    __aicore__ inline void NormBlock()
    {
        const uint64_t row = Row(normTask_, 0U);
        const uint32_t count = Count(normTask_), h = normTask_ % t_.dTileCount * t_.dTile;
        const auto& gm = t_.outputMode == Kernel::kOutputModeMxFp8 ? tensors_->rms1Input : tensors_->hInPrime;
        LocalTensor<T> block(TPosition::VECCALC, 0U, t_.reduceRows * count);
        Mutex::Lock<PIPE_MTE2>(static_cast<MutexID>(EpilogueMutex::kBlockInput));
        PrefetchNormStats(normTask_);
        CopyIn(block, gm, row * t_.d + h, t_.reduceRows, count * sizeof(T), uint64_t(t_.d) * sizeof(T),
               count * sizeof(T));
        Mutex::Unlock<PIPE_MTE2>(static_cast<MutexID>(EpilogueMutex::kBlockInput));
        Mutex::Lock<PIPE_V>(static_cast<MutexID>(EpilogueMutex::kBlockInput));
        PrepareNormTask();
        if (t_.reduceRows == kSmallEpilogueRows) {
            ApplyNorm<kSmallEpilogueRows>(block, count, 0U);
        } else {
            ApplyNorm<kLargeEpilogueRows>(block, count, 0U);
        }
        if (t_.outputMode == Kernel::kOutputModeUnquantized) {
            Mutex::Unlock<PIPE_V>(static_cast<MutexID>(EpilogueMutex::kBlockInput));
            Mutex::Lock<PIPE_MTE3>(static_cast<MutexID>(EpilogueMutex::kBlockInput));
            CopyOut(tensors_->hInPrime, row * t_.d + h, block, t_.reduceRows, count * sizeof(T),
                    uint64_t(t_.d) * sizeof(T), count * sizeof(T));
            Mutex::Unlock<PIPE_MTE3>(static_cast<MutexID>(EpilogueMutex::kBlockInput));
        } else {
            for (uint32_t i = 0U; i < t_.reduceRows; ++i) {
                WriteQuantRow(block[i * count], row + i, h, count);
            }
            FinishInput(EpilogueMutex::kBlockInput);
        }
        FinishNormTask();
        normTask_ += t_.activeAiv;
        prefetchTask_ = normTask_;
        prefetchRow_ = 0U;
    }
    MegaMhcTilingData t_;
    Kernel::Tensors<T>* tensors_;
    TBuf<TPosition::VECCALC> inputBuffer, gammaBuffer, partialBuffer, rmsBuffer, normRmsBuffer;
    TBuf<TPosition::VECCALC> coefficientBuffer, alphaBuffer, biasBuffer;
    uint64_t normEnd_ = 0U, normTask_ = 0U, normTasks_ = 0U, cachedTask_ = uint64_t(-1);
    uint64_t prefetchTask_ = 0U, mixEnd_ = 0U, mixTask_ = 0U, mixTasks_ = 0U;
    uint64_t mixPrefetchTask_ = 0U;
    uint32_t mixPrefetched_ = 0U, mixSequence_ = 0U, quantSequence_ = 0U;
    uint32_t normRow_ = 0U, prefetchRow_ = 0U, prefetched_ = 0U, consumed_ = 0U;
    uint32_t cachedH_ = uint32_t(-1), credit_ = 0U;
};
} // namespace MegaMhc::Streaming
