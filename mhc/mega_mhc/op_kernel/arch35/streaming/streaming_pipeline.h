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
#include "streaming_vf.h"
#include "streaming_epilogue.h"

namespace MegaMhc::Streaming {
using namespace AscendC;
constexpr FixpipeConfig kRowMajorFix = {CO2Layout::ROW_MAJOR, true};

template <typename T>
__aicore__ inline LocalTensor<T> MakeUbTensor(uint32_t bytes, uint32_t count)
{
    return LocalTensor<T>(TPosition::VECCALC, bytes, count);
}
template <typename T>
__aicore__ inline LocalTensor<T> MakeL1Tensor(uint32_t bytes, uint32_t count)
{
    return LocalTensor<T>(TPosition::A1, bytes, count);
}
template <pipe_t pipe>
__aicore__ inline void SetPairFlag(uint32_t flag, uint32_t sub)
{
    CrossCoreSetFlag<kPairSyncMode, pipe>(flag + sub * kPairFlagsPerSubblock);
}
template <pipe_t pipe>
__aicore__ inline void WaitPairFlag(uint32_t flag, uint32_t sub = 0U)
{
    if ASCEND_IS_AIC {
        CrossCoreWaitFlag<kPairSyncMode, pipe>(flag + sub * kPairFlagsPerSubblock);
    } else {
        CrossCoreWaitFlag<kPairSyncMode, pipe>(flag);
    }
}
template <pipe_t pipe>
__aicore__ inline void WaitBothPairFlags(uint32_t flag)
{
    WaitPairFlag<pipe>(flag, 0U);
    WaitPairFlag<pipe>(flag, 1U);
}
template <pipe_t pipe>
__aicore__ inline void SetBothPairFlags(uint32_t flag)
{
    SetPairFlag<pipe>(flag, 0U);
    SetPairFlag<pipe>(flag, 1U);
}

template <pipe_t pipe>
__aicore__ inline void WaitLivePairFlags(uint32_t flag, bool secondLive)
{
    WaitPairFlag<pipe>(flag, 0U);
    if (secondLive) {
        WaitPairFlag<pipe>(flag, 1U);
    }
}
template <pipe_t pipe>
__aicore__ inline void SetLivePairFlags(uint32_t flag, bool secondLive)
{
    SetPairFlag<pipe>(flag, 0U);
    if (secondLive) {
        SetPairFlag<pipe>(flag, 1U);
    }
}
// Tail stages can skip one AIV. Protect each output slot independently across those gaps.
__aicore__ inline uint32_t PostFreeFlag(uint32_t slot)
{
    return slot == 0U ? PairFlag::kPostFree : PairFlag::kPostSecondFree;
}

template <typename T, uint32_t BM, bool FULL_M_BLOCKS>
class CubePipeline {
public:
    static constexpr uint32_t kBlockRows = BM, CoeffBytes = kBlockRows * kCoeffBytesPerToken,
                              ResidualBytes = kBlockRows * kResidualBytesPerToken;
    static constexpr uint32_t Rows = kBlockRows / kAivPerAic;
    __aicore__ inline void Init(const MegaMhcTilingData& t)
    {
        t_ = &t;
        residualBase_ = t.coefficientStages * CoeffBytes;
        xBase_ = residualBase_ + kResidualStages * ResidualBytes;
        aBase_ = t.l1ActivationOffset;
        bBase_ = t.l1WeightOffset;
        // Zero padded M/N/H lanes once; tail loads explicitly clear reused stages.
        Clear(residualBase_, kResidualStages * ResidualBytes + kInputStages * kXL1Bytes);
        PipeBarrier<PIPE_MTE2>();
        SetFlag<HardEvent::MTE2_MTE1>(0U);
        WaitFlag<HardEvent::MTE2_MTE1>(0U);
        for (uint32_t slot = 0; slot < CubeEvent::kL0EventCount; ++slot) {
            SetFlag<HardEvent::M_MTE1>(slot);
        }
        for (uint32_t slot = 0; slot < kResidualStages; ++slot) {
            SetFlag<HardEvent::MTE1_MTE2>(slot);
        }
        for (uint32_t slot = 0; slot < kInputStages; ++slot) {
            SetBothPairFlags<PIPE_MTE1>(PairFlag::kXFree);
        }
        SetBothPairFlags<PIPE_MTE1>(PairFlag::kActivationFree);
        SetBothPairFlags<PIPE_MTE2>(PairFlag::kBuffersInitialized);
        for (uint32_t slot = 0; slot < t.coefficientStages; ++slot) {
            SetBothPairFlags<PIPE_MTE1>(PairFlag::kCoeffFree);
        }
        for (uint32_t slot = 0; slot < t.weightStages; ++slot) {
            SetFlag<HardEvent::MTE1_MTE2>(CubeEvent::kWeightL1Base + slot);
        }
        SetHF32Mode(t.projectionMode == kHf32ProjectionMode ? 1 : 0);
        SetHF32TransMode(0);
        SetMMRowMajor();
    }
    __aicore__ inline void Clear(uint32_t offset, uint32_t bytes)
    {
        InitConstValueParams<int16_t> config{1U, static_cast<uint16_t>(bytes / kDataBlockBytes), 0U, 0};
        InitConstValue(MakeL1Tensor<int16_t>(offset, bytes / sizeof(int16_t)), config);
    }
    __aicore__ inline void Start(Kernel::Tensors<T>& tensors, uint32_t beginH, uint32_t endH, uint32_t lane,
                                 uint32_t mGrid, uint32_t chunkRows)
    {
        beginH_ = beginH;
        endH_ = endH;
        lane_ = lane;
        mGrid_ = mGrid;
        chunkRows_ = chunkRows;
        futureH_ = beginH;
    }
    __aicore__ inline void Prefetch(Kernel::Tensors<T>& tensors)
    {
        const auto& t = *t_;
        const uint64_t row = futureChunk_ + (futureStage_ * mGrid_ + lane_) * kBlockRows;
        if (row >= t.totalRows) {
            return;
        }
        const uint32_t rows = FULL_M_BLOCKS ? kBlockRows : AscendC::Std::min(uint32_t(t.totalRows - row), kBlockRows);
        const uint32_t validH = AscendC::Std::min(t.d - futureH_, kHiddenTile);
        const uint32_t slot = residualPrefetch_ % kResidualStages;
        WaitFlag<HardEvent::MTE1_MTE2>(slot);
        const uint32_t offset = residualBase_ + slot * ResidualBytes;
        if (rows != kBlockRows || validH != kHiddenTile) {
            Clear(offset, ResidualBytes);
            // L1 fill and ND2NZ use independent MTE2 engines. Order the WAW
            // explicitly, otherwise a late fill can erase the last H fractal.
            PipeBarrier<PIPE_MTE2>();
        }
        Nd2NzParams copy;
        copy.ndNum = 1U;
        copy.nValue = rows * kRoutes;
        copy.dValue = validH;
        copy.srcNdMatrixStride = 0U;
        copy.srcDValue = t.d;
        copy.dstNzC0Stride = kBlockRows * kRoutes;
        copy.dstNzNStride = 1U;
        copy.dstNzMatrixStride = 0U;
        auto residual = tensors.residual[row * t.k + futureH_];
        residual.template SetL2CacheHint<CacheRwMode::READ>(CacheMode::CACHE_MODE_DISABLE);
        DataCopy(MakeL1Tensor<T>(offset, kBlockRows * kProjectionK), residual, copy);
        SetFlag<HardEvent::MTE2_MTE1>(slot);
        ++residualPrefetch_;
        ++futureStage_;
        if (futureStage_ == t.coefficientStages ||
            futureChunk_ + (futureStage_ * mGrid_ + lane_) * kBlockRows >= t.totalRows) {
            futureStage_ = 0U;
            futureH_ += kHiddenTile;
            if (futureH_ >= endH_) {
                futureH_ = beginH_;
                futureChunk_ += chunkRows_;
            }
        }
    }
    __aicore__ inline void Post(Kernel::Tensors<T>& tensors, uint64_t row, uint32_t h, uint32_t mStage)
    {
        const auto& t = *t_;
        const uint32_t rows = FULL_M_BLOCKS ? kBlockRows : AscendC::Std::min(uint32_t(t.totalRows - row), kBlockRows);
        const uint32_t validH = AscendC::Std::min(t.d - h, kHiddenTile);
        const uint32_t residualSlot = postSequence_ % kResidualStages;
        const uint32_t xSlot = postSequence_ % kInputStages;
        const uint32_t outSlot = postSequence_ % kBufferStages;
        WaitLivePairFlags<PIPE_MTE1>(PairFlag::kXReady, rows > Rows);
        WaitLivePairFlags<PIPE_FIX>(PostFreeFlag(outSlot), rows > Rows);
        const uint32_t residualOffset = residualBase_ + residualSlot * ResidualBytes;
        WaitFlag<HardEvent::MTE2_MTE1>(residualSlot);
        for (uint32_t micro = 0; micro < kBlockRows / kPostTokensPerMad; ++micro) {
            const uint32_t sub = micro / (Rows / kPostTokensPerMad);
            const uint32_t local = micro % (Rows / kPostTokensPerMad);
            // Advance Post L0 rings only for work actually issued to Cube.
            const uint32_t l0Sequence = FULL_M_BLOCKS ? micro : postMicroSequence_;
            const uint32_t l0slot = l0Sequence % kL0Slots, cslot = l0Sequence % kL0AccumulatorSlots;
            if (FULL_M_BLOCKS || micro * kPostTokensPerMad < rows) {
                WaitFlag<HardEvent::M_MTE1>(l0slot);
                // All four Post slots alias the upper four FP32 FN slices.
                // Each slot is returned only after its previous Cube reader retires.
                WaitFlag<HardEvent::M_MTE1>(CubeEvent::kSharedWeightBase + l0slot);
                auto coeff = MakeL1Tensor<T>(mStage * CoeffBytes + micro * kPostCoeffBytes, kPostCoeffElements);
                LocalTensor<T> a(TPosition::A2, kPostL0OffsetBytes + l0slot * kPostCoeffBytes, kPostCoeffElements);
                LocalTensor<T> b(TPosition::B2, kPostL0OffsetBytes + l0slot * kPostBBytes, kPostBElements);
                LocalTensor<float> c(TPosition::CO1, kPostL0OffsetBytes + cslot * kPostAccumulatorBytes,
                                     kPostOutputElements);
                LoadData(a, coeff,
                         LoadData2DParamsV2{0U, 0U, 1U, kPostBf16Parts * kPostMadK / kB16FractalK, 1U, 1U, false, 0U});
                // Residual/X are MN major. Transpose during the L1 -> L0B load.
                LoadData(b, MakeL1Tensor<T>(residualOffset, kBlockRows * kProjectionK),
                         LoadData2DParamsV2{(sub * Rows * kRoutes + local * kPostMadM) / kFractalRows, 0U, 1U,
                                            kHiddenTile / kB16FractalK, kBlockRows / kPostTokensPerMad,
                                            kHiddenTile / kB16FractalK, true, 0U});
                LoadData(b[kHiddenTile * kPostResidualK], MakeL1Tensor<T>(xBase_ + xSlot * kXL1Bytes, kXL1Elements),
                         LoadData2DParamsV2{sub, 0U, 1U, kHiddenTile / kB16FractalK, kAivPerAic,
                                            kHiddenTile / kB16FractalK, true, 0U});
                SetFlag<HardEvent::MTE1_M>(l0slot);
                WaitFlag<HardEvent::MTE1_M>(l0slot);
                // UnitFlag protects each L0C slot until FIX has consumed it. A
                // FIX_M completion wait here would also serialize the remaining
                // FIX -> UB transfer against the next use of the same slot.
                for (uint32_t part = 0; part < kPostBf16Parts; ++part) {
                    MmadParams params{kPostMadM, kHiddenTile,
                                      kPostMadK, part == kPostBf16Parts - 1U ? kUnitUpdate : kUnitKeep,
                                      false,     part == 0U};
                    params.disableGemv = true;
                    Mmad(c, a[part * kPostMadM * kPostMadK], b, params);
                }
                SetFlag<HardEvent::M_MTE1>(l0slot);
                SetFlag<HardEvent::M_MTE1>(CubeEvent::kSharedWeightBase + l0slot);
                FixpipeParamsArch3510<CO2Layout::ROW_MAJOR> fix{kHiddenTile, kPostMadM, kPostMadM, kHiddenTile};
                fix.quantPre = IsSameType<T, bfloat16_t>::value ? QuantMode_t::F322BF16 : QuantMode_t::F322F16;
                fix.unitFlag = kUnitUpdate;
                fix.subBlockId = sub != 0U;
                fix.params.ndNum = 1U;
                fix.params.srcNdStride = 0U;
                fix.params.dstNdStride = 0U;
                Fixpipe<T, float, kRowMajorFix>(
                    MakeUbTensor<T>(outSlot * MainUbLayout<T, BM>::kPostBytes + local * kPostOutputBytes,
                                    kPostOutputElements),
                    c, fix);
                if constexpr (!FULL_M_BLOCKS) {
                    ++postMicroSequence_;
                }
            }
            // Every live AIV consumes both batch notifications, including padded batches.
            if ((local & (kPostMadsPerNotify - 1U)) != 0U && (FULL_M_BLOCKS || sub * Rows < rows)) {
                SetPairFlag<PIPE_FIX>(
                    local == kPostMadsPerNotify - 1U ? PairFlag::kPostFirstReady : PairFlag::kPostSecondReady, sub);
            }
        }
        SetFlag<HardEvent::MTE1_MTE2>(residualSlot);
        SetLivePairFlags<PIPE_MTE1>(PairFlag::kXFree, rows > Rows);
        if (h + kHiddenTile >= endH_) {
            SetLivePairFlags<PIPE_MTE1>(PairFlag::kCoeffFree, rows > Rows);
        }
        ++postSequence_;
        Prefetch(tensors);
    }
    __aicore__ inline void StartWeights(const GlobalTensor<float>& fn)
    {
        weightFutureH_ = beginH_;
        weightFutureChunk_ = 0U;
    }
    __aicore__ inline void PrefetchWeights(const GlobalTensor<float>& fn)
    {
        const auto& t = *t_;
        if (weightFutureChunk_ + lane_ * kBlockRows >= t.totalRows) {
            return;
        }
        const uint32_t slot = weightPrefetch_ % t.weightStages;
        WaitFlag<HardEvent::MTE1_MTE2>(CubeEvent::kWeightL1Base + slot);
        const uint32_t base = bBase_ + slot * kWeightL1Bytes;
        const uint32_t validH = AscendC::Std::min(t.d - weightFutureH_, kHiddenTile);
        if (validH != kHiddenTile) {
            Clear(base, kWeightL1Bytes);
            PipeBarrier<PIPE_MTE2>();
        }
        Nd2NzParams copy;
        copy.ndNum = kRoutes;
        copy.nValue = kProjectionColumns;
        copy.dValue = validH;
        copy.srcNdMatrixStride = t.d;
        copy.srcDValue = t.k;
        copy.dstNzC0Stride = kProjectionPaddedN;
        copy.dstNzNStride = 1U;
        copy.dstNzMatrixStride = kWeightRouteElements;
        auto weights = fn[weightFutureH_];
        weights.template SetL2CacheHint<CacheRwMode::READ>(CacheMode::CACHE_MODE_LAST);
        DataCopy(MakeL1Tensor<float>(base, kWeightL1Elements), weights, copy);
        SetFlag<HardEvent::MTE2_MTE1>(CubeEvent::kWeightL1Base + slot);
        ++weightPrefetch_;
        weightFutureH_ += kHiddenTile;
        if (weightFutureH_ >= endH_) {
            weightFutureH_ = beginH_;
            weightFutureChunk_ += chunkRows_;
        }
    }
    __aicore__ inline void LoadWeights(const GlobalTensor<float>&, uint32_t, uint32_t)
    {
        weightSlot_ = weightSequence_ % t_->weightStages;
        WaitFlag<HardEvent::MTE2_MTE1>(CubeEvent::kWeightL1Base + weightSlot_);
        // Low 32KiB retains the first half of FP32 FN across M blocks.
        Mutex::Lock<PIPE_MTE1>(static_cast<MutexID>(kWeightMutexId));
    }
    __aicore__ inline void Project(uint32_t mStage, uint64_t row, uint32_t h, bool lastM, bool restoreFn,
                                   bool releasePost, bool lastRestore, const GlobalTensor<float>& fn)
    {
        const uint32_t rows = FULL_M_BLOCKS ? kBlockRows : AscendC::Std::min(uint32_t(t_->totalRows - row), kBlockRows);
        const uint16_t mBlocks = (rows + kFractalRows - 1U) / kFractalRows;
        if (mStage == 0U) {
            LoadWeights(fn, 0U, 0U);
            // One bulk load retains the lower K half of FP32 FN across M blocks.
            LoadData(
                LocalTensor<float>(TPosition::B2, 0U, kWeightHalfElements),
                MakeL1Tensor<float>(bBase_ + weightSlot_ * kWeightL1Bytes, kWeightL1Elements),
                LoadData2DParamsV2{0U, 0U, kProjectionPaddedN / kFractalRows, kProjectionK / 2U / kFp32FractalK,
                                   kProjectionPaddedN / kFractalRows, kProjectionPaddedN / kFractalRows, false, 0U});
            Mutex::Unlock<PIPE_MTE1>(static_cast<MutexID>(kWeightMutexId));
            Mutex::Lock<PIPE_M>(static_cast<MutexID>(kWeightMutexId));
        }
        WaitLivePairFlags<PIPE_MTE1>(PairFlag::kActivationReady, rows > Rows);
        LocalTensor<float> c(TPosition::CO1, mStage * kBlockRows * kProjectionPaddedN * kFloatBytes,
                             kBlockRows * kProjectionPaddedN);
        for (uint32_t k = 0; k < kProjectionK; k += kProjectionStepK) {
            if (restoreFn && k == kProjectionK / 2U) {
                for (uint32_t panel = 0U; panel < kL0Slots; ++panel) {
                    WaitFlag<HardEvent::M_MTE1>(CubeEvent::kSharedWeightBase + panel);
                }
                // Restore the shared upper half once. The final M block reuses
                // the preceding block's FN without another L1 read.
                LoadData(LocalTensor<float>(TPosition::B2, kPostL0OffsetBytes, kWeightHalfElements),
                         MakeL1Tensor<float>(bBase_ + weightSlot_ * kWeightL1Bytes, kWeightL1Elements),
                         LoadData2DParamsV2{0U, kProjectionK / 2U / kFp32FractalK, kProjectionPaddedN / kFractalRows,
                                            kProjectionK / 2U / kFp32FractalK, kProjectionPaddedN / kFractalRows,
                                            kProjectionPaddedN / kFractalRows, false, 0U});
                if (lastRestore) {
                    SetFlag<HardEvent::MTE1_MTE2>(CubeEvent::kWeightL1Base + weightSlot_);
                    ++weightSequence_;
                    PrefetchWeights(fn);
                }
            }
            const uint32_t slot = (k / kProjectionStepK) % kL0Slots;
            WaitFlag<HardEvent::M_MTE1>(slot);
            LocalTensor<float> a(TPosition::A2, slot * kBlockRows * kProjectionStepK * kFloatBytes,
                                 kBlockRows * kProjectionStepK);
            LocalTensor<float> b(TPosition::B2, k * kProjectionPaddedN * kFloatBytes,
                                 kProjectionStepK * kProjectionPaddedN);
            LoadData(a, MakeL1Tensor<float>(aBase_, kBlockRows * kProjectionK),
                     LoadData2DParamsV2{0U, k / kFp32FractalK, mBlocks, kProjectionStepK / kFp32FractalK,
                                        kBlockRows / kFractalRows, mBlocks, false, 0U});
            SetFlag<HardEvent::MTE1_M>(slot);
            WaitFlag<HardEvent::MTE1_M>(slot);
            const uint8_t unit =
                h + kHiddenTile >= endH_ && k + kProjectionStepK == kProjectionK ? kUnitUpdate : kUnitKeep;
            // Tail stages use compact L0A/L0C rows; L1 and stage slots keep their full-block strides.
            MmadParams params{static_cast<uint16_t>(rows), kProjectionColumns, kProjectionStepK, unit, false,
                              h == beginH_ && k == 0U};
            params.disableGemv = true;
            Mmad(c, a, b, params);
            SetFlag<HardEvent::M_MTE1>(slot);
            if (releasePost && k >= kProjectionK / 2U) {
                SetFlag<HardEvent::M_MTE1>(CubeEvent::kSharedWeightBase + (k - kProjectionK / 2U) / kProjectionStepK);
            }
        }
        if (lastM) {
            Mutex::Unlock<PIPE_M>(static_cast<MutexID>(kWeightMutexId));
        }
        SetLivePairFlags<PIPE_MTE1>(PairFlag::kActivationFree, rows > Rows);
    }
    __aicore__ inline void Store(Kernel::Tensors<T>& tensors, uint64_t row, uint32_t mStage, uint32_t shard)
    {
        const auto& t = *t_;
        const uint32_t rows = FULL_M_BLOCKS ? kBlockRows : AscendC::Std::min(uint32_t(t.totalRows - row), kBlockRows);
        const uint16_t alignedRows = (rows + kFractalRows - 1U) / kFractalRows * kFractalRows;
        FixpipeParamsArch3510<CO2Layout::ROW_MAJOR> fix{kProjectionColumns, static_cast<uint16_t>(rows), alignedRows,
                                                        kProjectionColumns};
        fix.unitFlag = kUnitUpdate;
        fix.params.ndNum = 1U;
        fix.params.srcNdStride = 0U;
        fix.params.dstNdStride = 0U;
        auto partial =
            tensors.partialMm[GetWorkspaceRowOffset(row, shard, t.kGrid, kMixWorkspaceRows) * kProjectionColumns];
        partial.template SetL2CacheHint<CacheRwMode::WRITE>(CacheMode::CACHE_MODE_NORMAL);
        Fixpipe<float, float, kRowMajorFix>(
            partial,
            LocalTensor<float>(TPosition::CO1, mStage * kBlockRows * kProjectionPaddedN * kFloatBytes,
                               kBlockRows * kProjectionPaddedN),
            fix);
    }
    __aicore__ inline void End()
    {
        for (uint32_t slot = 0; slot < CubeEvent::kL0EventCount; ++slot) {
            WaitFlag<HardEvent::M_MTE1>(slot);
        }
        for (uint32_t slot = 0; slot < t_->weightStages; ++slot) {
            WaitFlag<HardEvent::MTE1_MTE2>(CubeEvent::kWeightL1Base + slot);
        }
        // Drain FIX once at teardown; per-slot reuse is guarded by UnitFlag.
        SetFlag<HardEvent::FIX_M>(CubeEvent::kFixDrain);
        WaitFlag<HardEvent::FIX_M>(CubeEvent::kFixDrain);
        for (uint32_t slot = 0; slot < kResidualStages; ++slot) {
            WaitFlag<HardEvent::MTE1_MTE2>(slot);
        }
        Mutex::Lock<PIPE_MTE1>(static_cast<MutexID>(kWeightMutexId));
        Mutex::Unlock<PIPE_MTE1>(static_cast<MutexID>(kWeightMutexId));
        WaitBothPairFlags<PIPE_MTE1>(PairFlag::kPostFree);
        WaitBothPairFlags<PIPE_MTE1>(PairFlag::kPostSecondFree);
        WaitBothPairFlags<PIPE_MTE1>(PairFlag::kXReady); // AIV publishes one final empty X slot per participant.
        WaitBothPairFlags<PIPE_MTE1>(PairFlag::kActivationReady); // Final empty activation handoff.
    }

private:
    const MegaMhcTilingData* t_;
    uint32_t residualBase_, xBase_, aBase_, bBase_, postMicroSequence_ = 0U, postSequence_ = 0U;
    uint32_t beginH_, endH_, lane_, mGrid_, chunkRows_, futureH_, futureStage_ = 0U, residualPrefetch_ = 0U;
    uint64_t futureChunk_ = 0U, weightFutureChunk_ = 0U;
    uint32_t weightFutureH_ = 0U, weightPrefetch_ = 0U, weightSequence_ = 0U, weightSlot_ = 0U;
};

template <typename T, uint32_t BM, bool FULL_M_BLOCKS>
class VectorPipeline {
    using B = MainUbLayout<T, BM>;
    static constexpr uint32_t Rows = BM / kAivPerAic;

public:
    __aicore__ inline void Init(const MegaMhcTilingData& t)
    {
        t_ = &t;
        sub_ = GetSubBlockIdx();
        xBase_ = t.coefficientStages * BM * kCoeffBytesPerToken + kResidualStages * BM * kResidualBytesPerToken;
        aBase_ = t.l1ActivationOffset;
        for (uint32_t i = 0; i < kBufferStages; ++i) {
            SetPairFlag<PIPE_MTE3>(PostFreeFlag(i), sub_);
        }
        for (uint32_t i = 0; i < kInputStages; ++i) {
            SetFlag<HardEvent::V_MTE2>(VectorEvent::kInputBase + i);
        }
        for (uint32_t i = VectorEvent::kCoeffFreeBase; i <= VectorEvent::kStatsFree; ++i) {
            SetFlag<HardEvent::MTE3_V>(i);
        }
        WaitPairFlag<PIPE_MTE3>(PairFlag::kBuffersInitialized);
        Duplicate(MakeUbTensor<T>(B::kCoeff, kBufferStages * B::kCoeffBytes / sizeof(T)), T(0),
                  kBufferStages * B::kCoeffBytes / sizeof(T));
        // Idle AIVs can finish without a main-stage V -> MTE3 handoff.
        SetFlag<HardEvent::V_MTE3>(VectorEvent::kTransient);
        WaitFlag<HardEvent::V_MTE3>(VectorEvent::kTransient);
    }
    __aicore__ inline void Start(Kernel::Tensors<T>& tensors, uint32_t beginH, uint32_t endH, uint32_t lane,
                                 uint32_t mGrid, uint32_t chunkRows)
    {
        beginH_ = beginH;
        endH_ = endH;
        futureH_ = prepareH_ = beginH;
        lane_ = lane;
        mGrid_ = mGrid;
        chunkRows_ = chunkRows;
        for (uint32_t i = 0; i < kInputStages; ++i) {
            PrefetchInput(tensors);
        }
    }
    // One ring carries X and its coefficients across M, H and chunk boundaries.
    // Its free credit is returned only after PreApply consumes shifted_prev_mix.
    __aicore__ inline void PrefetchInput(Kernel::Tensors<T>& tensors)
    {
        const auto& t = *t_;
        const uint64_t cubeRow = futureChunk_ + (futureStage_ * mGrid_ + lane_) * BM;
        if (cubeRow >= t.totalRows) {
            return;
        }
        const uint64_t row = cubeRow + sub_ * Rows;
        const uint32_t rows =
            FULL_M_BLOCKS ? Rows : (row < t.totalRows ? AscendC::Std::min(uint32_t(t.totalRows - row), Rows) : 0U);
        if (rows == 0U) {
            ++inputPrefetch_;
            Advance(futureChunk_, futureStage_, futureH_);
            return;
        }
        const uint32_t count = AscendC::Std::min(t.d - futureH_, kHiddenTile), slot = inputPrefetch_ % kInputStages;
        WaitFlag<HardEvent::V_MTE2>(VectorEvent::kInputBase + slot);
        auto input = MakeUbTensor<T>(B::kX + slot * B::kXBytes, Rows * kHiddenTile);
        auto comb = MakeUbTensor<float>(B::kComb + slot * B::kCombBytes, Rows * kCombElements);
        auto post = MakeUbTensor<float>(B::kPost + slot * B::kMixBytes, Rows * kRoutes);
        auto mix = MakeUbTensor<float>(B::kMix + slot * B::kMixBytes, Rows * kRoutes);
        if (count != kHiddenTile) {
            SetFlag<HardEvent::MTE2_V>(VectorEvent::kTransient);
            WaitFlag<HardEvent::MTE2_V>(VectorEvent::kTransient);
            Duplicate(input, T(0), Rows * kHiddenTile);
            Duplicate(comb, 0.0f, Rows * kCombElements);
            Duplicate(post, 0.0f, Rows * kRoutes);
            Duplicate(mix, 0.0f, Rows * kRoutes);
            SetFlag<HardEvent::V_MTE2>(VectorEvent::kTransient);
            WaitFlag<HardEvent::V_MTE2>(VectorEvent::kTransient);
        }
        if (rows) {
            CopyIn(input, tensors.hOut, row * t.d + futureH_, rows, count * sizeof(T), uint64_t(t.d) * sizeof(T),
                   kHiddenTile * sizeof(T), CacheMode::CACHE_MODE_DISABLE);
            if (futureH_ == beginH_) {
                Kernel::EnqueueGlobalToUb(comb, tensors.hRes, row * kCombElements, rows * kCombElements);
                Kernel::EnqueueGlobalToUb(post, tensors.hPost, row * kRoutes, rows * kRoutes);
            }
            Kernel::EnqueueGlobalToUb(mix, tensors.shiftedPrevMix, row * kRoutes, rows * kRoutes);
        }
        SetFlag<HardEvent::MTE2_V>(VectorEvent::kInputBase + slot);
        ++inputPrefetch_;
        Advance(futureChunk_, futureStage_, futureH_);
    }
    __aicore__ inline void PrepareNext(Kernel::Tensors<T>&)
    {
        const uint64_t row = prepareChunk_ + (prepareStage_ * mGrid_ + lane_) * BM;
        if (row >= t_->totalRows) {
            return;
        }
        const uint64_t subRow = row + sub_ * Rows;
        const uint32_t rows =
            FULL_M_BLOCKS ? Rows :
                            (subRow < t_->totalRows ? AscendC::Std::min(uint32_t(t_->totalRows - subRow), Rows) : 0U);
        if (rows == 0U) {
            // Keep L1 slot numbering aligned with Cube even when this AIV has no rows.
            ++inputSequence_;
            Advance(prepareChunk_, prepareStage_, prepareH_);
            return;
        }
        const uint32_t slot = inputSequence_ % kBufferStages, ndSlot = inputSequence_ % kInputStages;
        WaitFlag<HardEvent::MTE3_V>(VectorEvent::kXPackedFreeBase + slot);
        WaitFlag<HardEvent::MTE2_V>(VectorEvent::kInputBase + ndSlot);
        WaitPairFlag<PIPE_MTE3>(PairFlag::kXFree);
        if (prepareH_ == beginH_) {
            WaitFlag<HardEvent::MTE3_V>(VectorEvent::kCoeffFreeBase + slot);
            // A coefficient L1 slot lives through all H blocks of its M block.
            WaitPairFlag<PIPE_MTE3>(PairFlag::kCoeffFree);
            PreparePostCoefficients<T, Rows, kRoutes, kPostMadM, kPostMadK, kPostResidualK, kPostBf16Parts>(
                reinterpret_cast<__ubuf__ float*>(B::kComb + ndSlot * B::kCombBytes),
                reinterpret_cast<__ubuf__ float*>(B::kPost + ndSlot * B::kMixBytes),
                reinterpret_cast<__ubuf__ T*>(B::kCoeff + slot * B::kCoeffBytes));
            SetFlag<HardEvent::V_MTE3>(VectorEvent::kTransient);
            WaitFlag<HardEvent::V_MTE3>(VectorEvent::kTransient);
            DataCopy(MakeL1Tensor<T>(prepareStage_ * BM * kCoeffBytesPerToken + sub_ * B::kCoeffBytes,
                                     B::kCoeffBytes / sizeof(T)),
                     MakeUbTensor<T>(B::kCoeff + slot * B::kCoeffBytes, B::kCoeffBytes / sizeof(T)),
                     DataCopyParams{1U, static_cast<uint16_t>(B::kCoeffBytes / kDataBlockBytes), 0U, 0U});
            SetFlag<HardEvent::MTE3_V>(VectorEvent::kCoeffFreeBase + slot);
        }
        auto input = MakeUbTensor<T>(B::kX + ndSlot * B::kXBytes, Rows * kHiddenTile);
        auto packed = MakeUbTensor<T>(B::kXNz + slot * B::kXNzBytes, (Rows + kNzPaddingRows) * kHiddenTile);
        PackXToNz<T, Rows, FULL_M_BLOCKS>(reinterpret_cast<__ubuf__ T*>(input.GetPhyAddr()),
                                          reinterpret_cast<__ubuf__ T*>(packed.GetPhyAddr()), rows);
        SetFlag<HardEvent::V_MTE3>(VectorEvent::kTransient);
        WaitFlag<HardEvent::V_MTE3>(VectorEvent::kTransient);
        DataCopy(MakeL1Tensor<T>(xBase_ + (inputSequence_ % kInputStages) * kXL1Bytes + sub_ * kXL1SubblockBytes,
                                 kXL1Elements),
                 packed, DataCopyParams{kHiddenTile / kB16FractalK, Rows, kNzPaddingRows, kXL1Rows - Rows});
        SetPairFlag<PIPE_MTE3>(PairFlag::kXReady, sub_);
        SetFlag<HardEvent::MTE3_V>(VectorEvent::kXPackedFreeBase + slot);
        ++inputSequence_;
        Advance(prepareChunk_, prepareStage_, prepareH_);
    }
    __aicore__ inline void Consume(Kernel::Tensors<T>& tensors, uint64_t row, uint32_t h, uint32_t stage, uint32_t,
                                   bool firstH)
    {
        const uint32_t slot = outputSequence_ % kBufferStages, ndSlot = outputSequence_ % kInputStages;
        auto output = MakeUbTensor<T>(slot * B::kPostBytes, Rows * kProjectionK);
        if (firstH && stage == 0U) {
            WaitFlag<HardEvent::MTE3_V>(VectorEvent::kStatsFree);
        }
        const uint32_t rows =
            FULL_M_BLOCKS ? Rows : (row < t_->totalRows ? AscendC::Std::min(uint32_t(t_->totalRows - row), Rows) : 0U);
        if (rows == 0U) {
            ++outputSequence_;
            PrefetchInput(tensors);
            return;
        }
        WaitFlag<HardEvent::MTE3_V>(VectorEvent::kOutputFreeBase + slot);
#pragma unroll
        for (uint32_t block = 0; block < Rows / kPostNotifyRows; ++block) {
            WaitPairFlag<PIPE_V>(block == 0U ? PairFlag::kPostFirstReady : PairFlag::kPostSecondReady);
            auto* raw =
                reinterpret_cast<__ubuf__ bfloat16_t*>(output.GetPhyAddr()) + block * kPostNotifyRows * kProjectionK;
            auto* nz = reinterpret_cast<__ubuf__ float*>(B::kPacked + slot * B::kPackedBytes) +
                       block * kPostNotifyRows * kFp32FractalK;
            const uint32_t begin = block * kPostNotifyRows;
            if (FULL_M_BLOCKS || begin < rows) {
                CastResidualToNz<kPostNotifyRows, kHiddenTile, kRoutes, Rows, FULL_M_BLOCKS>(
                    raw, nz,
                    FULL_M_BLOCKS ? kPostNotifyRows :
                                    AscendC::Std::min(
                                        (rows - begin + kPostTokensPerMad - 1U) / kPostTokensPerMad * kPostTokensPerMad,
                                        kPostNotifyRows));
            }
        }
        WaitPairFlag<PIPE_MTE3>(PairFlag::kActivationFree);
        SetFlag<HardEvent::V_MTE3>(VectorEvent::kTransient);
        WaitFlag<HardEvent::V_MTE3>(VectorEvent::kTransient);
        DataCopy(MakeL1Tensor<float>(aBase_ + sub_ * Rows * kDataBlockBytes, BM * kProjectionK),
                 MakeUbTensor<float>(B::kPacked + slot * B::kPackedBytes, (Rows + kNzPaddingRows) * kProjectionK),
                 DataCopyParams{kProjectionK / kFp32FractalK, Rows, kNzPaddingRows, Rows});
        SetPairFlag<PIPE_MTE3>(PairFlag::kActivationReady, sub_);
        // NZ is read-only for both consumers. Publish it before PreApply so
        // the native Pre MMAD can overlap the Vector Y/statistics work.
        ApplyPreAndAccumulateSquaresFromNz<Rows, kHiddenTile, kRoutes, Rows, FULL_M_BLOCKS>(
            reinterpret_cast<__ubuf__ float*>(B::kPacked + slot * B::kPackedBytes),
            reinterpret_cast<__ubuf__ float*>(B::kStats + stage * kHcStatsStrideBytes),
            reinterpret_cast<__ubuf__ float*>(B::kMix + ndSlot * B::kMixBytes),
            reinterpret_cast<__ubuf__ bfloat16_t*>(B::kY + slot * B::kXBytes),
            reinterpret_cast<__ubuf__ float*>(B::kRms + stage * kRmsStatsStrideBytes), rows, firstH);
        SetFlag<HardEvent::V_MTE2>(VectorEvent::kInputBase + ndSlot);
        const uint32_t count = AscendC::Std::min(t_->d - h, kHiddenTile);
        if (rows) {
            SetFlag<HardEvent::V_MTE3>(VectorEvent::kTransient);
            WaitFlag<HardEvent::V_MTE3>(VectorEvent::kTransient);
            CopyOut(tensors.x2Out, row * t_->k + h, output, rows * kRoutes, count * sizeof(T),
                    uint64_t(t_->d) * sizeof(T), kHiddenTile * sizeof(T), CacheMode::CACHE_MODE_DISABLE);
            const auto& dst = t_->outputMode == Kernel::kOutputModeMxFp8 ? tensors.rms1Input : tensors.hInPrime;
            CopyOut(dst, row * t_->d + h, MakeUbTensor<T>(B::kY + slot * B::kXBytes, Rows * kHiddenTile), rows,
                    count * sizeof(T), uint64_t(t_->d) * sizeof(T), kHiddenTile * sizeof(T),
                    CacheMode::CACHE_MODE_LAST);
        }
        SetFlag<HardEvent::MTE3_V>(VectorEvent::kOutputFreeBase + slot);
        SetPairFlag<PIPE_MTE3>(PostFreeFlag(slot), sub_);
        ++outputSequence_;
        PrefetchInput(tensors);
    }
    __aicore__ inline void StoreStats(Kernel::Tensors<T>& tensors, uint64_t row, uint32_t stages, uint32_t shard,
                                      uint32_t rowStride)
    {
        if (row >= t_->totalRows) {
            return;
        }
        const uint32_t rows = FULL_M_BLOCKS ? Rows : AscendC::Std::min(uint32_t(t_->totalRows - row), Rows);
        SetFlag<HardEvent::V_MTE3>(VectorEvent::kTransient);
        WaitFlag<HardEvent::V_MTE3>(VectorEvent::kTransient);
        const uint32_t rmsBlock = AscendC::Std::max(t_->epilogueBlockM, Rows);
        const bool full = stages == 1U || row + uint64_t(stages - 1U) * rowStride + Rows <= t_->totalRows;
        if (full && rowStride % kMixWorkspaceRows == 0U) {
            CopyOut(tensors.partialRms, GetWorkspaceRowOffset(row, shard, t_->kGrid, kMixWorkspaceRows),
                    MakeUbTensor<float>(B::kStats, kMaxCoefficientStages * kHcStatsStrideBytes / kFloatBytes), stages,
                    rows * kFloatBytes, uint64_t(rowStride) * t_->kGrid * kFloatBytes, kHcStatsStrideBytes);
            CopyOut(tensors.partialRms1, GetWorkspaceRowOffset(row, shard, t_->kGrid, rmsBlock),
                    MakeUbTensor<float>(B::kRms, kMaxCoefficientStages * kRmsStatsStrideBytes / kFloatBytes), stages,
                    rows * kFloatBytes, uint64_t(rowStride) * t_->kGrid * kFloatBytes, kRmsStatsStrideBytes);
        } else {
            // Only the final stage can be partial; keep its GM writes bounded.
            for (uint32_t stage = 0U; stage < stages; ++stage) {
                const uint64_t at = row + uint64_t(stage) * rowStride;
                if (at >= t_->totalRows) {
                    break;
                }
                const uint32_t valid = AscendC::Std::min(uint32_t(t_->totalRows - at), Rows);
                CopyOut(tensors.partialRms, GetWorkspaceRowOffset(at, shard, t_->kGrid, kMixWorkspaceRows),
                        MakeUbTensor<float>(B::kStats + stage * kHcStatsStrideBytes, kHcStatsStrideBytes / kFloatBytes),
                        1U, valid * kFloatBytes, valid * kFloatBytes, valid * kFloatBytes);
                CopyOut(tensors.partialRms1, GetWorkspaceRowOffset(at, shard, t_->kGrid, rmsBlock),
                        MakeUbTensor<float>(B::kRms + stage * kRmsStatsStrideBytes, kRmsStatsStrideBytes / kFloatBytes),
                        1U, valid * kFloatBytes, valid * kFloatBytes, valid * kFloatBytes);
            }
        }
    }
    __aicore__ inline void PublishStats()
    {
        // Stats UB is reused at the next chunk; keep it live until MTE3 retires.
        SetFlag<HardEvent::MTE3_V>(VectorEvent::kStatsFree);
    }
    __aicore__ inline void End()
    {
        for (uint32_t slot = 0; slot < kInputStages; ++slot) {
            WaitPairFlag<PIPE_MTE3>(PairFlag::kXFree);
            WaitFlag<HardEvent::V_MTE2>(VectorEvent::kInputBase + slot);
        }
        for (uint32_t slot = VectorEvent::kCoeffFreeBase; slot <= VectorEvent::kStatsFree; ++slot) {
            WaitFlag<HardEvent::MTE3_V>(slot);
        }
        for (uint32_t slot = 0U; slot < t_->coefficientStages; ++slot) {
            WaitPairFlag<PIPE_MTE3>(PairFlag::kCoeffFree);
        }
        WaitPairFlag<PIPE_MTE3>(PairFlag::kActivationFree);
        SetPairFlag<PIPE_MTE3>(PairFlag::kXReady, sub_);
        SetPairFlag<PIPE_MTE3>(PairFlag::kActivationReady, sub_);
    }

private:
    __aicore__ inline void Advance(uint64_t& chunk, uint32_t& stage, uint32_t& h)
    {
        ++stage;
        if (stage == t_->coefficientStages || chunk + (stage * mGrid_ + lane_) * BM >= t_->totalRows) {
            stage = 0U;
            h += kHiddenTile;
            if (h >= endH_) {
                h = beginH_;
                chunk += chunkRows_;
            }
        }
    }
    const MegaMhcTilingData* t_;
    uint32_t sub_, xBase_, aBase_, inputSequence_ = 0U, outputSequence_ = 0U, inputPrefetch_ = 0U;
    uint32_t beginH_, endH_, lane_, mGrid_, chunkRows_, futureH_, prepareH_;
    uint32_t futureStage_ = 0U, prepareStage_ = 0U;
    uint64_t futureChunk_ = 0U, prepareChunk_ = 0U;
};

// Completed chunks use alternating notification IDs. Every AIV publishes its
// statistics after paired FIX completion; epilogue consumers wait for all shards.
__aicore__ inline void PublishChunk(uint32_t chunk)
{
    const uint32_t flag = GlobalFlag::kChunkReadyBase + (chunk & (kBufferStages - 1U));
    if ASCEND_IS_AIC {
        SetBothPairFlags<PIPE_FIX>(flag);
    }
    if ASCEND_IS_AIV {
        WaitPairFlag<PIPE_MTE3>(flag);
        CrossCoreSetFlag<kGlobalSyncMode, PIPE_MTE3>(flag);
    }
}
template <typename T>
__aicore__ inline void FinishChunk(Kernel::Tensors<T>& tensors, const MegaMhcTilingData& t, uint32_t chunk,
                                   uint32_t chunkRows, CachedEpilogue<T>& cached)
{
    if ASCEND_IS_AIV {
        CrossCoreWaitFlag<kGlobalSyncMode, PIPE_MTE2>(GlobalFlag::kChunkReadyBase + (chunk & (kBufferStages - 1U)));
        // Admit another completed global task range without draining older work.
        if (tensors.hasShiftedPrevMix) {
            cached.Admit(uint64_t(chunk) * chunkRows, uint64_t(chunk + 1U) * chunkRows);
        }
    }
}

template <typename T, bool WITH_MID, uint32_t BM, bool FULL_M_BLOCKS>
__aicore__ inline void RunPipeline(Kernel::Tensors<T>& tensors, const MegaMhcTilingData& t,
                                   const GlobalTensor<float>& weights, TPipe* epiloguePipe)
{
    static_assert(!WITH_MID && IsSameType<T, bfloat16_t>::value);
    constexpr uint32_t kBlockRows = BM;
    CubePipeline<T, BM, FULL_M_BLOCKS> cube;
    VectorPipeline<T, BM, FULL_M_BLOCKS> vector;
    CachedEpilogue<T> epilogue;
    TBuf<TPosition::VECCALC> epiloguePrefix;
    if ASCEND_IS_AIV {
        epiloguePipe->InitBuffer(epiloguePrefix, t.mainUbBytes);
        epilogue.Init(tensors, t, epiloguePipe);
        vector.Init(t);
    }
    if ASCEND_IS_AIC {
        cube.Init(t);
    }
    uint32_t pair = 0U;
    if ASCEND_IS_AIC {
        pair = GetBlockIdx();
    }
    if ASCEND_IS_AIV {
        pair = GetBlockIdx() / kAivPerAic;
    }
    const uint32_t mGrid = t.activeAiv / kAivPerAic / t.kGrid;
    const uint32_t shard = pair / mGrid, lane = pair % mGrid;
    const uint32_t hiddenBlocks = (t.d + kHiddenTile - 1U) / kHiddenTile;
    const uint32_t beginH = (hiddenBlocks * shard / t.kGrid) * kHiddenTile;
    const uint32_t endH = (hiddenBlocks * (shard + 1U) / t.kGrid) * kHiddenTile;
    const uint32_t chunkRows = mGrid * t.coefficientStages * kBlockRows;
    if ASCEND_IS_AIC {
        cube.Start(tensors, beginH, endH, lane, mGrid, chunkRows);
        cube.StartWeights(weights);
        for (uint32_t slot = 0U; slot < kResidualStages; ++slot) {
            if (slot < t.weightStages) {
                cube.PrefetchWeights(weights);
            }
            cube.Prefetch(tensors);
        }
    }
    if ASCEND_IS_AIV {
        vector.Start(tensors, beginH, endH, lane, mGrid, chunkRows);
        vector.PrepareNext(tensors);
    }
    uint32_t subOffset = 0U;
    if ASCEND_IS_AIV {
        subOffset = GetSubBlockIdx() * (kBlockRows / kAivPerAic);
    }
    for (uint64_t chunk = 0; chunk < t.totalRows; chunk += chunkRows) {
        const uint32_t validStages =
            chunk + lane * kBlockRows < t.totalRows ?
                AscendC::Std::min(
                    t.coefficientStages,
                    uint32_t((t.totalRows - 1U - chunk - lane * kBlockRows) / (mGrid * kBlockRows) + 1U)) :
                0U;
        const bool crossH = kBlockRows == kSmallBlockRows || validStages == 1U;
        uint32_t completed = 0U;
        int32_t previous = -1;
        for (uint32_t h = beginH; h < endH; h += kHiddenTile) {
            previous = -1;
            for (uint32_t stage = 0; stage < validStages; ++stage) {
                const uint64_t row = chunk + (stage * mGrid + lane) * kBlockRows;
                if ASCEND_IS_AIC {
                    cube.Post(tensors, row, h, stage);
                    if (previous >= 0) {
                        const uint64_t previousRow = chunk + (uint32_t(previous) * mGrid + lane) * kBlockRows;
                        cube.Project(previous, previousRow, h, false, true, crossH || stage + 1U < validStages,
                                     uint32_t(previous) + (crossH ? 1U : 2U) >= validStages, weights);
                    } else if (crossH && h > beginH) {
                        const uint64_t previousRow = chunk + ((validStages - 1U) * mGrid + lane) * kBlockRows;
                        cube.Project(validStages - 1U, previousRow, h - kHiddenTile, true, true, true, true, weights);
                    }
                }
                if ASCEND_IS_AIV {
                    vector.PrepareNext(tensors);
                    if (completed != kChunkAdmissionDelay) {
                        epilogue.Step();
                    }
                    vector.Consume(tensors, row + subOffset, h, stage, shard, h == beginH);
                }
                ++completed;
                if (chunk && completed == kChunkAdmissionDelay) {
                    FinishChunk(tensors, t, chunk / chunkRows - 1U, chunkRows, epilogue);
                }
                previous = stage;
            }
            if ASCEND_IS_AIC {
                if (previous >= 0 && !crossH) {
                    const uint64_t previousRow = chunk + (uint32_t(previous) * mGrid + lane) * kBlockRows;
                    cube.Project(previous, previousRow, h, true, false, true, false, weights);
                }
            }
        }
        if ASCEND_IS_AIC {
            if (crossH && validStages) {
                const uint64_t previousRow = chunk + ((validStages - 1U) * mGrid + lane) * kBlockRows;
                cube.Project(validStages - 1U, previousRow, endH - kHiddenTile, true, true, true, true, weights);
            }
        }
        if (chunk && completed < kChunkAdmissionDelay) {
            FinishChunk(tensors, t, chunk / chunkRows - 1U, chunkRows, epilogue);
        }
        if ASCEND_IS_AIV {
            if (validStages) {
                vector.StoreStats(tensors, chunk + lane * kBlockRows + subOffset, validStages, shard,
                                  mGrid * kBlockRows);
            }
            if (validStages) {
                vector.PublishStats();
            }
            if (chunk + chunkRows >= t.totalRows) {
                CrossCoreSetFlag<kGlobalSyncMode, PIPE_MTE3>(GlobalFlag::kMainVectorDone);
            }
        }
        if ASCEND_IS_AIC {
            for (uint32_t stage = 0; stage < validStages; ++stage) {
                const uint64_t row = chunk + (stage * mGrid + lane) * kBlockRows;
                cube.Store(tensors, row, stage, shard);
            }
        }
        PublishChunk(chunk / chunkRows);
        if ASCEND_IS_AIV {
            epilogue.Step();
        }
    }
    if ASCEND_IS_AIC {
        cube.End();
    }
    if ASCEND_IS_AIV {
        vector.End();
        const uint32_t last = (t.totalRows - 1U) / chunkRows;
        // The main UB is now free; final full Norm tasks can borrow it.
        CrossCoreWaitFlag<kGlobalSyncMode, PIPE_MTE2>(GlobalFlag::kMainVectorDone);
        // Leave full final tasks unprefetched so DrainNorm can load and apply
        // them as blocks after the main UB has become available.
        epilogue.AdmitNorm(uint64_t(last) * chunkRows, uint64_t(last + 1U) * chunkRows, false);
        epilogue.DrainNorm();
        CrossCoreWaitFlag<kGlobalSyncMode, PIPE_MTE2>(GlobalFlag::kChunkReadyBase + (last & (kBufferStages - 1U)));
        epilogue.AdmitMix(uint64_t(last) * chunkRows, uint64_t(last + 1U) * chunkRows);
        epilogue.End();
    }
}
template <typename T, bool WITH_MID, bool WITH_RMS0, bool FULL_M_BLOCKS, uint32_t BM>
__aicore__ inline void Run(Kernel::Tensors<T>& tensors, const MegaMhcTilingData& t, __gm__ uint8_t*)
{
    static_assert(!WITH_MID && !WITH_RMS0);
    static_assert(BM == kSmallBlockRows || BM == kLargeBlockRows);
    InitSocState();
    if ASCEND_IS_AIV {
        TPipe pipe;
        RunPipeline<T, false, BM, FULL_M_BLOCKS>(tensors, t, tensors.phi, &pipe);
    }
    if ASCEND_IS_AIC {
        RunPipeline<T, false, BM, FULL_M_BLOCKS>(tensors, t, tensors.phi, nullptr);
    }
}
} // namespace MegaMhc::Streaming
