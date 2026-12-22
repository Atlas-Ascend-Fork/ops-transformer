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

#include "chunk_kda_fwd_prepare_common.h"

namespace KdaPrepare::Arch22 {

template <uint32_t Gate, class GateT, class BetaT>
class ChunkKdaFwdPrepareVec {
    const PrepareKernelArgs& args_;
    TPipe* pipe_ = nullptr;
    uint32_t core_ = 0;
    uint32_t lane_ = 0;
    TBuf<TPosition::VECCALC> ub_;
    LocalTensor<InputT> q_;
    LocalTensor<InputT> k_;
    LocalTensor<InputT> v_;
    LocalTensor<uint8_t> triangle_;
    LocalTensor<float> g_;
    LocalTensor<float> work_;
    LocalTensor<float> small_;
    LocalTensor<float> beta_;
    LocalTensor<float> bias_;
    LocalTensor<float> blocks_;
    PrepareWorkItem workItem_{};
    int64_t laneBase_ = 0;
    bool aLogCached_ = false;

    template <class T>
    __aicore__ inline void BindTensor(LocalTensor<T>& dst, const LocalTensor<uint8_t>& allocation, uint32_t offset,
                                      uint32_t bytes)
    {
        TBuffAddr address{};
        address.logicPos = static_cast<uint8_t>(TPosition::VECCALC);
        address.bufferHandle = allocation.GetBufferHandle();
        address.bufferAddr = static_cast<uint32_t>(allocation.GetPhyAddr()) + offset;
        address.dataLen = bytes;
        dst.SetAddr(address);
        // Materialize all descriptor fields before cross-stage scalar readers.
        volatile TBuffAddr& stored = dst.address_;
        stored.dataLen = address.dataLen;
        stored.bufferAddr = address.bufferAddr;
        stored.bufferHandle = address.bufferHandle;
        stored.logicPos = address.logicPos;
        dst.SetShapeInfo(ShapeInfo{});
    }

    template <class T>
    __aicore__ inline void ReadGm(LocalTensor<T> dst, GM_ADDR ptr, int64_t offset, uint32_t rows, uint32_t width,
                                  uint32_t heads, bool tokenMajor = false, bool streaming = false,
                                  uint32_t paddedWidth = 0, bool waitVector = true)
    {
        if (waitVector) {
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        }
        DataCopyExtParams copyParams{static_cast<uint16_t>(rows), static_cast<uint32_t>(width * sizeof(T)),
                                     static_cast<uint32_t>(tokenMajor ? (heads - 1) * width * sizeof(T) : 0),
                                     static_cast<uint32_t>(paddedWidth ? (paddedWidth - width) * sizeof(T) / 32 : 0),
                                     0};
        DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        GlobalTensor<T> source;
        source.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(ptr) + offset);
        if (streaming) {
            source.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        }
        DataCopyPad(dst, source, copyParams, padParams);
    }

    __aicore__ inline void DrainStores()
    {
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    }

    template <class T>
    __aicore__ inline void StoreGm(GM_ADDR ptr, int64_t offset, LocalTensor<T> src, uint32_t count)
    {
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
        GlobalTensor<T> dst;
        dst.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(ptr) + offset);
        DataCopyPad(dst, src, copyParams);
    }

    template <class T>
    __aicore__ inline void WriteGm(GM_ADDR ptr, int64_t offset, LocalTensor<T> src, uint32_t count, bool drain = true,
                                   bool waitVector = true)
    {
        if (waitVector) {
            SyncVToMte3();
        }
        StoreGm(ptr, offset, src, count);
        if (drain) {
            DrainStores();
        }
    }

    __aicore__ inline void RowMultiply(LocalTensor<float> dst, LocalTensor<float> src, LocalTensor<float> broadcast,
                                       uint32_t rows, uint32_t width)
    {
        BinaryRepeatParams params{1,
                                  1,
                                  0,
                                  static_cast<uint8_t>(width / Shape::kVectorBlockFp32),
                                  static_cast<uint8_t>(width / Shape::kVectorBlockFp32),
                                  1};
        Mul(dst, src, broadcast, Shape::kHalfHeadDim, rows, params);
        if (width == Shape::kHeadDim) {
            Mul(dst[Shape::kHalfHeadDim], src[Shape::kHalfHeadDim], broadcast, Shape::kHalfHeadDim, rows, params);
        }
        SyncVBarrier();
    }

    template <uint8_t DstStride, uint8_t LhsStride, uint8_t RhsStride, uint8_t Repeats>
    __aicore__ inline void CompensatedPrefixPair(uint32_t dst, uint32_t lhs, uint32_t rhs)
    {
        // work_[0, 8192): low prefix residuals; three 8x128 FP32 temporaries occupy [8192, 11264).
        auto sum = work_[8192];
        auto virtualB = work_[9216];
        auto error = work_[10240];
        for (uint32_t half = 0; half < Shape::kHeadDim; half += 64) {
            Add(sum[half], g_[lhs + half], g_[rhs + half], 64, Repeats, {1, 1, 1, 16, LhsStride, RhsStride});
        }
        SyncVBarrier();
        for (uint32_t half = 0; half < Shape::kHeadDim; half += 64) {
            Sub(virtualB[half], sum[half], g_[lhs + half], 64, Repeats, {1, 1, 1, 16, 16, LhsStride});
        }
        SyncVBarrier();
        for (uint32_t half = 0; half < Shape::kHeadDim; half += 64) {
            Sub(error[half], sum[half], virtualB[half], 64, Repeats, {1, 1, 1, 16, 16, 16});
        }
        SyncVBarrier();
        for (uint32_t half = 0; half < Shape::kHeadDim; half += 64) {
            Sub(error[half], g_[lhs + half], error[half], 64, Repeats, {1, 1, 1, 16, LhsStride, 16});
        }
        SyncVBarrier();
        for (uint32_t half = 0; half < Shape::kHeadDim; half += 64) {
            Sub(virtualB[half], g_[rhs + half], virtualB[half], 64, Repeats, {1, 1, 1, 16, RhsStride, 16});
        }
        SyncVBarrier();
        for (uint32_t half = 0; half < Shape::kHeadDim; half += 64) {
            Add(error[half], error[half], virtualB[half], 64, Repeats, {1, 1, 1, 16, 16, 16});
        }
        SyncVBarrier();
        for (uint32_t half = 0; half < Shape::kHeadDim; half += 64) {
            Add(work_[dst + half], work_[lhs + half], work_[rhs + half], 64, Repeats,
                {1, 1, 1, DstStride, LhsStride, RhsStride});
        }
        SyncVBarrier();
        for (uint32_t half = 0; half < Shape::kHeadDim; half += 64) {
            Add(work_[dst + half], work_[dst + half], error[half], 64, Repeats, {1, 1, 1, DstStride, DstStride, 16});
        }
        SyncVBarrier();
        for (uint32_t half = 0; half < Shape::kHeadDim; half += 64) {
            Adds(g_[dst + half], sum[half], 0.0F, 64, Repeats, {1, 1, DstStride, 16});
        }
        SyncVBarrier();
    }

    __aicore__ inline float ResolveGateAlpha()
    {
        if (!args_.tiling.hasALog) {
            return 1.0F;
        }
        if (aLogCached_) {
            return small_.GetValue(UbLayout::kALogCacheSmall + workItem_.head[lane_]);
        }
        Exp(small_[UbLayout::kALogSingleSmall], small_[UbLayout::kALogSingleSmall], 1);
        SyncVBarrier();
        SyncVToS();
        const float alpha = small_.GetValue(UbLayout::kALogSingleSmall);
        SyncSToV();
        SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
        return alpha;
    }

    __aicore__ inline void ApplyGateActivation(uint32_t count)
    {
        if constexpr (Gate == 0) {
            return;
        }
        const float alpha = ResolveGateAlpha();
        if (args_.tiling.hasDtBias) {
            BinaryRepeatParams params{1, 1, 1, Shape::kRowFp32BlockStride, Shape::kRowFp32BlockStride, 0};
            Add(g_, g_, bias_, Shape::kHalfHeadDim, workItem_.rows, params);
            Add(g_[Shape::kHalfHeadDim], g_[Shape::kHalfHeadDim], bias_[Shape::kHalfHeadDim], Shape::kHalfHeadDim,
                workItem_.rows, params);
            SyncVBarrier();
        }
        if constexpr (Gate == 2) {
            Muls(work_, g_, -alpha, count);
            SyncVBarrier();
            Exp(work_, work_, count);
            SyncVBarrier();
            Adds(work_, work_, 1.0F, count);
            SyncVBarrier();
            Duplicate(g_, args_.tiling.lowerBound, count);
            SyncVBarrier();
            Div(g_, g_, work_, count);
            SyncVBarrier();
        } else {
            // Compensated log1p(exp(-abs(x))) preserves small softplus increments.
            for (uint32_t begin = 0; begin < workItem_.rows; begin += Shape::kHalfChunkRows) {
                const uint32_t span =
                    workItem_.rows - begin < Shape::kHalfChunkRows ? workItem_.rows - begin : Shape::kHalfChunkRows;
                const uint32_t n = span * Shape::kHeadDim;
                auto x = g_[begin * Shape::kHeadDim];
                auto u = work_;
                auto sum = work_[Shape::kChunkMatrixElems];
                auto residual = q_[Shape::kTileMatrixElems].template ReinterpretCast<float>();
                Abs(u, x, n);
                SyncVBarrier();
                Muls(u, u, -1.0F, n);
                SyncVBarrier();
                Exp(u, u, n);
                SyncVBarrier();
                Adds(sum, u, 1.0F, n);
                SyncVBarrier();
                Adds(residual, sum, -1.0F, n);
                SyncVBarrier();
                Sub(residual, u, residual, n);
                SyncVBarrier();
                Div(residual, residual, sum, n);
                SyncVBarrier();
                Ln(u, sum, n);
                SyncVBarrier();
                Add(u, u, residual, n);
                SyncVBarrier();
                Maxs(x, x, 0.0F, n);
                SyncVBarrier();
                Add(u, u, x, n);
                SyncVBarrier();
                Muls(x, u, -alpha, n);
                SyncVBarrier();
            }
        }
    }

    __aicore__ inline void ComputeGatePrefix()
    {
        const uint32_t count = workItem_.rows * Shape::kHeadDim;
        ApplyGateActivation(count);
        if (args_.tiling.validKDim < Shape::kHeadDim) {
            for (uint32_t row = 0; row < Shape::kChunkRows; ++row) {
                Duplicate(g_[row * Shape::kHeadDim + args_.tiling.validKDim], 0.0F,
                          Shape::kHeadDim - args_.tiling.validKDim);
            }
            SyncVBarrier();
        }
        if constexpr (Gate == 0 && sizeof(GateT) == sizeof(float)) {
            Duplicate(work_, 0.0F, Shape::kTileMatrixElems);
            SyncVBarrier();
            for (uint32_t row = 1; row < Shape::kPrefixBlockRows; ++row) {
                CompensatedPrefixPair<Shape::kPrefixBlockStride, Shape::kPrefixBlockStride, Shape::kPrefixBlockStride,
                                      Shape::kPrefixBlockRows>(row * Shape::kHeadDim, row * Shape::kHeadDim,
                                                               (row - 1) * Shape::kHeadDim);
            }
            for (uint32_t block = 1; block < Shape::kPrefixBlockRows; ++block) {
                const uint32_t blockEnd = (block + 1) * Shape::kPrefixBlockRows - 1;
                const uint32_t prevEnd = block * Shape::kPrefixBlockRows - 1;
                CompensatedPrefixPair<Shape::kRowFp32BlockStride, Shape::kRowFp32BlockStride,
                                      Shape::kRowFp32BlockStride, 1>(
                    blockEnd * Shape::kHeadDim, blockEnd * Shape::kHeadDim, prevEnd * Shape::kHeadDim);
            }
            for (uint32_t block = 1; block < Shape::kPrefixBlockRows; ++block) {
                const uint32_t blockStart = block * Shape::kPrefixBlockRows;
                const uint32_t prevEnd = blockStart - 1;
                CompensatedPrefixPair<Shape::kRowFp32BlockStride, Shape::kRowFp32BlockStride, 0,
                                      Shape::kPrefixCarryRows>(blockStart * Shape::kHeadDim,
                                                               blockStart * Shape::kHeadDim, prevEnd * Shape::kHeadDim);
            }
            Add(g_, g_, work_, Shape::kTileMatrixElems);
            SyncVBarrier();
        } else {
            BinaryRepeatParams localParams{
                1, 1, 1, Shape::kPrefixBlockStride, Shape::kPrefixBlockStride, Shape::kPrefixBlockStride};
            for (uint32_t r = 1; r < Shape::kPrefixBlockRows; ++r) {
                Add(g_[r * Shape::kHeadDim], g_[r * Shape::kHeadDim], g_[(r - 1) * Shape::kHeadDim],
                    Shape::kHalfHeadDim, Shape::kPrefixBlockRows, localParams);
                Add(g_[r * Shape::kHeadDim + Shape::kHalfHeadDim], g_[r * Shape::kHeadDim + Shape::kHalfHeadDim],
                    g_[(r - 1) * Shape::kHeadDim + Shape::kHalfHeadDim], Shape::kHalfHeadDim, Shape::kPrefixBlockRows,
                    localParams);
                SyncVBarrier();
            }
            for (uint32_t block = 1; block < Shape::kPrefixBlockRows; ++block) {
                const uint32_t last = (block + 1) * Shape::kPrefixBlockRows - 1;
                const uint32_t previous = block * Shape::kPrefixBlockRows - 1;
                Add(g_[last * Shape::kHeadDim], g_[last * Shape::kHeadDim], g_[previous * Shape::kHeadDim],
                    Shape::kHeadDim);
                SyncVBarrier();
            }
            BinaryRepeatParams carryParams{1, 1, 1, Shape::kRowFp32BlockStride, Shape::kRowFp32BlockStride, 0};
            for (uint32_t block = 1; block < Shape::kPrefixBlockRows; ++block) {
                const uint32_t first = block * Shape::kPrefixBlockRows;
                const uint32_t previous = first - 1;
                Add(g_[first * Shape::kHeadDim], g_[first * Shape::kHeadDim], g_[previous * Shape::kHeadDim],
                    Shape::kHalfHeadDim, Shape::kPrefixCarryRows, carryParams);
                Add(g_[first * Shape::kHeadDim + Shape::kHalfHeadDim],
                    g_[first * Shape::kHeadDim + Shape::kHalfHeadDim],
                    g_[previous * Shape::kHeadDim + Shape::kHalfHeadDim], Shape::kHalfHeadDim, Shape::kPrefixCarryRows,
                    carryParams);
            }
            SyncVBarrier();
        }
        Muls(g_, g_, KdaMath::kRcpLn2, count);
        SyncVBarrier();
    }

    __aicore__ inline void ComputeClampedExp2(LocalTensor<float> factor, uint32_t count, float lower, float upper)
    {
        Maxs(factor, factor, lower, count);
        SyncVBarrier();
        Mins(factor, factor, upper, count);
        SyncVBarrier();
        Muls(factor, factor, KdaMath::kLn2, count);
        SyncVBarrier();
        Exp(factor, factor, count);
        SyncVBarrier();
    }

    __aicore__ inline void ComputeGateDifference(LocalTensor<float> dst, uint32_t begin, uint32_t reference,
                                                 uint32_t rows, bool negative, bool fence = true)
    {
        BinaryRepeatParams params{1,
                                  1,
                                  1,
                                  Shape::kRowFp32BlockStride,
                                  static_cast<uint8_t>(negative ? 0 : Shape::kRowFp32BlockStride),
                                  static_cast<uint8_t>(negative ? Shape::kRowFp32BlockStride : 0)};
        for (uint32_t half = 0; half < Shape::kHeadHalves; ++half) {
            auto x = g_[begin * Shape::kHeadDim + Shape::kHalfHeadDim * half];
            auto ref = g_[reference * Shape::kHeadDim + Shape::kHalfHeadDim * half];
            if (negative) {
                Sub(dst[Shape::kHalfHeadDim * half], ref, x, Shape::kHalfHeadDim, rows, params);
            } else {
                Sub(dst[Shape::kHalfHeadDim * half], x, ref, Shape::kHalfHeadDim, rows, params);
            }
        }
        if (fence) {
            SyncVBarrier();
        }
    }

    __aicore__ inline LocalTensor<InputT> KMinusStagingBuffer(uint32_t band)
    {
        if (band < Shape::kHeadHalves) {
            return v_[band * (Shape::kBandRows * Shape::kHeadDim)];
        }
        if (band == Shape::kHeadHalves) {
            return q_[Shape::kTileMatrixElems];
        }
        return k_[Shape::kTileMatrixElems];
    }

    __aicore__ inline void KeepTriangleMask(LocalTensor<float> values, LocalTensor<uint8_t> mask, uint32_t count)
    {
        if ASCEND_IS_AIV {
            SetMaskCount();
            SetVectorMask<float>(0, count);
            vsel(reinterpret_cast<__ubuf__ float*>(values.GetPhyAddr()),
                 reinterpret_cast<__ubuf__ float*>(values.GetPhyAddr()),
                 reinterpret_cast<__ubuf__ uint8_t*>(mask.GetPhyAddr()), 1, 1, 1, 1, 8, 8, 8,
                 static_cast<uint8_t>(SELMODE::VSEL_TENSOR_SCALAR_MODE));
            ResetMask();
            SetMaskNorm();
        }
    }

    __aicore__ inline void SolveDiagonalTriangularInverse32()
    {
        ReadGm(v_, args_.workspace + laneBase_ + WorkspaceLayout::kIdentityMatrix, 0, 1, Shape::kChunkMatrixElems, 1,
               false);
        SyncMte2ToV();
        auto inverse = work_;
        UnaryRepeatParams packParams{1, 1, 4, 4};
        Cast(inverse, v_, RoundMode::CAST_NONE, Shape::kHalfChunkRows, Shape::kHalfChunkRows, packParams);
        Cast(inverse[Shape::kQuadrantElems], v_[Shape::kHalfChunkRows * Shape::kChunkRows + Shape::kHalfChunkRows],
             RoundMode::CAST_NONE, Shape::kHalfChunkRows, Shape::kHalfChunkRows, packParams);
        SyncVBarrier();

        auto indices = small_[UbLayout::kInverseGatherIndexSmall].template ReinterpretCast<int32_t>();
        auto batchIndices = work_[2048].template ReinterpretCast<int32_t>();
        auto gathered = work_[Shape::kChunkMatrixElems];
        auto rowCopies = small_[1536];
        const uint32_t steps = workItem_.rows < Shape::kHalfChunkRows ? workItem_.rows - 1 : Shape::kHalfChunkRows - 1;
        DrainStores();
        auto coefficients =
            ub_.template GetWithOffset<float>((UbLayout::kG - UbLayout::kQ) / Shape::kFp32Bytes, UbLayout::kQ);
        if (steps != 0) {
            for (uint32_t k = 0; k < steps; ++k) {
                Adds(batchIndices[k * Shape::kChunkRows], indices, static_cast<int32_t>(k * Shape::kFp32Bytes),
                     Shape::kChunkRows);
            }
            SyncVBarrier();
            Gather(gathered, g_, batchIndices.template ReinterpretCast<uint32_t>(), 0, Shape::kChunkRows * steps);
            SyncVBarrier();
            Brcb(coefficients, gathered, static_cast<uint8_t>(Shape::kVectorBlockFp32 * steps),
                 {1, Shape::kVectorBlockFp32});
            SyncVBarrier();
        }
        for (uint32_t k = 0; k < steps; ++k) {
            auto current = coefficients[k * (Shape::kChunkRows * Shape::kVectorBlockFp32)];
            UnaryRepeatParams copyParams{1, 1, 4, Shape::kPrefixBlockStride};
            Adds(rowCopies, inverse[k * Shape::kHalfChunkRows], 0.0F, Shape::kHalfChunkRows, Shape::kHeadHalves,
                 copyParams);
            SyncVBarrier();
            BinaryRepeatParams updateParams{1, 1, 0, 4, 0, 1};
            const uint32_t first = k + 1;
            const uint32_t remaining = (Shape::kHalfChunkRows - 1) - k;
            MulAddDst(inverse[first * Shape::kHalfChunkRows], rowCopies, current[first * Shape::kVectorBlockFp32],
                      Shape::kHalfChunkRows, remaining, updateParams);
            if (workItem_.rows > Shape::kHalfChunkRows) {
                MulAddDst(inverse[Shape::kQuadrantElems + first * Shape::kHalfChunkRows],
                          rowCopies[Shape::kHalfChunkRows],
                          current[Shape::kHalfChunkRows * Shape::kVectorBlockFp32 + first * Shape::kVectorBlockFp32],
                          Shape::kHalfChunkRows, remaining, updateParams);
            }
            SyncVBarrier();
        }
        Cast(v_, inverse, RoundMode::CAST_RINT, Shape::kHalfChunkRows, Shape::kHalfChunkRows, packParams);
        Cast(v_[Shape::kHalfChunkRows * Shape::kChunkRows + Shape::kHalfChunkRows], inverse[Shape::kQuadrantElems],
             RoundMode::CAST_RINT, Shape::kHalfChunkRows, Shape::kHalfChunkRows, packParams);
        SyncVBarrier();
        WriteGm(args_.workspace + laneBase_ + WorkspaceLayout::kPayload, 0, v_, Shape::kChunkMatrixElems, false, true);
        WriteGm(args_.akk,
                HeadMajorOffset(args_.tiling, workItem_, workItem_.head[lane_], args_.tiling.valueHeadNum,
                                Shape::kChunkRows),
                v_, workItem_.rows * Shape::kChunkRows, false, false);
        DrainStores();
    }

    __aicore__ inline void SolveFullTriangularInverse64()
    {
        ReadGm(v_, args_.workspace + laneBase_ + WorkspaceLayout::kIdentityMatrix, 0, 1, Shape::kChunkMatrixElems, 1,
               false);
        SyncMte2ToV();
        auto inverse = work_;
        Cast(inverse, v_, RoundMode::CAST_NONE, Shape::kChunkMatrixElems);
        SyncVBarrier();

        auto indices = small_[UbLayout::kInverseGatherIndexSmall].template ReinterpretCast<int32_t>();
        auto batchIndices = work_[Shape::kChunkMatrixElems].template ReinterpretCast<int32_t>();
        auto gathered = work_[5120];
        auto rowCopy = small_[1536];
        DrainStores();
        auto coefficients =
            ub_.template GetWithOffset<float>((UbLayout::kK - UbLayout::kQ) / Shape::kFp32Bytes, UbLayout::kQ);
        const uint32_t steps = workItem_.rows - 1;
        for (uint32_t begin = 0; begin < steps; begin += Shape::kInverseStepBatch) {
            const uint32_t count = steps - begin < Shape::kInverseStepBatch ? steps - begin : Shape::kInverseStepBatch;
            for (uint32_t k = 0; k < count; ++k) {
                Adds(batchIndices[k * Shape::kChunkRows], indices,
                     static_cast<int32_t>((begin + k) * Shape::kFp32Bytes), Shape::kChunkRows);
            }
            SyncVBarrier();
            Gather(gathered, g_, batchIndices.template ReinterpretCast<uint32_t>(), 0, Shape::kChunkRows * count);
            SyncVBarrier();
            Brcb(coefficients, gathered, static_cast<uint8_t>(Shape::kVectorBlockFp32 * count),
                 {1, Shape::kVectorBlockFp32});
            SyncVBarrier();
            for (uint32_t step = 0; step < count; ++step) {
                const uint32_t k = begin + step;
                const uint32_t first = k + 1;
                Adds(rowCopy, inverse[k * Shape::kChunkRows], 0.0F, Shape::kChunkRows);
                SyncVBarrier();
                BinaryRepeatParams updateParams{1, 1, 0, Shape::kVectorBlockFp32, 0, 1};
                MulAddDst(inverse[first * Shape::kChunkRows], rowCopy,
                          coefficients[step * (Shape::kChunkRows * Shape::kVectorBlockFp32) +
                                       first * Shape::kVectorBlockFp32],
                          Shape::kChunkRows, Shape::kFullInverseMaxSteps - k, updateParams);
                SyncVBarrier();
            }
        }
        Cast(v_, inverse, RoundMode::CAST_RINT, Shape::kChunkMatrixElems);
        SyncVBarrier();
        WriteGm(args_.workspace + laneBase_ + WorkspaceLayout::kPayload, 0, v_, Shape::kChunkMatrixElems, false, true);
        WriteGm(args_.akk,
                HeadMajorOffset(args_.tiling, workItem_, workItem_.head[lane_], args_.tiling.valueHeadNum,
                                Shape::kChunkRows),
                v_, workItem_.rows * Shape::kChunkRows, false, false);
        DrainStores();
    }

    // Stage 1 (sync-free): Load q/k/g/beta, compute log2 gate prefix sum G, and build banded score payload.
    // Formula: G_{t,:} = sum_{tau=0..t} (1/ln2) * g_act(tau, :) -> gk; for 16-row band b with midpoint m_b,
    //   Q^+_t = q_t * 2^{G_t - G_{m_b}},  K^+_t = k_t * 2^{G_t - G_{m_b}},  K^-_{b,j} = k_j * 2^{G_{m_b} - G_j}
    __aicore__ inline void StageComputeGatePrefixAndScorePayload()
    {
        if (workItem_.rows < Shape::kChunkRows || args_.tiling.validKDim < Shape::kHeadDim) {
            Duplicate(q_, InputT(0), Shape::kTileMatrixElems);
            Duplicate(k_, InputT(0), Shape::kTileMatrixElems);
            Duplicate(g_, 0.0F, Shape::kTileMatrixElems);
            Duplicate(beta_, 0.0F, Shape::kChunkRows);
        }
        SyncVBarrier();

        const auto& tiling = args_.tiling;
        const uint32_t head = workItem_.head[lane_];
        const uint32_t qkHead = workItem_.qkHead[lane_];
        ReadGm(q_, args_.q, QkvInputOffset(tiling, workItem_, qkHead, tiling.qkHeadNum, tiling.validKDim),
               workItem_.rows, tiling.validKDim, tiling.qkHeadNum, tiling.inputSequenceMajor,
               tiling.qkHeadNum == tiling.valueHeadNum, Shape::kHeadDim, true);
        ReadGm(k_, args_.k, QkvInputOffset(tiling, workItem_, qkHead, tiling.qkHeadNum, tiling.validKDim),
               workItem_.rows, tiling.validKDim, tiling.qkHeadNum, tiling.inputSequenceMajor,
               tiling.qkHeadNum == tiling.valueHeadNum, Shape::kHeadDim, false);

        auto gateRaw = work_.template ReinterpretCast<GateT>();
        bool pendingVector = false;
        if constexpr (sizeof(GateT) == sizeof(float)) {
            ReadGm(g_, args_.rawGate, GateInputOffset(tiling, workItem_, head, tiling.validKDim), workItem_.rows,
                   tiling.validKDim, tiling.valueHeadNum, tiling.inputSequenceMajor, true, Shape::kHeadDim, false);
        } else {
            Duplicate(gateRaw, GateT(0), Shape::kTileMatrixElems);
            SyncVBarrier();
            ReadGm(gateRaw, args_.rawGate, GateInputOffset(tiling, workItem_, head, tiling.validKDim), workItem_.rows,
                   tiling.validKDim, tiling.valueHeadNum, tiling.inputSequenceMajor, true, Shape::kHeadDim, true);
        }

        auto betaRaw = small_[UbLayout::kBetaRawSmall].template ReinterpretCast<BetaT>();
        if constexpr (sizeof(BetaT) == sizeof(uint16_t)) {
            Duplicate(small_[UbLayout::kBetaRawSmall], 0.0F, UbLayout::kBetaRawClearFp32);
            SyncVBarrier();
            pendingVector = true;
        }
        if constexpr (sizeof(BetaT) == sizeof(float)) {
            ReadGm(beta_, args_.beta, BetaInputOffset(tiling, workItem_, head), 1, workItem_.rows, 1, false, false, 0,
                   pendingVector);
        } else {
            ReadGm(betaRaw, args_.beta, BetaInputOffset(tiling, workItem_, head), 1, workItem_.rows, 1, false, false, 0,
                   pendingVector);
        }

        if constexpr (Gate != 0) {
            if (!aLogCached_ && tiling.hasALog) {
                ReadGm(small_[UbLayout::kALogSingleSmall], args_.aLog, head, 1, 1, 1, false, false, 0, false);
            }
            if (tiling.hasDtBias) {
                Duplicate(bias_, 0.0F, Shape::kHeadDim);
                SyncVBarrier();
                ReadGm(bias_, args_.dtBias, static_cast<int64_t>(head) * tiling.validKDim, 1, tiling.validKDim, 1,
                       false, false, 0, true);
            }
        }
        SyncMte2ToV();

        if constexpr (sizeof(GateT) != sizeof(float)) {
            Cast(g_, gateRaw, RoundMode::CAST_NONE, workItem_.rows * Shape::kHeadDim);
            SyncVBarrier();
        }
        if constexpr (sizeof(BetaT) != sizeof(float)) {
            Cast(beta_, betaRaw, RoundMode::CAST_NONE, workItem_.rows);
        }
        SyncVBarrier();

        ComputeGatePrefix();
        WriteGm(args_.gk, HeadMajorOffset(tiling, workItem_, head, tiling.valueHeadNum, Shape::kHeadDim), g_,
                workItem_.rows * Shape::kHeadDim, false);

        auto factor = work_;
        auto values = work_[8192];
        auto qOut = q_[8192];
        auto kOut = k_[8192];
        const uint32_t bands = (workItem_.rows + Shape::kBandRows - 1) / Shape::kBandRows;
        const uint32_t count = bands * 2048;
        for (uint32_t band = 0; band < bands; ++band) {
            const uint32_t begin = band * Shape::kBandRows;
            const uint32_t end = workItem_.rows < begin + Shape::kBandRows ? workItem_.rows : begin + Shape::kBandRows;
            ComputeGateDifference(factor[begin * Shape::kHeadDim], begin, (begin + end) / Shape::kBandMidpointDivisor,
                                  Shape::kBandRows, false, false);
        }
        SyncVBarrier();
        ComputeClampedExp2(factor, count, KdaMath::kScoreExpLowerBase2, KdaMath::kScoreExpUpperBase2);
        Cast(values, q_, RoundMode::CAST_NONE, count);
        SyncVBarrier();
        Mul(values, values, factor, count);
        SyncVBarrier();
        Cast(qOut, values, RoundMode::CAST_RINT, count);
        SyncVBarrier();
        Cast(values, k_, RoundMode::CAST_NONE, count);
        SyncVBarrier();
        Mul(values, values, factor, count);
        SyncVBarrier();
        Cast(kOut, values, RoundMode::CAST_RINT, count);
        SyncVBarrier();
        SyncVToMte3();
        StoreGm(args_.workspace + laneBase_ + WorkspaceLayout::kPayload, 0, qOut, count);
        StoreGm(args_.workspace + laneBase_ + WorkspaceLayout::kPayload + WorkspaceLayout::kKPlusOffset, 0, kOut,
                count);
        DrainStores();

        for (uint32_t band = 0; band < bands; ++band) {
            const uint32_t begin = band * Shape::kBandRows;
            const uint32_t end = workItem_.rows < begin + Shape::kBandRows ? workItem_.rows : begin + Shape::kBandRows;
            const uint32_t prefixRows = Shape::kBandRows * (band + 1);
            ComputeGateDifference(factor, 0, (begin + end) / Shape::kBandMidpointDivisor, prefixRows, true);
            ComputeClampedExp2(factor, prefixRows * Shape::kHeadDim, KdaMath::kScoreExpLowerBase2,
                               KdaMath::kScoreExpUpperBase2);
            Cast(values, k_, RoundMode::CAST_NONE, prefixRows * Shape::kHeadDim);
            SyncVBarrier();
            Mul(values, values, factor, prefixRows * Shape::kHeadDim);
            SyncVBarrier();
            Cast(KMinusStagingBuffer(band), values, RoundMode::CAST_RINT, prefixRows * Shape::kHeadDim);
            SyncVBarrier();
        }
        SyncVToMte3();
        for (uint32_t band = 0; band < bands; ++band) {
            StoreGm(args_.workspace + laneBase_ + WorkspaceLayout::kPayload + WorkspaceLayout::KMinusBandOffset(band),
                    0, KMinusStagingBuffer(band), Shape::kBandRows * (band + 1) * Shape::kHeadDim);
        }
        DrainStores();
    }

    // Stage 2 (sync-free): Compute gate-scaled q/k outputs and WY RHS matrices (with BF16 hi/lo split on beta*v).
    // Formula: qg_t = cast(q_t * 2^{G_t}),  qgScaled_t = cast(scale * (q_t * 2^{G_t}))
    //   kg_t = cast(k_t * 2^{G_{rows-1} - G_t}),  R^K_t = cast((beta_t * k_t) * 2^{G_t}) -> workspace[kRhsK]
    //   R^{V,hi}_t = bf16(beta_t * v_t) -> workspace[kRhsV]
    //   R^{V,lo}_t = bf16(beta_t * v_t - fp32(R^{V,hi}_t)) -> temp args_.u
    __aicore__ inline void StageComputeGateScaledOutputsAndRhs()
    {
        const auto& tiling = args_.tiling;
        const uint32_t count = workItem_.rows * Shape::kHeadDim;
        const uint32_t head = workItem_.head[lane_];
        auto factor = work_;
        auto values = work_[Shape::kTileMatrixElems];
        auto rhs = q_[Shape::kTileMatrixElems];
        auto qg = k_[Shape::kTileMatrixElems];

        Brcb(blocks_, beta_, Shape::kVectorBlockFp32, {1, Shape::kVectorBlockFp32});
        SyncVBarrier();
        Adds(factor, g_, 0.0F, count);
        SyncVBarrier();
        ComputeClampedExp2(factor, count, KdaMath::kGateScaleLowerBase2, KdaMath::kGateScaleUpperBase2);
        Cast(values, k_, RoundMode::CAST_NONE, count);
        SyncVBarrier();
        RowMultiply(values, values, blocks_, workItem_.rows, Shape::kHeadDim);
        Mul(values, values, factor, count);
        SyncVBarrier();
        if (workItem_.rows < Shape::kChunkRows) {
            Duplicate(rhs, InputT(0), Shape::kTileMatrixElems);
            SyncVBarrier();
        }
        Cast(rhs, values, RoundMode::CAST_RINT, count);
        SyncVBarrier();
        WriteGm(args_.workspace + laneBase_ + WorkspaceLayout::kRhsK, 0, rhs, Shape::kTileMatrixElems, false);

        Cast(values, q_, RoundMode::CAST_NONE, count);
        SyncVBarrier();
        Mul(values, values, factor, count);
        SyncVBarrier();
        Cast(qg, values, RoundMode::CAST_RINT, count);
        SyncVBarrier();
        WriteGm(args_.qg, HeadMajorOffset(tiling, workItem_, head, tiling.valueHeadNum, Shape::kHeadDim), qg, count,
                false);

        Muls(values, values, tiling.scale, count);
        SyncVBarrier();
        Cast(v_, values, RoundMode::CAST_RINT, count);
        SyncVBarrier();
        WriteGm(args_.qgScaled, HeadMajorOffset(tiling, workItem_, head, tiling.valueHeadNum, Shape::kHeadDim), v_,
                count, false);
        DrainStores();

        ComputeGateDifference(factor, 0, workItem_.rows - 1, workItem_.rows, true);
        ComputeClampedExp2(factor, count, KdaMath::kGateScaleLowerBase2, KdaMath::kGateScaleUpperBase2);
        Cast(values, k_, RoundMode::CAST_NONE, count);
        SyncVBarrier();
        Mul(values, values, factor, count);
        SyncVBarrier();
        Cast(v_, values, RoundMode::CAST_RINT, count);
        SyncVBarrier();
        WriteGm(args_.kg, HeadMajorOffset(tiling, workItem_, head, tiling.valueHeadNum, Shape::kHeadDim), v_, count,
                false);

        Duplicate(qg, InputT(0), Shape::kTileMatrixElems);
        SyncVBarrier();
        ReadGm(qg, args_.v, QkvInputOffset(tiling, workItem_, head, tiling.valueHeadNum, tiling.validVDim),
               workItem_.rows, tiling.validVDim, tiling.valueHeadNum, tiling.inputSequenceMajor, true, Shape::kHeadDim);
        SyncMte2ToV();
        Cast(values, qg, RoundMode::CAST_NONE, count);
        SyncVBarrier();
        RowMultiply(values, values, blocks_, workItem_.rows, Shape::kHeadDim);
        if (workItem_.rows < Shape::kChunkRows) {
            Duplicate(rhs, InputT(0), Shape::kTileMatrixElems);
            SyncVBarrier();
        }
        Cast(rhs, values, RoundMode::CAST_RINT, count);
        SyncVBarrier();
        WriteGm(args_.workspace + laneBase_ + WorkspaceLayout::kRhsV, 0, rhs, Shape::kTileMatrixElems, false);

        // Residual split: keep Inf/NaN in high component and zero residual where |hi| is non-finite.
        Cast(factor, rhs, RoundMode::CAST_NONE, count);
        SyncVBarrier();
        Sub(values, values, factor, count);
        SyncVBarrier();
        Abs(factor, factor, count);
        SyncVBarrier();
        auto finiteMask = q_.template ReinterpretCast<uint8_t>();
        CompareScalar(finiteMask, factor, KdaMath::kMaxFiniteFp32, CMPMODE::LE, count);
        SyncVBarrier();
        Select(values, finiteMask, values, 0.0F, SELMODE::VSEL_TENSOR_SCALAR_MODE, count);
        SyncVBarrier();
        Cast(qg, values, RoundMode::CAST_RINT, count);
        SyncVBarrier();
        // Temporarily store R^{V,lo} in private args_.u; Cube consumes it before overwriting args_.u with final U.
        WriteGm(args_.u, HeadMajorOffset(tiling, workItem_, head, tiling.valueHeadNum, Shape::kHeadDim), qg, count,
                false);
    }

    // Stage 3 (sync-free): Apply causal triangular masks to raw Gram scores and solve diagonal (I + L)^{-1}.
    // Formula: Aqk[i,j] = scale * I(j <= i) * S^{qk}[i,j] -> args_.aqk
    //   L[i,j] = -beta_i * I(j < i) * S^{kk}[i,j] -> workspace[kLowerMatrix]
    //   X      = (I + L)^{-1} (full 64x64 for Gate==0; diag(X00, X11) 32x32 blocks for Gate!=0)
    __aicore__ inline void StageSolveDiagonalTriangularSystem()
    {
        // Retire prior RHS vector readers of work_ before DMA overwrites work_ with raw Cube scores.
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        GlobalTensor<float> rawScores;
        rawScores.SetGlobalBuffer(
            reinterpret_cast<__gm__ float*>(args_.workspace + laneBase_ + WorkspaceLayout::kRawScore));
        const uint32_t bands = (workItem_.rows + Shape::kBandRows - 1) / Shape::kBandRows;
        for (uint32_t band = 0; band < bands; ++band) {
            const uint32_t prefixRows = Shape::kBandRows * (band + 1);
            const uint32_t offset = (Shape::kFractalSize * Shape::kFractalSize) * band * (band + 1);
            DataCopyExtParams copyParams{Shape::kStackedGramRows, prefixRows * Shape::kFp32Bytes,
                                         (Shape::kChunkRows - prefixRows) * Shape::kFp32Bytes, 0, 0};
            DataCopyPadExtParams<float> padParams{false, 0, 0, 0};
            DataCopyPad(work_[offset], rawScores[band * (Shape::kBandRows * Shape::kHeadDim)], copyParams, padParams);
        }
        SyncMte2ToV();
        DrainStores();

        Duplicate(q_, InputT(0), Shape::kChunkMatrixElems);
        Duplicate(v_, InputT(0), Shape::kTileMatrixElems);
        Duplicate(g_, 0.0F, Shape::kChunkMatrixElems);
        SyncVBarrier();

        Muls(small_[UbLayout::kNegBetaSmall], beta_, -1.0F, Shape::kChunkRows);
        SyncVBarrier();
        Brcb(blocks_, small_[UbLayout::kNegBetaSmall], Shape::kVectorBlockFp32, {1, Shape::kVectorBlockFp32});
        SyncVBarrier();
        SetCmpMask(triangle_[UbLayout::kZeroSelectMaskBytes].template ReinterpretCast<uint16_t>());
        SyncVBarrier();

        for (uint32_t band = 0; band < bands; ++band) {
            const uint32_t prefixRows = Shape::kBandRows * (band + 1);
            const uint32_t pack = (Shape::kFractalSize * Shape::kFractalSize) * band * (band + 1);
            const uint32_t begin = band * Shape::kBandRows;
            auto qRaw = work_[pack];
            auto kRaw = work_[pack + Shape::kBandRows * prefixRows];
            auto qTmp = work_[Shape::kTileMatrixElems];
            auto pTmp = work_[10240];
            UnaryRepeatParams castParams{1, 1, 4, static_cast<uint8_t>(prefixRows / Shape::kVectorBlockFp32)};
            BinaryRepeatParams mulParams{1,
                                         1,
                                         0,
                                         static_cast<uint8_t>(prefixRows / Shape::kVectorBlockFp32),
                                         static_cast<uint8_t>(prefixRows / Shape::kVectorBlockFp32),
                                         1};
            Muls(qTmp, qRaw, args_.tiling.scale, Shape::kBandRows * prefixRows);
            Mul(pTmp, kRaw, blocks_[begin * Shape::kVectorBlockFp32], prefixRows, Shape::kBandRows, mulParams);
            SyncVBarrier();
            KeepTriangleMask(qTmp, triangle_[320 + Shape::kBandRows * band * (band + 1)],
                             Shape::kBandRows * prefixRows);
            KeepTriangleMask(pTmp, triangle_[Shape::kBandRows * band * (band + 1)], Shape::kBandRows * prefixRows);
            SyncVBarrier();
            Cast(v_[begin * Shape::kChunkRows], qTmp, RoundMode::CAST_RINT, prefixRows, Shape::kBandRows, castParams);
            UnaryRepeatParams keepParams{1, 1, Shape::kVectorBlockFp32,
                                         static_cast<uint8_t>(prefixRows / Shape::kVectorBlockFp32)};
            Adds(g_[begin * Shape::kChunkRows], pTmp, 0.0F, prefixRows, Shape::kBandRows, keepParams);
            Cast(q_[begin * Shape::kChunkRows], pTmp, RoundMode::CAST_RINT, prefixRows, Shape::kBandRows, castParams);
            SyncVBarrier();
        }

        WriteGm(args_.aqk,
                HeadMajorOffset(args_.tiling, workItem_, workItem_.head[lane_], args_.tiling.valueHeadNum,
                                Shape::kChunkRows),
                v_, workItem_.rows * Shape::kChunkRows);
        WriteGm(args_.workspace + laneBase_ + WorkspaceLayout::kLowerMatrix, 0, q_, Shape::kChunkMatrixElems, false,
                false);
        if constexpr (Gate == 0) {
            SolveFullTriangularInverse64();
        } else {
            SolveDiagonalTriangularInverse32();
        }
    }

    __aicore__ inline void InitTriangleMasksOnce()
    {
        auto words = triangle_.template ReinterpretCast<uint16_t>();
        for (uint32_t band = 0; band < Shape::kBandCount; ++band) {
            const uint32_t offset = Shape::kVectorBlockFp32 * band * (band + 1);
            const uint32_t width = band + 1;
            for (uint32_t row = 0; row < Shape::kBandRows; ++row) {
                for (uint32_t col = 0; col < width; ++col) {
                    const uint32_t count = Shape::kBandRows * (band - col) + row;
                    const uint16_t strictMask =
                        count >= Shape::kBandRows ? 0xffffU : static_cast<uint16_t>((1U << count) - 1);
                    const uint16_t inclusiveMask =
                        count >= Shape::kBandRows - 1 ? 0xffffU : static_cast<uint16_t>((1U << (count + 1)) - 1);
                    words.SetValue(offset + row * width + col, strictMask);
                    words.SetValue(UbLayout::kInclusiveMaskWordOffset + offset + row * width + col, inclusiveMask);
                }
            }
        }
        SyncSToV();
        Duplicate(triangle_[UbLayout::kZeroSelectMaskBytes].template ReinterpretCast<uint32_t>(), uint32_t(0),
                  UbLayout::kZeroSelectMaskWords);
        SyncVBarrier();
    }

    __aicore__ inline void InitIdentityWorkspaceOnce()
    {
        Duplicate(k_, InputT(0), Shape::kChunkMatrixElems);
        SyncVBarrier();
        SyncVToS();
        for (uint32_t row = 0; row < Shape::kChunkRows; ++row) {
            k_.SetValue(row * Shape::kChunkRows + row, InputT(1));
        }
        SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
        for (uint32_t slot = 0; slot < Shape::kSlotsPerGroup; ++slot) {
            StoreGm(args_.workspace + WorkspaceLaneOffset(core_, slot, lane_) + WorkspaceLayout::kIdentityMatrix, 0, k_,
                    Shape::kChunkMatrixElems);
        }
        DrainStores();
    }

    __aicore__ inline void InitALogCacheOnce()
    {
        if constexpr (Gate != 0) {
            const uint32_t heads = args_.tiling.valueHeadNum;
            if (args_.tiling.hasALog && heads <= UbLayout::kALogCacheMaxHeads) {
                ReadGm(small_[UbLayout::kALogCacheSmall], args_.aLog, 0, 1, heads, 1, false, false, 0, false);
                SyncMte2ToV();
                Exp(small_[UbLayout::kALogCacheSmall], small_[UbLayout::kALogCacheSmall], heads);
                SyncVBarrier();
                SyncVToS();
                aLogCached_ = true;
            }
        }
    }

public:
    __aicore__ inline explicit ChunkKdaFwdPrepareVec(const PrepareKernelArgs& args)
        : args_(args)
    {}

    __aicore__ inline void Init(TPipe* pipe)
    {
        pipe_ = pipe;
        const uint32_t subBlocks = GetSubBlockNum();
        core_ = GetBlockIdx() / subBlocks;
        lane_ = GetSubBlockIdx();
        pipe_->InitBuffer(ub_, UbLayout::kTotalBytes);
        auto bytes = ub_.template Get<uint8_t>();
        BindTensor(q_, bytes, UbLayout::kQ, UbLayout::kK - UbLayout::kQ);
        BindTensor(k_, bytes, UbLayout::kK, UbLayout::kG - UbLayout::kK);
        BindTensor(g_, bytes, UbLayout::kG, UbLayout::kWork - UbLayout::kG);
        BindTensor(work_, bytes, UbLayout::kWork, UbLayout::kV - UbLayout::kWork);
        BindTensor(v_, bytes, UbLayout::kV, UbLayout::kSmall - UbLayout::kV);
        BindTensor(small_, bytes, UbLayout::kSmall, UbLayout::kMask - UbLayout::kSmall);
        BindTensor(triangle_, bytes, UbLayout::kMask, UbLayout::kTotalBytes - UbLayout::kMask);
        BindTensor(beta_, bytes, UbLayout::kSmall + UbLayout::kBetaByteOffset, UbLayout::kBetaBytes);
        BindTensor(bias_, bytes, UbLayout::kSmall + UbLayout::kBiasByteOffset, UbLayout::kBiasBytes);
        BindTensor(blocks_, bytes, UbLayout::kSmall + UbLayout::kBlocksByteOffset, UbLayout::kBlocksBytes);
        if (core_ < args_.tiling.usedCoreNum) {
            InitALogCacheOnce();
            auto gatherOffsets = small_[UbLayout::kInverseGatherIndexSmall].template ReinterpretCast<uint32_t>();
            for (uint32_t row = 0; row < Shape::kChunkRows; ++row) {
                const uint32_t blockCol = Gate == 0 ? 0 : (row / Shape::kHalfChunkRows) * Shape::kHalfChunkRows;
                gatherOffsets.SetValue(row, (row * Shape::kChunkRows + blockCol) * Shape::kFp32Bytes);
            }
            InitTriangleMasksOnce();
            InitIdentityWorkspaceOnce();
        }
    }

    __aicore__ inline void Process()
    {
        if (core_ >= args_.tiling.usedCoreNum) {
            return;
        }
        uint32_t generation = 0;
        const uint64_t totalJobs = TotalWorkItems(args_.tiling);
        for (uint64_t job = core_; job < totalJobs; job += args_.tiling.usedCoreNum, ++generation) {
            const uint32_t slot = generation & 1U;
            workItem_ = DecodeWorkItem(args_, job);
            laneBase_ = WorkspaceLaneOffset(core_, slot, lane_);

            CrossCoreWaitFlag<SyncProtocol::kMode, PIPE_MTE3>(SyncProtocol::kSlotReusableBase + slot);
            if (workItem_.active[lane_] && workItem_.rows != 0) {
                StageComputeGatePrefixAndScorePayload();
            }
            CrossCoreSetFlag<SyncProtocol::kMode, PIPE_MTE3>(SyncProtocol::kScorePayloadReadyBase + slot);

            if (workItem_.active[lane_] && workItem_.rows != 0) {
                StageComputeGateScaledOutputsAndRhs();
            }
            CrossCoreSetFlag<SyncProtocol::kMode, PIPE_MTE3>(SyncProtocol::kRhsReadyBase + slot);

            CrossCoreWaitFlag<SyncProtocol::kMode, PIPE_MTE2>(SyncProtocol::kRawScoreReadyBase + slot);
            if (workItem_.active[lane_] && workItem_.rows != 0) {
                StageSolveDiagonalTriangularSystem();
            }
            CrossCoreSetFlag<SyncProtocol::kMode, PIPE_MTE3>(SyncProtocol::kTriangularSystemReadyBase + slot);
        }
        CrossCoreWaitFlag<SyncProtocol::kMode, PIPE_MTE3>(SyncProtocol::kSlotReusableBase);
        CrossCoreWaitFlag<SyncProtocol::kMode, PIPE_MTE3>(SyncProtocol::kSlotReusableBase + 1);
    }
};
} // namespace KdaPrepare::Arch22
