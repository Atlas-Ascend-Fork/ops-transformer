/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Computes the full chunk triangular system in FP32 with a fixed 128-channel row width.
#pragma once
#include <type_traits>
#include "kernel_operator.h"
#include "../../chunk_kda_fwd_struct.h"

namespace KdaPrepare::Arch22 {

// Two independent AIV lanes per physical mixed-core group. No cross-lane scratch aliasing.
// Per-lane FP32 scratch (192 KiB): 0x00000 rhsK (64 KiB), 0x10000 rhsV (64 KiB), 0x20000 inv (64 KiB).
constexpr uint32_t kPrepare128RhsVScratchOffset = 0x10000;
constexpr uint32_t kPrepare128InvScratchOffset = 0x20000;
constexpr uint32_t kPrepare128LaneScratch = 0x30000;
constexpr uint32_t kPrepare128GroupScratch = 2 * kPrepare128LaneScratch;

template <typename T, typename GateT, typename BetaT, uint32_t ChunkSize>
class ChunkKdaFwdPrepareRows {
    using FloatTensor = AscendC::LocalTensor<float>;
    const PrepareKernelArgs& args_;
    AscendC::TPipe& pipe_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> allocation_;
    FloatTensor floatBuffer_;
    AscendC::LocalTensor<T> lowPrecisionBuffer_;
    AscendC::LocalTensor<GateT> rawGate_;
    AscendC::LocalTensor<BetaT> rawBeta_;
    uint32_t batch_ = 0;
    uint32_t token_ = 0;
    uint32_t rows_ = 0;
    uint32_t head_ = 0;
    uint32_t qHead_ = 0;
    GM_ADDR scratch_ = nullptr;
    static constexpr uint32_t PAD_DIM = 128;

    __aicore__ inline int64_t GetInputOffset(uint32_t row, uint32_t head, uint32_t heads, uint32_t dim) const
    {
        const auto& t = args_.tiling;
        return (t.inputSequenceMajor ? (static_cast<int64_t>(batch_) * t.seqLen + token_ + row) * heads + head :
                                       (static_cast<int64_t>(batch_) * heads + head) * t.seqLen + token_ + row) *
               dim;
    }
    __aicore__ inline int64_t GetOutputOffset(uint32_t row, uint32_t width = PAD_DIM) const
    {
        return ((static_cast<int64_t>(batch_) * args_.tiling.valueHeadNum + head_) * args_.tiling.seqLen + token_ +
                row) *
               width;
    }
    __aicore__ inline int64_t GetBetaOffset(uint32_t row) const
    {
        return GetOutputOffset(row, 1);
    }

    template <typename ElementT>
    __aicore__ inline void ReadRaw(AscendC::LocalTensor<ElementT> dst, GM_ADDR src, int64_t offset, uint32_t elements,
                                   bool waitVector = true)
    {
        if (waitVector) {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        }
        AscendC::DataCopyExtParams copy{1, static_cast<uint32_t>(elements * sizeof(ElementT)), 0, 0, 0};
        AscendC::DataCopyPadExtParams<ElementT> pad{false, 0, 0, 0};
        AscendC::GlobalTensor<ElementT> srcGm;
        srcGm.SetGlobalBuffer(reinterpret_cast<__gm__ ElementT*>(src) + offset);
        AscendC::DataCopyPad(dst, srcGm, copy, pad);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    }
    __aicore__ inline void ReadInput(FloatTensor dst, GM_ADDR src, int64_t offset, uint32_t dim)
    {
        AscendC::Duplicate(dst, 0.0F, PAD_DIM);
        AscendC::PipeBarrier<PIPE_V>();
        ReadRaw(lowPrecisionBuffer_, src, offset, dim);
        AscendC::Cast(dst, lowPrecisionBuffer_, AscendC::RoundMode::CAST_NONE, dim);
        AscendC::PipeBarrier<PIPE_V>();
    }
    template <typename ElementT>
    __aicore__ inline void WriteRaw(GM_ADDR dst, int64_t offset, AscendC::LocalTensor<ElementT> src,
                                    uint32_t count = PAD_DIM)
    {
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::DataCopyExtParams copy{1, static_cast<uint32_t>(count * sizeof(ElementT)), 0, 0, 0};
        AscendC::GlobalTensor<ElementT> dstGm;
        dstGm.SetGlobalBuffer(reinterpret_cast<__gm__ ElementT*>(dst) + offset);
        AscendC::DataCopyPad(dstGm, src, copy);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    }
    __aicore__ inline void WriteLow(GM_ADDR dst, int64_t offset, FloatTensor src, uint32_t count = PAD_DIM)
    {
        AscendC::Cast(lowPrecisionBuffer_, src, AscendC::RoundMode::CAST_RINT, PAD_DIM);
        AscendC::PipeBarrier<PIPE_V>();
        WriteRaw(dst, offset, lowPrecisionBuffer_, count);
    }
    __aicore__ inline float ReadScalar(FloatTensor value)
    {
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        float result = value.GetValue(0);
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        return result;
    }
    __aicore__ inline float LoadBeta(uint32_t row)
    {
        ReadRaw(rawBeta_, args_.beta, GetBetaOffset(row), 1);
        auto scalar = floatBuffer_[2048];
        if constexpr (std::is_same<BetaT, float>::value) {
            AscendC::Adds(scalar, rawBeta_, 0.0F, 1);
        } else {
            AscendC::Cast(scalar, rawBeta_, AscendC::RoundMode::CAST_NONE, 1);
        }
        AscendC::PipeBarrier<PIPE_V>();
        return ReadScalar(scalar);
    }
    __aicore__ inline void Exp2Clamped(FloatTensor dst, FloatTensor src, float lower, float upper)
    {
        AscendC::Maxs(dst, src, lower, PAD_DIM);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mins(dst, dst, upper, PAD_DIM);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(dst, dst, KdaMath::kLn2, PAD_DIM);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Exp(dst, dst, PAD_DIM);
        AscendC::PipeBarrier<PIPE_V>();
    }
    __aicore__ inline void LoadGate(uint32_t row, FloatTensor gate)
    {
        const auto& t = args_.tiling;
        const uint32_t kDim = t.validKDim;
        AscendC::Duplicate(gate, 0.0F, PAD_DIM);
        AscendC::PipeBarrier<PIPE_V>();
        ReadRaw(rawGate_, args_.rawGate, GetInputOffset(row, head_, t.valueHeadNum, kDim), kDim);
        if constexpr (std::is_same<GateT, float>::value) {
            AscendC::Adds(gate, rawGate_, 0.0F, kDim);
        } else {
            AscendC::Cast(gate, rawGate_, AscendC::RoundMode::CAST_NONE, kDim);
        }
        AscendC::PipeBarrier<PIPE_V>();
        if (!t.useGateInKernel)
            return;
        auto bias = floatBuffer_[512];
        if (t.hasDtBias) {
            ReadRaw(bias, args_.dtBias, static_cast<int64_t>(head_) * kDim, kDim);
            AscendC::Add(gate, gate, bias, kDim);
            AscendC::PipeBarrier<PIPE_V>();
        }
        float alpha = 1.0F;
        if (t.hasALog) {
            ReadRaw(bias, args_.aLog, head_, 1);
            AscendC::Exp(bias, bias, 1);
            AscendC::PipeBarrier<PIPE_V>();
            alpha = ReadScalar(bias);
        }
        auto temporary = floatBuffer_[640];
        if (t.safeGate) {
            AscendC::Muls(temporary, gate, -alpha, kDim);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Exp(temporary, temporary, kDim);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Adds(temporary, temporary, 1.0F, kDim);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Duplicate(gate, t.lowerBound, kDim);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Div(gate, gate, temporary, kDim);
            AscendC::PipeBarrier<PIPE_V>();
        } else {
            // Compensated softplus retains small log1p steps.
            auto sum = floatBuffer_[768];
            auto residual = floatBuffer_[896];
            AscendC::Abs(temporary, gate, kDim);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(temporary, temporary, -1.0F, kDim);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Exp(temporary, temporary, kDim);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Adds(sum, temporary, 1.0F, kDim);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Adds(residual, sum, -1.0F, kDim);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Sub(residual, temporary, residual, kDim);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Div(residual, residual, sum, kDim);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Ln(temporary, sum, kDim);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(temporary, temporary, residual, kDim);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Maxs(gate, gate, 0.0F, kDim);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(gate, gate, temporary, kDim);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(gate, gate, -alpha, kDim);
            AscendC::PipeBarrier<PIPE_V>();
        }
        // Channels >= validKDim never enter activation and remain exact zero.
    }
    __aicore__ inline bool SetChunkMetadata(uint64_t chunk)
    {
        const auto& t = args_.tiling;
        if (!t.isVarLen) {
            batch_ = chunk / t.totalChunks;
            token_ = (chunk % t.totalChunks) * ChunkSize;
            rows_ = t.seqLen - token_ < ChunkSize ? t.seqLen - token_ : ChunkSize;
            return rows_ != 0;
        }
        const KdaForward::VarLenChunkLoc loc =
            KdaForward::LocateVarLenChunk<ChunkSize>(args_.cuSeqlens, args_.chunkIndices, t.seqNum, t.seqLen, chunk);
        if (!loc.valid) {
            return false;
        }
        batch_ = 0;
        token_ = loc.tokenBegin;
        rows_ = loc.validRows;
        return true;
    }
    // Stage 1 (sync-free): Compute log2 gate prefix sum G, gate-scaled q/k outputs, and WY RHS matrices.
    // Formula: G_{t,:} = sum_{tau=0..t} (1/ln2) * g_act(tau, :) -> gk
    //   qg_t = cast(q_t * 2^{G_t}),  qgScaled_t = cast(scale * (q_t * 2^{G_t}))
    //   kg_t = cast(k_t * 2^{G_{rows-1} - G_t})
    //   R^K_t = (beta_t * k_t) * 2^{G_t} (FP32),  R^V_t = beta_t * v_t (FP32) -> scratch
    __aicore__ inline void StageComputeGatePrefixAndRhs()
    {
        auto gate = floatBuffer_[256];
        auto carry = floatBuffer_[384];
        auto factor = floatBuffer_[768];
        auto input = floatBuffer_;
        auto values = floatBuffer_[128];
        AscendC::Duplicate(carry, 0.0F, PAD_DIM);
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t row = 0; row < rows_; ++row) {
            LoadGate(row, gate);
            AscendC::Muls(gate, gate, KdaMath::kRcpLn2, PAD_DIM);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(carry, carry, gate, PAD_DIM);
            AscendC::PipeBarrier<PIPE_V>();
            WriteRaw(args_.gk, GetOutputOffset(row), carry);
            Exp2Clamped(factor, carry, KdaMath::kGateScaleLowerBase2, KdaMath::kGateScaleUpperBase2);
            const uint32_t kDim = args_.tiling.validKDim;
            const uint32_t vDim = args_.tiling.validVDim;
            ReadInput(input, args_.q, GetInputOffset(row, qHead_, args_.tiling.qkHeadNum, kDim), kDim);
            AscendC::Mul(values, input, factor, PAD_DIM);
            AscendC::PipeBarrier<PIPE_V>();
            WriteLow(args_.qg, GetOutputOffset(row), values);
            AscendC::Muls(values, values, args_.tiling.scale, PAD_DIM);
            AscendC::PipeBarrier<PIPE_V>();
            WriteLow(args_.qgScaled, GetOutputOffset(row), values);
            float beta = LoadBeta(row);
            ReadInput(input, args_.k, GetInputOffset(row, qHead_, args_.tiling.qkHeadNum, kDim), kDim);
            AscendC::Muls(values, input, beta, PAD_DIM);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(values, values, factor, PAD_DIM);
            AscendC::PipeBarrier<PIPE_V>();
            WriteRaw(scratch_, static_cast<int64_t>(row) * PAD_DIM, values);
            ReadInput(input, args_.v, GetInputOffset(row, head_, args_.tiling.valueHeadNum, vDim), vDim);
            AscendC::Muls(values, input, beta, PAD_DIM);
            AscendC::PipeBarrier<PIPE_V>();
            WriteRaw(scratch_ + kPrepare128RhsVScratchOffset, static_cast<int64_t>(row) * PAD_DIM, values);
        }
        for (uint32_t row = 0; row < rows_; ++row) {
            ReadRaw(gate, args_.gk, GetOutputOffset(row), PAD_DIM);
            AscendC::Sub(factor, carry, gate, PAD_DIM);
            AscendC::PipeBarrier<PIPE_V>();
            Exp2Clamped(factor, factor, KdaMath::kGateScaleLowerBase2, KdaMath::kGateScaleUpperBase2);
            ReadInput(input, args_.k, GetInputOffset(row, qHead_, args_.tiling.qkHeadNum, args_.tiling.validKDim),
                      args_.tiling.validKDim);
            AscendC::Mul(values, input, factor, PAD_DIM);
            AscendC::PipeBarrier<PIPE_V>();
            WriteLow(args_.kg, GetOutputOffset(row), values);
        }
    }
    __aicore__ inline float DotProduct(FloatTensor lhs, FloatTensor rhs)
    {
        constexpr uint32_t kHalfDim = PAD_DIM / 2;
        constexpr uint32_t kReduceRepeatStride = 8;
        auto product = floatBuffer_[1920];
        auto result = floatBuffer_[2112];
        AscendC::Mul(product, lhs, rhs, PAD_DIM);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(product, product, product[kHalfDim], kHalfDim);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::WholeReduceSum(result, product, kHalfDim, 1, 1, 1, kReduceRepeatStride);
        AscendC::PipeBarrier<PIPE_V>();
        return ReadScalar(result);
    }
    // Stage 2 (sync-free): Compute causal attention scores Aqk, strict lower system L, and triangular inverse Akk.
    // Formula: Aqk[i,j] = scale * I(j <= i) * <q_i, k_j * 2^{G_i - G_j}>
    //   L[i,j]   = beta_i * I(j < i) * <k_i, k_j * 2^{G_i - G_j}>
    //   Akk      = (I + L)^{-1}
    __aicore__ inline void StageComputeScoresAndTriangularInverse()
    {
        auto q = floatBuffer_;
        auto k = floatBuffer_[128];
        auto gi = floatBuffer_[256];
        auto reference = floatBuffer_[384];
        auto kj = floatBuffer_[512];
        auto gj = floatBuffer_[640];
        auto factor = floatBuffer_[768];
        auto plusQ = floatBuffer_[1024];
        auto plusK = floatBuffer_[1152];
        auto aqk = floatBuffer_[1280];
        auto lower = floatBuffer_[1408];
        auto inverse = floatBuffer_[1536];
        auto previous = floatBuffer_[1664];
        const uint32_t kDim = args_.tiling.validKDim;
        for (uint32_t row = 0; row < rows_; ++row) {
            ReadInput(q, args_.q, GetInputOffset(row, qHead_, args_.tiling.qkHeadNum, kDim), kDim);
            ReadInput(k, args_.k, GetInputOffset(row, qHead_, args_.tiling.qkHeadNum, kDim), kDim);
            ReadRaw(gi, args_.gk, GetOutputOffset(row), PAD_DIM);
            constexpr uint32_t kBandMidpointDivisor = 2;
            uint32_t bandBegin = row / 16 * 16;
            uint32_t bandEnd = bandBegin + 16 < rows_ ? bandBegin + 16 : rows_;
            ReadRaw(reference, args_.gk, GetOutputOffset((bandBegin + bandEnd) / kBandMidpointDivisor), PAD_DIM, false);
            if constexpr (!std::is_same<T, half>::value) {
                AscendC::Sub(factor, gi, reference, PAD_DIM);
                AscendC::PipeBarrier<PIPE_V>();
                Exp2Clamped(factor, factor, KdaMath::kScoreExpLowerBase2, KdaMath::kScoreExpUpperBase2);
                AscendC::Mul(plusQ, q, factor, PAD_DIM);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(plusK, k, factor, PAD_DIM);
                AscendC::PipeBarrier<PIPE_V>();
            }
            AscendC::Duplicate(aqk, 0.0F, PAD_DIM);
            AscendC::Duplicate(lower, 0.0F, PAD_DIM);
            AscendC::PipeBarrier<PIPE_V>();
            float beta = LoadBeta(row);
            for (uint32_t col = 0; col <= row; ++col) {
                ReadInput(kj, args_.k, GetInputOffset(col, qHead_, args_.tiling.qkHeadNum, kDim), kDim);
                ReadRaw(gj, args_.gk, GetOutputOffset(col), PAD_DIM);
                float attention = 0.0F;
                float coefficient = 0.0F;
                if constexpr (std::is_same<T, half>::value) {
                    // FP16 cannot hold the two large mutually cancelling band factors.
                    // Form their exponent difference in FP32 before multiplication.
                    AscendC::Sub(factor, gi, gj, PAD_DIM);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Muls(factor, factor, KdaMath::kLn2, PAD_DIM);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Exp(factor, factor, PAD_DIM);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Mul(kj, kj, factor, PAD_DIM);
                    AscendC::PipeBarrier<PIPE_V>();
                    attention = DotProduct(q, kj) * args_.tiling.scale;
                    coefficient = col < row ? DotProduct(k, kj) * beta : 0.0F;
                } else {
                    AscendC::Sub(factor, reference, gj, PAD_DIM);
                    AscendC::PipeBarrier<PIPE_V>();
                    Exp2Clamped(factor, factor, KdaMath::kScoreExpLowerBase2, KdaMath::kScoreExpUpperBase2);
                    AscendC::Mul(kj, kj, factor, PAD_DIM);
                    AscendC::PipeBarrier<PIPE_V>();
                    attention = DotProduct(plusQ, kj) * args_.tiling.scale;
                    coefficient = col < row ? DotProduct(plusK, kj) * beta : 0.0F;
                }
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                aqk.SetValue(col, attention);
                lower.SetValue(col, coefficient);
                AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
            }
            WriteLow(args_.aqk, GetOutputOffset(row, ChunkSize), aqk, ChunkSize);
            AscendC::Duplicate(inverse, 0.0F, PAD_DIM);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            inverse.SetValue(row, 1.0F);
            AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
            // One complete ChunkSize-token triangular inverse, including cross-64 couplings when ChunkSize=128.
            for (uint32_t col = 0; col < row; ++col) {
                if (col > 0) {
                    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                }
                float coefficient = lower.GetValue(col);
                AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
                ReadRaw(previous, scratch_ + kPrepare128InvScratchOffset, static_cast<int64_t>(col) * PAD_DIM, PAD_DIM,
                        col > 0);
                AscendC::Muls(previous, previous, -coefficient, PAD_DIM);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(inverse, inverse, previous, PAD_DIM);
                AscendC::PipeBarrier<PIPE_V>();
            }
            WriteRaw(scratch_ + kPrepare128InvScratchOffset, static_cast<int64_t>(row) * PAD_DIM, inverse);
            WriteLow(args_.akk, GetOutputOffset(row, ChunkSize), inverse, ChunkSize);
        }
    }
    // Stage 3 (sync-free): Compute WY factors W and U in FP32 from scratch inverse and RHS matrices.
    // Formula: W = cast(Akk_fp32 * R^K_fp32),  U = cast(Akk_fp32 * R^V_fp32)
    __aicore__ inline void StageComputeWYFactors()
    {
        auto inverse = floatBuffer_[1408];
        auto w = floatBuffer_[1536];
        auto u = floatBuffer_[1664];
        auto rhs = floatBuffer_[1792];
        auto weighted = floatBuffer_[1920];
        for (uint32_t row = 0; row < rows_; ++row) {
            ReadRaw(inverse, scratch_ + kPrepare128InvScratchOffset, static_cast<int64_t>(row) * PAD_DIM, ChunkSize);
            AscendC::Duplicate(w, 0.0F, PAD_DIM);
            AscendC::Duplicate(u, 0.0F, PAD_DIM);
            AscendC::PipeBarrier<PIPE_V>();
            for (uint32_t col = 0; col <= row; ++col) {
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                float coefficient = inverse.GetValue(col);
                AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
                ReadRaw(rhs, scratch_, static_cast<int64_t>(col) * PAD_DIM, PAD_DIM);
                AscendC::Muls(weighted, rhs, coefficient, PAD_DIM);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(w, w, weighted, PAD_DIM);
                AscendC::PipeBarrier<PIPE_V>();
                ReadRaw(rhs, scratch_ + kPrepare128RhsVScratchOffset, static_cast<int64_t>(col) * PAD_DIM, PAD_DIM);
                AscendC::Muls(weighted, rhs, coefficient, PAD_DIM);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(u, u, weighted, PAD_DIM);
                AscendC::PipeBarrier<PIPE_V>();
            }
            WriteLow(args_.w, GetOutputOffset(row), w);
            WriteLow(args_.u, GetOutputOffset(row), u);
        }
    }

public:
    __aicore__ inline ChunkKdaFwdPrepareRows(const PrepareKernelArgs& args, AscendC::TPipe& pipe)
        : args_(args),
          pipe_(pipe)
    {}
    __aicore__ inline void Process()
    {
        if ASCEND_IS_AIC {
            return;
        }
        uint32_t rank = AscendC::GetBlockIdx();
        uint32_t ranks = args_.tiling.usedCoreNum * AscendC::GetSubBlockNum();
        if (rank >= ranks)
            return;
        constexpr uint32_t kUbAllocationBytes = 16U * 1024U;
        pipe_.InitBuffer(allocation_, kUbAllocationBytes);
        floatBuffer_ = allocation_.template Get<float>();
        lowPrecisionBuffer_ = allocation_.template Get<uint8_t>()[12288].template ReinterpretCast<T>();
        rawGate_ = allocation_.template Get<uint8_t>()[12800].template ReinterpretCast<GateT>();
        rawBeta_ = allocation_.template Get<uint8_t>()[13312].template ReinterpretCast<BetaT>();
        scratch_ = args_.workspace + static_cast<int64_t>(rank) * kPrepare128LaneScratch;
        uint64_t chunks = args_.tiling.isVarLen ? args_.tiling.totalChunks :
                                                  static_cast<uint64_t>(args_.tiling.batch) * args_.tiling.totalChunks;
        uint64_t tasks = chunks * args_.tiling.valueHeadNum;
        for (uint64_t task = rank; task < tasks; task += ranks) {
            head_ = task % args_.tiling.valueHeadNum;
            qHead_ = head_ / (args_.tiling.valueHeadNum / args_.tiling.qkHeadNum);
            if (!SetChunkMetadata(task / args_.tiling.valueHeadNum))
                continue;
            StageComputeGatePrefixAndRhs();
            StageComputeScoresAndTriangularInverse();
            StageComputeWYFactors();
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    }
};
} // namespace KdaPrepare::Arch22
