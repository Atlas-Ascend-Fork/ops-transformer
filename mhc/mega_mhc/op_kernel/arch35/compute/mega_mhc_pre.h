/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef OPS_TRANSFORMER_MHC_MEGA_MHC_PRE_H
#define OPS_TRANSFORMER_MHC_MEGA_MHC_PRE_H

#include "rms_norm_common.h"
#include "mega_mhc_sinkhorn.h"

namespace MegaMhc::Compute {
constexpr uint32_t kVectorSegmentsPerPair = 2U;

/** x2 = BF16(Post * invRmsMid * gamma2), packed to NZ while accumulating x2 squares per panel. */
template <typename T, bool LAST_PANEL>
__simd_vf__ inline void MidProjectionStageTileVf(__ubuf__ T* input, uint16_t rowCount, uint32_t stageStride,
                                                 __ubuf__ float* stage, __ubuf__ float* squares,
                                                 __ubuf__ RmsWeightType* gamma, __ubuf__ float* rstd, uint32_t panel)
{
    Reg::MaskReg full = MaskForCount(kRegFloatLanes);
    Reg::MaskReg all16 = Reg::CreateMask<T, Reg::MaskPattern::ALL>();
    Reg::RegTensor<float> lo, hi, gl, gh, scale, acc, sum, previous;
    Reg::RegTensor<T> ol, oh;
    Reg::RegTensor<uint16_t> lowBits, packed;
    LoadRmsWeight(gl, gamma, full);
    LoadRmsWeight(gh, gamma + kRegFloatLanes, full);
    for (uint16_t row = 0U; row < rowCount; ++row) {
        auto source = input + row * kRegPairLanes;
        auto destination = stage + row * kPackedNzRowStride;
        LoadActivation<T>(lo, source, full);
        LoadActivation<T>(hi, source + kRegFloatLanes, full);
        Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(scale, rstd + row);
        Reg::Mul(lo, lo, scale, full);
        Reg::Mul(hi, hi, scale, full);
        Reg::Mul(lo, lo, gl, full);
        Reg::Mul(hi, hi, gh, full);
        // RNE into the high half with zeroed low bits. The FP32 view is exactly the rounded BF16 value.
        Reg::Cast<T, float, kCastBf16High>(ol, lo, full);
        Reg::Cast<T, float, kCastBf16High>(oh, hi, full);
        Reg::DeInterleave(lowBits, packed, reinterpret_cast<Reg::RegTensor<uint16_t>&>(ol),
                          reinterpret_cast<Reg::RegTensor<uint16_t>&>(oh));
        Reg::StoreAlign(reinterpret_cast<__ubuf__ uint16_t*>(source), packed, all16);
        lo = reinterpret_cast<Reg::RegTensor<float>&>(ol);
        hi = reinterpret_cast<Reg::RegTensor<float>&>(oh);
        Reg::Mul(acc, lo, lo, full);
        Reg::MulAddDst(acc, hi, hi, full);
        Reg::StoreAlign<float, Reg::DataCopyMode::DATA_BLOCK_COPY, Reg::PostLiteral::POST_MODE_UPDATE>(
            destination, lo, stageStride, kPackedNzRowStride * stageStride, full);
        Reg::StoreAlign<float, Reg::DataCopyMode::DATA_BLOCK_COPY, Reg::PostLiteral::POST_MODE_UPDATE>(
            destination, hi, stageStride, kPackedNzRowStride * stageStride, full);
        Reg::Reduce<Reg::ReduceType::SUM>(sum, acc, full);
        Reg::Store<float>(squares + panel * kRegFloatLanes + row, sum, 1U);
    }
    if constexpr (LAST_PANEL) {
        Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
        Reg::LoadAlign(sum, squares);
        for (uint16_t k = 1U; k <= static_cast<uint16_t>(panel); ++k) {
            Reg::LoadAlign(previous, squares + kRegFloatLanes * k);
            Reg::Add(sum, sum, previous, full);
        }
        Reg::StoreAlign(squares, sum, full);
    }
}

template <typename T, bool LAST_PANEL>
__aicore__ inline void MidProjectionStageTile(__ubuf__ T* input, uint32_t rows, uint32_t stageStride,
                                              __ubuf__ float* stage, __ubuf__ float* squares,
                                              __ubuf__ RmsWeightType* gamma, __ubuf__ float* rstd, uint32_t panel)
{
    static_assert(IsSameType<T, bfloat16_t>::value);
    const uint16_t rowCount = static_cast<uint16_t>(rows);
    asc_vf_call<MidProjectionStageTileVf<T, LAST_PANEL>>(input, rowCount, stageStride, stage, squares, gamma, rstd,
                                                         panel);
}

/** Pack A in ND (r*S+c) or NZ ((c/8)*R*8+r*8+c%8) while accumulating Pre statistics in one VF.
 * Keep the two 64-lane halves in reduction order. */
template <typename T, bool PACKED_NZ, bool WRITE_STAGE = true, uint32_t STATIC_K = 0U>
__aicore__ inline void PrepareProjectionStageTile(__ubuf__ T* input, uint32_t rows, uint32_t kCount,
                                                  uint32_t stageStride, __ubuf__ float* stage, __ubuf__ float* squares)
{
    const uint16_t passes = static_cast<uint16_t>(kCount / kRegPairLanes);
    const uint16_t groups = static_cast<uint16_t>((rows + kRegLaneRounding) / kRegFloatLanes);
    __VEC_SCOPE__
    {
        Reg::MaskReg full = MaskForCount(kRegFloatLanes);
        Reg::MaskReg rowMask, validRows;
        Reg::RegTensor<float> lo, hi;
        Reg::RegTensor<int32_t> indices;
        Reg::RegTensor<float> packedSums, acc, sum, broadcast, previous;
        Reg::Arange(indices, 0);
        for (uint16_t group = 0U; group < groups; ++group) {
            const uint32_t firstRow = static_cast<uint32_t>(group) * kRegFloatLanes;
            const uint16_t rowCount = static_cast<uint16_t>(AscendC::Std::min(rows - firstRow, kRegFloatLanes));
            Reg::Duplicate(packedSums, 0.0f);
            for (uint16_t row = 0U; row < rowCount; ++row) {
                auto source = input + (firstRow + row) * (STATIC_K == 0U ? kCount : STATIC_K);
                auto destination = stage + (firstRow + row) * (PACKED_NZ ? kPackedNzRowStride : stageStride);
                if constexpr (STATIC_K != kRegPairLanes) {
                    Reg::Duplicate(acc, 0.0f);
                }
                for (uint16_t pass = 0U;
                     pass < static_cast<uint16_t>(STATIC_K == 0U ? passes : STATIC_K / kRegPairLanes); ++pass) {
                    const uint32_t column = static_cast<uint32_t>(pass) * kRegPairLanes;
                    LoadActivation<T>(lo, source + column, full);
                    LoadActivation<T>(hi, source + column + kRegFloatLanes, full);
                    if constexpr (STATIC_K == kRegPairLanes) {
                        Reg::Mul(acc, lo, lo, full);
                    } else {
                        Reg::MulAddDst(acc, lo, lo, full);
                    }
                    Reg::MulAddDst(acc, hi, hi, full);
                    if constexpr (WRITE_STAGE && PACKED_NZ) {
                        Reg::StoreAlign<float, Reg::DataCopyMode::DATA_BLOCK_COPY, Reg::PostLiteral::POST_MODE_UPDATE>(
                            destination, lo, stageStride, kPackedNzRowStride * stageStride, full);
                        Reg::StoreAlign<float, Reg::DataCopyMode::DATA_BLOCK_COPY, Reg::PostLiteral::POST_MODE_UPDATE>(
                            destination, hi, stageStride, kPackedNzRowStride * stageStride, full);
                    } else if constexpr (WRITE_STAGE) {
                        Reg::StoreAlign(destination + column, lo, full);
                        Reg::StoreAlign(destination + column + kRegFloatLanes, hi, full);
                    }
                }
                Reg::Reduce<Reg::ReduceType::SUM>(sum, acc, full);
                Reg::Duplicate(broadcast, sum, full);
                Reg::Compares<int32_t, AscendC::CMPMODE::EQ>(rowMask, indices, static_cast<int32_t>(row), full);
                Reg::Select(packedSums, broadcast, packedSums, rowMask);
            }
            uint32_t count = rowCount;
            validRows = Reg::UpdateMask<float>(count);
            Reg::LoadAlign(previous, squares + firstRow);
            Reg::Add(packedSums, packedSums, previous, validRows);
            Reg::StoreAlign(squares + firstRow, packedSums, validRows);
        }
    }
}

/** Pack A in ND or NZ. Each row in a pair keeps its own ordered FP32 square sum. */
template <typename T, bool PACKED_NZ = false, bool WRITE_STAGE = true>
__aicore__ inline void PrepareProjectionTile(__ubuf__ T* input, uint32_t rows, uint32_t kCount, uint32_t stageStride,
                                             __ubuf__ float* stage, __ubuf__ float* squares)
{
    if (kCount == kRegPairLanes) {
        PrepareProjectionStageTile<T, PACKED_NZ, WRITE_STAGE, kRegPairLanes>(input, rows, kCount, stageStride, stage,
                                                                             squares);
        return;
    }
    if (kCount % kRegPairLanes == 0U) {
        PrepareProjectionStageTile<T, PACKED_NZ, WRITE_STAGE>(input, rows, kCount, stageStride, stage, squares);
        return;
    }

    const uint16_t rowCount = static_cast<uint16_t>(rows);
    const uint16_t repeats = static_cast<uint16_t>((kCount + kRegLaneRounding) / kRegFloatLanes);
    const uint16_t pairedRows = rowCount / kPairedRows;
    const uint16_t tailRow = pairedRows * kPairedRows;
    __VEC_SCOPE__
    {
        Reg::RegTensor<float> sum;
        Reg::RegTensor<float> value;
        Reg::RegTensor<float> partial;
        Reg::RegTensor<float> previous;
        Reg::MaskReg mask;
        Reg::MaskReg fullMask = MaskForCount(kRegFloatLanes);
        Reg::MaskReg scalarMask = MaskForCount(1U);
        Reg::RegTensor<float> sumNext;
        Reg::RegTensor<float> valueNext;
        Reg::RegTensor<float> partialNext;
        Reg::RegTensor<float> previousNext;
        // Interleave two rows while preserving each row's ordered FP32 reduction.
        for (uint16_t pair = 0; pair < pairedRows; ++pair) {
            const uint32_t row = pair * kPairedRows;
            Reg::Duplicate(sum, 0.0f, fullMask);
            auto inputRow = input + row * kCount;
            auto stageRow = stage + row * (PACKED_NZ ? kPackedNzRowStride : stageStride);
            uint32_t remaining = kCount;
            Reg::Duplicate(sumNext, 0.0f, fullMask);
            auto inputRowNext = input + (row + 1U) * kCount;
            auto stageRowNext = stage + (row + 1U) * (PACKED_NZ ? kPackedNzRowStride : stageStride);
            for (uint16_t repeat = 0; repeat < repeats; ++repeat) {
                const uint32_t column = repeat * kRegFloatLanes;
                mask = Reg::UpdateMask<float>(remaining);
                LoadActivation<T, true>(value, inputRow + column, mask);
                LoadActivation<T, true>(valueNext, inputRowNext + column, mask);
                if constexpr (WRITE_STAGE && PACKED_NZ) {
                    Reg::StoreAlign<float, Reg::DataCopyMode::DATA_BLOCK_COPY>(stageRow + column * stageStride, value,
                                                                               stageStride, mask);
                } else if constexpr (WRITE_STAGE) {
                    Reg::StoreAlign<float>(stageRow + column, value, mask);
                }
                Reg::MulAddDst(sum, value, value, fullMask);
                if constexpr (WRITE_STAGE && PACKED_NZ) {
                    Reg::StoreAlign<float, Reg::DataCopyMode::DATA_BLOCK_COPY>(stageRowNext + column * stageStride,
                                                                               valueNext, stageStride, mask);
                } else if constexpr (WRITE_STAGE) {
                    Reg::StoreAlign<float>(stageRowNext + column, valueNext, mask);
                }
                Reg::MulAddDst(sumNext, valueNext, valueNext, fullMask);
            }
            Reg::Reduce<Reg::ReduceType::SUM>(partial, sum, fullMask);
            Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(previous, squares + row);
            Reg::Add(partial, previous, partial, scalarMask);
            Reg::Store<float>(squares + row, partial, 1U);
            Reg::Reduce<Reg::ReduceType::SUM>(partialNext, sumNext, fullMask);
            Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(previousNext, squares + row + 1U);
            Reg::Add(partialNext, previousNext, partialNext, scalarMask);
            Reg::Store<float>(squares + row + 1U, partialNext, 1U);
        }
        for (uint16_t row = tailRow; row < rowCount; ++row) {
            Reg::Duplicate(sum, 0.0f, fullMask);
            auto inputRow = input + row * kCount;
            auto stageRow = stage + row * (PACKED_NZ ? kPackedNzRowStride : stageStride);
            uint32_t remaining = kCount;
            for (uint16_t repeat = 0; repeat < repeats; ++repeat) {
                const uint32_t column = repeat * kRegFloatLanes;
                mask = Reg::UpdateMask<float>(remaining);
                LoadActivation<T, true>(value, inputRow + column, mask);
                if constexpr (WRITE_STAGE && PACKED_NZ) {
                    Reg::StoreAlign<float, Reg::DataCopyMode::DATA_BLOCK_COPY>(stageRow + column * stageStride, value,
                                                                               stageStride, mask);
                } else if constexpr (WRITE_STAGE) {
                    Reg::StoreAlign<float>(stageRow + column, value, mask);
                }
                Reg::MulAddDst(sum, value, value, fullMask);
            }
            Reg::Reduce<Reg::ReduceType::SUM>(partial, sum, fullMask);
            Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(previous, squares + row);
            Reg::Add(partial, previous, partial, scalarMask);
            Reg::Store<float>(squares + row, partial, 1U);
        }
    }
}

using namespace AscendC;

/** Apply the row inverse before the affine projection. Keep both multiply rounding points. */
__simd_callee__ __forceinline__ Reg::RegTensor<float> ProjectionLogits(Reg::RegTensor<float> mix,
                                                                       Reg::RegTensor<float> inverse,
                                                                       Reg::RegTensor<float> scale,
                                                                       Reg::RegTensor<float> bias, Reg::MaskReg valid)
{
    Reg::RegTensor<float> logits;
    Reg::Mul(logits, mix, inverse, valid);
    Reg::Mul(logits, logits, scale, valid);
    Reg::Add(logits, logits, bias, valid);
    return logits;
}

/** Compute exp(-z) for the pre and post lanes. Paired Fused256 uses ExpSub instead. */
__simd_callee__ __forceinline__ Reg::RegTensor<float> ExpNegative(Reg::RegTensor<float> z, Reg::MaskReg lanes)
{
    Reg::RegTensor<float> value;
    Reg::Neg(value, z, lanes);
    Reg::Exp(value, value, lanes);
    return value;
}

/** Merge sigmoid(z)+eps and postScale*sigmoid(z), preserving the raw residual logits. */
__simd_callee__ __forceinline__ Reg::RegTensor<float> MergeGateLogits(
    Reg::RegTensor<float>& gate, Reg::RegTensor<float> z, Reg::RegTensor<float> expNeg, Reg::RegTensor<float> ones,
    Reg::MaskReg sigmoidLanes, Reg::MaskReg preLanes, float eps, float postScale)
{
    Reg::RegTensor<float> sigmoid;
    Reg::RegTensor<float> pre;
    Reg::RegTensor<float> post;
    Reg::RegTensor<float> result;
    Reg::Adds(sigmoid, expNeg, 1.0f, sigmoidLanes);
    Reg::Div(sigmoid, ones, sigmoid, sigmoidLanes);
    Reg::Adds(pre, sigmoid, eps, sigmoidLanes);
    Reg::Muls(post, sigmoid, postScale, sigmoidLanes);
    Reg::Select(gate, pre, post, preLanes);
    Reg::Select(result, gate, z, sigmoidLanes);
    return result;
}

/** Group 0 stores sum(P) * rsqrt(sum(S)/K + eps) in K order. Readout still uses unscaled x2.
 * Refine finite inverses once and preserve rsqrt(+Inf)=0. */
template <bool KEEP_ORIGINAL_ORDER = false>
__aicore__ inline void NormalizeProjectionRows(__ubuf__ float* partial, __ubuf__ float* rms, uint32_t rows,
                                               uint32_t rowStride, uint32_t groupStride, uint32_t groups,
                                               uint32_t rmsStride, uint32_t kGrid, uint32_t k, float eps)
{
    const uint16_t rowCount = static_cast<uint16_t>(rows);
    const uint16_t groupCount = static_cast<uint16_t>(groups);
    const uint16_t shardCount = static_cast<uint16_t>(kGrid);
    const float kLength = static_cast<float>(k);
    const float meanScale = 1.0f / kLength;
    __VEC_SCOPE__
    {
        Reg::MaskReg mask = MaskForCount(kProjectionCoefficientElements);
        Reg::MaskReg finite;
        Reg::RegTensor<float> sum, value, squares, mean, inverse, one, kVec;
        Reg::RegTensor<float> initialInverse, negative, product, error, halfInverse, limit;
        Reg::Duplicate(one, 1.0f, mask);
        if constexpr (!KEEP_ORIGINAL_ORDER) {
            Reg::Duplicate(kVec, kLength, mask);
            Reg::Duplicate(limit, FLT_MAX, mask);
        }
        for (uint16_t row = 0; row < rowCount; ++row) {
            auto partialRow = partial + row * rowStride;
            auto rmsRow = rms + row;
            Reg::Duplicate(sum, 0.0f, mask);
            for (uint16_t group = 0; group < groupCount; ++group) {
                Reg::LoadAlign(value, partialRow + group * groupStride);
                Reg::Add(sum, sum, value, mask);
            }
            Reg::Duplicate(squares, 0.0f, mask);
            for (uint16_t shard = 0; shard < shardCount; ++shard) {
                Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(value, rmsRow + shard * rmsStride);
                Reg::Add(squares, squares, value, mask);
            }
            if constexpr (KEEP_ORIGINAL_ORDER) {
                Reg::Muls(mean, squares, meanScale, mask);
                Reg::Adds(mean, mean, eps, mask);
                inverse = InverseRoot(mean, one, mask);
            } else {
                Reg::Div(mean, squares, kVec, mask);
                Reg::Adds(mean, mean, eps, mask);
                inverse = InverseRoot(mean, one, mask);
                Reg::Adds(initialInverse, inverse, 0.0f, mask);
                Reg::Muls(negative, inverse, -1.0f, mask);
                Reg::Mul(product, inverse, mean, mask);
                Reg::Duplicate(error, 1.0f, mask);
                Reg::MulAddDst(error, product, negative, mask);
                Reg::Muls(halfInverse, inverse, kNewtonHalf, mask);
                Reg::MulAddDst(inverse, error, halfInverse, mask);
                Reg::Compare<float, CMPMODE::LE>(finite, mean, limit, mask);
                Reg::Select(inverse, inverse, initialInverse, finite);
            }
            Reg::Mul(sum, sum, inverse, mask);
            Reg::StoreAlign(partialRow, sum, mask);
        }
    }
}

/** Keep Mul and Add separate for z = alpha * normalized + bias.
 * For widths [4,4,16], emit sigmoid(z_pre)+eps, hc_post_scale*sigmoid(z_post) and z_res.
 * Each plane reserves width * alignedRows. Only Res enters Sinkhorn. Keep shifted_prev_mix separate. */
__aicore__ inline void ComputeGateRows(__ubuf__ float* normalized, __ubuf__ float* alpha, __ubuf__ float* bias,
                                       float eps, float hcPostScale, uint32_t rows, uint32_t rowStride,
                                       uint32_t alignedRows, __ubuf__ float* coefficients, float sinkhornEps = 1.0e-6f,
                                       uint32_t sinkhornIters = 0U)
{
    const uint16_t rowCount = static_cast<uint16_t>(rows);
    __VEC_SCOPE__
    {
        Reg::MaskReg headMask = MaskForCount(kHeadCount);
        Reg::MaskReg sigmoidMask = MaskForCount(kGateGroupElements);
        Reg::MaskReg resMask = MaskForCount(kHeadMatrixElements);
        Reg::MaskReg affineMask = MaskForCount(kProjectionCoefficientElements);
        Reg::RegTensor<uint32_t> indices, postIndices, resIndices;
        Reg::RegTensor<float> alphaPre, alphaPost, alphaRes, scale, offset;
        Reg::RegTensor<float> projected, logits, residual, negative, expValue, one, gate, post;
        Reg::Arange(reinterpret_cast<Reg::RegTensor<int32_t>&>(indices), 0);
        Reg::Adds(postIndices, indices, kHeadCount, headMask);
        Reg::Adds(resIndices, indices, kGateGroupElements, resMask);
        Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(alphaPre, alpha);
        Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(alphaPost, alpha + 1U);
        Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(alphaRes, alpha + 2U);
        Reg::Select(scale, alphaPost, alphaRes, sigmoidMask);
        Reg::Select(scale, alphaPre, scale, headMask);
        Reg::Gather(offset, bias, indices, affineMask);
        Reg::Duplicate(one, 1.0f, sigmoidMask);
        for (uint16_t row = 0; row < rowCount; ++row) {
            auto normalizedRow = normalized + row * rowStride;
            auto preRow = coefficients + row * kHeadCount;
            auto postRow = preRow + alignedRows * kHeadCount;
            auto resRow = coefficients + alignedRows * kGateGroupElements + row * kHeadMatrixElements;
            Reg::Gather(projected, normalizedRow, indices, affineMask);
            Reg::Mul(logits, projected, scale, affineMask);
            Reg::Add(logits, logits, offset, affineMask);
            Reg::Gather(residual, logits, resIndices);
            Reg::Store<float>(resRow, residual, kHeadMatrixElements);
            Reg::Muls(negative, logits, -1.0f, sigmoidMask);
            Reg::Exp(expValue, negative, sigmoidMask);
            Reg::Add(expValue, expValue, one, sigmoidMask);
            Reg::Div(gate, one, expValue, sigmoidMask);
            Reg::Gather(post, gate, postIndices);
            Reg::Muls(post, post, hcPostScale, headMask);
            Reg::Store<float>(postRow, post, kHeadCount);
            Reg::Adds(gate, gate, eps, headMask);
            Reg::Store<float>(preRow, gate, kHeadCount);
        }
    }
    ComputeSinkhorn4x4Rows(coefficients + alignedRows * kGateGroupElements, rows, sinkhornEps, sinkhornIters);
}

/** Readout uses one multiply and three ordered FMAs. The caller owns rounding and square accumulation. */
__simd_callee__ __forceinline__ Reg::RegTensor<float> MixFourHeads(Reg::RegTensor<float> x0, Reg::RegTensor<float> x1,
                                                                   Reg::RegTensor<float> x2, Reg::RegTensor<float> x3,
                                                                   Reg::RegTensor<float> w0, Reg::RegTensor<float> w1,
                                                                   Reg::RegTensor<float> w2, Reg::RegTensor<float> w3,
                                                                   Reg::MaskReg mask)
{
    Reg::RegTensor<float> sum;
    Reg::Mul(sum, x0, w0, mask);
    Reg::MulAddDst(sum, x1, w1, mask);
    Reg::MulAddDst(sum, x2, w2, mask);
    Reg::MulAddDst(sum, x3, w3, mask);
    return sum;
}

template <typename T>
__simd_callee__ __forceinline__ Reg::RegTensor<float> LoadAndMixHeads(__ubuf__ T* x, uint32_t stride,
                                                                      Reg::RegTensor<float> w0,
                                                                      Reg::RegTensor<float> w1,
                                                                      Reg::RegTensor<float> w2,
                                                                      Reg::RegTensor<float> w3, Reg::MaskReg mask)
{
    Reg::RegTensor<float> x0, x1, x2, x3;
    LoadActivation(x0, x, mask);
    LoadActivation(x1, x + stride, mask);
    LoadActivation(x2, x + 2U * stride, mask);
    LoadActivation(x3, x + 3U * stride, mask);
    return MixFourHeads(x0, x1, x2, x3, w0, w1, w2, w3, mask);
}

/** hIn[d] = Cast<T>(sum_n hPre[n] * x2[n,d]), using the selected current or shifted weights.
 * RMS1 squares the rounded hIn in even and odd 64-column groups. */
template <typename T>
__simd_callee__ inline void AccumulateHInRowRegisters(__ubuf__ float* hPre, __ubuf__ T* x2, uint32_t d, uint32_t dStart,
                                                      uint32_t dCount, __ubuf__ T* output,
                                                      Reg::RegTensor<float>& square)
{
    const uint16_t pairedRepeats = static_cast<uint16_t>(dCount / kRegPairLanes);
    const uint32_t pairedElements = static_cast<uint32_t>(pairedRepeats) * kRegPairLanes;
    const uint32_t tailElements = dCount - pairedElements;
    const uint16_t tailRepeats = static_cast<uint16_t>((tailElements + kRegLaneRounding) / kRegFloatLanes);
    Reg::MaskReg mask;
    Reg::RegTensor<T> input;
    Reg::RegTensor<float> value;
    Reg::RegTensor<float> weight0, weight1, weight2, weight3;
    Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(weight0, hPre);
    Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(weight1, hPre + 1);
    Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(weight2, hPre + 2);
    Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(weight3, hPre + 3);
    Reg::RegTensor<float> sum;
    Reg::RegTensor<T> result;
    Reg::RegTensor<float> squareSum;
    Reg::MaskReg fullMask = Compute::MaskForCount(kRegFloatLanes);
    Reg::Duplicate(squareSum, 0.0f, fullMask);
    Reg::RegTensor<float> oddSquares;
    Reg::Duplicate(oddSquares, 0.0f, fullMask);
    auto x2Head0 = x2 + 0U * d + dStart;
    auto x2Head1 = x2 + 1U * d + dStart;
    auto x2Head2 = x2 + 2U * d + dStart;
    auto x2Head3 = x2 + 3U * d + dStart;
    for (uint16_t repeat = 0; repeat < pairedRepeats; ++repeat) {
        Reg::RegTensor<T> input1, result1;
        Reg::RegTensor<float> value1, sum1;
        const uint32_t offset0 = repeat * kRegPairLanes;
        const uint32_t offset1 = offset0 + kRegFloatLanes;
        Reg::LoadAlign<T, Reg::LoadDist::DIST_UNPACK_B16>(input, x2Head0 + offset0);
        Reg::LoadAlign<T, Reg::LoadDist::DIST_UNPACK_B16>(input1, x2Head0 + offset1);
        Reg::Cast<float, T, kCastInputToFloat>(value, input, fullMask);
        Reg::Cast<float, T, kCastInputToFloat>(value1, input1, fullMask);
        Reg::Mul(sum, value, weight0, fullMask);
        Reg::Mul(sum1, value1, weight0, fullMask);
        Reg::LoadAlign<T, Reg::LoadDist::DIST_UNPACK_B16>(input, x2Head1 + offset0);
        Reg::LoadAlign<T, Reg::LoadDist::DIST_UNPACK_B16>(input1, x2Head1 + offset1);
        Reg::Cast<float, T, kCastInputToFloat>(value, input, fullMask);
        Reg::Cast<float, T, kCastInputToFloat>(value1, input1, fullMask);
        Reg::MulAddDst(sum, value, weight1, fullMask);
        Reg::MulAddDst(sum1, value1, weight1, fullMask);
        Reg::LoadAlign<T, Reg::LoadDist::DIST_UNPACK_B16>(input, x2Head2 + offset0);
        Reg::LoadAlign<T, Reg::LoadDist::DIST_UNPACK_B16>(input1, x2Head2 + offset1);
        Reg::Cast<float, T, kCastInputToFloat>(value, input, fullMask);
        Reg::Cast<float, T, kCastInputToFloat>(value1, input1, fullMask);
        Reg::MulAddDst(sum, value, weight2, fullMask);
        Reg::MulAddDst(sum1, value1, weight2, fullMask);
        Reg::LoadAlign<T, Reg::LoadDist::DIST_UNPACK_B16>(input, x2Head3 + offset0);
        Reg::LoadAlign<T, Reg::LoadDist::DIST_UNPACK_B16>(input1, x2Head3 + offset1);
        Reg::Cast<float, T, kCastInputToFloat>(value, input, fullMask);
        Reg::Cast<float, T, kCastInputToFloat>(value1, input1, fullMask);
        Reg::MulAddDst(sum, value, weight3, fullMask);
        Reg::MulAddDst(sum1, value1, weight3, fullMask);
        Reg::Cast<T, float, kCastFloatToInput>(result, sum, fullMask);
        Reg::Cast<T, float, kCastFloatToInput>(result1, sum1, fullMask);
        Reg::StoreAlign<T, Reg::StoreDist::DIST_PACK_B32>(output + offset0, result, fullMask);
        Reg::StoreAlign<T, Reg::StoreDist::DIST_PACK_B32>(output + offset1, result1, fullMask);
        Reg::Cast<float, T, kCastInputToFloat>(value, result, fullMask);
        Reg::Cast<float, T, kCastInputToFloat>(value1, result1, fullMask);
        Reg::MulAddDst(squareSum, value, value, fullMask);
        Reg::MulAddDst(oddSquares, value1, value1, fullMask);
    }
    uint32_t remaining = tailElements;
    for (uint16_t repeat = 0U; repeat < tailRepeats; ++repeat) {
        const uint32_t tileOffset = pairedElements + repeat * kRegCastVectorLanes;
        mask = Reg::UpdateMask<float>(remaining);
        sum = LoadAndMixHeads(x2Head0 + tileOffset, d, weight0, weight1, weight2, weight3, mask);
        Reg::Cast<T, float, kCastFloatToInput>(result, sum, mask);
        Reg::StoreAlign<T, Reg::StoreDist::DIST_PACK_B32>(output + tileOffset, result, mask);
        Reg::Cast<float, T, kCastInputToFloat>(value, result, mask);
        Reg::MulAddDst(squareSum, value, value, fullMask);
    }
    square = ReduceSquarePair(squareSum, oddSquares, fullMask);
}

template <typename T>
__simd_vf__ inline void ComputeSingleHInRowVf(__ubuf__ float* hPre, __ubuf__ T* x2, uint32_t d, uint32_t dStart,
                                              uint32_t dCount, __ubuf__ T* hIn, __ubuf__ float* sumSquares)
{
    Reg::RegTensor<float> square;
    AccumulateHInRowRegisters<T>(hPre, x2, d, dStart, dCount, hIn, square);
    Reg::Store<float>(sumSquares, square, 1U);
}

template <typename T>
__aicore__ inline void ComputeHInTile(__ubuf__ float* hPre, __ubuf__ T* x2, uint32_t d, uint32_t dStart,
                                      uint32_t dCount, __ubuf__ T* hIn, __ubuf__ float* sumSquares,
                                      uint32_t rowCount = 1U)
{
    if constexpr (!IsSameType<T, float>::value) {
        if (rowCount == 1U) {
            asc_vf_call<ComputeSingleHInRowVf<T>>(hPre, x2, d, dStart, dCount, hIn, sumSquares);
            return;
        }
    }
    const uint16_t repeatTimes = static_cast<uint16_t>((dCount + kRegCastVectorLanes - 1U) / kRegCastVectorLanes);
    const uint16_t pairedRepeats = static_cast<uint16_t>(repeatTimes / kVectorSegmentsPerPair);
    const uint16_t tailStart = static_cast<uint16_t>(pairedRepeats * kVectorSegmentsPerPair);
    __VEC_SCOPE__
    {
        for (uint16_t row = 0U; row < static_cast<uint16_t>(rowCount); ++row) {
            Reg::MaskReg mask;
            Reg::RegTensor<float> weight0, weight1, weight2, weight3;
            Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(weight0, hPre + row * kHeadCount);
            Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(weight1, hPre + row * kHeadCount + 1);
            Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(weight2, hPre + row * kHeadCount + 2);
            Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(weight3, hPre + row * kHeadCount + 3);
            Reg::RegTensor<float> sum;
            Reg::RegTensor<float> squareSum, square;
            Reg::MaskReg fullMask = Compute::MaskForCount(kRegFloatLanes);
            Reg::Duplicate(squareSum, 0.0f, fullMask);
            uint32_t remaining = dCount;
            Reg::RegTensor<float> oddSquares;
            Reg::Duplicate(oddSquares, 0.0f, fullMask);
            auto x2Row = x2 + row * kHeadCount * d + dStart;
            for (uint16_t repeat = 0; repeat < pairedRepeats; ++repeat) {
                {
                    const uint32_t tileOffset = (repeat * kVectorSegmentsPerPair + 0U) * kRegCastVectorLanes;
                    mask = Reg::UpdateMask<float>(remaining);
                    sum = LoadAndMixHeads(x2Row + tileOffset, d, weight0, weight1, weight2, weight3, mask);
                    StoreActivation<T, true>(hIn + row * dCount + tileOffset, sum, mask);
                    Reg::MulAddDst(squareSum, sum, sum, fullMask);
                }
                {
                    const uint32_t tileOffset = (repeat * kVectorSegmentsPerPair + 1U) * kRegCastVectorLanes;
                    mask = Reg::UpdateMask<float>(remaining);
                    sum = LoadAndMixHeads(x2Row + tileOffset, d, weight0, weight1, weight2, weight3, mask);
                    StoreActivation<T, true>(hIn + row * dCount + tileOffset, sum, mask);
                    Reg::MulAddDst(oddSquares, sum, sum, fullMask);
                }
            }
            for (uint16_t repeat = tailStart; repeat < repeatTimes; ++repeat) {
                const uint32_t tileOffset = repeat * kRegCastVectorLanes;
                mask = Reg::UpdateMask<float>(remaining);
                sum = LoadAndMixHeads(x2Row + tileOffset, d, weight0, weight1, weight2, weight3, mask);
                StoreActivation<T, true>(hIn + row * dCount + tileOffset, sum, mask);
                Reg::MulAddDst(squareSum, sum, sum, fullMask);
            }
            square = ReduceSquarePair(squareSum, oddSquares, fullMask);
            Reg::Store<float>(sumSquares + row, square, 1U);
        }
    }
}

} // namespace MegaMhc::Compute

#endif // OPS_TRANSFORMER_MHC_MEGA_MHC_PRE_H
