/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef OPS_TRANSFORMER_MHC_MEGA_MHC_SINKHORN_H
#define OPS_TRANSFORMER_MHC_MEGA_MHC_SINKHORN_H

#include <cfloat>

#include "rms_norm_common.h"

namespace MegaMhc::Compute {

// The first column denominator can reach 1 + (kHeadCount + 1) * eps.
constexpr float kSinkhornScaleThreshold = FLT_MAX / 8.0f;

/** Reduce each independent four-lane row and broadcast its sum or maximum. */
template <bool MAXIMUM, bool SINGLE = false>
__simd_callee__ inline void SinkhornRowReduce(Reg::RegTensor<float>& result, Reg::RegTensor<float>& row,
                                              Reg::MaskReg& mask)
{
    if constexpr (SINGLE) {
        Reg::RegTensor<float> reduced;
        if constexpr (MAXIMUM) {
            Reg::ReduceDataBlock<Reg::ReduceType::MAX>(reduced, row, mask);
        } else {
            Reg::ReduceDataBlock<Reg::ReduceType::SUM>(reduced, row, mask);
        }
        Reg::Duplicate<float>(result, reduced, mask);
    } else {
        Reg::RegTensor<float> even, odd, first, second;
        Reg::DeInterleave(even, odd, row, row);
        if constexpr (MAXIMUM) {
            Reg::Max(even, even, odd, mask);
        } else {
            Reg::Add(even, even, odd, mask);
        }
        Reg::DeInterleave(first, second, even, even);
        if constexpr (MAXIMUM) {
            Reg::Max(first, first, second, mask);
        } else {
            Reg::Add(first, first, second, mask);
        }
        Reg::Interleave(even, odd, first, first);
        Reg::Interleave(result, odd, even, even);
    }
}

template <bool SINGLE = false>
__simd_callee__ inline void SinkhornSoftmaxRow(Reg::RegTensor<float>& row, float eps, Reg::MaskReg& mask)
{
    Reg::RegTensor<float> reduction;
    SinkhornRowReduce<true, SINGLE>(reduction, row, mask);
    Reg::Sub(row, row, reduction, mask);
    Reg::Exp(row, row, mask);
    SinkhornRowReduce<false, SINGLE>(reduction, row, mask);
    Reg::Div(row, row, reduction, mask);
    Reg::Adds(row, row, eps, mask);
}

template <bool SINGLE = false>
__simd_callee__ inline void SinkhornNormalizeRow(Reg::RegTensor<float>& row, float eps, Reg::MaskReg& mask)
{
    Reg::RegTensor<float> reduction;
    SinkhornRowReduce<false, SINGLE>(reduction, row, mask);
    Reg::Adds(reduction, reduction, eps, mask);
    Reg::Div(row, row, reduction, mask);
}

template <bool SCALE_INPUT = false>
__simd_callee__ inline void SinkhornNormalizeColumns(Reg::RegTensor<float>& row0, Reg::RegTensor<float>& row1,
                                                     Reg::RegTensor<float>& row2, Reg::RegTensor<float>& row3,
                                                     float eps, Reg::MaskReg& mask)
{
    if constexpr (SCALE_INPUT) {
        constexpr float scale = 0.125f;
        Reg::Muls(row0, row0, scale, mask);
        Reg::Muls(row1, row1, scale, mask);
        Reg::Muls(row2, row2, scale, mask);
        Reg::Muls(row3, row3, scale, mask);
        eps *= scale;
    }
    Reg::RegTensor<float> sum;
    Reg::Add(sum, row0, row1, mask);
    Reg::Add(sum, sum, row2, mask);
    Reg::Add(sum, sum, row3, mask);
    Reg::Adds(sum, sum, eps, mask);
    Reg::Div(row0, row0, sum, mask);
    Reg::Div(row1, row1, sum, mask);
    Reg::Div(row2, row2, sum, mask);
    Reg::Div(row3, row3, sum, mask);
}

template <bool SINGLE = false>
__simd_callee__ inline void SinkhornStep(Reg::RegTensor<float>& row0, Reg::RegTensor<float>& row1,
                                         Reg::RegTensor<float>& row2, Reg::RegTensor<float>& row3, float eps,
                                         Reg::MaskReg& mask)
{
    SinkhornNormalizeRow<SINGLE>(row0, eps, mask);
    SinkhornNormalizeRow<SINGLE>(row1, eps, mask);
    SinkhornNormalizeRow<SINGLE>(row2, eps, mask);
    SinkhornNormalizeRow<SINGLE>(row3, eps, mask);
    SinkhornNormalizeColumns(row0, row1, row2, row3, eps, mask);
}

// One lane per matrix element. XOR neighbors stay within a four-element row.
__simd_callee__ inline void NormalizePackedRows(Reg::RegTensor<float>& values, Reg::RegTensor<uint32_t>& col1,
                                                Reg::RegTensor<uint32_t>& col2, float eps, Reg::MaskReg& mask)
{
    Reg::RegTensor<float> other;
    Reg::RegTensor<float> sum;
    Reg::Gather(other, values, col1);
    Reg::Add(sum, values, other, mask);
    Reg::Gather(other, sum, col2);
    Reg::Add(sum, sum, other, mask);
    Reg::Adds(sum, sum, eps, mask);
    Reg::Div(values, values, sum, mask);
}

/** Keep up to 16 matrices of shape [4,4] in registers across Sinkhorn iterations. Zero iterations retain logits. */
template <bool SCALE_FIRST_COLUMNS, uint32_t PITCH, bool SINGLE = false>
__aicore__ inline void ComputeSinkhorn4x4RowsImpl(__ubuf__ float* matrices, uint32_t rows, float eps,
                                                  uint32_t iterations)
{
    if (iterations == 0U) {
        return;
    }
    constexpr uint32_t tokensPerRegister = kRegFloatLanes / kHeadCount;
    const uint16_t batches = static_cast<uint16_t>((rows + tokensPerRegister - 1U) / tokensPerRegister);
    // Softmax and the first column normalization precede the loop; count only the remaining iterations.
    // AscendC vector scopes require uint16_t loop induction variables and bounds.
    const uint32_t iterationCount = iterations - 1U;
    const uint16_t lowIterations = static_cast<uint16_t>(iterationCount);
    const uint16_t highIterations = static_cast<uint16_t>(iterationCount >> 16);
    constexpr uint16_t kHalfBlockIterations = 32768U;
    constexpr uint16_t kHalfBlockRepeats = 2U;
    __VEC_SCOPE__
    {
        Reg::MaskReg full = MaskForCount(kRegFloatLanes);
        Reg::RegTensor<uint32_t> lane, token, column, index, row1Index, row2Index, row3Index, columnMask;
        Reg::RegTensor<int32_t> shift;
        Reg::Arange(reinterpret_cast<Reg::RegTensor<int32_t>&>(lane), 0);
        Reg::Duplicate(shift, 2, full);
        Reg::Duplicate(columnMask, kHeadCount - 1U, full);
        Reg::ShiftRight(token, lane, shift, full);
        Reg::And(column, lane, columnMask, full);
        Reg::Muls(index, token, PITCH, full);
        Reg::Add(index, index, column, full);
        // Gather/Scatter bases must remain 32B aligned, including the odd matrix rows.
        Reg::Adds(row1Index, index, kHeadCount, full);
        Reg::Adds(row2Index, index, 2U * kHeadCount, full);
        Reg::Adds(row3Index, index, 3U * kHeadCount, full);
        Reg::RegTensor<uint32_t> adjacent, pair, bit;
        Reg::Duplicate(bit, 1U, full);
        Reg::Xor(adjacent, lane, bit, full);
        Reg::Duplicate(bit, 2U, full);
        Reg::Xor(pair, lane, bit, full);
        uint32_t remaining = rows * kHeadCount;
        for (uint16_t batch = 0U; batch < batches; ++batch) {
            Reg::MaskReg mask = Reg::UpdateMask<float>(remaining);
            auto base = matrices + static_cast<uint32_t>(batch) * tokensPerRegister * PITCH;
            Reg::RegTensor<float> row0, row1, row2, row3;
            Reg::Gather(row0, base, index, mask);
            Reg::Gather(row1, base, row1Index, mask);
            Reg::Gather(row2, base, row2Index, mask);
            Reg::Gather(row3, base, row3Index, mask);
            SinkhornSoftmaxRow<SINGLE>(row0, eps, mask);
            SinkhornSoftmaxRow<SINGLE>(row1, eps, mask);
            SinkhornSoftmaxRow<SINGLE>(row2, eps, mask);
            SinkhornSoftmaxRow<SINGLE>(row3, eps, mask);
            SinkhornNormalizeColumns<SCALE_FIRST_COLUMNS>(row0, row1, row2, row3, eps, mask);
            for (uint16_t iteration = 0U; iteration < lowIterations; ++iteration) {
                if constexpr (SINGLE) {
                    SinkhornStep<true>(row0, row1, row2, row3, eps, mask);
                } else {
                    NormalizePackedRows(row0, adjacent, pair, eps, mask);
                    NormalizePackedRows(row1, adjacent, pair, eps, mask);
                    NormalizePackedRows(row2, adjacent, pair, eps, mask);
                    NormalizePackedRows(row3, adjacent, pair, eps, mask);
                    SinkhornNormalizeColumns(row0, row1, row2, row3, eps, mask);
                }
            }
            for (uint16_t high = 0U; high < highIterations; ++high) {
                for (uint16_t half = 0U; half < kHalfBlockRepeats; ++half) {
                    for (uint16_t step = 0U; step < kHalfBlockIterations; ++step) {
                        SinkhornStep<SINGLE>(row0, row1, row2, row3, eps, mask);
                    }
                }
            }
            Reg::Scatter(base, row0, index, mask);
            Reg::Scatter(base, row1, row1Index, mask);
            Reg::Scatter(base, row2, row2Index, mask);
            Reg::Scatter(base, row3, row3Index, mask);
        }
    }
}

template <uint32_t PITCH = kHeadMatrixElements, bool SINGLE = false>
__aicore__ inline void ComputeSinkhorn4x4Rows(__ubuf__ float* matrices, uint32_t rows, float eps, uint32_t iterations)
{
    if (eps > kSinkhornScaleThreshold) {
        ComputeSinkhorn4x4RowsImpl<true, PITCH, SINGLE>(matrices, rows, eps, iterations);
    } else {
        ComputeSinkhorn4x4RowsImpl<false, PITCH, SINGLE>(matrices, rows, eps, iterations);
    }
}

} // namespace MegaMhc::Compute

#endif // OPS_TRANSFORMER_MHC_MEGA_MHC_SINKHORN_H
