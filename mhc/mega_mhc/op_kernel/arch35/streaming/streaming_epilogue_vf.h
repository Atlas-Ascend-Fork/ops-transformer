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

namespace MegaMhc::Streaming::Vf {
// Reduce K-split partials in ascending split order into split 0
template <uint32_t kNumElements>
__simd_vf__ inline void ReduceSplitPartials(__ubuf__ float* partials, uint32_t groups)
{
    constexpr uint32_t VL_b32 = kFp32VectorElements;

    static_assert(kNumElements < VL_b32 || kNumElements % VL_b32 == 0);
    Reg::MaskReg mask_b32;
    if constexpr (kNumElements < VL_b32) {
        uint32_t num_elements = kNumElements;
        mask_b32 = Reg::UpdateMask<float>(num_elements);
    } else {
        mask_b32 = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    }

    for (uint32_t offset = 0; offset < kNumElements; offset += VL_b32) {
        Reg::RegTensor<float> sum, partial;
        Reg::LoadAlign(sum, partials + offset);

        for (uint32_t split_idx = 1; split_idx < groups; ++split_idx) {
            Reg::LoadAlign(partial, partials + split_idx * kNumElements + offset);
            Reg::Add(sum, sum, partial, mask_b32);
        }

        Reg::StoreAlign(partials + offset, sum, mask_b32);
    }
}

// Broadcast each four-lane row or column sum with two butterfly gathers
__simd_callee__ inline void SumMixAxis(Reg::RegTensor<float>& dst, Reg::RegTensor<float> src,
                                       Reg::RegTensor<uint32_t> first_swap_idx,
                                       Reg::RegTensor<uint32_t> second_swap_idx, Reg::MaskReg mask_b32)
{
    Reg::RegTensor<float> neighbor, pair_sum;
    Reg::Gather(neighbor, src, first_swap_idx);
    Reg::Add(pair_sum, src, neighbor, mask_b32);
    Reg::Gather(neighbor, pair_sum, second_swap_idx);
    Reg::Add(dst, pair_sum, neighbor, mask_b32);
}

template <uint32_t BLOCK_M, uint32_t kNumRoutes>
__simd_callee__ inline void ComputeMixSinkhorn(__ubuf__ float* ub_comb_logits, __ubuf__ float* ub_comb,
                                               float sinkhorn_eps, uint32_t num_sinkhorn_iters)
{
    constexpr uint32_t VL_b32 = kFp32VectorElements;

    static_assert(kNumRoutes == kRoutes and BLOCK_M * kNumRoutes * kNumRoutes % VL_b32 == 0);
    constexpr int32_t kNumDataBlockElements = kDataBlockBytes / sizeof(float);
    Reg::MaskReg mask_b32 = Reg::CreateMask<float, Reg::MaskPattern::ALL>();

    Reg::RegTensor<int32_t> lane_idx, index_mask;
    Reg::RegTensor<int32_t> datablock_lane_idx, m_datablock_offset;
    Reg::RegTensor<int32_t> comb_lane_idx, row_max_idx;
    Reg::Arange(lane_idx, 0);

    // Lane 16*t + 4*r + c holds token t, row r, column c of a row-major 4x4 matrix
    // Each eight-lane datablock spans two rows; low/high masks select even/odd rows
    Reg::Duplicate(index_mask, kNumDataBlockElements - 1, mask_b32);
    Reg::And(datablock_lane_idx, lane_idx, index_mask, mask_b32);
    Reg::MaskReg row_mask_b32_low, row_mask_b32_high;
    Reg::Compares<int32_t, CMPMODE::LT>(row_mask_b32_low, datablock_lane_idx, int32_t(kNumRoutes), mask_b32);
    Reg::Compares<int32_t, CMPMODE::GE>(row_mask_b32_high, datablock_lane_idx, int32_t(kNumRoutes), mask_b32);

    // row_max_idx = (lane / 16) * 2 + (lane % 16) / 8: broadcast one packed result per datablock
    Reg::ShiftRights(m_datablock_offset, lane_idx, int16_t(__builtin_ctz(kNumRoutes * kNumRoutes)), mask_b32);
    Reg::ShiftLefts(m_datablock_offset, m_datablock_offset,
                    int16_t(__builtin_ctz(kDataBlockBytes / (kNumRoutes * kFloatBytes))), mask_b32);
    Reg::Duplicate(index_mask, int32_t(kNumRoutes * kNumRoutes - 1), mask_b32);
    Reg::And(comb_lane_idx, lane_idx, index_mask, mask_b32);
    Reg::ShiftRights(row_max_idx, comb_lane_idx, int16_t(__builtin_ctz(kDataBlockBytes / kFloatBytes)), mask_b32);
    Reg::Add(row_max_idx, m_datablock_offset, row_max_idx, mask_b32);

    // Row gathers use lane ^ {1, 2} to swap columns; column gathers use lane ^ {4, 8} to swap rows
    Reg::RegTensor<int32_t> row_swap1;
    Reg::Duplicate(index_mask, 1, mask_b32);
    Reg::Xor(row_swap1, lane_idx, index_mask, mask_b32);
    auto row_swap1_idx = reinterpret_cast<Reg::RegTensor<uint32_t>&>(row_swap1);
    Reg::RegTensor<int32_t> row_swap2;
    Reg::Duplicate(index_mask, 2, mask_b32);
    Reg::Xor(row_swap2, lane_idx, index_mask, mask_b32);
    auto row_swap2_idx = reinterpret_cast<Reg::RegTensor<uint32_t>&>(row_swap2);

    Reg::RegTensor<int32_t> col_swap1;
    Reg::Duplicate(index_mask, int32_t(kNumRoutes), mask_b32);
    Reg::Xor(col_swap1, lane_idx, index_mask, mask_b32);
    auto col_swap1_idx = reinterpret_cast<Reg::RegTensor<uint32_t>&>(col_swap1);
    Reg::RegTensor<int32_t> col_swap2;
    Reg::Duplicate(index_mask, int32_t(2 * kNumRoutes), mask_b32);
    Reg::Xor(col_swap2, lane_idx, index_mask, mask_b32);
    auto col_swap2_idx = reinterpret_cast<Reg::RegTensor<uint32_t>&>(col_swap2);
    auto row_max_broadcast_idx = reinterpret_cast<Reg::RegTensor<uint32_t>&>(row_max_idx);

    // Load combination logits
    constexpr uint32_t kNumVectors = BLOCK_M * kNumRoutes * kNumRoutes / VL_b32;
    Reg::RegTensor<float> comb_values[kNumVectors];
    Reg::RegTensor<float> reduced_values[kNumVectors];
#pragma unroll
    for (uint32_t vector_idx = 0; vector_idx < kNumVectors; ++vector_idx) {
        Reg::LoadAlign(comb_values[vector_idx], ub_comb_logits + vector_idx * VL_b32);
    }

// row_max_low[0..7] = [t0_r0, t0_r2, t1_r0, t1_r2, ...]
// row_max_high[0..7] = [t0_r1, t0_r3, t1_r1, t1_r3, ...]
// Gather broadcasts both maxima over eight lanes; select assigns each row's four lanes its maximum
#pragma unroll
    for (uint32_t vector_idx = 0; vector_idx < kNumVectors; ++vector_idx) {
        Reg::RegTensor<float> row_max_low, row_max_high;
        Reg::RegTensor<uint32_t> row_max_broadcast_low, row_max_broadcast_high;
        Reg::ReduceDataBlock<Reg::ReduceType::MAX>(row_max_low, comb_values[vector_idx], row_mask_b32_low);
        Reg::Gather(row_max_broadcast_low, reinterpret_cast<Reg::RegTensor<uint32_t>&>(row_max_low),
                    row_max_broadcast_idx);
        Reg::ReduceDataBlock<Reg::ReduceType::MAX>(row_max_high, comb_values[vector_idx], row_mask_b32_high);
        Reg::Gather(row_max_broadcast_high, reinterpret_cast<Reg::RegTensor<uint32_t>&>(row_max_high),
                    row_max_broadcast_idx);
        Reg::Select(reduced_values[vector_idx], reinterpret_cast<Reg::RegTensor<float>&>(row_max_broadcast_low),
                    reinterpret_cast<Reg::RegTensor<float>&>(row_max_broadcast_high), row_mask_b32_low);
    }

// Exponentiate logits after subtracting each row maximum
#pragma unroll
    for (uint32_t vector_idx = 0; vector_idx < kNumVectors; ++vector_idx) {
        Reg::ExpSub<float, float>(comb_values[vector_idx], comb_values[vector_idx], reduced_values[vector_idx],
                                  mask_b32);
    }

// First row normalization adds epsilon after division
#pragma unroll
    for (uint32_t vector_idx = 0; vector_idx < kNumVectors; ++vector_idx) {
        SumMixAxis(reduced_values[vector_idx], comb_values[vector_idx], row_swap1_idx, row_swap2_idx, mask_b32);
    }

#pragma unroll
    for (uint32_t vector_idx = 0; vector_idx < kNumVectors; ++vector_idx) {
        Reg::Div(comb_values[vector_idx], comb_values[vector_idx], reduced_values[vector_idx], mask_b32);
        Reg::Adds(comb_values[vector_idx], comb_values[vector_idx], sinkhorn_eps, mask_b32);
    }

// First column normalization adds epsilon to the denominator
#pragma unroll
    for (uint32_t vector_idx = 0; vector_idx < kNumVectors; ++vector_idx) {
        SumMixAxis(reduced_values[vector_idx], comb_values[vector_idx], col_swap1_idx, col_swap2_idx, mask_b32);
    }

#pragma unroll
    for (uint32_t vector_idx = 0; vector_idx < kNumVectors; ++vector_idx) {
        Reg::Adds(reduced_values[vector_idx], reduced_values[vector_idx], sinkhorn_eps, mask_b32);
        Reg::Div(comb_values[vector_idx], comb_values[vector_idx], reduced_values[vector_idx], mask_b32);
    }

    // Repeat row and column normalization in the original FP32 accumulation order
    for (uint32_t iteration_idx = 1; iteration_idx < num_sinkhorn_iters; ++iteration_idx) {
// Normalize rows
#pragma unroll
        for (uint32_t vector_idx = 0; vector_idx < kNumVectors; ++vector_idx) {
            SumMixAxis(reduced_values[vector_idx], comb_values[vector_idx], row_swap1_idx, row_swap2_idx, mask_b32);
        }

#pragma unroll
        for (uint32_t vector_idx = 0; vector_idx < kNumVectors; ++vector_idx) {
            Reg::Adds(reduced_values[vector_idx], reduced_values[vector_idx], sinkhorn_eps, mask_b32);
            Reg::Div(comb_values[vector_idx], comb_values[vector_idx], reduced_values[vector_idx], mask_b32);
        }

// Normalize columns
#pragma unroll
        for (uint32_t vector_idx = 0; vector_idx < kNumVectors; ++vector_idx) {
            SumMixAxis(reduced_values[vector_idx], comb_values[vector_idx], col_swap1_idx, col_swap2_idx, mask_b32);
        }

#pragma unroll
        for (uint32_t vector_idx = 0; vector_idx < kNumVectors; ++vector_idx) {
            Reg::Adds(reduced_values[vector_idx], reduced_values[vector_idx], sinkhorn_eps, mask_b32);
            Reg::Div(comb_values[vector_idx], comb_values[vector_idx], reduced_values[vector_idx], mask_b32);
        }
    }

// Store combination coefficients
#pragma unroll
    for (uint32_t vector_idx = 0; vector_idx < kNumVectors; ++vector_idx) {
        Reg::StoreAlign(ub_comb + vector_idx * VL_b32, comb_values[vector_idx], mask_b32);
    }
}

// Apply HC normalization and the learned affine transform, preserving separate FP32 rounding
__simd_callee__ inline void ApplyMixAffine(Reg::RegTensor<float>& value, Reg::RegTensor<float> rms_scale,
                                           Reg::RegTensor<float> scale, Reg::RegTensor<float> base,
                                           Reg::MaskReg mask_b32)
{
    Reg::Mul(value, value, rms_scale, mask_b32);
    Reg::Mul(value, value, scale, mask_b32);
    Reg::Add(value, value, base, mask_b32);
}

// Sigmoid: 1 / (1 + exp(-value))
__simd_callee__ inline void ComputeSigmoid(Reg::RegTensor<float>& value, Reg::RegTensor<float> zero,
                                           Reg::RegTensor<float> one, Reg::MaskReg mask_b32)
{
    Reg::ExpSub<float, float>(value, zero, value, mask_b32);
    Reg::Adds(value, value, 1.0f, mask_b32);
    Reg::Div(value, one, value, mask_b32);
}

// Normalize Prenorm sums, produce pre/post coefficients, and leave comb logits for Sinkhorn
template <uint32_t SHAPE_N, uint32_t BLOCK_M, uint32_t kNumRoutes>
__simd_callee__ inline void ComputePrePostAndCombLogits(uint32_t shape_h, __ubuf__ float* ub_prenorm,
                                                        __ubuf__ float* ub_hc_sqr_sum, __ubuf__ float* ub_scales,
                                                        __ubuf__ float* ub_bases, __ubuf__ float* ub_pre,
                                                        __ubuf__ float* ub_post, __ubuf__ float* ub_comb_logits,
                                                        float hc_norm_eps, float hc_pre_eps, float hc_post_scale)
{
    constexpr uint32_t VL_b32 = kFp32VectorElements;

    static_assert(kNumRoutes == kRoutes and BLOCK_M * kNumRoutes <= VL_b32);
    static_assert(SHAPE_N == 2 * kNumRoutes + kNumRoutes * kNumRoutes);

    auto mask_b32 = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    uint32_t actual_m = BLOCK_M;
    uint32_t num_coeffs = BLOCK_M * kNumRoutes;
    auto m_mask_b32 = Reg::UpdateMask<float>(actual_m);
    auto coeff_mask_b32 = Reg::UpdateMask<float>(num_coeffs);

    Reg::RegTensor<float> one, zero;
    Reg::RegTensor<float> inverse_hc_width;
    Reg::RegTensor<float> hc_rms_scale_all, bases_all;
    Reg::RegTensor<int32_t> lane_idx;
    Reg::RegTensor<int32_t> route_index_mask, comb_index_mask;
    Reg::RegTensor<int32_t> route_idx, comb_idx;
    Reg::Duplicate(one, 1.0f, mask_b32);
    Reg::Duplicate(zero, 0.0f, mask_b32);
    Reg::Duplicate(inverse_hc_width, 1.0f / float(kNumRoutes * shape_h), mask_b32);

    // Compute one HC RMS scale per token
    Reg::LoadAlign(hc_rms_scale_all, ub_hc_sqr_sum);
    Reg::Mul(hc_rms_scale_all, hc_rms_scale_all, inverse_hc_width, m_mask_b32);
    Reg::Adds(hc_rms_scale_all, hc_rms_scale_all, hc_norm_eps, m_mask_b32);
    Reg::Sqrt(hc_rms_scale_all, hc_rms_scale_all, m_mask_b32);
    Reg::Div(hc_rms_scale_all, one, hc_rms_scale_all, m_mask_b32);

    // Prenorm rows and bases use [pre(4), post(4), row-major comb(16)]
    // route_idx = lane % 4; comb_idx = lane % 16
    Reg::LoadAlign(bases_all, ub_bases);
    Reg::Arange(lane_idx, 0);
    Reg::Duplicate(route_index_mask, kNumRoutes - 1, mask_b32);
    Reg::Duplicate(comb_index_mask, kNumRoutes * kNumRoutes - 1, mask_b32);
    Reg::And(route_idx, lane_idx, route_index_mask, mask_b32);
    Reg::And(comb_idx, lane_idx, comb_index_mask, mask_b32);

    // Pre/post output lane = 4*t + r: pre_idx = 24*t + r, post_idx = pre_idx + 4
    // Gather RMS[t] for all four routes; bases repeat [0..3] and [4..7] per token
    Reg::RegTensor<int32_t> m_idx, prenorm_m_offset;
    Reg::RegTensor<int32_t> pre_idx, post_idx, post_base_idx;
    Reg::RegTensor<float> hc_rms_scale;
    Reg::RegTensor<float> pre_scale, post_scale;
    Reg::RegTensor<float> pre_base, post_base;
    Reg::RegTensor<float> pre_value, post_value;
    Reg::ShiftRights(m_idx, lane_idx, int16_t(__builtin_ctz(kNumRoutes)), mask_b32);
    Reg::Muls(prenorm_m_offset, m_idx, int32_t(SHAPE_N), mask_b32);
    Reg::Add(pre_idx, prenorm_m_offset, route_idx, mask_b32);
    Reg::Adds(post_idx, pre_idx, kNumRoutes, mask_b32);

    Reg::Gather(hc_rms_scale, hc_rms_scale_all, reinterpret_cast<Reg::RegTensor<uint32_t>&>(m_idx));
    Reg::Gather(pre_value, ub_prenorm, reinterpret_cast<Reg::RegTensor<uint32_t>&>(pre_idx), coeff_mask_b32);
    Reg::Gather(post_value, ub_prenorm, reinterpret_cast<Reg::RegTensor<uint32_t>&>(post_idx), coeff_mask_b32);
    Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(pre_scale, ub_scales + kPreScaleIndex);
    Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(post_scale, ub_scales + kPostScaleIndex);
    Reg::Gather(pre_base, bases_all, reinterpret_cast<Reg::RegTensor<uint32_t>&>(route_idx));
    Reg::Adds(post_base_idx, route_idx, kNumRoutes, mask_b32);
    Reg::Gather(post_base, bases_all, reinterpret_cast<Reg::RegTensor<uint32_t>&>(post_base_idx));

    ApplyMixAffine(pre_value, hc_rms_scale, pre_scale, pre_base, mask_b32);
    ApplyMixAffine(post_value, hc_rms_scale, post_scale, post_base, mask_b32);
    ComputeSigmoid(pre_value, zero, one, mask_b32);
    ComputeSigmoid(post_value, zero, one, mask_b32);
    Reg::Adds(pre_value, pre_value, hc_pre_eps, mask_b32);
    Reg::Muls(post_value, post_value, hc_post_scale, mask_b32);

    Reg::StoreAlign(ub_pre, pre_value, coeff_mask_b32);
    Reg::StoreAlign(ub_post, post_value, coeff_mask_b32);

    // Compute combination logits for Sinkhorn
    Reg::RegTensor<int32_t> comb_base_idx;
    Reg::RegTensor<float> comb_base, comb_scale;
    Reg::Adds(comb_base_idx, comb_idx, 2 * kNumRoutes, mask_b32);
    Reg::Gather(comb_base, bases_all, reinterpret_cast<Reg::RegTensor<uint32_t>&>(comb_base_idx));
    Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(comb_scale, ub_scales + kCombScaleIndex);

// Each vector holds four row-major 4x4 matrices: m = 4*vector_idx + lane/16
// Gather prenorm[24*m + 8 + lane%16]; RMS[m] broadcasts across the token's 16 lanes
#pragma unroll
    for (int32_t vector_idx = 0; vector_idx < BLOCK_M * kNumRoutes * kNumRoutes / VL_b32; ++vector_idx) {
        Reg::RegTensor<int32_t> m_idx, prenorm_m_offset;
        Reg::RegTensor<int32_t> prenorm_idx;
        Reg::RegTensor<float> comb_value, hc_rms_scale;
        Reg::ShiftRights(m_idx, lane_idx, int16_t(__builtin_ctz(kNumRoutes * kNumRoutes)), mask_b32);
        Reg::Adds(m_idx, m_idx, vector_idx * (VL_b32 / (kNumRoutes * kNumRoutes)), mask_b32);
        Reg::Muls(prenorm_m_offset, m_idx, int32_t(SHAPE_N), mask_b32);
        Reg::Adds(prenorm_idx, prenorm_m_offset, 2 * kNumRoutes, mask_b32);
        Reg::Add(prenorm_idx, prenorm_idx, comb_idx, mask_b32);

        Reg::Gather(comb_value, ub_prenorm, reinterpret_cast<Reg::RegTensor<uint32_t>&>(prenorm_idx), mask_b32);
        Reg::Gather(hc_rms_scale, hc_rms_scale_all, reinterpret_cast<Reg::RegTensor<uint32_t>&>(m_idx));

        ApplyMixAffine(comb_value, hc_rms_scale, comb_scale, comb_base, mask_b32);

        Reg::StoreAlign(ub_comb_logits + vector_idx * VL_b32, comb_value, mask_b32);
    }
}

template <uint32_t SHAPE_N, uint32_t BLOCK_M, uint32_t kNumRoutes>
__simd_vf__ inline void ComputeMixCoefficients(uint32_t shape_h, __ubuf__ float* ub_prenorm,
                                               __ubuf__ float* ub_hc_sqr_sum, __ubuf__ float* ub_scales,
                                               __ubuf__ float* ub_bases, __ubuf__ float* ub_pre,
                                               __ubuf__ float* ub_post, __ubuf__ float* ub_comb_logits,
                                               __ubuf__ float* ub_comb, float hc_norm_eps, float hc_pre_eps,
                                               float hc_post_scale, float sinkhorn_eps, uint32_t num_sinkhorn_iters)
{
    // Zero iterations returns affine combination logits directly, without softmax or normalization.
    __ubuf__ float* comb_logits = num_sinkhorn_iters == 0U ? ub_comb : ub_comb_logits;
    ComputePrePostAndCombLogits<SHAPE_N, BLOCK_M, kNumRoutes>(shape_h, ub_prenorm, ub_hc_sqr_sum, ub_scales, ub_bases,
                                                              ub_pre, ub_post, comb_logits, hc_norm_eps, hc_pre_eps,
                                                              hc_post_scale);

    if (num_sinkhorn_iters > 0U) {
        // Make combination-logit stores visible to Sinkhorn loads
        Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
        ComputeMixSinkhorn<BLOCK_M, kNumRoutes>(ub_comb_logits, ub_comb, sinkhorn_eps, num_sinkhorn_iters);
    }
}

__simd_vf__ inline void ComputeInverseRmsRows(__ubuf__ float* input, __ubuf__ float* output, uint32_t rows,
                                              uint32_t groups, uint32_t stride, uint32_t d, float epsilon)
{
    auto mask = Reg::UpdateMask<float>(rows);
    Reg::RegTensor<float> sum, partial, one;
    Reg::LoadAlign(sum, input);
    for (uint32_t group = 1U; group < groups; ++group) {
        Reg::LoadAlign(partial, input + group * stride);
        Reg::Add(sum, sum, partial, mask);
    }
    Reg::Muls(sum, sum, 1.0f / float(d), mask);
    Reg::Adds(sum, sum, epsilon, mask);
    Reg::Sqrt(sum, sum, mask);
    Reg::Duplicate(one, 1.0f, mask);
    Reg::Div(sum, one, sum, mask);
    Reg::StoreAlign(output, sum, mask);
}

/** H256 slices; the block form reuses widened gamma across all rows.
 * The caller handles non-H256 tails with the common masked VF. */
template <uint32_t BLOCK_M, typename Weight>
__simd_vf__ inline void ApplyRmsNormRows(__ubuf__ bfloat16_t* y, __ubuf__ float* inverse, __ubuf__ Weight* weight,
                                         uint32_t width)
{
    auto mask16 = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
    auto mask32 = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    Reg::RegTensor<float> rowScale;
    if constexpr (BLOCK_M == 1U) {
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(rowScale, inverse);
    }
#pragma unroll 1
    for (uint32_t h = 0U; h < width; h += kNormSliceElements) {
        Reg::RegTensor<float> gamma[kDeinterleaveParts][kWidenParts];
        if constexpr (IsSameType<Weight, float>::value) {
            Reg::RegTensor<float> even[kDeinterleaveParts], odd[kDeinterleaveParts];
            Reg::LoadAlign<Weight, Reg::LoadDist::DIST_DINTLV_B32>(even[0], odd[0], weight + h);
            Reg::LoadAlign<Weight, Reg::LoadDist::DIST_DINTLV_B32>(even[1], odd[1], weight + h + kB16VectorElements);
            // BF16 deinterleave followed by even/odd widening produces four
            // streams at lanes 4*i + {0, 1, 2, 3}. Match FP32 gamma to them.
            Reg::DeInterleave(gamma[0][0], gamma[0][1], even[0], even[1]);
            Reg::DeInterleave(gamma[1][0], gamma[1][1], odd[0], odd[1]);
        } else {
            Reg::RegTensor<bfloat16_t> packed[kDeinterleaveParts];
            Reg::LoadAlign<Weight, Reg::LoadDist::DIST_DINTLV_B16>(packed[0], packed[1], weight + h);
#pragma unroll
            for (uint32_t parity = 0U; parity < kDeinterleaveParts; ++parity) {
                Reg::Cast<float, bfloat16_t, kWidenEven>(gamma[parity][0], packed[parity], mask16);
                Reg::Cast<float, bfloat16_t, kWidenOdd>(gamma[parity][1], packed[parity], mask16);
            }
        }
#pragma unroll 1
        for (uint32_t row = 0U; row < BLOCK_M; ++row) {
            Reg::RegTensor<bfloat16_t> input[kDeinterleaveParts], result[kDeinterleaveParts];
            Reg::RegTensor<float> scale;
            if constexpr (BLOCK_M == 1U) {
                scale = rowScale;
            } else {
                Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(scale, inverse + row);
            }
            Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_DINTLV_B16>(input[0], input[1], y + row * width + h);
#pragma unroll
            for (uint32_t parity = 0U; parity < kDeinterleaveParts; ++parity) {
                Reg::RegTensor<float> lo, hi;
                Reg::RegTensor<bfloat16_t> outLo, outHi;
                Reg::Cast<float, bfloat16_t, kWidenEven>(lo, input[parity], mask16);
                Reg::Cast<float, bfloat16_t, kWidenOdd>(hi, input[parity], mask16);
                Reg::Mul(lo, lo, scale, mask32);
                Reg::Mul(hi, hi, scale, mask32);
                Reg::Mul(lo, lo, gamma[parity][0], mask32);
                Reg::Mul(hi, hi, gamma[parity][1], mask32);
                Reg::Cast<bfloat16_t, float, kRoundEvenSat>(outLo, lo, mask16);
                Reg::Cast<bfloat16_t, float, kRoundOddSat>(outHi, hi, mask16);
                Reg::Or(reinterpret_cast<Reg::RegTensor<uint16_t>&>(result[parity]),
                        reinterpret_cast<Reg::RegTensor<uint16_t>&>(outLo),
                        reinterpret_cast<Reg::RegTensor<uint16_t>&>(outHi), mask16);
            }
            Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_INTLV_B16>(y + row * width + h, result[0], result[1],
                                                                        mask16);
        }
    }
}
} // namespace MegaMhc::Streaming::Vf
