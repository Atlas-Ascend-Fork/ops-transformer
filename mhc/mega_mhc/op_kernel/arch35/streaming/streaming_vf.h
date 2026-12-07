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
#include "mega_mhc_streaming_layout.h"

namespace MegaMhc::Streaming {
using namespace AscendC;
template <typename T>
using Vector16 = Reg::RegTensor<T>;

// Explicit traits retain the original rounding, saturation and even/odd lanes.
constexpr Reg::CastTrait kRoundEven = {Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING,
                                       RoundMode::CAST_RINT};
constexpr Reg::CastTrait kRoundEvenSat = {Reg::RegLayout::ZERO, Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING,
                                          RoundMode::CAST_RINT};
constexpr Reg::CastTrait kRoundOddSat = {Reg::RegLayout::ONE, Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING,
                                         RoundMode::CAST_RINT};
constexpr Reg::CastTrait kWidenEven = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING,
                                       RoundMode::UNKNOWN};
constexpr Reg::CastTrait kWidenOdd = {Reg::RegLayout::ONE, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING,
                                      RoundMode::UNKNOWN};

template <typename T>
__simd_callee__ inline void RoundToB16(Vector16<T>& dst, Reg::RegTensor<float>& src, Reg::MaskReg mask)
{
    if constexpr (IsSameType<T, bfloat16_t>::value) {
        Reg::Cast<bfloat16_t, float, kRoundEven>(dst, src, mask);
    } else {
        Reg::Cast<half, float, kRoundEven>(dst, src, mask);
    }
}
template <typename T>
__simd_callee__ inline void WidenB16ToFp32(Reg::RegTensor<float>& dst, Vector16<T>& src, Reg::MaskReg mask)
{
    if constexpr (IsSameType<T, bfloat16_t>::value) {
        Reg::Cast<float, bfloat16_t, kWidenEven>(dst, src, mask);
    } else {
        Reg::Cast<float, half, kWidenEven>(dst, src, mask);
    }
}
template <typename T, uint32_t BLOCK_M, uint32_t kNumRoutes, uint32_t kPostMadM, uint32_t kPostMadK,
          uint32_t kPostMadResidualK, uint32_t kNumFP32toBF16Splits>
__simd_vf__ inline void PreparePostCoefficients(__ubuf__ float* comb, __ubuf__ float* post, __ubuf__ T* post_coeff)
{
    constexpr uint32_t VL_b16 = kB16VectorElements;
    constexpr uint32_t VL_b32 = kFp32VectorElements;

    static_assert(kNumFP32toBF16Splits == kPostBf16Parts);
    constexpr uint32_t kNumTokensPerPostMad = kPostMadM / kNumRoutes;
    constexpr uint32_t kNumPostMadsPerMBlock = BLOCK_M / kNumTokensPerPostMad;
    constexpr uint32_t kNumCoeffElementsPerSplit = kPostMadM * kPostMadK;
    constexpr uint32_t kNumCoeffVectors = kPostMadM * kPostMadResidualK / VL_b16;

    // Coefficient packing uses four routes and BF16 M16/K16 fractals
    static_assert(kNumRoutes == kRoutes && kPostMadM == kFractalRows && kPostMadResidualK == kB16FractalK);
    // Post K32 holds this MAD's four-token residuals in K16, then this AIV's X rows in K16
    // Each AIV uses the first BLOCK_M rows of its own X fractal
    static_assert(kPostMadK == 2 * kPostMadResidualK && BLOCK_M <= kPostMadResidualK);

    auto mask_b16 = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
    auto mask_b32 = Reg::CreateMask<float, Reg::MaskPattern::ALL>();

    Reg::RegTensor<int16_t> lane_idx_b16;
    Reg::Arange(lane_idx_b16, int16_t(0));
    auto lane_idx = reinterpret_cast<Reg::RegTensor<uint16_t>&>(lane_idx_b16);

    Reg::RegTensor<uint16_t> row_idx, col_idx;
    Reg::RegTensor<uint16_t> token_idx, col_group_idx;
    Reg::RegTensor<uint16_t> route_mask, residual_k_mask;
    Reg::RegTensor<uint16_t> input_route_idx, output_route_idx;
    Reg::RegTensor<uint16_t> comb_src_idx, comb_row_offset;
    Reg::RegTensor<uint16_t> comb_cast_idx, post_cast_idx, post_col_offset;

    // First index: Comb or Post; second index: vector within the K16 half
    Reg::RegTensor<uint16_t> coeff_indices[kPostCoeffSources][kNumCoeffVectors];
    Reg::MaskReg coeff_masks_b16[kPostCoeffSources][kNumCoeffVectors];

    // First 8 rows: row_idx = lane // 16 = 4 * token_idx + output_route_idx, col_idx = lane % 16
    Reg::Duplicate(route_mask, uint16_t(kNumRoutes - 1), mask_b16);
    Reg::Duplicate(residual_k_mask, uint16_t(kPostMadResidualK - 1), mask_b16);
    Reg::ShiftRights(row_idx, lane_idx, int16_t(uint16_t(__builtin_ctz(kPostMadResidualK))), mask_b16);
    Reg::And(col_idx, lane_idx, residual_k_mask, mask_b16);
    Reg::ShiftRights(token_idx, row_idx, int16_t(uint16_t(__builtin_ctz(kNumRoutes))), mask_b16);
    Reg::ShiftRights(col_group_idx, col_idx, int16_t(uint16_t(__builtin_ctz(kNumRoutes))), mask_b16);
    Reg::And(input_route_idx, col_idx, route_mask, mask_b16);
    Reg::And(output_route_idx, row_idx, route_mask, mask_b16);

    // Comb source layout: [token, input route, output route]
    Reg::ShiftLefts(comb_src_idx, token_idx, int16_t(uint16_t(__builtin_ctz(kPostMadResidualK))), mask_b16);
    Reg::ShiftLefts(comb_row_offset, input_route_idx, int16_t(uint16_t(__builtin_ctz(kNumRoutes))), mask_b16);
    Reg::Add(comb_src_idx, comb_src_idx, comb_row_offset, mask_b16);
    Reg::Add(comb_src_idx, comb_src_idx, output_route_idx, mask_b16);

    // FP32-to-BF16 cast: [c0, c1, ...] -> [c0, _, c1, _, ...]; gather indices count BF16 lanes
    Reg::ShiftLefts(comb_cast_idx, comb_src_idx, int16_t(uint16_t(__builtin_ctz(kWidenParts))), mask_b16);
    Reg::ShiftLefts(post_cast_idx, row_idx, int16_t(uint16_t(__builtin_ctz(kWidenParts))), mask_b16);

    // Post [token, output route] selects the X column belonging to this token
    Reg::Sub(post_col_offset, col_idx, token_idx, mask_b16);

// For vector v: row = 8 * v + lane // 16, col = lane % 16, token = row // 4
// Comb index = 2 * (16 * token + 4 * (col % 4) + row % 4), active when col // 4 == token
// Post index = 2 * row, active when col == 4 * post_mad_idx + token in the X half
#pragma unroll
    for (uint32_t vector_idx = 0; vector_idx < kNumCoeffVectors; ++vector_idx) {
        Reg::RegTensor<uint16_t> vector_token_idx;
        Reg::Adds(vector_token_idx, token_idx, uint16_t(vector_idx * kNumTokensPerPostMad / kNumCoeffVectors),
                  mask_b16);
        Reg::Compare<uint16_t, CMPMODE::EQ>(coeff_masks_b16[0][vector_idx], col_group_idx, vector_token_idx, mask_b16);
        Reg::Adds(coeff_indices[0][vector_idx], comb_cast_idx, uint16_t(vector_idx * VL_b32), mask_b16);
        Reg::Adds(coeff_indices[1][vector_idx], post_cast_idx, uint16_t(vector_idx * kPostMadM), mask_b16);
    }

    __ubuf__ float* coeff_src[kPostCoeffSources] = {comb, post};
#pragma unroll 1
    for (uint32_t post_mad_idx = 0; post_mad_idx < kNumPostMadsPerMBlock; ++post_mad_idx) {
#pragma unroll
        for (uint32_t vector_idx = 0; vector_idx < kNumCoeffVectors; ++vector_idx) {
            Reg::Compares<uint16_t, CMPMODE::EQ>(
                coeff_masks_b16[1][vector_idx], post_col_offset,
                uint16_t(post_mad_idx * kNumTokensPerPostMad + vector_idx * kNumTokensPerPostMad / kNumCoeffVectors),
                mask_b16);
        }

#pragma unroll
        for (uint32_t coeff_idx = 0; coeff_idx < kPostCoeffSources; ++coeff_idx) {
            Reg::RegTensor<float> remainder;
            Vector16<T> coeff_bf16[kNumFP32toBF16Splits];
            Reg::LoadAlign<float, Reg::PostLiteral::POST_MODE_UPDATE>(
                remainder, coeff_src[coeff_idx], kNumTokensPerPostMad * kNumRoutes * (coeff_idx == 0 ? kNumRoutes : 1));

// Each split rounds the remainder left by the preceding split
#pragma unroll
            for (uint32_t split_idx = 0; split_idx < kNumFP32toBF16Splits; ++split_idx) {
                RoundToB16<T>(coeff_bf16[split_idx], remainder, mask_b32);
                if (split_idx + 1 < kNumFP32toBF16Splits) {
                    Reg::RegTensor<float> coeff_fp32;
                    WidenB16ToFp32<T>(coeff_fp32, coeff_bf16[split_idx], mask_b16);
                    Reg::Sub(remainder, remainder, coeff_fp32, mask_b32);
                }
            }

// Gather each split into the masked Comb or Post half
#pragma unroll
            for (uint32_t split_idx = 0; split_idx < kNumFP32toBF16Splits; ++split_idx) {
                auto* dst = post_coeff + (post_mad_idx * kNumFP32toBF16Splits + split_idx) * kNumCoeffElementsPerSplit +
                            coeff_idx * kPostMadM * kPostMadResidualK;
#pragma unroll
                for (uint32_t vector_idx = 0; vector_idx < kNumCoeffVectors; ++vector_idx) {
                    Vector16<T> coeff;
                    Reg::Gather(coeff, coeff_bf16[split_idx], coeff_indices[coeff_idx][vector_idx]);
                    Reg::StoreAlign<T, Reg::PostLiteral::POST_MODE_UPDATE>(dst, coeff, VL_b16,
                                                                           coeff_masks_b16[coeff_idx][vector_idx]);
                }
            }
        }
    }
}

// Widen the unpacked even BF16 lanes before writing the padded FP32 NZ layout.
template <uint32_t BLOCK_M, uint32_t BLOCK_H, uint32_t kNumRoutes, uint32_t NZ_ROWS = BLOCK_M, bool FULL_ROWS = false>
__simd_vf__ inline void CastResidualToNz(__ubuf__ bfloat16_t* new_residual, __ubuf__ float* new_residual_nz,
                                         uint32_t actual_m)
{
    constexpr uint32_t VL_b32 = kFp32VectorElements;

    static_assert(kNumRoutes == kRoutes);
    static_assert(BLOCK_H == 2 * VL_b32);

    constexpr uint32_t FRAC_K = kFp32FractalK;
    constexpr uint32_t kNumHVectors = BLOCK_H / VL_b32;
    constexpr uint32_t kNZMStride = NZ_ROWS + kNzPaddingRows;

    auto mask_b16 = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
    auto mask_b32 = Reg::CreateMask<float, Reg::MaskPattern::ALL>();

#pragma unroll 1
    for (uint32_t m_idx = 0; m_idx < (FULL_ROWS ? BLOCK_M : actual_m); ++m_idx) {
        Reg::RegTensor<bfloat16_t> residual_bf16[kNumRoutes][kNumHVectors];
        Reg::RegTensor<float> residual_fp32[kNumRoutes][kNumHVectors];

// Load and cast each route to FP32
#pragma unroll
        for (uint32_t route_idx = 0; route_idx < kNumRoutes; ++route_idx) {
#pragma unroll
            for (uint32_t vector_idx = 0; vector_idx < kNumHVectors; ++vector_idx) {
                Reg::LoadAlign<bfloat16_t, Reg::PostLiteral::POST_MODE_UPDATE, Reg::LoadDist::DIST_UNPACK_B16>(
                    residual_bf16[route_idx][vector_idx], new_residual, VL_b32);
            }

#pragma unroll
            for (uint32_t vector_idx = 0; vector_idx < kNumHVectors; ++vector_idx) {
                Reg::Cast<float, bfloat16_t, kWidenEven>(residual_fp32[route_idx][vector_idx],
                                                         residual_bf16[route_idx][vector_idx], mask_b16);
            }
        }

        // [token, route, H] -> [route, H8, token (padded), h8]
        auto* dst = new_residual_nz + m_idx * FRAC_K;
#pragma unroll
        for (uint32_t route_idx = 0; route_idx < kNumRoutes; ++route_idx) {
#pragma unroll
            for (uint32_t vector_idx = 0; vector_idx < kNumHVectors; ++vector_idx) {
                Reg::StoreAlign<float, Reg::DataCopyMode::DATA_BLOCK_COPY>(
                    dst + (route_idx * kNumHVectors + vector_idx) * VL_b32 * kNZMStride,
                    residual_fp32[route_idx][vector_idx], kNZMStride, mask_b32);
            }
        }
    }
}

// PreApply from FP32 NZ: write BF16 Y and accumulate HC/RMS square sums for valid rows
template <uint32_t BLOCK_M, uint32_t BLOCK_H, uint32_t kNumRoutes, uint32_t NZ_ROWS = BLOCK_M, bool FULL_ROWS = false>
__simd_vf__ inline void ApplyPreAndAccumulateSquaresFromNz(__ubuf__ float* new_residual_nz, __ubuf__ float* hc_sqr_sum,
                                                           __ubuf__ float* shifted_prev_mix,
                                                           __ubuf__ bfloat16_t* y_bf16, __ubuf__ float* rms_sqr_sum,
                                                           uint32_t actual_m, const bool is_first_h_block)
{
    constexpr uint32_t VL_b32 = kFp32VectorElements;

    constexpr uint32_t FRAC_K = kFp32FractalK;
    constexpr uint32_t kNumRowsPerVector = VL_b32 / FRAC_K;
    constexpr uint32_t kNZKStride = (NZ_ROWS + kNzPaddingRows) * FRAC_K;
    constexpr uint32_t kNZRouteStride = BLOCK_H / FRAC_K * kNZKStride;
    static_assert(kNumRoutes == kRoutes && FRAC_K == kFp32FractalK &&
                  (BLOCK_M == kNumRowsPerVector || BLOCK_M == 2 * kNumRowsPerVector));

    auto mask_b32 = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    auto mask_b16 = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();

    // Broadcast [token, route] -> [token, h8]: [t0_r x8, t1_r x8, ...], with t0 at m_idx
    // pre_coeff_idx = (m_idx + lane // 8) * 4 + route_idx
    Reg::RegTensor<int32_t> lane_idx_b32, pre_base_idx;
    Reg::Arange(lane_idx_b32, 0);
    Reg::ShiftRights(pre_base_idx, lane_idx_b32, int16_t(__builtin_ctz(FRAC_K)), mask_b32);
    Reg::ShiftLefts(pre_base_idx, pre_base_idx, int16_t(__builtin_ctz(kNumRoutes)), mask_b32);
    Reg::RegTensor<float> pre_coeff_all;
    Reg::LoadAlign(pre_coeff_all, shifted_prev_mix);

    // Gather [H8 half, token, h8] into [token, h16] after packing the even BF16 cast lanes
    // y_nd_idx = (lane // 16) * 8 + lane % 8 + ((lane % 16) // 8) * 64
    Reg::RegTensor<int16_t> lane_idx_b16;
    Reg::RegTensor<int16_t> h_lane_idx, h_half_offset;
    Reg::RegTensor<int16_t> m_offset, y_nd_idx;
    Reg::RegTensor<int16_t> frac_k_mask, h_half_mask;
    Reg::Arange(lane_idx_b16, 0);
    Reg::Duplicate(frac_k_mask, int16_t(FRAC_K - 1), mask_b16);
    Reg::Duplicate(h_half_mask, int16_t(FRAC_K), mask_b16);
    Reg::And(h_lane_idx, lane_idx_b16, frac_k_mask, mask_b16);
    Reg::ShiftRights(m_offset, lane_idx_b16, int16_t(__builtin_ctz(2 * FRAC_K)), mask_b16);
    Reg::ShiftLefts(m_offset, m_offset, int16_t(__builtin_ctz(FRAC_K)), mask_b16);
    Reg::And(h_half_offset, lane_idx_b16, h_half_mask, mask_b16);
    Reg::ShiftLefts(h_half_offset, h_half_offset, int16_t(__builtin_ctz(kNumRowsPerVector)), mask_b16);
    Reg::Add(y_nd_idx, m_offset, h_lane_idx, mask_b16);
    Reg::Add(y_nd_idx, y_nd_idx, h_half_offset, mask_b16);

#pragma unroll
    for (uint32_t m_idx = 0; m_idx < BLOCK_M; m_idx += kNumRowsPerVector) {
        if constexpr (!FULL_ROWS) {
            if (m_idx >= actual_m) {
                continue;
            }
        }
        uint32_t num_rows = FULL_ROWS ? kNumRowsPerVector : min(kNumRowsPerVector, actual_m - m_idx);
        uint32_t num_y_values = num_rows * 2 * FRAC_K;
        auto row_mask_b32 = Reg::UpdateMask<float>(num_rows);
        auto y_mask_b16 = Reg::UpdateMask<uint16_t>(num_y_values);

        Reg::RegTensor<float> pre_coeff[kNumRoutes];
#pragma unroll
        for (uint32_t route_idx = 0; route_idx < kNumRoutes; ++route_idx) {
            Reg::RegTensor<int32_t> pre_coeff_idx;
            Reg::Adds(pre_coeff_idx, pre_base_idx, int32_t(m_idx * kNumRoutes + route_idx), mask_b32);
            Reg::Gather(pre_coeff[route_idx], pre_coeff_all,
                        reinterpret_cast<Reg::RegTensor<uint32_t>&>(pre_coeff_idx));
        }

        Reg::RegTensor<float> hc_sqr_sum0, hc_sqr_sum1;
        Reg::RegTensor<float> rms_sqr_sum0, rms_sqr_sum1;
        Reg::Duplicate(hc_sqr_sum0, 0.0f, mask_b32);
        Reg::Duplicate(hc_sqr_sum1, 0.0f, mask_b32);
        Reg::Duplicate(rms_sqr_sum0, 0.0f, mask_b32);
        Reg::Duplicate(rms_sqr_sum1, 0.0f, mask_b32);

        auto* y_bf16_ptr = y_bf16 + m_idx * BLOCK_H;
#pragma unroll 1
        for (uint32_t h_idx = 0; h_idx < BLOCK_H; h_idx += 2 * FRAC_K) {
            // Load two H8 fragments for every route
            Reg::RegTensor<float> new_residual[kNumRoutes][2];
#pragma unroll
            for (uint32_t route_idx = 0; route_idx < kNumRoutes; ++route_idx) {
                auto* new_residual_ptr =
                    new_residual_nz + route_idx * kNZRouteStride + (h_idx / FRAC_K) * kNZKStride + m_idx * FRAC_K;
#pragma unroll
                for (uint32_t h_frac_idx = 0; h_frac_idx < 2; ++h_frac_idx) {
                    Reg::LoadAlign(new_residual[route_idx][h_frac_idx], new_residual_ptr + h_frac_idx * kNZKStride);
                }
            }

// Independent route-parity chains preserve the reduction order
#pragma unroll
            for (uint32_t h_frac_idx = 0; h_frac_idx < 2; ++h_frac_idx) {
#pragma unroll
                for (uint32_t route_idx = 0; route_idx < kNumRoutes; ++route_idx) {
                    if (route_idx % 2 == 0) {
                        Reg::MulAddDst(hc_sqr_sum0, new_residual[route_idx][h_frac_idx],
                                       new_residual[route_idx][h_frac_idx], mask_b32);
                    } else {
                        Reg::MulAddDst(hc_sqr_sum1, new_residual[route_idx][h_frac_idx],
                                       new_residual[route_idx][h_frac_idx], mask_b32);
                    }
                }
            }

            // Explicit named accumulators: nested unrolled updates to y[h_frac_idx]
            // lost the middle two route FMAs in this toolchain's generated VF
            Reg::RegTensor<float> y0, y1;
            Reg::Mul(y0, new_residual[0][0], pre_coeff[0], mask_b32);
            Reg::Mul(y1, new_residual[0][1], pre_coeff[0], mask_b32);
#pragma unroll
            for (uint32_t route_idx = 1; route_idx < kNumRoutes; ++route_idx) {
                Reg::MulAddDst(y0, new_residual[route_idx][0], pre_coeff[route_idx], mask_b32);
                Reg::MulAddDst(y1, new_residual[route_idx][1], pre_coeff[route_idx], mask_b32);
            }

            Reg::RegTensor<bfloat16_t> y_bf16_0, y_bf16_1;
            Reg::Cast<bfloat16_t, float, kRoundEvenSat>(y_bf16_0, y0, mask_b16);
            Reg::Cast<bfloat16_t, float, kRoundEvenSat>(y_bf16_1, y1, mask_b16);

            // RMS must observe the same BF16-rounded y that is written to GM
            Reg::Cast<float, bfloat16_t, kWidenEven>(y0, y_bf16_0, mask_b16);
            Reg::Cast<float, bfloat16_t, kWidenEven>(y1, y_bf16_1, mask_b16);
            Reg::MulAddDst(rms_sqr_sum0, y0, y0, mask_b32);
            Reg::MulAddDst(rms_sqr_sum1, y1, y1, mask_b32);

            // BF16 casts are [t0_h0, _, ...] and [t0_h8, _, ...], with t0/h0 at m_idx/h_idx
            // Deinterleave: y_packed = [t0_h0..7, ..., t7_h0..7, t0_h8..15, ..., t7_h8..15]
            Reg::RegTensor<bfloat16_t> y_packed, unused;
            Reg::DeInterleave(y_packed, unused, y_bf16_0, y_bf16_1);

            // y_nd = [t0_h0..15, t1_h0..15, ...]; store each H16 fragment in its token row
            Reg::RegTensor<bfloat16_t> y_nd;
            Reg::Gather(y_nd, y_packed, reinterpret_cast<Reg::RegTensor<uint16_t>&>(y_nd_idx));
            Reg::StoreAlign<bfloat16_t, Reg::DataCopyMode::DATA_BLOCK_COPY, Reg::PostLiteral::POST_MODE_UPDATE>(
                y_bf16_ptr, y_nd, BLOCK_H / (2 * FRAC_K), 1, y_mask_b16);
        }

        // Reduce H8 lanes to one square sum per token
        Reg::RegTensor<float> hc_sqr_sum_reduced, rms_sqr_sum_reduced;
        Reg::Add(hc_sqr_sum0, hc_sqr_sum0, hc_sqr_sum1, mask_b32);
        Reg::Add(rms_sqr_sum0, rms_sqr_sum0, rms_sqr_sum1, mask_b32);
        Reg::ReduceDataBlock<Reg::ReduceType::SUM>(hc_sqr_sum_reduced, hc_sqr_sum0, mask_b32);
        Reg::ReduceDataBlock<Reg::ReduceType::SUM>(rms_sqr_sum_reduced, rms_sqr_sum0, mask_b32);

        // Accumulate previous H-block square sums
        if (!is_first_h_block) {
            Reg::RegTensor<float> previous_hc_sqr_sum, previous_rms_sqr_sum;
            Reg::LoadAlign(previous_hc_sqr_sum, hc_sqr_sum + m_idx);
            Reg::LoadAlign(previous_rms_sqr_sum, rms_sqr_sum + m_idx);
            Reg::Add(hc_sqr_sum_reduced, hc_sqr_sum_reduced, previous_hc_sqr_sum, row_mask_b32);
            Reg::Add(rms_sqr_sum_reduced, rms_sqr_sum_reduced, previous_rms_sqr_sum, row_mask_b32);
        }

        Reg::StoreAlign(hc_sqr_sum + m_idx, hc_sqr_sum_reduced, row_mask_b32);
        Reg::StoreAlign(rms_sqr_sum + m_idx, rms_sqr_sum_reduced, row_mask_b32);
    }
}

// Pack BF16 X into its H16 NZ layout; Pre consumes the separate FP32 NZ directly.
template <typename T, uint32_t ROWS, bool FULL_ROWS>
__simd_vf__ inline void PackXToNz(__ubuf__ T* input, __ubuf__ T* output, uint32_t actualRows)
{
    auto full = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
    for (uint32_t row = 0; row < (FULL_ROWS ? ROWS : actualRows); ++row) {
        Vector16<T> value;
        Reg::LoadAlign(value, input + row * kHiddenTile);
        Reg::StoreAlign<T, Reg::DataCopyMode::DATA_BLOCK_COPY>(output + row * kB16FractalK, value,
                                                               ROWS + kNzPaddingRows, full);
    }
    if constexpr (!FULL_ROWS) {
        // Clear inactive X rows so zero coefficients cannot multiply stale NaNs.
        Vector16<T> zero;
        Reg::Duplicate(zero, T(0));
        for (uint32_t row = actualRows; row < ROWS; ++row) {
            Reg::StoreAlign<T, Reg::DataCopyMode::DATA_BLOCK_COPY>(output + row * kB16FractalK, zero,
                                                                   ROWS + kNzPaddingRows, full);
        }
    }
}
} // namespace MegaMhc::Streaming
