/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef FUSED_MHC_PRE_NORM_MHC_FINISH_H
#define FUSED_MHC_PRE_NORM_MHC_FINISH_H

#include "c_api/asc_simd.h"

namespace FusedMhcPreNorm {
namespace FinishDetail {
constexpr uint32_t kSquareTokenStride = 8; // Physical workspace stride for both T=6 and T=8.
constexpr uint32_t kWidth = 5120;
constexpr uint32_t kSplits = 27;
constexpr uint32_t kLanes = 64;

__simd_callee__ inline vector_float MulScalar(vector_float x, float value, vector_bool mask)
{
    vector_float out;
    asc_mul_scalar(out, x, value, mask);
    return out;
}

__simd_callee__ inline vector_float AddScalar(vector_float x, float value, vector_bool mask)
{
    vector_float out;
    asc_add_scalar(out, x, value, mask);
    return out;
}

__simd_callee__ inline vector_uint32_t AddIndex(vector_uint32_t x, uint32_t value, vector_bool mask)
{
    vector_uint32_t out;
    asc_add_scalar(out, x, value, mask);
    return out;
}

__simd_callee__ inline vector_float MAdd(vector_float a, vector_float b, vector_float c, vector_bool mask)
{
    // asc_madd is the single hardware instruction a * b + c, like DSL vmadd.
    asc_madd(a, b, c, mask);
    return a;
}

__simd_callee__ inline vector_float LoadBf32(__ubuf__ bfloat16_t* src, vector_bool mask)
{
    vector_bfloat16_t packed;
    asc_loadalign_unpack(packed, src);
    return asc_bfloat162float(packed, mask, ASC_POSITION_EVEN);
}

__simd_callee__ inline vector_float SumFourPairwise(vector_float value, vector_uint32_t index, uint32_t stride,
                                                    vector_bool mask)
{
    vector_float a = asc_gather(value, index);
    vector_float b = asc_gather(value, AddIndex(index, stride, mask));
    vector_float c = asc_gather(value, AddIndex(index, 2 * stride, mask));
    vector_float d = asc_gather(value, AddIndex(index, 3 * stride, mask));
    return asc_add(asc_add(a, b, mask), asc_add(c, d, mask), mask);
}

__simd_callee__ inline vector_float SumFourSerial(vector_float value, vector_uint32_t index, uint32_t stride,
                                                  vector_bool mask)
{
    vector_float a = asc_gather(value, index);
    vector_float b = asc_gather(value, AddIndex(index, stride, mask));
    vector_float c = asc_gather(value, AddIndex(index, 2 * stride, mask));
    vector_float d = asc_gather(value, AddIndex(index, 3 * stride, mask));
    return asc_add(asc_add(asc_add(a, b, mask), c, mask), d, mask);
}

__simd_vf__ inline void CoefficientVF(__ubuf__ float* parts, __ubuf__ float* squares, __ubuf__ float* scale,
                                      __ubuf__ float* base, __ubuf__ float* coeff, uint32_t row, float normEps,
                                      float hcEps, uint32_t sinkhornIters)
{
    uint32_t n24 = 24;
    uint32_t n16 = 16;
    uint32_t n8 = 8;
    uint32_t n4 = 4;
    uint32_t n1 = 1;
    vector_bool m24 = asc_update_mask_b32(n24);
    vector_bool m16 = asc_update_mask_b32(n16);
    vector_bool m8 = asc_update_mask_b32(n8);
    vector_bool m4 = asc_update_mask_b32(n4);
    vector_bool m1 = asc_update_mask_b32(n1);
    vector_float dot0 = asc_duplicate_scalar(0.0f, m24);
    vector_float dot1 = asc_duplicate_scalar(0.0f, m24);
    vector_float dot2 = asc_duplicate_scalar(0.0f, m24);
    vector_float dot3 = asc_duplicate_scalar(0.0f, m24);
    vector_float sq0 = asc_duplicate_scalar(0.0f, m1);
    vector_float sq1 = asc_duplicate_scalar(0.0f, m1);
    vector_float sq2 = asc_duplicate_scalar(0.0f, m1);
    vector_float sq3 = asc_duplicate_scalar(0.0f, m1);
    for (uint16_t group = 0; group < kSplits / 4; ++group) {
        dot0 = asc_add(dot0, asc_loadalign(parts + (group * 4) * kLanes), m24);
        dot1 = asc_add(dot1, asc_loadalign(parts + (group * 4 + 1) * kLanes), m24);
        dot2 = asc_add(dot2, asc_loadalign(parts + (group * 4 + 2) * kLanes), m24);
        dot3 = asc_add(dot3, asc_loadalign(parts + (group * 4 + 3) * kLanes), m24);
        sq0 = asc_add(sq0, asc_loadalign_brc_elem(squares + group * 4 * kSquareTokenStride + row), m1);
        sq1 = asc_add(sq1, asc_loadalign_brc_elem(squares + (group * 4 + 1) * kSquareTokenStride + row), m1);
        sq2 = asc_add(sq2, asc_loadalign_brc_elem(squares + (group * 4 + 2) * kSquareTokenStride + row), m1);
        sq3 = asc_add(sq3, asc_loadalign_brc_elem(squares + (group * 4 + 3) * kSquareTokenStride + row), m1);
    }
    // The final three production blocks enter accumulator zero in the original
    // 27-split reduction tree.  Keep the three additions explicit so this
    // fixed-shape tail has no scalar loop branch or induction variable.
    constexpr uint16_t tailBase = kSplits / 4 * 4;
    dot0 = asc_add(dot0, asc_loadalign(parts + tailBase * kLanes), m24);
    sq0 = asc_add(sq0, asc_loadalign_brc_elem(squares + tailBase * kSquareTokenStride + row), m1);
    dot0 = asc_add(dot0, asc_loadalign(parts + (tailBase + 1) * kLanes), m24);
    sq0 = asc_add(sq0, asc_loadalign_brc_elem(squares + (tailBase + 1) * kSquareTokenStride + row), m1);
    dot0 = asc_add(dot0, asc_loadalign(parts + (tailBase + 2) * kLanes), m24);
    sq0 = asc_add(sq0, asc_loadalign_brc_elem(squares + (tailBase + 2) * kSquareTokenStride + row), m1);
    vector_float dot = asc_add(asc_add(dot0, dot3, m24), asc_add(dot1, dot2, m24), m24);
    vector_float square = asc_add(asc_add(sq0, sq3, m1), asc_add(sq1, sq2, m1), m1);
    vector_float variance = AddScalar(square, normEps, m1);
    // The coefficient projection uses the same RMS statistic as NormVF.
    // Keep its inverse-rsqrt stable for positive FP32 subnormal epsilon too;
    // otherwise new_pre/new_post/new_comb can become non-finite before the
    // final norm path is reached.
    constexpr float kFp32MinNormal = 1.17549435e-38f;
    constexpr float kSubnormScaleUp = 8.50705917e37f;        // 2^126
    constexpr float kSubnormInverseScaleUp = 9.22337204e18f; // 2^63
    vector_float one = asc_duplicate_scalar(1.0f, m1);
    vector_float inverse = asc_div(one, asc_sqrt(variance, m1), m1);
    vector_bool subnormal = asc_lt_scalar(variance, kFp32MinNormal, m1);
    vector_float scaledVariance = MulScalar(variance, kSubnormScaleUp, m1);
    vector_float scaledInverse = MulScalar(asc_div(one, asc_sqrt(scaledVariance, m1), m1), kSubnormInverseScaleUp, m1);
    inverse = asc_select(scaledInverse, inverse, subnormal);
    dot = asc_mul(dot, asc_duplicate(inverse, m24), m24);

    vector_uint32_t index = (vector_uint32_t)asc_arange(int32_t(0));
    vector_float bias = asc_loadalign(base);
    vector_float pre = asc_add(asc_mul(dot, asc_loadalign_brc_elem(scale), m4), bias, m4);
    pre = asc_exp(MulScalar(pre, -1.0f, m4), m4);
    pre = AddScalar(asc_div(asc_duplicate_scalar(1.0f, m4), AddScalar(pre, 1.0f, m4), m4), hcEps, m4);
    asc_storealign(coeff, pre, m4);

    vector_uint32_t postIndex = AddIndex(index, 4, m4);
    vector_float post = asc_add(asc_mul(asc_gather(dot, postIndex), asc_loadalign_brc_elem(scale + 1), m4),
                                asc_gather(bias, postIndex), m4);
    post = asc_exp(MulScalar(post, -1.0f, m4), m4);
    post = asc_div(asc_duplicate_scalar(1.0f, m4), AddScalar(post, 1.0f, m4), m4);
    post = MulScalar(post, 2.0f, m4);
    asc_storealign(coeff + 8, post, m4);

    vector_uint32_t combIndex = AddIndex(index, 8, m16);
    vector_float comb = asc_add(asc_mul(asc_gather(dot, combIndex), asc_loadalign_brc_elem(scale + 2), m16),
                                asc_gather(bias, combIndex), m16);
    vector_uint32_t rowIndex = asc_shiftleft_scalar(asc_shiftright_scalar(index, int16_t(2), m16), int16_t(2), m16);
    vector_uint32_t colIndex = asc_and(index, asc_duplicate_scalar(uint32_t(3), m16), m16);
    vector_float rowMax01 = asc_max(asc_gather(comb, rowIndex), asc_gather(comb, AddIndex(rowIndex, 1, m16)), m16);
    vector_float rowMax23 =
        asc_max(asc_gather(comb, AddIndex(rowIndex, 2, m16)), asc_gather(comb, AddIndex(rowIndex, 3, m16)), m16);
    vector_float rowMax = asc_max(rowMax01, rowMax23, m16);
    comb = asc_exp(asc_sub(comb, rowMax, m16), m16);
    // The first row normalization adds epsilon AFTER division. Later rows add
    // epsilon to the denominator. This distinction is part of the contract.
    comb = AddScalar(asc_div(comb, SumFourPairwise(comb, rowIndex, 1, m16), m16), hcEps, m16);
    comb = asc_div(comb, AddScalar(SumFourSerial(comb, colIndex, 4, m16), hcEps, m16), m16);
    vector_uint32_t rowId = asc_shiftright_scalar(index, int16_t(2), m16);
    vector_uint32_t col1 = AddIndex(colIndex, 4, m16);
    vector_uint32_t col2 = AddIndex(colIndex, 8, m16);
    vector_uint32_t col3 = AddIndex(colIndex, 12, m16);
    const uint32_t repeatIters = sinkhornIters > 0U ? (sinkhornIters - 1U > 19U ? 19U : sinkhornIters - 1U) : 0U;
    for (uint16_t iteration = 0; iteration < repeatIters; ++iteration) {
        vector_float pairs = asc_pair_reduce_sum(comb, m16);
        vector_float rowSums = asc_pair_reduce_sum(pairs, m8);
        vector_float rowSum = asc_gather(rowSums, rowId);
        comb = asc_div(comb, AddScalar(rowSum, hcEps, m16), m16);
        vector_float a = asc_gather(comb, colIndex);
        vector_float b = asc_gather(comb, col1);
        vector_float c = asc_gather(comb, col2);
        vector_float d = asc_gather(comb, col3);
        vector_float colSum = asc_add(asc_add(asc_add(a, b, m16), c, m16), d, m16);
        comb = asc_div(comb, AddScalar(colSum, hcEps, m16), m16);
    }
    asc_storealign(coeff + 16, comb, m16);
}

__simd_vf__ inline void NormVF(__ubuf__ bfloat16_t* y, __ubuf__ bfloat16_t* weight, __ubuf__ bfloat16_t* output,
                               __ubuf__ float* reduce, float normEps)
{
    vector_bool full = asc_create_mask_b32(PAT_ALL);
    uint32_t n1 = 1;
    vector_bool m1 = asc_update_mask_b32(n1);
    // Native D5120 fold-1024: add tail squares lane-wise BEFORE reducing.
    // Keep each reduction's destination and arithmetic order unchanged while
    // exposing independent vector work to the VF scheduler.
    for (uint16_t pair = 0; pair < 8; ++pair) {
        const uint16_t segment = pair * 2;
        {
            vector_float value = LoadBf32(y + segment * kLanes, full);
            vector_float tail = LoadBf32(y + 4096 + segment * kLanes, full);
            vector_float squared = asc_add(asc_mul(value, value, full), asc_mul(tail, tail, full), full);
            asc_storealign_1st(reduce + segment, asc_reduce_sum(squared, full));
        }
        {
            const uint16_t next = segment + 1;
            vector_float value = LoadBf32(y + next * kLanes, full);
            vector_float tail = LoadBf32(y + 4096 + next * kLanes, full);
            vector_float squared = asc_add(asc_mul(value, value, full), asc_mul(tail, tail, full), full);
            asc_storealign_1st(reduce + next, asc_reduce_sum(squared, full));
        }
    }
    for (uint16_t group = 0; group < 12; ++group) {
        const uint16_t segment = group * 4;
        {
            vector_float value = LoadBf32(y + (segment + 16) * kLanes, full);
            asc_storealign_1st(reduce + segment + 16, asc_reduce_sum(asc_mul(value, value, full), full));
        }
        {
            vector_float value = LoadBf32(y + (segment + 17) * kLanes, full);
            asc_storealign_1st(reduce + segment + 17, asc_reduce_sum(asc_mul(value, value, full), full));
        }
        {
            vector_float value = LoadBf32(y + (segment + 18) * kLanes, full);
            asc_storealign_1st(reduce + segment + 18, asc_reduce_sum(asc_mul(value, value, full), full));
        }
        {
            vector_float value = LoadBf32(y + (segment + 19) * kLanes, full);
            asc_storealign_1st(reduce + segment + 19, asc_reduce_sum(asc_mul(value, value, full), full));
        }
    }
    asc_mem_bar(VST_VLD);
    vector_float total = asc_reduce_sum(asc_loadalign(reduce), full);
    vector_float variance = AddScalar(MulScalar(total, 1.0f / kWidth, m1), normEps, m1);
    // Keep the FP32 Newton-Raphson refinement, but seed it with
    // sqrt(variance) -> reciprocal. The previous reciprocal-first seed
    // computed 1 / variance before sqrt; for a zero row and a positive
    // subnormal normEps (for example 1e-40), that intermediate overflows to
    // Inf and can make the normalized zero row NaN.
    constexpr float kFp32MinNormal = 1.17549435e-38f;
    constexpr float kSubnormScaleUp = 8.50705917e37f;        // 2^126
    constexpr float kSubnormRootScaleDown = 1.08420217e-19f; // 2^-63
    constexpr float kSubnormInverseScaleUp = 9.22337204e18f; // 2^63
    vector_float one = asc_duplicate_scalar(1.0f, m1);
    vector_float root = asc_sqrt(variance, m1);
    vector_float inverse = asc_div(one, root, m1);
    // The default vector sqrt may flush a positive FP32 subnormal. Recompute
    // those lanes after an exact power-of-two scale so both sqrt and its
    // reciprocal stay in the normal range, then select the scaled result.
    vector_bool subnormal = asc_lt_scalar(variance, kFp32MinNormal, m1);
    vector_float scaledVariance = MulScalar(variance, kSubnormScaleUp, m1);
    vector_float scaledRoot = asc_sqrt(scaledVariance, m1);
    vector_float scaledInverse = MulScalar(asc_div(one, scaledRoot, m1), kSubnormInverseScaleUp, m1);
    root = asc_select(MulScalar(scaledRoot, kSubnormRootScaleDown, m1), root, subnormal);
    inverse = asc_select(scaledInverse, inverse, subnormal);

    // This is the sqrt-first equivalent of ComputeRstdNewtonRaphsonRegExt2:
    // retain the original FP32 rounding points while avoiding bare 1/v and
    // rstd^2 intermediates in the residual correction.
    vector_float t = asc_mul(MulScalar(variance, -0.5f, m1), inverse, m1);
    vector_float correction = MAdd(t, inverse, asc_duplicate_scalar(1.5f, m1), m1);
    inverse = asc_mul(inverse, correction, m1);
    vector_float rootInverse = asc_mul(root, inverse, m1);
    vector_float residual = AddScalar(MulScalar(asc_mul(rootInverse, rootInverse, m1), -1.0f, m1), 1.0f, m1);
    residual = asc_mul(residual, inverse, m1);
    inverse = MAdd(residual, asc_duplicate_scalar(0.5f, m1), inverse, m1);
    vector_float infinity = asc_duplicate_scalar(__builtin_inff(), m1);
    inverse = asc_select(asc_duplicate_scalar(0.0f, m1), inverse, asc_eq(variance, infinity, m1));
    inverse = asc_select(infinity, inverse, asc_eq_scalar(variance, 0.0f, m1));
    inverse = asc_duplicate(inverse, full);
    for (uint16_t segment = 0; segment < 80; ++segment) {
        vector_float value = LoadBf32(y + segment * kLanes, full);
        vector_float w = LoadBf32(weight + segment * kLanes, full);
        vector_float normalized = asc_mul(asc_mul(value, inverse, full), w, full);
        vector_bfloat16_t packed = asc_float2bfloat16_rn(normalized, full, ASC_POSITION_EVEN);
        asc_storealign_pack((__ubuf__ uint32_t*)(output + segment * kLanes), (vector_uint32_t)packed, full);
    }
}
} // namespace FinishDetail

// Finish-stage carve from the unified UB pool, overlaid on the PostProject
// region, released after MixedBarrier's AIC-wide join and group notification.
// Sequential packing keeps every sub-view 32B aligned: all extents are whole
// multiples of 32B.
//   FinishCoefficients: parts[27*64] | squares[27*8] | localScale[64] |
//                       localBase[64] | coeff[64]
//   FinishNorm:         localY[5120] | localWeight[5120] | output[5120] |
//                       reduce[64]
// The largest of the two branches bounds kFinishUbRegionBytes.
constexpr uint32_t kFinishCoeffUbBytes =
    (kSplits * 64 + kSplits * FinishDetail::kSquareTokenStride + 64 + 64 + 64) * sizeof(float);
constexpr uint32_t kFinishNormUbBytes = 3 * 5120 * sizeof(bfloat16_t) + 64 * sizeof(float);
constexpr uint32_t kFinishUbRegionBytes =
    kFinishCoeffUbBytes > kFinishNormUbBytes ? kFinishCoeffUbBytes : kFinishNormUbBytes;

__aicore__ inline void FinishCoefficients(uint32_t row, __gm__ float* partial, __gm__ float* square,
                                          __gm__ float* scale, __gm__ float* base, __gm__ float* newPre,
                                          __gm__ float* newPost, __gm__ float* newComb, float normEps, float hcEps,
                                          uint32_t sinkhornIters, __ubuf__ uint8_t* ubPool)
{
    __ubuf__ float* parts = reinterpret_cast<__ubuf__ float*>(ubPool);
    __ubuf__ float* squares = parts + kSplits * 64;
    __ubuf__ float* localScale = squares + kSplits * FinishDetail::kSquareTokenStride;
    __ubuf__ float* localBase = localScale + 64;
    __ubuf__ float* coeff = localBase + 64;
    constexpr uint32_t partsBytes = kSplits * 64 * sizeof(float);
    constexpr uint32_t squaresBytes = kSplits * FinishDetail::kSquareTokenStride * sizeof(float);
    asc_copy_gm2ub_align(parts, partial + row * (kSplits * 64), partsBytes);
    asc_copy_gm2ub_align(squares, square, squaresBytes);
    asc_copy_gm2ub_align(localScale, scale, 3 * sizeof(float));
    asc_copy_gm2ub_align(localBase, base, 24 * sizeof(float));
    asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID4);
    asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID4);
    asc_vf_call<FinishDetail::CoefficientVF>(parts, squares, localScale, localBase, coeff, row, normEps, hcEps,
                                             sinkhornIters);
    asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID4);
    asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID4);
    asc_copy_ub2gm_align(newPre + row * 4, coeff, 4 * sizeof(float));
    asc_copy_ub2gm_align(newPost + row * 4, coeff + 8, 4 * sizeof(float));
    asc_copy_ub2gm_align(newComb + row * 16, coeff + 16, 16 * sizeof(float));
}

__aicore__ inline void FinishNorm(uint32_t row, __gm__ bfloat16_t* y, __gm__ bfloat16_t* weight,
                                  __gm__ bfloat16_t* norm, float normEps, __ubuf__ uint8_t* ubPool)
{
    __ubuf__ bfloat16_t* localY = reinterpret_cast<__ubuf__ bfloat16_t*>(ubPool);
    __ubuf__ bfloat16_t* localWeight = localY + 5120;
    __ubuf__ bfloat16_t* output = localWeight + 5120;
    __ubuf__ float* reduce = reinterpret_cast<__ubuf__ float*>(output + 5120);
    constexpr uint32_t yBytes = 5120 * sizeof(bfloat16_t);
    asc_copy_gm2ub_align(localY, y + row * 5120, yBytes);
    asc_copy_gm2ub_align(localWeight, weight, yBytes);
    asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID4);
    asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID4);
    asc_vf_call<FinishDetail::NormVF>(localY, localWeight, output, reduce, normEps);
    asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID4);
    asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID4);
    asc_copy_ub2gm_align(norm + row * 5120, output, yBytes);
}
} // namespace FusedMhcPreNorm
#endif // FUSED_MHC_PRE_NORM_MHC_FINISH_H
