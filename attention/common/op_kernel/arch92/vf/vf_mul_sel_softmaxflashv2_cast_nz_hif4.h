/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file vf_mul_sel_softmaxflashv2_cast_nz_hif4.h
 * \brief hif4  softmax wrapper (ProcessVec1NoUpdateHif4, ProcessVec1UpdateHif4, ProcessVec1VfHif4)
 */

#ifndef MUL_SEL_SOFTMAXFLASHV2_CAST_NZ_HIF4_H_
#define MUL_SEL_SOFTMAXFLASHV2_CAST_NZ_HIF4_H_

#include "kernel_tensor.h"
#include "../../arch35/vf/vf_basic_block_utils.h"
namespace FaVectorApi {
using AscendC::LocalTensor;
using namespace AscendC;
using namespace MicroAPI;

template <typename T, typename T2, bool hasAtten = false, uint16_t ubN = 128>
__simd_vf__ inline void ProcessVec1Hif4NoUpdateVF(__ubuf__ fp8_e4m3fn_t* x_exp, __ubuf__ T* input_x_local_UB,
                                                  __ubuf__ T* exp_max, __ubuf__ T* max, __ubuf__ T* global_max,
                                                  __ubuf__ T* max_unshift, __ubuf__ T* global_unshift,
                                                  __ubuf__ uint8_t* maskUb, __ubuf__ uint8_t* indexesUb,
                                                  __ubuf__ fp8_e8m0_t* pScaleSubLoop, const uint32_t m,
                                                  const uint32_t n, const uint32_t originN, const T pScale,
                                                  const T minValue, int32_t subLoop, uint32_t c1v1Loop)
{
    RegTensor<half> vreg_x_exp_0;
    RegTensor<half> vreg_x_exp_1;
    RegTensor<half> vreg_x_exp_2;
    RegTensor<half> vreg_x_exp_3;
    RegTensor<half> vreg_x_exp_4;
    RegTensor<half> vreg_x_exp_5;
    RegTensor<half> vreg_x_exp_6;
    RegTensor<half> vreg_x_exp_7;

    RegTensor<half> vreg_x_fp16_0;
    RegTensor<half> vreg_x_fp16_1;
    RegTensor<half> vreg_x_fp16_2;
    RegTensor<half> vreg_x_fp16_3;
    RegTensor<half> vreg_x_fp16_4;
    RegTensor<half> vreg_x_fp16_5;
    RegTensor<half> vreg_x_fp16_6;
    RegTensor<half> vreg_x_fp16_7;

    RegTensor<half> vreg_max_brc_0;
    RegTensor<half> vreg_max_brc_1;
    RegTensor<half> vreg_max_brc_2;
    RegTensor<half> vreg_max_brc_3;
    RegTensor<half> vreg_max_brc_4;
    RegTensor<half> vreg_max_brc_5;
    RegTensor<half> vreg_max_brc_6;
    RegTensor<half> vreg_max_brc_7;

    RegTensor<half> vreg_x_max;
    RegTensor<half> vreg_src_max;
    RegTensor<half> vreg_x_max_subloop;
    RegTensor<half> vreg_expmax_subloop;
    RegTensor<half> vreg_min;
    RegTensor<half> vreg_u;
    RegTensor<half> vreg_mask_thresh_u;
    RegTensor<half> vreg_mask_half;
    RegTensor<half> vreg_mask_delta;
    RegTensor<half> vreg_mask_neg;
    RegTensor<half> vreg_mask_thresh;
    RegTensor<half> vreg_zero;

    RegTensor<half> vreg_p_scale;
    RegTensor<half> vreg_ln_p_scale;

    MaskReg preg_b8;
    MaskReg preg_b16;
    MaskReg preg_cmp0;
    MaskReg preg_cmp1;
    MaskReg preg_all_masked;

    preg_b8 = CreateMask<uint8_t, MaskPattern::ALL>();
    preg_b16 = CreateMask<uint16_t, MaskPattern::ALL>();

    RegTensor<half> src0, src1;
    RegTensor<half> max0, max_sub;

    RegTensor<fp8_e4m3fn_t> vreg_x_exp_fp8_0;
    RegTensor<fp8_e4m3fn_t> vreg_x_exp_fp8_1;
    RegTensor<fp8_e4m3fn_t> vreg_x_exp_fp8_2;
    RegTensor<fp8_e4m3fn_t> vreg_x_exp_fp8_3;
    RegTensor<fp8_e4m3fn_t> vreg_x_exp_fp8_4;
    RegTensor<fp8_e4m3fn_t> vreg_x_exp_fp8_5;
    RegTensor<fp8_e4m3fn_t> vreg_x_exp_fp8_6;
    RegTensor<fp8_e4m3fn_t> vreg_x_exp_fp8_7;
    RegTensor<fp8_e4m3fn_t> vreg_x_exp_f8_pack_0, vreg_x_exp_f8_pack_1;
    RegTensor<fp8_e4m3fn_t> vreg_x_exp_f8_pack_2, vreg_x_exp_f8_pack_3;

    RegTensor<uint16_t> vreg_x_exp_fp8_intlv_0, vreg_x_exp_fp8_intlv_1;
    RegTensor<uint16_t> vreg_x_exp_fp8_intlv_2, vreg_x_exp_fp8_intlv_3;
    RegTensor<uint32_t> vreg_x_exp_fp8_intlv_4, vreg_x_exp_fp8_intlv_5;
    RegTensor<uint32_t> vreg_x_exp_fp8_intlv_6, vreg_x_exp_fp8_intlv_7;
    RegTensor<uint8_t> idx_nd2nz;

    RegTensor<bfloat16_t> vreg_pscale_bf16_0;
    RegTensor<fp8_e8m0_t> vreg_pscale_f8e8m0_0, vreg_pscale_f8e8m0_1, vreg_pscale_f8e8m0_dst;

    UnalignRegForStore ureg_max;
    UnalignRegForStore ureg_max_unshift;

    __ubuf__ half* src_ub = input_x_local_UB;
    __ubuf__ half* max_tmp = max + subLoop * halfRepSize;
    __ubuf__ half* max_unshift_tmp = max_unshift + subLoop * halfRepSize;

    __ubuf__ fp8_e4m3fn_t* x_exp_0 = x_exp;
    __ubuf__ fp8_e4m3fn_t* x_exp_1 = x_exp_0 + (m / 8) * BANK_STRIDE_B8;
    __ubuf__ fp8_e4m3fn_t* x_exp_2 = x_exp_1 + (m / 8) * BANK_STRIDE_B8;
    __ubuf__ fp8_e4m3fn_t* x_exp_3 = x_exp_2 + (m / 8) * BANK_STRIDE_B8;
    __ubuf__ fp8_e4m3fn_t* x_exp_4 = x_exp_3 + (m / 8) * BANK_STRIDE_B8;
    __ubuf__ fp8_e4m3fn_t* x_exp_5 = x_exp_4 + (m / 8) * BANK_STRIDE_B8;
    __ubuf__ fp8_e4m3fn_t* x_exp_6 = x_exp_5 + (m / 8) * BANK_STRIDE_B8;
    __ubuf__ fp8_e4m3fn_t* x_exp_7 = x_exp_6 + (m / 8) * BANK_STRIDE_B8;

    Duplicate(max0, minValue);
    Duplicate(vreg_min, minValue);
    Duplicate(vreg_mask_neg, static_cast<half>(-30000));
    Duplicate(vreg_mask_thresh, static_cast<half>(-25000));
    Duplicate(vreg_zero, static_cast<half>(0));
    Duplicate(vreg_p_scale, pScale);
    Ln(vreg_ln_p_scale, vreg_p_scale, preg_b16); // ln(pScale)
    Add(vreg_mask_thresh_u, vreg_mask_thresh, vreg_ln_p_scale, preg_b16);
    uint32_t validN0 = (originN < halfRepSize) ? originN : halfRepSize;
    uint32_t remainN = (n > halfRepSize) ? (n - halfRepSize) : 0U;
    uint32_t validN1 =
        (originN <= halfRepSize) ? 0U : (((originN - halfRepSize) < remainN) ? (originN - halfRepSize) : remainN);
    MaskReg preg_n_valid0 = UpdateMask<half>(validN0);
    MaskReg preg_n_valid1 = UpdateMask<half>(validN1);

    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();

    for (uint16_t iter_m = 0; iter_m < uint16_t(m); ++iter_m) {
        LoadAlign(src0, src_ub + iter_m * BANK_STRIDE_B16);
        LoadAlign(src1, src_ub + halfRepSize + iter_m * BANK_STRIDE_B16);
        if constexpr (hasAtten) {
            LoadAlign<half, LoadDist::DIST_UNPACK_B8>(vreg_mask_half, (__ubuf__ half*)(maskUb + iter_m * ubN));
            Compare<half, CMPMODE::NE>(preg_cmp0, vreg_mask_half, vreg_zero, preg_b16);
            Select(src0, vreg_min, src0, preg_cmp0);
            LoadAlign<half, LoadDist::DIST_UNPACK_B8>(vreg_mask_half,
                                                      (__ubuf__ half*)(maskUb + iter_m * ubN + halfRepSize));
            Compare<half, CMPMODE::NE>(preg_cmp1, vreg_mask_half, vreg_zero, preg_b16);
            Select(src1, vreg_min, src1, preg_cmp1);
        }
        Select(src0, src0, vreg_min, preg_n_valid0);
        Select(src1, src1, vreg_min, preg_n_valid1);
        StoreAlign<T, MicroAPI::StoreDist::DIST_NORM_B16>(src_ub + iter_m * BANK_STRIDE_B16, src0, preg_b16);
        StoreAlign<T, MicroAPI::StoreDist::DIST_NORM_B16>(src_ub + halfRepSize + iter_m * BANK_STRIDE_B16, src1,
                                                          preg_b16);
        Max(max0, src0, src1, preg_b16);
        Reduce<Reg::ReduceType::MAX, half, half, Reg::MaskMergeMode::ZEROING>(vreg_src_max, max0, preg_b16);

        Muls(vreg_src_max, vreg_src_max, INV_LN2, preg_b16);
        Truncate<half, RoundMode::CAST_CEIL>(vreg_src_max, vreg_src_max, preg_b16);
        Muls(vreg_src_max, vreg_src_max, LN2, preg_b16);
        // 此刻为 unshifted rounded max: 先单独存一份供 pscale/exp_max 使用, 再减 ln 得 shifted max 供 P 用。
        Compare<half, CMPMODE::LE>(preg_all_masked, vreg_src_max, vreg_mask_thresh_u, preg_b16);
        Select(vreg_src_max, vreg_ln_p_scale, vreg_src_max, preg_all_masked);
        StoreUnAlign<half, Reg::PostLiteral::POST_MODE_UPDATE>(((__ubuf__ T*&)max_unshift_tmp), vreg_src_max,
                                                               ureg_max_unshift, 1);
        Sub(vreg_src_max, vreg_src_max, vreg_ln_p_scale, preg_b16); // shifted max (P 用)

        StoreUnAlign<half, Reg::PostLiteral::POST_MODE_UPDATE>(((__ubuf__ T*&)max_tmp), vreg_src_max, ureg_max, 1);
    }

    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    LoadAlign(vreg_src_max, max + subLoop * halfRepSize);

    if (subLoop != 0) {
        LoadAlign(vreg_x_max, max + (subLoop - 1) * halfRepSize);
        Max(vreg_src_max, vreg_src_max, vreg_x_max, preg_b16);
    }

    if (subLoop == c1v1Loop) {
        StoreAlign<half, MicroAPI::StoreDist::DIST_NORM_B16>((__ubuf__ half*&)global_max, vreg_src_max, preg_b16);
    }

    StoreAlign<half, MicroAPI::StoreDist::DIST_NORM_B16>((__ubuf__ half*&)max + subLoop * halfRepSize, vreg_src_max,
                                                         preg_b16);

    // unshifted running max (供 pscale / 跨 outer-loop exp_max 使用, 无双重舍入)
    LoadAlign(vreg_u, max_unshift + subLoop * halfRepSize);
    if (subLoop != 0) {
        LoadAlign(vreg_x_max, max_unshift + (subLoop - 1) * halfRepSize);
        Max(vreg_u, vreg_u, vreg_x_max, preg_b16);
    }
    if (subLoop == c1v1Loop) {
        StoreAlign<half, MicroAPI::StoreDist::DIST_NORM_B16>((__ubuf__ half*&)global_unshift, vreg_u, preg_b16);
    }
    StoreAlign<half, MicroAPI::StoreDist::DIST_NORM_B16>((__ubuf__ half*&)max_unshift + subLoop * halfRepSize, vreg_u,
                                                         preg_b16);
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    LoadAlign(idx_nd2nz, indexesUb);
    for (uint16_t i0 = 0; i0 < m / 8; ++i0) { // 8：一次处理八行
        LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(vreg_max_brc_0, max + subLoop * halfRepSize + 8 * i0);
        LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(vreg_max_brc_1, max + subLoop * halfRepSize + 8 * i0 + 1);
        LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(vreg_max_brc_2, max + subLoop * halfRepSize + 8 * i0 + 2);
        LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(vreg_max_brc_3, max + subLoop * halfRepSize + 8 * i0 + 3);
        LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(vreg_max_brc_4, max + subLoop * halfRepSize + 8 * i0 + 4);
        LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(vreg_max_brc_5, max + subLoop * halfRepSize + 8 * i0 + 5);
        LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(vreg_max_brc_6, max + subLoop * halfRepSize + 8 * i0 + 6);
        LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(vreg_max_brc_7, max + subLoop * halfRepSize + 8 * i0 + 7);

        LoadAlign(vreg_x_fp16_0, input_x_local_UB + i0 * 8 * BANK_STRIDE_B16);
        LoadAlign(vreg_x_fp16_1, input_x_local_UB + (i0 * 8 + 1) * BANK_STRIDE_B16);
        LoadAlign(vreg_x_fp16_2, input_x_local_UB + (i0 * 8 + 2) * BANK_STRIDE_B16);
        LoadAlign(vreg_x_fp16_3, input_x_local_UB + (i0 * 8 + 3) * BANK_STRIDE_B16);
        LoadAlign(vreg_x_fp16_4, input_x_local_UB + (i0 * 8 + 4) * BANK_STRIDE_B16);
        LoadAlign(vreg_x_fp16_5, input_x_local_UB + (i0 * 8 + 5) * BANK_STRIDE_B16);
        LoadAlign(vreg_x_fp16_6, input_x_local_UB + (i0 * 8 + 6) * BANK_STRIDE_B16);
        LoadAlign(vreg_x_fp16_7, input_x_local_UB + (i0 * 8 + 7) * BANK_STRIDE_B16);

        FusedExpSub(vreg_x_exp_0, vreg_x_fp16_0, vreg_max_brc_0, preg_b16);
        FusedExpSub(vreg_x_exp_1, vreg_x_fp16_1, vreg_max_brc_1, preg_b16);
        FusedExpSub(vreg_x_exp_2, vreg_x_fp16_2, vreg_max_brc_2, preg_b16);
        FusedExpSub(vreg_x_exp_3, vreg_x_fp16_3, vreg_max_brc_3, preg_b16);
        FusedExpSub(vreg_x_exp_4, vreg_x_fp16_4, vreg_max_brc_4, preg_b16);
        FusedExpSub(vreg_x_exp_5, vreg_x_fp16_5, vreg_max_brc_5, preg_b16);
        FusedExpSub(vreg_x_exp_6, vreg_x_fp16_6, vreg_max_brc_6, preg_b16);
        FusedExpSub(vreg_x_exp_7, vreg_x_fp16_7, vreg_max_brc_7, preg_b16);

        Cast<fp8_e4m3fn_t, half, castTraitRintZero>(vreg_x_exp_fp8_0, vreg_x_exp_0, preg_b16);
        Cast<fp8_e4m3fn_t, half, castTraitRintOne>(vreg_x_exp_fp8_1, vreg_x_exp_1, preg_b16);
        Cast<fp8_e4m3fn_t, half, castTraitRintZero>(vreg_x_exp_fp8_2, vreg_x_exp_2, preg_b16);
        Cast<fp8_e4m3fn_t, half, castTraitRintOne>(vreg_x_exp_fp8_3, vreg_x_exp_3, preg_b16);
        Cast<fp8_e4m3fn_t, half, castTraitRintZero>(vreg_x_exp_fp8_4, vreg_x_exp_4, preg_b16);
        Cast<fp8_e4m3fn_t, half, castTraitRintOne>(vreg_x_exp_fp8_5, vreg_x_exp_5, preg_b16);
        Cast<fp8_e4m3fn_t, half, castTraitRintZero>(vreg_x_exp_fp8_6, vreg_x_exp_6, preg_b16);
        Cast<fp8_e4m3fn_t, half, castTraitRintOne>(vreg_x_exp_fp8_7, vreg_x_exp_7, preg_b16);

        Or((RegTensor<uint8_t>&)vreg_x_exp_fp8_0, (RegTensor<uint8_t>&)vreg_x_exp_fp8_0,
           (RegTensor<uint8_t>&)vreg_x_exp_fp8_1, preg_b8);
        Or((RegTensor<uint8_t>&)vreg_x_exp_fp8_1, (RegTensor<uint8_t>&)vreg_x_exp_fp8_2,
           (RegTensor<uint8_t>&)vreg_x_exp_fp8_3, preg_b8);
        Or((RegTensor<uint8_t>&)vreg_x_exp_fp8_2, (RegTensor<uint8_t>&)vreg_x_exp_fp8_4,
           (RegTensor<uint8_t>&)vreg_x_exp_fp8_5, preg_b8);
        Or((RegTensor<uint8_t>&)vreg_x_exp_fp8_3, (RegTensor<uint8_t>&)vreg_x_exp_fp8_6,
           (RegTensor<uint8_t>&)vreg_x_exp_fp8_7, preg_b8);

        Interleave((RegTensor<uint16_t>&)vreg_x_exp_fp8_intlv_0, (RegTensor<uint16_t>&)vreg_x_exp_fp8_intlv_1,
                   (RegTensor<uint16_t>&)vreg_x_exp_fp8_0, (RegTensor<uint16_t>&)vreg_x_exp_fp8_1);
        Interleave((RegTensor<uint16_t>&)vreg_x_exp_fp8_intlv_2, (RegTensor<uint16_t>&)vreg_x_exp_fp8_intlv_3,
                   (RegTensor<uint16_t>&)vreg_x_exp_fp8_2, (RegTensor<uint16_t>&)vreg_x_exp_fp8_3);

        Interleave((RegTensor<uint32_t>&)vreg_x_exp_fp8_intlv_4, (RegTensor<uint32_t>&)vreg_x_exp_fp8_intlv_5,
                   (RegTensor<uint32_t>&)vreg_x_exp_fp8_intlv_0, (RegTensor<uint32_t>&)vreg_x_exp_fp8_intlv_2);
        Interleave((RegTensor<uint32_t>&)vreg_x_exp_fp8_intlv_6, (RegTensor<uint32_t>&)vreg_x_exp_fp8_intlv_7,
                   (RegTensor<uint32_t>&)vreg_x_exp_fp8_intlv_1, (RegTensor<uint32_t>&)vreg_x_exp_fp8_intlv_3);

        Gather((RegTensor<uint8_t>&)vreg_x_exp_f8_pack_0, (RegTensor<uint8_t>&)vreg_x_exp_fp8_intlv_4, idx_nd2nz);
        Gather((RegTensor<uint8_t>&)vreg_x_exp_f8_pack_1, (RegTensor<uint8_t>&)vreg_x_exp_fp8_intlv_5, idx_nd2nz);
        Gather((RegTensor<uint8_t>&)vreg_x_exp_f8_pack_2, (RegTensor<uint8_t>&)vreg_x_exp_fp8_intlv_6, idx_nd2nz);
        Gather((RegTensor<uint8_t>&)vreg_x_exp_f8_pack_3, (RegTensor<uint8_t>&)vreg_x_exp_fp8_intlv_7, idx_nd2nz);

        StoreAlign(((__ubuf__ uint8_t*&)x_exp_0) + i0 * BANK_STRIDE_B8, (RegTensor<uint8_t>&)vreg_x_exp_f8_pack_0,
                   preg_b8);
        StoreAlign(((__ubuf__ uint8_t*&)x_exp_1) + i0 * BANK_STRIDE_B8, (RegTensor<uint8_t>&)vreg_x_exp_f8_pack_1,
                   preg_b8);
        StoreAlign(((__ubuf__ uint8_t*&)x_exp_2) + i0 * BANK_STRIDE_B8, (RegTensor<uint8_t>&)vreg_x_exp_f8_pack_2,
                   preg_b8);
        StoreAlign(((__ubuf__ uint8_t*&)x_exp_3) + i0 * BANK_STRIDE_B8, (RegTensor<uint8_t>&)vreg_x_exp_f8_pack_3,
                   preg_b8);
    }

    for (uint16_t i0 = 0; i0 < m / 8; ++i0) { // 8：一次处理八行
        LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(vreg_max_brc_0, max + subLoop * halfRepSize + 8 * i0);
        LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(vreg_max_brc_1, max + subLoop * halfRepSize + 8 * i0 + 1);
        LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(vreg_max_brc_2, max + subLoop * halfRepSize + 8 * i0 + 2);
        LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(vreg_max_brc_3, max + subLoop * halfRepSize + 8 * i0 + 3);
        LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(vreg_max_brc_4, max + subLoop * halfRepSize + 8 * i0 + 4);
        LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(vreg_max_brc_5, max + subLoop * halfRepSize + 8 * i0 + 5);
        LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(vreg_max_brc_6, max + subLoop * halfRepSize + 8 * i0 + 6);
        LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(vreg_max_brc_7, max + subLoop * halfRepSize + 8 * i0 + 7);

        LoadAlign(vreg_x_fp16_0, input_x_local_UB + i0 * 8 * BANK_STRIDE_B16 + halfRepSize);
        LoadAlign(vreg_x_fp16_1, input_x_local_UB + (i0 * 8 + 1) * BANK_STRIDE_B16 + halfRepSize);
        LoadAlign(vreg_x_fp16_2, input_x_local_UB + (i0 * 8 + 2) * BANK_STRIDE_B16 + halfRepSize);
        LoadAlign(vreg_x_fp16_3, input_x_local_UB + (i0 * 8 + 3) * BANK_STRIDE_B16 + halfRepSize);
        LoadAlign(vreg_x_fp16_4, input_x_local_UB + (i0 * 8 + 4) * BANK_STRIDE_B16 + halfRepSize);
        LoadAlign(vreg_x_fp16_5, input_x_local_UB + (i0 * 8 + 5) * BANK_STRIDE_B16 + halfRepSize);
        LoadAlign(vreg_x_fp16_6, input_x_local_UB + (i0 * 8 + 6) * BANK_STRIDE_B16 + halfRepSize);
        LoadAlign(vreg_x_fp16_7, input_x_local_UB + (i0 * 8 + 7) * BANK_STRIDE_B16 + halfRepSize);

        FusedExpSub(vreg_x_exp_0, vreg_x_fp16_0, vreg_max_brc_0, preg_b16);
        FusedExpSub(vreg_x_exp_1, vreg_x_fp16_1, vreg_max_brc_1, preg_b16);
        FusedExpSub(vreg_x_exp_2, vreg_x_fp16_2, vreg_max_brc_2, preg_b16);
        FusedExpSub(vreg_x_exp_3, vreg_x_fp16_3, vreg_max_brc_3, preg_b16);
        FusedExpSub(vreg_x_exp_4, vreg_x_fp16_4, vreg_max_brc_4, preg_b16);
        FusedExpSub(vreg_x_exp_5, vreg_x_fp16_5, vreg_max_brc_5, preg_b16);
        FusedExpSub(vreg_x_exp_6, vreg_x_fp16_6, vreg_max_brc_6, preg_b16);
        FusedExpSub(vreg_x_exp_7, vreg_x_fp16_7, vreg_max_brc_7, preg_b16);

        Cast<fp8_e4m3fn_t, half, castTraitRintZero>(vreg_x_exp_fp8_0, vreg_x_exp_0, preg_b16);
        Cast<fp8_e4m3fn_t, half, castTraitRintOne>(vreg_x_exp_fp8_1, vreg_x_exp_1, preg_b16);
        Cast<fp8_e4m3fn_t, half, castTraitRintZero>(vreg_x_exp_fp8_2, vreg_x_exp_2, preg_b16);
        Cast<fp8_e4m3fn_t, half, castTraitRintOne>(vreg_x_exp_fp8_3, vreg_x_exp_3, preg_b16);
        Cast<fp8_e4m3fn_t, half, castTraitRintZero>(vreg_x_exp_fp8_4, vreg_x_exp_4, preg_b16);
        Cast<fp8_e4m3fn_t, half, castTraitRintOne>(vreg_x_exp_fp8_5, vreg_x_exp_5, preg_b16);
        Cast<fp8_e4m3fn_t, half, castTraitRintZero>(vreg_x_exp_fp8_6, vreg_x_exp_6, preg_b16);
        Cast<fp8_e4m3fn_t, half, castTraitRintOne>(vreg_x_exp_fp8_7, vreg_x_exp_7, preg_b16);

        Or((RegTensor<uint8_t>&)vreg_x_exp_fp8_0, (RegTensor<uint8_t>&)vreg_x_exp_fp8_0,
           (RegTensor<uint8_t>&)vreg_x_exp_fp8_1, preg_b8);
        Or((RegTensor<uint8_t>&)vreg_x_exp_fp8_1, (RegTensor<uint8_t>&)vreg_x_exp_fp8_2,
           (RegTensor<uint8_t>&)vreg_x_exp_fp8_3, preg_b8);
        Or((RegTensor<uint8_t>&)vreg_x_exp_fp8_2, (RegTensor<uint8_t>&)vreg_x_exp_fp8_4,
           (RegTensor<uint8_t>&)vreg_x_exp_fp8_5, preg_b8);
        Or((RegTensor<uint8_t>&)vreg_x_exp_fp8_3, (RegTensor<uint8_t>&)vreg_x_exp_fp8_6,
           (RegTensor<uint8_t>&)vreg_x_exp_fp8_7, preg_b8);

        Interleave((RegTensor<uint16_t>&)vreg_x_exp_fp8_intlv_0, (RegTensor<uint16_t>&)vreg_x_exp_fp8_intlv_1,
                   (RegTensor<uint16_t>&)vreg_x_exp_fp8_0, (RegTensor<uint16_t>&)vreg_x_exp_fp8_1);
        Interleave((RegTensor<uint16_t>&)vreg_x_exp_fp8_intlv_2, (RegTensor<uint16_t>&)vreg_x_exp_fp8_intlv_3,
                   (RegTensor<uint16_t>&)vreg_x_exp_fp8_2, (RegTensor<uint16_t>&)vreg_x_exp_fp8_3);

        Interleave((RegTensor<uint32_t>&)vreg_x_exp_fp8_intlv_4, (RegTensor<uint32_t>&)vreg_x_exp_fp8_intlv_5,
                   (RegTensor<uint32_t>&)vreg_x_exp_fp8_intlv_0, (RegTensor<uint32_t>&)vreg_x_exp_fp8_intlv_2);
        Interleave((RegTensor<uint32_t>&)vreg_x_exp_fp8_intlv_6, (RegTensor<uint32_t>&)vreg_x_exp_fp8_intlv_7,
                   (RegTensor<uint32_t>&)vreg_x_exp_fp8_intlv_1, (RegTensor<uint32_t>&)vreg_x_exp_fp8_intlv_3);

        Gather((RegTensor<uint8_t>&)vreg_x_exp_f8_pack_0, (RegTensor<uint8_t>&)vreg_x_exp_fp8_intlv_4, idx_nd2nz);
        Gather((RegTensor<uint8_t>&)vreg_x_exp_f8_pack_1, (RegTensor<uint8_t>&)vreg_x_exp_fp8_intlv_5, idx_nd2nz);
        Gather((RegTensor<uint8_t>&)vreg_x_exp_f8_pack_2, (RegTensor<uint8_t>&)vreg_x_exp_fp8_intlv_6, idx_nd2nz);
        Gather((RegTensor<uint8_t>&)vreg_x_exp_f8_pack_3, (RegTensor<uint8_t>&)vreg_x_exp_fp8_intlv_7, idx_nd2nz);

        StoreAlign(((__ubuf__ uint8_t*&)x_exp_4) + i0 * BANK_STRIDE_B8, (RegTensor<uint8_t>&)vreg_x_exp_f8_pack_0,
                   preg_b8);
        StoreAlign(((__ubuf__ uint8_t*&)x_exp_5) + i0 * BANK_STRIDE_B8, (RegTensor<uint8_t>&)vreg_x_exp_f8_pack_1,
                   preg_b8);
        StoreAlign(((__ubuf__ uint8_t*&)x_exp_6) + i0 * BANK_STRIDE_B8, (RegTensor<uint8_t>&)vreg_x_exp_f8_pack_2,
                   preg_b8);
        StoreAlign(((__ubuf__ uint8_t*&)x_exp_7) + i0 * BANK_STRIDE_B8, (RegTensor<uint8_t>&)vreg_x_exp_f8_pack_3,
                   preg_b8);
    }

    if (subLoop == c1v1Loop) {
        // pscale 用真正的 unshifted max: max_unshift[i] vs vreg_u(最终 unshifted running max)
        for (uint16_t i = 0; i <= c1v1Loop; i++) {
            LoadAlign(vreg_x_max_subloop, max_unshift + i * halfRepSize);
            FusedExpSub(vreg_expmax_subloop, vreg_x_max_subloop, vreg_u, preg_b16);

            Cast<bfloat16_t, half, castTraitRintZero>(vreg_pscale_bf16_0, vreg_expmax_subloop, preg_b16);
            Cast<fp8_e8m0_t, bfloat16_t, castTraitTruncZero>(vreg_pscale_f8e8m0_0, vreg_pscale_bf16_0, preg_b16);
            Cast<fp8_e8m0_t, bfloat16_t, castTraitTruncOne>(vreg_pscale_f8e8m0_1, vreg_pscale_bf16_0, preg_b16);
            Or((RegTensor<uint8_t>&)vreg_pscale_f8e8m0_dst, (RegTensor<uint8_t>&)vreg_pscale_f8e8m0_0,
               (RegTensor<uint8_t>&)vreg_pscale_f8e8m0_1, preg_b8);
            StoreAlign<fp8_e8m0_t, MicroAPI::StoreDist::DIST_NORM_B8>(
                ((__ubuf__ fp8_e8m0_t*&)pScaleSubLoop + i * m * 2), vreg_pscale_f8e8m0_dst, preg_b8);
        }
    }
}

template <typename T, typename T2, bool hasAtten = false, uint16_t ubN = 128>
__simd_vf__ inline void ProcessVec1Hif4UpdateVF(__ubuf__ fp8_e4m3fn_t* x_exp, __ubuf__ T* input_x_local_UB,
                                                __ubuf__ T* exp_max, __ubuf__ T* max, __ubuf__ T* global_max,
                                                __ubuf__ T* max_unshift, __ubuf__ T* global_unshift,
                                                __ubuf__ uint8_t* maskUb, __ubuf__ uint8_t* indexesUb,
                                                __ubuf__ fp8_e8m0_t* pScaleSubLoop, const uint32_t m, const uint32_t n,
                                                const uint32_t originN, const T pScale, const T minValue,
                                                int32_t subLoop, uint32_t c1v1Loop)
{
    RegTensor<half> vreg_x_exp_0;
    RegTensor<half> vreg_x_exp_1;
    RegTensor<half> vreg_x_exp_2;
    RegTensor<half> vreg_x_exp_3;
    RegTensor<half> vreg_x_exp_4;
    RegTensor<half> vreg_x_exp_5;
    RegTensor<half> vreg_x_exp_6;
    RegTensor<half> vreg_x_exp_7;

    RegTensor<half> vreg_x_fp16_0;
    RegTensor<half> vreg_x_fp16_1;
    RegTensor<half> vreg_x_fp16_2;
    RegTensor<half> vreg_x_fp16_3;
    RegTensor<half> vreg_x_fp16_4;
    RegTensor<half> vreg_x_fp16_5;
    RegTensor<half> vreg_x_fp16_6;
    RegTensor<half> vreg_x_fp16_7;

    RegTensor<half> vreg_max_brc_0;
    RegTensor<half> vreg_max_brc_1;
    RegTensor<half> vreg_max_brc_2;
    RegTensor<half> vreg_max_brc_3;
    RegTensor<half> vreg_max_brc_4;
    RegTensor<half> vreg_max_brc_5;
    RegTensor<half> vreg_max_brc_6;
    RegTensor<half> vreg_max_brc_7;

    RegTensor<half> vreg_x_max;
    RegTensor<half> vreg_src_max;
    RegTensor<half> vreg_min;
    RegTensor<half> vreg_u;
    RegTensor<half> vreg_mask_thresh_u;
    RegTensor<half> vreg_mask_half;
    RegTensor<half> vreg_mask_delta;
    RegTensor<half> vreg_mask_neg;
    RegTensor<half> vreg_mask_thresh;
    RegTensor<half> vreg_zero;
    RegTensor<half> vreg_exp_max_loop;
    RegTensor<half> vreg_x_max_subloop;
    RegTensor<half> vreg_expmax_subloop;

    RegTensor<half> vreg_p_scale;
    RegTensor<half> vreg_ln_p_scale;

    MaskReg preg_b8;
    MaskReg preg_b16;
    MaskReg preg_cmp0;
    MaskReg preg_cmp1;
    MaskReg preg_all_masked;

    preg_b8 = CreateMask<uint8_t, MaskPattern::ALL>();
    preg_b16 = CreateMask<uint16_t, MaskPattern::ALL>();

    RegTensor<half> src0, src1;
    RegTensor<half> max0, max_sub;

    RegTensor<fp8_e4m3fn_t> vreg_x_exp_fp8_0;
    RegTensor<fp8_e4m3fn_t> vreg_x_exp_fp8_1;
    RegTensor<fp8_e4m3fn_t> vreg_x_exp_fp8_2;
    RegTensor<fp8_e4m3fn_t> vreg_x_exp_fp8_3;
    RegTensor<fp8_e4m3fn_t> vreg_x_exp_fp8_4;
    RegTensor<fp8_e4m3fn_t> vreg_x_exp_fp8_5;
    RegTensor<fp8_e4m3fn_t> vreg_x_exp_fp8_6;
    RegTensor<fp8_e4m3fn_t> vreg_x_exp_fp8_7;
    RegTensor<fp8_e4m3fn_t> vreg_x_exp_f8_pack_0, vreg_x_exp_f8_pack_1;
    RegTensor<fp8_e4m3fn_t> vreg_x_exp_f8_pack_2, vreg_x_exp_f8_pack_3;
    RegTensor<uint16_t> vreg_x_exp_fp8_intlv_0, vreg_x_exp_fp8_intlv_1;
    RegTensor<uint16_t> vreg_x_exp_fp8_intlv_2, vreg_x_exp_fp8_intlv_3;
    RegTensor<uint32_t> vreg_x_exp_fp8_intlv_4, vreg_x_exp_fp8_intlv_5;
    RegTensor<uint32_t> vreg_x_exp_fp8_intlv_6, vreg_x_exp_fp8_intlv_7;
    RegTensor<uint8_t> idx_nd2nz;

    RegTensor<bfloat16_t> vreg_pscale_bf16_0;
    RegTensor<fp8_e8m0_t> vreg_pscale_f8e8m0_0, vreg_pscale_f8e8m0_1, vreg_pscale_f8e8m0_dst;

    UnalignRegForStore ureg_max;
    UnalignRegForStore ureg_max_unshift;

    __ubuf__ half* src_ub = input_x_local_UB;
    __ubuf__ half* max_tmp = max + subLoop * halfRepSize;
    __ubuf__ half* max_unshift_tmp = max_unshift + subLoop * halfRepSize;

    __ubuf__ fp8_e4m3fn_t* x_exp_0 = x_exp;
    __ubuf__ fp8_e4m3fn_t* x_exp_1 = x_exp_0 + (m / 8) * BANK_STRIDE_B8;
    __ubuf__ fp8_e4m3fn_t* x_exp_2 = x_exp_1 + (m / 8) * BANK_STRIDE_B8;
    __ubuf__ fp8_e4m3fn_t* x_exp_3 = x_exp_2 + (m / 8) * BANK_STRIDE_B8;
    __ubuf__ fp8_e4m3fn_t* x_exp_4 = x_exp_3 + (m / 8) * BANK_STRIDE_B8;
    __ubuf__ fp8_e4m3fn_t* x_exp_5 = x_exp_4 + (m / 8) * BANK_STRIDE_B8;
    __ubuf__ fp8_e4m3fn_t* x_exp_6 = x_exp_5 + (m / 8) * BANK_STRIDE_B8;
    __ubuf__ fp8_e4m3fn_t* x_exp_7 = x_exp_6 + (m / 8) * BANK_STRIDE_B8;

    Duplicate(max0, minValue);
    Duplicate(vreg_min, minValue);
    Duplicate(vreg_mask_neg, static_cast<half>(-30000));
    Duplicate(vreg_mask_thresh, static_cast<half>(-25000));
    Duplicate(vreg_zero, static_cast<half>(0));
    Duplicate(vreg_p_scale, pScale);
    Ln(vreg_ln_p_scale, vreg_p_scale, preg_b16); // ln(pScale)
    Add(vreg_mask_thresh_u, vreg_mask_thresh, vreg_ln_p_scale, preg_b16);
    uint32_t validN0 = (originN < halfRepSize) ? originN : halfRepSize;
    uint32_t remainN = (n > halfRepSize) ? (n - halfRepSize) : 0U;
    uint32_t validN1 =
        (originN <= halfRepSize) ? 0U : (((originN - halfRepSize) < remainN) ? (originN - halfRepSize) : remainN);
    MaskReg preg_n_valid0 = UpdateMask<half>(validN0);
    MaskReg preg_n_valid1 = UpdateMask<half>(validN1);

    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();

    for (uint16_t iter_m = 0; iter_m < uint16_t(m); ++iter_m) {
        LoadAlign(src0, src_ub + iter_m * BANK_STRIDE_B16);
        LoadAlign(src1, src_ub + halfRepSize + iter_m * BANK_STRIDE_B16);
        if constexpr (hasAtten) {
            LoadAlign<half, LoadDist::DIST_UNPACK_B8>(vreg_mask_half, (__ubuf__ half*)(maskUb + iter_m * ubN));
            Compare<half, CMPMODE::NE>(preg_cmp0, vreg_mask_half, vreg_zero, preg_b16);
            Select(src0, vreg_min, src0, preg_cmp0);
            LoadAlign<half, LoadDist::DIST_UNPACK_B8>(vreg_mask_half,
                                                      (__ubuf__ half*)(maskUb + iter_m * ubN + halfRepSize));
            Compare<half, CMPMODE::NE>(preg_cmp1, vreg_mask_half, vreg_zero, preg_b16);
            Select(src1, vreg_min, src1, preg_cmp1);
        }
        // S2尾: 越界列置minValue, 有效段保持原值, 并写回UB供后续exp阶段读取
        Select(src0, src0, vreg_min, preg_n_valid0);
        Select(src1, src1, vreg_min, preg_n_valid1);
        StoreAlign<T, MicroAPI::StoreDist::DIST_NORM_B16>(src_ub + iter_m * BANK_STRIDE_B16, src0, preg_b16);
        StoreAlign<T, MicroAPI::StoreDist::DIST_NORM_B16>(src_ub + halfRepSize + iter_m * BANK_STRIDE_B16, src1,
                                                          preg_b16);
        Max(max0, src0, src1, preg_b16);
        Reduce<Reg::ReduceType::MAX, half, half, Reg::MaskMergeMode::ZEROING>(vreg_src_max, max0, preg_b16);

        Muls(vreg_src_max, vreg_src_max, INV_LN2, preg_b16);
        Truncate<half, RoundMode::CAST_CEIL>(vreg_src_max, vreg_src_max, preg_b16);
        Muls(vreg_src_max, vreg_src_max, LN2, preg_b16);
        // 此刻为 unshifted rounded max: 先单独存一份供 pscale/exp_max 使用, 再减 ln 得 shifted max 供 P 用。
        Compare<half, CMPMODE::LE>(preg_all_masked, vreg_src_max, vreg_mask_thresh_u, preg_b16);
        Select(vreg_src_max, vreg_ln_p_scale, vreg_src_max, preg_all_masked);
        StoreUnAlign<half, Reg::PostLiteral::POST_MODE_UPDATE>(((__ubuf__ T*&)max_unshift_tmp), vreg_src_max,
                                                               ureg_max_unshift, 1);
        Sub(vreg_src_max, vreg_src_max, vreg_ln_p_scale, preg_b16); // shifted max (P 用)
        StoreUnAlign<half, Reg::PostLiteral::POST_MODE_UPDATE>(((__ubuf__ T*&)max_tmp), vreg_src_max, ureg_max, 1);
    }

    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    LoadAlign(vreg_src_max, max + subLoop * halfRepSize);

    if (subLoop == 0) {
        LoadAlign(vreg_x_max, global_max);
        Max(vreg_src_max, vreg_src_max, vreg_x_max, preg_b16);
    } else {
        LoadAlign(vreg_x_max, max + (subLoop - 1) * halfRepSize);
        Max(vreg_src_max, vreg_src_max, vreg_x_max, preg_b16);
    }
    // unshifted running max
    LoadAlign(vreg_u, max_unshift + subLoop * halfRepSize);
    if (subLoop == 0) {
        LoadAlign(vreg_x_max, global_unshift);
        Max(vreg_u, vreg_u, vreg_x_max, preg_b16);
    } else {
        LoadAlign(vreg_x_max, max_unshift + (subLoop - 1) * halfRepSize);
        Max(vreg_u, vreg_u, vreg_x_max, preg_b16);
    }
    if (subLoop == c1v1Loop) {
        // 跨 outer-loop 重标定直接用 unshifted max: exp(old_global_unshift - new_unshift)
        LoadAlign(vreg_x_max, global_unshift);
        FusedExpSub(vreg_exp_max_loop, vreg_x_max, vreg_u, preg_b16);
        StoreAlign<half, MicroAPI::StoreDist::DIST_NORM_B16>((__ubuf__ half*&)global_max, vreg_src_max, preg_b16);
        StoreAlign<half, MicroAPI::StoreDist::DIST_NORM_B16>((__ubuf__ half*&)global_unshift, vreg_u, preg_b16);
        StoreAlign<half, MicroAPI::StoreDist::DIST_NORM_B16>((__ubuf__ half*&)exp_max, vreg_exp_max_loop, preg_b16);
    }
    StoreAlign<half, MicroAPI::StoreDist::DIST_NORM_B16>((__ubuf__ half*&)max + subLoop * halfRepSize, vreg_src_max,
                                                         preg_b16);
    StoreAlign<half, MicroAPI::StoreDist::DIST_NORM_B16>((__ubuf__ half*&)max_unshift + subLoop * halfRepSize, vreg_u,
                                                         preg_b16);
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    LoadAlign(idx_nd2nz, indexesUb);
    for (uint16_t i0 = 0; i0 < m / 8; ++i0) { // 8: 一次处理八行
        LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(vreg_max_brc_0, max + subLoop * halfRepSize + 8 * i0);
        LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(vreg_max_brc_1, max + subLoop * halfRepSize + 8 * i0 + 1);
        LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(vreg_max_brc_2, max + subLoop * halfRepSize + 8 * i0 + 2);
        LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(vreg_max_brc_3, max + subLoop * halfRepSize + 8 * i0 + 3);
        LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(vreg_max_brc_4, max + subLoop * halfRepSize + 8 * i0 + 4);
        LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(vreg_max_brc_5, max + subLoop * halfRepSize + 8 * i0 + 5);
        LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(vreg_max_brc_6, max + subLoop * halfRepSize + 8 * i0 + 6);
        LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(vreg_max_brc_7, max + subLoop * halfRepSize + 8 * i0 + 7);

        LoadAlign(vreg_x_fp16_0, input_x_local_UB + i0 * 8 * BANK_STRIDE_B16);
        LoadAlign(vreg_x_fp16_1, input_x_local_UB + (i0 * 8 + 1) * BANK_STRIDE_B16);
        LoadAlign(vreg_x_fp16_2, input_x_local_UB + (i0 * 8 + 2) * BANK_STRIDE_B16);
        LoadAlign(vreg_x_fp16_3, input_x_local_UB + (i0 * 8 + 3) * BANK_STRIDE_B16);
        LoadAlign(vreg_x_fp16_4, input_x_local_UB + (i0 * 8 + 4) * BANK_STRIDE_B16);
        LoadAlign(vreg_x_fp16_5, input_x_local_UB + (i0 * 8 + 5) * BANK_STRIDE_B16);
        LoadAlign(vreg_x_fp16_6, input_x_local_UB + (i0 * 8 + 6) * BANK_STRIDE_B16);
        LoadAlign(vreg_x_fp16_7, input_x_local_UB + (i0 * 8 + 7) * BANK_STRIDE_B16);

        FusedExpSub(vreg_x_exp_0, vreg_x_fp16_0, vreg_max_brc_0, preg_b16);
        FusedExpSub(vreg_x_exp_1, vreg_x_fp16_1, vreg_max_brc_1, preg_b16);
        FusedExpSub(vreg_x_exp_2, vreg_x_fp16_2, vreg_max_brc_2, preg_b16);
        FusedExpSub(vreg_x_exp_3, vreg_x_fp16_3, vreg_max_brc_3, preg_b16);
        FusedExpSub(vreg_x_exp_4, vreg_x_fp16_4, vreg_max_brc_4, preg_b16);
        FusedExpSub(vreg_x_exp_5, vreg_x_fp16_5, vreg_max_brc_5, preg_b16);
        FusedExpSub(vreg_x_exp_6, vreg_x_fp16_6, vreg_max_brc_6, preg_b16);
        FusedExpSub(vreg_x_exp_7, vreg_x_fp16_7, vreg_max_brc_7, preg_b16);

        Cast<fp8_e4m3fn_t, half, castTraitRintZero>(vreg_x_exp_fp8_0, vreg_x_exp_0, preg_b16);
        Cast<fp8_e4m3fn_t, half, castTraitRintOne>(vreg_x_exp_fp8_1, vreg_x_exp_1, preg_b16);
        Cast<fp8_e4m3fn_t, half, castTraitRintZero>(vreg_x_exp_fp8_2, vreg_x_exp_2, preg_b16);
        Cast<fp8_e4m3fn_t, half, castTraitRintOne>(vreg_x_exp_fp8_3, vreg_x_exp_3, preg_b16);
        Cast<fp8_e4m3fn_t, half, castTraitRintZero>(vreg_x_exp_fp8_4, vreg_x_exp_4, preg_b16);
        Cast<fp8_e4m3fn_t, half, castTraitRintOne>(vreg_x_exp_fp8_5, vreg_x_exp_5, preg_b16);
        Cast<fp8_e4m3fn_t, half, castTraitRintZero>(vreg_x_exp_fp8_6, vreg_x_exp_6, preg_b16);
        Cast<fp8_e4m3fn_t, half, castTraitRintOne>(vreg_x_exp_fp8_7, vreg_x_exp_7, preg_b16);

        Or((RegTensor<uint8_t>&)vreg_x_exp_fp8_0, (RegTensor<uint8_t>&)vreg_x_exp_fp8_0,
           (RegTensor<uint8_t>&)vreg_x_exp_fp8_1, preg_b8);
        Or((RegTensor<uint8_t>&)vreg_x_exp_fp8_1, (RegTensor<uint8_t>&)vreg_x_exp_fp8_2,
           (RegTensor<uint8_t>&)vreg_x_exp_fp8_3, preg_b8);
        Or((RegTensor<uint8_t>&)vreg_x_exp_fp8_2, (RegTensor<uint8_t>&)vreg_x_exp_fp8_4,
           (RegTensor<uint8_t>&)vreg_x_exp_fp8_5, preg_b8);
        Or((RegTensor<uint8_t>&)vreg_x_exp_fp8_3, (RegTensor<uint8_t>&)vreg_x_exp_fp8_6,
           (RegTensor<uint8_t>&)vreg_x_exp_fp8_7, preg_b8);

        Interleave((RegTensor<uint16_t>&)vreg_x_exp_fp8_intlv_0, (RegTensor<uint16_t>&)vreg_x_exp_fp8_intlv_1,
                   (RegTensor<uint16_t>&)vreg_x_exp_fp8_0, (RegTensor<uint16_t>&)vreg_x_exp_fp8_1);
        Interleave((RegTensor<uint16_t>&)vreg_x_exp_fp8_intlv_2, (RegTensor<uint16_t>&)vreg_x_exp_fp8_intlv_3,
                   (RegTensor<uint16_t>&)vreg_x_exp_fp8_2, (RegTensor<uint16_t>&)vreg_x_exp_fp8_3);

        Interleave((RegTensor<uint32_t>&)vreg_x_exp_fp8_intlv_4, (RegTensor<uint32_t>&)vreg_x_exp_fp8_intlv_5,
                   (RegTensor<uint32_t>&)vreg_x_exp_fp8_intlv_0, (RegTensor<uint32_t>&)vreg_x_exp_fp8_intlv_2);
        Interleave((RegTensor<uint32_t>&)vreg_x_exp_fp8_intlv_6, (RegTensor<uint32_t>&)vreg_x_exp_fp8_intlv_7,
                   (RegTensor<uint32_t>&)vreg_x_exp_fp8_intlv_1, (RegTensor<uint32_t>&)vreg_x_exp_fp8_intlv_3);

        Gather((RegTensor<uint8_t>&)vreg_x_exp_f8_pack_0, (RegTensor<uint8_t>&)vreg_x_exp_fp8_intlv_4, idx_nd2nz);
        Gather((RegTensor<uint8_t>&)vreg_x_exp_f8_pack_1, (RegTensor<uint8_t>&)vreg_x_exp_fp8_intlv_5, idx_nd2nz);
        Gather((RegTensor<uint8_t>&)vreg_x_exp_f8_pack_2, (RegTensor<uint8_t>&)vreg_x_exp_fp8_intlv_6, idx_nd2nz);
        Gather((RegTensor<uint8_t>&)vreg_x_exp_f8_pack_3, (RegTensor<uint8_t>&)vreg_x_exp_fp8_intlv_7, idx_nd2nz);

        StoreAlign(((__ubuf__ uint8_t*&)x_exp_0) + i0 * BANK_STRIDE_B8, (RegTensor<uint8_t>&)vreg_x_exp_f8_pack_0,
                   preg_b8);
        StoreAlign(((__ubuf__ uint8_t*&)x_exp_1) + i0 * BANK_STRIDE_B8, (RegTensor<uint8_t>&)vreg_x_exp_f8_pack_1,
                   preg_b8);
        StoreAlign(((__ubuf__ uint8_t*&)x_exp_2) + i0 * BANK_STRIDE_B8, (RegTensor<uint8_t>&)vreg_x_exp_f8_pack_2,
                   preg_b8);
        StoreAlign(((__ubuf__ uint8_t*&)x_exp_3) + i0 * BANK_STRIDE_B8, (RegTensor<uint8_t>&)vreg_x_exp_f8_pack_3,
                   preg_b8);
    }

    for (uint16_t i0 = 0; i0 < m / 8; ++i0) { // 8: 一次处理八行
        LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(vreg_max_brc_0, max + subLoop * halfRepSize + 8 * i0);
        LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(vreg_max_brc_1, max + subLoop * halfRepSize + 8 * i0 + 1);
        LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(vreg_max_brc_2, max + subLoop * halfRepSize + 8 * i0 + 2);
        LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(vreg_max_brc_3, max + subLoop * halfRepSize + 8 * i0 + 3);
        LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(vreg_max_brc_4, max + subLoop * halfRepSize + 8 * i0 + 4);
        LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(vreg_max_brc_5, max + subLoop * halfRepSize + 8 * i0 + 5);
        LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(vreg_max_brc_6, max + subLoop * halfRepSize + 8 * i0 + 6);
        LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(vreg_max_brc_7, max + subLoop * halfRepSize + 8 * i0 + 7);

        LoadAlign(vreg_x_fp16_0, input_x_local_UB + i0 * 8 * BANK_STRIDE_B16 + halfRepSize);
        LoadAlign(vreg_x_fp16_1, input_x_local_UB + (i0 * 8 + 1) * BANK_STRIDE_B16 + halfRepSize);
        LoadAlign(vreg_x_fp16_2, input_x_local_UB + (i0 * 8 + 2) * BANK_STRIDE_B16 + halfRepSize);
        LoadAlign(vreg_x_fp16_3, input_x_local_UB + (i0 * 8 + 3) * BANK_STRIDE_B16 + halfRepSize);
        LoadAlign(vreg_x_fp16_4, input_x_local_UB + (i0 * 8 + 4) * BANK_STRIDE_B16 + halfRepSize);
        LoadAlign(vreg_x_fp16_5, input_x_local_UB + (i0 * 8 + 5) * BANK_STRIDE_B16 + halfRepSize);
        LoadAlign(vreg_x_fp16_6, input_x_local_UB + (i0 * 8 + 6) * BANK_STRIDE_B16 + halfRepSize);
        LoadAlign(vreg_x_fp16_7, input_x_local_UB + (i0 * 8 + 7) * BANK_STRIDE_B16 + halfRepSize);

        FusedExpSub(vreg_x_exp_0, vreg_x_fp16_0, vreg_max_brc_0, preg_b16);
        FusedExpSub(vreg_x_exp_1, vreg_x_fp16_1, vreg_max_brc_1, preg_b16);
        FusedExpSub(vreg_x_exp_2, vreg_x_fp16_2, vreg_max_brc_2, preg_b16);
        FusedExpSub(vreg_x_exp_3, vreg_x_fp16_3, vreg_max_brc_3, preg_b16);
        FusedExpSub(vreg_x_exp_4, vreg_x_fp16_4, vreg_max_brc_4, preg_b16);
        FusedExpSub(vreg_x_exp_5, vreg_x_fp16_5, vreg_max_brc_5, preg_b16);
        FusedExpSub(vreg_x_exp_6, vreg_x_fp16_6, vreg_max_brc_6, preg_b16);
        FusedExpSub(vreg_x_exp_7, vreg_x_fp16_7, vreg_max_brc_7, preg_b16);

        Cast<fp8_e4m3fn_t, half, castTraitRintZero>(vreg_x_exp_fp8_0, vreg_x_exp_0, preg_b16);
        Cast<fp8_e4m3fn_t, half, castTraitRintOne>(vreg_x_exp_fp8_1, vreg_x_exp_1, preg_b16);
        Cast<fp8_e4m3fn_t, half, castTraitRintZero>(vreg_x_exp_fp8_2, vreg_x_exp_2, preg_b16);
        Cast<fp8_e4m3fn_t, half, castTraitRintOne>(vreg_x_exp_fp8_3, vreg_x_exp_3, preg_b16);
        Cast<fp8_e4m3fn_t, half, castTraitRintZero>(vreg_x_exp_fp8_4, vreg_x_exp_4, preg_b16);
        Cast<fp8_e4m3fn_t, half, castTraitRintOne>(vreg_x_exp_fp8_5, vreg_x_exp_5, preg_b16);
        Cast<fp8_e4m3fn_t, half, castTraitRintZero>(vreg_x_exp_fp8_6, vreg_x_exp_6, preg_b16);
        Cast<fp8_e4m3fn_t, half, castTraitRintOne>(vreg_x_exp_fp8_7, vreg_x_exp_7, preg_b16);

        Or((RegTensor<uint8_t>&)vreg_x_exp_fp8_0, (RegTensor<uint8_t>&)vreg_x_exp_fp8_0,
           (RegTensor<uint8_t>&)vreg_x_exp_fp8_1, preg_b8);
        Or((RegTensor<uint8_t>&)vreg_x_exp_fp8_1, (RegTensor<uint8_t>&)vreg_x_exp_fp8_2,
           (RegTensor<uint8_t>&)vreg_x_exp_fp8_3, preg_b8);
        Or((RegTensor<uint8_t>&)vreg_x_exp_fp8_2, (RegTensor<uint8_t>&)vreg_x_exp_fp8_4,
           (RegTensor<uint8_t>&)vreg_x_exp_fp8_5, preg_b8);
        Or((RegTensor<uint8_t>&)vreg_x_exp_fp8_3, (RegTensor<uint8_t>&)vreg_x_exp_fp8_6,
           (RegTensor<uint8_t>&)vreg_x_exp_fp8_7, preg_b8);

        Interleave((RegTensor<uint16_t>&)vreg_x_exp_fp8_intlv_0, (RegTensor<uint16_t>&)vreg_x_exp_fp8_intlv_1,
                   (RegTensor<uint16_t>&)vreg_x_exp_fp8_0, (RegTensor<uint16_t>&)vreg_x_exp_fp8_1);
        Interleave((RegTensor<uint16_t>&)vreg_x_exp_fp8_intlv_2, (RegTensor<uint16_t>&)vreg_x_exp_fp8_intlv_3,
                   (RegTensor<uint16_t>&)vreg_x_exp_fp8_2, (RegTensor<uint16_t>&)vreg_x_exp_fp8_3);

        Interleave((RegTensor<uint32_t>&)vreg_x_exp_fp8_intlv_4, (RegTensor<uint32_t>&)vreg_x_exp_fp8_intlv_5,
                   (RegTensor<uint32_t>&)vreg_x_exp_fp8_intlv_0, (RegTensor<uint32_t>&)vreg_x_exp_fp8_intlv_2);
        Interleave((RegTensor<uint32_t>&)vreg_x_exp_fp8_intlv_6, (RegTensor<uint32_t>&)vreg_x_exp_fp8_intlv_7,
                   (RegTensor<uint32_t>&)vreg_x_exp_fp8_intlv_1, (RegTensor<uint32_t>&)vreg_x_exp_fp8_intlv_3);

        Gather((RegTensor<uint8_t>&)vreg_x_exp_f8_pack_0, (RegTensor<uint8_t>&)vreg_x_exp_fp8_intlv_4, idx_nd2nz);
        Gather((RegTensor<uint8_t>&)vreg_x_exp_f8_pack_1, (RegTensor<uint8_t>&)vreg_x_exp_fp8_intlv_5, idx_nd2nz);
        Gather((RegTensor<uint8_t>&)vreg_x_exp_f8_pack_2, (RegTensor<uint8_t>&)vreg_x_exp_fp8_intlv_6, idx_nd2nz);
        Gather((RegTensor<uint8_t>&)vreg_x_exp_f8_pack_3, (RegTensor<uint8_t>&)vreg_x_exp_fp8_intlv_7, idx_nd2nz);

        StoreAlign(((__ubuf__ uint8_t*&)x_exp_4) + i0 * BANK_STRIDE_B8, (RegTensor<uint8_t>&)vreg_x_exp_f8_pack_0,
                   preg_b8);
        StoreAlign(((__ubuf__ uint8_t*&)x_exp_5) + i0 * BANK_STRIDE_B8, (RegTensor<uint8_t>&)vreg_x_exp_f8_pack_1,
                   preg_b8);
        StoreAlign(((__ubuf__ uint8_t*&)x_exp_6) + i0 * BANK_STRIDE_B8, (RegTensor<uint8_t>&)vreg_x_exp_f8_pack_2,
                   preg_b8);
        StoreAlign(((__ubuf__ uint8_t*&)x_exp_7) + i0 * BANK_STRIDE_B8, (RegTensor<uint8_t>&)vreg_x_exp_f8_pack_3,
                   preg_b8);
    }

    if (subLoop == c1v1Loop) {
        // pscale 用真正的 unshifted max: max_unshift[i] vs vreg_u(最终 unshifted running max)
        for (uint16_t i = 0; i <= c1v1Loop; i++) {
            LoadAlign(vreg_x_max_subloop, max_unshift + i * halfRepSize);
            FusedExpSub(vreg_expmax_subloop, vreg_x_max_subloop, vreg_u, preg_b16);

            Cast<bfloat16_t, half, castTraitRintZero>(vreg_pscale_bf16_0, vreg_expmax_subloop, preg_b16);
            Cast<fp8_e8m0_t, bfloat16_t, castTraitTruncZero>(vreg_pscale_f8e8m0_0, vreg_pscale_bf16_0, preg_b16);
            Cast<fp8_e8m0_t, bfloat16_t, castTraitTruncOne>(vreg_pscale_f8e8m0_1, vreg_pscale_bf16_0, preg_b16);
            Or((RegTensor<uint8_t>&)vreg_pscale_f8e8m0_dst, (RegTensor<uint8_t>&)vreg_pscale_f8e8m0_0,
               (RegTensor<uint8_t>&)vreg_pscale_f8e8m0_1, preg_b8);
            StoreAlign<fp8_e8m0_t, MicroAPI::StoreDist::DIST_NORM_B8>(
                ((__ubuf__ fp8_e8m0_t*&)pScaleSubLoop + i * m * 2), vreg_pscale_f8e8m0_dst, preg_b8);
        }
    }
}

template <typename T, typename T2, bool hasAtten = false, uint16_t ubN = 128>
__aicore__ inline void ProcessVec1NoUpdateHif4(
    const uint64_t& dstTensor, const uint64_t& maxTensor, const uint64_t& globalMaxTensor,
    const uint64_t& maxUnshiftTensor, const uint64_t& globalMaxUnshiftTensor, const LocalTensor<T> srcTensor,
    const uint64_t& expMaxTensor, const LocalTensor<uint8_t>& vselrIndexesBuf, const uint32_t m, const uint32_t n,
    const uint32_t originN, const T pScale, const T minValue, int32_t subLoop, uint32_t c1v1Loop,
    const uint64_t& pScaleSubLoopTensor, const LocalTensor<uint8_t>& maskTensor = LocalTensor<uint8_t>())
{
    __ubuf__ fp8_e4m3fn_t* x_exp = (__ubuf__ fp8_e4m3fn_t*)dstTensor;
    __ubuf__ half* input_x_local_UB = (__ubuf__ half*)srcTensor.GetPhyAddr();
    __ubuf__ half* exp_max = (__ubuf__ half*)expMaxTensor;
    __ubuf__ half* max = (__ubuf__ half*)maxTensor;
    __ubuf__ half* global_max = (__ubuf__ half*)globalMaxTensor;
    __ubuf__ half* max_unshift = (__ubuf__ half*)maxUnshiftTensor;
    __ubuf__ half* global_unshift = (__ubuf__ half*)globalMaxUnshiftTensor;
    __ubuf__ fp8_e8m0_t* pScaleSubLoopUb = (__ubuf__ fp8_e8m0_t*)pScaleSubLoopTensor;
    __ubuf__ uint8_t* indexesUb = (__ubuf__ uint8_t*)vselrIndexesBuf.GetPhyAddr();
    __ubuf__ uint8_t* maskUb = (__ubuf__ uint8_t*)maskTensor.GetPhyAddr();

    ProcessVec1Hif4NoUpdateVF<T, T2, hasAtten, ubN>(x_exp, input_x_local_UB, exp_max, max, global_max, max_unshift,
                                                    global_unshift, maskUb, indexesUb, pScaleSubLoopUb, m, n, originN,
                                                    pScale, minValue, subLoop, c1v1Loop);
}

template <typename T, typename T2, bool hasAtten = false, uint16_t ubN = 128>
__aicore__ inline void ProcessVec1UpdateHif4(const uint64_t& dstTensor, const uint64_t& maxTensor,
                                             const uint64_t& globalMaxTensor, const uint64_t& maxUnshiftTensor,
                                             const uint64_t& globalMaxUnshiftTensor, const LocalTensor<T> srcTensor,
                                             const uint64_t& expMaxTensor, const LocalTensor<uint8_t>& vselrIndexesBuf,
                                             const uint32_t m, const uint32_t n, const uint32_t originN, const T pScale,
                                             const T minValue, int32_t subLoop, uint32_t c1v1Loop,
                                             const uint64_t& pScaleSubLoopTensor,
                                             const LocalTensor<uint8_t>& maskTensor = LocalTensor<uint8_t>())
{
    __ubuf__ fp8_e4m3fn_t* x_exp = (__ubuf__ fp8_e4m3fn_t*)dstTensor;
    __ubuf__ half* input_x_local_UB = (__ubuf__ half*)srcTensor.GetPhyAddr();
    __ubuf__ half* exp_max = (__ubuf__ half*)expMaxTensor;
    __ubuf__ half* max = (__ubuf__ half*)maxTensor;
    __ubuf__ half* global_max = (__ubuf__ half*)globalMaxTensor;
    __ubuf__ half* max_unshift = (__ubuf__ half*)maxUnshiftTensor;
    __ubuf__ half* global_unshift = (__ubuf__ half*)globalMaxUnshiftTensor;
    __ubuf__ fp8_e8m0_t* pScaleSubLoopUb = (__ubuf__ fp8_e8m0_t*)pScaleSubLoopTensor;
    __ubuf__ uint8_t* indexesUb = (__ubuf__ uint8_t*)vselrIndexesBuf.GetPhyAddr();
    __ubuf__ uint8_t* maskUb = (__ubuf__ uint8_t*)maskTensor.GetPhyAddr();

    ProcessVec1Hif4UpdateVF<T, T2, hasAtten, ubN>(x_exp, input_x_local_UB, exp_max, max, global_max, max_unshift,
                                                  global_unshift, maskUb, indexesUb, pScaleSubLoopUb, m, n, originN,
                                                  pScale, minValue, subLoop, c1v1Loop);
}

template <typename T, typename T2, bool isUpdate = false, bool hasAtten = false, uint16_t ubN = 128>
__aicore__ inline void ProcessVec1VfHif4(const uint64_t& dstTensor, const uint64_t& maxTensor,
                                         const uint64_t& globalMaxTensor, const uint64_t& maxUnshiftTensor,
                                         const uint64_t& globalMaxUnshiftTensor, const LocalTensor<T> srcTensor,
                                         const uint64_t& expMaxTensor, const LocalTensor<uint8_t> indexesTensor,
                                         const uint64_t& pScaleSubLoopTensor, const uint32_t m, const uint32_t n,
                                         const uint32_t originN, const T pScale, const T minValue, int32_t subLoop,
                                         uint32_t c1v1Loop,
                                         const LocalTensor<uint8_t>& maskTensor = LocalTensor<uint8_t>())
{
    if constexpr (!isUpdate) {
        ProcessVec1NoUpdateHif4<T, T2, hasAtten, ubN>(
            dstTensor, maxTensor, globalMaxTensor, maxUnshiftTensor, globalMaxUnshiftTensor, srcTensor, expMaxTensor,
            indexesTensor, m, n, originN, pScale, minValue, subLoop, c1v1Loop, pScaleSubLoopTensor, maskTensor);
    } else {
        ProcessVec1UpdateHif4<T, T2, hasAtten, ubN>(
            dstTensor, maxTensor, globalMaxTensor, maxUnshiftTensor, globalMaxUnshiftTensor, srcTensor, expMaxTensor,
            indexesTensor, m, n, originN, pScale, minValue, subLoop, c1v1Loop, pScaleSubLoopTensor, maskTensor);
    }
}

} // namespace FaVectorApi

#endif // MUL_SEL_SOFTMAXFLASHV2_CAST_NZ_HIF4_H_
