/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 */
/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
/*!
 * \file vf_softmax_dn_cast_nz_mxfp4.h
 * \brief
 */

#ifndef QFA_DIRECT_P_SOFTMAX_OP_KERNEL_ARCH35_VF_VF_SOFTMAX_DN_CAST_NZ_MXFP4_QS128_KVS256_H_
#define QFA_DIRECT_P_SOFTMAX_OP_KERNEL_ARCH35_VF_VF_SOFTMAX_DN_CAST_NZ_MXFP4_QS128_KVS256_H_
#include "kernel_tensor.h"
#include "vf_common_def.h"
namespace Mxfp4Api {
using AscendC::LocalTensor;
using namespace AscendC;
using namespace Reg;

#if CRA_PS_STATIC_PAIR_ENABLE && CRA_TILE_STREAM_ENABLE
// Explicit compile-time group instances; no unroll pragma or VF recursion.
// RegTensor/MaskReg references use the installed __simd_callee__ API convention.
template <uint16_t GroupIndex, typename T, typename T2, uint16_t S1Base>
__simd_callee__ inline void craSoftmaxPsStaticGroup(
    __ubuf__ T2* pDest, __ubuf__ T* s, __ubuf__ uint8_t* psDest, const T dScale, const T linearScale,
    RegTensor<half>& src_c0, RegTensor<half>& src_c1, RegTensor<half>& src_c2, RegTensor<half>& src_c3,
    RegTensor<half>& src_n0, RegTensor<half>& src_n1, RegTensor<half>& src_n2, RegTensor<half>& src_n3,
    RegTensor<half>& curr_group_max, RegTensor<half>& next_group_max, RegTensor<half>& fixedAdjusted,
    RegTensor<half>& psExponent, RegTensor<uint8_t>& idx_nd2nz, RegTensor<uint8_t>& psCarry, RegTensor<uint8_t>& psOdd,
    RegTensor<int4x2_t>& quant_0, RegTensor<int4x2_t>& quant_1, RegTensor<int4x2_t>& quant_2,
    RegTensor<int4x2_t>& quant_3, MaskReg& preg_all_16bit, MaskReg& preg_all_8bit, MaskReg& preg_vl128,
    MaskReg& preg_vl128_not)
{
    static_assert(GroupIndex < 8 && S1Base == 128, "Static PS groups require full256x128");
    constexpr uint16_t i = GroupIndex;
    constexpr uint16_t ROWS_PER_GROUP = 32;
    constexpr uint16_t ROW_SUB_LOOP = 4;
    constexpr uint16_t ITER_PER_GROUP = 8;

    MaskReg preg_valid_max = CreateMask<uint16_t, MaskPattern::ALL>();
    if constexpr (GroupIndex == 7) {
        MaskNot(preg_valid_max, preg_all_16bit, preg_all_16bit);
    }

    // 初始化下一个块最大值
    Duplicate(next_group_max, MIN_VALUE);

    // ========== 第一个内循环：处理偶数子块 j = 0,2,4,6 ==========
    for (uint16_t j = 0; j < ITER_PER_GROUP; j += 2) {
        uint16_t rowOffset_next = (i + 1) * ROWS_PER_GROUP + j * ROW_SUB_LOOP;
        LoadAlign(src_n0, s + (rowOffset_next * S1Base + 0 * S1Base) * 2);
        LoadAlign(src_n1, s + (rowOffset_next * S1Base + 1 * S1Base) * 2);
        LoadAlign(src_n2, s + (rowOffset_next * S1Base + 2 * S1Base) * 2);
        LoadAlign(src_n3, s + (rowOffset_next * S1Base + 3 * S1Base) * 2);
        Max(src_n0, src_n0, src_n1, preg_valid_max);
        Max(src_n2, src_n2, src_n3, preg_valid_max);
        Max(next_group_max, next_group_max, src_n0, preg_valid_max);
        Max(next_group_max, next_group_max, src_n2, preg_valid_max);

        // V9: b is included in the shared group subtraction term; keep INT4 encoding.
        uint16_t rowOffset_cur = i * ROWS_PER_GROUP + j * ROW_SUB_LOOP;
        LoadAlign(src_c0, s + (rowOffset_cur * S1Base + 0 * S1Base) * 2);
        LoadAlign(src_c1, s + (rowOffset_cur * S1Base + 1 * S1Base) * 2);
        LoadAlign(src_c2, s + (rowOffset_cur * S1Base + 2 * S1Base) * 2);
        LoadAlign(src_c3, s + (rowOffset_cur * S1Base + 3 * S1Base) * 2);

        // V9: S uses attention_scale*a; curr_group_max now contains a*(k*ln2)-b.
#if !CRA_FIXPIPE_AFFINE_ENABLE || CRA_FIXPIPE_SCALE_VECTOR_ENABLE
        Muls(src_c0, src_c0, linearScale, preg_all_16bit);
        Muls(src_c1, src_c1, linearScale, preg_all_16bit);
        Muls(src_c2, src_c2, linearScale, preg_all_16bit);
        Muls(src_c3, src_c3, linearScale, preg_all_16bit);
#endif

        Sub(src_c0, src_c0, curr_group_max, preg_all_16bit);
        Sub(src_c1, src_c1, curr_group_max, preg_all_16bit);
        Sub(src_c2, src_c2, curr_group_max, preg_all_16bit);
        Sub(src_c3, src_c3, curr_group_max, preg_all_16bit);

        // V8: INT4 SAT handles the upper limit 7; retain the explicit lower clamp.
        // Keep the existing SAT/RINT traits and InitSocState; do not add CTRL overrides.
#if !CRA_V20_ENABLE
        Maxs(src_c0, src_c0, ZERO_VALUE, preg_all_16bit);
        Maxs(src_c1, src_c1, ZERO_VALUE, preg_all_16bit);
        Maxs(src_c2, src_c2, ZERO_VALUE, preg_all_16bit);
        Maxs(src_c3, src_c3, ZERO_VALUE, preg_all_16bit);
#endif

        Cast<int4x2_t, T, castTraitInt4Zero>(quant_0, src_c0, preg_all_16bit);
        Cast<int4x2_t, T, castTraitInt4One>(quant_1, src_c1, preg_all_16bit);
        Cast<int4x2_t, T, castTraitInt4Two>(quant_2, src_c2, preg_all_16bit);
        Cast<int4x2_t, T, castTraitInt4Three>(quant_3, src_c3, preg_all_16bit);

        // 数据合并
        Or((RegTensor<uint8_t>&)quant_0, (RegTensor<uint8_t>&)quant_0, (RegTensor<uint8_t>&)quant_1, preg_all_8bit);
        Or((RegTensor<uint8_t>&)quant_2, (RegTensor<uint8_t>&)quant_2, (RegTensor<uint8_t>&)quant_3, preg_all_8bit);
        Or((RegTensor<uint8_t>&)quant_0, (RegTensor<uint8_t>&)quant_0, (RegTensor<uint8_t>&)quant_2, preg_all_8bit);
        Gather((RegTensor<uint8_t>&)quant_0, (RegTensor<uint8_t>&)quant_0, idx_nd2nz);

        // 写入内存（偶数块：无+128偏移）
        StoreAlign(((__ubuf__ uint8_t*&)pDest) + i * 2048 + j * 256, (RegTensor<uint8_t>&)quant_0,
                   preg_vl128 // 低128字节掩码
        );

        StoreAlign(((__ubuf__ uint8_t*&)pDest) + i * 2048 + j * 256 + 16256, (RegTensor<uint8_t>&)quant_0,
                   preg_vl128_not // 高128字节掩码
        );
    }

    // ========== 第二个内循环：处理奇数子块 j+1 = 1,3,5,7 ==========
    for (uint16_t j = 0; j < ITER_PER_GROUP; j += 2) {
        // 预计算：下一个块 (i+1) 最大值
        uint16_t rowOffset_next = (i + 1) * ROWS_PER_GROUP + (j + 1) * ROW_SUB_LOOP;
        LoadAlign(src_n0, s + (rowOffset_next * S1Base + 0 * S1Base) * 2);
        LoadAlign(src_n1, s + (rowOffset_next * S1Base + 1 * S1Base) * 2);
        LoadAlign(src_n2, s + (rowOffset_next * S1Base + 2 * S1Base) * 2);
        LoadAlign(src_n3, s + (rowOffset_next * S1Base + 3 * S1Base) * 2);

        Max(src_n0, src_n0, src_n1, preg_valid_max);
        Max(src_n2, src_n2, src_n3, preg_valid_max);
        Max(next_group_max, next_group_max, src_n0, preg_valid_max);
        Max(next_group_max, next_group_max, src_n2, preg_valid_max);

        //
        uint16_t rowOffset_cur = i * ROWS_PER_GROUP + (j + 1) * ROW_SUB_LOOP;
        LoadAlign(src_c0, s + (rowOffset_cur * S1Base + 0 * S1Base) * 2);
        LoadAlign(src_c1, s + (rowOffset_cur * S1Base + 1 * S1Base) * 2);
        LoadAlign(src_c2, s + (rowOffset_cur * S1Base + 2 * S1Base) * 2);
        LoadAlign(src_c3, s + (rowOffset_cur * S1Base + 3 * S1Base) * 2);

        // V9: S uses attention_scale*a; curr_group_max now contains a*(k*ln2)-b.
#if !CRA_FIXPIPE_AFFINE_ENABLE || CRA_FIXPIPE_SCALE_VECTOR_ENABLE
        Muls(src_c0, src_c0, linearScale, preg_all_16bit);
        Muls(src_c1, src_c1, linearScale, preg_all_16bit);
        Muls(src_c2, src_c2, linearScale, preg_all_16bit);
        Muls(src_c3, src_c3, linearScale, preg_all_16bit);
#endif

        Sub(src_c0, src_c0, curr_group_max, preg_all_16bit);
        Sub(src_c1, src_c1, curr_group_max, preg_all_16bit);
        Sub(src_c2, src_c2, curr_group_max, preg_all_16bit);
        Sub(src_c3, src_c3, curr_group_max, preg_all_16bit);

        // V8: INT4 SAT handles the upper limit 7; retain the explicit lower clamp.
        // Keep the existing SAT/RINT traits and InitSocState; do not add CTRL overrides.
#if !CRA_V20_ENABLE
        Maxs(src_c0, src_c0, ZERO_VALUE, preg_all_16bit);
        Maxs(src_c1, src_c1, ZERO_VALUE, preg_all_16bit);
        Maxs(src_c2, src_c2, ZERO_VALUE, preg_all_16bit);
        Maxs(src_c3, src_c3, ZERO_VALUE, preg_all_16bit);
#endif

        Cast<int4x2_t, T, castTraitInt4Zero>(quant_0, src_c0, preg_all_16bit);
        Cast<int4x2_t, T, castTraitInt4One>(quant_1, src_c1, preg_all_16bit);
        Cast<int4x2_t, T, castTraitInt4Two>(quant_2, src_c2, preg_all_16bit);
        Cast<int4x2_t, T, castTraitInt4Three>(quant_3, src_c3, preg_all_16bit);

        // 数据合并
        Or((RegTensor<uint8_t>&)quant_0, (RegTensor<uint8_t>&)quant_0, (RegTensor<uint8_t>&)quant_1, preg_all_8bit);
        Or((RegTensor<uint8_t>&)quant_2, (RegTensor<uint8_t>&)quant_2, (RegTensor<uint8_t>&)quant_3, preg_all_8bit);
        Or((RegTensor<uint8_t>&)quant_0, (RegTensor<uint8_t>&)quant_0, (RegTensor<uint8_t>&)quant_2, preg_all_8bit);
        Gather((RegTensor<uint8_t>&)quant_0, (RegTensor<uint8_t>&)quant_0, idx_nd2nz);

        // 奇数块：低128字节写入（基础地址 +128 偏移）
        StoreAlign(((__ubuf__ uint8_t*&)pDest) + i * 2048 + j * 256 + 128, (RegTensor<uint8_t>&)quant_0, preg_vl128);

        // 奇数块：高128字节写入（远端地址）
        StoreAlign(((__ubuf__ uint8_t*&)pDest) + i * 2048 + j * 256 + 16384, (RegTensor<uint8_t>&)quant_0,
                   preg_vl128_not);
    }

    // ====================== 全局/局部最大值更新 ======================

    // 下一块最大值归一化
    // V5: the next group uses the same integer maximum convention.
#if CRA_V20_ENABLE
    Muls(next_group_max, next_group_max, dScale, preg_valid_max);
    Truncate<T, RoundMode::CAST_CEIL>(next_group_max, next_group_max, preg_valid_max);
#else
    Muls(next_group_max, next_group_max, dScale, preg_valid_max);
    Muls(next_group_max, next_group_max, INV_LN2, preg_valid_max);
    Truncate<T, RoundMode::CAST_FLOOR>(next_group_max, next_group_max, preg_valid_max);
#endif

    Sub(psExponent, next_group_max, fixedAdjusted, preg_valid_max);
    if constexpr ((GroupIndex + 1) % 2 == 0) {
        Cast<uint8_t, T, castTraitZero>(psCarry, psExponent, preg_valid_max);
    } else {
        Cast<uint8_t, T, castTraitOne>(psOdd, psExponent, preg_valid_max);
        Or(psOdd, psCarry, psOdd, preg_all_8bit);
        StoreAlign<uint8_t, DataCopyMode::DATA_BLOCK_COPY>(psDest + (GroupIndex / 2) * 32, psOdd, 5, preg_all_8bit);
    }

#if CRA_V20_ENABLE
    Muls(curr_group_max, next_group_max, V19_2_GROUP_STEP, preg_valid_max);
    Adds(curr_group_max, curr_group_max, V19_2_CODE_OFFSET, preg_valid_max);
#else
    Muls(curr_group_max, next_group_max, LN2, preg_valid_max);
    // V7: multiply the P subtraction term by a only after integer k has been stored.
    Muls(curr_group_max, curr_group_max, LUT_A, preg_valid_max);
    // V9: fold b into this subtraction term only after saving the Pscale integer.
    Adds(curr_group_max, curr_group_max, static_cast<half>(-LUT_B), preg_valid_max);
#endif
}
#endif

template <bool clear_gmax, typename T, typename T2, bool hasAtten = false, uint16_t S2Base = 256, uint16_t S1Base = 128
#if CRA_TILE_STREAM_ENABLE
          ,
          bool updateGmax = true, bool fusePscale = false
#if CRA_PS_SEPARATE_VF_ENABLE
          ,
          bool storeRawK = false
#endif
#endif
#if CRA_TILE_READY_EXECUTOR_ENABLE
          ,
          bool tileReadyRawK = false
#endif
          >
__simd_vf__ inline void softmax_with_group_max_qs128_kvs256_vf(__ubuf__ T2* pDest, __ubuf__ T* s,
                                                               __ubuf__ T* local_group_max, __ubuf__ T* global_max,
                                                               __ubuf__ uint8_t* indexesUb, const T dScale,
                                                               const T linearScale
#if CRA_TILE_STREAM_ENABLE
                                                               ,
                                                               __ubuf__ uint8_t* psDest, __ubuf__ T* fixedGmax
#endif
)
{
    // ====================== 寄存器定义 ======================
    RegTensor<half> src_c0, src_c1, src_c2, src_c3;
    RegTensor<half> src_n0, src_n1, src_n2, src_n3;
    RegTensor<half> curr_group_max;
    RegTensor<half> next_group_max;
    RegTensor<half> group_gmax;
    RegTensor<half> zero_reg;
    RegTensor<uint8_t> idx_nd2nz;

    // 量化专用寄存器
    // V6: codes 0..7 have the same bits as positive E2M1 FP4; keep the existing byte layout.
    RegTensor<int4x2_t> quant_0, quant_1, quant_2, quant_3;

    // ====================== 分块常量 ======================
    const uint16_t ROWS_PER_GROUP = 32;
    const uint16_t GROUP_COUNT = S2Base / ROWS_PER_GROUP;
    const uint16_t ROW_SUB_LOOP = 4;
    const uint16_t ITER_PER_GROUP = ROWS_PER_GROUP / ROW_SUB_LOOP;
    uint32_t MID_VALID_CNT = S1Base * (GROUP_COUNT - 1);

    // ====================== 掩码定义 ======================
    MaskReg preg_all_16bit = CreateMask<uint16_t, MaskPattern::ALL>();
    MaskReg preg_all_8bit = CreateMask<uint8_t, MaskPattern::ALL>();
    MaskReg preg_vl128 = CreateMask<uint8_t, MaskPattern::VL128>();
    MaskReg preg_vl128_not;
    MaskNot(preg_vl128_not, preg_vl128, preg_all_8bit);

    MaskReg preg_invalid_max;

#if CRA_TILE_STREAM_ENABLE
    RegTensor<half> fixedAdjusted, psExponent;
    RegTensor<uint8_t> psCarry, psOdd;
    if constexpr (fusePscale) {
        LoadAlign(fixedAdjusted, fixedGmax);
        Adds(fixedAdjusted, fixedAdjusted, static_cast<half>(-125.0f + CRA_UNIFORM_SHIFT), preg_all_16bit);
    }
    if constexpr (updateGmax
#if CRA_TILE_READY_EXECUTOR_ENABLE
                  && !tileReadyRawK
#endif
    ) {
#elif CRA_TILE_READY_EXECUTOR_ENABLE
    if constexpr (!tileReadyRawK) {
#endif
        // ====================== 全局最大值初始化 ======================
        if constexpr (clear_gmax) {
            Duplicate(group_gmax, MIN_VALUE);
        } else {
            LoadAlign(group_gmax, global_max);
        }

#if CRA_TILE_STREAM_ENABLE || CRA_TILE_READY_EXECUTOR_ENABLE
    }
#endif
    LoadAlign(idx_nd2nz, indexesUb);

    // ====================== 预计算：第一个分组的最大值 ======================
    Duplicate(curr_group_max, MIN_VALUE);
    for (uint16_t iter = 0; iter < ITER_PER_GROUP; ++iter) {
        LoadAlign(src_c0, s + (iter * S1Base * ROW_SUB_LOOP + 0 * S1Base) * 2);
        LoadAlign(src_c1, s + (iter * S1Base * ROW_SUB_LOOP + 1 * S1Base) * 2);
        LoadAlign(src_c2, s + (iter * S1Base * ROW_SUB_LOOP + 2 * S1Base) * 2);
        LoadAlign(src_c3, s + (iter * S1Base * ROW_SUB_LOOP + 3 * S1Base) * 2);

        Max(src_c0, src_c0, src_c1, preg_all_16bit);
        Max(src_c2, src_c2, src_c3, preg_all_16bit);
        Max(curr_group_max, curr_group_max, src_c0, preg_all_16bit);
        Max(curr_group_max, curr_group_max, src_c2, preg_all_16bit);
    }

    Duplicate(zero_reg, ZERO_VALUE);
    // V5: save the original integer exponent k for Pscale and history rescale.
#if CRA_V20_ENABLE
    Muls(curr_group_max, curr_group_max, dScale, preg_all_16bit);
    Truncate<T, RoundMode::CAST_CEIL>(curr_group_max, curr_group_max, preg_all_16bit);
#else
        Muls(curr_group_max, curr_group_max, dScale, preg_all_16bit);
        Muls(curr_group_max, curr_group_max, INV_LN2, preg_all_16bit);
        Truncate<T, RoundMode::CAST_FLOOR>(curr_group_max, curr_group_max, preg_all_16bit);
#endif
#if CRA_TILE_STREAM_ENABLE
    if constexpr (updateGmax
#if CRA_TILE_READY_EXECUTOR_ENABLE
                  && !tileReadyRawK
#endif
    ) {
#elif CRA_TILE_READY_EXECUTOR_ENABLE
        if constexpr (!tileReadyRawK) {
#endif
        Max(group_gmax, group_gmax, curr_group_max, preg_all_16bit);
#if CRA_TILE_STREAM_ENABLE || CRA_TILE_READY_EXECUTOR_ENABLE
    }
#endif
#if CRA_TILE_STREAM_ENABLE
#if CRA_PS_SEPARATE_VF_ENABLE
    if constexpr (updateGmax || storeRawK
#if CRA_TILE_READY_EXECUTOR_ENABLE
                  || tileReadyRawK
#endif
    ) {
#else
    if constexpr (updateGmax
#if CRA_TILE_READY_EXECUTOR_ENABLE
                  || tileReadyRawK
#endif
    ) {
#endif
#endif
        StoreAlign<T, MicroAPI::StoreDist::DIST_NORM_B16>(local_group_max, curr_group_max, preg_all_16bit);
#if CRA_TILE_STREAM_ENABLE
    }
#endif
#if CRA_TILE_STREAM_ENABLE
    if constexpr (fusePscale) {
        Sub(psExponent, curr_group_max, fixedAdjusted, preg_all_16bit);
        Cast<uint8_t, T, castTraitZero>(psCarry, psExponent, preg_all_16bit);
    }
#endif
    // The linear input is u = S*dScale - k*ln(2); its target is 4*exp(u).
    // Do not also subtract (k-2)*ln(2), which would count the factor 4 twice.
#if CRA_V20_ENABLE
    Muls(curr_group_max, curr_group_max, V19_2_GROUP_STEP, preg_all_16bit);
    Adds(curr_group_max, curr_group_max, V19_2_CODE_OFFSET, preg_all_16bit);
#else
            Muls(curr_group_max, curr_group_max, LN2, preg_all_16bit);
            // V7: multiply the P subtraction term by a only after integer k has been stored.
            Muls(curr_group_max, curr_group_max, LUT_A, preg_all_16bit);
            // V9: fold b into this subtraction term only after saving the Pscale integer.
            Adds(curr_group_max, curr_group_max, static_cast<half>(-LUT_B), preg_all_16bit);
#endif

    // ====================== 核心：双块流水分组循环 ======================
#if CRA_PS_STATIC_PAIR_ENABLE && CRA_TILE_STREAM_ENABLE
    if constexpr (fusePscale && !updateGmax && S2Base == 256 && S1Base == 128) {
        craSoftmaxPsStaticGroup<0, T, T2, S1Base>(
            pDest, s, psDest, dScale, linearScale, src_c0, src_c1, src_c2, src_c3, src_n0, src_n1, src_n2, src_n3,
            curr_group_max, next_group_max, fixedAdjusted, psExponent, idx_nd2nz, psCarry, psOdd, quant_0, quant_1,
            quant_2, quant_3, preg_all_16bit, preg_all_8bit, preg_vl128, preg_vl128_not);
        craSoftmaxPsStaticGroup<1, T, T2, S1Base>(
            pDest, s, psDest, dScale, linearScale, src_c0, src_c1, src_c2, src_c3, src_n0, src_n1, src_n2, src_n3,
            curr_group_max, next_group_max, fixedAdjusted, psExponent, idx_nd2nz, psCarry, psOdd, quant_0, quant_1,
            quant_2, quant_3, preg_all_16bit, preg_all_8bit, preg_vl128, preg_vl128_not);
        craSoftmaxPsStaticGroup<2, T, T2, S1Base>(
            pDest, s, psDest, dScale, linearScale, src_c0, src_c1, src_c2, src_c3, src_n0, src_n1, src_n2, src_n3,
            curr_group_max, next_group_max, fixedAdjusted, psExponent, idx_nd2nz, psCarry, psOdd, quant_0, quant_1,
            quant_2, quant_3, preg_all_16bit, preg_all_8bit, preg_vl128, preg_vl128_not);
        craSoftmaxPsStaticGroup<3, T, T2, S1Base>(
            pDest, s, psDest, dScale, linearScale, src_c0, src_c1, src_c2, src_c3, src_n0, src_n1, src_n2, src_n3,
            curr_group_max, next_group_max, fixedAdjusted, psExponent, idx_nd2nz, psCarry, psOdd, quant_0, quant_1,
            quant_2, quant_3, preg_all_16bit, preg_all_8bit, preg_vl128, preg_vl128_not);
        craSoftmaxPsStaticGroup<4, T, T2, S1Base>(
            pDest, s, psDest, dScale, linearScale, src_c0, src_c1, src_c2, src_c3, src_n0, src_n1, src_n2, src_n3,
            curr_group_max, next_group_max, fixedAdjusted, psExponent, idx_nd2nz, psCarry, psOdd, quant_0, quant_1,
            quant_2, quant_3, preg_all_16bit, preg_all_8bit, preg_vl128, preg_vl128_not);
        craSoftmaxPsStaticGroup<5, T, T2, S1Base>(
            pDest, s, psDest, dScale, linearScale, src_c0, src_c1, src_c2, src_c3, src_n0, src_n1, src_n2, src_n3,
            curr_group_max, next_group_max, fixedAdjusted, psExponent, idx_nd2nz, psCarry, psOdd, quant_0, quant_1,
            quant_2, quant_3, preg_all_16bit, preg_all_8bit, preg_vl128, preg_vl128_not);
        craSoftmaxPsStaticGroup<6, T, T2, S1Base>(
            pDest, s, psDest, dScale, linearScale, src_c0, src_c1, src_c2, src_c3, src_n0, src_n1, src_n2, src_n3,
            curr_group_max, next_group_max, fixedAdjusted, psExponent, idx_nd2nz, psCarry, psOdd, quant_0, quant_1,
            quant_2, quant_3, preg_all_16bit, preg_all_8bit, preg_vl128, preg_vl128_not);
        craSoftmaxPsStaticGroup<7, T, T2, S1Base>(
            pDest, s, psDest, dScale, linearScale, src_c0, src_c1, src_c2, src_c3, src_n0, src_n1, src_n2, src_n3,
            curr_group_max, next_group_max, fixedAdjusted, psExponent, idx_nd2nz, psCarry, psOdd, quant_0, quant_1,
            quant_2, quant_3, preg_all_16bit, preg_all_8bit, preg_vl128, preg_vl128_not);
    } else
#endif
        for (uint16_t i = 0; i < GROUP_COUNT; i++) {
            MaskReg preg_valid_max = UpdateMask<half>(MID_VALID_CNT);
            MaskNot(preg_invalid_max, preg_valid_max, preg_all_16bit);

            // 初始化下一个块最大值
            Duplicate(next_group_max, MIN_VALUE);

            // ========== 第一个内循环：处理偶数子块 j = 0,2,4,6 ==========
            for (uint16_t j = 0; j < ITER_PER_GROUP; j += 2) {
                uint16_t rowOffset_next = (i + 1) * ROWS_PER_GROUP + j * ROW_SUB_LOOP;
                LoadAlign(src_n0, s + (rowOffset_next * S1Base + 0 * S1Base) * 2);
                LoadAlign(src_n1, s + (rowOffset_next * S1Base + 1 * S1Base) * 2);
                LoadAlign(src_n2, s + (rowOffset_next * S1Base + 2 * S1Base) * 2);
                LoadAlign(src_n3, s + (rowOffset_next * S1Base + 3 * S1Base) * 2);
                Max(src_n0, src_n0, src_n1, preg_valid_max);
                Max(src_n2, src_n2, src_n3, preg_valid_max);
                Max(next_group_max, next_group_max, src_n0, preg_valid_max);
                Max(next_group_max, next_group_max, src_n2, preg_valid_max);

                // V9: b is included in the shared group subtraction term; keep INT4 encoding.
                uint16_t rowOffset_cur = i * ROWS_PER_GROUP + j * ROW_SUB_LOOP;
                LoadAlign(src_c0, s + (rowOffset_cur * S1Base + 0 * S1Base) * 2);
                LoadAlign(src_c1, s + (rowOffset_cur * S1Base + 1 * S1Base) * 2);
                LoadAlign(src_c2, s + (rowOffset_cur * S1Base + 2 * S1Base) * 2);
                LoadAlign(src_c3, s + (rowOffset_cur * S1Base + 3 * S1Base) * 2);

                // V9: S uses attention_scale*a; curr_group_max now contains a*(k*ln2)-b.
#if !CRA_FIXPIPE_AFFINE_ENABLE || CRA_FIXPIPE_SCALE_VECTOR_ENABLE
                Muls(src_c0, src_c0, linearScale, preg_all_16bit);
                Muls(src_c1, src_c1, linearScale, preg_all_16bit);
                Muls(src_c2, src_c2, linearScale, preg_all_16bit);
                Muls(src_c3, src_c3, linearScale, preg_all_16bit);
#endif

                Sub(src_c0, src_c0, curr_group_max, preg_all_16bit);
                Sub(src_c1, src_c1, curr_group_max, preg_all_16bit);
                Sub(src_c2, src_c2, curr_group_max, preg_all_16bit);
                Sub(src_c3, src_c3, curr_group_max, preg_all_16bit);

                // V8: INT4 SAT handles the upper limit 7; retain the explicit lower clamp.
                // Keep the existing SAT/RINT traits and InitSocState; do not add CTRL overrides.
#if !CRA_V20_ENABLE
                Maxs(src_c0, src_c0, ZERO_VALUE, preg_all_16bit);
                Maxs(src_c1, src_c1, ZERO_VALUE, preg_all_16bit);
                Maxs(src_c2, src_c2, ZERO_VALUE, preg_all_16bit);
                Maxs(src_c3, src_c3, ZERO_VALUE, preg_all_16bit);
#endif

                Cast<int4x2_t, T, castTraitInt4Zero>(quant_0, src_c0, preg_all_16bit);
                Cast<int4x2_t, T, castTraitInt4One>(quant_1, src_c1, preg_all_16bit);
                Cast<int4x2_t, T, castTraitInt4Two>(quant_2, src_c2, preg_all_16bit);
                Cast<int4x2_t, T, castTraitInt4Three>(quant_3, src_c3, preg_all_16bit);

                // 数据合并
                Or((RegTensor<uint8_t>&)quant_0, (RegTensor<uint8_t>&)quant_0, (RegTensor<uint8_t>&)quant_1,
                   preg_all_8bit);
                Or((RegTensor<uint8_t>&)quant_2, (RegTensor<uint8_t>&)quant_2, (RegTensor<uint8_t>&)quant_3,
                   preg_all_8bit);
                Or((RegTensor<uint8_t>&)quant_0, (RegTensor<uint8_t>&)quant_0, (RegTensor<uint8_t>&)quant_2,
                   preg_all_8bit);
                Gather((RegTensor<uint8_t>&)quant_0, (RegTensor<uint8_t>&)quant_0, idx_nd2nz);

                // 写入内存（偶数块：无+128偏移）
                StoreAlign(((__ubuf__ uint8_t*&)pDest) + i * 2048 + j * 256, (RegTensor<uint8_t>&)quant_0,
                           preg_vl128 // 低128字节掩码
                );

                StoreAlign(((__ubuf__ uint8_t*&)pDest) + i * 2048 + j * 256 + 16256, (RegTensor<uint8_t>&)quant_0,
                           preg_vl128_not // 高128字节掩码
                );
            }

            // ========== 第二个内循环：处理奇数子块 j+1 = 1,3,5,7 ==========
            for (uint16_t j = 0; j < ITER_PER_GROUP; j += 2) {
                // 预计算：下一个块 (i+1) 最大值
                uint16_t rowOffset_next = (i + 1) * ROWS_PER_GROUP + (j + 1) * ROW_SUB_LOOP;
                LoadAlign(src_n0, s + (rowOffset_next * S1Base + 0 * S1Base) * 2);
                LoadAlign(src_n1, s + (rowOffset_next * S1Base + 1 * S1Base) * 2);
                LoadAlign(src_n2, s + (rowOffset_next * S1Base + 2 * S1Base) * 2);
                LoadAlign(src_n3, s + (rowOffset_next * S1Base + 3 * S1Base) * 2);

                Max(src_n0, src_n0, src_n1, preg_valid_max);
                Max(src_n2, src_n2, src_n3, preg_valid_max);
                Max(next_group_max, next_group_max, src_n0, preg_valid_max);
                Max(next_group_max, next_group_max, src_n2, preg_valid_max);

                //
                uint16_t rowOffset_cur = i * ROWS_PER_GROUP + (j + 1) * ROW_SUB_LOOP;
                LoadAlign(src_c0, s + (rowOffset_cur * S1Base + 0 * S1Base) * 2);
                LoadAlign(src_c1, s + (rowOffset_cur * S1Base + 1 * S1Base) * 2);
                LoadAlign(src_c2, s + (rowOffset_cur * S1Base + 2 * S1Base) * 2);
                LoadAlign(src_c3, s + (rowOffset_cur * S1Base + 3 * S1Base) * 2);

                // V9: S uses attention_scale*a; curr_group_max now contains a*(k*ln2)-b.
#if !CRA_FIXPIPE_AFFINE_ENABLE || CRA_FIXPIPE_SCALE_VECTOR_ENABLE
                Muls(src_c0, src_c0, linearScale, preg_all_16bit);
                Muls(src_c1, src_c1, linearScale, preg_all_16bit);
                Muls(src_c2, src_c2, linearScale, preg_all_16bit);
                Muls(src_c3, src_c3, linearScale, preg_all_16bit);
#endif

                Sub(src_c0, src_c0, curr_group_max, preg_all_16bit);
                Sub(src_c1, src_c1, curr_group_max, preg_all_16bit);
                Sub(src_c2, src_c2, curr_group_max, preg_all_16bit);
                Sub(src_c3, src_c3, curr_group_max, preg_all_16bit);

                // V8: INT4 SAT handles the upper limit 7; retain the explicit lower clamp.
                // Keep the existing SAT/RINT traits and InitSocState; do not add CTRL overrides.
#if !CRA_V20_ENABLE
                Maxs(src_c0, src_c0, ZERO_VALUE, preg_all_16bit);
                Maxs(src_c1, src_c1, ZERO_VALUE, preg_all_16bit);
                Maxs(src_c2, src_c2, ZERO_VALUE, preg_all_16bit);
                Maxs(src_c3, src_c3, ZERO_VALUE, preg_all_16bit);
#endif

                Cast<int4x2_t, T, castTraitInt4Zero>(quant_0, src_c0, preg_all_16bit);
                Cast<int4x2_t, T, castTraitInt4One>(quant_1, src_c1, preg_all_16bit);
                Cast<int4x2_t, T, castTraitInt4Two>(quant_2, src_c2, preg_all_16bit);
                Cast<int4x2_t, T, castTraitInt4Three>(quant_3, src_c3, preg_all_16bit);

                // 数据合并
                Or((RegTensor<uint8_t>&)quant_0, (RegTensor<uint8_t>&)quant_0, (RegTensor<uint8_t>&)quant_1,
                   preg_all_8bit);
                Or((RegTensor<uint8_t>&)quant_2, (RegTensor<uint8_t>&)quant_2, (RegTensor<uint8_t>&)quant_3,
                   preg_all_8bit);
                Or((RegTensor<uint8_t>&)quant_0, (RegTensor<uint8_t>&)quant_0, (RegTensor<uint8_t>&)quant_2,
                   preg_all_8bit);
                Gather((RegTensor<uint8_t>&)quant_0, (RegTensor<uint8_t>&)quant_0, idx_nd2nz);

                // 奇数块：低128字节写入（基础地址 +128 偏移）
                StoreAlign(((__ubuf__ uint8_t*&)pDest) + i * 2048 + j * 256 + 128, (RegTensor<uint8_t>&)quant_0,
                           preg_vl128);

                // 奇数块：高128字节写入（远端地址）
                StoreAlign(((__ubuf__ uint8_t*&)pDest) + i * 2048 + j * 256 + 16384, (RegTensor<uint8_t>&)quant_0,
                           preg_vl128_not);
            }

            // ====================== 全局/局部最大值更新 ======================
#if CRA_TILE_STREAM_ENABLE
            if constexpr (updateGmax
#if CRA_TILE_READY_EXECUTOR_ENABLE
                          && !tileReadyRawK
#endif
            ) {
#elif CRA_TILE_READY_EXECUTOR_ENABLE
                if constexpr (!tileReadyRawK) {
#endif
                StoreAlign<T, Reg::StoreDist::DIST_NORM_B16>(global_max, group_gmax, preg_invalid_max);
#if CRA_TILE_STREAM_ENABLE || CRA_TILE_READY_EXECUTOR_ENABLE
            }
#endif

            // 下一块最大值归一化
            // V5: the next group uses the same integer maximum convention.
#if CRA_V20_ENABLE
            Muls(next_group_max, next_group_max, dScale, preg_valid_max);
            Truncate<T, RoundMode::CAST_CEIL>(next_group_max, next_group_max, preg_valid_max);
#else
                    Muls(next_group_max, next_group_max, dScale, preg_valid_max);
                    Muls(next_group_max, next_group_max, INV_LN2, preg_valid_max);
                    Truncate<T, RoundMode::CAST_FLOOR>(next_group_max, next_group_max, preg_valid_max);
#endif
#if CRA_TILE_STREAM_ENABLE
            if constexpr (updateGmax
#if CRA_TILE_READY_EXECUTOR_ENABLE
                          && !tileReadyRawK
#endif
            ) {
#elif CRA_TILE_READY_EXECUTOR_ENABLE
                    if constexpr (!tileReadyRawK) {
#endif
                Max(group_gmax, group_gmax, next_group_max, preg_valid_max);
#if CRA_TILE_STREAM_ENABLE || CRA_TILE_READY_EXECUTOR_ENABLE
            }
#endif
#if CRA_TILE_STREAM_ENABLE
#if CRA_PS_SEPARATE_VF_ENABLE
            if constexpr (updateGmax || storeRawK
#if CRA_TILE_READY_EXECUTOR_ENABLE
                          || tileReadyRawK
#endif
            ) {
#else
            if constexpr (updateGmax
#if CRA_TILE_READY_EXECUTOR_ENABLE
                          || tileReadyRawK
#endif
            ) {
#endif
#endif
                StoreAlign<T, MicroAPI::StoreDist::DIST_NORM_B16>(local_group_max + ((i + 1) * S1Base), next_group_max,
                                                                  preg_valid_max);
#if CRA_TILE_STREAM_ENABLE
            }
#endif
#if CRA_TILE_STREAM_ENABLE
            if constexpr (fusePscale) {
                Sub(psExponent, next_group_max, fixedAdjusted, preg_valid_max);
                if ((i + 1) % 2 == 0) {
                    Cast<uint8_t, T, castTraitZero>(psCarry, psExponent, preg_valid_max);
                } else {
                    Cast<uint8_t, T, castTraitOne>(psOdd, psExponent, preg_valid_max);
                    Or(psOdd, psCarry, psOdd, preg_all_8bit);
                    StoreAlign<uint8_t, DataCopyMode::DATA_BLOCK_COPY>(psDest + (i / 2) * 32, psOdd, 5, preg_all_8bit);
                }
            }
#endif
#if CRA_V20_ENABLE
            Muls(curr_group_max, next_group_max, V19_2_GROUP_STEP, preg_valid_max);
            Adds(curr_group_max, curr_group_max, V19_2_CODE_OFFSET, preg_valid_max);
#else
                        Muls(curr_group_max, next_group_max, LN2, preg_valid_max);
                        // V7: multiply the P subtraction term by a only after integer k has been stored.
                        Muls(curr_group_max, curr_group_max, LUT_A, preg_valid_max);
                        // V9: fold b into this subtraction term only after saving the Pscale integer.
                        Adds(curr_group_max, curr_group_max, static_cast<half>(-LUT_B), preg_valid_max);
#endif
        }
}

template <bool clear_gmax, typename T, typename T2, bool hasAtten = false, uint16_t S2Base = 256, uint16_t S1Base = 128
#if CRA_TILE_STREAM_ENABLE
          ,
          bool updateGmax = true, bool fusePscale = false
#if CRA_PS_SEPARATE_VF_ENABLE
          ,
          bool storeRawK = false
#endif
#endif
#if CRA_TILE_READY_EXECUTOR_ENABLE
          ,
          bool tileReadyRawK = false
#endif
          >
__aicore__ inline void softmaxWithGroupMaxQs128Kvs256CallVF(
    const LocalTensor<T2>& dstTensor, const LocalTensor<T>& srcTensor, const LocalTensor<T>& local_group_max,
    const LocalTensor<T>& global_max, const LocalTensor<uint8_t>& indexesBuf, const T scale
#if CRA_TILE_STREAM_ENABLE
    ,
    const LocalTensor<uint8_t>& psTensor, const LocalTensor<T>& fixedGmaxTensor
#endif
)
{
    __ubuf__ T2* pDest = (__ubuf__ T2*)dstTensor.GetPhyAddr();
    __ubuf__ T* input_x_local_UB = (__ubuf__ T*)srcTensor.GetPhyAddr();
    __ubuf__ T* localGroupMax = (__ubuf__ T*)local_group_max.GetPhyAddr();
    __ubuf__ T* globalMax = (__ubuf__ T*)global_max.GetPhyAddr();
    __ubuf__ uint8_t* indexesUb = (__ubuf__ uint8_t*)indexesBuf.GetPhyAddr();
#if CRA_TILE_STREAM_ENABLE
    __ubuf__ uint8_t* psDst = (__ubuf__ uint8_t*)psTensor.GetPhyAddr();
    __ubuf__ T* fixedGmax = (__ubuf__ T*)fixedGmaxTensor.GetPhyAddr();
#endif

    // V7: compute once per VF call. Keep scale unchanged for group k and Pscale.
#if CRA_V20_ENABLE
#if CRA_FIXPIPE_AFFINE_ENABLE && !CRA_FIXPIPE_SCALE_VECTOR_ENABLE
    const T groupScale = scale; // cached half(1/alpha); S was already scaled by Fixpipe.
    const T linearScale = static_cast<T>(1);
#else
    const T linearScale = static_cast<T>(static_cast<float>(scale) * V19_2_LINEAR_A);
    const T groupScale = static_cast<T>(static_cast<float>(linearScale) * V19_2_INV_GROUP_STEP);
#endif
#else
#if CRA_FIXPIPE_AFFINE_ENABLE
                    const T groupScale = scale; // RNE h(d/ell) cached once by Vector InitTensors.
                    const T linearScale = static_cast<T>(1);
#else
                    const T linearScale = static_cast<T>(static_cast<float>(scale) * static_cast<float>(LUT_A));
#endif
#endif

    softmax_with_group_max_qs128_kvs256_vf<clear_gmax, T, T2, hasAtten, S2Base, S1Base
#if CRA_TILE_STREAM_ENABLE
                                           ,
                                           updateGmax, fusePscale
#if CRA_PS_SEPARATE_VF_ENABLE
                                           ,
                                           storeRawK
#endif
#endif
#if CRA_TILE_READY_EXECUTOR_ENABLE
                                           ,
                                           tileReadyRawK
#endif
                                           >(pDest, input_x_local_UB, localGroupMax, globalMax, indexesUb,
#if CRA_FIXPIPE_AFFINE_ENABLE || CRA_V20_ENABLE
                                             groupScale,
#else
                                                             scale,
#endif
                                             linearScale
#if CRA_TILE_STREAM_ENABLE
                                             ,
                                             psDst, fixedGmax
#endif
    );
}

} // namespace Mxfp4Api
#endif // QFA_DIRECT_P_SOFTMAX_OP_KERNEL_ARCH35_VF_VF_SOFTMAX_DN_CAST_NZ_MXFP4_QS128_KVS256_H_
