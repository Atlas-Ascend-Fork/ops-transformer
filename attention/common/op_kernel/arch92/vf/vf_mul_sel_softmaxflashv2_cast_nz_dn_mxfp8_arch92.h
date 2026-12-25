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
 * \file vf_mul_sel_softmaxflashv2_cast_nz_dn_mxfp8_arch92.h
 * \brief
 */

#ifndef VF_MUL_SEL_SOFTMAXFLASHV2_CAST_NZ_DN_MXFP8_ARCH92_H_
#define VF_MUL_SEL_SOFTMAXFLASHV2_CAST_NZ_DN_MXFP8_ARCH92_H_
#include "kernel_tensor.h"
namespace FaVectorApi {
using AscendC::LocalTensor;
using namespace AscendC;
using namespace MicroAPI;

// 64 行单寄存器布局下，一次 Cast 合并两路/四路输入（MERGING），省掉中间 Select 拼接。
constexpr static AscendC::Reg::CastTrait castTraitRintOneMerge = {
    AscendC::Reg::RegLayout::ONE,
    AscendC::Reg::SatMode::SAT,
    AscendC::Reg::MaskMergeMode::MERGING,
    AscendC::RoundMode::CAST_RINT,
};

constexpr static AscendC::Reg::CastTrait castTraitRintTwoMerge = {
    AscendC::Reg::RegLayout::TWO,
    AscendC::Reg::SatMode::SAT,
    AscendC::Reg::MaskMergeMode::MERGING,
    AscendC::RoundMode::CAST_RINT,
};

constexpr static AscendC::Reg::CastTrait castTraitRintThreeMerge = {
    AscendC::Reg::RegLayout::THREE,
    AscendC::Reg::SatMode::SAT,
    AscendC::Reg::MaskMergeMode::MERGING,
    AscendC::RoundMode::CAST_RINT,
};

template <typename T, typename T2, bool hasAtten = false, uint16_t ubN = 128, bool pipeline = false,
          uint32_t mFixed = 0>
__simd_vf__ inline void ProcessVec1DnNoUpdateMxfp8VF(__ubuf__ T2* x_exp, __ubuf__ float* input_x_local_UB,
                                                     __ubuf__ float* exp_max_fp32, __ubuf__ float* new_global_sum,
                                                     __ubuf__ float* new_global_max, __ubuf__ uint8_t* indexesUb,
                                                     __ubuf__ fp8_e8m0_t* pScaleSubLoop0, const uint32_t mRuntime,
                                                     const uint32_t n, const uint32_t originN, const T scale,
                                                     float deScaleQK, float pScale, const T minValue, float keepProb,
                                                     const float dScale, const uint32_t blockStride,
                                                     const uint32_t repeatStride, int32_t subLoop, int64_t maskLine)
{
    static_assert(mFixed == 0 || mFixed == 64, "pipeline schedule assumes m == 64");
    // pipeline 分支仅在 m == 64 时启用；固定为编译期常量后偏移量可常量折叠。
    const uint32_t m = (mFixed != 0) ? mFixed : mRuntime;
    RegTensor<float> vreg_x_sum_0;
    RegTensor<float> vreg_x_sum_4;

    RegTensor<float> vreg_x_exp_0;
    RegTensor<float> vreg_x_exp_1;
    RegTensor<float> vreg_x_exp_2;
    RegTensor<float> vreg_x_exp_3;
    RegTensor<float> vreg_x_exp_4;
    RegTensor<float> vreg_x_exp_5;
    RegTensor<float> vreg_x_exp_6;
    RegTensor<float> vreg_x_exp_7;

    RegTensor<float> vreg_x_f32_0;
    RegTensor<float> vreg_x_f32_1;
    RegTensor<float> vreg_x_f32_2;
    RegTensor<float> vreg_x_f32_3;
    RegTensor<float> vreg_x_f32_4;
    RegTensor<float> vreg_x_f32_5;
    RegTensor<float> vreg_x_f32_6;
    RegTensor<float> vreg_x_f32_7;
    RegTensor<float> vreg_x_max_f32_b;

    MaskReg preg_108;
    MaskReg preg_134;
    MaskReg preg_135;
    MaskReg preg_136;
    preg_108 = CreateMask<uint16_t, MaskPattern::ALL>();
    preg_134 = CreateMask<uint8_t, MaskPattern::ALL>();
    preg_135 = CreateMask<T, MaskPattern::ALL>();
    uint32_t sreg_92 = (uint32_t)128ULL;
    preg_136 = UpdateMask<uint16_t>(sreg_92);
    RegTensor<float> src0, src1, src2, src3;
    RegTensor<float> max0, max1, max2, max3;
    MaskReg preg_compare0, preg_compare1, preg_compare2, preg_compare3;
    MaskReg preg = AscendC::MicroAPI::CreateMask<T, AscendC::MicroAPI::MaskPattern::ALL>();
    RegTensor<float> vreg_min;
    RegTensor<float> vreg_p_scale;
    RegTensor<float> vreg_ln_p_scale;

    RegTensor<T2> vreg_x_exp_fp8_0, vreg_x_exp_f8_pack_0;
    RegTensor<T2> vreg_x_exp_fp8_1, vreg_x_exp_f8_pack_1;

    RegTensor<float> vreg_chunk0;
    RegTensor<float> vreg_thresh, vreg_thresh1, vreg_thresh2, vreg_thresh3;

    __ubuf__ T2* x_exp_1;
    if constexpr (IsSameType<T2, fp8_e5m2_t>::value || IsSameType<T2, fp8_e4m3fn_t>::value ||
                  IsSameType<T2, hifloat8_t>::value) {
        x_exp_1 = x_exp + 32;
    } else {
        x_exp_1 = x_exp + (ubN * 4);
    }

    __ubuf__ float* src_ub0 = input_x_local_UB;
    __ubuf__ float* src_ub1 = src_ub0 + m;
    __ubuf__ float* src_ub2 = src_ub0 + m * 2;
    __ubuf__ float* src_ub3 = src_ub0 + m * 3;

    Duplicate(max0, minValue);
    Duplicate(max1, minValue);
    Duplicate(max2, minValue);
    Duplicate(max3, minValue);
    Duplicate(vreg_min, minValue);
    Duplicate(vreg_p_scale, static_cast<float>(pScale));
    Ln(vreg_ln_p_scale, vreg_p_scale, preg_108);
    for (uint16_t i = originN; i < ubN; ++i) {
        StoreAlign<T, MicroAPI::StoreDist::DIST_NORM_B32>((__ubuf__ T*&)input_x_local_UB + i * m, vreg_min, preg_135);
    }
    mem_bar(VST_VLD);

    if constexpr (hasAtten) {
        // Compute the three mask segments in the VF: fully visible prefix
        // groups, partial boundary groups and fully masked suffix groups.
        const int32_t maskFirst = static_cast<int32_t>(maskLine);
        const int32_t maskEnd = maskFirst + 64;
        const uint32_t maskVisible = maskEnd > 0 ? static_cast<uint32_t>(maskEnd) : 0U;
        uint32_t maskFill = originN < maskVisible ? originN : maskVisible;
        if (maskFill > uint32_t(ubN)) {
            maskFill = uint32_t(ubN);
        }
        const uint32_t maskGroups32 = (maskFill + 3U) >> 2;
        const uint32_t maskFull = maskFirst >= 3 ? static_cast<uint32_t>(maskFirst + 1) >> 2 : 0U;
        const uint32_t maskPrefix32 = maskFull < maskGroups32 ? maskFull : maskGroups32;
        const int32_t maskRelative = maskFirst - static_cast<int32_t>(maskPrefix32 * 4U);
        const uint16_t maskPrefix = static_cast<uint16_t>(maskPrefix32);
        const uint16_t maskBoundary = static_cast<uint16_t>(maskGroups32 - maskPrefix32);
        const uint16_t maskSuffix = static_cast<uint16_t>(uint32_t(ubN / 4) - maskGroups32);
        Arange(vreg_chunk0, (float)maskRelative);
        Duplicate(vreg_thresh, 0.0f);

        // Prefix: every column in these groups is visible to all 64 rows.
        // Values stay unchanged, so only load and reduce into the running max.
        for (uint16_t iterPrefix = 0; iterPrefix < maskPrefix; ++iterPrefix) {
            LoadAlign(src0, src_ub0 + iterPrefix * m * 4);
            LoadAlign(src1, src_ub1 + iterPrefix * m * 4);
            LoadAlign(src2, src_ub2 + iterPrefix * m * 4);
            LoadAlign(src3, src_ub3 + iterPrefix * m * 4);
            Max(max0, max0, src0, preg_108);
            Max(max1, max1, src1, preg_108);
            Max(max2, max2, src2, preg_108);
            Max(max3, max3, src3, preg_108);
        }

        // Boundary: partially visible groups keep the full compare/select path.
        for (uint16_t iterBoundary = 0; iterBoundary < maskBoundary; ++iterBoundary) {
            const uint32_t boundaryOffset = (uint32_t(maskPrefix) + iterBoundary) * m * 4;
            LoadAlign(src0, src_ub0 + boundaryOffset);
            LoadAlign(src1, src_ub1 + boundaryOffset);
            LoadAlign(src2, src_ub2 + boundaryOffset);
            LoadAlign(src3, src_ub3 + boundaryOffset);

            Compare<T, CMPMODE::GE>(preg_compare0, vreg_chunk0, vreg_thresh, preg_135);
            Adds(vreg_thresh1, vreg_thresh, 1.0f, preg_135);
            Adds(vreg_thresh2, vreg_thresh, 2.0f, preg_135);
            Adds(vreg_thresh3, vreg_thresh, 3.0f, preg_135);
            Compare<T, CMPMODE::GE>(preg_compare1, vreg_chunk0, vreg_thresh1, preg_135);
            Compare<T, CMPMODE::GE>(preg_compare2, vreg_chunk0, vreg_thresh2, preg_135);
            Compare<T, CMPMODE::GE>(preg_compare3, vreg_chunk0, vreg_thresh3, preg_135);
            Adds(vreg_thresh, vreg_thresh, 4.0f, preg_135);

            Select(src0, src0, vreg_min, preg_compare0);
            Select(src1, src1, vreg_min, preg_compare1);
            Select(src2, src2, vreg_min, preg_compare2);
            Select(src3, src3, vreg_min, preg_compare3);
            StoreAlign<T, MicroAPI::StoreDist::DIST_NORM_B32>(src_ub0 + boundaryOffset, src0, preg_108);
            StoreAlign<T, MicroAPI::StoreDist::DIST_NORM_B32>(src_ub1 + boundaryOffset, src1, preg_108);
            StoreAlign<T, MicroAPI::StoreDist::DIST_NORM_B32>(src_ub2 + boundaryOffset, src2, preg_108);
            StoreAlign<T, MicroAPI::StoreDist::DIST_NORM_B32>(src_ub3 + boundaryOffset, src3, preg_108);
            Max(max0, max0, src0, preg_108);
            Max(max1, max1, src1, preg_108);
            Max(max2, max2, src2, preg_108);
            Max(max3, max3, src3, preg_108);
        }

        // Suffix: every column is masked for all rows, so write minValue
        // directly without loading the score values.
        for (uint16_t iterSuffix = 0; iterSuffix < maskSuffix; ++iterSuffix) {
            const uint32_t suffixOffset = (uint32_t(maskPrefix) + uint32_t(maskBoundary) + iterSuffix) * m * 4;
            StoreAlign<T, MicroAPI::StoreDist::DIST_NORM_B32>(src_ub0 + suffixOffset, vreg_min, preg_108);
            StoreAlign<T, MicroAPI::StoreDist::DIST_NORM_B32>(src_ub1 + suffixOffset, vreg_min, preg_108);
            StoreAlign<T, MicroAPI::StoreDist::DIST_NORM_B32>(src_ub2 + suffixOffset, vreg_min, preg_108);
            StoreAlign<T, MicroAPI::StoreDist::DIST_NORM_B32>(src_ub3 + suffixOffset, vreg_min, preg_108);
        }
    } else {
        for (uint16_t iter_m = 0; iter_m < uint16_t(ubN / 4); ++iter_m) {
            LoadAlign(src0, src_ub0 + iter_m * m * 4);
            LoadAlign(src1, src_ub1 + iter_m * m * 4);
            LoadAlign(src2, src_ub2 + iter_m * m * 4);
            LoadAlign(src3, src_ub3 + iter_m * m * 4);
            Max(max0, max0, src0, preg_108);
            Max(max1, max1, src1, preg_108);
            Max(max2, max2, src2, preg_108);
            Max(max3, max3, src3, preg_108);
        }
    }

    Max(max0, max0, max2, preg_108);
    Max(max1, max1, max3, preg_108);
    Max(max0, max0, max1, preg_108);

    Muls(max0, max0, dScale, preg_108);
    Muls(max0, max0, INV_LN2, preg_108);
    Truncate<T, RoundMode::CAST_CEIL>(max0, max0, preg_108);
    Muls(max0, max0, LN2, preg_108);
    Sub(max0, max0, vreg_ln_p_scale, preg_108);

    if (subLoop == 1) {
        LoadAlign(vreg_x_max_f32_b, new_global_max);
        Max(max0, max0, vreg_x_max_f32_b, preg_108);
        FusedExpSub(vreg_x_max_f32_b, vreg_x_max_f32_b, max0, preg_134);
    }

    StoreAlign<T, MicroAPI::StoreDist::DIST_NORM_B16>((__ubuf__ T*&)new_global_max, max0, preg_108);

    Duplicate<T, MicroAPI::MaskMergeMode::ZEROING, T>(vreg_x_sum_0, 0, preg_134);
    Duplicate<T, MicroAPI::MaskMergeMode::ZEROING, T>(vreg_x_sum_4, 0, preg_134);
    RegTensor<uint8_t> idx_nd2nz;
    LoadAlign(idx_nd2nz, indexesUb);
    constexpr uint16_t loopNum = ubN / 8; // 一个寄存器 64 个元素，每轮处理 8 个元素

    if constexpr (hasAtten == true) {
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    }
    // Interleave score loading/scaling with exponent, conversion and writeback.
    if constexpr (pipeline && ubN == 128) {
        constexpr uint16_t kMainBlocks = loopNum - 2; // prologue/epilogue 各覆盖 2 块
        constexpr uint16_t kLastBlock = loopNum - 1;
        // Prime score loads and scaling for the first iteration.
        LoadAlign(vreg_x_f32_0, input_x_local_UB + 0 * m * 2);
        LoadAlign(vreg_x_f32_1, input_x_local_UB + ubN * m / 4 + 0 * m * 2);
        LoadAlign(vreg_x_f32_2, input_x_local_UB + ubN * m / 2 + 0 * m * 2);
        LoadAlign(vreg_x_f32_3, input_x_local_UB + ubN * m / 2 + ubN * m / 4 + 0 * m * 2);
        Muls(vreg_x_f32_0, vreg_x_f32_0, dScale, preg_108);
        LoadAlign(vreg_x_f32_4, input_x_local_UB + 0 * m * 2 + 64);
        Muls(vreg_x_f32_1, vreg_x_f32_1, dScale, preg_108);
        LoadAlign(vreg_x_f32_5, input_x_local_UB + ubN * m / 4 + 0 * m * 2 + 64);
        Muls(vreg_x_f32_2, vreg_x_f32_2, dScale, preg_108);
        FusedExpSub(vreg_x_exp_0, vreg_x_f32_0, max0, preg_134);
        LoadAlign(vreg_x_f32_6, input_x_local_UB + ubN * m / 2 + 0 * m * 2 + 64);
        Muls(vreg_x_f32_3, vreg_x_f32_3, dScale, preg_108);
        FusedExpSub(vreg_x_exp_1, vreg_x_f32_1, max0, preg_134);
        LoadAlign(vreg_x_f32_7, input_x_local_UB + ubN * m / 2 + ubN * m / 4 + 0 * m * 2 + 64);
        Muls(vreg_x_f32_4, vreg_x_f32_4, dScale, preg_108);
        FusedExpSub(vreg_x_exp_2, vreg_x_f32_2, max0, preg_134);
        LoadAlign(vreg_x_f32_0, input_x_local_UB + 1 * m * 2);
        Muls(vreg_x_f32_5, vreg_x_f32_5, dScale, preg_108);
        FusedExpSub(vreg_x_exp_3, vreg_x_f32_3, max0, preg_134);
        LoadAlign(vreg_x_f32_1, input_x_local_UB + ubN * m / 4 + 1 * m * 2);
        Muls(vreg_x_f32_6, vreg_x_f32_6, dScale, preg_108);
        FusedExpSub(vreg_x_exp_4, vreg_x_f32_4, max0, preg_134);
        LoadAlign(vreg_x_f32_2, input_x_local_UB + ubN * m / 2 + 1 * m * 2);
        Muls(vreg_x_f32_7, vreg_x_f32_7, dScale, preg_108);

        // Keep 8 columns in each loop iteration.
        for (uint16_t block = 0; block < kMainBlocks; ++block) {
            FusedExpSub(vreg_x_exp_5, vreg_x_f32_5, max0, preg_134);
            Add(vreg_x_sum_0, vreg_x_exp_0, vreg_x_sum_0, preg_134);
            Cast<T2, T, castTraitRintZero>(vreg_x_exp_fp8_0, vreg_x_exp_0, preg_135);
            LoadAlign(vreg_x_f32_3, input_x_local_UB + ubN * m / 2 + ubN * m / 4 + (block + 1) * m * 2);
            Muls(vreg_x_f32_0, vreg_x_f32_0, dScale, preg_108);
            FusedExpSub(vreg_x_exp_6, vreg_x_f32_6, max0, preg_134);
            Add(vreg_x_sum_0, vreg_x_exp_1, vreg_x_sum_0, preg_134);
            Cast<T2, T, castTraitRintOneMerge>((RegTensor<T2>&)vreg_x_exp_fp8_0, vreg_x_exp_1, preg_135);
            LoadAlign(vreg_x_f32_4, input_x_local_UB + (block + 1) * m * 2 + 64);
            Muls(vreg_x_f32_1, vreg_x_f32_1, dScale, preg_108);
            FusedExpSub(vreg_x_exp_7, vreg_x_f32_7, max0, preg_134);
            Add(vreg_x_sum_0, vreg_x_exp_2, vreg_x_sum_0, preg_134);
            Cast<T2, T, castTraitRintTwoMerge>((RegTensor<T2>&)vreg_x_exp_fp8_0, vreg_x_exp_2, preg_135);
            LoadAlign(vreg_x_f32_5, input_x_local_UB + ubN * m / 4 + (block + 1) * m * 2 + 64);
            Muls(vreg_x_f32_2, vreg_x_f32_2, dScale, preg_108);
            FusedExpSub(vreg_x_exp_0, vreg_x_f32_0, max0, preg_134);
            Add(vreg_x_sum_0, vreg_x_exp_3, vreg_x_sum_0, preg_134);
            Cast<T2, T, castTraitRintThreeMerge>((RegTensor<T2>&)vreg_x_exp_fp8_0, vreg_x_exp_3, preg_135);
            Gather(vreg_x_exp_f8_pack_0, vreg_x_exp_fp8_0, idx_nd2nz);
            StoreAlign<T2, MicroAPI::DataCopyMode::DATA_BLOCK_COPY, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                ((__ubuf__ T2*&)x_exp), vreg_x_exp_f8_pack_0, blockStride, repeatStride, preg_134);
            LoadAlign(vreg_x_f32_6, input_x_local_UB + ubN * m / 2 + (block + 1) * m * 2 + 64);
            Muls(vreg_x_f32_3, vreg_x_f32_3, dScale, preg_108);
            FusedExpSub(vreg_x_exp_1, vreg_x_f32_1, max0, preg_134);
            Add(vreg_x_sum_4, vreg_x_exp_4, vreg_x_sum_4, preg_134);
            Cast<T2, T, castTraitRintZero>(vreg_x_exp_fp8_1, vreg_x_exp_4, preg_135);
            LoadAlign(vreg_x_f32_7, input_x_local_UB + ubN * m / 2 + ubN * m / 4 + (block + 1) * m * 2 + 64);
            Muls(vreg_x_f32_4, vreg_x_f32_4, dScale, preg_108);
            FusedExpSub(vreg_x_exp_2, vreg_x_f32_2, max0, preg_134);
            Add(vreg_x_sum_4, vreg_x_exp_5, vreg_x_sum_4, preg_134);
            Cast<T2, T, castTraitRintOneMerge>((RegTensor<T2>&)vreg_x_exp_fp8_1, vreg_x_exp_5, preg_135);
            LoadAlign(vreg_x_f32_0, input_x_local_UB + (block + 2) * m * 2);
            Muls(vreg_x_f32_5, vreg_x_f32_5, dScale, preg_108);
            FusedExpSub(vreg_x_exp_3, vreg_x_f32_3, max0, preg_134);
            Add(vreg_x_sum_4, vreg_x_exp_6, vreg_x_sum_4, preg_134);
            Cast<T2, T, castTraitRintTwoMerge>((RegTensor<T2>&)vreg_x_exp_fp8_1, vreg_x_exp_6, preg_135);
            LoadAlign(vreg_x_f32_1, input_x_local_UB + ubN * m / 4 + (block + 2) * m * 2);
            Muls(vreg_x_f32_6, vreg_x_f32_6, dScale, preg_108);
            FusedExpSub(vreg_x_exp_4, vreg_x_f32_4, max0, preg_134);
            Add(vreg_x_sum_4, vreg_x_exp_7, vreg_x_sum_4, preg_134);
            Cast<T2, T, castTraitRintThreeMerge>((RegTensor<T2>&)vreg_x_exp_fp8_1, vreg_x_exp_7, preg_135);
            Gather(vreg_x_exp_f8_pack_1, vreg_x_exp_fp8_1, idx_nd2nz);
            StoreAlign<T2, MicroAPI::DataCopyMode::DATA_BLOCK_COPY, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                ((__ubuf__ T2*&)x_exp_1), vreg_x_exp_f8_pack_1, blockStride, repeatStride, preg_134);
            LoadAlign(vreg_x_f32_2, input_x_local_UB + ubN * m / 2 + (block + 2) * m * 2);
            Muls(vreg_x_f32_7, vreg_x_f32_7, dScale, preg_108);
        }

        // Drain the scheduled operations and complete the NZ stores.
        FusedExpSub(vreg_x_exp_5, vreg_x_f32_5, max0, preg_134);
        Add(vreg_x_sum_0, vreg_x_exp_0, vreg_x_sum_0, preg_134);
        Cast<T2, T, castTraitRintZero>(vreg_x_exp_fp8_0, vreg_x_exp_0, preg_135);
        LoadAlign(vreg_x_f32_3, input_x_local_UB + ubN * m / 2 + ubN * m / 4 + kLastBlock * m * 2);
        Muls(vreg_x_f32_0, vreg_x_f32_0, dScale, preg_108);
        FusedExpSub(vreg_x_exp_6, vreg_x_f32_6, max0, preg_134);
        Add(vreg_x_sum_0, vreg_x_exp_1, vreg_x_sum_0, preg_134);
        Cast<T2, T, castTraitRintOneMerge>((RegTensor<T2>&)vreg_x_exp_fp8_0, vreg_x_exp_1, preg_135);
        LoadAlign(vreg_x_f32_4, input_x_local_UB + kLastBlock * m * 2 + 64);
        Muls(vreg_x_f32_1, vreg_x_f32_1, dScale, preg_108);
        FusedExpSub(vreg_x_exp_7, vreg_x_f32_7, max0, preg_134);
        Add(vreg_x_sum_0, vreg_x_exp_2, vreg_x_sum_0, preg_134);
        Cast<T2, T, castTraitRintTwoMerge>((RegTensor<T2>&)vreg_x_exp_fp8_0, vreg_x_exp_2, preg_135);
        LoadAlign(vreg_x_f32_5, input_x_local_UB + ubN * m / 4 + kLastBlock * m * 2 + 64);
        Muls(vreg_x_f32_2, vreg_x_f32_2, dScale, preg_108);
        FusedExpSub(vreg_x_exp_0, vreg_x_f32_0, max0, preg_134);
        Add(vreg_x_sum_0, vreg_x_exp_3, vreg_x_sum_0, preg_134);
        Cast<T2, T, castTraitRintThreeMerge>((RegTensor<T2>&)vreg_x_exp_fp8_0, vreg_x_exp_3, preg_135);
        Gather(vreg_x_exp_f8_pack_0, vreg_x_exp_fp8_0, idx_nd2nz);
        StoreAlign<T2, MicroAPI::DataCopyMode::DATA_BLOCK_COPY, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
            ((__ubuf__ T2*&)x_exp), vreg_x_exp_f8_pack_0, blockStride, repeatStride, preg_134);
        LoadAlign(vreg_x_f32_6, input_x_local_UB + ubN * m / 2 + kLastBlock * m * 2 + 64);
        Muls(vreg_x_f32_3, vreg_x_f32_3, dScale, preg_108);
        FusedExpSub(vreg_x_exp_1, vreg_x_f32_1, max0, preg_134);
        Add(vreg_x_sum_4, vreg_x_exp_4, vreg_x_sum_4, preg_134);
        Cast<T2, T, castTraitRintZero>(vreg_x_exp_fp8_1, vreg_x_exp_4, preg_135);
        LoadAlign(vreg_x_f32_7, input_x_local_UB + ubN * m / 2 + ubN * m / 4 + kLastBlock * m * 2 + 64);
        Muls(vreg_x_f32_4, vreg_x_f32_4, dScale, preg_108);
        FusedExpSub(vreg_x_exp_2, vreg_x_f32_2, max0, preg_134);
        Add(vreg_x_sum_4, vreg_x_exp_5, vreg_x_sum_4, preg_134);
        Cast<T2, T, castTraitRintOneMerge>((RegTensor<T2>&)vreg_x_exp_fp8_1, vreg_x_exp_5, preg_135);
        Muls(vreg_x_f32_5, vreg_x_f32_5, dScale, preg_108);
        FusedExpSub(vreg_x_exp_3, vreg_x_f32_3, max0, preg_134);
        Add(vreg_x_sum_4, vreg_x_exp_6, vreg_x_sum_4, preg_134);
        Cast<T2, T, castTraitRintTwoMerge>((RegTensor<T2>&)vreg_x_exp_fp8_1, vreg_x_exp_6, preg_135);
        Muls(vreg_x_f32_6, vreg_x_f32_6, dScale, preg_108);
        FusedExpSub(vreg_x_exp_4, vreg_x_f32_4, max0, preg_134);
        Add(vreg_x_sum_4, vreg_x_exp_7, vreg_x_sum_4, preg_134);
        Cast<T2, T, castTraitRintThreeMerge>((RegTensor<T2>&)vreg_x_exp_fp8_1, vreg_x_exp_7, preg_135);
        Gather(vreg_x_exp_f8_pack_1, vreg_x_exp_fp8_1, idx_nd2nz);
        StoreAlign<T2, MicroAPI::DataCopyMode::DATA_BLOCK_COPY, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
            ((__ubuf__ T2*&)x_exp_1), vreg_x_exp_f8_pack_1, blockStride, repeatStride, preg_134);
        Muls(vreg_x_f32_7, vreg_x_f32_7, dScale, preg_108);
        FusedExpSub(vreg_x_exp_5, vreg_x_f32_5, max0, preg_134);
        Add(vreg_x_sum_0, vreg_x_exp_0, vreg_x_sum_0, preg_134);
        Cast<T2, T, castTraitRintZero>(vreg_x_exp_fp8_0, vreg_x_exp_0, preg_135);
        FusedExpSub(vreg_x_exp_6, vreg_x_f32_6, max0, preg_134);
        Add(vreg_x_sum_0, vreg_x_exp_1, vreg_x_sum_0, preg_134);
        Cast<T2, T, castTraitRintOneMerge>((RegTensor<T2>&)vreg_x_exp_fp8_0, vreg_x_exp_1, preg_135);
        FusedExpSub(vreg_x_exp_7, vreg_x_f32_7, max0, preg_134);
        Add(vreg_x_sum_0, vreg_x_exp_2, vreg_x_sum_0, preg_134);
        Cast<T2, T, castTraitRintTwoMerge>((RegTensor<T2>&)vreg_x_exp_fp8_0, vreg_x_exp_2, preg_135);
        Add(vreg_x_sum_0, vreg_x_exp_3, vreg_x_sum_0, preg_134);
        Cast<T2, T, castTraitRintThreeMerge>((RegTensor<T2>&)vreg_x_exp_fp8_0, vreg_x_exp_3, preg_135);
        Gather(vreg_x_exp_f8_pack_0, vreg_x_exp_fp8_0, idx_nd2nz);
        StoreAlign<T2, MicroAPI::DataCopyMode::DATA_BLOCK_COPY, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
            ((__ubuf__ T2*&)x_exp), vreg_x_exp_f8_pack_0, blockStride, repeatStride, preg_134);
        Add(vreg_x_sum_4, vreg_x_exp_4, vreg_x_sum_4, preg_134);
        Cast<T2, T, castTraitRintZero>(vreg_x_exp_fp8_1, vreg_x_exp_4, preg_135);
        Add(vreg_x_sum_4, vreg_x_exp_5, vreg_x_sum_4, preg_134);
        Cast<T2, T, castTraitRintOneMerge>((RegTensor<T2>&)vreg_x_exp_fp8_1, vreg_x_exp_5, preg_135);
        Add(vreg_x_sum_4, vreg_x_exp_6, vreg_x_sum_4, preg_134);
        Cast<T2, T, castTraitRintTwoMerge>((RegTensor<T2>&)vreg_x_exp_fp8_1, vreg_x_exp_6, preg_135);
        Add(vreg_x_sum_4, vreg_x_exp_7, vreg_x_sum_4, preg_134);
        Cast<T2, T, castTraitRintThreeMerge>((RegTensor<T2>&)vreg_x_exp_fp8_1, vreg_x_exp_7, preg_135);
        Gather(vreg_x_exp_f8_pack_1, vreg_x_exp_fp8_1, idx_nd2nz);
        StoreAlign<T2, MicroAPI::DataCopyMode::DATA_BLOCK_COPY, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
            ((__ubuf__ T2*&)x_exp_1), vreg_x_exp_f8_pack_1, blockStride, repeatStride, preg_134);
    } else if constexpr (pipeline && ubN == 256) {
        constexpr uint16_t kMainBlocks = loopNum - 2; // prologue/epilogue 各覆盖 2 块
        constexpr uint16_t kLastBlock = loopNum - 1;
        // 8 columns per iteration. Relative to exponent j, load j+7 and scale j+4.
        // Pack j-6 and accumulate j-7 before reusing the eight registers.
        // The prologue and epilogue cover the remaining columns.
        LoadAlign(vreg_x_f32_0, input_x_local_UB + 0 * m * 2);
        LoadAlign(vreg_x_f32_1, input_x_local_UB + ubN * m / 4 + 0 * m * 2);
        LoadAlign(vreg_x_f32_2, input_x_local_UB + ubN * m / 2 + 0 * m * 2);
        LoadAlign(vreg_x_f32_3, input_x_local_UB + ubN * m / 2 + ubN * m / 4 + 0 * m * 2);
        Muls(vreg_x_f32_0, vreg_x_f32_0, dScale, preg_108);
        LoadAlign(vreg_x_f32_4, input_x_local_UB + 0 * m * 2 + 64);
        Muls(vreg_x_f32_1, vreg_x_f32_1, dScale, preg_108);
        LoadAlign(vreg_x_f32_5, input_x_local_UB + ubN * m / 4 + 0 * m * 2 + 64);
        Muls(vreg_x_f32_2, vreg_x_f32_2, dScale, preg_108);
        LoadAlign(vreg_x_f32_6, input_x_local_UB + ubN * m / 2 + 0 * m * 2 + 64);
        Muls(vreg_x_f32_3, vreg_x_f32_3, dScale, preg_108);
        LoadAlign(vreg_x_f32_7, input_x_local_UB + ubN * m / 2 + ubN * m / 4 + 0 * m * 2 + 64);
        FusedExpSub(vreg_x_exp_0, vreg_x_f32_0, max0, preg_134);
        Muls(vreg_x_f32_4, vreg_x_f32_4, dScale, preg_108);
        LoadAlign(vreg_x_f32_0, input_x_local_UB + 1 * m * 2);
        FusedExpSub(vreg_x_exp_1, vreg_x_f32_1, max0, preg_134);
        Muls(vreg_x_f32_5, vreg_x_f32_5, dScale, preg_108);
        LoadAlign(vreg_x_f32_1, input_x_local_UB + ubN * m / 4 + 1 * m * 2);
        FusedExpSub(vreg_x_exp_2, vreg_x_f32_2, max0, preg_134);
        Muls(vreg_x_f32_6, vreg_x_f32_6, dScale, preg_108);
        LoadAlign(vreg_x_f32_2, input_x_local_UB + ubN * m / 2 + 1 * m * 2);
        FusedExpSub(vreg_x_exp_3, vreg_x_f32_3, max0, preg_134);
        Muls(vreg_x_f32_7, vreg_x_f32_7, dScale, preg_108);
        LoadAlign(vreg_x_f32_3, input_x_local_UB + ubN * m / 2 + ubN * m / 4 + 1 * m * 2);
        FusedExpSub(vreg_x_exp_4, vreg_x_f32_4, max0, preg_134);
        Muls(vreg_x_f32_0, vreg_x_f32_0, dScale, preg_108);
        LoadAlign(vreg_x_f32_4, input_x_local_UB + 1 * m * 2 + 64);
        FusedExpSub(vreg_x_exp_5, vreg_x_f32_5, max0, preg_134);
        Muls(vreg_x_f32_1, vreg_x_f32_1, dScale, preg_108);
        Cast<T2, T, castTraitRintZero>(vreg_x_exp_fp8_0, vreg_x_exp_0, preg_135);
        LoadAlign(vreg_x_f32_5, input_x_local_UB + ubN * m / 4 + 1 * m * 2 + 64);
        FusedExpSub(vreg_x_exp_6, vreg_x_f32_6, max0, preg_134);
        Muls(vreg_x_f32_2, vreg_x_f32_2, dScale, preg_108);
        for (uint16_t block = 0; block < kMainBlocks; ++block) {
            Cast<T2, T, castTraitRintOneMerge>((RegTensor<T2>&)vreg_x_exp_fp8_0, vreg_x_exp_1, preg_135);
            Add(vreg_x_sum_0, vreg_x_exp_0, vreg_x_sum_0, preg_134);
            LoadAlign(vreg_x_f32_6, input_x_local_UB + ubN * m / 2 + (block + 1) * m * 2 + 64);
            FusedExpSub(vreg_x_exp_7, vreg_x_f32_7, max0, preg_134);
            Muls(vreg_x_f32_3, vreg_x_f32_3, dScale, preg_108);
            Cast<T2, T, castTraitRintTwoMerge>((RegTensor<T2>&)vreg_x_exp_fp8_0, vreg_x_exp_2, preg_135);
            Add(vreg_x_sum_0, vreg_x_exp_1, vreg_x_sum_0, preg_134);
            LoadAlign(vreg_x_f32_7, input_x_local_UB + ubN * m / 2 + ubN * m / 4 + (block + 1) * m * 2 + 64);
            FusedExpSub(vreg_x_exp_0, vreg_x_f32_0, max0, preg_134);
            Muls(vreg_x_f32_4, vreg_x_f32_4, dScale, preg_108);
            Cast<T2, T, castTraitRintThreeMerge>((RegTensor<T2>&)vreg_x_exp_fp8_0, vreg_x_exp_3, preg_135);
            Gather(vreg_x_exp_f8_pack_0, vreg_x_exp_fp8_0, idx_nd2nz);
            StoreAlign<T2, MicroAPI::DataCopyMode::DATA_BLOCK_COPY, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                ((__ubuf__ T2*&)x_exp), vreg_x_exp_f8_pack_0, blockStride, repeatStride, preg_134);
            Add(vreg_x_sum_0, vreg_x_exp_2, vreg_x_sum_0, preg_134);
            LoadAlign(vreg_x_f32_0, input_x_local_UB + (block + 2) * m * 2);
            FusedExpSub(vreg_x_exp_1, vreg_x_f32_1, max0, preg_134);
            Muls(vreg_x_f32_5, vreg_x_f32_5, dScale, preg_108);
            Cast<T2, T, castTraitRintZero>(vreg_x_exp_fp8_1, vreg_x_exp_4, preg_135);
            Add(vreg_x_sum_0, vreg_x_exp_3, vreg_x_sum_0, preg_134);
            LoadAlign(vreg_x_f32_1, input_x_local_UB + ubN * m / 4 + (block + 2) * m * 2);
            FusedExpSub(vreg_x_exp_2, vreg_x_f32_2, max0, preg_134);
            Muls(vreg_x_f32_6, vreg_x_f32_6, dScale, preg_108);
            Cast<T2, T, castTraitRintOneMerge>((RegTensor<T2>&)vreg_x_exp_fp8_1, vreg_x_exp_5, preg_135);
            Add(vreg_x_sum_4, vreg_x_exp_4, vreg_x_sum_4, preg_134);
            LoadAlign(vreg_x_f32_2, input_x_local_UB + ubN * m / 2 + (block + 2) * m * 2);
            FusedExpSub(vreg_x_exp_3, vreg_x_f32_3, max0, preg_134);
            Muls(vreg_x_f32_7, vreg_x_f32_7, dScale, preg_108);
            Cast<T2, T, castTraitRintTwoMerge>((RegTensor<T2>&)vreg_x_exp_fp8_1, vreg_x_exp_6, preg_135);
            Add(vreg_x_sum_4, vreg_x_exp_5, vreg_x_sum_4, preg_134);
            LoadAlign(vreg_x_f32_3, input_x_local_UB + ubN * m / 2 + ubN * m / 4 + (block + 2) * m * 2);
            FusedExpSub(vreg_x_exp_4, vreg_x_f32_4, max0, preg_134);
            Muls(vreg_x_f32_0, vreg_x_f32_0, dScale, preg_108);
            Cast<T2, T, castTraitRintThreeMerge>((RegTensor<T2>&)vreg_x_exp_fp8_1, vreg_x_exp_7, preg_135);
            Gather(vreg_x_exp_f8_pack_1, vreg_x_exp_fp8_1, idx_nd2nz);
            StoreAlign<T2, MicroAPI::DataCopyMode::DATA_BLOCK_COPY, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                ((__ubuf__ T2*&)x_exp_1), vreg_x_exp_f8_pack_1, blockStride, repeatStride, preg_134);
            Add(vreg_x_sum_4, vreg_x_exp_6, vreg_x_sum_4, preg_134);
            LoadAlign(vreg_x_f32_4, input_x_local_UB + (block + 2) * m * 2 + 64);
            FusedExpSub(vreg_x_exp_5, vreg_x_f32_5, max0, preg_134);
            Muls(vreg_x_f32_1, vreg_x_f32_1, dScale, preg_108);
            Cast<T2, T, castTraitRintZero>(vreg_x_exp_fp8_0, vreg_x_exp_0, preg_135);
            Add(vreg_x_sum_4, vreg_x_exp_7, vreg_x_sum_4, preg_134);
            LoadAlign(vreg_x_f32_5, input_x_local_UB + ubN * m / 4 + (block + 2) * m * 2 + 64);
            FusedExpSub(vreg_x_exp_6, vreg_x_f32_6, max0, preg_134);
            Muls(vreg_x_f32_2, vreg_x_f32_2, dScale, preg_108);
        }
        Cast<T2, T, castTraitRintOneMerge>((RegTensor<T2>&)vreg_x_exp_fp8_0, vreg_x_exp_1, preg_135);
        Add(vreg_x_sum_0, vreg_x_exp_0, vreg_x_sum_0, preg_134);
        LoadAlign(vreg_x_f32_6, input_x_local_UB + ubN * m / 2 + kLastBlock * m * 2 + 64);
        FusedExpSub(vreg_x_exp_7, vreg_x_f32_7, max0, preg_134);
        Muls(vreg_x_f32_3, vreg_x_f32_3, dScale, preg_108);
        Cast<T2, T, castTraitRintTwoMerge>((RegTensor<T2>&)vreg_x_exp_fp8_0, vreg_x_exp_2, preg_135);
        Add(vreg_x_sum_0, vreg_x_exp_1, vreg_x_sum_0, preg_134);
        LoadAlign(vreg_x_f32_7, input_x_local_UB + ubN * m / 2 + ubN * m / 4 + kLastBlock * m * 2 + 64);
        FusedExpSub(vreg_x_exp_0, vreg_x_f32_0, max0, preg_134);
        Muls(vreg_x_f32_4, vreg_x_f32_4, dScale, preg_108);
        Cast<T2, T, castTraitRintThreeMerge>((RegTensor<T2>&)vreg_x_exp_fp8_0, vreg_x_exp_3, preg_135);
        Gather(vreg_x_exp_f8_pack_0, vreg_x_exp_fp8_0, idx_nd2nz);
        StoreAlign<T2, MicroAPI::DataCopyMode::DATA_BLOCK_COPY, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
            ((__ubuf__ T2*&)x_exp), vreg_x_exp_f8_pack_0, blockStride, repeatStride, preg_134);
        Add(vreg_x_sum_0, vreg_x_exp_2, vreg_x_sum_0, preg_134);
        FusedExpSub(vreg_x_exp_1, vreg_x_f32_1, max0, preg_134);
        Muls(vreg_x_f32_5, vreg_x_f32_5, dScale, preg_108);
        Cast<T2, T, castTraitRintZero>(vreg_x_exp_fp8_1, vreg_x_exp_4, preg_135);
        Add(vreg_x_sum_0, vreg_x_exp_3, vreg_x_sum_0, preg_134);
        FusedExpSub(vreg_x_exp_2, vreg_x_f32_2, max0, preg_134);
        Muls(vreg_x_f32_6, vreg_x_f32_6, dScale, preg_108);
        Cast<T2, T, castTraitRintOneMerge>((RegTensor<T2>&)vreg_x_exp_fp8_1, vreg_x_exp_5, preg_135);
        Add(vreg_x_sum_4, vreg_x_exp_4, vreg_x_sum_4, preg_134);
        FusedExpSub(vreg_x_exp_3, vreg_x_f32_3, max0, preg_134);
        Muls(vreg_x_f32_7, vreg_x_f32_7, dScale, preg_108);
        Cast<T2, T, castTraitRintTwoMerge>((RegTensor<T2>&)vreg_x_exp_fp8_1, vreg_x_exp_6, preg_135);
        Add(vreg_x_sum_4, vreg_x_exp_5, vreg_x_sum_4, preg_134);
        FusedExpSub(vreg_x_exp_4, vreg_x_f32_4, max0, preg_134);
        Cast<T2, T, castTraitRintThreeMerge>((RegTensor<T2>&)vreg_x_exp_fp8_1, vreg_x_exp_7, preg_135);
        Gather(vreg_x_exp_f8_pack_1, vreg_x_exp_fp8_1, idx_nd2nz);
        StoreAlign<T2, MicroAPI::DataCopyMode::DATA_BLOCK_COPY, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
            ((__ubuf__ T2*&)x_exp_1), vreg_x_exp_f8_pack_1, blockStride, repeatStride, preg_134);
        Add(vreg_x_sum_4, vreg_x_exp_6, vreg_x_sum_4, preg_134);
        FusedExpSub(vreg_x_exp_5, vreg_x_f32_5, max0, preg_134);
        Cast<T2, T, castTraitRintZero>(vreg_x_exp_fp8_0, vreg_x_exp_0, preg_135);
        Add(vreg_x_sum_4, vreg_x_exp_7, vreg_x_sum_4, preg_134);
        FusedExpSub(vreg_x_exp_6, vreg_x_f32_6, max0, preg_134);
        Cast<T2, T, castTraitRintOneMerge>((RegTensor<T2>&)vreg_x_exp_fp8_0, vreg_x_exp_1, preg_135);
        Add(vreg_x_sum_0, vreg_x_exp_0, vreg_x_sum_0, preg_134);
        FusedExpSub(vreg_x_exp_7, vreg_x_f32_7, max0, preg_134);
        Cast<T2, T, castTraitRintTwoMerge>((RegTensor<T2>&)vreg_x_exp_fp8_0, vreg_x_exp_2, preg_135);
        Add(vreg_x_sum_0, vreg_x_exp_1, vreg_x_sum_0, preg_134);
        Cast<T2, T, castTraitRintThreeMerge>((RegTensor<T2>&)vreg_x_exp_fp8_0, vreg_x_exp_3, preg_135);
        Gather(vreg_x_exp_f8_pack_0, vreg_x_exp_fp8_0, idx_nd2nz);
        StoreAlign<T2, MicroAPI::DataCopyMode::DATA_BLOCK_COPY, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
            ((__ubuf__ T2*&)x_exp), vreg_x_exp_f8_pack_0, blockStride, repeatStride, preg_134);
        Add(vreg_x_sum_0, vreg_x_exp_2, vreg_x_sum_0, preg_134);
        Cast<T2, T, castTraitRintZero>(vreg_x_exp_fp8_1, vreg_x_exp_4, preg_135);
        Add(vreg_x_sum_0, vreg_x_exp_3, vreg_x_sum_0, preg_134);
        Cast<T2, T, castTraitRintOneMerge>((RegTensor<T2>&)vreg_x_exp_fp8_1, vreg_x_exp_5, preg_135);
        Add(vreg_x_sum_4, vreg_x_exp_4, vreg_x_sum_4, preg_134);
        Cast<T2, T, castTraitRintTwoMerge>((RegTensor<T2>&)vreg_x_exp_fp8_1, vreg_x_exp_6, preg_135);
        Add(vreg_x_sum_4, vreg_x_exp_5, vreg_x_sum_4, preg_134);
        Cast<T2, T, castTraitRintThreeMerge>((RegTensor<T2>&)vreg_x_exp_fp8_1, vreg_x_exp_7, preg_135);
        Gather(vreg_x_exp_f8_pack_1, vreg_x_exp_fp8_1, idx_nd2nz);
        StoreAlign<T2, MicroAPI::DataCopyMode::DATA_BLOCK_COPY, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
            ((__ubuf__ T2*&)x_exp_1), vreg_x_exp_f8_pack_1, blockStride, repeatStride, preg_134);
        Add(vreg_x_sum_4, vreg_x_exp_6, vreg_x_sum_4, preg_134);
        Add(vreg_x_sum_4, vreg_x_exp_7, vreg_x_sum_4, preg_134);
    } else {
        for (uint16_t i0 = 0; i0 < loopNum; ++i0) {
            LoadAlign(vreg_x_f32_0, input_x_local_UB + i0 * m * 2);
            LoadAlign(vreg_x_f32_4, input_x_local_UB + i0 * m * 2 + 64);
            LoadAlign(vreg_x_f32_1, input_x_local_UB + ubN * m / 4 + i0 * m * 2);
            LoadAlign(vreg_x_f32_5, input_x_local_UB + ubN * m / 4 + i0 * m * 2 + 64);
            LoadAlign(vreg_x_f32_2, input_x_local_UB + ubN * m / 2 + i0 * m * 2);
            LoadAlign(vreg_x_f32_6, input_x_local_UB + ubN * m / 2 + i0 * m * 2 + 64);
            LoadAlign(vreg_x_f32_3, input_x_local_UB + ubN * m / 2 + ubN * m / 4 + i0 * m * 2);
            LoadAlign(vreg_x_f32_7, input_x_local_UB + ubN * m / 2 + ubN * m / 4 + i0 * m * 2 + 64);

            Muls(vreg_x_f32_0, vreg_x_f32_0, dScale, preg_108);
            Muls(vreg_x_f32_1, vreg_x_f32_1, dScale, preg_108);
            Muls(vreg_x_f32_2, vreg_x_f32_2, dScale, preg_108);
            Muls(vreg_x_f32_3, vreg_x_f32_3, dScale, preg_108);

            FusedExpSub(vreg_x_exp_0, vreg_x_f32_0, max0, preg_134);
            FusedExpSub(vreg_x_exp_1, vreg_x_f32_1, max0, preg_134);
            FusedExpSub(vreg_x_exp_2, vreg_x_f32_2, max0, preg_134);
            FusedExpSub(vreg_x_exp_3, vreg_x_f32_3, max0, preg_134);

            Cast<T2, T, castTraitRintZero>(vreg_x_exp_fp8_0, vreg_x_exp_0, preg_135);
            Add(vreg_x_sum_0, vreg_x_exp_0, vreg_x_sum_0, preg_134);

            Cast<T2, T, castTraitRintOneMerge>((RegTensor<T2>&)vreg_x_exp_fp8_0, vreg_x_exp_1, preg_135);
            Add(vreg_x_sum_0, vreg_x_exp_1, vreg_x_sum_0, preg_134);

            Cast<T2, T, castTraitRintTwoMerge>((RegTensor<T2>&)vreg_x_exp_fp8_0, vreg_x_exp_2, preg_135);
            Add(vreg_x_sum_0, vreg_x_exp_2, vreg_x_sum_0, preg_134);

            Cast<T2, T, castTraitRintThreeMerge>((RegTensor<T2>&)vreg_x_exp_fp8_0, vreg_x_exp_3, preg_135);
            Add(vreg_x_sum_0, vreg_x_exp_3, vreg_x_sum_0, preg_134);

            Gather(vreg_x_exp_f8_pack_0, vreg_x_exp_fp8_0, idx_nd2nz);
            StoreAlign<T2, MicroAPI::DataCopyMode::DATA_BLOCK_COPY, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                ((__ubuf__ T2*&)x_exp), vreg_x_exp_f8_pack_0, blockStride, repeatStride, preg_134);

            Muls(vreg_x_f32_4, vreg_x_f32_4, dScale, preg_108);
            Muls(vreg_x_f32_5, vreg_x_f32_5, dScale, preg_108);
            Muls(vreg_x_f32_6, vreg_x_f32_6, dScale, preg_108);
            Muls(vreg_x_f32_7, vreg_x_f32_7, dScale, preg_108);

            FusedExpSub(vreg_x_exp_4, vreg_x_f32_4, max0, preg_134);
            FusedExpSub(vreg_x_exp_5, vreg_x_f32_5, max0, preg_134);
            FusedExpSub(vreg_x_exp_6, vreg_x_f32_6, max0, preg_134);
            FusedExpSub(vreg_x_exp_7, vreg_x_f32_7, max0, preg_134); // vreg_x_exp_i softmax分子

            Cast<T2, T, castTraitRintZero>(vreg_x_exp_fp8_1, vreg_x_exp_4, preg_135);
            Add(vreg_x_sum_4, vreg_x_exp_4, vreg_x_sum_4, preg_134);

            Cast<T2, T, castTraitRintOneMerge>((RegTensor<T2>&)vreg_x_exp_fp8_1, vreg_x_exp_5, preg_135);
            Add(vreg_x_sum_4, vreg_x_exp_5, vreg_x_sum_4, preg_134);

            Cast<T2, T, castTraitRintTwoMerge>((RegTensor<T2>&)vreg_x_exp_fp8_1, vreg_x_exp_6, preg_135);
            Add(vreg_x_sum_4, vreg_x_exp_6, vreg_x_sum_4, preg_134);

            Cast<T2, T, castTraitRintThreeMerge>((RegTensor<T2>&)vreg_x_exp_fp8_1, vreg_x_exp_7, preg_135);
            Add(vreg_x_sum_4, vreg_x_exp_7, vreg_x_sum_4, preg_134);

            Gather(vreg_x_exp_f8_pack_1, vreg_x_exp_fp8_1, idx_nd2nz);
            StoreAlign<T2, MicroAPI::DataCopyMode::DATA_BLOCK_COPY, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                ((__ubuf__ T2*&)x_exp_1), vreg_x_exp_f8_pack_1, blockStride, repeatStride, preg_134);
        }
    }
    Add(vreg_x_sum_0, vreg_x_sum_0, vreg_x_sum_4, preg_134);

    if (subLoop == 0) {
        StoreAlign<T, MicroAPI::StoreDist::DIST_NORM_B32>((__ubuf__ T*&)new_global_sum, vreg_x_sum_0, preg_134);
    } else {
        RegTensor<float> first_loop_sum;
        LoadAlign(first_loop_sum, new_global_sum);
        Mul(first_loop_sum, vreg_x_max_f32_b, first_loop_sum, preg_134);
        Add(vreg_x_sum_0, first_loop_sum, vreg_x_sum_0, preg_134);
        StoreAlign<T, MicroAPI::StoreDist::DIST_NORM_B32>((__ubuf__ T*&)new_global_sum, vreg_x_sum_0, preg_134);
        // pscale update
        RegTensor<bfloat16_t> vreg_p_scale_bf16_0;
        RegTensor<fp8_e8m0_t> vreg_p_scale_f8e8m0;
        Cast<bfloat16_t, T, castTraitRintZero>(vreg_p_scale_bf16_0, vreg_x_max_f32_b, preg_135);
        Cast<bfloat16_t, T, castTraitRintOneMerge>(vreg_p_scale_bf16_0, vreg_x_max_f32_b, preg_135);
        Cast<fp8_e8m0_t, bfloat16_t, castTraitNoneZero>(vreg_p_scale_f8e8m0, vreg_p_scale_bf16_0, preg_108);
        StoreAlign<fp8_e8m0_t, MicroAPI::StoreDist::DIST_PACK_B16>(((__ubuf__ fp8_e8m0_t*&)pScaleSubLoop0),
                                                                   vreg_p_scale_f8e8m0, preg_108);
    }
}

template <typename T, typename T2, bool hasAtten = false, uint16_t ubN = 128>
__aicore__ inline void ProcessVec1DnNoUpdateMxfp8(const LocalTensor<T2>& dstTensor, const LocalTensor<T>& expSumTensor,
                                                  const LocalTensor<T>& maxTensor, const LocalTensor<T>& srcTensor,
                                                  const LocalTensor<T>& expMaxTensor,
                                                  const LocalTensor<uint8_t>& vselrIndexesBuf, const uint32_t m,
                                                  const uint32_t n, const uint32_t originN, const T scale,
                                                  float deScaleQK, float pScale, const T minValue, float keepProb,
                                                  int32_t subLoop, const LocalTensor<fp8_e8m0_t>& pScaleSubLoop0Tensor,
                                                  int64_t maskLine)
{
    __ubuf__ T2* x_exp = (__ubuf__ T2*)dstTensor.GetPhyAddr();
    __ubuf__ float* input_x_local_UB = (__ubuf__ T*)srcTensor.GetPhyAddr();
    __ubuf__ float* exp_max_fp32 = (__ubuf__ T*)expMaxTensor.GetPhyAddr();
    __ubuf__ float* new_global_sum = (__ubuf__ T*)expSumTensor.GetPhyAddr();
    __ubuf__ float* new_global_max = (__ubuf__ T*)maxTensor.GetPhyAddr();
    __ubuf__ fp8_e8m0_t* pScaleSubLoop0Ub = (__ubuf__ fp8_e8m0_t*)pScaleSubLoop0Tensor.GetPhyAddr();
    __ubuf__ uint8_t* indexesUb = nullptr;
    float dScale;
    uint32_t blockStride;
    uint32_t repeatStride;
    if constexpr (IsSameType<T2, fp8_e5m2_t>::value || IsSameType<T2, fp8_e4m3fn_t>::value ||
                  IsSameType<T2, hifloat8_t>::value) {
        dScale = scale * deScaleQK;
        blockStride = ubN >> 2 | 0x1;
        repeatStride = 2;
        indexesUb = (__ubuf__ uint8_t*)vselrIndexesBuf.GetPhyAddr();
    } else {
        dScale = scale;
        blockStride = ubN >> 1 | 0x1;
        repeatStride = 1;
    }

    if constexpr (!hasAtten && (ubN == 128 || ubN == 256) && IsSameType<T, float>::value &&
                  IsSameType<T2, fp8_e4m3fn_t>::value) {
        if (originN == ubN) {
            ProcessVec1DnNoUpdateMxfp8VF<T, T2, hasAtten, ubN, true>(
                x_exp, input_x_local_UB, exp_max_fp32, new_global_sum, new_global_max, indexesUb, pScaleSubLoop0Ub, m,
                n, ubN, scale, deScaleQK, pScale, minValue, keepProb, dScale, blockStride, repeatStride, subLoop,
                maskLine);
            return;
        }
    }
    ProcessVec1DnNoUpdateMxfp8VF<T, T2, hasAtten, ubN>(
        x_exp, input_x_local_UB, exp_max_fp32, new_global_sum, new_global_max, indexesUb, pScaleSubLoop0Ub, m, n,
        originN, scale, deScaleQK, pScale, minValue, keepProb, dScale, blockStride, repeatStride, subLoop, maskLine);
}

template <typename T, typename T2, bool hasAtten = false, uint16_t ubN = 128, bool pipeline = false,
          uint32_t mFixed = 0>
__simd_vf__ inline void ProcessVec1DnUpdateMxfp8VF(
    __ubuf__ T2* x_exp, __ubuf__ float* input_x_local_UB, __ubuf__ float* exp_max_fp32, __ubuf__ float* new_global_sum,
    __ubuf__ float* new_global_max, __ubuf__ uint8_t* indexesUb, __ubuf__ fp8_e8m0_t* pScaleSubLoop0,
    const uint32_t mRuntime, const uint32_t n, const uint32_t originN, const T scale, float deScaleQK, float pScale,
    const T minValue, float keepProb, const float dScale, const uint32_t blockStride, const uint32_t repeatStride,
    __ubuf__ float* pre_loop_max, __ubuf__ float* pre_loop_sum, __ubuf__ float* first_loop_sum, int32_t subLoop,
    int64_t maskLine)
{
    static_assert(mFixed == 0 || mFixed == 64, "pipeline schedule assumes m == 64");
    // pipeline 分支仅在 m == 64 时启用；固定为编译期常量后偏移量可常量折叠。
    const uint32_t m = (mFixed != 0) ? mFixed : mRuntime;
    RegTensor<float> vreg_x_sum_0;
    RegTensor<float> vreg_x_sum_4;

    RegTensor<float> vreg_x_exp_0;
    RegTensor<float> vreg_x_exp_1;
    RegTensor<float> vreg_x_exp_2;
    RegTensor<float> vreg_x_exp_3;
    RegTensor<float> vreg_x_exp_4;
    RegTensor<float> vreg_x_exp_5;
    RegTensor<float> vreg_x_exp_6;
    RegTensor<float> vreg_x_exp_7;

    RegTensor<float> vreg_x_f32_0;
    RegTensor<float> vreg_x_f32_1;
    RegTensor<float> vreg_x_f32_2;
    RegTensor<float> vreg_x_f32_3;
    RegTensor<float> vreg_x_f32_4;
    RegTensor<float> vreg_x_f32_5;
    RegTensor<float> vreg_x_f32_6;
    RegTensor<float> vreg_x_f32_7;
    RegTensor<float> vreg_x_max_f32_b;
    RegTensor<float> vreg_subloop_update;

    MaskReg preg_108;
    MaskReg preg_134;
    MaskReg preg_135;
    MaskReg preg_136;
    preg_108 = CreateMask<uint16_t, MaskPattern::ALL>();
    preg_134 = CreateMask<uint8_t, MaskPattern::ALL>();
    preg_135 = CreateMask<T, MaskPattern::ALL>();
    uint32_t sreg_92 = (uint32_t)128ULL;
    preg_136 = UpdateMask<uint16_t>(sreg_92);
    RegTensor<float> src0, src1, src2, src3;
    RegTensor<float> max0, max1, max2, max3;
    MaskReg preg_compare0, preg_compare1, preg_compare2, preg_compare3;
    MaskReg preg = AscendC::MicroAPI::CreateMask<T, AscendC::MicroAPI::MaskPattern::ALL>();
    RegTensor<float> vreg_min;
    RegTensor<float> vreg_p_scale;
    RegTensor<float> vreg_ln_p_scale;

    RegTensor<T2> vreg_x_exp_fp8_0, vreg_x_exp_f8_pack_0;
    RegTensor<T2> vreg_x_exp_fp8_1, vreg_x_exp_f8_pack_1;

    RegTensor<float> vreg_chunk0;
    RegTensor<float> vreg_thresh, vreg_thresh1, vreg_thresh2, vreg_thresh3;

    __ubuf__ T2* x_exp_1;
    if constexpr (IsSameType<T2, fp8_e5m2_t>::value || IsSameType<T2, fp8_e4m3fn_t>::value ||
                  IsSameType<T2, hifloat8_t>::value) {
        x_exp_1 = x_exp + 32;
    } else {
        x_exp_1 = x_exp + (ubN * 4);
    }
    __ubuf__ float* src_ub0 = input_x_local_UB;
    __ubuf__ float* src_ub1 = src_ub0 + m;
    __ubuf__ float* src_ub2 = src_ub0 + m * 2;
    __ubuf__ float* src_ub3 = src_ub0 + m * 3;

    Duplicate(max0, minValue);
    Duplicate(max1, minValue);
    Duplicate(max2, minValue);
    Duplicate(max3, minValue);
    Duplicate(vreg_min, minValue);
    Duplicate(vreg_p_scale, static_cast<float>(pScale));
    Ln(vreg_ln_p_scale, vreg_p_scale, preg_108);
    for (uint16_t i = originN; i < ubN; ++i) {
        StoreAlign<T, MicroAPI::StoreDist::DIST_NORM_B32>((__ubuf__ T*&)input_x_local_UB + i * m, vreg_min, preg_135);
    }
    mem_bar(VST_VLD);

    if constexpr (hasAtten) {
        // Compute the three mask segments in the VF: fully visible prefix
        // groups, partial boundary groups and fully masked suffix groups.
        const int32_t maskFirst = static_cast<int32_t>(maskLine);
        const int32_t maskEnd = maskFirst + 64;
        const uint32_t maskVisible = maskEnd > 0 ? static_cast<uint32_t>(maskEnd) : 0U;
        uint32_t maskFill = originN < maskVisible ? originN : maskVisible;
        if (maskFill > uint32_t(ubN)) {
            maskFill = uint32_t(ubN);
        }
        const uint32_t maskGroups32 = (maskFill + 3U) >> 2;
        const uint32_t maskFull = maskFirst >= 3 ? static_cast<uint32_t>(maskFirst + 1) >> 2 : 0U;
        const uint32_t maskPrefix32 = maskFull < maskGroups32 ? maskFull : maskGroups32;
        const int32_t maskRelative = maskFirst - static_cast<int32_t>(maskPrefix32 * 4U);
        const uint16_t maskPrefix = static_cast<uint16_t>(maskPrefix32);
        const uint16_t maskBoundary = static_cast<uint16_t>(maskGroups32 - maskPrefix32);
        const uint16_t maskSuffix = static_cast<uint16_t>(uint32_t(ubN / 4) - maskGroups32);
        Arange(vreg_chunk0, (float)maskRelative);
        Duplicate(vreg_thresh, 0.0f);

        // Prefix: every column in these groups is visible to all 64 rows.
        // Values stay unchanged, so only load and reduce into the running max.
        for (uint16_t iterPrefix = 0; iterPrefix < maskPrefix; ++iterPrefix) {
            LoadAlign(src0, src_ub0 + iterPrefix * m * 4);
            LoadAlign(src1, src_ub1 + iterPrefix * m * 4);
            LoadAlign(src2, src_ub2 + iterPrefix * m * 4);
            LoadAlign(src3, src_ub3 + iterPrefix * m * 4);
            Max(max0, max0, src0, preg_108);
            Max(max1, max1, src1, preg_108);
            Max(max2, max2, src2, preg_108);
            Max(max3, max3, src3, preg_108);
        }

        // Boundary: partially visible groups keep the full compare/select path.
        for (uint16_t iterBoundary = 0; iterBoundary < maskBoundary; ++iterBoundary) {
            const uint32_t boundaryOffset = (uint32_t(maskPrefix) + iterBoundary) * m * 4;
            LoadAlign(src0, src_ub0 + boundaryOffset);
            LoadAlign(src1, src_ub1 + boundaryOffset);
            LoadAlign(src2, src_ub2 + boundaryOffset);
            LoadAlign(src3, src_ub3 + boundaryOffset);

            Compare<T, CMPMODE::GE>(preg_compare0, vreg_chunk0, vreg_thresh, preg_135);
            Adds(vreg_thresh1, vreg_thresh, 1.0f, preg_135);
            Adds(vreg_thresh2, vreg_thresh, 2.0f, preg_135);
            Adds(vreg_thresh3, vreg_thresh, 3.0f, preg_135);
            Compare<T, CMPMODE::GE>(preg_compare1, vreg_chunk0, vreg_thresh1, preg_135);
            Compare<T, CMPMODE::GE>(preg_compare2, vreg_chunk0, vreg_thresh2, preg_135);
            Compare<T, CMPMODE::GE>(preg_compare3, vreg_chunk0, vreg_thresh3, preg_135);
            Adds(vreg_thresh, vreg_thresh, 4.0f, preg_135);

            Select(src0, src0, vreg_min, preg_compare0);
            Select(src1, src1, vreg_min, preg_compare1);
            Select(src2, src2, vreg_min, preg_compare2);
            Select(src3, src3, vreg_min, preg_compare3);
            StoreAlign<T, MicroAPI::StoreDist::DIST_NORM_B32>(src_ub0 + boundaryOffset, src0, preg_108);
            StoreAlign<T, MicroAPI::StoreDist::DIST_NORM_B32>(src_ub1 + boundaryOffset, src1, preg_108);
            StoreAlign<T, MicroAPI::StoreDist::DIST_NORM_B32>(src_ub2 + boundaryOffset, src2, preg_108);
            StoreAlign<T, MicroAPI::StoreDist::DIST_NORM_B32>(src_ub3 + boundaryOffset, src3, preg_108);
            Max(max0, max0, src0, preg_108);
            Max(max1, max1, src1, preg_108);
            Max(max2, max2, src2, preg_108);
            Max(max3, max3, src3, preg_108);
        }

        // Suffix: every column is masked for all rows, so write minValue
        // directly without loading the score values.
        for (uint16_t iterSuffix = 0; iterSuffix < maskSuffix; ++iterSuffix) {
            const uint32_t suffixOffset = (uint32_t(maskPrefix) + uint32_t(maskBoundary) + iterSuffix) * m * 4;
            StoreAlign<T, MicroAPI::StoreDist::DIST_NORM_B32>(src_ub0 + suffixOffset, vreg_min, preg_108);
            StoreAlign<T, MicroAPI::StoreDist::DIST_NORM_B32>(src_ub1 + suffixOffset, vreg_min, preg_108);
            StoreAlign<T, MicroAPI::StoreDist::DIST_NORM_B32>(src_ub2 + suffixOffset, vreg_min, preg_108);
            StoreAlign<T, MicroAPI::StoreDist::DIST_NORM_B32>(src_ub3 + suffixOffset, vreg_min, preg_108);
        }
    } else {
        for (uint16_t iter_m = 0; iter_m < uint16_t(ubN / 4); ++iter_m) {
            LoadAlign(src0, src_ub0 + iter_m * m * 4);
            LoadAlign(src1, src_ub1 + iter_m * m * 4);
            LoadAlign(src2, src_ub2 + iter_m * m * 4);
            LoadAlign(src3, src_ub3 + iter_m * m * 4);
            Max(max0, max0, src0, preg_108);
            Max(max1, max1, src1, preg_108);
            Max(max2, max2, src2, preg_108);
            Max(max3, max3, src3, preg_108);
        }
    }

    LoadAlign(vreg_x_max_f32_b, new_global_max);
    Max(max0, max0, max2, preg_108);
    Max(max1, max1, max3, preg_108);
    Max(max0, max0, max1, preg_108);
    Muls(max0, max0, dScale, preg_108);
    Muls(max0, max0, INV_LN2, preg_108);
    Truncate<T, RoundMode::CAST_CEIL>(max0, max0, preg_108);
    Muls(max0, max0, LN2, preg_108);
    Sub(max0, max0, vreg_ln_p_scale, preg_108);
    Max(max0, max0, vreg_x_max_f32_b, preg_108);

    if (subLoop == 0) {
        StoreAlign<T, MicroAPI::StoreDist::DIST_NORM_B16>((__ubuf__ T*&)pre_loop_max, vreg_x_max_f32_b, preg_108);
        FusedExpSub(vreg_x_max_f32_b, vreg_x_max_f32_b, max0, preg_134);
    } else {
        FusedExpSub(vreg_subloop_update, vreg_x_max_f32_b, max0, preg_134);
        LoadAlign(vreg_x_max_f32_b, pre_loop_max);
        FusedExpSub(vreg_x_max_f32_b, vreg_x_max_f32_b, max0, preg_134);
    }

    StoreAlign<T, MicroAPI::StoreDist::DIST_NORM_B16>((__ubuf__ T*&)new_global_max, max0, preg_108);
    StoreAlign<T, MicroAPI::StoreDist::DIST_NORM_B16>((__ubuf__ T*&)exp_max_fp32, vreg_x_max_f32_b, preg_108);

    Duplicate<T, MicroAPI::MaskMergeMode::ZEROING, float>(vreg_x_sum_0, 0, preg_134);
    RegTensor<uint8_t> idx_nd2nz;
    constexpr uint16_t loopNum = ubN / 8;
    Duplicate<T, MicroAPI::MaskMergeMode::ZEROING, float>(vreg_x_sum_4, 0, preg_134);
    LoadAlign(idx_nd2nz, indexesUb);

    if constexpr (hasAtten == true) {
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    }
    // Interleave score loading/scaling with exponent, conversion and writeback.
    if constexpr (pipeline && ubN == 128) {
        constexpr uint16_t kMainBlocks = loopNum - 2; // prologue/epilogue 各覆盖 2 块
        constexpr uint16_t kLastBlock = loopNum - 1;
        // Prime score loads and scaling for the first iteration.
        LoadAlign(vreg_x_f32_0, input_x_local_UB + 0 * m * 2);
        LoadAlign(vreg_x_f32_1, input_x_local_UB + ubN * m / 4 + 0 * m * 2);
        LoadAlign(vreg_x_f32_2, input_x_local_UB + ubN * m / 2 + 0 * m * 2);
        LoadAlign(vreg_x_f32_3, input_x_local_UB + ubN * m / 2 + ubN * m / 4 + 0 * m * 2);
        Muls(vreg_x_f32_0, vreg_x_f32_0, dScale, preg_108);
        LoadAlign(vreg_x_f32_4, input_x_local_UB + 0 * m * 2 + 64);
        Muls(vreg_x_f32_1, vreg_x_f32_1, dScale, preg_108);
        LoadAlign(vreg_x_f32_5, input_x_local_UB + ubN * m / 4 + 0 * m * 2 + 64);
        Muls(vreg_x_f32_2, vreg_x_f32_2, dScale, preg_108);
        FusedExpSub(vreg_x_exp_0, vreg_x_f32_0, max0, preg_134);
        LoadAlign(vreg_x_f32_6, input_x_local_UB + ubN * m / 2 + 0 * m * 2 + 64);
        Muls(vreg_x_f32_3, vreg_x_f32_3, dScale, preg_108);
        FusedExpSub(vreg_x_exp_1, vreg_x_f32_1, max0, preg_134);
        LoadAlign(vreg_x_f32_7, input_x_local_UB + ubN * m / 2 + ubN * m / 4 + 0 * m * 2 + 64);
        Muls(vreg_x_f32_4, vreg_x_f32_4, dScale, preg_108);
        FusedExpSub(vreg_x_exp_2, vreg_x_f32_2, max0, preg_134);
        LoadAlign(vreg_x_f32_0, input_x_local_UB + 1 * m * 2);
        Muls(vreg_x_f32_5, vreg_x_f32_5, dScale, preg_108);
        FusedExpSub(vreg_x_exp_3, vreg_x_f32_3, max0, preg_134);
        LoadAlign(vreg_x_f32_1, input_x_local_UB + ubN * m / 4 + 1 * m * 2);
        Muls(vreg_x_f32_6, vreg_x_f32_6, dScale, preg_108);
        FusedExpSub(vreg_x_exp_4, vreg_x_f32_4, max0, preg_134);
        LoadAlign(vreg_x_f32_2, input_x_local_UB + ubN * m / 2 + 1 * m * 2);
        Muls(vreg_x_f32_7, vreg_x_f32_7, dScale, preg_108);

        // Keep 8 columns in each loop iteration.
        for (uint16_t block = 0; block < kMainBlocks; ++block) {
            FusedExpSub(vreg_x_exp_5, vreg_x_f32_5, max0, preg_134);
            Add(vreg_x_sum_0, vreg_x_exp_0, vreg_x_sum_0, preg_134);
            Cast<T2, T, castTraitRintZero>(vreg_x_exp_fp8_0, vreg_x_exp_0, preg_135);
            LoadAlign(vreg_x_f32_3, input_x_local_UB + ubN * m / 2 + ubN * m / 4 + (block + 1) * m * 2);
            Muls(vreg_x_f32_0, vreg_x_f32_0, dScale, preg_108);
            FusedExpSub(vreg_x_exp_6, vreg_x_f32_6, max0, preg_134);
            Add(vreg_x_sum_0, vreg_x_exp_1, vreg_x_sum_0, preg_134);
            Cast<T2, T, castTraitRintOneMerge>((RegTensor<T2>&)vreg_x_exp_fp8_0, vreg_x_exp_1, preg_135);
            LoadAlign(vreg_x_f32_4, input_x_local_UB + (block + 1) * m * 2 + 64);
            Muls(vreg_x_f32_1, vreg_x_f32_1, dScale, preg_108);
            FusedExpSub(vreg_x_exp_7, vreg_x_f32_7, max0, preg_134);
            Add(vreg_x_sum_0, vreg_x_exp_2, vreg_x_sum_0, preg_134);
            Cast<T2, T, castTraitRintTwoMerge>((RegTensor<T2>&)vreg_x_exp_fp8_0, vreg_x_exp_2, preg_135);
            LoadAlign(vreg_x_f32_5, input_x_local_UB + ubN * m / 4 + (block + 1) * m * 2 + 64);
            Muls(vreg_x_f32_2, vreg_x_f32_2, dScale, preg_108);
            FusedExpSub(vreg_x_exp_0, vreg_x_f32_0, max0, preg_134);
            Add(vreg_x_sum_0, vreg_x_exp_3, vreg_x_sum_0, preg_134);
            Cast<T2, T, castTraitRintThreeMerge>((RegTensor<T2>&)vreg_x_exp_fp8_0, vreg_x_exp_3, preg_135);
            Gather(vreg_x_exp_f8_pack_0, vreg_x_exp_fp8_0, idx_nd2nz);
            StoreAlign<T2, MicroAPI::DataCopyMode::DATA_BLOCK_COPY, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                ((__ubuf__ T2*&)x_exp), vreg_x_exp_f8_pack_0, blockStride, repeatStride, preg_134);
            LoadAlign(vreg_x_f32_6, input_x_local_UB + ubN * m / 2 + (block + 1) * m * 2 + 64);
            Muls(vreg_x_f32_3, vreg_x_f32_3, dScale, preg_108);
            FusedExpSub(vreg_x_exp_1, vreg_x_f32_1, max0, preg_134);
            Add(vreg_x_sum_4, vreg_x_exp_4, vreg_x_sum_4, preg_134);
            Cast<T2, T, castTraitRintZero>(vreg_x_exp_fp8_1, vreg_x_exp_4, preg_135);
            LoadAlign(vreg_x_f32_7, input_x_local_UB + ubN * m / 2 + ubN * m / 4 + (block + 1) * m * 2 + 64);
            Muls(vreg_x_f32_4, vreg_x_f32_4, dScale, preg_108);
            FusedExpSub(vreg_x_exp_2, vreg_x_f32_2, max0, preg_134);
            Add(vreg_x_sum_4, vreg_x_exp_5, vreg_x_sum_4, preg_134);
            Cast<T2, T, castTraitRintOneMerge>((RegTensor<T2>&)vreg_x_exp_fp8_1, vreg_x_exp_5, preg_135);
            LoadAlign(vreg_x_f32_0, input_x_local_UB + (block + 2) * m * 2);
            Muls(vreg_x_f32_5, vreg_x_f32_5, dScale, preg_108);
            FusedExpSub(vreg_x_exp_3, vreg_x_f32_3, max0, preg_134);
            Add(vreg_x_sum_4, vreg_x_exp_6, vreg_x_sum_4, preg_134);
            Cast<T2, T, castTraitRintTwoMerge>((RegTensor<T2>&)vreg_x_exp_fp8_1, vreg_x_exp_6, preg_135);
            LoadAlign(vreg_x_f32_1, input_x_local_UB + ubN * m / 4 + (block + 2) * m * 2);
            Muls(vreg_x_f32_6, vreg_x_f32_6, dScale, preg_108);
            FusedExpSub(vreg_x_exp_4, vreg_x_f32_4, max0, preg_134);
            Add(vreg_x_sum_4, vreg_x_exp_7, vreg_x_sum_4, preg_134);
            Cast<T2, T, castTraitRintThreeMerge>((RegTensor<T2>&)vreg_x_exp_fp8_1, vreg_x_exp_7, preg_135);
            Gather(vreg_x_exp_f8_pack_1, vreg_x_exp_fp8_1, idx_nd2nz);
            StoreAlign<T2, MicroAPI::DataCopyMode::DATA_BLOCK_COPY, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                ((__ubuf__ T2*&)x_exp_1), vreg_x_exp_f8_pack_1, blockStride, repeatStride, preg_134);
            LoadAlign(vreg_x_f32_2, input_x_local_UB + ubN * m / 2 + (block + 2) * m * 2);
            Muls(vreg_x_f32_7, vreg_x_f32_7, dScale, preg_108);
        }

        // Drain the scheduled operations and complete the NZ stores.
        FusedExpSub(vreg_x_exp_5, vreg_x_f32_5, max0, preg_134);
        Add(vreg_x_sum_0, vreg_x_exp_0, vreg_x_sum_0, preg_134);
        Cast<T2, T, castTraitRintZero>(vreg_x_exp_fp8_0, vreg_x_exp_0, preg_135);
        LoadAlign(vreg_x_f32_3, input_x_local_UB + ubN * m / 2 + ubN * m / 4 + kLastBlock * m * 2);
        Muls(vreg_x_f32_0, vreg_x_f32_0, dScale, preg_108);
        FusedExpSub(vreg_x_exp_6, vreg_x_f32_6, max0, preg_134);
        Add(vreg_x_sum_0, vreg_x_exp_1, vreg_x_sum_0, preg_134);
        Cast<T2, T, castTraitRintOneMerge>((RegTensor<T2>&)vreg_x_exp_fp8_0, vreg_x_exp_1, preg_135);
        LoadAlign(vreg_x_f32_4, input_x_local_UB + kLastBlock * m * 2 + 64);
        Muls(vreg_x_f32_1, vreg_x_f32_1, dScale, preg_108);
        FusedExpSub(vreg_x_exp_7, vreg_x_f32_7, max0, preg_134);
        Add(vreg_x_sum_0, vreg_x_exp_2, vreg_x_sum_0, preg_134);
        Cast<T2, T, castTraitRintTwoMerge>((RegTensor<T2>&)vreg_x_exp_fp8_0, vreg_x_exp_2, preg_135);
        LoadAlign(vreg_x_f32_5, input_x_local_UB + ubN * m / 4 + kLastBlock * m * 2 + 64);
        Muls(vreg_x_f32_2, vreg_x_f32_2, dScale, preg_108);
        FusedExpSub(vreg_x_exp_0, vreg_x_f32_0, max0, preg_134);
        Add(vreg_x_sum_0, vreg_x_exp_3, vreg_x_sum_0, preg_134);
        Cast<T2, T, castTraitRintThreeMerge>((RegTensor<T2>&)vreg_x_exp_fp8_0, vreg_x_exp_3, preg_135);
        Gather(vreg_x_exp_f8_pack_0, vreg_x_exp_fp8_0, idx_nd2nz);
        StoreAlign<T2, MicroAPI::DataCopyMode::DATA_BLOCK_COPY, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
            ((__ubuf__ T2*&)x_exp), vreg_x_exp_f8_pack_0, blockStride, repeatStride, preg_134);
        LoadAlign(vreg_x_f32_6, input_x_local_UB + ubN * m / 2 + kLastBlock * m * 2 + 64);
        Muls(vreg_x_f32_3, vreg_x_f32_3, dScale, preg_108);
        FusedExpSub(vreg_x_exp_1, vreg_x_f32_1, max0, preg_134);
        Add(vreg_x_sum_4, vreg_x_exp_4, vreg_x_sum_4, preg_134);
        Cast<T2, T, castTraitRintZero>(vreg_x_exp_fp8_1, vreg_x_exp_4, preg_135);
        LoadAlign(vreg_x_f32_7, input_x_local_UB + ubN * m / 2 + ubN * m / 4 + kLastBlock * m * 2 + 64);
        Muls(vreg_x_f32_4, vreg_x_f32_4, dScale, preg_108);
        FusedExpSub(vreg_x_exp_2, vreg_x_f32_2, max0, preg_134);
        Add(vreg_x_sum_4, vreg_x_exp_5, vreg_x_sum_4, preg_134);
        Cast<T2, T, castTraitRintOneMerge>((RegTensor<T2>&)vreg_x_exp_fp8_1, vreg_x_exp_5, preg_135);
        Muls(vreg_x_f32_5, vreg_x_f32_5, dScale, preg_108);
        FusedExpSub(vreg_x_exp_3, vreg_x_f32_3, max0, preg_134);
        Add(vreg_x_sum_4, vreg_x_exp_6, vreg_x_sum_4, preg_134);
        Cast<T2, T, castTraitRintTwoMerge>((RegTensor<T2>&)vreg_x_exp_fp8_1, vreg_x_exp_6, preg_135);
        Muls(vreg_x_f32_6, vreg_x_f32_6, dScale, preg_108);
        FusedExpSub(vreg_x_exp_4, vreg_x_f32_4, max0, preg_134);
        Add(vreg_x_sum_4, vreg_x_exp_7, vreg_x_sum_4, preg_134);
        Cast<T2, T, castTraitRintThreeMerge>((RegTensor<T2>&)vreg_x_exp_fp8_1, vreg_x_exp_7, preg_135);
        Gather(vreg_x_exp_f8_pack_1, vreg_x_exp_fp8_1, idx_nd2nz);
        StoreAlign<T2, MicroAPI::DataCopyMode::DATA_BLOCK_COPY, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
            ((__ubuf__ T2*&)x_exp_1), vreg_x_exp_f8_pack_1, blockStride, repeatStride, preg_134);
        Muls(vreg_x_f32_7, vreg_x_f32_7, dScale, preg_108);
        FusedExpSub(vreg_x_exp_5, vreg_x_f32_5, max0, preg_134);
        Add(vreg_x_sum_0, vreg_x_exp_0, vreg_x_sum_0, preg_134);
        Cast<T2, T, castTraitRintZero>(vreg_x_exp_fp8_0, vreg_x_exp_0, preg_135);
        FusedExpSub(vreg_x_exp_6, vreg_x_f32_6, max0, preg_134);
        Add(vreg_x_sum_0, vreg_x_exp_1, vreg_x_sum_0, preg_134);
        Cast<T2, T, castTraitRintOneMerge>((RegTensor<T2>&)vreg_x_exp_fp8_0, vreg_x_exp_1, preg_135);
        FusedExpSub(vreg_x_exp_7, vreg_x_f32_7, max0, preg_134);
        Add(vreg_x_sum_0, vreg_x_exp_2, vreg_x_sum_0, preg_134);
        Cast<T2, T, castTraitRintTwoMerge>((RegTensor<T2>&)vreg_x_exp_fp8_0, vreg_x_exp_2, preg_135);
        Add(vreg_x_sum_0, vreg_x_exp_3, vreg_x_sum_0, preg_134);
        Cast<T2, T, castTraitRintThreeMerge>((RegTensor<T2>&)vreg_x_exp_fp8_0, vreg_x_exp_3, preg_135);
        Gather(vreg_x_exp_f8_pack_0, vreg_x_exp_fp8_0, idx_nd2nz);
        StoreAlign<T2, MicroAPI::DataCopyMode::DATA_BLOCK_COPY, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
            ((__ubuf__ T2*&)x_exp), vreg_x_exp_f8_pack_0, blockStride, repeatStride, preg_134);
        Add(vreg_x_sum_4, vreg_x_exp_4, vreg_x_sum_4, preg_134);
        Cast<T2, T, castTraitRintZero>(vreg_x_exp_fp8_1, vreg_x_exp_4, preg_135);
        Add(vreg_x_sum_4, vreg_x_exp_5, vreg_x_sum_4, preg_134);
        Cast<T2, T, castTraitRintOneMerge>((RegTensor<T2>&)vreg_x_exp_fp8_1, vreg_x_exp_5, preg_135);
        Add(vreg_x_sum_4, vreg_x_exp_6, vreg_x_sum_4, preg_134);
        Cast<T2, T, castTraitRintTwoMerge>((RegTensor<T2>&)vreg_x_exp_fp8_1, vreg_x_exp_6, preg_135);
        Add(vreg_x_sum_4, vreg_x_exp_7, vreg_x_sum_4, preg_134);
        Cast<T2, T, castTraitRintThreeMerge>((RegTensor<T2>&)vreg_x_exp_fp8_1, vreg_x_exp_7, preg_135);
        Gather(vreg_x_exp_f8_pack_1, vreg_x_exp_fp8_1, idx_nd2nz);
        StoreAlign<T2, MicroAPI::DataCopyMode::DATA_BLOCK_COPY, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
            ((__ubuf__ T2*&)x_exp_1), vreg_x_exp_f8_pack_1, blockStride, repeatStride, preg_134);
    } else if constexpr (pipeline && ubN == 256) {
        constexpr uint16_t kMainBlocks = loopNum - 2; // prologue/epilogue 各覆盖 2 块
        constexpr uint16_t kLastBlock = loopNum - 1;
        // 8 columns per iteration. Relative to exponent j, load j+7 and scale j+4.
        // Pack j-6 and accumulate j-7 before reusing the eight registers.
        // The prologue and epilogue cover the remaining columns.
        LoadAlign(vreg_x_f32_0, input_x_local_UB + 0 * m * 2);
        LoadAlign(vreg_x_f32_1, input_x_local_UB + ubN * m / 4 + 0 * m * 2);
        LoadAlign(vreg_x_f32_2, input_x_local_UB + ubN * m / 2 + 0 * m * 2);
        LoadAlign(vreg_x_f32_3, input_x_local_UB + ubN * m / 2 + ubN * m / 4 + 0 * m * 2);
        Muls(vreg_x_f32_0, vreg_x_f32_0, dScale, preg_108);
        LoadAlign(vreg_x_f32_4, input_x_local_UB + 0 * m * 2 + 64);
        Muls(vreg_x_f32_1, vreg_x_f32_1, dScale, preg_108);
        LoadAlign(vreg_x_f32_5, input_x_local_UB + ubN * m / 4 + 0 * m * 2 + 64);
        Muls(vreg_x_f32_2, vreg_x_f32_2, dScale, preg_108);
        LoadAlign(vreg_x_f32_6, input_x_local_UB + ubN * m / 2 + 0 * m * 2 + 64);
        Muls(vreg_x_f32_3, vreg_x_f32_3, dScale, preg_108);
        LoadAlign(vreg_x_f32_7, input_x_local_UB + ubN * m / 2 + ubN * m / 4 + 0 * m * 2 + 64);
        FusedExpSub(vreg_x_exp_0, vreg_x_f32_0, max0, preg_134);
        Muls(vreg_x_f32_4, vreg_x_f32_4, dScale, preg_108);
        LoadAlign(vreg_x_f32_0, input_x_local_UB + 1 * m * 2);
        FusedExpSub(vreg_x_exp_1, vreg_x_f32_1, max0, preg_134);
        Muls(vreg_x_f32_5, vreg_x_f32_5, dScale, preg_108);
        LoadAlign(vreg_x_f32_1, input_x_local_UB + ubN * m / 4 + 1 * m * 2);
        FusedExpSub(vreg_x_exp_2, vreg_x_f32_2, max0, preg_134);
        Muls(vreg_x_f32_6, vreg_x_f32_6, dScale, preg_108);
        LoadAlign(vreg_x_f32_2, input_x_local_UB + ubN * m / 2 + 1 * m * 2);
        FusedExpSub(vreg_x_exp_3, vreg_x_f32_3, max0, preg_134);
        Muls(vreg_x_f32_7, vreg_x_f32_7, dScale, preg_108);
        LoadAlign(vreg_x_f32_3, input_x_local_UB + ubN * m / 2 + ubN * m / 4 + 1 * m * 2);
        FusedExpSub(vreg_x_exp_4, vreg_x_f32_4, max0, preg_134);
        Muls(vreg_x_f32_0, vreg_x_f32_0, dScale, preg_108);
        LoadAlign(vreg_x_f32_4, input_x_local_UB + 1 * m * 2 + 64);
        FusedExpSub(vreg_x_exp_5, vreg_x_f32_5, max0, preg_134);
        Muls(vreg_x_f32_1, vreg_x_f32_1, dScale, preg_108);
        Cast<T2, T, castTraitRintZero>(vreg_x_exp_fp8_0, vreg_x_exp_0, preg_135);
        LoadAlign(vreg_x_f32_5, input_x_local_UB + ubN * m / 4 + 1 * m * 2 + 64);
        FusedExpSub(vreg_x_exp_6, vreg_x_f32_6, max0, preg_134);
        Muls(vreg_x_f32_2, vreg_x_f32_2, dScale, preg_108);
        for (uint16_t block = 0; block < kMainBlocks; ++block) {
            Cast<T2, T, castTraitRintOneMerge>((RegTensor<T2>&)vreg_x_exp_fp8_0, vreg_x_exp_1, preg_135);
            Add(vreg_x_sum_0, vreg_x_exp_0, vreg_x_sum_0, preg_134);
            LoadAlign(vreg_x_f32_6, input_x_local_UB + ubN * m / 2 + (block + 1) * m * 2 + 64);
            FusedExpSub(vreg_x_exp_7, vreg_x_f32_7, max0, preg_134);
            Muls(vreg_x_f32_3, vreg_x_f32_3, dScale, preg_108);
            Cast<T2, T, castTraitRintTwoMerge>((RegTensor<T2>&)vreg_x_exp_fp8_0, vreg_x_exp_2, preg_135);
            Add(vreg_x_sum_0, vreg_x_exp_1, vreg_x_sum_0, preg_134);
            LoadAlign(vreg_x_f32_7, input_x_local_UB + ubN * m / 2 + ubN * m / 4 + (block + 1) * m * 2 + 64);
            FusedExpSub(vreg_x_exp_0, vreg_x_f32_0, max0, preg_134);
            Muls(vreg_x_f32_4, vreg_x_f32_4, dScale, preg_108);
            Cast<T2, T, castTraitRintThreeMerge>((RegTensor<T2>&)vreg_x_exp_fp8_0, vreg_x_exp_3, preg_135);
            Gather(vreg_x_exp_f8_pack_0, vreg_x_exp_fp8_0, idx_nd2nz);
            StoreAlign<T2, MicroAPI::DataCopyMode::DATA_BLOCK_COPY, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                ((__ubuf__ T2*&)x_exp), vreg_x_exp_f8_pack_0, blockStride, repeatStride, preg_134);
            Add(vreg_x_sum_0, vreg_x_exp_2, vreg_x_sum_0, preg_134);
            LoadAlign(vreg_x_f32_0, input_x_local_UB + (block + 2) * m * 2);
            FusedExpSub(vreg_x_exp_1, vreg_x_f32_1, max0, preg_134);
            Muls(vreg_x_f32_5, vreg_x_f32_5, dScale, preg_108);
            Cast<T2, T, castTraitRintZero>(vreg_x_exp_fp8_1, vreg_x_exp_4, preg_135);
            Add(vreg_x_sum_0, vreg_x_exp_3, vreg_x_sum_0, preg_134);
            LoadAlign(vreg_x_f32_1, input_x_local_UB + ubN * m / 4 + (block + 2) * m * 2);
            FusedExpSub(vreg_x_exp_2, vreg_x_f32_2, max0, preg_134);
            Muls(vreg_x_f32_6, vreg_x_f32_6, dScale, preg_108);
            Cast<T2, T, castTraitRintOneMerge>((RegTensor<T2>&)vreg_x_exp_fp8_1, vreg_x_exp_5, preg_135);
            Add(vreg_x_sum_4, vreg_x_exp_4, vreg_x_sum_4, preg_134);
            LoadAlign(vreg_x_f32_2, input_x_local_UB + ubN * m / 2 + (block + 2) * m * 2);
            FusedExpSub(vreg_x_exp_3, vreg_x_f32_3, max0, preg_134);
            Muls(vreg_x_f32_7, vreg_x_f32_7, dScale, preg_108);
            Cast<T2, T, castTraitRintTwoMerge>((RegTensor<T2>&)vreg_x_exp_fp8_1, vreg_x_exp_6, preg_135);
            Add(vreg_x_sum_4, vreg_x_exp_5, vreg_x_sum_4, preg_134);
            LoadAlign(vreg_x_f32_3, input_x_local_UB + ubN * m / 2 + ubN * m / 4 + (block + 2) * m * 2);
            FusedExpSub(vreg_x_exp_4, vreg_x_f32_4, max0, preg_134);
            Muls(vreg_x_f32_0, vreg_x_f32_0, dScale, preg_108);
            Cast<T2, T, castTraitRintThreeMerge>((RegTensor<T2>&)vreg_x_exp_fp8_1, vreg_x_exp_7, preg_135);
            Gather(vreg_x_exp_f8_pack_1, vreg_x_exp_fp8_1, idx_nd2nz);
            StoreAlign<T2, MicroAPI::DataCopyMode::DATA_BLOCK_COPY, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                ((__ubuf__ T2*&)x_exp_1), vreg_x_exp_f8_pack_1, blockStride, repeatStride, preg_134);
            Add(vreg_x_sum_4, vreg_x_exp_6, vreg_x_sum_4, preg_134);
            LoadAlign(vreg_x_f32_4, input_x_local_UB + (block + 2) * m * 2 + 64);
            FusedExpSub(vreg_x_exp_5, vreg_x_f32_5, max0, preg_134);
            Muls(vreg_x_f32_1, vreg_x_f32_1, dScale, preg_108);
            Cast<T2, T, castTraitRintZero>(vreg_x_exp_fp8_0, vreg_x_exp_0, preg_135);
            Add(vreg_x_sum_4, vreg_x_exp_7, vreg_x_sum_4, preg_134);
            LoadAlign(vreg_x_f32_5, input_x_local_UB + ubN * m / 4 + (block + 2) * m * 2 + 64);
            FusedExpSub(vreg_x_exp_6, vreg_x_f32_6, max0, preg_134);
            Muls(vreg_x_f32_2, vreg_x_f32_2, dScale, preg_108);
        }
        Cast<T2, T, castTraitRintOneMerge>((RegTensor<T2>&)vreg_x_exp_fp8_0, vreg_x_exp_1, preg_135);
        Add(vreg_x_sum_0, vreg_x_exp_0, vreg_x_sum_0, preg_134);
        LoadAlign(vreg_x_f32_6, input_x_local_UB + ubN * m / 2 + kLastBlock * m * 2 + 64);
        FusedExpSub(vreg_x_exp_7, vreg_x_f32_7, max0, preg_134);
        Muls(vreg_x_f32_3, vreg_x_f32_3, dScale, preg_108);
        Cast<T2, T, castTraitRintTwoMerge>((RegTensor<T2>&)vreg_x_exp_fp8_0, vreg_x_exp_2, preg_135);
        Add(vreg_x_sum_0, vreg_x_exp_1, vreg_x_sum_0, preg_134);
        LoadAlign(vreg_x_f32_7, input_x_local_UB + ubN * m / 2 + ubN * m / 4 + kLastBlock * m * 2 + 64);
        FusedExpSub(vreg_x_exp_0, vreg_x_f32_0, max0, preg_134);
        Muls(vreg_x_f32_4, vreg_x_f32_4, dScale, preg_108);
        Cast<T2, T, castTraitRintThreeMerge>((RegTensor<T2>&)vreg_x_exp_fp8_0, vreg_x_exp_3, preg_135);
        Gather(vreg_x_exp_f8_pack_0, vreg_x_exp_fp8_0, idx_nd2nz);
        StoreAlign<T2, MicroAPI::DataCopyMode::DATA_BLOCK_COPY, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
            ((__ubuf__ T2*&)x_exp), vreg_x_exp_f8_pack_0, blockStride, repeatStride, preg_134);
        Add(vreg_x_sum_0, vreg_x_exp_2, vreg_x_sum_0, preg_134);
        FusedExpSub(vreg_x_exp_1, vreg_x_f32_1, max0, preg_134);
        Muls(vreg_x_f32_5, vreg_x_f32_5, dScale, preg_108);
        Cast<T2, T, castTraitRintZero>(vreg_x_exp_fp8_1, vreg_x_exp_4, preg_135);
        Add(vreg_x_sum_0, vreg_x_exp_3, vreg_x_sum_0, preg_134);
        FusedExpSub(vreg_x_exp_2, vreg_x_f32_2, max0, preg_134);
        Muls(vreg_x_f32_6, vreg_x_f32_6, dScale, preg_108);
        Cast<T2, T, castTraitRintOneMerge>((RegTensor<T2>&)vreg_x_exp_fp8_1, vreg_x_exp_5, preg_135);
        Add(vreg_x_sum_4, vreg_x_exp_4, vreg_x_sum_4, preg_134);
        FusedExpSub(vreg_x_exp_3, vreg_x_f32_3, max0, preg_134);
        Muls(vreg_x_f32_7, vreg_x_f32_7, dScale, preg_108);
        Cast<T2, T, castTraitRintTwoMerge>((RegTensor<T2>&)vreg_x_exp_fp8_1, vreg_x_exp_6, preg_135);
        Add(vreg_x_sum_4, vreg_x_exp_5, vreg_x_sum_4, preg_134);
        FusedExpSub(vreg_x_exp_4, vreg_x_f32_4, max0, preg_134);
        Cast<T2, T, castTraitRintThreeMerge>((RegTensor<T2>&)vreg_x_exp_fp8_1, vreg_x_exp_7, preg_135);
        Gather(vreg_x_exp_f8_pack_1, vreg_x_exp_fp8_1, idx_nd2nz);
        StoreAlign<T2, MicroAPI::DataCopyMode::DATA_BLOCK_COPY, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
            ((__ubuf__ T2*&)x_exp_1), vreg_x_exp_f8_pack_1, blockStride, repeatStride, preg_134);
        Add(vreg_x_sum_4, vreg_x_exp_6, vreg_x_sum_4, preg_134);
        FusedExpSub(vreg_x_exp_5, vreg_x_f32_5, max0, preg_134);
        Cast<T2, T, castTraitRintZero>(vreg_x_exp_fp8_0, vreg_x_exp_0, preg_135);
        Add(vreg_x_sum_4, vreg_x_exp_7, vreg_x_sum_4, preg_134);
        FusedExpSub(vreg_x_exp_6, vreg_x_f32_6, max0, preg_134);
        Cast<T2, T, castTraitRintOneMerge>((RegTensor<T2>&)vreg_x_exp_fp8_0, vreg_x_exp_1, preg_135);
        Add(vreg_x_sum_0, vreg_x_exp_0, vreg_x_sum_0, preg_134);
        FusedExpSub(vreg_x_exp_7, vreg_x_f32_7, max0, preg_134);
        Cast<T2, T, castTraitRintTwoMerge>((RegTensor<T2>&)vreg_x_exp_fp8_0, vreg_x_exp_2, preg_135);
        Add(vreg_x_sum_0, vreg_x_exp_1, vreg_x_sum_0, preg_134);
        Cast<T2, T, castTraitRintThreeMerge>((RegTensor<T2>&)vreg_x_exp_fp8_0, vreg_x_exp_3, preg_135);
        Gather(vreg_x_exp_f8_pack_0, vreg_x_exp_fp8_0, idx_nd2nz);
        StoreAlign<T2, MicroAPI::DataCopyMode::DATA_BLOCK_COPY, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
            ((__ubuf__ T2*&)x_exp), vreg_x_exp_f8_pack_0, blockStride, repeatStride, preg_134);
        Add(vreg_x_sum_0, vreg_x_exp_2, vreg_x_sum_0, preg_134);
        Cast<T2, T, castTraitRintZero>(vreg_x_exp_fp8_1, vreg_x_exp_4, preg_135);
        Add(vreg_x_sum_0, vreg_x_exp_3, vreg_x_sum_0, preg_134);
        Cast<T2, T, castTraitRintOneMerge>((RegTensor<T2>&)vreg_x_exp_fp8_1, vreg_x_exp_5, preg_135);
        Add(vreg_x_sum_4, vreg_x_exp_4, vreg_x_sum_4, preg_134);
        Cast<T2, T, castTraitRintTwoMerge>((RegTensor<T2>&)vreg_x_exp_fp8_1, vreg_x_exp_6, preg_135);
        Add(vreg_x_sum_4, vreg_x_exp_5, vreg_x_sum_4, preg_134);
        Cast<T2, T, castTraitRintThreeMerge>((RegTensor<T2>&)vreg_x_exp_fp8_1, vreg_x_exp_7, preg_135);
        Gather(vreg_x_exp_f8_pack_1, vreg_x_exp_fp8_1, idx_nd2nz);
        StoreAlign<T2, MicroAPI::DataCopyMode::DATA_BLOCK_COPY, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
            ((__ubuf__ T2*&)x_exp_1), vreg_x_exp_f8_pack_1, blockStride, repeatStride, preg_134);
        Add(vreg_x_sum_4, vreg_x_exp_6, vreg_x_sum_4, preg_134);
        Add(vreg_x_sum_4, vreg_x_exp_7, vreg_x_sum_4, preg_134);
    } else {
        for (uint16_t i0 = 0; i0 < loopNum; ++i0) {
            LoadAlign(vreg_x_f32_0, input_x_local_UB + i0 * m * 2);
            LoadAlign(vreg_x_f32_4, input_x_local_UB + i0 * m * 2 + 64);
            LoadAlign(vreg_x_f32_1, input_x_local_UB + ubN * m / 4 + i0 * m * 2);
            LoadAlign(vreg_x_f32_5, input_x_local_UB + ubN * m / 4 + i0 * m * 2 + 64);
            LoadAlign(vreg_x_f32_2, input_x_local_UB + ubN * m / 2 + i0 * m * 2);
            LoadAlign(vreg_x_f32_6, input_x_local_UB + ubN * m / 2 + i0 * m * 2 + 64);
            LoadAlign(vreg_x_f32_3, input_x_local_UB + ubN * m / 2 + ubN * m / 4 + i0 * m * 2);
            LoadAlign(vreg_x_f32_7, input_x_local_UB + ubN * m / 2 + ubN * m / 4 + i0 * m * 2 + 64);

            Muls(vreg_x_f32_0, vreg_x_f32_0, dScale, preg_108);
            Muls(vreg_x_f32_1, vreg_x_f32_1, dScale, preg_108);
            Muls(vreg_x_f32_2, vreg_x_f32_2, dScale, preg_108);
            Muls(vreg_x_f32_3, vreg_x_f32_3, dScale, preg_108);

            FusedExpSub(vreg_x_exp_0, vreg_x_f32_0, max0, preg_134);
            FusedExpSub(vreg_x_exp_1, vreg_x_f32_1, max0, preg_134);
            FusedExpSub(vreg_x_exp_2, vreg_x_f32_2, max0, preg_134);
            FusedExpSub(vreg_x_exp_3, vreg_x_f32_3, max0, preg_134);

            Cast<T2, T, castTraitRintZero>(vreg_x_exp_fp8_0, vreg_x_exp_0, preg_135);
            Add(vreg_x_sum_0, vreg_x_exp_0, vreg_x_sum_0, preg_134);

            Cast<T2, T, castTraitRintOneMerge>((RegTensor<T2>&)vreg_x_exp_fp8_0, vreg_x_exp_1, preg_135);
            Add(vreg_x_sum_0, vreg_x_exp_1, vreg_x_sum_0, preg_134);

            Cast<T2, T, castTraitRintTwoMerge>((RegTensor<T2>&)vreg_x_exp_fp8_0, vreg_x_exp_2, preg_135);
            Add(vreg_x_sum_0, vreg_x_exp_2, vreg_x_sum_0, preg_134);

            Cast<T2, T, castTraitRintThreeMerge>((RegTensor<T2>&)vreg_x_exp_fp8_0, vreg_x_exp_3, preg_135);
            Add(vreg_x_sum_0, vreg_x_exp_3, vreg_x_sum_0, preg_134);

            Gather(vreg_x_exp_f8_pack_0, vreg_x_exp_fp8_0, idx_nd2nz);
            StoreAlign<T2, MicroAPI::DataCopyMode::DATA_BLOCK_COPY, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                ((__ubuf__ T2*&)x_exp), vreg_x_exp_f8_pack_0, blockStride, repeatStride, preg_134);

            Muls(vreg_x_f32_4, vreg_x_f32_4, dScale, preg_108);
            Muls(vreg_x_f32_5, vreg_x_f32_5, dScale, preg_108);
            Muls(vreg_x_f32_6, vreg_x_f32_6, dScale, preg_108);
            Muls(vreg_x_f32_7, vreg_x_f32_7, dScale, preg_108);

            FusedExpSub(vreg_x_exp_4, vreg_x_f32_4, max0, preg_134);
            FusedExpSub(vreg_x_exp_5, vreg_x_f32_5, max0, preg_134);
            FusedExpSub(vreg_x_exp_6, vreg_x_f32_6, max0, preg_134);
            FusedExpSub(vreg_x_exp_7, vreg_x_f32_7, max0, preg_134); // vreg_x_exp_i softmax分子

            Cast<T2, T, castTraitRintZero>(vreg_x_exp_fp8_1, vreg_x_exp_4, preg_135);
            Add(vreg_x_sum_4, vreg_x_exp_4, vreg_x_sum_4, preg_134);

            Cast<T2, T, castTraitRintOneMerge>((RegTensor<T2>&)vreg_x_exp_fp8_1, vreg_x_exp_5, preg_135);
            Add(vreg_x_sum_4, vreg_x_exp_5, vreg_x_sum_4, preg_134);

            Cast<T2, T, castTraitRintTwoMerge>((RegTensor<T2>&)vreg_x_exp_fp8_1, vreg_x_exp_6, preg_135);
            Add(vreg_x_sum_4, vreg_x_exp_6, vreg_x_sum_4, preg_134);

            Cast<T2, T, castTraitRintThreeMerge>((RegTensor<T2>&)vreg_x_exp_fp8_1, vreg_x_exp_7, preg_135);
            Add(vreg_x_sum_4, vreg_x_exp_7, vreg_x_sum_4, preg_134);

            Gather(vreg_x_exp_f8_pack_1, vreg_x_exp_fp8_1, idx_nd2nz);
            StoreAlign<T2, MicroAPI::DataCopyMode::DATA_BLOCK_COPY, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                ((__ubuf__ T2*&)x_exp_1), vreg_x_exp_f8_pack_1, blockStride, repeatStride, preg_134);
        }
    }
    Add(vreg_x_sum_0, vreg_x_sum_0, vreg_x_sum_4, preg_134);

    RegTensor<float> vreg_l0;
    if (subLoop == 0) {
        LoadAlign(vreg_l0, new_global_sum);
        StoreAlign<T, MicroAPI::StoreDist::DIST_NORM_B32>((__ubuf__ T*&)pre_loop_sum, vreg_l0, preg_134);
        Mul(vreg_l0, vreg_x_max_f32_b, vreg_l0, preg_134);
        Add(vreg_l0, vreg_l0, vreg_x_sum_0, preg_134);
        StoreAlign<T, MicroAPI::StoreDist::DIST_NORM_B32>((__ubuf__ T*&)new_global_sum, vreg_l0, preg_134);
        StoreAlign<T, MicroAPI::StoreDist::DIST_NORM_B32>((__ubuf__ T*&)first_loop_sum, vreg_x_sum_0, preg_134);
    } else {
        RegTensor<float> vreg_l1;
        LoadAlign(vreg_l0, first_loop_sum);
        LoadAlign(vreg_l1, pre_loop_sum);
        Mul(vreg_l0, vreg_subloop_update, vreg_l0, preg_134);
        Add(vreg_x_sum_0, vreg_l0, vreg_x_sum_0, preg_134);
        Mul(vreg_l1, vreg_x_max_f32_b, vreg_l1, preg_134);
        Add(vreg_l0, vreg_x_sum_0, vreg_l1, preg_134);
        StoreAlign<T, MicroAPI::StoreDist::DIST_NORM_B32>((__ubuf__ T*&)new_global_sum, vreg_l0, preg_134);
        // pscale update
        RegTensor<bfloat16_t> vreg_p_scale_bf16_0;
        RegTensor<fp8_e8m0_t> vreg_p_scale_f8e8m0;
        Cast<bfloat16_t, T, castTraitRintZero>(vreg_p_scale_bf16_0, vreg_subloop_update, preg_135);
        Cast<bfloat16_t, T, castTraitRintOneMerge>(vreg_p_scale_bf16_0, vreg_subloop_update, preg_135);
        Cast<fp8_e8m0_t, bfloat16_t, castTraitNoneZero>(vreg_p_scale_f8e8m0, vreg_p_scale_bf16_0, preg_108);
        StoreAlign<fp8_e8m0_t, MicroAPI::StoreDist::DIST_PACK_B16>(((__ubuf__ fp8_e8m0_t*&)pScaleSubLoop0),
                                                                   vreg_p_scale_f8e8m0, preg_108);
    }
}

template <typename T, typename T2, bool hasAtten = false, uint16_t ubN = 128>
__aicore__ inline void ProcessVec1DnUpdateMxfp8(
    const LocalTensor<T2>& dstTensor, const LocalTensor<T>& expSumTensor, const LocalTensor<T>& maxTensor,
    const LocalTensor<T>& srcTensor, const LocalTensor<T>& expMaxTensor, const LocalTensor<uint8_t>& vselrIndexesBuf,
    const uint32_t m, const uint32_t n, const uint32_t originN, const T scale, float deScaleQK, float pScale,
    const T minValue, float keepProb, const LocalTensor<float>& preLoopMaxTensor,
    const LocalTensor<float>& preLoopSumTensor, const LocalTensor<float>& firstLoopSumTensor, int32_t subLoop,
    const LocalTensor<fp8_e8m0_t>& pScaleSubLoop0Tensor, int64_t maskLine)
{
    __ubuf__ T2* x_exp = (__ubuf__ T2*)dstTensor.GetPhyAddr();
    __ubuf__ float* input_x_local_UB = (__ubuf__ T*)srcTensor.GetPhyAddr();
    __ubuf__ float* exp_max_fp32 = (__ubuf__ T*)expMaxTensor.GetPhyAddr();
    __ubuf__ float* new_global_sum = (__ubuf__ T*)expSumTensor.GetPhyAddr();
    __ubuf__ float* new_global_max = (__ubuf__ T*)maxTensor.GetPhyAddr();
    __ubuf__ float* pre_loop_max = (__ubuf__ T*)preLoopMaxTensor.GetPhyAddr();
    __ubuf__ float* pre_loop_sum = (__ubuf__ T*)preLoopSumTensor.GetPhyAddr();
    __ubuf__ float* first_loop_sum = (__ubuf__ T*)firstLoopSumTensor.GetPhyAddr();
    __ubuf__ fp8_e8m0_t* pScaleSubLoop0Ub = (__ubuf__ fp8_e8m0_t*)pScaleSubLoop0Tensor.GetPhyAddr();
    __ubuf__ uint8_t* indexesUb = nullptr;
    __ubuf__ uint8_t* indexesPScaleUb = nullptr;
    float dScale;
    uint32_t blockStride;
    uint32_t repeatStride;
    if constexpr (IsSameType<T2, fp8_e5m2_t>::value || IsSameType<T2, fp8_e4m3fn_t>::value ||
                  IsSameType<T2, hifloat8_t>::value) {
        dScale = scale * deScaleQK;
        blockStride = ubN >> 2 | 0x1;
        repeatStride = 2;
        indexesUb = (__ubuf__ uint8_t*)vselrIndexesBuf.GetPhyAddr();
    } else {
        dScale = scale;
        blockStride = ubN >> 1 | 0x1;
        repeatStride = 1;
    }

    if constexpr (!hasAtten && (ubN == 128 || ubN == 256) && IsSameType<T, float>::value &&
                  IsSameType<T2, fp8_e4m3fn_t>::value) {
        if (originN == ubN) {
            ProcessVec1DnUpdateMxfp8VF<T, T2, hasAtten, ubN, true>(
                x_exp, input_x_local_UB, exp_max_fp32, new_global_sum, new_global_max, indexesUb, pScaleSubLoop0Ub, m,
                n, ubN, scale, deScaleQK, pScale, minValue, keepProb, dScale, blockStride, repeatStride, pre_loop_max,
                pre_loop_sum, first_loop_sum, subLoop, maskLine);
            return;
        }
    }
    ProcessVec1DnUpdateMxfp8VF<T, T2, hasAtten, ubN>(
        x_exp, input_x_local_UB, exp_max_fp32, new_global_sum, new_global_max, indexesUb, pScaleSubLoop0Ub, m, n,
        originN, scale, deScaleQK, pScale, minValue, keepProb, dScale, blockStride, repeatStride, pre_loop_max,
        pre_loop_sum, first_loop_sum, subLoop, maskLine);
}

/*
 * @ingroup ProcessVec1Vf
 * @brief compute max = reducemax, exp(x-max)/sum(exp(x-max))
 * @param [out] dstTensor, output LocalTensor
 * @param [out] expSumTensor, out sum(exp(x-max)) of last axis
 * @param [out] maxTensor, out max value of last axis
 * @param [in] srcTensor, input LocalTensor
 * @param [out] expMaxTensor, output expmax LocalTensor
 * @param [in] sharedTmpBuffer, input local temporary Tensor
 * @param [in] m, input rows
 * @param [in] n, input colums, should be 256 bytes aligned, the value is originN aligned to 64
 * @param [in] originN, input origin colums, support range: 0 < originN <= 128
 * @param [in] scale, scale value
 * @param [in] minValue, minimum value
 * @param [in] isUpdate, enable flash mode
 * @param [in] oriNRange, originN range
 */

// ==================== Broadcast sum/max (used by mxfp8 BroadCastAndCopyOut) ====================
template <typename T>
__simd_vf__ inline void BroadCastMaxSumVF(__ubuf__ float* out_ub, __ubuf__ float* ori_ub, const uint16_t loopM)
{
    RegTensor<float> broadcast_reg;
    MaskReg preg_all = CreateMask<T, MaskPattern::ALL>();
    for (uint16_t i = 0; i < loopM; ++i) {
        LoadAlign<T, MicroAPI::LoadDist::DIST_E2B_B32>(broadcast_reg, ori_ub + i * 8);
        StoreAlign<T, MicroAPI::StoreDist::DIST_NORM_B32>((__ubuf__ T*&)out_ub + i * 64, broadcast_reg, preg_all);
    }
}

template <typename T>
__aicore__ inline void BroadcastMaxSum(const LocalTensor<T>& outTensor, const LocalTensor<T>& oriTensor,
                                       uint32_t vecS1RealSize)
{
    __ubuf__ float* out_ub = (__ubuf__ T*)outTensor.GetPhyAddr();
    __ubuf__ float* ori_ub = (__ubuf__ T*)oriTensor.GetPhyAddr();

    // Align8, broadcast one element to 8 elements, one register can store 64 elements,
    // so we can handle 64 / 8 = 8 elements per loop.
    uint16_t loopM = (vecS1RealSize + 7) >> 3;
    BroadCastMaxSumVF<T>(out_ub, ori_ub, loopM);
}

template <typename T, typename T2, bool isUpdate = false, bool hasAtten = false, uint16_t ubN = 256>
__aicore__ inline void ProcessVec1VfDnMxfp8(
    const LocalTensor<T2>& dstTensor, const LocalTensor<T>& expSumTensor, const LocalTensor<T>& maxTensor,
    const LocalTensor<T>& srcTensor, const LocalTensor<T>& expMaxTensor, const LocalTensor<uint8_t>& vselrIndexesBuf,
    const LocalTensor<fp8_e8m0_t>& pScaleSubLoop0Tensor, const uint32_t m, const uint32_t n, const uint32_t originN,
    const T scale, float deScaleQK, float pScale, const T minValue, float keepProb,
    const LocalTensor<T>& preLoopMaxTensor, const LocalTensor<T>& preLoopSumTensor,
    const LocalTensor<T>& firstLoopSumTensor, int32_t subLoop, int64_t maskLine)
{
    if constexpr (!isUpdate) {
        LocalTensor<uint8_t> indexesTensor;
        if constexpr (IsSameType<T2, fp8_e5m2_t>::value || IsSameType<T2, fp8_e4m3fn_t>::value ||
                      IsSameType<T2, hifloat8_t>::value) {
            indexesTensor = vselrIndexesBuf;
        }
        ProcessVec1DnNoUpdateMxfp8<T, T2, hasAtten, ubN>(dstTensor, expSumTensor, maxTensor, srcTensor, expMaxTensor,
                                                         indexesTensor, m, n, originN, scale, deScaleQK, pScale,
                                                         minValue, keepProb, subLoop, pScaleSubLoop0Tensor, maskLine);
    } else {
        LocalTensor<uint8_t> indexesTensor;
        if constexpr (IsSameType<T2, fp8_e5m2_t>::value || IsSameType<T2, fp8_e4m3fn_t>::value ||
                      IsSameType<T2, hifloat8_t>::value) {
            indexesTensor = vselrIndexesBuf;
        }
        ProcessVec1DnUpdateMxfp8<T, T2, hasAtten, ubN>(dstTensor, expSumTensor, maxTensor, srcTensor, expMaxTensor,
                                                       indexesTensor, m, n, originN, scale, deScaleQK, pScale, minValue,
                                                       keepProb, preLoopMaxTensor, preLoopSumTensor, firstLoopSumTensor,
                                                       subLoop, pScaleSubLoop0Tensor, maskLine);
    }
}

} // namespace FaVectorApi
#endif // VF_MUL_SEL_SOFTMAXFLASHV2_CAST_NZ_DN_MXFP8_ARCH92_H_
