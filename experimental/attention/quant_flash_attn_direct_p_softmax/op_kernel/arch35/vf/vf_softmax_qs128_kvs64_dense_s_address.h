/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the CANN Open Software License Agreement Version 2.0.
 */
#ifndef QFA_DIRECT_P_SOFTMAX_OP_KERNEL_ARCH35_VF_VF_SOFTMAX_QS128_KVS64_DENSE_S_ADDRESS_H_
#define QFA_DIRECT_P_SOFTMAX_OP_KERNEL_ARCH35_VF_VF_SOFTMAX_QS128_KVS64_DENSE_S_ADDRESS_H_

#include "../cra_config.h"
#if CRA_DENSE64_ADDRESS_ABI_ENABLE
#include "vf_softmax_qs128_kvs64_dense_s_static.h"

namespace Mxfp4Api {

template <uint16_t Quarter, uint32_t PQuarterStrideBytes, uint32_t PsQuarterStrideBytes, uint32_t PsDeltaBytes,
          uint32_t IndexDeltaBytes, uint32_t CommonViewBytes>
__simd_vf__ inline void softmax_with_group_max_qs128_kvs64_dense_s_address_vf(__ubuf__ uint8_t* commonBase,
                                                                              __ubuf__ half* s, const half dScale,
                                                                              __ubuf__ half* fixedGmax)
{
    static_assert(Quarter < 2U, "Address VF requires quarter0/1");
    static_assert(PQuarterStrideBytes == 256U && PsQuarterStrideBytes == 1280U && PsDeltaBytes == 51200U &&
                      IndexDeltaBytes == 89344U && CommonViewBytes == 89600U,
                  "Recheck the shared P-to-index byte view layout");
    static_assert(Quarter * PQuarterStrideBytes + 32768U <= CommonViewBytes &&
                      PsDeltaBytes + (Quarter + 1U) * PsQuarterStrideBytes <= CommonViewBytes &&
                      IndexDeltaBytes + 256U <= CommonViewBytes,
                  "Derived accesses exceed common byte view");
    static_assert(CRA_FIXPIPE_AFFINE_ENABLE == 1 && CRA_DENSE64_STATIC_GROUP_ENABLE == 1 &&
                      CRA_DENSE64_TRIM_LOOKAHEAD_ENABLE == 1 && CRA_KV_PARTIAL_PV_DENSE_FIXCFG_ENABLE == 1,
                  "Address VF requires the affine winning Dense64 stack");
    using T = half;
    using T2 = uint8_t;
    constexpr uint16_t S2Base = 64U;
    constexpr uint16_t S1Base = 128U;
    constexpr bool clear_gmax = true;
    constexpr bool updateGmax = false;
    constexpr bool fusePscale = true;
#if CRA_PS_SEPARATE_VF_ENABLE
    constexpr bool storeRawK = false;
#endif
    constexpr bool tileReadyRawK = false;
    __ubuf__ T2* pDest = commonBase + Quarter * (CRA_DENSE64_COMPACT_P_ENABLE ? 4096U : PQuarterStrideBytes);
    __ubuf__ uint8_t* psDest = commonBase + PsDeltaBytes + Quarter * PsQuarterStrideBytes;
    __ubuf__ uint8_t* indexesUb = commonBase + IndexDeltaBytes;
    __ubuf__ T* local_group_max = nullptr;
    __ubuf__ T* global_max = nullptr;
#if CRA_FIXPIPE_SCALE_VECTOR_ENABLE
    const T linearScale = static_cast<T>(static_cast<float>(dScale) * V19_2_LINEAR_A);
    const T v20GroupScale = static_cast<T>(static_cast<float>(linearScale) * V19_2_INV_GROUP_STEP);
#else
    const T linearScale = static_cast<T>(1);
#endif

    static_assert(S2Base == 64 && S1Base == 128, "Dense S requires Q128/KV64 VF shape");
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

    // ====================== 掩码定义 ======================
    MaskReg preg_all_16bit = CreateMask<uint16_t, MaskPattern::ALL>();
    MaskReg preg_all_8bit = CreateMask<uint8_t, MaskPattern::ALL>();
    MaskReg preg_vl128 = CreateMask<uint8_t, MaskPattern::VL128>();
    MaskReg preg_vl128_not;
    MaskNot(preg_vl128_not, preg_vl128, preg_all_8bit);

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
        LoadAlign(src_c0, s + (iter * S1Base * ROW_SUB_LOOP + 0 * S1Base));
        LoadAlign(src_c1, s + (iter * S1Base * ROW_SUB_LOOP + 1 * S1Base));
        LoadAlign(src_c2, s + (iter * S1Base * ROW_SUB_LOOP + 2 * S1Base));
        LoadAlign(src_c3, s + (iter * S1Base * ROW_SUB_LOOP + 3 * S1Base));

        Max(src_c0, src_c0, src_c1, preg_all_16bit);
        Max(src_c2, src_c2, src_c3, preg_all_16bit);
        Max(curr_group_max, curr_group_max, src_c0, preg_all_16bit);
        Max(curr_group_max, curr_group_max, src_c2, preg_all_16bit);
    }

    Duplicate(zero_reg, ZERO_VALUE);
    // V5: save the original integer exponent k for Pscale and history rescale.
#if CRA_V20_ENABLE
#if CRA_FIXPIPE_SCALE_VECTOR_ENABLE
    Muls(curr_group_max, curr_group_max, v20GroupScale, preg_all_16bit);
#else
    Muls(curr_group_max, curr_group_max, dScale, preg_all_16bit);
#endif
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

    // Two fixed groups share current maximum and PS carry by reference.
    craDense64StaticGroup<0, T, T2, S1Base, updateGmax, fusePscale,
#if CRA_PS_SEPARATE_VF_ENABLE
                          storeRawK,
#else
                                  false,
#endif
                          tileReadyRawK, CRA_DENSE64_COMPACT_P_ENABLE>(
#if CRA_FIXPIPE_SCALE_VECTOR_ENABLE
        pDest, s, local_group_max, global_max, psDest, v20GroupScale, linearScale,
#else
                pDest, s, local_group_max, global_max, psDest, dScale, linearScale,
#endif
        src_c0, src_c1, src_c2, src_c3, src_n0, src_n1, src_n2, src_n3, curr_group_max, next_group_max, group_gmax,
        fixedAdjusted, psExponent, idx_nd2nz, psCarry, psOdd, quant_0, quant_1, quant_2, quant_3, preg_all_16bit,
        preg_all_8bit, preg_vl128, preg_vl128_not);
    craDense64StaticGroup<1, T, T2, S1Base, updateGmax, fusePscale,
#if CRA_PS_SEPARATE_VF_ENABLE
                          storeRawK,
#else
                                  false,
#endif
                          tileReadyRawK, CRA_DENSE64_COMPACT_P_ENABLE>(
#if CRA_FIXPIPE_SCALE_VECTOR_ENABLE
        pDest, s, local_group_max, global_max, psDest, v20GroupScale, linearScale,
#else
                pDest, s, local_group_max, global_max, psDest, dScale, linearScale,
#endif
        src_c0, src_c1, src_c2, src_c3, src_n0, src_n1, src_n2, src_n3, curr_group_max, next_group_max, group_gmax,
        fixedAdjusted, psExponent, idx_nd2nz, psCarry, psOdd, quant_0, quant_1, quant_2, quant_3, preg_all_16bit,
        preg_all_8bit, preg_vl128, preg_vl128_not);
}

template <uint16_t Quarter, uint32_t PQuarterStrideBytes, uint32_t PsQuarterStrideBytes, uint32_t PsDeltaBytes,
          uint32_t IndexDeltaBytes, uint32_t CommonViewBytes>
__aicore__ inline void softmaxWithGroupMaxQs128Kvs64DenseSAddressCallVF(const LocalTensor<uint8_t>& commonView,
                                                                        const LocalTensor<half>& srcTensor,
                                                                        const half scale,
                                                                        const LocalTensor<half>& fixedGmaxTensor)
{
    softmax_with_group_max_qs128_kvs64_dense_s_address_vf<Quarter, PQuarterStrideBytes, PsQuarterStrideBytes,
                                                          PsDeltaBytes, IndexDeltaBytes, CommonViewBytes>(
        (__ubuf__ uint8_t*)commonView.GetPhyAddr(), (__ubuf__ half*)srcTensor.GetPhyAddr(), scale,
        (__ubuf__ half*)fixedGmaxTensor.GetPhyAddr());
}

} // namespace Mxfp4Api
#endif
#endif
