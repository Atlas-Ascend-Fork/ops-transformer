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
 * \file vf_anti_quant_compute_p_ds.h
 */
#ifndef MY_ANTI_QUANT_COMPUTE_P_DS_INTERFACE_H_
#define MY_ANTI_QUANT_COMPUTE_P_DS_INTERFACE_H_
#include "kernel_tensor.h"

namespace AscendC {
#ifndef __CCE_KT_TEST__
using namespace Reg;
constexpr static AscendC::Reg::CastTrait castTraitB322B8Three = {
    AscendC::Reg::RegLayout::THREE,
    AscendC::Reg::SatMode::SAT,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_ROUND,
};
constexpr static AscendC::Reg::CastTrait castTraitB322B8Two = {
    AscendC::Reg::RegLayout::TWO,
    AscendC::Reg::SatMode::SAT,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_ROUND,
};
constexpr static AscendC::Reg::CastTrait castTraitB322B8One = {
    AscendC::Reg::RegLayout::ONE,
    AscendC::Reg::SatMode::SAT,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_ROUND,
};
constexpr static AscendC::Reg::CastTrait castTraitB322B8Zero = {
    AscendC::Reg::RegLayout::ZERO,
    AscendC::Reg::SatMode::SAT,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_ROUND,
};

struct PackedPdsRows {
    RegTensor<hifloat8_t> row0, row1, row2, row3;
};

struct PdsRowRegs {
    RegTensor<float> sp[4], dps[4];
    PackedPdsRows packedP, packedDs;
};

__simd_callee__ inline void ScatterPackedFp8Rows(PackedPdsRows& packed, __ubuf__ uint8_t* output,
                                                 RegTensor<float>& row0, RegTensor<float>& row1, RegTensor<float>& row2,
                                                 RegTensor<float>& row3, RegTensor<uint16_t>& permutation,
                                                 MaskReg& floatMask, MaskReg& byteMask)
{
    Cast<hifloat8_t, float, castTraitB322B8Zero>(packed.row0, row0, floatMask);
    Cast<hifloat8_t, float, castTraitB322B8Zero>(packed.row1, row1, floatMask);
    Cast<hifloat8_t, float, castTraitB322B8Two>(packed.row2, row2, floatMask);
    Cast<hifloat8_t, float, castTraitB322B8Two>(packed.row3, row3, floatMask);

    Or((RegTensor<uint8_t>&)packed.row0, (RegTensor<uint8_t>&)packed.row0, (RegTensor<uint8_t>&)packed.row2, byteMask);
    Or((RegTensor<uint8_t>&)packed.row1, (RegTensor<uint8_t>&)packed.row1, (RegTensor<uint8_t>&)packed.row3, byteMask);

    Interleave((RegTensor<half>&)packed.row0, (RegTensor<half>&)packed.row1, (RegTensor<half>&)packed.row0,
               (RegTensor<half>&)packed.row1);

    DataCopyScatter(output, (RegTensor<uint8_t>&)packed.row0, permutation, byteMask);
    DataCopyScatter(output + 512, (RegTensor<uint8_t>&)packed.row1, permutation, byteMask);
}

template <bool upperHalf>
__simd_callee__ inline void ComputePdsRows(PdsRowRegs& rows, uint64_t sp, uint64_t dpds, uint16_t i, float ss,
                                           RegTensor<float>& vreg_max, RegTensor<float>& vreg_dps,
                                           RegTensor<float>& vreg_d, RegTensor<uint16_t>& vreg_perm, MaskReg& preg_all,
                                           MaskReg& preg_all8)
{
    constexpr uint32_t firstRow = upperHalf ? 4 : 0;
    constexpr uint32_t outputOffset = upperHalf ? 128 : 0;
    DataCopy(rows.sp[0], (__ubuf__ float*)sp + (i + firstRow + 0) * 128);
    DataCopy(rows.sp[1], (__ubuf__ float*)sp + (i + firstRow + 1) * 128);
    DataCopy(rows.sp[2], (__ubuf__ float*)sp + (i + firstRow + 2) * 128);
    DataCopy(rows.sp[3], (__ubuf__ float*)sp + (i + firstRow + 3) * 128);

    Muls(rows.sp[0], rows.sp[0], ss, preg_all);
    Muls(rows.sp[1], rows.sp[1], ss, preg_all);
    Muls(rows.sp[2], rows.sp[2], ss, preg_all);
    Muls(rows.sp[3], rows.sp[3], ss, preg_all);
    if constexpr (upperHalf) {
        FusedExpSub(rows.sp[0], rows.sp[0], vreg_max, preg_all);
        FusedExpSub(rows.sp[1], rows.sp[1], vreg_max, preg_all);
        FusedExpSub(rows.sp[2], rows.sp[2], vreg_max, preg_all);
        FusedExpSub(rows.sp[3], rows.sp[3], vreg_max, preg_all);
    } else {
        ExpSub(rows.sp[0], rows.sp[0], vreg_max, preg_all);
        ExpSub(rows.sp[1], rows.sp[1], vreg_max, preg_all);
        ExpSub(rows.sp[2], rows.sp[2], vreg_max, preg_all);
        ExpSub(rows.sp[3], rows.sp[3], vreg_max, preg_all);
    }
    ScatterPackedFp8Rows(rows.packedP, (__ubuf__ uint8_t*)sp + i * 512 + outputOffset, rows.sp[0], rows.sp[1],
                         rows.sp[2], rows.sp[3], vreg_perm, preg_all, preg_all8);
    DataCopy(rows.dps[0], (__ubuf__ float*)dpds + (i + firstRow + 0) * 128);
    DataCopy(rows.dps[1], (__ubuf__ float*)dpds + (i + firstRow + 1) * 128);
    DataCopy(rows.dps[2], (__ubuf__ float*)dpds + (i + firstRow + 2) * 128);
    DataCopy(rows.dps[3], (__ubuf__ float*)dpds + (i + firstRow + 3) * 128);

    FusedMulDstAdd(rows.dps[0], vreg_dps, vreg_d, preg_all);
    FusedMulDstAdd(rows.dps[1], vreg_dps, vreg_d, preg_all);
    FusedMulDstAdd(rows.dps[2], vreg_dps, vreg_d, preg_all);
    FusedMulDstAdd(rows.dps[3], vreg_dps, vreg_d, preg_all);

    Mul(rows.dps[0], rows.dps[0], rows.sp[0], preg_all);
    Mul(rows.dps[1], rows.dps[1], rows.sp[1], preg_all);
    Mul(rows.dps[2], rows.dps[2], rows.sp[2], preg_all);
    Mul(rows.dps[3], rows.dps[3], rows.sp[3], preg_all);
    ScatterPackedFp8Rows(rows.packedDs, (__ubuf__ uint8_t*)dpds + i * 512 + outputOffset, rows.dps[0], rows.dps[1],
                         rows.dps[2], rows.dps[3], vreg_perm, preg_all, preg_all8);
}

template <bool doubleLine>
__aicore__ inline void ComputePDS_VF_unalign(uint64_t sp, uint64_t dpds, uint64_t perm_ub, uint64_t max, uint64_t sum,
                                             uint64_t d, uint16_t srcM, uint16_t srcN, float ss, float dps,
                                             float pscale, float dscale)
{
    float dscale_neg = (float)(-1.0) * dscale;
    uint32_t tailN32 = static_cast<uint32_t>(srcN);
    __VEC_SCOPE__
    {
        MaskReg preg_all = UpdateMask<float>(tailN32);
        MaskReg preg_all8 = CreateMask<uint8_t, MaskPattern::ALL>();
        RegTensor<float> vreg_d, vreg_max, vreg_sum, vreg_dps, vreg_ps;
        PdsRowRegs rows;
        RegTensor<uint16_t> vreg_perm;
        DataCopy(vreg_d, (__ubuf__ float*)d);
        DataCopy(vreg_max, (__ubuf__ float*)max);
        DataCopy(vreg_sum, (__ubuf__ float*)sum);
        DataCopy(vreg_perm, (__ubuf__ uint16_t*)perm_ub);

        // (max + log(sum) + log(ps)
        Duplicate(vreg_ps, pscale, preg_all);
        Log(vreg_ps, vreg_ps, preg_all);

        Log(vreg_sum, vreg_sum, preg_all);
        Add(vreg_max, vreg_max, vreg_sum, preg_all);
        Add(vreg_max, vreg_max, vreg_ps, preg_all);

        Muls(vreg_d, vreg_d, dscale_neg, preg_all);
        Duplicate(vreg_dps, dps, preg_all);
        Muls(vreg_dps, vreg_dps, dscale, preg_all);
        for (uint16_t i = 0; i < srcM; i += 8) {
            ComputePdsRows<false>(rows, sp, dpds, i, ss, vreg_max, vreg_dps, vreg_d, vreg_perm, preg_all, preg_all8);
        }

        LocalMemBar<MemType::VEC_LOAD, MemType::VEC_STORE>();

        for (uint16_t i = 0; i < srcM; i += 8) {
            ComputePdsRows<true>(rows, sp, dpds, i, ss, vreg_max, vreg_dps, vreg_d, vreg_perm, preg_all, preg_all8);
        }
    }
}

template <typename T>
__aicore__ inline void ComputePDS(const LocalTensor<T>& spTensor, const LocalTensor<T>& dpdsTensor,
                                  const LocalTensor<uint16_t>& permTensor, const LocalTensor<T>& maxTensor,
                                  const LocalTensor<T>& sumTensor, const LocalTensor<T>& dTensor, uint16_t srcM,
                                  uint16_t srcN, float ss, float dps, float pscale, float dscale)
{
    uint64_t sp = spTensor.GetPhyAddr();
    uint64_t dpds = dpdsTensor.GetPhyAddr();
    uint64_t perm_ub = permTensor.GetPhyAddr();
    uint64_t max = maxTensor.GetPhyAddr();
    uint64_t sum = sumTensor.GetPhyAddr();
    uint64_t d = dTensor.GetPhyAddr();
    ComputePDS_VF_unalign<true>(sp, dpds, perm_ub, max, sum, d, srcM, srcN, ss, dps, pscale, dscale);
}

#else
template <typename T>
__aicore__ inline void ComputePDS(const LocalTensor<T>& spTensor, const LocalTensor<T>& dpdsTensor,
                                  const LocalTensor<uint16_t>& permTensor, const LocalTensor<T>& maxTensor,
                                  const LocalTensor<T>& sumTensor, const LocalTensor<T>& dTensor, uint16_t srcM,
                                  uint16_t srcN, float ss, float dps, float pscale, float dscale)
{}
#endif
} // namespace AscendC

#endif // MY_ANTI_QUANT_COMPUTE_P_DS_INTERFACE_H_
