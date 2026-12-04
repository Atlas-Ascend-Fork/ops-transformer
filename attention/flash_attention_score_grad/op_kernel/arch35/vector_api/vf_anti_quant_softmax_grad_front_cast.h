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
 * \file vf_anti_quant_softmax_grad_front_cast.h
 */
#ifndef MY_ANTI_QUANT_SOFTMAX_GRAD_CAST_INTERFACE_H_
#define MY_ANTI_QUANT_SOFTMAX_GRAD_CAST_INTERFACE_H_
#include "kernel_tensor.h"
#include "vf_common_utils.h"

namespace AscendC {
#ifndef __CCE_KT_TEST__
using namespace Reg;
constexpr static AscendC::Reg::CastTrait castTraitB82B32Three = {
    AscendC::Reg::RegLayout::THREE,
    AscendC::Reg::SatMode::UNKNOWN,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::UNKNOWN,
};
constexpr static AscendC::Reg::CastTrait castTraitB82B32Two = {
    AscendC::Reg::RegLayout::TWO,
    AscendC::Reg::SatMode::UNKNOWN,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::UNKNOWN,
};
constexpr static AscendC::Reg::CastTrait castTraitB82B32One = {
    AscendC::Reg::RegLayout::ONE,
    AscendC::Reg::SatMode::UNKNOWN,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::UNKNOWN,
};
constexpr static AscendC::Reg::CastTrait castTraitB82B32Zero = {
    AscendC::Reg::RegLayout::ZERO,
    AscendC::Reg::SatMode::UNKNOWN,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::UNKNOWN,
};
/* **************************************************************************************************

SoftmaxGradFrontCast *
************************************************************************************************* /

@INGROUP SoftmaxGradFrontCast
brief compute :sum = reducesum(cast(grad) * cast(x))
param [out] dstTensor output LocalTensor
param [in] gradTensor input grad LocalTensor
param [in] srcTensor input src LocalTensor
*/
template <typename T1, typename T, typename OUTDTYPE, uint32_t srcN>
__simd_vf__ inline void AntiQuantSoftmaxGradVF128(uint64_t dstLocalInt, uint64_t gradLocalInt, uint64_t srcLocalInt,
                                                  float scaleDx, uint32_t srcM, uint32_t reduceSize)
{
    RegTensor<T1> vregSrcFp8;
    RegTensor<OUTDTYPE> vregGradB16;

    RegTensor<T> vregSrc;
    RegTensor<T> vregSrc1;
    RegTensor<T> vregSrc2;
    RegTensor<T> vregSrc3;
    RegTensor<T> vregGrad;
    RegTensor<T> vregGrad1;
    RegTensor<T> vregMul;
    RegTensor<T> vregMul1;
    RegTensor<T> vregAdd;
    RegTensor<T> vregReduceSum;
    UnalignReg uregReduceSum;
    MaskReg pregFullExeB8 = CreateMask<T1, MaskPattern::ALL>();
    MaskReg pregFullExeB16 = CreateMask<OUTDTYPE, MaskPattern::ALL>();
    MaskReg pregTailExe = UpdateMask<T>(reduceSize);

    for (uint16_t m = 0; m < static_cast<uint16_t>(srcM); m++) {
        LoadAlign<T1, Reg::PostLiteral::POST_MODE_UPDATE>(vregSrcFp8, ((__ubuf__ T1*&)srcLocalInt), srcN);
        LoadAlign<OUTDTYPE, Reg::PostLiteral::POST_MODE_UPDATE>(vregGradB16, ((__ubuf__ OUTDTYPE*&)gradLocalInt), srcN);
        Cast<T, T1, castTraitB82B32Zero>(vregSrc, vregSrcFp8, pregFullExeB8);
        Cast<T, T1, castTraitB82B32One>(vregSrc1, vregSrcFp8, pregFullExeB8);
        Cast<T, T1, castTraitB82B32Two>(vregSrc2, vregSrcFp8, pregFullExeB8);
        Cast<T, T1, castTraitB82B32Three>(vregSrc3, vregSrcFp8, pregFullExeB8);
        Cast<T, OUTDTYPE, castTraitB162B32Even>(vregGrad, vregGradB16, pregFullExeB16);
        Cast<T, OUTDTYPE, castTraitB162B32Odd>(vregGrad1, vregGradB16, pregFullExeB16);
        Interleave(vregSrc, vregSrc2, vregSrc, vregSrc2);
        Interleave(vregSrc1, vregSrc3, vregSrc1, vregSrc3);
        Muls(vregSrc, vregSrc, scaleDx, pregTailExe);
        Muls(vregSrc1, vregSrc1, scaleDx, pregTailExe);
        Mul(vregMul, vregGrad, vregSrc, pregTailExe);
        Mul(vregMul1, vregGrad1, vregSrc1, pregTailExe);
        Add(vregAdd, vregMul, vregMul1, pregTailExe);
        ReduceSum(vregReduceSum, vregAdd, pregTailExe);
        vstus(uregReduceSum, 1, vregReduceSum, ((__ubuf__ float*&)dstLocalInt), POST_UPDATE);
    }
    vstas(uregReduceSum, ((__ubuf__ float*&)dstLocalInt), 0, POST_UPDATE);
}

constexpr uint32_t ANTI_QUANT_GRAD_BLOCK = 128;
constexpr uint32_t ANTI_QUANT_GRAD_ROW_STRIDE = 512;

// A packed FP8 register supplies four FP32 lanes. A gradient register supplies two.
template <typename T1, typename T, typename OUTDTYPE, uint32_t Blocks>
struct AntiQuantGradRow {
    static constexpr uint32_t FP8_PACKS = (Blocks + 1) / 2;
    RegTensor<T1> packedSource[FP8_PACKS];
    RegTensor<OUTDTYPE> packedGrad[Blocks];
    RegTensor<T> source[4 * FP8_PACKS];
    RegTensor<T> grad[2 * Blocks];
    RegTensor<T> product[2 * Blocks];
    RegTensor<T> pair[Blocks];
    RegTensor<T> left, right, sum, tail, reduced;
};

template <typename T1, typename T, typename OUTDTYPE, uint32_t Blocks, uint32_t Stride>
__simd_callee__ inline void LoadAntiQuantGradRow(AntiQuantGradRow<T1, T, OUTDTYPE, Blocks>& row, uint64_t* srcAddr,
                                                 uint64_t* gradAddr)
{
#pragma unroll
    for (uint32_t i = 0; i < row.FP8_PACKS; ++i) {
        LoadAlign<T1, Reg::PostLiteral::POST_MODE_UPDATE>(row.packedSource[i], ((__ubuf__ T1*&)srcAddr[i]), Stride);
    }
#pragma unroll
    for (uint32_t i = 0; i < Blocks; ++i) {
        LoadAlign<OUTDTYPE, Reg::PostLiteral::POST_MODE_UPDATE>(row.packedGrad[i], ((__ubuf__ OUTDTYPE*&)gradAddr[i]),
                                                                Stride);
    }
}

template <typename T1, typename T, typename OUTDTYPE, uint32_t Blocks>
__simd_callee__ inline void CastAntiQuantSources(AntiQuantGradRow<T1, T, OUTDTYPE, Blocks>& row, MaskReg& mask)
{
#pragma unroll
    for (uint32_t i = 0; i < row.FP8_PACKS; ++i) {
        Cast<T, T1, castTraitB82B32Zero>(row.source[4 * i], row.packedSource[i], mask);
        Cast<T, T1, castTraitB82B32One>(row.source[4 * i + 1], row.packedSource[i], mask);
        Cast<T, T1, castTraitB82B32Two>(row.source[4 * i + 2], row.packedSource[i], mask);
        Cast<T, T1, castTraitB82B32Three>(row.source[4 * i + 3], row.packedSource[i], mask);
    }
}

template <typename T1, typename T, typename OUTDTYPE, uint32_t Blocks>
__simd_callee__ inline void InterleaveAntiQuantSources(AntiQuantGradRow<T1, T, OUTDTYPE, Blocks>& row)
{
#pragma unroll
    for (uint32_t i = 0; i < row.FP8_PACKS; ++i) {
        Interleave(row.source[4 * i], row.source[4 * i + 2], row.source[4 * i], row.source[4 * i + 2]);
        Interleave(row.source[4 * i + 1], row.source[4 * i + 3], row.source[4 * i + 1], row.source[4 * i + 3]);
    }
}

template <typename T1, typename T, typename OUTDTYPE, uint32_t Blocks>
__simd_callee__ inline void CastAntiQuantGradients(AntiQuantGradRow<T1, T, OUTDTYPE, Blocks>& row, MaskReg& mask)
{
#pragma unroll
    for (uint32_t i = 0; i < Blocks; ++i) {
        Cast<T, OUTDTYPE, castTraitB162B32Even>(row.grad[2 * i], row.packedGrad[i], mask);
        Cast<T, OUTDTYPE, castTraitB162B32Odd>(row.grad[2 * i + 1], row.packedGrad[i], mask);
    }
}

template <typename T1, typename T, typename OUTDTYPE, uint32_t Blocks>
__simd_callee__ inline void ScaleAntiQuantSource(AntiQuantGradRow<T1, T, OUTDTYPE, Blocks>& row, float scale,
                                                 MaskReg& full, MaskReg& tail)
{
    constexpr uint32_t tailLane = 2 * (Blocks - 1);
#pragma unroll
    for (uint32_t i = 0; i < tailLane; ++i) {
        Muls(row.source[i], row.source[i], scale, full);
    }
    Muls(row.source[tailLane], row.source[tailLane], scale, tail);
    Muls(row.source[tailLane + 1], row.source[tailLane + 1], scale, tail);
}

template <typename T1, typename T, typename OUTDTYPE, uint32_t Blocks>
__simd_callee__ inline void MultiplyAntiQuantGrad(AntiQuantGradRow<T1, T, OUTDTYPE, Blocks>& row, MaskReg& full,
                                                  MaskReg& tail)
{
    constexpr uint32_t tailLane = 2 * (Blocks - 1);
#pragma unroll
    for (uint32_t i = 0; i < tailLane; ++i) {
        Mul(row.product[i], row.grad[i], row.source[i], full);
    }
    Mul(row.product[tailLane], row.grad[tailLane], row.source[tailLane], tail);
    Mul(row.product[tailLane + 1], row.grad[tailLane + 1], row.source[tailLane + 1], tail);
}

template <typename T1, typename T, typename OUTDTYPE, uint32_t Blocks>
__simd_callee__ inline void ReduceAntiQuantGrad(AntiQuantGradRow<T1, T, OUTDTYPE, Blocks>& row, MaskReg& full)
{
#pragma unroll
    for (uint32_t i = 0; i < Blocks; ++i) {
        Add(row.pair[i], row.product[2 * i], row.product[2 * i + 1], full);
    }

    Add(row.left, row.pair[0], row.pair[1], full);
    if constexpr (Blocks == 2) {
        ReduceSum(row.reduced, row.left, full);
    } else if constexpr (Blocks == 3) {
        Add(row.sum, row.pair[2], row.left, full);
        ReduceSum(row.reduced, row.sum, full);
    } else {
        Add(row.right, row.pair[2], row.pair[3], full);
        if constexpr (Blocks == 4) {
            Add(row.sum, row.left, row.right, full);
        } else if constexpr (Blocks == 5) {
            Add(row.pair[0], row.pair[4], row.left, full);
            Add(row.sum, row.right, row.pair[0], full);
        } else {
            Add(row.tail, row.pair[4], row.pair[5], full);
            Add(row.pair[0], row.left, row.right, full);
            Add(row.sum, row.pair[0], row.tail, full);
        }
        ReduceSum(row.reduced, row.sum, full);
    }
}

template <typename T1, typename T, typename OUTDTYPE, typename MaskType, uint32_t Blocks, uint32_t Stride, bool Enabled>
__simd_callee__ inline void AntiQuantGradRows(uint64_t dstLocalInt, uint64_t gradLocalInt, uint64_t srcLocalInt,
                                              float scaleDx, uint32_t srcM, uint32_t reduceSize)
{
    AntiQuantGradRow<T1, T, OUTDTYPE, Blocks> row;
    uint64_t srcAddr[row.FP8_PACKS];
    uint64_t gradAddr[Blocks];
#pragma unroll
    for (uint32_t i = 0; i < row.FP8_PACKS; ++i) {
        srcAddr[i] = srcLocalInt + 2 * i * ANTI_QUANT_GRAD_BLOCK * sizeof(T1);
    }
#pragma unroll
    for (uint32_t i = 0; i < Blocks; ++i) {
        gradAddr[i] = gradLocalInt + i * ANTI_QUANT_GRAD_BLOCK * sizeof(OUTDTYPE);
    }
    MaskReg full = CreateMask<MaskType, MaskPattern::ALL>();
    MaskReg sourceMask = CreateMask<T1, MaskPattern::ALL>();
    MaskReg gradMask = CreateMask<OUTDTYPE, MaskPattern::ALL>();
    MaskReg tail = UpdateMask<MaskType>(reduceSize);
    UnalignReg store;
    for (uint16_t m = 0; m < static_cast<uint16_t>(srcM); ++m) {
        if constexpr (Enabled) {
            LoadAntiQuantGradRow<T1, T, OUTDTYPE, Blocks, Stride>(row, srcAddr, gradAddr);
            CastAntiQuantSources(row, sourceMask);
            if constexpr (Blocks == 2) {
                CastAntiQuantGradients(row, gradMask);
                InterleaveAntiQuantSources(row);
            } else {
                InterleaveAntiQuantSources(row);
                if constexpr (Blocks == 3) {
                    CastAntiQuantGradients(row, gradMask);
                }
            }
            ScaleAntiQuantSource(row, scaleDx, full, tail);
            if constexpr (Blocks >= 4) {
                CastAntiQuantGradients(row, gradMask);
            }
            MultiplyAntiQuantGrad(row, full, tail);
            ReduceAntiQuantGrad(row, full);
            vstus(store, 1, row.reduced, ((__ubuf__ float*&)dstLocalInt), POST_UPDATE);
        }
    }
    vstas(store, ((__ubuf__ float*&)dstLocalInt), 0, POST_UPDATE);
}

template <typename T1, typename T, typename OUTDTYPE, uint32_t srcN>
__simd_vf__ inline void AntiQuantSoftmaxGradVF256(uint64_t dstLocalInt, uint64_t gradLocalInt, uint64_t srcLocalInt,
                                                  float scaleDx, uint32_t srcM, uint32_t reduceSize)
{
    AntiQuantGradRows<T1, T, OUTDTYPE, float, 2, srcN, true>(dstLocalInt, gradLocalInt, srcLocalInt, scaleDx, srcM,
                                                             reduceSize);
}

template <typename T1, typename T, typename OUTDTYPE, uint32_t srcN>
__simd_vf__ inline void AntiQuantSoftmaxGradVF384(uint64_t dstLocalInt, uint64_t gradLocalInt, uint64_t srcLocalInt,
                                                  float scaleDx, uint32_t srcM, uint32_t reduceSize)
{
    AntiQuantGradRows<T1, T, OUTDTYPE, T, 3, ANTI_QUANT_GRAD_ROW_STRIDE, true>(dstLocalInt, gradLocalInt, srcLocalInt,
                                                                               scaleDx, srcM, reduceSize);
}

template <typename T1, typename T, typename OUTDTYPE, uint32_t srcN, bool OUTDTYPE_IS_B16>
__simd_vf__ inline void AntiQuantSoftmaxGradVF512(uint64_t dstLocalInt, uint64_t gradLocalInt, uint64_t srcLocalInt,
                                                  float scaleDx, uint32_t srcM, uint32_t reduceSize)
{
    AntiQuantGradRows<T1, T, OUTDTYPE, T, 4, ANTI_QUANT_GRAD_ROW_STRIDE, OUTDTYPE_IS_B16>(
        dstLocalInt, gradLocalInt, srcLocalInt, scaleDx, srcM, reduceSize);
}

template <typename T1, typename T, typename OUTDTYPE, uint32_t srcN, bool OUTDTYPE_IS_B16>
__simd_vf__ inline void AntiQuantSoftmaxGradVF640(uint64_t dstLocalInt, uint64_t gradLocalInt, uint64_t srcLocalInt,
                                                  float scaleDx, uint32_t srcM, uint32_t reduceSize)
{
    AntiQuantGradRows<T1, T, OUTDTYPE, T, 5, ANTI_QUANT_GRAD_ROW_STRIDE, OUTDTYPE_IS_B16>(
        dstLocalInt, gradLocalInt, srcLocalInt, scaleDx, srcM, reduceSize);
}

template <typename T1, typename T, typename OUTDTYPE, uint32_t srcN, bool OUTDTYPE_IS_B16>
__simd_vf__ inline void AntiQuantSoftmaxGradVF768(uint64_t dstLocalInt, uint64_t gradLocalInt, uint64_t srcLocalInt,
                                                  float scaleDx, uint32_t srcM, uint32_t reduceSize)
{
    AntiQuantGradRows<T1, T, OUTDTYPE, T, 6, ANTI_QUANT_GRAD_ROW_STRIDE, OUTDTYPE_IS_B16>(
        dstLocalInt, gradLocalInt, srcLocalInt, scaleDx, srcM, reduceSize);
}

template <uint32_t blocks>
__aicore__ inline uint32_t GetAntiQuantGradTailSize(uint32_t realN)
{
    const uint32_t tail = realN > (blocks - 1) * ANTI_QUANT_GRAD_BLOCK ? realN % ANTI_QUANT_GRAD_BLOCK : 0;
    uint32_t reduceSize = tail == 0 ? 0 : (tail + 1) >> 1;
    if (realN == blocks * ANTI_QUANT_GRAD_BLOCK) {
        reduceSize = (ANTI_QUANT_GRAD_BLOCK + 1) >> 1;
    }
    return reduceSize;
}

template <typename T1, typename T, typename OUTDTYPE, uint32_t srcN>
__aicore__ inline void MyAntiQuantSoftmaxGradFrontCast(const LocalTensor<T>& dstTensor,
                                                       const LocalTensor<OUTDTYPE>& gradTensor,
                                                       const LocalTensor<T1>& srcTensor, float scaleDx, uint32_t srcM,
                                                       uint32_t realN = srcN)
{
    uint64_t srcLocalInt = srcTensor.GetPhyAddr();
    uint64_t dstLocalInt = dstTensor.GetPhyAddr();
    uint64_t gradLocalInt = gradTensor.GetPhyAddr();
    const bool OUTDTYPE_IS_B16 = IsSameType<OUTDTYPE, half>::value || IsSameType<OUTDTYPE, bfloat16_t>::value;

    if constexpr (srcN <= 128) {
        const uint32_t reduceSize = realN >> 1;
        AntiQuantSoftmaxGradVF128<T1, T, OUTDTYPE, srcN>(dstLocalInt, gradLocalInt, srcLocalInt, scaleDx, srcM,
                                                         reduceSize);
    } else if constexpr (srcN <= 256) {
        const uint32_t reduceSize = GetAntiQuantGradTailSize<2>(realN);
        AntiQuantSoftmaxGradVF256<T1, T, OUTDTYPE, srcN>(dstLocalInt, gradLocalInt, srcLocalInt, scaleDx, srcM,
                                                         reduceSize);
    } else if constexpr (srcN <= 384) {
        const uint32_t reduceSize = GetAntiQuantGradTailSize<3>(realN);
        AntiQuantSoftmaxGradVF384<T1, T, OUTDTYPE, srcN>(dstLocalInt, gradLocalInt, srcLocalInt, scaleDx, srcM,
                                                         reduceSize);
    } else if constexpr (srcN <= 512) {
        const uint32_t reduceSize = GetAntiQuantGradTailSize<4>(realN);
        AntiQuantSoftmaxGradVF512<T1, T, OUTDTYPE, srcN, OUTDTYPE_IS_B16>(dstLocalInt, gradLocalInt, srcLocalInt,
                                                                          scaleDx, srcM, reduceSize);
    } else if constexpr (srcN <= 640) {
        const uint32_t reduceSize = GetAntiQuantGradTailSize<5>(realN);
        AntiQuantSoftmaxGradVF640<T1, T, OUTDTYPE, srcN, OUTDTYPE_IS_B16>(dstLocalInt, gradLocalInt, srcLocalInt,
                                                                          scaleDx, srcM, reduceSize);
    } else if constexpr (srcN <= 768) {
        const uint32_t reduceSize = GetAntiQuantGradTailSize<6>(realN);
        AntiQuantSoftmaxGradVF768<T1, T, OUTDTYPE, srcN, OUTDTYPE_IS_B16>(dstLocalInt, gradLocalInt, srcLocalInt,
                                                                          scaleDx, srcM, reduceSize);
    }
}
#else
template <typename T1, typename T, typename OUTDTYPE, uint32_t srcN>
__aicore__ inline void MyAntiQuantSoftmaxGradFrontCast(const LocalTensor<T>& dstTensor,
                                                       const LocalTensor<OUTDTYPE>& gradTensor,
                                                       const LocalTensor<T1>& srcTensor, float scaleDx, uint32_t srcM,
                                                       uint32_t realN = srcN)
{}
#endif
} // namespace AscendC

#endif // _MY_ANTI_QUANT_SOFTMAX_GRAD_CAST_INTERFACE_H_
