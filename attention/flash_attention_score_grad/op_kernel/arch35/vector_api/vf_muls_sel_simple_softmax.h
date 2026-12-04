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
 * \file vf_muls_sel_simple_softmax.h
 */
#ifndef VF_MULS_SEL_SIMPLE_SOFTMAX_H
#define VF_MULS_SEL_SIMPLE_SOFTMAX_H
#include "kernel_tensor.h"
#include "vf_softmax_score.h"

namespace AscendC {
#ifndef __CCE_KT_TEST__
using namespace Reg;
/* **************************************************************************************************

MulsSelSimpleSoftMax *

************************************************************************************************* /

@INGROUP MulsSelSimpleSoftMax
brief compute exp(sel(x * scale, mask) - max) / expSum
param [out] dst output LocalTensor
param [in] inSumTensor input expsum of last axis
param [in] inMaxTensor input max value of last axis
param [in] src input LocalTensor
param [in] tiling softmaxtiling
*/
template <bool useSqrt, typename T>
__simd_callee__ inline void ScaleWithSlopePse(RegTensor<float>& bias, RegTensor<float>& result, RegTensor<float>& score,
                                              RegTensor<float>& position, T scale, float slope, MaskReg& fullMask,
                                              MaskReg& scoreMask)
{
    Abs(bias, position, fullMask);
    Adds(position, position, -1.0f, fullMask);
    if constexpr (useSqrt) {
        Sqrt(bias, bias, fullMask);
    }
    Muls(bias, bias, slope, fullMask);
    Muls(result, score, scale, scoreMask);
    Add(result, result, bias, scoreMask);
}

template <typename T1, typename T, uint32_t srcN, bool hasAtten, bool hasPse, bool isDeter>
__simd_vf__ inline void MulsSelVFPseType1(uint64_t srcLocalInt, uint64_t dstLocalInt, uint64_t sumLocalInt,
                                          uint64_t maxLocalInt, uint64_t maskLocalInt, uint64_t srcLocalIntTail,
                                          uint64_t dstLocalIntTail, uint64_t dstLocalIntTailZero,
                                          uint64_t maskLocalIntTail, uint64_t pseLocalInt, uint64_t pseLocalIntTail,
                                          uint32_t tailSize, uint32_t pseStride, uint16_t repeatTimes, const T scale,
                                          const T minValue, uint32_t pseTailStride, uint32_t srcM)
{
    RegTensor<float> vregSrc;
    RegTensor<float> vregMax;
    RegTensor<float> vregSum;
    NormalizedScoreRegs full, tail;
    TensorPseRegs<T1> fullBias, tailBias;
    RegTensor<float> vregMuls;
    RegTensor<float> vregMin;
    RegTensor<float> vregSrcTail;
    RegTensor<float> vregMulsTail;
    MaskReg pregFullExe = CreateMask<float, MaskPattern::ALL>();
    MaskReg pregFullExeB16 = CreateMask<half, MaskPattern::ALL>();
    MaskReg pregTailExe = UpdateMask<float>(tailSize);

    Duplicate(vregMin, minValue);

    // 64 * 128 max/sum: 64 * 8
    for (uint16_t m = 0; m < static_cast<uint16_t>(srcM); m++) {
        LoadAlign<float, Reg::PostLiteral::POST_MODE_UPDATE, Reg::LoadDist::DIST_BRC_B32>(
            vregMax, ((__ubuf__ float*&)maxLocalInt), 8);
        LoadAlign<float, Reg::PostLiteral::POST_MODE_UPDATE, Reg::LoadDist::DIST_BRC_B32>(
            vregSum, ((__ubuf__ float*&)sumLocalInt), 8);
        // 1 -> 64 【64，128】 【64，2，64】 64
        for (uint16_t n = 0; n < repeatTimes; n++) {
            LoadAlign<float, Reg::PostLiteral::POST_MODE_UPDATE>(vregSrc, ((__ubuf__ float*&)srcLocalInt), srcN);
            AddTensorPse<T1, hasPse>(fullBias, vregSrc, pseLocalInt, pseStride, pregFullExeB16, pregFullExe);
            Muls(vregMuls, vregSrc, scale, pregFullExe);
            StoreNormalizedScore<hasAtten, srcN>(full, vregMuls, vregMin, vregMax, vregSum, maskLocalInt, dstLocalInt,
                                                 pregFullExe, pregFullExe);
        }
        // tailLoop
        LoadAlign<float, Reg::PostLiteral::POST_MODE_UPDATE>(vregSrcTail, ((__ubuf__ float*&)srcLocalIntTail), 128);
        AddTensorPse<T1, hasPse>(tailBias, vregSrcTail, pseLocalIntTail, pseTailStride, pregFullExeB16, pregTailExe);
        Muls(vregMulsTail, vregSrcTail, scale, pregTailExe);
        StoreNormalizedScore<hasAtten, 128>(tail, vregMulsTail, vregMin, vregMax, vregSum, maskLocalIntTail,
                                            dstLocalIntTail, pregTailExe, pregFullExe);
        if constexpr (isDeter == 1 && srcN == 64) { // 确定性计算需要将64~128的数据补零， 否则会有脏数据inf
            Duplicate(full.probability, 0);
            StoreAlign<float, Reg::PostLiteral::POST_MODE_UPDATE, Reg::StoreDist::DIST_NORM_B32>(
                (__ubuf__ float*&)dstLocalIntTailZero, full.probability, 128, pregFullExe);
        }
    }
}

template <typename T1, typename T, uint32_t srcN, bool hasAtten, bool hasPse, bool isDeter>
__simd_vf__ inline void MulsSelVFPseType0(uint64_t srcLocalInt, uint64_t dstLocalInt, uint64_t sumLocalInt,
                                          uint64_t maxLocalInt, uint64_t maskLocalInt, uint64_t srcLocalIntTail,
                                          uint64_t dstLocalIntTail, uint64_t dstLocalIntTailZero,
                                          uint64_t maskLocalIntTail, uint64_t pseLocalInt, uint64_t pseLocalIntTail,
                                          uint32_t tailSize, uint32_t pseStride, uint16_t repeatTimes, const T scale,
                                          const T minValue, uint32_t pseTailStride, uint32_t srcM)
{
    RegTensor<float> vregSrc;
    RegTensor<float> vregMax;
    RegTensor<float> vregSum;
    NormalizedScoreRegs full, tail;
    TensorPseRegs<T1> fullBias, tailBias;
    RegTensor<float> vregMuls;
    RegTensor<float> vregMin;
    RegTensor<float> vregSrcTail;
    RegTensor<float> vregMulsTail;
    MaskReg pregFullExe = CreateMask<float, MaskPattern::ALL>();
    MaskReg pregFullExeB16 = CreateMask<half, MaskPattern::ALL>();
    MaskReg pregTailExe = UpdateMask<float>(tailSize);

    Duplicate(vregMin, minValue);

    // 64 * 128 max/sum: 64 * 8
    for (uint16_t m = 0; m < static_cast<uint16_t>(srcM); m++) {
        LoadAlign<float, Reg::PostLiteral::POST_MODE_UPDATE, Reg::LoadDist::DIST_BRC_B32>(
            vregMax, ((__ubuf__ float*&)maxLocalInt), 8);
        LoadAlign<float, Reg::PostLiteral::POST_MODE_UPDATE, Reg::LoadDist::DIST_BRC_B32>(
            vregSum, ((__ubuf__ float*&)sumLocalInt), 8);
        // 1 -> 64 【64，128】 【64，2，64】 64
        for (uint16_t n = 0; n < repeatTimes; n++) {
            LoadAlign<float, Reg::PostLiteral::POST_MODE_UPDATE>(vregSrc, ((__ubuf__ float*&)srcLocalInt), srcN);
            Muls(vregMuls, vregSrc, scale, pregFullExe);
            AddTensorPse<T1, hasPse>(fullBias, vregMuls, pseLocalInt, pseStride, pregFullExeB16, pregFullExe);
            StoreNormalizedScore<hasAtten, srcN>(full, vregMuls, vregMin, vregMax, vregSum, maskLocalInt, dstLocalInt,
                                                 pregFullExe, pregFullExe);
        }
        // tailLoop
        LoadAlign<float, Reg::PostLiteral::POST_MODE_UPDATE>(vregSrcTail, ((__ubuf__ float*&)srcLocalIntTail), 128);
        Muls(vregMulsTail, vregSrcTail, scale, pregTailExe);
        AddTensorPse<T1, hasPse>(tailBias, vregMulsTail, pseLocalIntTail, pseTailStride, pregFullExeB16, pregTailExe);
        StoreNormalizedScore<hasAtten, 128>(tail, vregMulsTail, vregMin, vregMax, vregSum, maskLocalIntTail,
                                            dstLocalIntTail, pregTailExe, pregFullExe);
        if constexpr (isDeter == 1 && srcN == 64) { // 确定性计算需要将64~128的数据补零， 否则会有脏数据inf
            Duplicate(full.probability, 0);
            StoreAlign<float, Reg::PostLiteral::POST_MODE_UPDATE, Reg::StoreDist::DIST_NORM_B32>(
                (__ubuf__ float*&)dstLocalIntTailZero, full.probability, 128, pregFullExe);
        }
    }
}

template <typename T, uint32_t srcN, bool hasAtten, bool hasPse, bool isDeter>
__simd_vf__ inline void MulsSelVFPseType2(uint64_t srcLocalInt, uint64_t dstLocalInt, uint64_t sumLocalInt,
                                          uint64_t maxLocalInt, uint64_t maskLocalInt, uint64_t srcLocalIntTail,
                                          uint64_t dstLocalIntTail, uint64_t dstLocalIntTailZero,
                                          uint64_t maskLocalIntTail, uint64_t pseLocalInt, uint64_t pseLocalIntTail,
                                          uint32_t tailSize, uint32_t pseStride, uint16_t repeatTimes,
                                          uint32_t tailStartIdx, const T scale, const T minValue, float posShift,
                                          float slopes, uint32_t srcM)
{
    RegTensor<float> vregSrc;
    RegTensor<float> vregMax;
    RegTensor<float> vregSum;
    RegTensor<float> vregPseIdx;
    NormalizedScoreRegs full, tail;
    RegTensor<float> fullBias, tailBias;
    RegTensor<float> vregMuls;
    RegTensor<float> vregMin;
    RegTensor<float> vregSrcTail;
    RegTensor<float> vregPseIdxTail;
    RegTensor<float> vregMulsTail;
    MaskReg pregFullExe = CreateMask<float, MaskPattern::ALL>();
    MaskReg pregTailExe = UpdateMask<float>(tailSize);

    Duplicate(vregMin, minValue);
    Arange(vregPseIdx, posShift);
    Arange(vregPseIdxTail, posShift + tailStartIdx);
    // 64 * 128 max/sum: 64 * 8
    for (uint16_t m = 0; m < static_cast<uint16_t>(srcM); m++) {
        LoadAlign<float, Reg::PostLiteral::POST_MODE_UPDATE, Reg::LoadDist::DIST_BRC_B32>(
            vregMax, ((__ubuf__ float*&)maxLocalInt), 8);
        LoadAlign<float, Reg::PostLiteral::POST_MODE_UPDATE, Reg::LoadDist::DIST_BRC_B32>(
            vregSum, ((__ubuf__ float*&)sumLocalInt), 8);
        // 1 -> 64 【64，128】 【64，2，64】 64
        for (uint16_t n = 0; n < repeatTimes; n++) {
            LoadAlign<float, Reg::PostLiteral::POST_MODE_UPDATE>(vregSrc, ((__ubuf__ float*&)srcLocalInt), srcN);
            ScaleWithSlopePse<false>(fullBias, vregMuls, vregSrc, vregPseIdx, scale, slopes, pregFullExe, pregFullExe);
            StoreNormalizedScore<hasAtten, srcN>(full, vregMuls, vregMin, vregMax, vregSum, maskLocalInt, dstLocalInt,
                                                 pregFullExe, pregFullExe);
        }
        // tailLoop
        LoadAlign<float, Reg::PostLiteral::POST_MODE_UPDATE>(vregSrcTail, ((__ubuf__ float*&)srcLocalIntTail), 128);
        ScaleWithSlopePse<false>(tailBias, vregMulsTail, vregSrcTail, vregPseIdxTail, scale, slopes, pregFullExe,
                                 pregTailExe);
        StoreNormalizedScore<hasAtten, 128>(tail, vregMulsTail, vregMin, vregMax, vregSum, maskLocalIntTail,
                                            dstLocalIntTail, pregTailExe, pregFullExe);
        if constexpr (isDeter == 1 && srcN == 64) { // 确定性计算需要将64~128的数据补零， 否则会有脏数据inf
            Duplicate(full.probability, 0);
            StoreAlign<float, Reg::PostLiteral::POST_MODE_UPDATE, Reg::StoreDist::DIST_NORM_B32>(
                (__ubuf__ float*&)dstLocalIntTailZero, full.probability, 128, pregFullExe);
        }
    }
}

template <typename T, uint32_t srcN, bool hasAtten, bool hasPse, bool isDeter>
__simd_vf__ inline void MulsSelVFPseType3(uint64_t srcLocalInt, uint64_t dstLocalInt, uint64_t sumLocalInt,
                                          uint64_t maxLocalInt, uint64_t maskLocalInt, uint64_t srcLocalIntTail,
                                          uint64_t dstLocalIntTail, uint64_t dstLocalIntTailZero,
                                          uint64_t maskLocalIntTail, uint64_t pseLocalInt, uint64_t pseLocalIntTail,
                                          uint32_t tailSize, uint32_t pseStride, uint16_t repeatTimes,
                                          uint32_t tailStartIdx, const T scale, const T minValue, float posShift,
                                          float slopes, uint32_t srcM)
{
    RegTensor<float> vregSrc;
    RegTensor<float> vregMax;
    RegTensor<float> vregSum;
    RegTensor<float> vregPseIdx;
    NormalizedScoreRegs full, tail;
    RegTensor<float> fullBias, tailBias;
    RegTensor<float> vregMuls;
    RegTensor<float> vregMin;
    RegTensor<float> vregSrcTail;
    RegTensor<float> vregPseIdxTail;
    RegTensor<float> vregMulsTail;
    MaskReg pregFullExe = CreateMask<float, MaskPattern::ALL>();
    MaskReg pregTailExe = UpdateMask<float>(tailSize);

    Duplicate(vregMin, minValue);
    Arange(vregPseIdx, posShift);
    Arange(vregPseIdxTail, posShift + tailStartIdx);

    // 64 * 128 max/sum: 64 * 8
    for (uint16_t m = 0; m < static_cast<uint16_t>(srcM); m++) {
        LoadAlign<float, Reg::PostLiteral::POST_MODE_UPDATE, Reg::LoadDist::DIST_BRC_B32>(
            vregMax, ((__ubuf__ float*&)maxLocalInt), 8);
        LoadAlign<float, Reg::PostLiteral::POST_MODE_UPDATE, Reg::LoadDist::DIST_BRC_B32>(
            vregSum, ((__ubuf__ float*&)sumLocalInt), 8);
        // 1 -> 64 【64，128】 【64，2，64】 64
        for (uint16_t n = 0; n < repeatTimes; n++) {
            LoadAlign<float, Reg::PostLiteral::POST_MODE_UPDATE>(vregSrc, ((__ubuf__ float*&)srcLocalInt), srcN);
            ScaleWithSlopePse<true>(fullBias, vregMuls, vregSrc, vregPseIdx, scale, slopes, pregFullExe, pregFullExe);
            StoreNormalizedScore<hasAtten, srcN>(full, vregMuls, vregMin, vregMax, vregSum, maskLocalInt, dstLocalInt,
                                                 pregFullExe, pregFullExe);
        }
        // tailLoop
        LoadAlign<float, Reg::PostLiteral::POST_MODE_UPDATE>(vregSrcTail, ((__ubuf__ float*&)srcLocalIntTail), 128);
        ScaleWithSlopePse<true>(tailBias, vregMulsTail, vregSrcTail, vregPseIdxTail, scale, slopes, pregFullExe,
                                pregTailExe);
        StoreNormalizedScore<hasAtten, 128>(tail, vregMulsTail, vregMin, vregMax, vregSum, maskLocalIntTail,
                                            dstLocalIntTail, pregTailExe, pregFullExe);
        if constexpr (isDeter == 1 && srcN == 64) { // 确定性计算需要将64~128的数据补零， 否则会有脏数据inf
            Duplicate(full.probability, 0);
            StoreAlign<float, Reg::PostLiteral::POST_MODE_UPDATE, Reg::StoreDist::DIST_NORM_B32>(
                (__ubuf__ float*&)dstLocalIntTailZero, full.probability, 128, pregFullExe);
        }
    }
}

template <typename T1, typename T, uint32_t srcN, bool hasAtten = 0, bool hasPse = 0, bool isDeter = 0>
__aicore__ inline void MulsSelSimpleSoftMax(const LocalTensor<float>& dstTensor, const LocalTensor<float>& inSumTensor,
                                            const LocalTensor<float>& inMaxTensor, const LocalTensor<float>& srcTensor,
                                            const LocalTensor<T1>& pseTensor, const LocalTensor<uint8_t>& maskTensor,
                                            const T scale, const T minValue, uint32_t srcM, uint32_t realN = srcN,
                                            uint32_t pseType = 1, uint32_t pse_layout_type = 1, float posShift = -1.0,
                                            float slopes = -1.0)
{
    const uint32_t fullExeSize = 64;
    uint16_t repeatTimes = srcN / fullExeSize - 1;
    uint32_t tailSize = realN % fullExeSize == 0 ? fullExeSize : realN % fullExeSize;
    uint32_t pseStride = pse_layout_type == 1 ? 0 : srcN;
    uint32_t pseTailStride = pse_layout_type == 1 ? 0 : 128;

    uint64_t srcLocalInt = srcTensor.GetPhyAddr();
    uint64_t dstLocalInt = dstTensor.GetPhyAddr();
    uint64_t sumLocalInt = inSumTensor.GetPhyAddr();
    uint64_t maxLocalInt = inMaxTensor.GetPhyAddr();
    uint64_t maskLocalInt = maskTensor.GetPhyAddr();
    uint64_t srcLocalIntTail = srcTensor.GetPhyAddr() + fullExeSize * 4 * repeatTimes;
    uint64_t dstLocalIntTail = dstTensor.GetPhyAddr() + fullExeSize * 4 * repeatTimes;
    uint64_t dstLocalIntTailZero = dstTensor.GetPhyAddr() + fullExeSize * 4 * (repeatTimes + 1);
    uint64_t maskLocalIntTail = maskTensor.GetPhyAddr() + fullExeSize * repeatTimes;
    uint64_t pseLocalInt = pseTensor.GetPhyAddr();
    uint64_t pseLocalIntTail = pseTensor.GetPhyAddr() + fullExeSize * sizeof(T1) * repeatTimes;
    if (pseType == 1) {
        MulsSelVFPseType1<T1, T, srcN, hasAtten, hasPse, isDeter>(
            srcLocalInt, dstLocalInt, sumLocalInt, maxLocalInt, maskLocalInt, srcLocalIntTail, dstLocalIntTail,
            dstLocalIntTailZero, maskLocalIntTail, pseLocalInt, pseLocalIntTail, tailSize, pseStride, repeatTimes,
            scale, minValue, pseTailStride, srcM);
    } else if (pseType == 0) {
        MulsSelVFPseType0<T1, T, srcN, hasAtten, hasPse, isDeter>(
            srcLocalInt, dstLocalInt, sumLocalInt, maxLocalInt, maskLocalInt, srcLocalIntTail, dstLocalIntTail,
            dstLocalIntTailZero, maskLocalIntTail, pseLocalInt, pseLocalIntTail, tailSize, pseStride, repeatTimes,
            scale, minValue, pseTailStride, srcM);
    } else if (pseType == 2) {
        uint32_t tailStartIdx = repeatTimes == 0 ? 0 : fullExeSize;
        MulsSelVFPseType2<T, srcN, hasAtten, hasPse, isDeter>(
            srcLocalInt, dstLocalInt, sumLocalInt, maxLocalInt, maskLocalInt, srcLocalIntTail, dstLocalIntTail,
            dstLocalIntTailZero, maskLocalIntTail, pseLocalInt, pseLocalIntTail, tailSize, pseStride, repeatTimes,
            tailStartIdx, scale, minValue, posShift, slopes, srcM);
    } else if (pseType == 3) {
        uint32_t tailStartIdx = repeatTimes == 0 ? 0 : fullExeSize;
        MulsSelVFPseType3<T, srcN, hasAtten, hasPse, isDeter>(
            srcLocalInt, dstLocalInt, sumLocalInt, maxLocalInt, maskLocalInt, srcLocalIntTail, dstLocalIntTail,
            dstLocalIntTailZero, maskLocalIntTail, pseLocalInt, pseLocalIntTail, tailSize, pseStride, repeatTimes,
            tailStartIdx, scale, minValue, posShift, slopes, srcM);
    }
}
#else
template <typename T1, typename T, uint32_t srcN, bool hasAtten = 0, bool hasPse = 0, bool isDeter = 0>
__aicore__ inline void MulsSelSimpleSoftMax(const LocalTensor<float>& dstTensor, const LocalTensor<float>& inSumTensor,
                                            const LocalTensor<float>& inMaxTensor, const LocalTensor<float>& srcTensor,
                                            const LocalTensor<T1>& pseTensor, const LocalTensor<uint8_t>& maskTensor,
                                            const T scale, const T minValue, uint32_t srcM, uint32_t realN = srcN,
                                            uint32_t pseType = 1, uint32_t pse_layout_type = 1, float posShift = -1.0,
                                            float slopes = -1.0)
{}
#endif
} // namespace AscendC

#endif // MY_SIMPLE_SOFTMAX_INTERFACE_H
